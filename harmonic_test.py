#!/usr/bin/env python3
"""Nebo: тест «P или 2P» — значимо ли различаются половины кривой.

Задача. Периодограмма даёт период повторения блеска P. Физический период
вращения равен либо P (кривая с одним горбом), либо 2P (обычная для астероида
двугорбая кривая). Прежний признак — доля второй гармоники `second_harm_frac` —
эту задачу НЕ решает: рецензия Codex 2026-08-05 показала, что почти
симметричная двугорбая кривая с периодом 2P даёт в фотометрии почти чистую
синусоиду с периодом P, то есть малую долю второй гармоники. Иначе говоря,
модель «P» — это частный случай модели «2P», у которого две половины строго
одинаковы.

Отсюда корректная постановка. Раскладываем кривую на периоде 2P в ряд Фурье:
  * ЧЁТНЫЕ гармоники (2, 4) повторяются дважды за оборот — это в точности
    модель с периодом P;
  * НЕЧЁТНЫЕ (1, 3) различают две половины: они и есть «один горб выше другого».
Значит вопрос «P или 2P» — это вопрос, значимы ли нечётные гармоники. Это две
вложенные модели, и сравнивать их надо статистикой, а не глазами:
  * F-тест (Δχ² на добавленные параметры),
  * ΔBIC — с поправкой на то, что у большей модели больше свободы.

Дополнительно считается bootstrap по НОЧАМ: ночь — естественный блок
корреляции (общая калибровка кадра, общий сдвиг), поэтому пересэмплируются
целые ночи, а не отдельные точки.

Запуск: python harmonic_test.py <номер> [период_P_в_часах]
"""

import sys
from pathlib import Path

import numpy as np

import warnings
warnings.filterwarnings("ignore")

HERE = Path(__file__).parent


def design(phase, harmonics):
    """Матрица плана: константа + sin/cos для перечисленных гармоник."""
    cols = [np.ones_like(phase)]
    for k in harmonics:
        cols += [np.sin(2 * np.pi * k * phase), np.cos(2 * np.pi * k * phase)]
    return np.vstack(cols).T


def wls(X, y, err):
    W = 1.0 / err
    cf, *_ = np.linalg.lstsq(X * W[:, None], y * W, rcond=None)
    resid = y - X @ cf
    chi2 = float(np.sum((resid / err) ** 2))
    return cf, chi2


def test_p_vs_2p(mjd, m_red, err, p_lc_h, harmonics_even=(2, 4), harmonics_odd=(1, 3),
                 boot=None):
    """Сравнение моделей на 2P: без нечётных гармоник (=P) и с ними (=2P).

    Возвращает словарь с Δχ², F, p-value, ΔBIC и разностью глубин минимумов.
    """
    t = mjd - mjd.min()
    p2 = 2.0 * p_lc_h
    phase = (t * 24.0 / p2) % 1.0

    X_even = design(phase, harmonics_even)              # эквивалент периода P
    X_full = design(phase, sorted(harmonics_even + harmonics_odd))
    cf_e, chi2_e = wls(X_even, m_red, err)
    cf_f, chi2_f = wls(X_full, m_red, err)

    n = len(m_red)
    k_e, k_f = X_even.shape[1], X_full.shape[1]
    dof_f = n - k_f
    dchi2 = chi2_e - chi2_f
    dk = k_f - k_e
    F = (dchi2 / dk) / (chi2_f / dof_f) if dof_f > 0 and chi2_f > 0 else np.nan
    try:
        from scipy.stats import f as fdist
        pval = float(1.0 - fdist.cdf(F, dk, dof_f)) if np.isfinite(F) else np.nan
    except Exception:
        pval = None
    bic_e = chi2_e + k_e * np.log(n)
    bic_f = chi2_f + k_f * np.log(n)

    # Насколько глубоки два минимума модели 2P (то, что «видно глазами»).
    ph = np.linspace(0, 1, 721)
    curve = design(ph, sorted(harmonics_even + harmonics_odd)) @ cf_f
    half = len(ph) // 2
    min1, min2 = float(curve[:half].max()), float(curve[half:].max())  # mag: больше = слабее
    depth_diff = abs(min1 - min2)

    return {"p_lc_h": round(float(p_lc_h), 4), "p_spin_2p_h": round(float(p2), 4),
            "chi2_P": round(chi2_e, 1), "chi2_2P": round(chi2_f, 1),
            "delta_chi2": round(dchi2, 1), "n_points": int(n),
            "F": None if not np.isfinite(F) else round(float(F), 2),
            "p_value": None if pval is None else float(f"{pval:.3g}"),
            "delta_BIC": round(float(bic_e - bic_f), 1),
            "depth_diff_mag": round(depth_diff, 4),
            "bootstrap_2P_win_frac": boot,
            "verdict": _verdict(bic_e - bic_f, pval, boot)}


def _verdict(dbic, pval, boot=None):
    """Вердикт. ТЕСТ АСИММЕТРИЧЕН — и это не дефект, а свойство задачи.

    Значимые нечётные гармоники доказывают, что половины кривой различаются,
    то есть период вращения 2P. А вот их ОТСУТСТВИЕ не доказывает ничего:
    симметричная двугорбая кривая с периодом 2P даёт нулевые нечётные
    гармоники — ровно как настоящая одногорбая с периодом P. Поэтому вывод
    «P» из малого ΔBIC делать нельзя, честный ответ — «не разведено».

    Калибровка 2026-08-05 на 8 контролях с известным периодом: при пороге
    ΔBIC>10 в одиночку тест ложно объявил 2P у (объект X) (истина P,
    ΔBIC=+21.3), но бутстрэп по ночам держался лишь на 0.60 против 0.95 у
    верного (объект X). Поэтому к ΔBIC добавлено требование по бутстрэпу —
    после него ложных срабатываний на контроле не осталось.
    """
    strong = dbic > 10 and (pval is None or pval < 0.01)
    if strong and (boot is None or boot >= 0.9):
        return "2P (двугорбая): половины кривой различаются значимо"
    if strong:
        return (f"похоже на 2P, но неустойчиво: бутстрэп по ночам {boot} < 0.9 "
                "— считать неразведённым")
    return ("не разведено: нечётные гармоники незначимы. ВНИМАНИЕ: это НЕ довод "
            "за одногорбую кривую — симметричная двугорбая даёт то же самое")


def bootstrap_nights(mjd, m_red, err, p_lc_h, n_boot=300, seed=7):
    """Доля бутстрэп-выборок (пересэмплирование ЦЕЛЫХ НОЧЕЙ), где 2P выигрывает."""
    rng = np.random.default_rng(seed)
    nights = np.floor(mjd - 0.5).astype(int)
    un = np.array(sorted(set(nights)))
    wins = 0
    for _ in range(n_boot):
        pick = rng.choice(un, size=len(un), replace=True)
        idx = np.concatenate([np.where(nights == u)[0] for u in pick])
        try:
            r = test_p_vs_2p(mjd[idx], m_red[idx], err[idx], p_lc_h)
        except Exception:
            continue
        wins += bool(r["delta_BIC"] > 10)
    return round(wins / n_boot, 3)


def run(number, p_lc_h=None, n_boot=300):
    from fink_asteroid import fetch_fink, best_apparition, summarize_fink
    from run_ztf_periods import reduce_ztf, analyze_ztf

    d = fetch_fink(number, verbose=False)
    d, info = best_apparition(d, verbose=False)
    print(f"  {summarize_fink(d)}")
    if p_lc_h is None:
        res, _ = analyze_ztf(number, "", data=d, summary="", verbose=False)
        p_lc_h = res.get("best_period_lc_h")
        print(f"  период из периодограммы: P={p_lc_h}ч")
    m_red, _, _ = reduce_ztf(d)
    boot = bootstrap_nights(d["mjd"], m_red, d["err"], p_lc_h, n_boot=n_boot)
    return test_p_vs_2p(d["mjd"], m_red, d["err"], p_lc_h, boot=boot)


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        sys.exit("укажи номер астероида")
    num = int(args[0])
    p = float(args[1]) if len(args) > 1 else None
    print(f"=== ({num}) тест P против 2P ===")
    r = run(num, p)
    for k, v in r.items():
        print(f"  {k:22s} {v}")
