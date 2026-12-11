"""Сквозная (end-to-end) совместная ложная тревога ZTF + Gaia.

Зачем. Прежний нулевой тест (`inject_recover.py`) отвечал только на вопрос «куда
сел лидер шума» и считал попадания в семью уже НАЙДЕННОГО периода. Это не FAP:
он не проверяет, дотянул ли шумовой максимум до наблюдённой мощности, и не
учитывает второй ряд. Рулинг Codex-рецензии 11.08.2026 по (объект X): пока
совместная глобальная FAP не посчитана честно, кандидат в статью не идёт.

Что считаем. На каждой нулевой реализации:
  1. Строим ЧИСТЫЙ ШУМ на реальных моментах/фильтрах/ошибках ZTF (как наблюдаемую
     величину: 5log10(r*delta) + фазовый наклон + гауссов шум), гоняем ВЕСЬ конвейер
     и выбираем период по всему диапазону 2-100 ч — без всякой оглядки на кандидата.
  2. Строим независимый шумовой суррогат ряда Gaia на её реальных эпохах и ошибках.
  3. Считаем процентиль мощности суррогата Gaia на выбранном шумом периоде ZTF
     (с учётом кратностей x0.5, x1, x2) — ровно та же процедура, что и в бою.
Совместная статистика — ПАРА (мощность лидера ZTF, процентиль Gaia). Реализация
считается не хуже наблюдённой, если ОБА компонента достигли наблюдённых значений.

Так тест отвечает на настоящий вопрос: «как часто чистый шум в обоих рядах
выдаёт результат, который мы приняли бы за находку». Порог приёмки (Codex):
верхняя 95%-я граница Клоппера-Пирсона ниже 1%.

Запуск: python joint_fap.py <номер> [n_реализаций] [n_процессов]
"""
import sys
import os
import numpy as np
from astropy.timeseries import LombScargle
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FREQ_MIN = 24.0 / 100.0
FREQ_MAX = 24.0 / 2.0
BETA0 = 0.04          # типичный фазовый наклон, mag/град
MULTIPLES = (0.5, 1.0, 2.0)

_CTX = {}


def _load(number):
    """Реальные ряды: моменты, ошибки, фильтры ZTF и эпохи/ошибки Gaia."""
    import fink_asteroid as fa
    import run_ztf_periods as rz
    from run_asteroids import fetch_gaia, fetch_ephem, reduce_mags
    from combine_periods import common_grid

    d = fa.fetch_fink(number, verbose=False)
    d, _info = fa.best_apparition(d, verbose=False)

    jd, g, gerr = fetch_gaia(number)
    r_g, delta_g, alpha_g = fetch_ephem(number, jd)
    m_red_g, _ = reduce_mags(g, r_g, delta_g, alpha_g)

    return {
        "d": d,
        "mjd": np.asarray(d["mjd"], float),
        "err": np.asarray(d["err"], float),
        "fid": np.asarray(d["fid"]),
        "dist": np.asarray(d["r"], float) * np.asarray(d["delta"], float),
        "alpha": np.asarray(d["alpha"], float),
        "gaia_t": jd - jd[0],
        "gaia_err": np.asarray(gerr, float),
        "gaia_m": np.asarray(m_red_g, float),
        "freq": common_grid(1200.0),
        "rz": rz,
    }


def _gaia_pct_at(power_g, freq, p_h):
    """Процентиль мощности Gaia на периоде p_h с учётом кратностей."""
    best = 0.0
    for mult in MULTIPLES:
        p = p_h * mult
        if not (2.0 <= p <= 100.0):
            continue
        i = int(np.argmin(np.abs(freq - 24.0 / p)))
        best = max(best, 100.0 * float((power_g < power_g[i]).mean()))
    return best


def _one(seed):
    """Одна нулевая реализация. Возвращает (мощность лидера ZTF, процентиль Gaia)."""
    c = _CTX
    rng = np.random.default_rng(seed)
    rz = c["rz"]

    # --- шум в ZTF, полный конвейер, выбор периода по всему диапазону ---
    mag = (17.0 + 5 * np.log10(c["dist"]) + BETA0 * c["alpha"]
           + rng.normal(0.0, c["err"]))
    dd = dict(c["d"])
    dd["mag"] = mag
    m_red, _b, _f = rz.reduce_ztf(dd)
    _ls, fr, pw = rz.multiband_ls(c["mjd"], m_red, c["err"], c["fid"])
    i = int(np.argmax(pw))
    p_lead = 24.0 / fr[i]
    pow_lead = float(pw[i])

    # --- независимый шумовой суррогат Gaia на её реальных эпохах ---
    yg = rng.normal(0.0, c["gaia_err"])
    lsg = LombScargle(c["gaia_t"], yg, c["gaia_err"])
    pg = lsg.power(c["freq"])
    pct = _gaia_pct_at(pg, c["freq"], p_lead)
    return pow_lead, pct


def _init(number):
    _CTX.update(_load(number))


def main():
    number = int(sys.argv[1])
    ntrial = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
    nproc = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, (os.cpu_count() or 4) - 4)

    ctx = _load(number)
    _CTX.update(ctx)
    rz = ctx["rz"]

    # --- наблюдённые значения на РЕАЛЬНЫХ данных ---
    m_red, _b, _f = rz.reduce_ztf(ctx["d"])
    _ls, fr, pw = rz.multiband_ls(ctx["mjd"], m_red, ctx["err"], ctx["fid"])
    i = int(np.argmax(pw))
    p_obs = 24.0 / fr[i]
    pow_obs = float(pw[i])

    lsg = LombScargle(ctx["gaia_t"], ctx["gaia_m"] - ctx["gaia_m"].mean(), ctx["gaia_err"])
    pg = lsg.power(ctx["freq"])
    pct_obs = _gaia_pct_at(pg, ctx["freq"], p_obs)

    print(f"=== ({number}) совместная сквозная FAP, {ntrial} реализаций, {nproc} процессов ===")
    print(f"  ZTF: {len(ctx['mjd'])} точек; Gaia: {len(ctx['gaia_t'])} транзитов")
    print(f"  НАБЛЮДЕНО: период {p_obs:.4f} ч, мощность лидера ZTF {pow_obs:.4f}, "
          f"процентиль Gaia {pct_obs:.1f}")

    import multiprocessing as mp
    seeds = list(range(1_000_000, 1_000_000 + ntrial))
    if nproc > 1:
        with mp.Pool(nproc, initializer=_init, initargs=(number,)) as pool:
            res = pool.map(_one, seeds, chunksize=25)
    else:
        res = [_one(s) for s in seeds]

    pows = np.array([a for a, _ in res])
    pcts = np.array([b for _, b in res])

    n_ztf = int((pows >= pow_obs).sum())
    n_gaia = int((pcts >= pct_obs).sum())
    n_joint = int(((pows >= pow_obs) & (pcts >= pct_obs)).sum())

    def cp_upper(k, n):
        return 100.0 * (stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0)

    print(f"\n  шум дотянул до мощности ZTF {pow_obs:.4f}: {n_ztf}/{ntrial} = "
          f"{100*n_ztf/ntrial:.3f}%")
    print(f"  шум дотянул до процентиля Gaia {pct_obs:.1f}: {n_gaia}/{ntrial} = "
          f"{100*n_gaia/ntrial:.3f}%")
    print(f"  СОВМЕСТНО (оба условия): {n_joint}/{ntrial} = {100*n_joint/ntrial:.3f}%")
    print(f"  верхняя 95%% граница Клоппера-Пирсона для совместной FAP: "
          f"{cp_upper(n_joint, ntrial):.3f}%")
    ok = cp_upper(n_joint, ntrial) < 1.0
    print(f"  ПОРОГ (верхняя граница < 1%): {'ПРОЙДЕН' if ok else 'НЕ ПРОЙДЕН'}")
    print(f"\n  для справки: максимум мощности шума ZTF {pows.max():.4f}, "
          f"медиана {np.median(pows):.4f}")


if __name__ == "__main__":
    main()
