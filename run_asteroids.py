#!/usr/bin/env python3
"""Nebo: периоды вращения астероидов по фотометрии Gaia DR3.

ВТОРИЧНЫЙ источник с 2026-08-04. Ежедневный прогон живёт в run_daily.py, где
первичен ZTF; отсюда берутся fetch_gaia/fetch_ephem/reduce_mags/analyze для
подтверждающего ряда и произведения периодограмм. Прямой запуск этого файла —
только для Gaia-разборов вручную: как ежедневный конвейер он отбраковывал цели
по вердикту источника с 55% восстановления.

Конвейер:
  Gaia sso_observation (G-band, 2014-2017, дедуп по transit_id)
  -> эфемериды JPL Horizons с наблюдателем-спутником Gaia ('500@-139479')
  -> редукция: m_red = G - 5log10(r*Delta) - beta*alpha (beta - лин. фаз. коэфф.)
  -> Lomb-Scargle по сетке периодов 2-100 ч (период кривой; спин = 2x)
  -> проверки: split-half воспроизводимость, амплитуда против шума,
     маркировка инструментальных периодов Gaia (~6 ч и гармоники)
  -> контрольный астероид с известным периодом валидирует конвейер каждый прогон.

Запуск: python run_asteroids.py [N_целей]   (по умолчанию 3 + контроль)
Статусы в state/asteroid_targets.json: done[] = {number, status, ...}.
Кандидат отмечается строкой CANDIDATE в выводе.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import warnings
warnings.filterwarnings("ignore")

from astropy.timeseries import LombScargle          # noqa: E402
from astroquery.gaia import Gaia                    # noqa: E402
from astroquery.jplhorizons import Horizons         # noqa: E402

HERE = Path(__file__).parent
TARGETS = HERE / "state" / "asteroid_targets.json"
REPORTS = HERE / "reports"

GAIA_REF_JD = 2455197.5          # epoch_utc хранится как JD_UTC - это
GAIA_LOCATION = "500@-139479"    # спутник Gaia как наблюдатель в Horizons
PERIOD_MIN_H, PERIOD_MAX_H = 2.0, 100.0
MIN_POINTS = 20   # Gaia DR3 даёт 20-60 транзитов на цель; компенсируем
                  # жёсткими проверками (FAP<1e-3, A>3*err, split-half)

# Контрольные астероиды: (номер, период ВРАЩЕНИЯ из LCDB U=3, часы).
# Прогоняются ВСЕ с достаточным числом точек — на одном контроле конвейер
# выглядит исправным даже когда он врёт (урок 2026-08-03: (29) совпал, а
# (16) и (192) дали период мимо истинного в 3.8x и 4.9x).
CONTROLS = [(29, 5.390), (15, 6.083), (16, 4.296), (192, 13.622), (20, 8.098),
            (18, 11.570), (89, 11.388), (532, 9.405)]
CONTROL_MIN_RECOVERED = 0.6   # доля восстановленных периодов, ниже — не верить прогону
# Отрыв главного пика от второго независимого. Калибровка 2026-08-03 на 20
# астероидах LCDB U=3 с достаточной фотометрией Gaia: период восстановлен у
# 11/20 (55%), причём margin>=1.5 был у 2 верных и НИ У ОДНОГО из 9 промахов
# (у промахов margin 1.00-1.44). Порог жёсткий намеренно: алерт лучше
# пропустить, чем послать ложный.
ALIAS_MARGIN_MIN = 1.5


def fetch_gaia(number):
    """Фотометрия Gaia: JD_UTC, G, sigma_G (один транзит - одна точка)."""
    # Фотометрия есть ТОЛЬКО в DR3 (34 мес): gaiafpr.sso_observation — чистая
    # астрометрия без g_mag (проверено 2026-08-03). DR4 (дек. 2026) даст 66 мес.
    q = (f"SELECT transit_id, epoch_utc, g_mag, g_flux, g_flux_error "
         f"FROM gaiadr3.sso_observation WHERE number_mp={number}")
    t = Gaia.launch_job(q).get_results()
    seen, rows = set(), []
    for r in t:
        tid = int(r["transit_id"])
        if tid in seen or not np.isfinite(float(r["g_mag"])):
            continue
        seen.add(tid)
        flux, ferr = float(r["g_flux"]), float(r["g_flux_error"])
        sigma = 1.0857 * ferr / flux if flux > 0 else 0.05
        rows.append((float(r["epoch_utc"]) + GAIA_REF_JD, float(r["g_mag"]), max(sigma, 0.005)))
    rows.sort()
    a = np.array(rows)
    return (a[:, 0], a[:, 1], a[:, 2]) if len(a) else (np.array([]),) * 3


def fetch_ephem(number, jds, chunk=60):
    """r (AU), Delta (AU), alpha (deg) на моменты jds, наблюдатель - Gaia."""
    r_all, d_all, a_all = [], [], []
    for i in range(0, len(jds), chunk):
        part = list(jds[i:i + chunk])
        eph = Horizons(id=str(number), location=GAIA_LOCATION, epochs=part).ephemerides()
        r_all += list(np.array(eph["r"], dtype=float))
        d_all += list(np.array(eph["delta"], dtype=float))
        a_all += list(np.array(eph["alpha"], dtype=float))
    return np.array(r_all), np.array(d_all), np.array(a_all)


def reduce_mags(g, r, delta, alpha):
    """Редуцированная магнитуда без расстояний и линейной фазы."""
    m = g - 5 * np.log10(r * delta)
    A = np.vstack([np.ones_like(alpha), alpha]).T
    coef, *_ = np.linalg.lstsq(A, m, rcond=None)
    h0, beta = coef
    return m - (h0 + beta * alpha), beta


def suspicious_period(p_hours):
    """Инструментальные/алиасные периоды: вращение Gaia ~6 ч и гармоники."""
    for base in (6.0, 3.0, 12.0, 24.0):
        if abs(p_hours - base) / base < 0.03:
            return f"~{base}ч (скан Gaia/гармоника)"
    return None


def two_harm_amplitude(phase, m):
    """Амплитуда 2-гармонической модели по фазе (peak-to-peak)."""
    X = np.vstack([np.ones_like(phase),
                   np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase),
                   np.sin(4 * np.pi * phase), np.cos(4 * np.pi * phase)]).T
    coef, *_ = np.linalg.lstsq(X, m, rcond=None)
    model = X @ coef
    return model.max() - model.min(), coef


def analyze(number, name, jd, g, err):
    """Полный анализ одной цели. Возвращает dict с вердиктом."""
    res = {"number": number, "name": name, "n_points": len(jd)}
    if len(jd) < MIN_POINTS:
        res["status"] = "few-points"
        return res

    r, delta, alpha = fetch_ephem(number, jd)
    m_red, beta = reduce_mags(g, r, delta, alpha)
    res["beta"] = round(float(beta), 4)
    res["alpha_range"] = [round(float(alpha.min()), 1), round(float(alpha.max()), 1)]

    t_days = jd - jd[0]
    freq_min, freq_max = 24.0 / PERIOD_MAX_H, 24.0 / PERIOD_MIN_H  # 1/день
    ls = LombScargle(t_days, m_red, err)
    freq, power = ls.autopower(minimum_frequency=freq_min, maximum_frequency=freq_max,
                               samples_per_peak=12)
    order = np.argsort(power)[::-1]

    peaks = []
    for i in order[:400]:
        p_h = 24.0 / freq[i]
        if any(abs(p_h - q["period_lc_h"]) / q["period_lc_h"] < 0.02 for q in peaks):
            continue
        peaks.append({
            "period_lc_h": p_h,
            "power": float(power[i]),
            "fap": float(ls.false_alarm_probability(power[i])),
            "suspicious": suspicious_period(p_h),
        })
        if len(peaks) >= 5:
            break

    best = peaks[0]
    p_lc = best["period_lc_h"]
    phase = (t_days * 24.0 / p_lc) % 1.0
    amp, coef = two_harm_amplitude(phase, m_red)
    med_err = float(np.median(err))
    res["peaks"] = [{**p, "period_lc_h": round(p["period_lc_h"], 4)} for p in peaks]
    res["best_period_lc_h"] = round(float(p_lc), 4)
    res["amplitude"] = round(float(amp), 3)
    res["median_err"] = round(med_err, 3)

    # Отрыв главного пика от ближайшего независимого конкурента. Пики,
    # различающиеся по мощности на единицы процентов, - это семейство алиасов,
    # и LS не выбирает из него правильный (проверено на контролях 2026-08-03).
    alt = next((p for p in peaks[1:] if abs(p["period_lc_h"] - p_lc) / p_lc > 0.05), None)
    res["alias_margin"] = round(best["power"] / alt["power"], 3) if alt else None

    # Период вращения: НЕ слепое удвоение. Двугорбая кривая -> пик LS сидит на
    # P_rot/2 и надо удваивать; одногорбая -> пик уже равен P_rot. Решаем по
    # доле мощности 2-й гармоники в подгонке на P_lc.
    pow_h1 = coef[1] ** 2 + coef[2] ** 2
    pow_h2 = coef[3] ** 2 + coef[4] ** 2
    frac2 = float(pow_h2 / (pow_h1 + pow_h2)) if (pow_h1 + pow_h2) > 0 else 0.0
    res["second_harm_frac"] = round(frac2, 3)
    res["spin_period_h"] = round(float(p_lc if frac2 > 0.5 else p_lc * 2), 4)
    res["spin_options_h"] = [round(float(p_lc), 4), round(float(p_lc * 2), 4)]

    # split-half: период воспроизводится в половинах ряда?
    half = len(jd) // 2
    rep = []
    for sl in (slice(0, half), slice(half, None)):
        if half < MIN_POINTS // 2:
            break
        ls2 = LombScargle(t_days[sl], m_red[sl], err[sl])
        f2, p2 = ls2.autopower(minimum_frequency=freq_min, maximum_frequency=freq_max,
                               samples_per_peak=8)
        rep.append(24.0 / f2[np.argmax(p2)])
    res["split_half_h"] = [round(float(x), 4) for x in rep]
    reproduced = (len(rep) == 2 and
                  min(abs(rep[0] - p_lc), abs(rep[0] - 2 * p_lc), abs(rep[0] * 2 - p_lc)) / p_lc < 0.02 and
                  min(abs(rep[1] - p_lc), abs(rep[1] - 2 * p_lc), abs(rep[1] * 2 - p_lc)) / p_lc < 0.02)

    significant = (amp > 3 * med_err and best["fap"] < 1e-3 and not best["suspicious"]
                   and (res["alias_margin"] is None or res["alias_margin"] >= ALIAS_MARGIN_MIN))
    res["reproduced"] = bool(reproduced)
    if significant and reproduced:
        res["status"] = "CANDIDATE"
    elif significant:
        res["status"] = "weak-candidate"
    else:
        res["status"] = "no-signal"
    return res


def plot_result(res, jd, g, err, m_red_phase_data=None):
    """Фазовая свёртка кандидата -> PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t_days = jd - jd[0]
    p_lc = res["best_period_lc_h"]
    for factor, tag in ((1, "lc"), (2, "spin")):
        p = p_lc * factor
        phase = (t_days * 24.0 / p) % 1.0
        plt.figure(figsize=(7, 4))
        plt.errorbar(phase, m_red_phase_data, yerr=err, fmt=".", ms=4, alpha=.7)
        plt.gca().invert_yaxis()
        plt.xlabel(f"фаза (P={p:.4f} ч, {tag})")
        plt.ylabel("редуцир. G")
        plt.title(f"({res['number']}) {res['name']}: P_{tag}={p:.4f} ч, A={res['amplitude']}m")
        plt.tight_layout()
        out = REPORTS / f"ast_{res['number']}_{tag}.png"
        plt.savefig(out, dpi=120)
        plt.close()


def main():
    n_targets = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    print(f"🪨 Небо: периоды астероидов (Gaia DR3) — {stamp}\n")
    REPORTS.mkdir(exist_ok=True)

    # 1. контроль конвейера — ВСЕ контроли, а не первый попавшийся
    n_ok = n_tot = 0
    for num, p_known in CONTROLS:
        try:
            jd, g, err = fetch_gaia(num)
        except Exception as e:
            print(f"КОНТРОЛЬ ({num}): ошибка запроса {type(e).__name__}")
            continue
        if len(jd) < MIN_POINTS:
            continue
        res = analyze(num, f"control-{num}", jd, g, err)
        p_lc = res.get("best_period_lc_h", 0)
        # какое отношение к истинному периоду показал пик LS
        rel = next((lbl for k, lbl in ((1.0, "P"), (0.5, "P/2"), (2.0, "2P"))
                    if p_lc and abs(p_lc - k * p_known) / (k * p_known) < 0.02), None)
        n_tot += 1
        n_ok += bool(rel)
        print(f"КОНТРОЛЬ ({num}): известный P_rot={p_known}ч; пик LS={p_lc}ч "
              f"(отн. {p_lc / p_known:.2f}); A={res.get('amplitude')}m; "
              f"margin={res.get('alias_margin')}; "
              f"{'✅ пик = ' + rel if rel else '❌ НЕ СОВПАЛО'}")
    frac = n_ok / n_tot if n_tot else 0.0
    control_ok = frac >= CONTROL_MIN_RECOVERED
    print(f"КОНТРОЛЬ ИТОГО: восстановлено {n_ok}/{n_tot} ({frac:.0%}); "
          f"{'✅ конвейер валиден' if control_ok else '❌ НЕ СОВПАЛО — конвейер не валидирован'}")
    if not control_ok:
        print("⚠️ Контроль не пройден — результатам ниже не доверять.\n"
              "   ИЗВЕСТНАЯ ПРОБЛЕМА (диагноз 2026-08-03): разреженный\n"
              "   ряд Gaia DR3 (25-60 транзитов за 3 года) не разводит семейство алиасов —\n"
              "   период восстанавливается примерно в половине случаев. Ждём переделки\n"
              "   (совместная\n"
              "   подгонка фазовой функции и сезонных нулей, эмпирическая FAP инъекциями,\n"
              "   плотный ряд ZTF для развязки).")
    print()

    # 2. цели из очереди
    state = json.loads(TARGETS.read_text(encoding="utf-8"))
    done_nums = {d["number"] for d in state.get("done", [])}
    # Очередь строилась по LCDB, замороженному на Oct 2023; проверка ssoCard
    # 2026-08-03 показала, что у 73 из 100 целей период уже опубликован
    # (Carry+2024 и др. — по тем же данным Gaia DR3). Их пропускаем.
    todo = [t for t in state["queue"]
            if t["number"] not in done_nums and t.get("period_published") is not True
            and not t.get("period_refs")][:n_targets]
    n_skipped = len([t for t in state["queue"]
                     if t["number"] not in done_nums and t.get("period_refs")])
    if n_skipped:
        print(f"(пропущено целей с уже опубликованным периодом: {n_skipped})\n")

    for tgt in todo:
        num, name = tgt["number"], tgt["name"]
        try:
            jd, g, err = fetch_gaia(num)
            res = analyze(num, name, jd, g, err)
        except Exception as e:
            res = {"number": num, "name": name, "status": f"error: {type(e).__name__}"}
        res["checked"] = stamp
        state.setdefault("done", []).append(res)
        line = (f"({num}) {name}: {res['status']}  "
                f"[точек {res.get('n_points')}, пик LS={res.get('best_period_lc_h')}ч, "
                f"P_spin={res.get('spin_period_h')}ч (из {res.get('spin_options_h')}), "
                f"A={res.get('amplitude')}m, margin={res.get('alias_margin')}, "
                f"FAP={res.get('peaks', [{}])[0].get('fap', '-'):.1e}]"
                if res.get("peaks") else f"({num}) {name}: {res['status']} [точек {res.get('n_points')}]")
        print(line)
        if res.get("status") == "CANDIDATE":
            r_, d_, a_ = fetch_ephem(num, jd)
            m_red, _ = reduce_mags(g, r_, d_, a_)
            plot_result(res, jd, g, err, m_red)
            print(f"   ✨ CANDIDATE: свёртки reports/ast_{num}_*.png; "
                  f"дальше: ssoCard/ADS перепроверка + Codex-рецензия")

        # Ряда Gaia одного мало: у него своё семейство алиасов, и «значимый»
        # пик регулярно оказывается не тем. Поэтому у всех целей с реальной
        # переменностью подтягиваем ZTF и требуем совпадения двух независимых
        # рядов (импорт внутри — combine_periods сам импортирует этот модуль).
        if res.get("status") in ("CANDIDATE", "weak-candidate"):
            try:
                from combine_periods import analyze as cross_check
                cross = cross_check(num)
                if cross:
                    res["joint_period_h"] = cross["joint_period_h"]
                    res["joint_margin"] = cross["joint_margin"]
                    res["cross_top_joint_h"] = [round(p, 4) for p, _ in cross["top_joint"][:3]]
                    # Вердикт — по пику ПРОИЗВЕДЕНИЯ периодограмм. Порог отрыва
                    # 1.5 взят по двум объектам с опубликованным периодом:
                    # (объект X) отрыв 4.5x, (21930) 1.16x — оба верны, так что
                    # ниже порога результат не отбрасываем, а помечаем слабым.
                    if cross["joint_margin"] >= 1.5:
                        res["status"] = "CANDIDATE-crossvalidated"
                        print(f"   ✅ два ряда сходятся: P={cross['joint_period_h']}ч "
                              f"(или вдвое больше), отрыв {cross['joint_margin']}×")
                    else:
                        res["status"] = "cross-weak"
                        print(f"   ~ два ряда сходятся слабо: P={cross['joint_period_h']}ч, "
                              f"отрыв всего {cross['joint_margin']}× — нужен ещё ряд")
            except Exception as e:
                print(f"   кросс-проверка ZTF не удалась: {type(e).__name__}: {e}")

    TARGETS.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nобработано целей: {len(todo)}; всего done: {len(state.get('done', []))}/100")


if __name__ == "__main__":
    main()
