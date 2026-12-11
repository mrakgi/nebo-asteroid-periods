#!/usr/bin/env python3
"""Nebo: периоды вращения астероидов по фотометрии ZTF (через ALeRCE).

Зачем ZTF, если есть Gaia: калибровка 2026-08-03 показала, что по Gaia DR3
период восстанавливается лишь у 11/20 астероидов с известным периодом —
25-60 транзитов за 3 года не разводят семейство алиасов. ZTF даёт ряд за одну
оппозицию (фиксированный аспект, десятки ночей) — именно это и нужно.

Конвейер:
  ztf_asteroid.fetch_ztf -> (mjd, mag, sigma, фильтр g/r/i) + r, delta, alpha
  -> редукция: m = mag - 5log10(r*Delta), затем СОВМЕСТНАЯ МНК-подгонка
     нуля каждого фильтра и линейного фазового наклона beta (цвет астероида
     и фазовая функция снимаются одной матрицей, а не последовательно)
  -> LombScargleMultiband (общая форма кривой, свои нули у полос), 2-100 ч
  -> проверки: отрыв главного пика (alias_margin), воспроизводимость по
     половинам и по ночным блокам, покрытие фазы, амплитуда против шума.

Запуск:
  python run_ztf_periods.py control [N]   — контроль на астероидах с известным
                                            периодом (LCDB U=3), N штук
  python run_ztf_periods.py <номер> [...] — конкретные цели
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import warnings
warnings.filterwarnings("ignore")

from astropy.timeseries import LombScargleMultiband  # noqa: E402

from ztf_asteroid import fetch_ztf, summarize, FID_NAME  # noqa: E402

HERE = Path(__file__).parent
REPORTS = HERE / "reports"
STATE = HERE / "state" / "ztf_periods.json"

PERIOD_MIN_H, PERIOD_MAX_H = 2.0, 100.0
MIN_POINTS = 25
MIN_NIGHTS = 8
# Калибровка на 6 астероидах с известным периодом (контроль 2026-08-03):
# восстановлено 5/6 = 83% (у Gaia было 55%). Решающим оказалось ЧИСЛО НОЧЕЙ:
# при >=25 ночей верны 4/4, оба промаха/сомнительных — при 16 ночах.
# Отрыв главного пика (alias_margin) для ZTF НЕ работает: на верных ответах он
# 1.03-1.17 (суточная каденция всегда рождает пики-близнецы), поэтому порог
# 1.5, откалиброванный на Gaia, отбраковывал ВСЕ верные детекции.
NIGHTS_TRUSTED = 25


def reduce_ztf(d):
    """m_red и beta: нули полос и фазовый наклон подгоняются совместно."""
    m = d["mag"] - 5 * np.log10(d["r"] * d["delta"])
    fids = sorted(set(d["fid"]))
    cols = [(d["fid"] == f).astype(float) for f in fids] + [d["alpha"]]
    X = np.vstack(cols).T
    W = 1.0 / d["err"]
    coef, *_ = np.linalg.lstsq(X * W[:, None], m * W, rcond=None)
    return m - X @ coef, float(coef[-1]), fids


def night_blocks(mjd):
    """Номер ночи для каждой точки (ночь = сутки со сдвигом на полдня)."""
    return np.floor(mjd - 0.5).astype(int)


def multiband_ls(t_days, m, err, bands):
    ls = LombScargleMultiband(t_days, m, bands, dy=err, nterms_base=2, nterms_band=0)
    freq, power = ls.autopower(minimum_frequency=24.0 / PERIOD_MAX_H,
                               maximum_frequency=24.0 / PERIOD_MIN_H,
                               samples_per_peak=10)
    return ls, freq, power


def top_peaks(freq, power, n=5, sep=0.05):
    out = []
    for i in np.argsort(power)[::-1]:
        p_h = 24.0 / freq[i]
        if any(abs(p_h - q[0]) / q[0] < sep for q in out):
            continue
        out.append((float(p_h), float(power[i])))
        if len(out) >= n:
            break
    return out


def two_harm(phase, m, err):
    X = np.vstack([np.ones_like(phase),
                   np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase),
                   np.sin(4 * np.pi * phase), np.cos(4 * np.pi * phase)]).T
    W = 1.0 / err
    cf, *_ = np.linalg.lstsq(X * W[:, None], m * W, rcond=None)
    model = X @ cf
    return model.max() - model.min(), cf, m - model


def analyze_ztf(number, name="", days_back=200, verbose=True, max_age_days=None,
                data=None, summary=None):
    """Периодограмма ряда ZTF.

    `data`/`summary` позволяют подсунуть уже собранный ряд из другого источника
    (с 2026-08-05 первичный — Fink, см. `fink_asteroid.py`): формат словаря
    одинаковый, поэтому вся математика ниже общая и не зависит от того, кто
    принёс точки.
    """
    res = {"number": number, "name": name}
    if data is not None:
        d = data
        res["ztf_summary"] = summary or ""
        res["source"] = d.get("source", "?")
    else:
        kw = {} if max_age_days is None else {"max_age_days": max_age_days}
        d = fetch_ztf(number, days_back=days_back, verbose=verbose, **kw)
        res["ztf_summary"] = summarize(d)
        res["source"] = "alerce"
        if verbose:
            print("  " + res["ztf_summary"])
    n = len(d.get("mjd", []))
    res["n_points"] = int(n)
    if n < MIN_POINTS:
        res["status"] = "few-points"
        return res, d
    nights = night_blocks(d["mjd"])
    res["n_nights"] = int(len(set(nights)))
    if res["n_nights"] < MIN_NIGHTS:
        res["status"] = "few-nights"
        return res, d

    m_red, beta, fids = reduce_ztf(d)
    res["beta"] = round(beta, 4)
    res["bands"] = [FID_NAME.get(f, str(f)) for f in fids]
    res["alpha_range"] = [round(float(d["alpha"].min()), 1), round(float(d["alpha"].max()), 1)]

    t = d["mjd"] - d["mjd"][0]
    bands = np.array([FID_NAME.get(f, str(f)) for f in d["fid"]])
    ls, freq, power = multiband_ls(t, m_red, d["err"], bands)
    peaks = top_peaks(freq, power)
    p_lc, pw = peaks[0]
    alt = next((q for q in peaks[1:] if abs(q[0] - p_lc) / p_lc > 0.05), None)
    res["peaks_h"] = [round(p, 4) for p, _ in peaks]
    res["best_period_lc_h"] = round(p_lc, 4)
    res["alias_margin"] = round(pw / alt[1], 3) if alt else None

    phase = (t * 24.0 / p_lc) % 1.0
    amp, cf, resid = two_harm(phase, m_red, d["err"])
    pow_h1 = cf[1] ** 2 + cf[2] ** 2
    pow_h2 = cf[3] ** 2 + cf[4] ** 2
    frac2 = float(pow_h2 / (pow_h1 + pow_h2)) if (pow_h1 + pow_h2) > 0 else 0.0
    res["amplitude"] = round(float(amp), 3)
    res["median_err"] = round(float(np.median(d["err"])), 3)
    res["resid_sd"] = round(float(np.std(resid)), 3)
    res["second_harm_frac"] = round(frac2, 3)
    res["spin_period_h"] = round(p_lc if frac2 > 0.5 else p_lc * 2, 4)
    res["spin_options_h"] = [round(p_lc, 4), round(p_lc * 2, 4)]

    # воспроизводимость: половины ряда по НОЧАМ (не по точкам)
    un = np.array(sorted(set(nights)))
    mid = un[len(un) // 2]
    halves = []
    for sel in (nights <= mid, nights > mid):
        if sel.sum() < MIN_POINTS // 2:
            continue
        _, f2, p2 = multiband_ls(t[sel], m_red[sel], d["err"][sel], bands[sel])
        halves.append(round(float(24.0 / f2[int(np.argmax(p2))]), 4))
    res["half_periods_h"] = halves
    ok = lambda x: min(abs(x - p_lc), abs(x - 2 * p_lc), abs(2 * x - p_lc)) / p_lc < 0.03
    res["reproduced"] = bool(len(halves) == 2 and all(ok(x) for x in halves))

    # покрытие фазы на периоде вращения
    ph_spin = (t * 24.0 / res["spin_period_h"]) % 1.0
    hist, _ = np.histogram(ph_spin, bins=10, range=(0, 1))
    res["empty_phase_bins"] = int((hist == 0).sum())

    significant = amp > 3 * res["median_err"]
    trusted = res["n_nights"] >= NIGHTS_TRUSTED
    if significant and trusted and res["reproduced"] and res["empty_phase_bins"] <= 1:
        res["status"] = "CANDIDATE"
    elif significant and trusted:
        res["status"] = "weak-candidate"
    elif significant:
        res["status"] = "few-nights-signal"   # сигнал есть, ночей мало — не верить
    else:
        res["status"] = "no-signal"
    return res, d


def plot(res, d, m_red=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if m_red is None:
        m_red, _, _ = reduce_ztf(d)
    t = d["mjd"] - d["mjd"][0]
    REPORTS.mkdir(exist_ok=True)
    colors = {"g": "tab:green", "r": "tab:red", "i": "tab:purple"}
    for factor, tag in ((1, "lc"), (2, "spin")):
        p = res["best_period_lc_h"] * factor
        ph = (t * 24.0 / p) % 1.0
        plt.figure(figsize=(7, 4))
        for f in sorted(set(d["fid"])):
            s = d["fid"] == f
            b = FID_NAME.get(f, str(f))
            plt.errorbar(ph[s], m_red[s], yerr=d["err"][s], fmt=".", ms=6, alpha=.8,
                         color=colors.get(b, "gray"), label=f"ZTF {b}")
        plt.gca().invert_yaxis()
        plt.xlabel(f"фаза (P={p:.4f} ч, {tag})")
        plt.ylabel("редуцир. mag")
        plt.legend(fontsize=8)
        plt.title(f"({res['number']}) {res.get('name','')}: P_{tag}={p:.4f} ч, "
                  f"A={res['amplitude']}m, n={res['n_points']}")
        plt.tight_layout()
        plt.savefig(REPORTS / f"ztf_{res['number']}_{tag}.png", dpi=120)
        plt.close()


def main():
    args = sys.argv[1:] or ["control", "8"]
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    print(f"🔭 Небо: периоды астероидов по ZTF — {stamp}\n")

    if args[0] == "control":
        from select_asteroid_targets import parse_lcdb, SRC
        n_want = int(args[1]) if len(args) > 1 else 8
        rows = []
        for r in parse_lcdb(Path(SRC)):
            if r["U"] != "3" or not r["period_lcdb"]:
                continue
            try:
                p = float(r["period_lcdb"])
            except ValueError:
                continue
            if 2.5 <= p <= 30 and 11.0 <= r["H"] <= 14.0:
                rows.append((r["number"], r["name"], p, r["H"]))
        rng = np.random.default_rng(11)
        pick = [rows[i] for i in rng.choice(len(rows), size=min(n_want * 3, len(rows)),
                                            replace=False)]
        n_ok = n_tot = 0
        for num, name, p_known, H in pick:
            if n_tot >= n_want:
                break
            print(f"({num}) {name} H={H:.1f}, LCDB P_rot={p_known}ч:")
            try:
                res, d = analyze_ztf(num, name)
            except Exception as e:
                print(f"  ошибка {type(e).__name__}: {e}\n")
                continue
            if res["status"] in ("few-points", "few-nights"):
                print(f"  {res['status']} — не в счёт\n")
                continue
            n_tot += 1
            p_ls = res["best_period_lc_h"]
            rel = next((lbl for k, lbl in ((1.0, "P"), (0.5, "P/2"), (2.0, "2P"))
                        if abs(p_ls - k * p_known) / (k * p_known) < 0.02), None)
            n_ok += bool(rel)
            print(f"  пик LS={p_ls}ч (отн. {p_ls / p_known:.2f}), A={res['amplitude']}m, "
                  f"margin={res['alias_margin']}, ночей={res['n_nights']}, "
                  f"repro={res['reproduced']}, статус={res['status']} "
                  f"{'✅ ' + rel if rel else '❌'}\n")
        print(f"КОНТРОЛЬ ZTF ИТОГО: восстановлено {n_ok}/{n_tot} "
              f"({n_ok / max(n_tot, 1):.0%})")
        return

    out = []
    for a in args:
        num = int(a)
        print(f"({num}):")
        res, d = analyze_ztf(num)
        print(f"  {res['status']}: пик LS={res.get('best_period_lc_h')}ч, "
              f"P_spin={res.get('spin_period_h')}ч, A={res.get('amplitude')}m, "
              f"margin={res.get('alias_margin')}, ночей={res.get('n_nights')}, "
              f"repro={res.get('reproduced')}, пустых фазовых бинов="
              f"{res.get('empty_phase_bins')}\n")
        if res.get("n_points", 0) >= MIN_POINTS and res.get("best_period_lc_h"):
            plot(res, d)
        res["checked"] = stamp
        out.append(res)
    if out:
        STATE.parent.mkdir(exist_ok=True)
        old = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else []
        STATE.write_text(json.dumps(old + out, ensure_ascii=False, indent=1),
                         encoding="utf-8")
        print(f"записано в {STATE}")


if __name__ == "__main__":
    main()
