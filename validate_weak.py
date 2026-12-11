#!/usr/bin/env python3
"""Ручная валидация одного weak-кандидата (шаг 3 ежедневного прогона «Небо»).

Строит фазовые свёртки (P_lc и P_spin), проверяет устойчивость периода:
  - выбросы (сигма-клиппинг 3σ по остаткам 2-гармонической модели),
  - половинки ряда и сезоны (независимые периодограммы),
  - джекнайф по случайным 80% точек,
  - альтернативные пики и их разнесённость.
Пишет manual_check в state/asteroid_targets.json.

Запуск: python validate_weak.py <номер> [ok|reject:<причина>]
        (без второго аргумента — только отчёт, state не трогает)
"""

import json
import sys
from pathlib import Path

import numpy as np
import warnings

warnings.filterwarnings("ignore")

from astropy.timeseries import LombScargle  # noqa: E402

from run_asteroids import (  # noqa: E402
    TARGETS, REPORTS, PERIOD_MIN_H, PERIOD_MAX_H,
    fetch_gaia, fetch_ephem, reduce_mags, two_harm_amplitude, suspicious_period,
)


def periodogram(t_days, m, err, spp=12):
    ls = LombScargle(t_days, m, err)
    freq, power = ls.autopower(minimum_frequency=24.0 / PERIOD_MAX_H,
                               maximum_frequency=24.0 / PERIOD_MIN_H,
                               samples_per_peak=spp)
    i = int(np.argmax(power))
    return ls, freq, power, 24.0 / freq[i], float(power[i])


def close(p1, p2, tol=0.03):
    """Совпадение с точностью tol с учётом гармоник 1:2 и 2:1."""
    return min(abs(p1 - p2), abs(p1 - 2 * p2), abs(2 * p1 - p2)) / p2 < tol


def main():
    number = int(sys.argv[1])
    verdict = sys.argv[2] if len(sys.argv) > 2 else None

    state = json.loads(TARGETS.read_text(encoding="utf-8"))
    rec = next(d for d in state["done"] if d["number"] == number)
    name = rec["name"]
    p_lc0 = rec["best_period_lc_h"]
    print(f"=== ({number}) {name}: валидация weak-кандидата ===")
    print(f"из прогона: P_lc={p_lc0}ч, P_spin={rec['spin_period_h']}ч, "
          f"A={rec['amplitude']}m, точек {rec['n_points']}, FAP={rec['peaks'][0]['fap']:.2g}")

    jd, g, err = fetch_gaia(number)
    r, delta, alpha = fetch_ephem(number, jd)
    m_red, beta = reduce_mags(g, r, delta, alpha)
    t_days = jd - jd[0]
    print(f"ряд: {len(jd)} точек, база {t_days[-1]:.1f} дн, "
          f"beta={beta:.4f} m/deg, alpha {alpha.min():.1f}..{alpha.max():.1f}°, "
          f"med_err={np.median(err):.3f}m, размах m_red={m_red.max()-m_red.min():.3f}m")

    ls, freq, power, p_best, pw = periodogram(t_days, m_red, err)
    print(f"полный ряд: P_lc={p_best:.4f}ч (power={pw:.3f}, "
          f"FAP={ls.false_alarm_probability(pw):.2g})"
          f"{' ⚠ ' + suspicious_period(p_best) if suspicious_period(p_best) else ''}")

    # --- выбросы: сигма-клиппинг по остаткам 2-гарм. модели ---
    phase = (t_days * 24.0 / p_best) % 1.0
    amp, coef = two_harm_amplitude(phase, m_red)
    X = np.vstack([np.ones_like(phase), np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase),
                   np.sin(4 * np.pi * phase), np.cos(4 * np.pi * phase)]).T
    resid = m_red - X @ coef
    sd = np.std(resid)
    keep = np.abs(resid) < 3 * sd
    print(f"амплитуда 2-гарм.: {amp:.3f}m; scatter остатков {sd:.3f}m "
          f"(= {sd/np.median(err):.1f}× med_err); выбросов >3σ: {(~keep).sum()}")
    if (~keep).sum():
        _, _, _, p_clip, pw_c = periodogram(t_days[keep], m_red[keep], err[keep])
        print(f"  без выбросов: P_lc={p_clip:.4f}ч — "
              f"{'✅ тот же' if close(p_clip, p_best) else '❌ ДРУГОЙ'}")
    else:
        p_clip = p_best

    # --- половинки ряда ---
    half = len(jd) // 2
    for lbl, sl in (("1-я половина", slice(0, half)), ("2-я половина", slice(half, None))):
        _, _, _, p_h, pw_h = periodogram(t_days[sl], m_red[sl], err[sl], spp=8)
        print(f"  {lbl} ({sl.stop or len(jd)-half} точек, "
              f"{t_days[sl][-1]-t_days[sl][0]:.0f} дн): P_lc={p_h:.4f}ч — "
              f"{'✅ совпало' if close(p_h, p_best) else '❌ не совпало'}")

    # --- сезоны (разрывы в ряду > 60 дней) ---
    gaps = np.where(np.diff(t_days) > 60)[0]
    bounds = [0] + list(gaps + 1) + [len(t_days)]
    seasons = [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b - a >= 10]
    print(f"сезонов (разрыв >60д, ≥10 точек): {len(seasons)}")
    for a, b in seasons:
        _, _, _, p_s, _ = periodogram(t_days[a:b], m_red[a:b], err[a:b], spp=8)
        print(f"  сезон {a}:{b} ({b-a} точек, {t_days[b-1]-t_days[a]:.0f} дн): "
              f"P_lc={p_s:.4f}ч — {'✅' if close(p_s, p_best) else '❌'}")

    # --- джекнайф: 200 случайных подвыборок по 80% точек ---
    rng = np.random.default_rng(20260803)
    hits, ps = 0, []
    for _ in range(200):
        idx = np.sort(rng.choice(len(jd), size=int(0.8 * len(jd)), replace=False))
        _, _, _, p_j, _ = periodogram(t_days[idx], m_red[idx], err[idx], spp=8)
        ps.append(p_j)
        hits += close(p_j, p_best)
    print(f"джекнайф 80%×200: тот же период в {hits/2:.0f}% выборок, "
          f"медиана P={np.median(ps):.3f}ч, разброс {np.percentile(ps,16):.3f}..{np.percentile(ps,84):.3f}ч")

    # --- топ-пики полного ряда ---
    order = np.argsort(power)[::-1]
    tops = []
    for i in order[:2000]:
        p_h = 24.0 / freq[i]
        if any(abs(p_h - q) / q < 0.02 for q in tops):
            continue
        tops.append(p_h)
        if len(tops) >= 6:
            break
    print("топ-пики: " + ", ".join(f"{p:.3f}ч" for p in tops))

    # --- покрытие фазы ---
    for factor, tag in ((1, "lc"), (2, "spin")):
        ph = (t_days * 24.0 / (p_best * factor)) % 1.0
        h, _ = np.histogram(ph, bins=10, range=(0, 1))
        print(f"покрытие фазы {tag} (10 бинов): {list(h)} — пустых {int((h==0).sum())}")

    # --- графики ---
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    REPORTS.mkdir(exist_ok=True)
    outs = []
    for factor, tag in ((1, "lc"), (2, "spin")):
        p = p_best * factor
        ph = (t_days * 24.0 / p) % 1.0
        plt.figure(figsize=(7, 4))
        plt.errorbar(ph, m_red, yerr=err, fmt=".", ms=5, alpha=.75)
        pg = np.linspace(0, 1, 200)
        Xg = np.vstack([np.ones_like(pg), np.sin(2*np.pi*pg), np.cos(2*np.pi*pg),
                        np.sin(4*np.pi*pg), np.cos(4*np.pi*pg)]).T
        cf = np.linalg.lstsq(np.vstack([np.ones_like(ph), np.sin(2*np.pi*ph), np.cos(2*np.pi*ph),
                                        np.sin(4*np.pi*ph), np.cos(4*np.pi*ph)]).T, m_red, rcond=None)[0]
        plt.plot(pg, Xg @ cf, "-", lw=1.2, color="crimson")
        plt.gca().invert_yaxis()
        plt.xlabel(f"фаза (P={p:.4f} ч, {tag})")
        plt.ylabel("редуцир. G")
        plt.title(f"({number}) {name}: P_{tag}={p:.4f} ч, A={amp:.3f}m, n={len(jd)}")
        plt.tight_layout()
        out = REPORTS / f"ast_{number}_{tag}.png"
        plt.savefig(out, dpi=120)
        plt.close()
        outs.append(str(out))
    # периодограмма
    plt.figure(figsize=(7, 3.5))
    plt.plot(24.0 / freq, power, lw=.7)
    plt.xscale("log")
    plt.xlabel("период кривой, ч")
    plt.ylabel("LS power")
    plt.title(f"({number}) {name}: периодограмма")
    plt.tight_layout()
    out = REPORTS / f"ast_{number}_ls.png"
    plt.savefig(out, dpi=120)
    plt.close()
    outs.append(str(out))
    print("графики: " + ", ".join(outs))

    if verdict:
        rec["manual_check"] = verdict
        TARGETS.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\nmanual_check = {verdict!r} записан в state")


if __name__ == "__main__":
    main()
