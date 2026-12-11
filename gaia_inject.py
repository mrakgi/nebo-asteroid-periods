"""Инъекция сигнала в РЕАЛЬНУЮ выборку транзитов Gaia (требование Codex 10.08.2026).

Вопрос: способна ли выборка Gaia данного объекта вообще восстановить сигнал с
характеристиками, которые мы видим в ZTF? Если нет — низкий процентиль Gaia на нашем
периоде неинформативен, и «не подтверждён вторым рядом» надо читать как «второй ряд
слеп», а не как «второй ряд против».

Запуск: python gaia_inject.py <номер> <P1> [<P2> ...] [--amp A] [--n N]
"""
import sys
from pathlib import Path
import numpy as np
from astropy.timeseries import LombScargle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_asteroids import fetch_gaia, fetch_ephem, reduce_mags
import combine_periods as cp

RTOL = 0.02


def in_family(p, p_true, rtol=RTOL):
    return any(abs(p - p_true * m) <= rtol * p_true * m for m in (0.5, 1.0, 2.0))


def main():
    args = [a for a in sys.argv[1:]]
    amp, ntrial = 0.21, 24
    if "--amp" in args:
        i = args.index("--amp"); amp = float(args[i + 1]); del args[i:i + 2]
    if "--n" in args:
        i = args.index("--n"); ntrial = int(args[i + 1]); del args[i:i + 2]
    number = int(args[0])
    periods = [float(x) for x in args[1:]]

    jd, g, err = fetch_gaia(number)
    r, delta, alpha = fetch_ephem(number, jd)
    t = jd - jd[0]
    base = t[-1]
    freq = cp.common_grid(base)
    print(f"=== ({number}) Gaia: {len(jd)} транзитов, база {base:.0f} сут, "
          f"σ={np.median(err):.3f}; инъекция A={amp}m, {ntrial} реализаций ===")

    rng = np.random.default_rng(20260810 + number)
    for p_true in periods:
        hits, leaders = 0, []
        for _ in range(ntrial):
            ph = 2 * np.pi * t * 24.0 / p_true + rng.uniform(0, 2 * np.pi)
            sig = 0.5 * amp * np.sin(2 * ph) + 0.12 * amp * np.sin(ph)
            gg = g + sig - np.median(sig) + rng.normal(0.0, err)
            m_red, _ = reduce_mags(gg, r, delta, alpha)
            power = LombScargle(t, m_red, err).power(freq)
            p_lead = 24.0 / freq[int(np.argmax(power))]
            leaders.append(p_lead)
            if in_family(p_lead, p_true):
                hits += 1
        lead = np.array(leaders)
        print(f"  P={p_true:8.3f}ч -> восстановлено {hits}/{ntrial} "
              f"= {100.0 * hits / ntrial:.0f}%; медиана лидера {np.median(lead):.3f}ч")

    # нулевая инъекция — только реальный ряд + шум
    for p_true in periods:
        null_hits = 0
        for _ in range(ntrial):
            gg = g + rng.normal(0.0, err)
            m_red, _ = reduce_mags(gg, r, delta, alpha)
            power = LombScargle(t, m_red, err).power(freq)
            if in_family(24.0 / freq[int(np.argmax(power))], p_true):
                null_hits += 1
        print(f"  нулевая инъекция вокруг {p_true:.3f}ч: ложных {null_hits}/{ntrial}")


if __name__ == "__main__":
    main()
