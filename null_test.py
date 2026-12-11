#!/usr/bin/env python3
"""Nebo: нулевой тест согласия двух рядов (Gaia × ZTF).

Зачем. Вердикт «два независимых ряда сошлись» стоит ровно столько, сколько
стоит вероятность сойтись случайно. У редкого ряда Gaia (25-60 транзитов)
периодограмма — густой лес почти равных пиков: у (объект X) собственный отрыв
Gaia всего 1.05×, то есть сама она между 58.5ч и 53.7ч не выбирает. Тогда
совпадение её лидера с лидером ZTF может быть удачей, а не физикой.

Метод. Нулевая гипотеза: общего периода нет. Перемешиваем значения ОДНОГО ряда
по его же моментам (времена и оконная функция сохраняются, связь «яркость-фаза»
разрушается), заново считаем произведение периодограмм и смотрим на отрыв
главного пика. Доля перемешиваний, где отрыв дотянул до наблюдённого, и есть
эмпирическая вероятность случайного согласия.

Это тот самый пункт из рецензии Codex 2026-08-03 («эмпирическая FAP инъекциями
и нулевыми симуляциями»), который тогда ушёл в очередь.

Запуск: python null_test.py <номер> [N_перемешиваний]
"""

import sys

import numpy as np

import warnings
warnings.filterwarnings("ignore")

from astropy.timeseries import LombScargle, LombScargleMultiband  # noqa: E402

from combine_periods import common_grid, peaks_of  # noqa: E402
from run_asteroids import fetch_gaia, fetch_ephem, reduce_mags, MIN_POINTS  # noqa: E402
from ztf_asteroid import fetch_ztf, summarize, FID_NAME  # noqa: E402
from run_ztf_periods import reduce_ztf  # noqa: E402


def joint_margin(pg, pz, freq):
    """Отрыв главного пика произведения от второго независимого."""
    joint = (pg / pg.max()) * (pz / pz.max())
    top = peaks_of(freq, joint)
    if len(top) < 2:
        return float("inf"), top[0][0] if top else None
    best = top[0]
    alt = next((q for q in top[1:] if abs(q[0] - best[0]) / best[0] > 0.05), None)
    return (best[1] / alt[1] if alt else float("inf")), best[0]


def run(number, n_shuffle=200, days_back=200, seed=7):
    freq = common_grid(1200.0)

    jd, g, err = fetch_gaia(number)
    if len(jd) < MIN_POINTS:
        print(f"Gaia: {len(jd)} транзитов — мало, тест невозможен")
        return
    r, delta, alpha = fetch_ephem(number, jd)
    m_gaia, _ = reduce_mags(g, r, delta, alpha)
    t_gaia = jd - jd[0]
    pg = LombScargle(t_gaia, m_gaia, err).power(freq)

    # Ряд ZTF берём оттуда же, откуда его берёт конвейер: Fink, лучшая
    # оппозиция. Иначе тест проверял бы не тот ряд, по которому вынесен вердикт.
    try:
        from fink_asteroid import fetch_fink, best_apparition, summarize_fink
        d = fetch_fink(number, verbose=False)
        if len(d["mjd"]) >= MIN_POINTS:
            d, _ = best_apparition(d, verbose=False)
        if len(d["mjd"]) < MIN_POINTS:
            raise RuntimeError("мало точек")
        print(f"  {summarize_fink(d)}")
    except Exception:
        d = fetch_ztf(number, days_back=days_back, verbose=False)
        print(f"  {summarize(d)}")
    m_ztf, _, _ = reduce_ztf(d)
    t_ztf = d["mjd"] - d["mjd"][0]
    bands = np.array([FID_NAME.get(f, str(f)) for f in d["fid"]])
    pz = LombScargleMultiband(t_ztf, m_ztf, bands, dy=d["err"],
                              nterms_base=2, nterms_band=0).power(freq)

    obs_margin, obs_p = joint_margin(pg, pz, freq)
    print(f"  наблюдённое согласие: P={obs_p:.4f}ч, отрыв {obs_margin:.2f}×")

    rng = np.random.default_rng(seed)
    margins, periods = [], []
    for i in range(n_shuffle):
        # перемешиваем ZTF: моменты и оконная функция те же, физика разрушена
        idx = rng.permutation(len(m_ztf))
        pz_null = LombScargleMultiband(t_ztf, m_ztf[idx], bands, dy=d["err"][idx],
                                       nterms_base=2, nterms_band=0).power(freq)
        m, p = joint_margin(pg, pz_null, freq)
        margins.append(m)
        periods.append(p)
        if (i + 1) % 25 == 0:
            print(f"    {i + 1}/{n_shuffle}: медиана отрыва {np.median(margins):.2f}×, "
                  f"максимум {np.max(margins):.2f}×")
    margins = np.array(margins)
    n_ge = int((margins >= obs_margin).sum())
    print(f"\n  перемешиваний с отрывом >= наблюдённого ({obs_margin:.2f}×): "
          f"{n_ge}/{n_shuffle} = {n_ge / n_shuffle:.1%}")
    print(f"  распределение случайного отрыва: медиана {np.median(margins):.2f}×, "
          f"90-й процентиль {np.percentile(margins, 90):.2f}×, "
          f"максимум {np.max(margins):.2f}×")
    # Попадал ли случайный лидер в тот же период — вторая, более строгая мера
    near = int(sum(1 for p in periods if p and abs(p - obs_p) / obs_p < 0.03))
    print(f"  случайный лидер попал в тот же период (±3%): {near}/{n_shuffle}")
    return {"obs_margin": obs_margin, "obs_period_h": obs_p,
            "p_value": n_ge / n_shuffle, "same_period": near / n_shuffle}


if __name__ == "__main__":
    num = int(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    print(f"=== ({num}) нулевой тест согласия Gaia × ZTF, {n} перемешиваний ===")
    run(num, n)
