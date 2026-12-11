# -*- coding: utf-8 -*-
"""Сквозная ложная тревога по ОДНОМУ ряду ZTF (когда Gaia недоступна).

Вариант joint_fap.py для кандидатов CANDIDATE-ztf: второго ряда нет, поэтому
статистика одномерная — мощность лидера, выбранного шумом по всему диапазону
2-100 ч. Вопрос тот же: как часто чистый шум на реальных моментах даёт лидера
с мощностью не ниже наблюдённой.

Запуск: python ztf_fap.py <номер> [n_реализаций] [n_процессов]
"""
import os
import sys
import multiprocessing as mp

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BETA0 = 0.04
_CTX = {}


def _load(number):
    import fink_asteroid as fa
    import run_ztf_periods as rz

    d = fa.fetch_fink(number, verbose=False)
    d, _info = fa.best_apparition(d, verbose=False)
    return {
        "d": d,
        "mjd": np.asarray(d["mjd"], float),
        "err": np.asarray(d["err"], float),
        "fid": np.asarray(d["fid"]),
        "dist": np.asarray(d["r"], float) * np.asarray(d["delta"], float),
        "alpha": np.asarray(d["alpha"], float),
        "rz": rz,
    }


def _one(seed):
    c = _CTX
    rng = np.random.default_rng(seed)
    rz = c["rz"]
    mag = (17.0 + 5 * np.log10(c["dist"]) + BETA0 * c["alpha"]
           + rng.normal(0.0, c["err"]))
    dd = dict(c["d"])
    dd["mag"] = mag
    m_red, _b, _f = rz.reduce_ztf(dd)
    _ls, fr, pw = rz.multiband_ls(c["mjd"], m_red, c["err"], c["fid"])
    i = int(np.argmax(pw))
    return float(pw[i]), 24.0 / fr[i]


def _init(number):
    _CTX.update(_load(number))


def cp_upper(k, n):
    """Верхняя 95%-я граница Клоппера-Пирсона."""
    if k >= n:
        return 1.0
    return stats.beta.ppf(0.95, k + 1, n - k)


def main():
    number = int(sys.argv[1])
    ntrial = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    nproc = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, (os.cpu_count() or 4) - 2)

    ctx = _load(number)
    _CTX.update(ctx)
    rz = ctx["rz"]
    m_red, _b, _f = rz.reduce_ztf(ctx["d"])
    _ls, fr, pw = rz.multiband_ls(ctx["mjd"], m_red, ctx["err"], ctx["fid"])
    i = int(np.argmax(pw))
    pow_obs, p_obs = float(pw[i]), 24.0 / fr[i]
    print(f"=== ({number}) сквозная FAP по одному ряду ZTF ===")
    print(f"  точек {len(ctx['mjd'])}; наблюдённый лидер {p_obs:.4f} ч, мощность {pow_obs:.4f}")
    print(f"  реализаций {ntrial}, процессов {nproc}")
    sys.stdout.flush()

    with mp.Pool(nproc, initializer=_init, initargs=(number,)) as pool:
        res = pool.map(_one, range(ntrial), chunksize=8)
    pows = np.array([r[0] for r in res])
    leads = np.array([r[1] for r in res])

    k = int((pows >= pow_obs).sum())
    up = cp_upper(k, ntrial)
    print(f"  максимум мощности шума {pows.max():.4f} (медиана {np.median(pows):.4f})")
    print(f"  шум дотянул до наблюдённой мощности: {k}/{ntrial} = {100*k/ntrial:.3f}%")
    print(f"  верхняя 95%-я граница Клоппера-Пирсона: {100*up:.3f}%")
    fam = np.array([min(abs(l * m - p_obs) / p_obs for m in (0.5, 1.0, 2.0)) < 0.02
                    for l in leads])
    print(f"  лидер шума попал в семью наблюдённого периода: {int(fam.sum())}/{ntrial} "
          f"= {100*fam.mean():.2f}% (позиция, не мощность)")


if __name__ == "__main__":
    mp.freeze_support()
    main()
