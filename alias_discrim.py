# -*- coding: utf-8 -*-
"""Разделение членов суточной гребёнки: какая гипотеза породила данные.

Требование Codex-рецензии 15.08.2026 по (объект X), пункт 3. Инъекции вида
"вложили период P — вернулся период P" отвечают лишь на вопрос различимости
моделей при данной каденции. Настоящий вопрос — какая из конкурирующих гипотез
породила НАБЛЮДАЕМЫЙ ряд. Статистика:

    D_i = chi2(P_i) - chi2(P_0),  P_0 = период-кандидат

Для каждой гипотезы H_j (вложен период P_j с подогнанной по данным формой)
строим распределение D_i и смотрим, в чьё распределение попадает наблюдённое D.

Шум берётся НЕ гауссовым: остатки лучшей модели пересэмплируются БЛОКАМИ ПО
НОЧАМ (ночь — естественный блок корреляции, общая калибровка кадра), как того
требует рецензия.

Запуск: python alias_discrim.py <номер> <P0> <P1> [P2 ...] [--n N]
"""
import sys
import os

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fink_asteroid as fa           # noqa: E402
import run_ztf_periods as rz         # noqa: E402

NTERMS = 2


def design(mjd, fid, alpha, period_h, nterms=NTERMS):
    cols = [(fid == v).astype(float) for v in np.unique(fid)]
    cols.append(alpha)
    ph = 2 * np.pi * (mjd * 24.0 / period_h)
    for k in range(1, nterms + 1):
        cols += [np.cos(k * ph), np.sin(k * ph)]
    return np.vstack(cols).T


def fit(mjd, mag, err, fid, alpha, period_h):
    A = design(mjd, fid, alpha, period_h)
    w = 1.0 / err
    coef, *_ = np.linalg.lstsq(A * w[:, None], mag * w, rcond=None)
    model = A @ coef
    r = (mag - model) * w
    return float(r @ r), model, coef


def main():
    argv = sys.argv[1:]
    ntrial = 400
    if "--n" in argv:
        i = argv.index("--n")
        ntrial = int(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    args = argv
    number = int(args[0])
    periods = [float(x) for x in args[1:]]
    p0 = periods[0]

    d = fa.fetch_fink(number, verbose=False)
    d, _info = fa.best_apparition(d, verbose=False)
    mag, _b, _f = rz.reduce_ztf(d)
    mag = np.asarray(mag, float)
    mjd = np.asarray(d["mjd"], float)
    err = np.asarray(d["err"], float)
    fid = np.asarray(d["fid"])
    alpha = np.asarray(d["alpha"], float)
    nights = np.floor(mjd - 0.5).astype(int)
    un = np.array(sorted(set(nights)))
    n = len(mjd)

    print(f"=== ({number}) разделение гребёнки: {n} точек, {len(un)} ночей, "
          f"{ntrial} реализаций на гипотезу ===")

    chi2_obs = {}
    models = {}
    for p in periods:
        c2, mod, _ = fit(mjd, mag, err, fid, alpha, p)
        chi2_obs[p] = c2
        models[p] = mod
    print(f"  наблюдённые chi2: " + "; ".join(f"{p:g}ч {chi2_obs[p]:.2f}" for p in periods))
    D_obs = {p: chi2_obs[p] - chi2_obs[p0] for p in periods[1:]}
    print(f"  наблюдённые D = chi2(P_i) - chi2({p0:g}): "
          + "; ".join(f"{p:g}ч {D_obs[p]:+.2f}" for p in periods[1:]))

    # остатки лучшей модели — материал для блочного пересэмплирования
    resid0 = mag - models[p0]
    rng = np.random.default_rng(20260815 + number)

    print()
    for p_true in periods:
        # под гипотезой H(p_true): подогнанная по данным форма на p_true + блочный шум
        base = models[p_true]
        Ds = {p: [] for p in periods[1:]}
        for _ in range(ntrial):
            # блочный бутстрэп остатков: тянем ночи с возвращением, разносим по точкам
            pick = rng.choice(un, size=len(un), replace=True)
            newres = np.empty(n)
            for i, ni in enumerate(un):
                src = resid0[nights == pick[i]]
                dst = np.sum(nights == ni)
                newres[nights == ni] = rng.choice(src, size=dst, replace=True)
            y = base + newres
            c2 = {p: fit(mjd, y, err, fid, alpha, p)[0] for p in periods}
            for p in periods[1:]:
                Ds[p].append(c2[p] - c2[p0])
        head = f"  H({p_true:g} ч):"
        parts = []
        for p in periods[1:]:
            arr = np.array(Ds[p])
            # где наблюдённое D относительно распределения при этой гипотезе
            pct = 100.0 * float((arr < D_obs[p]).mean())
            parts.append(f"D({p:g})={np.median(arr):+7.1f} [{np.percentile(arr,5):+.1f}"
                         f"..{np.percentile(arr,95):+.1f}], набл. на {pct:.1f} проц.")
        print(head + "\n      " + "\n      ".join(parts))

    print("\n  Чтение: под верной гипотезой наблюдённое D должно лежать ВНУТРИ "
          "распределения (не в хвосте);\n  под ложной — далеко за его пределами.")


if __name__ == "__main__":
    main()
