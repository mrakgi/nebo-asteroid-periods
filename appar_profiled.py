# -*- coding: utf-8 -*-
"""Пооппозиционное сравнение конкурирующих периодов при НЕИЗВЕСТНОМ масштабе ошибок.

Требование Codex-рецензии 15.08.2026 по (объект X): `apparition_check.bic` считает
BIC = chi2 + k*ln(n), что корректно только при известных абсолютных sigma.
У нас ошибки Fink завышены (chi2_red ~ 0.6), поэтому правильная разность —
профилированная по общему масштабу:
    dBIC_i = n*ln(chi2_i / chi2_min)      (число параметров у всех гипотез одинаково)
Печатаются абсолютные chi2, n, k, chi2/dof — чтобы результат можно было
пересчитать вручную.

Запуск: python appar_profiled.py <номер> <P1> [P2 ...]
"""
import sys
import os

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fink_asteroid as fa           # noqa: E402
import run_ztf_periods as rz         # noqa: E402
from apparition_check import split_apparitions, MIN_POINTS   # noqa: E402


def chi2_of(mjd, mag, err, fid, alpha, period_h, nterms=2):
    """Тот же дизайн, что в apparition_check.bic, но возвращаем chi2 и k."""
    cols = [(fid == v).astype(float) for v in np.unique(fid)]
    cols.append(alpha)
    ph = 2 * np.pi * (mjd * 24.0 / period_h)
    for k in range(1, nterms + 1):
        cols += [np.cos(k * ph), np.sin(k * ph)]
    A = np.vstack(cols).T
    w = 1.0 / err
    coef, *_ = np.linalg.lstsq(A * w[:, None], mag * w, rcond=None)
    r = (mag - A @ coef) * w
    return float(r @ r), A.shape[1]


def main():
    number = int(sys.argv[1])
    cands = [float(x) for x in sys.argv[2:]]
    p0 = cands[0]

    d = fa.fetch_fink(number, verbose=False)
    mjd = np.asarray(d["mjd"], float)
    groups = split_apparitions(mjd)
    print(f"=== ({number}) профилированное сравнение, эталон {p0} ч ===")
    print(f"    конкуренты: {', '.join('%g' % c for c in cands[1:])}")

    total = {p: 0.0 for p in cands}
    total_abs = {p: 0.0 for p in cands}
    for g in sorted(groups, key=lambda q: mjd[q].min()):
        idx = np.array(g)
        sub = {k: (v[idx] if isinstance(v, np.ndarray) and len(v) == len(mjd) else v)
               for k, v in d.items()}
        m = np.asarray(sub["mjd"], float)
        if len(m) < MIN_POINTS:
            continue
        mag, _b, _f = rz.reduce_ztf(sub)
        mag = np.asarray(mag, float)
        err = np.asarray(sub["err"], float)
        fid = np.asarray(sub["fid"])
        alpha = np.asarray(sub["alpha"], float)
        n = len(m)

        res = {p: chi2_of(m, mag, err, fid, alpha, p) for p in cands}
        k = res[p0][1]
        c2min = min(v[0] for v in res.values())
        best = min(res, key=lambda p: res[p][0])
        print(f"\n  MJD {m.min():.0f}-{m.max():.0f}: n={n}, k={k}, "
              f"лучший {best:g} ч, chi2_min={c2min:.2f}, chi2/dof={c2min/(n-k):.3f}")
        for p in cands:
            c2 = res[p][0]
            dprof = n * np.log(c2 / c2min)
            dabs = c2 - c2min
            total[p] += dprof
            total_abs[p] += dabs
            print(f"    P={p:9.4f} ч  chi2={c2:8.2f}  dBIC_проф={dprof:+8.1f}  "
                  f"dBIC_абс={dabs:+8.1f}")

    # нормировка на лучшего по сумме: иначе, если эталон проигрывает в какой-то
    # оппозиции, его собственная сумма не ноль, и «перевес над конкурентом»
    # читается завышенным (замечание Codex 15.08.2026 по (объект X): 116.3 против 103.8)
    base = min(total.values())
    base_abs = min(total_abs.values())
    print("\n  СУММА по оппозициям (нормирована на лучшего, 0 = лучший):")
    order = sorted(cands, key=lambda p: total[p])
    for p in order:
        print(f"    P={p:9.4f} ч  профилированный {total[p] - base:+8.1f}   "
              f"абсолютный {total_abs[p] - base_abs:+8.1f}")


if __name__ == "__main__":
    main()
