"""Прямое сравнение двух конкурирующих периодов на одном и том же ряде.

Модель: для каждой полосы свой ноль + общий линейный фазовый член + 2 гармоники
(общие по полосам). Считаем chi2 и BIC на лучшей оппозиции Fink.
Запуск: python cmp_periods.py <номер> <P1> <P2> [...]
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fink_asteroid as fa


def design(mjd, fid, alpha, period_h, nterms=2):
    cols = []
    for f in np.unique(fid):
        cols.append((fid == f).astype(float))
    cols.append(alpha)
    ph = 2 * np.pi * (mjd * 24.0 / period_h)
    for k in range(1, nterms + 1):
        cols.append(np.cos(k * ph))
        cols.append(np.sin(k * ph))
    return np.vstack(cols).T


def fit(mjd, mag, err, fid, alpha, period_h, nterms=2):
    A = design(mjd, fid, alpha, period_h, nterms)
    w = 1.0 / np.asarray(err, float)
    Aw = A * w[:, None]
    yw = np.asarray(mag, float) * w
    coef, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    resid = yw - Aw @ coef
    chi2 = float(resid @ resid)
    k = A.shape[1]
    n = len(mag)
    bic = chi2 + k * np.log(n)
    return chi2, bic, k, n


def main():
    number = int(sys.argv[1])
    periods = [float(x) for x in sys.argv[2:]]
    d = fa.fetch_fink(number, verbose=False)
    d, info = fa.best_apparition(d, verbose=False)
    mjd = np.asarray(d["mjd"], float)
    import run_ztf_periods as rz
    mag, _beta, _fids = rz.reduce_ztf(d)
    mag = np.asarray(mag, float)
    err = np.asarray(d["err"], float)
    fid = np.asarray(d["fid"])
    alpha = np.asarray(d["alpha"], float)
    print(f"=== ({number}) точек {len(mjd)}, ночей {fa.n_nights(d)} ===")
    out = []
    for p in periods:
        chi2, bic, k, n = fit(mjd, mag, err, fid, alpha, p)
        out.append((p, chi2, bic, k))
        print(f"  P={p:9.4f}ч  chi2={chi2:9.1f}  BIC={bic:9.1f}  (парам. {k}, n={n})")
    best = min(out, key=lambda t: t[2])
    print(f"  лучший по BIC: {best[0]:.4f}ч")
    for p, chi2, bic, k in out:
        if p != best[0]:
            print(f"    ΔBIC({best[0]:.4f} против {p:.4f}) = {bic - best[2]:.1f}")


if __name__ == "__main__":
    main()
