# -*- coding: utf-8 -*-
"""Что будет с периодом, если выбросить кадры с наложением на стационар.

Читает метрики `cutout_check.py`, отбрасывает подозрительные точки и заново
считает период, амплитуду и P/2P. Плюс собирает монтаж вырезок (наука/шаблон/
разность) — сперва помеченные, затем случайная выборка чистых — чтобы глазами
убедиться, что помеченное действительно наложение, а чистое действительно чисто.

Запуск: python cutout_refit.py 9410 [--thresh 0.30]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import fink_asteroid as fa
import run_ztf_periods as rz

HERE = Path(__file__).parent


def load(number):
    p = HERE / "state" / "cutouts" / f"{number}_check.json"
    return json.loads(p.read_text(encoding="utf-8"))


def flagged_mask(rows, thresh):
    bad = []
    for r in rows:
        if not r.get("ok"):
            continue
        ratio, snr = r.get("ratio"), r.get("snr_tmpl")
        if (ratio is not None and np.isfinite(ratio) and ratio > thresh) or \
           (snr is not None and np.isfinite(snr) and snr > 5.0):
            bad.append(round(float(r["mjd"]), 5))
    return set(bad)


def fit(d, label):
    m, _beta, _fids = rz.reduce_ztf(d)
    _ls, freq, power = rz.multiband_ls(d["mjd"], m, d["err"], d["fid"])
    peaks = rz.top_peaks(freq, power)
    amp = float(np.percentile(m, 95) - np.percentile(m, 5))
    print(f"{label}: {len(d['mjd'])} точек / {fa.n_nights(d)} ночей -> "
          f"{peaks[0][0]:.4f}ч (мощность {peaks[0][1]:.3f}), размах {amp:.3f}m; топ-3 "
          + ", ".join(f"{p:.4f}ч({w:.2f})" for p, w in peaks[:3]))
    return peaks[0][0], amp


def montage(number, rows, bad_mjd, n_clean=12):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib не установлен — монтаж пропущен")
        return None
    cdir = HERE / "state" / "cutouts" / str(number)
    good = [r for r in rows if r.get("ok")]
    bad = [r for r in good if round(float(r["mjd"]), 5) in bad_mjd]
    rest = [r for r in good if round(float(r["mjd"]), 5) not in bad_mjd]
    rng = np.random.default_rng(3)
    clean = [rest[i] for i in rng.choice(len(rest), size=min(n_clean, len(rest)),
                                         replace=False)]
    show = [("наложение", r) for r in bad] + [("чистая", r) for r in clean]
    fig, axes = plt.subplots(len(show), 3, figsize=(6.2, 2.05 * len(show)))
    if len(show) == 1:
        axes = axes[None, :]
    for row, (tag, r) in enumerate(show):
        z = np.load(cdir / f"{r['candid']}.npz")
        for col, key in enumerate(("science", "template", "difference")):
            img = z[key]
            v = img[np.isfinite(img)]
            lo, hi = np.percentile(v, [1, 99])
            ax = axes[row, col]
            ax.imshow(img, origin="lower", cmap="gray", vmin=lo, vmax=hi)
            ax.plot(31, 31, "+", color="red", ms=9, mew=1.0)
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title({"science": "наука", "template": "шаблон",
                              "difference": "разность"}[key], fontsize=9)
            if col == 0:
                ax.set_ylabel(f"{tag}\nMJD {r['mjd']:.3f}\nотн={r['ratio']:.2f}",
                              fontsize=6.5)
    fig.suptitle(f"({number}): вырезки — помеченные наложения и случайные чистые",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    out = HERE / "reports" / str(number) / f"cutouts_{number}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=115)
    plt.close(fig)
    print(f"монтаж: {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("number", type=int)
    ap.add_argument("--thresh", type=float, default=0.30)
    args = ap.parse_args()

    rows = load(args.number)
    bad = flagged_mask(rows, args.thresh)
    print(f"помечено кадров: {len(bad)}")

    d = fa.fetch_fink(args.number, verbose=False)
    d, _ = fa.best_apparition(d, verbose=False)
    p_all, a_all = fit(d, "все точки")

    keep = np.array([round(float(x), 5) not in bad for x in d["mjd"]])
    p_cut, a_cut = fit(fa.subset(d, np.where(keep)[0]), "без помеченных")
    print(f"\nсдвиг периода: {abs(p_cut - p_all) / p_all * 100:.3f}% "
          f"({p_all:.4f} -> {p_cut:.4f} ч); размах {a_all:.3f} -> {a_cut:.3f}m")

    # обратный контроль: выбросить столько же СЛУЧАЙНЫХ точек
    rng = np.random.default_rng(11)
    shifts = []
    for _ in range(30):
        idx = rng.choice(len(d["mjd"]), size=len(d["mjd"]) - len(bad), replace=False)
        m, _b, _f = rz.reduce_ztf(fa.subset(d, idx))
        s = fa.subset(d, idx)
        _ls, f_, p_ = rz.multiband_ls(s["mjd"], m, s["err"], s["fid"])
        shifts.append(abs(rz.top_peaks(f_, p_)[0][0] - p_all) / p_all * 100)
    print(f"контроль: выброс такого же числа СЛУЧАЙНЫХ точек даёт сдвиг "
          f"медиана {np.median(shifts):.3f}%, 90-й проц. {np.percentile(shifts, 90):.3f}%")

    montage(args.number, rows, bad)
