# -*- coding: utf-8 -*-
"""Визуально-количественный контроль вырезок кадров для одной цели.

Зачем: у астероида фотометрия берётся с РАЗНОСТНОГО кадра, и она чиста ровно до
тех пор, пока объект не проходит по стационарному источнику. В момент наложения
вычитание оставляет остаток, и точка уезжает — в кривой блеска это выглядит как
настоящая переменность. Это и был единственный оставшийся блокер по (объект X)
(рецензия Codex, круг 2, 2026-08-13).

Что делает:
  1. повторяет отбор точек ровно как боевой конвейер (те же отсевы качества,
     та же «самая населённая оппозиция») — но тянет с собой i:objectId/i:candid;
  2. для каждой точки качает три вырезки (Science / Template / Difference)
     через `/api/v1/cutouts` и меряет:
       - поток в апертуре r<=3 px на ШАБЛОНЕ в позиции астероида — это и есть
         стационарный источник под ним;
       - тот же поток на разностном кадре — это сам астероид;
       - отношение «шаблон / астероид» = мера загрязнения;
       - ближайший яркий стационар в радиусе 8 px (наложение краем PSF);
  3. печатает список подозрительных кадров и пишет метрики в JSON.

Монтаж PNG и пересчёт периода БЕЗ подозрительных точек делает отдельный
cutout_refit.py по этому JSON. Кадр без вырезки помечается как недоступный
и в список подозрительных не попадает.

Запуск:  python cutout_check.py 9410 [--thresh 0.3]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import requests

import fink_asteroid as fa

HERE = Path(__file__).parent
CUTOUT_API = "https://api.ztf.fink-portal.org/api/v1/cutouts"
CENTER = 31          # вырезка 63x63, астероид в центре
R_APER = 3.0         # апертура под PSF ZTF (~2 px FWHM)
R_NEAR = 8.0         # радиус поиска «соседа», задевающего крылом PSF
BKG_IN, BKG_OUT = 12.0, 25.0


def _selected_records(number):
    """Те же записи, что уходят в анализ, но с objectId/candid/ra/dec."""
    cache = HERE / "state" / "fink_cache" / f"{number}.json"
    if not cache.exists():
        fa.fetch_fink(number, verbose=False)
    raw = json.loads(cache.read_text(encoding="utf-8"))

    def col(key, dtype=float):
        return np.array([np.nan if x.get(key) is None else x.get(key) for x in raw],
                        dtype=dtype)

    pos = np.array([str(x.get("i:isdiffpos")) for x in raw])
    drb = col("i:drb")
    drb = np.where(np.isnan(drb), 1.0, drb)
    keep = (drb >= fa.DRB_MIN) & np.isin(pos, ("1", "t", "T", "True"))
    idx = np.where(keep)[0]

    mjd = col("i:jd")[idx] - 2400000.5
    mag = col("i:magpsf")[idx]
    err = col("i:sigmapsf")[idx]
    fid = col("i:fid")[idx]
    r_h = col("Dhelio")[idx]
    dlt = col("Dobs")[idx]
    alp = col("Phase")[idx]
    ok = (np.isfinite(mjd) & np.isfinite(mag) & np.isfinite(err)
          & np.isfinite(r_h) & np.isfinite(dlt) & np.isfinite(alp))
    idx = idx[ok]
    mjd = mjd[ok]

    # та же логика, что в fink_asteroid.best_apparition
    groups = fa.split_apparitions(mjd)
    best = max(groups, key=lambda g: len(set(np.floor(mjd[g] - 0.5).astype(int))))
    sel = idx[best]
    return [{"objectId": raw[i]["i:objectId"], "candid": str(raw[i]["i:candid"]),
             "mjd": float(raw[i]["i:jd"]) - 2400000.5,
             "mag": float(raw[i]["i:magpsf"]), "err": float(raw[i]["i:sigmapsf"]),
             "fid": int(raw[i]["i:fid"]),
             "ra": float(raw[i]["i:ra"]), "dec": float(raw[i]["i:dec"])}
            for i in sel]


def _fetch_cutouts(number, rec, tries=3, timeout=180):
    d = HERE / "state" / "cutouts" / str(number)
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{rec['candid']}.npz"
    if f.exists():
        z = np.load(f)
        return {k: z[k] for k in z.files}
    payload = {"objectId": rec["objectId"], "candid": rec["candid"],
               "kind": "All", "output-format": "array"}
    for k in range(tries):
        try:
            r = requests.post(CUTOUT_API, json=payload, timeout=timeout)
            if r.status_code == 200:
                j = r.json()
                out = {"science": np.array(j["b:cutoutScience_stampData"], dtype=float),
                       "template": np.array(j["b:cutoutTemplate_stampData"], dtype=float),
                       "difference": np.array(j["b:cutoutDifference_stampData"], dtype=float)}
                np.savez_compressed(f, **out)
                return out
        except (requests.RequestException, KeyError, ValueError):
            pass
        time.sleep(2.0 * (k + 1))
    return None


def _grids(shape):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return np.hypot(yy - CENTER, xx - CENTER)


def _phot(img):
    """Поток в центральной апертуре над локальным фоном + шум фона."""
    rr = _grids(img.shape)
    ap = rr <= R_APER
    ann = (rr >= BKG_IN) & (rr <= BKG_OUT)
    vals = img[ann]
    vals = vals[np.isfinite(vals)]
    if vals.size < 20:
        return np.nan, np.nan, np.nan
    bkg = float(np.median(vals))
    sig = float(1.4826 * np.median(np.abs(vals - bkg))) or np.nan
    npix = int(ap.sum())
    flux = float(np.nansum(img[ap] - bkg))
    snr = flux / (sig * np.sqrt(npix)) if np.isfinite(sig) else np.nan
    return flux, snr, sig


def _neighbour(img):
    """Ярчайший стационар в кольце R_APER..R_NEAR (в единицах шума фона)."""
    rr = _grids(img.shape)
    ring = (rr > R_APER) & (rr <= R_NEAR)
    ann = (rr >= BKG_IN) & (rr <= BKG_OUT)
    vals = img[ann]
    vals = vals[np.isfinite(vals)]
    if vals.size < 20:
        return np.nan
    bkg = float(np.median(vals))
    sig = float(1.4826 * np.median(np.abs(vals - bkg)))
    if not sig:
        return np.nan
    return float((np.nanmax(img[ring]) - bkg) / sig)


def analyse(number, thresh=0.30, verbose=True):
    recs = _selected_records(number)
    if verbose:
        print(f"({number}): точек в рабочей оппозиции — {len(recs)}")
    rows, missing = [], 0
    for i, rec in enumerate(recs, 1):
        cut = _fetch_cutouts(number, rec)
        if cut is None:
            missing += 1
            rows.append({**rec, "ok": False})
            continue
        f_t, s_t, _ = _phot(cut["template"])
        f_d, s_d, _ = _phot(cut["difference"])
        nb = _neighbour(cut["template"])
        ratio = (f_t / f_d) if (np.isfinite(f_t) and np.isfinite(f_d) and f_d > 0) else np.nan
        rows.append({**rec, "ok": True, "flux_tmpl": f_t, "snr_tmpl": s_t,
                     "flux_diff": f_d, "snr_diff": s_d,
                     "ratio": ratio, "neigh_sigma": nb})
        if verbose and i % 20 == 0:
            print(f"  ... {i}/{len(recs)}")
    good = [r for r in rows if r.get("ok")]
    if verbose:
        print(f"вырезки получены для {len(good)}/{len(recs)}"
              + (f"; недоступно {missing}" if missing else ""))
    return rows, good


def summarise(rows, good, thresh):
    def arr(key):
        return np.array([r[key] for r in good], dtype=float)

    ratio, snr_t, neigh = arr("ratio"), arr("snr_tmpl"), arr("neigh_sigma")
    print("\n--- стационарный источник ПОД астероидом (кадр-шаблон, r<=3 px) ---")
    for lab, v in (("SNR шаблона в позиции", snr_t),
                   ("поток шаблон/астероид", ratio),
                   ("ярчайший сосед 3-8 px, сигм", neigh)):
        v = v[np.isfinite(v)]
        if v.size:
            print(f"  {lab}: медиана {np.median(v):.2f}, 90-й проц. "
                  f"{np.percentile(v, 90):.2f}, макс {v.max():.2f}")
    flagged = [r for r in good
               if (np.isfinite(r["ratio"]) and r["ratio"] > thresh)
               or (np.isfinite(r["snr_tmpl"]) and r["snr_tmpl"] > 5.0)]
    print(f"\nподозрительных кадров: {len(flagged)} из {len(good)} "
          f"(порог: шаблон/астероид > {thresh:g} ИЛИ SNR шаблона > 5)")
    for r in sorted(flagged, key=lambda x: -(x["ratio"] if np.isfinite(x["ratio"]) else 0))[:15]:
        print(f"  MJD {r['mjd']:.4f} {fa.FID_NAME.get(r['fid'], '?')} mag={r['mag']:.2f} "
              f"отн={r['ratio']:.2f} SNR_шаб={r['snr_tmpl']:.1f} сосед={r['neigh_sigma']:.1f}σ")
    return flagged


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("number", type=int)
    ap.add_argument("--thresh", type=float, default=0.30)
    args = ap.parse_args()
    rows, good = analyse(args.number, args.thresh)
    flagged = summarise(rows, good, args.thresh)
    out = HERE / "state" / "cutouts" / f"{args.number}_check.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, default=float, indent=1),
                   encoding="utf-8")
    print(f"\nсырые метрики: {out}")
