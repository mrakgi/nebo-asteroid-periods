#!/usr/bin/env python3
"""Nebo: сбор фотометрии астероида из ZTF через ALeRCE.

Зачем: Gaia DR3 даёт 25-60 транзитов за 3 года - слишком редкий ряд, семейство
алиасов не разводится (калибровка 2026-08-03: период восстанавливается у 11/20
астероидов с известным периодом). ZTF даёт десятки-сотни точек за одну
оппозицию при фиксированном аспекте - это и разводит алиасы.

Запасной путь на случай, когда Fink SSO API (готовая астероидная фотометрия ZTF)
недоступен (в августе 2026 не отвечал его старый адрес); основной путь — fink_asteroid.py: движущийся объект не имеет постоянного
ZTF-объекта, но каждая его детекция порождает у ALeRCE «однодневный» объект.
Рецепт (доказан на (объект X), 12/12 точных матчей):
  эфемерида Horizons шагом 1 сут (наблюдатель I41 = Palomar/ZTF)
  -> конус ALeRCE радиусом ~600" вокруг предсказанной позиции
  -> кандидаты: ndet<=4 и |firstmjd - ночь| < 0.8
  -> детекции кандидата, точный матч к эфемериде на МОМЕНТ детекции < 10"
  -> (mjd, fid, magpsf, sigmapsf)

Ограничения: ZTF видит Dec >~ -28; ALeRCE хранит однодневные объекты месяцами,
поэтому доступна текущая/недавняя оппозиция, а не вся история ZTF.
"""

import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests

import warnings
warnings.filterwarnings("ignore")

from astroquery.jplhorizons import Horizons  # noqa: E402

ALERCE = "https://api.alerce.online/ztf/v1"
ZTF_SITE = "I41"          # Palomar Mountain / ZTF в Horizons
DEC_MIN = -28.0           # южный предел ZTF
# Шаг сетки и радиус конуса связаны: астероид главного пояса проходит
# 700-1500"/сут. Конус берём заведомо широкий (0.5°) и опрашиваем раз в сутки:
# серверные фильтры ndet+firstmjd оставляют в ответе единицы объектов, так что
# широкий радиус ничего не стоит, а дыр между узлами не остаётся.
EPHEM_STEP = "6h"         # сетка для ИНТЕРПОЛЯЦИИ позиции (одна выгрузка Horizons)
CONE_STEP_DAYS = 1.0      # как часто опрашиваем ALeRCE
CONE_RADIUS = 1800.0      # arcsec
PREFILTER_ARCSEC = 120.0  # отсев чужих объектов по интерполированной эфемериде
# Медиана расхождения принятых матчей — 0.1-0.2", так что 10" были неоправданно
# щедры: хвост в единицы секунд дуги — это уже чужой источник, а не астероид.
MATCH_RADIUS = 3.0        # arcsec, точный матч детекции к эфемериде
MIN_DRB = 0.5             # порог «это не артефакт» (deep real-bogus)
MAX_NDET = 4              # однодневные объекты: движущийся источник
FID_NAME = {1: "g", 2: "r", 3: "i"}
MJD0 = 2400000.5
# Сбор одной цели — это ~200 запросов к ALeRCE и пачка вызовов Horizons
# (минуты). Кэшируем на диск, чтобы повторный анализ был бесплатным.
CACHE = Path(__file__).parent / "state" / "ztf_cache"


CACHE_VER = "v2"   # менять при правке фильтров отбора — иначе старый кэш
                   # (собранный по прежним порогам) будет молча подсовываться
# Сбор одной цели — ~7 минут (замер на (объект X): 201 конус, 416 с). Кэш поэтому
# не роскошь, а условие работоспособности ежедневного прогона: контрольные ряды
# переиспользуются неделями, цели — в пределах одного прогона и его разборов.
CACHE_AGE_DAYS = 3
CACHE_AGE_CONTROL = 14

# Предел ZTF по звёздной величине: слабее ~20.3 астероид не даёт устойчивых
# алертов, и семиминутный сбор уходит впустую. Проверяется ДО сбора.
V_LIMIT = 20.3


def cache_path(number, days_back):
    return CACHE / f"{number}_{days_back}d_{CACHE_VER}.json"


def _save_cache(number, days_back, d):
    CACHE.mkdir(parents=True, exist_ok=True)
    ser = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()}
    ser["_fetched"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    cache_path(number, days_back).write_text(json.dumps(ser), encoding="utf-8")


def _load_cache(number, days_back, max_age_days=CACHE_AGE_DAYS):
    p = cache_path(number, days_back)
    if not p.exists():
        return None
    age = (time.time() - p.stat().st_mtime) / 86400.0
    if age > max_age_days:
        return None
    raw = json.loads(p.read_text(encoding="utf-8"))
    return {k: (np.array(v) if isinstance(v, list) else v) for k, v in raw.items()}


def jd_to_mjd(jd):
    return jd - MJD0


def _get(url, params=None, tries=3):
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=45)
            if r.status_code == 200:
                return r.json()
        except requests.RequestException:
            pass
        time.sleep(1.5 * (k + 1))
    return None


def ephem_grid(number, mjd_start, mjd_end, step=EPHEM_STEP):
    """Эфемерида с шагом step: MJD, RA, Dec, elongation, r, delta, alpha."""
    eph = Horizons(id=str(number), location=ZTF_SITE,
                   epochs={"start": mjd_to_iso(mjd_start),
                           "stop": mjd_to_iso(mjd_end), "step": step}).ephemerides()
    return {
        "mjd": np.array(eph["datetime_jd"], dtype=float) - MJD0,
        "ra": np.array(eph["RA"], dtype=float),
        "dec": np.array(eph["DEC"], dtype=float),
        "elong": np.array(eph["elong"], dtype=float),
        "r": np.array(eph["r"], dtype=float),
        "delta": np.array(eph["delta"], dtype=float),
        "alpha": np.array(eph["alpha"], dtype=float),
        "V": np.array(eph["V"], dtype=float) if "V" in eph.colnames else None,
    }


def mjd_to_iso(mjd):
    return (datetime(1858, 11, 17, tzinfo=timezone.utc)
            + timedelta(days=float(mjd))).strftime("%Y-%m-%d")


def ephem_at(number, mjds, chunk=60):
    """Эфемерида на произвольные моменты (JD), возвращает RA/Dec/r/delta/alpha."""
    out = {k: [] for k in ("ra", "dec", "r", "delta", "alpha")}
    jds = [float(m) + MJD0 for m in mjds]
    for i in range(0, len(jds), chunk):
        eph = Horizons(id=str(number), location=ZTF_SITE,
                       epochs=jds[i:i + chunk]).ephemerides()
        out["ra"] += list(np.array(eph["RA"], dtype=float))
        out["dec"] += list(np.array(eph["DEC"], dtype=float))
        out["r"] += list(np.array(eph["r"], dtype=float))
        out["delta"] += list(np.array(eph["delta"], dtype=float))
        out["alpha"] += list(np.array(eph["alpha"], dtype=float))
    return {k: np.array(v) for k, v in out.items()}


def sep_arcsec(ra1, dec1, ra2, dec2):
    d = np.radians(dec1)
    return np.hypot((ra1 - ra2) * np.cos(d), dec1 - dec2) * 3600.0


def cone_candidates(ra, dec, mjd_night):
    """Однодневные ALeRCE-объекты вокруг предсказанной позиции на эту ночь.

    Фильтры ndet и firstmjd — ДИАПАЗОНЫ и применяются на сервере (в swagger они
    объявлены как array). Без них конус радиусом 900" отдаёт сотни объектов и
    упирается в потолок page_size=200: нужная детекция просто не попадает в
    ответ (поймано 2026-08-03 — густая сетка дала МЕНЬШЕ находок, чем редкая).
    """
    j = _get(f"{ALERCE}/objects/",
             [("ra", ra), ("dec", dec), ("radius", CONE_RADIUS), ("page_size", 200),
              ("ndet", 1), ("ndet", MAX_NDET),
              ("firstmjd", mjd_night - 0.8), ("firstmjd", mjd_night + 0.8)])
    if not j:
        return []
    return [(o["oid"], float(o["meanra"]), float(o["meandec"]), float(o["firstmjd"]))
            for o in j.get("items", [])]


def detections(oid):
    j = _get(f"{ALERCE}/objects/{oid}/detections")
    if j is None:
        return []
    return j if isinstance(j, list) else j.get("items", [])


def ztf_visibility(number, days_back=200, step="5d"):
    """Дешёвая (секунды) проверка: стоит ли вообще тратить 7 минут на сбор.

    Одна выгрузка Horizons редкой сеткой -> сколько узлов цель была доступна
    ZTF (Dec > -28, элонгация > 60) и ярче предела. Отсекает южные цели и
    слишком слабые объекты до того, как начнётся опрос двух сотен конусов.
    """
    now_mjd = (datetime.now(timezone.utc) - datetime(1858, 11, 17, tzinfo=timezone.utc)).days
    try:
        g = ephem_grid(number, now_mjd - days_back, now_mjd, step=step)
    except Exception as e:
        return {"ok": False, "reason": f"Horizons: {type(e).__name__}"}
    geom = (g["dec"] > DEC_MIN) & (g["elong"] > 60.0)
    v_min = float(np.nanmin(g["V"])) if g["V"] is not None else None
    if not geom.any():
        # Две разные причины: южная цель (никогда не будет видна с Паломара) и
        # цель у Солнца (ждёт оппозиции). Различать обязательно — вторая вернётся.
        if (g["dec"] > DEC_MIN).any():
            reason = (f"у Солнца всё окно (элонгация {g['elong'].min():.0f}..{g['elong'].max():.0f}° "
                      f"< 60) — ждёт оппозиции")
        else:
            reason = f"южнее зоны ZTF (Dec {g['dec'].min():.0f}..{g['dec'].max():.0f}°)"
        return {"ok": False, "reason": reason, "v_min": v_min,
                "elong_max": round(float(g["elong"].max()), 1),
                "dec_range": [round(float(g["dec"].min()), 1), round(float(g["dec"].max()), 1)]}
    if v_min is not None and v_min > V_LIMIT:
        return {"ok": False, "reason": f"слишком слаб для ZTF (V_min={v_min:.1f} > {V_LIMIT})",
                "v_min": v_min}
    bright = geom & ((g["V"] < V_LIMIT) if g["V"] is not None else True)
    frac = float(bright.mean())
    return {"ok": bool(bright.any()), "v_min": v_min, "frac_window": round(frac, 2),
            "dec_range": [round(float(g["dec"].min()), 1), round(float(g["dec"].max()), 1)],
            "reason": f"доступен ~{frac:.0%} окна, V_min={v_min:.1f}" if v_min else "доступен"}


def fetch_ztf(number, days_back=200, verbose=True, use_cache=True,
              max_age_days=CACHE_AGE_DAYS):
    """Фотометрия ZTF для номерного астероида.

    Возвращает dict с массивами mjd, mag, err, fid и диагностикой.
    """
    if use_cache:
        c = _load_cache(number, days_back, max_age_days)
        if c is not None:
            if verbose:
                print(f"  из кэша ({c.get('_fetched', '?')})")
            return c
    d = _fetch_ztf_uncached(number, days_back, verbose)
    _save_cache(number, days_back, d)
    return d


def _fetch_ztf_uncached(number, days_back, verbose):
    now_mjd = (datetime.now(timezone.utc) - datetime(1858, 11, 17, tzinfo=timezone.utc)).days
    grid = ephem_grid(number, now_mjd - days_back, now_mjd)
    vis = (grid["dec"] > DEC_MIN) & (grid["elong"] > 60.0)
    if verbose:
        print(f"  эфемерида: {len(grid['mjd'])} узлов, наблюдаемых ZTF "
              f"(Dec>{DEC_MIN:.0f}, elong>60): {int(vis.sum())}; "
              f"Dec {grid['dec'].min():.0f}..{grid['dec'].max():.0f}°"
              + (f", V {np.nanmin(grid['V']):.1f}..{np.nanmax(grid['V']):.1f}"
                 if grid["V"] is not None else ""))
    if not vis.any():
        return {"mjd": np.array([]), "n_nights_scanned": 0, "reason": "вне зоны ZTF"}

    # интерполятор позиции по сетке (RA разворачиваем, чтобы не рвалось на 0/360)
    ra_un = np.unwrap(np.radians(grid["ra"]))

    def pos_at(mjd):
        ra = np.degrees(np.interp(mjd, grid["mjd"], ra_un)) % 360.0
        return ra, float(np.interp(mjd, grid["mjd"], grid["dec"]))

    seen_oid, cand, n_cones, n_raw = set(), [], 0, 0
    last_mjd = -1e9
    for i in np.where(vis)[0]:
        if grid["mjd"][i] - last_mjd < CONE_STEP_DAYS:
            continue
        last_mjd = grid["mjd"][i]
        n_cones += 1
        for oid, mra, mdec, fmjd in cone_candidates(grid["ra"][i], grid["dec"][i],
                                                    grid["mjd"][i]):
            n_raw += 1
            if oid in seen_oid:
                continue
            # дешёвый отсев: где астероид был в момент первой детекции объекта
            pra, pdec = pos_at(fmjd)
            if sep_arcsec(mra, mdec, pra, pdec) > PREFILTER_ARCSEC:
                continue
            seen_oid.add(oid)
            cand.append(oid)
    if verbose:
        print(f"  конусов опрошено: {n_cones}; объектов в конусах: {n_raw}; "
              f"прошли предфильтр эфемериды: {len(cand)}")
    if not cand:
        return {"mjd": np.array([]), "n_nights_scanned": int(vis.sum()),
                "reason": "нет кандидатов в конусах"}

    rows, n_neg, n_bogus = [], [0], [0]
    for oid in cand:
        for d in detections(oid):
            if d.get("magpsf") is None:
                continue
            # isdiffpos<0 — ОТРИЦАТЕЛЬНЫЙ поток на разностном кадре: источник
            # есть в reference, а не в science. Для астероида на пустом небе
            # такого быть не должно; превращать это в звёздную величину нельзя.
            pos = d.get("isdiffpos")
            if pos in (-1, "-", "f", "0", 0, False):
                n_neg[0] += 1
                continue
            drb = d.get("drb")
            if drb is not None and float(drb) < MIN_DRB:
                n_bogus[0] += 1
                continue
            rows.append((float(d["mjd"]), float(d["ra"]), float(d["dec"]),
                         float(d["magpsf"]), float(d.get("sigmapsf") or 0.05),
                         int(d.get("fid", 0)), float(d.get("candid") or 0)))
    if verbose and (n_neg[0] or n_bogus[0]):
        print(f"  отсеяно: isdiffpos<0 — {n_neg[0]}, drb<{MIN_DRB} — {n_bogus[0]}")
    if not rows:
        return {"mjd": np.array([]), "n_nights_scanned": int(vis.sum()),
                "reason": "у кандидатов нет годных детекций"}
    rows.sort()
    arr = np.array(rows)

    # точный матч к эфемериде на момент каждой детекции
    e = ephem_at(number, arr[:, 0])
    sep = sep_arcsec(arr[:, 1], arr[:, 2], e["ra"], e["dec"])
    good = sep < MATCH_RADIUS
    if verbose:
        print(f"  детекций кандидатов: {len(arr)}; точный матч <{MATCH_RADIUS:.0f}\": "
              f"{int(good.sum())} (медиана расхождения {np.median(sep[good]) if good.any() else float('nan'):.2f}\")")
    if not good.any():
        return {"mjd": np.array([]), "n_nights_scanned": int(vis.sum()),
                "reason": "ни одна детекция не легла на эфемериду"}

    # дедуп по candid (одна экспозиция = одна точка); (mjd, fid) как запасной
    # ключ, если candid почему-то не пришёл
    keep, seen = [], set()
    for k in np.where(good)[0]:
        key = arr[k, 6] if arr[k, 6] else (round(arr[k, 0], 6), int(arr[k, 5]))
        if key in seen:
            continue
        seen.add(key)
        keep.append(k)
    keep = np.array(keep)
    return {
        "mjd": arr[keep, 0], "mag": arr[keep, 3], "err": np.maximum(arr[keep, 4], 0.01),
        "fid": arr[keep, 5].astype(int),
        "r": e["r"][keep], "delta": e["delta"][keep], "alpha": e["alpha"][keep],
        "n_nights_scanned": int(vis.sum()), "n_candidates": len(cand),
        "sep_median": float(np.median(sep[good])),
    }


def summarize(d):
    if not len(d.get("mjd", [])):
        return f"ZTF: пусто ({d.get('reason', '-')})"
    nights = len(set(np.floor(d["mjd"] - 0.5).astype(int)))
    bands = ", ".join(f"{FID_NAME.get(f, f)}:{int((d['fid'] == f).sum())}"
                      for f in sorted(set(d["fid"])))
    return (f"ZTF: {len(d['mjd'])} точек за {nights} ночей "
            f"({d['mjd'].max() - d['mjd'].min():.0f} сут), фильтры {bands}, "
            f"mag {d['mag'].min():.2f}..{d['mag'].max():.2f}, "
            f"медианная σ={np.median(d['err']):.3f}")


if __name__ == "__main__":
    num = int(sys.argv[1])
    days = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    print(f"({num}) сбор ZTF за последние {days} сут:")
    d = fetch_ztf(num, days_back=days)
    print(" ", summarize(d))
