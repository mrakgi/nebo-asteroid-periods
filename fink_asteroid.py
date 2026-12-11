#!/usr/bin/env python3
"""Nebo: фотометрия астероидов через Fink (api.ztf.fink-portal.org).

Почему первичным стал Fink. До 2026-08-05 ряд собирался конусами ALeRCE вдоль
эфемериды Horizons — примерно 7 минут на цель и 30-40 точек за одну оппозицию.
Fink отдаёт уже ассоциированную фотометрию ZTF одним запросом за секунды: на
(9410) 1995 BJ1 это 319 точек за 184 ночи с базой 2214 суток против 36 точек
за 22 ночи. Эфемерида в ответе посчитана (`Phase`, `Dhelio`, `Dobs`), так что
редукция делается на месте, без похода в Horizons.

Оговорка (рецензия Codex 2026-08-05): `/api/v1/sso` — это тоже ассоциированные
АЛЕРТЫ, а не forced photometry, поэтому смещение выборки к ярким фазам кривой
никуда не делось. Снимает его только ZTF forced photometry через IPAC.

ВАЖНО про адрес: рабочий хост — `api.ztf.fink-portal.org`. Старый
`api.fink-portal.org` мёртв и отвечает таймаутом, а не 404, из-за чего
2026-08-02..05 выглядел как «сервис лежит».

Кэш — `state/fink_cache/<номер>.json`, живёт CACHE_AGE_DAYS суток.
"""

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests

HERE = Path(__file__).parent
CACHE = HERE / "state" / "fink_cache"
API = "https://api.ztf.fink-portal.org/api/v1/sso"
CACHE_AGE_DAYS = 14
FID_NAME = {1: "g", 2: "r", 3: "i"}

# Те же отборы качества, что и в ALeRCE-ветке (внесены после рецензии Codex
# 2026-08-03): отрицательный поток на разностном кадре — не астероид, а
# загрязнение; drb — оценка «настоящая детекция против артефакта».
DRB_MIN = 0.5


def _age_days(path):
    dt = datetime.now(timezone.utc) - datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
    return dt.total_seconds() / 86400.0


def fetch_fink(number, use_cache=True, max_age_days=CACHE_AGE_DAYS, timeout=180,
               tries=3, verbose=True):
    """Фотометрия одной цели. Возвращает dict массивов (может быть пустым)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{number}.json"
    if use_cache and f.exists() and _age_days(f) < max_age_days:
        raw = json.loads(f.read_text(encoding="utf-8"))
    else:
        raw = None
        for k in range(tries):
            try:
                r = requests.post(API, json={"n_or_d": str(number), "withEphem": True,
                                             "output-format": "json"}, timeout=timeout)
                if r.status_code == 200:
                    raw = r.json()
                    break
            except requests.RequestException:
                pass
            time.sleep(2.0 * (k + 1))
        if raw is None:
            return {"mjd": np.array([]), "reason": "Fink недоступен"}
        f.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")

    if not raw:
        return {"mjd": np.array([]), "reason": "нет данных в Fink"}

    def col(key, default=None, dtype=float):
        out = []
        for x in raw:
            v = x.get(key, default)
            out.append(np.nan if v is None else v)
        return np.array(out, dtype=dtype) if dtype else np.array(out)

    pos = np.array([str(x.get("i:isdiffpos")) for x in raw])
    drb = col("i:drb")
    drb = np.where(np.isnan(drb), 1.0, drb)
    keep = (drb >= DRB_MIN) & np.isin(pos, ("1", "t", "T", "True"))

    d = {"mjd": col("i:jd")[keep] - 2400000.5,
         "mag": col("i:magpsf")[keep],
         "err": col("i:sigmapsf")[keep],
         "fid": col("i:fid")[keep].astype(int),
         "r": col("Dhelio")[keep],
         "delta": col("Dobs")[keep],
         "alpha": col("Phase")[keep],
         "n_raw": len(raw), "n_dropped": int((~keep).sum()),
         "source": "fink"}
    ok = np.isfinite(d["mjd"]) & np.isfinite(d["mag"]) & np.isfinite(d["err"]) \
        & np.isfinite(d["r"]) & np.isfinite(d["delta"]) & np.isfinite(d["alpha"])
    for k in ("mjd", "mag", "err", "fid", "r", "delta", "alpha"):
        d[k] = d[k][ok]
    if verbose:
        print("  " + summarize_fink(d))
    return d


def summarize_fink(d):
    n = len(d["mjd"])
    if not n:
        return f"Fink: точек нет ({d.get('reason', '')})"
    nights = len(set(np.floor(d["mjd"] - 0.5).astype(int)))
    bands = ", ".join(f"{FID_NAME.get(int(b), '?')}:{int((d['fid'] == b).sum())}"
                      for b in sorted(set(d["fid"])))
    return (f"Fink: {n} точек за {nights} ночей ({d['mjd'].max() - d['mjd'].min():.0f} сут), "
            f"{bands}, mag {d['mag'].min():.2f}..{d['mag'].max():.2f}, "
            f"медианная σ={np.median(d['err']):.3f}"
            + (f"; отсеяно {d['n_dropped']}" if d.get("n_dropped") else ""))


def n_nights(d):
    return len(set(np.floor(d["mjd"] - 0.5).astype(int))) if len(d["mjd"]) else 0


GAP_DAYS = 100


def split_apparitions(mjd, gap=GAP_DAYS):
    """Индексы точек по оппозициям (разрыв больше `gap` суток = новая)."""
    order = np.argsort(mjd)
    brk = np.where(np.diff(mjd[order]) > gap)[0]
    groups, start = [], 0
    for b in list(brk) + [len(order) - 1]:
        groups.append(order[start:b + 1])
        start = b + 1
    return [g for g in groups if len(g)]


def subset(d, idx):
    n = len(d["mjd"])
    return {k: (v[idx] if isinstance(v, np.ndarray) and len(v) == n else v)
            for k, v in d.items()}


def best_apparition(d, verbose=True):
    """Самая населённая оппозиция ряда — именно её и надо анализировать.

    Контроль 2026-08-05 на 9 астероидах с известным периодом: весь 6-летний ряд
    Fink восстанавливает период в 4/9 случаев (44%), а лучшая оппозиция — в
    **8/9 (89%)**, лучший результат за проект. Причина провала длинного ряда:
    между оппозициями меняется аспект, вместе с ним средний блеск, амплитуда и
    форма кривой; двугармоническая модель с общей формой ловит этот тренд, и
    пики садятся на ~24 ч (у (объект X) и (объект X) — ровно 23.92 ч).

    Подгонка отдельных нулей для каждой оппозиции проблему НЕ решает (те же
    4/9): дело не в уровне блеска, а в том, что форма кривой в разные оппозиции
    разная. Поэтому — не склеивать, а выбирать одну.
    """
    if not len(d["mjd"]):
        return d, {"n_apparitions": 0}
    groups = split_apparitions(d["mjd"])
    best = max(groups, key=lambda g: len(set(np.floor(d["mjd"][g] - 0.5).astype(int))))
    out = subset(d, best)
    info = {"n_apparitions": len(groups),
            "n_points_all": int(len(d["mjd"])),
            "n_points_used": int(len(best)),
            "apparition_span_days": float(out["mjd"].max() - out["mjd"].min())}
    if verbose:
        print(f"  оппозиций в ряду: {len(groups)}; берём самую населённую — "
              f"{len(best)} точек из {len(d['mjd'])}, {n_nights(out)} ночей")
    return out, info


if __name__ == "__main__":
    import sys
    for num in sys.argv[1:]:
        print(f"=== ({num})")
        fetch_fink(int(num))
