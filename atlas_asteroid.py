#!/usr/bin/env python3
"""Nebo: forced photometry ATLAS для астероида (третий независимый ряд).

Зачем. У нас два ряда: ZTF (через Fink) и Gaia DR3. Оба смещены — ZTF отдаёт
АЛЕРТЫ (детекции на разностных кадрах, то есть яркие фазы кривой), Gaia редка.
ATLAS даёт **forced photometry**: поток измеряется в заданной точке независимо
от того, была там детекция или нет. Это снимает смещение по яркости и даёт
третий инструмент с другой оконной функцией — рецензия Codex 2026-08-05 ставит
его первым в очереди на подключение.

Как это работает для движущегося объекта. ATLAS считает поток в фиксированных
координатах, поэтому астероид подаётся не одной точкой, а СПИСКОМ «координата +
момент времени»: берём эфемериду Horizons на нужные ночи и просим forced
photometry в каждой позиции. Сервис асинхронный: задание ставится в очередь,
потом забирается результат.

ТОКЕН. Аккаунт заводит владелец руками на https://fallingstar-data.com/forcedphot/
(бесплатно). Дальше токен кладётся в `state/atlas_token.txt` (одна строка) или
в переменную окружения ATLAS_TOKEN. Пароль в коде и в репозитории не хранится.
Получить токен из логина/пароля можно один раз:

    python atlas_asteroid.py --get-token

Дальше модуль пароль не спрашивает.

Статус: заготовка. Проверить на реальном задании после получения токена —
поля ответа и лимиты очереди сверить с https://fallingstar-data.com/forcedphot/
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import requests

HERE = Path(__file__).parent
TOKEN_FILE = HERE / "state" / "atlas_token.txt"
BASE = "https://fallingstar-data.com/forcedphot"


def token():
    t = os.environ.get("ATLAS_TOKEN")
    if t:
        return t.strip()
    if TOKEN_FILE.exists():
        return TOKEN_FILE.read_text(encoding="utf-8").strip()
    raise RuntimeError(
        "нет токена ATLAS: заведи аккаунт на https://fallingstar-data.com/forcedphot/ "
        "и положи токен в state/atlas_token.txt (или в переменную ATLAS_TOKEN)")


def get_token_interactive():
    """Обменять логин/пароль на токен ОДИН раз. Пароль никуда не сохраняется."""
    import getpass
    user = input("ATLAS username: ").strip()
    pwd = getpass.getpass("ATLAS password: ")
    r = requests.post(f"{BASE}/api-token-auth/", data={"username": user, "password": pwd},
                      timeout=60)
    r.raise_for_status()
    tok = r.json()["token"]
    TOKEN_FILE.parent.mkdir(exist_ok=True)
    TOKEN_FILE.write_text(tok, encoding="utf-8")
    try:
        os.chmod(TOKEN_FILE, 0o600)
    except OSError:
        pass
    print(f"токен сохранён в {TOKEN_FILE}")


def _headers():
    return {"Authorization": f"Token {token()}", "Accept": "application/json"}


def submit(ra, dec, mjd_min, mjd_max, use_reduced=False):
    """Поставить задание на forced photometry в одной позиции."""
    data = {"ra": ra, "dec": dec, "mjd_min": mjd_min, "mjd_max": mjd_max,
            "send_email": False, "use_reduced": use_reduced}
    r = requests.post(f"{BASE}/queue/", headers=_headers(), data=data, timeout=90)
    if r.status_code == 429:
        raise RuntimeError("очередь ATLAS переполнена (429) — повторить позже")
    r.raise_for_status()
    return r.json()["url"]


def wait_result(task_url, timeout_s=1800, poll_s=30):
    """Дождаться готовности задания и вернуть URL текстового результата."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        r = requests.get(task_url, headers=_headers(), timeout=60)
        r.raise_for_status()
        j = r.json()
        if j.get("finishtimestamp"):
            return j.get("result_url")
        if j.get("error_msg"):
            raise RuntimeError(f"ATLAS: {j['error_msg']}")
        time.sleep(poll_s)
    raise TimeoutError("ATLAS не отдал результат за отведённое время")


def parse_result(result_url):
    """Текстовая таблица ATLAS -> массивы (MJD, m, dm, фильтр c/o)."""
    r = requests.get(result_url, headers=_headers(), timeout=120)
    r.raise_for_status()
    rows = [ln.split() for ln in r.text.splitlines()
            if ln.strip() and not ln.startswith("#") and not ln.startswith("###")]
    if not rows:
        return {"mjd": np.array([]), "reason": "пустой ответ ATLAS"}
    hdr = [h.lstrip("#") for h in r.text.splitlines()[0].split()]
    idx = {name: i for i, name in enumerate(hdr)}

    def col(name, cast=float):
        i = idx.get(name)
        if i is None:
            return None
        out = []
        for row in rows:
            try:
                out.append(cast(row[i]))
            except (ValueError, IndexError):
                out.append(np.nan if cast is float else "")
        return np.array(out)

    return {"mjd": col("MJD"), "mag": col("m"), "err": col("dm"),
            "filter": col("F", cast=str), "source": "atlas"}


def fetch_atlas(number, nights, verbose=True, max_exposures=None):
    """Ряд ATLAS для астероида. ДВА ПРОХОДА — иначе получится мусор.

    Почему два. ATLAS меряет поток в НЕПОДВИЖНОЙ точке, а астероид уходит из
    неё на глазах. Проверка 05.08.2026 на (9410): позиция, взятая на середину
    ночи, промахивается на 15-20″ — сигнала нет вовсе (пустой результат либо
    отрицательные потоки). Хуже того, если задать позицию на первую экспозицию
    ночи и взять поток по всем, получится «кривая» 18.34 -> 18.83 -> 19.94 за
    12 минут: блеск как будто падает на 1.5m, а на деле это объект уползает из
    апертуры. Принять такое за переменность — готовый ложный результат.

    Поэтому:
      проход 1 — одно задание с широким окном в примерной позиции; поток в нём
                 неважен, нужен СПИСОК МОМЕНТОВ экспозиций, покрывших место;
      проход 2 — на каждую экспозицию своё задание с позицией астероида ровно
                 на её момент.
    """
    from ztf_asteroid import ephem_grid
    # Одна эфемерида на весь диапазон: Horizons отвергает окна короче суток
    # («Bad dates — start must be earlier than stop»), а позиция интерполируется.
    lo, hi = float(min(nights)) - 1.0, float(max(nights)) + 1.0
    g = ephem_grid(number, lo, hi, step="6h")
    ra_un = np.unwrap(np.radians(g["ra"]))

    def pos_at(mjd):
        return (float(np.degrees(np.interp(mjd, g["mjd"], ra_un)) % 360.0),
                float(np.interp(mjd, g["mjd"], g["dec"])))

    # --- проход 1: когда ATLAS вообще снимал эти места
    epochs = []
    for i, mjd in enumerate(nights, 1):
        ra, dec = pos_at(mjd)
        try:
            res = parse_result(wait_result(submit(ra, dec, mjd - 0.5, mjd + 0.5)))
        except Exception as e:
            if verbose:
                print(f"  ночь {i}/{len(nights)}: проход 1 не удался ({type(e).__name__})")
            continue
        got = list(res.get("mjd", []))
        epochs.extend(got)
        if verbose:
            print(f"  ночь {i}/{len(nights)} (MJD {mjd:.1f}): экспозиций {len(got)}")
    epochs = sorted(set(round(float(e), 6) for e in epochs if np.isfinite(e)))
    if max_exposures:
        epochs = epochs[:max_exposures]
    if verbose:
        print(f"  всего экспозиций для точного замера: {len(epochs)}")

    # --- проход 2: точная позиция на момент каждой экспозиции
    out = {"mjd": [], "mag": [], "err": [], "filter": []}
    for i, e in enumerate(epochs, 1):
        ra, dec = pos_at(e)
        try:
            res = parse_result(wait_result(submit(ra, dec, e - 0.02, e + 0.02)))
        except Exception:
            continue
        mj = res.get("mjd")
        if mj is None or not len(mj):
            continue
        j = int(np.argmin(np.abs(np.asarray(mj, float) - e)))   # своя экспозиция
        if abs(float(mj[j]) - e) > 1e-4:
            continue
        out["mjd"].append(float(mj[j]))
        out["mag"].append(float(res["mag"][j]))
        out["err"].append(float(res["err"][j]))
        out["filter"].append(str(res["filter"][j]))
        if verbose and i % 10 == 0:
            print(f"    замерено {i}/{len(epochs)}")

    d = {k: np.array(v) for k, v in out.items()}
    good = np.isfinite(d["mag"]) & np.isfinite(d["err"]) & (d["err"] > 0) & (d["err"] < 0.3)
    d = {k: v[good] for k, v in d.items()}
    d["source"] = "atlas"
    if verbose:
        print(f"  ATLAS: {len(d['mjd'])} годных точек (dm<0.3)")
    return d


if __name__ == "__main__":
    if "--get-token" in sys.argv:
        get_token_interactive()
    else:
        print(__doc__)
        print("токен на месте" if TOKEN_FILE.exists() or os.environ.get("ATLAS_TOKEN")
              else "токена НЕТ — см. инструкцию выше")
