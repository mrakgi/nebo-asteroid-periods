#!/usr/bin/env python3
"""Nebo: ежедневный обход публичных каталогов — что нового появилось.

Это НЕ сканирование чужих сетей и портов (такого мы не делаем). Опрашиваются
три легальных источника, каждый из которых сам публикует список своих новинок:

  1. **Реестр IVOA (RegTAP)** — общий каталог астрономических сервисов мира,
     32 тыс. записей. Спрашиваем: что добавилось/обновилось со дня прошлой
     проверки и упоминает астероиды. Именно так 2026-08-05 нашлись четыре
     каталога периодов, которых нет ни в LCDB, ни в ssoBFT: Euclid
     (J/A+A/710/A27), TESS (J/AJ/168/181), Kepler K2 (J/A+A/703/A302),
     Pan-STARRS (J/AJ/159/25).
  2. **arXiv** — свежие статьи astro-ph.EP про периоды вращения. Нужны и как
     источник целей, и чтобы не переоткрыть измеренное.
  3. **Живость наших источников** — ALeRCE, Gaia TAP, Horizons, IMCCE, Fink.
     Fink — единственный источник ГОТОВОЙ астероидной фотометрии ZTF, его
     доступность важна (в августе 2026 не отвечал его старый адрес).

Состояние — `state/registry_seen.json`; повторно о том же не сообщаем.

Запуск: python scan_registry.py [--quiet]
Печатает список новостей; пустой вывод = ничего нового.
"""

import json
import re
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

HERE = Path(__file__).parent
SEEN = HERE / "state" / "registry_seen.json"

REGTAP = "https://registry.euro-vo.org/regtap/tap/sync"
ARXIV = "http://export.arxiv.org/api/query"
# reg.g-vo.org отдаёт сертификат на чужое имя (проверено 05.08.2026) — не берём.

WORDS = ("asteroid", "minor planet", "solar system object", "rotation period")

LIVE = {
    # Именно корень версии: запрос /objects без серверных фильтров у ALeRCE
    # уходит в таймаут (обязательны ndet/firstmjd) и
    # выглядит как «сервис лежит», хотя он жив.
    "ALeRCE": "https://api.alerce.online/ztf/v1/",
    "Gaia TAP": "https://gea.esac.esa.int/tap-server/tap/availability",
    "Horizons": "https://ssd.jpl.nasa.gov/api/horizons.api?format=text&COMMAND='1'",
    "IMCCE ssoCard": "https://ssp.imcce.fr/webservices/ssodnet/api/ssocard.php?q=1",
    # Рабочий хост — api.ZTF.fink-portal.org. Старый api.fink-portal.org мёртв
    # (не 404, а таймаут), из-за чего 02-05.08.2026 сервис считался лежащим.
    "Fink": "https://api.ztf.fink-portal.org/swagger.json",
}


def load_seen():
    if SEEN.exists():
        return json.loads(SEEN.read_text(encoding="utf-8"))
    return {"ivoids": [], "arxiv": [], "last_run": None, "down": []}


def regtap_new(since):
    """Ресурсы реестра, обновлённые после `since` и относящиеся к астероидам."""
    sql = ("SELECT TOP 60 ivoid, res_title, updated FROM rr.resource "
           f"WHERE updated > '{since}' ORDER BY updated DESC")
    try:
        r = requests.post(REGTAP, timeout=90, data={
            "REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json", "QUERY": sql})
        rows = r.json().get("data", [])
    except Exception as e:
        return None, f"RegTAP недоступен: {type(e).__name__}"
    out = [(iv, ti, up) for iv, ti, up in rows
           if any(w in str(ti).lower() for w in WORDS)]
    return out, f"реестр: {len(rows)} обновлений, из них по нашей теме {len(out)}"


def arxiv_new(days=3):
    """Свежие статьи astro-ph.EP про периоды вращения астероидов."""
    q = ('cat:astro-ph.EP AND (abs:"rotation period" OR abs:"rotational period") '
         'AND (abs:asteroid OR abs:"minor planet")')
    url = f"{ARXIV}?{urllib.parse.urlencode({'search_query': q, 'sortBy': 'submittedDate', 'sortOrder': 'descending', 'max_results': 30})}"
    try:
        xml = urllib.request.urlopen(url, timeout=60).read().decode()
    except Exception as e:
        return None, f"arXiv недоступен: {type(e).__name__}"
    cut = datetime.now(timezone.utc) - timedelta(days=days)
    out = []
    for m in re.finditer(r"<entry>(.*?)</entry>", xml, re.S):
        e = m.group(1)
        aid = re.search(r"<id>(.*?)</id>", e)
        tit = re.search(r"<title>(.*?)</title>", e, re.S)
        pub = re.search(r"<published>(.*?)</published>", e)
        if not (aid and tit and pub):
            continue
        when = datetime.strptime(pub.group(1), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        if when >= cut:
            out.append((aid.group(1).strip(), " ".join(tit.group(1).split()), pub.group(1)[:10]))
    return out, f"arXiv: свежих статей по теме за {days} дн — {len(out)}"


def liveness():
    """Кто из наших источников отвечает. Возвращает список лежащих."""
    down = []
    for name, url in LIVE.items():
        try:
            r = requests.get(url, timeout=40)
            if r.status_code >= 500:
                down.append(name)
        except Exception:
            down.append(name)
    return down


def main():
    seen = load_seen()
    since = seen.get("last_run") or (datetime.now(timezone.utc) - timedelta(days=7)).strftime("%Y-%m-%d")
    news, log = [], []

    rows, msg = regtap_new(since[:10])
    log.append(msg)
    if rows:
        known = set(seen["ivoids"])
        for iv, ti, up in rows:
            if iv not in known:
                news.append(f"НОВЫЙ каталог в реестре IVOA: {ti} ({iv}, обновлён {up[:10]})")
                seen["ivoids"].append(iv)

    papers, msg = arxiv_new()
    log.append(msg)
    if papers:
        known = set(seen["arxiv"])
        for aid, tit, when in papers:
            if aid not in known:
                news.append(f"arXiv {when}: {tit[:110]} — {aid}")
                seen["arxiv"].append(aid)

    down = liveness()
    was_down = set(seen.get("down", []))
    for name in down:
        if name not in was_down:
            news.append(f"🔴 источник перестал отвечать: {name}")
    for name in was_down - set(down):
        news.append(f"✅ источник ожил: {name}")
    log.append("лежат: " + (", ".join(down) if down else "никто"))

    seen["down"] = down
    seen["last_run"] = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    seen["ivoids"] = seen["ivoids"][-2000:]
    seen["arxiv"] = seen["arxiv"][-2000:]
    SEEN.write_text(json.dumps(seen, ensure_ascii=False, indent=1), encoding="utf-8")

    if "--quiet" not in sys.argv:
        for line in log:
            print("  " + line)
    for line in news:
        print(line)
    return news


if __name__ == "__main__":
    main()
