# -*- coding: utf-8 -*-
"""Вычистить из очереди целей те, у кого период уже есть в ЖИВОМ LCDB.

Зачем: очередь строится по ssoBFT + замороженной выгрузке LCDB (Oct 2023), а
новизну до сих пор досматривал только ssoCard. Оба канала слепы к свежим
публикациям Minor Planet Bulletin: (26187) 1996 XA27 прошёл ВЕСЬ конвейер до
статуса кандидата, хотя его период лежал в живом LCDB (MPB 51-4, 2024); на
пополнении очереди 2026-08-14 та же история повторилась с (6137) Johnfletcher
(живой LCDB: 6.932 ч, U=3; ssoCard про него молчит, решений вообще ноль).

Скрипт спрашивает живой LCDB по каждой цели очереди и переносит найденные из
`queue` в `dropped_live_lcdb` — не удаляет, а откладывает с указанием периода,
чтобы решение всегда можно было пересмотреть.

Запуск: python prune_queue_lcdb.py [--dry] [--limit N]
"""
import argparse
import json
import re
import time
from pathlib import Path

import requests

HERE = Path(__file__).parent
TARGETS = HERE / "state" / "asteroid_targets.json"
URL = "https://minplanobs.org/mpinfo/php/lcdbsummaryquery.php"
# Контроль запроса: (6137) обязан отдавать период — если нет, форма поменялась
# и молчание по остальным ничего не значит.
CONTROL = (6137, 6.932)


def query(number, tries=3, timeout=90):
    """(период_ч, U) из живого LCDB; (None, None) — записи нет; False — сбой."""
    data = [("submit", "Submit"), ("Fields[]", "Number"), ("Fields[]", "Name"),
            ("Fields[]", "Period"), ("Fields[]", "BlankPeriods"),
            ("NumberLow", str(number)), ("NumberHigh", str(number)),
            ("NameOptions", "Any"), ("NameSearch", ""),
            ("PeriodDisplay", "Hours"), ("MaxRows", "50")]
    for k in range(tries):
        try:
            r = requests.post(URL, data=data, timeout=timeout)
            if r.status_code != 200:
                time.sleep(1.5 * (k + 1))
                continue
            rows = re.findall(r'<tr valign="center">(.*?)</tr>', r.text, re.S)
            for row in rows:
                cells = [re.sub("<[^>]+>", " ", c).strip()
                         for c in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)]
                cells = [c for c in cells if c and c != "&nbsp;"]
                if not cells or cells[0].strip() != str(number):
                    continue
                # Заголовков у таблицы нет, порядок колонок объявлять негде.
                # Зато рядом с периодом в часах стоит частота в оборотах за
                # сутки — их произведение равно 24. Это и есть якорь разбора,
                # который проверяет сам себя: (6137) -> 6.932 x 3.462204 = 24.
                nums = [float(c) for c in cells if re.fullmatch(r"-?\d+(\.\d+)?", c)]
                per = None
                for a, b in zip(nums, nums[1:]):
                    if a > 0 and b > 0 and abs(a * b - 24.0) < 0.01:
                        per = a
                        break
                u = cells[-1] if re.fullmatch(r"\d[+-]?", cells[-1]) else None
                return per, u
            return None, None
        except (requests.RequestException, ValueError):
            time.sleep(1.5 * (k + 1))
    return False, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="только показать, не менять state")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    per, _u = query(CONTROL[0])
    if not per or abs(per - CONTROL[1]) > 0.01:
        print(f"❌ контроль запроса провален: ({CONTROL[0]}) вернул {per!r}, "
              f"ожидалось {CONTROL[1]} — форма LCDB изменилась, чистку не делаю")
        return
    print(f"контроль запроса: ({CONTROL[0]}) -> {per} ч ✅")

    state = json.loads(TARGETS.read_text(encoding="utf-8"))
    queue = state.get("queue", [])
    dropped = state.get("dropped_live_lcdb", [])
    known = {d["number"] for d in dropped}
    todo = [t for t in queue if t["number"] not in known]
    if args.limit:
        todo = todo[:args.limit]
    print(f"в очереди {len(queue)}; проверяю {len(todo)}")

    hits, failed = [], 0
    for i, t in enumerate(todo, 1):
        p, u = query(t["number"])
        if p is False:
            failed += 1
            continue
        if p is not None:
            hits.append({**t, "lcdb_live_period_h": p, "lcdb_live_U": u})
            print(f"  ({t['number']}) {t.get('name', '')}: живой LCDB даёт "
                  f"{p} ч (U={u}) — снимаю с очереди")
        if i % 25 == 0:
            print(f"  ... {i}/{len(todo)}")

    print(f"\nнайдено с опубликованным периодом: {len(hits)} из {len(todo)}"
          + (f"; запрос не удался по {failed}" if failed else ""))
    if args.dry or not hits:
        print("state не менялся" if args.dry else "чистить нечего")
        return
    nums = {h["number"] for h in hits}
    state["queue"] = [t for t in queue if t["number"] not in nums]
    state["dropped_live_lcdb"] = dropped + hits
    TARGETS.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    print(f"очередь: {len(queue)} -> {len(state['queue'])}; "
          f"отложено всего {len(state['dropped_live_lcdb'])}")


if __name__ == "__main__":
    main()
