#!/usr/bin/env python3
"""Nebo: проверка новизны периодов по IMCCE ssoCard для всей очереди.

Зачем: наша очередь построена по LCDB, а публичная выгрузка LCDB ЗАМОРОЖЕНА на
Oct 2023. За это время вышел Cellino+2024 (A&A 687, A277) — периоды вращения
из фотометрии Gaia DR3, то есть из ТОГО ЖЕ источника, который мы разрабатываем.
Если период цели уже есть в ssoCard, работать по ней смысла нет.

ВАЖНО про формат: в ssoCard поле называется `parameters.physical.spins` и это
СПИСОК решений, а не объект `spin` (наша прежняя заметка была неверна — из-за
этого цель с известным периодом выглядела как неизученная).

Запуск: python check_novelty.py [сколько целей]  (по умолчанию вся очередь)
"""

import json
import sys
import time
from pathlib import Path

import requests

HERE = Path(__file__).parent
TARGETS = HERE / "state" / "asteroid_targets.json"
OUT = HERE / "state" / "novelty.json"
API = "https://ssp.imcce.fr/webservices/ssodnet/api/ssocard.php"


def spins_of(number, tries=3):
    """Список решений по вращению из ssoCard. None — запрос не удался."""
    for k in range(tries):
        try:
            r = requests.get(API, params={"q": str(number)}, timeout=40)
            if r.status_code != 200:
                time.sleep(1.0 * (k + 1))
                continue
            card = r.json()
            if isinstance(card, dict) and len(card) == 1 and "parameters" not in card:
                card = next(iter(card.values()))
            phys = ((card or {}).get("parameters") or {}).get("physical") or {}
            return phys.get("spins") or []
        except (requests.RequestException, ValueError):
            time.sleep(1.0 * (k + 1))
    return None


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    state = json.loads(TARGETS.read_text(encoding="utf-8"))
    queue = state["queue"][:limit] if limit else state["queue"]

    known, fresh, failed = [], [], []
    for i, t in enumerate(queue, 1):
        sp = spins_of(t["number"])
        if sp is None:
            failed.append(t["number"])
            continue
        # Решение в spins != опубликованный ПЕРИОД. Записи Carry+2024, например,
        # дают только ориентацию оси (метод Amplitude-Magnitude), а period там
        # null. Цель считаем измеренной, ТОЛЬКО если есть period.value.
        periods, refs, axis_only = [], set(), set()
        for s in sp:
            p = (s.get("period") or {}).get("value")
            bibs = [b.get("shortbib", "?") for b in s.get("bibref", [])]
            if p is not None:
                periods.append(round(float(p), 4))
                refs.update(bibs)
            else:
                axis_only.update(bibs)
        if periods:
            known.append({"number": t["number"], "name": t["name"],
                          "periods_h": periods, "refs": sorted(refs)})
        else:
            fresh.append({"number": t["number"], "name": t["name"],
                          "n_gaia_phot": t.get("n_gaia_phot"),
                          "axis_only_refs": sorted(axis_only)})
        if i % 20 == 0:
            print(f"  ...{i}/{len(queue)}")

    print(f"\nпроверено целей: {len(queue)}")
    print(f"  период УЖЕ ЕСТЬ в ssoCard: {len(known)}")
    print(f"  периода нет (настоящие цели): {len(fresh)}")
    if failed:
        print(f"  запрос не прошёл: {len(failed)} — {failed[:10]}")

    src = {}
    for k in known:
        for r in k["refs"]:
            src[r] = src.get(r, 0) + 1
    if src:
        print("\nкто уже измерил (число целей на источник):")
        for r, n in sorted(src.items(), key=lambda x: -x[1])[:10]:
            print(f"  {r:24s} {n}")

    OUT.write_text(json.dumps({"known": known, "fresh": fresh, "failed": failed},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n-> {OUT}")
    if fresh:
        print("первые свободные цели: " + ", ".join(
            f"({f['number']}) {f['name']}" for f in fresh[:10]))


if __name__ == "__main__":
    main()
