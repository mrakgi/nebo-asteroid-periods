#!/usr/bin/env python3
"""Nebo, пилот «периоды астероидов»: выбор целей из LCDB.

Цели: номерованные астероиды, у которых период вращения отсутствует либо
имеет качество U=1/1- /1+ (практически неизвестен), достаточно яркие для
ZTF (H <= H_MAX). Очередь сохраняется в state/asteroid_targets.json;
фотометрию по очереди тянет следующий шаг (Fink SSO API, когда доступен).

ВАЖНО: публичная выгрузка LCDB заморожена на Oct 2023 - перед оформлением
результата каждый кандидат перепроверять по свежей литературе (IMCCE
ssoCard/quaero, ADS) - за 2024-2026 вышли большие ZTF/TESS-каталоги периодов.
"""

import json
from pathlib import Path

HERE = Path(__file__).parent
SRC = HERE / "data" / "lcdb" / "lc_summary_pub.txt"
OUT = HERE / "state" / "asteroid_targets.json"

H_MAX = 14.5   # ярче -> лучше SNR в ZTF (V на оппозиции ~ H+3.5 для гл. пояса)
H_MIN = 11.0   # отсекает ТНО и крупняк: у ТНО H мал (объект огромный), но
               # V≈21-23 - ZTF для фотометрии периодов их не тянет; яркие MBA
               # с H<11 давно измерены с U=3
TOP_N = 100


def parse_lcdb(path):
    rows = []
    for line in path.read_text(encoding="latin-1").splitlines()[5:]:
        if len(line) < 190 or not line[:8].strip():
            continue
        num = line[0:8].strip()
        if not num.isdigit():
            continue
        name = line[10:40].strip()
        h = line[99:105].strip()
        period = line[145:158].strip()
        u = line[187:189].strip()
        try:
            h = float(h)
        except ValueError:
            continue
        rows.append({
            "number": int(num), "name": name, "H": h,
            "period_lcdb": period or None, "U": u or None,
        })
    return rows


def main():
    rows = parse_lcdb(SRC)
    print(f"записей LCDB с H: {len(rows)}")

    targets = [
        r for r in rows
        if H_MIN <= r["H"] <= H_MAX and r["number"] > 0
        and (r["U"] is None or r["U"].startswith("1"))
    ]
    # пустое U при имеющемся периоде = период есть, но не оценён по качеству;
    # самое ценное - вообще без периода, их наверх
    targets.sort(key=lambda r: (r["period_lcdb"] is not None, r["H"]))
    print(f"целей (U пусто/1*, H<={H_MAX}): {len(targets)}")

    queue = targets[:TOP_N]
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(
        json.dumps({"generated": "2026-08-03", "lcdb_date": "2023-10-01",
                    "H_max": H_MAX, "queue": queue, "done": []},
                   ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    print(f"очередь: {len(queue)} шт -> {OUT}")
    print("\nтоп-15:")
    for t in queue[:15]:
        print(f"  ({t['number']}) {t['name']:22s} H={t['H']:5.2f} "
              f"period_lcdb={t['period_lcdb'] or '-':>10s} U={t['U'] or '-'}")


if __name__ == "__main__":
    main()
