#!/usr/bin/env python3
"""Nebo: перепрогон уже обработанных целей по новой схеме.

Зачем. До 2026-08-05 ряд собирался конусами через ALeRCE: 30-40 точек за 20-25
ночей. С переходом на Fink (и разбиением по оппозициям) типичный ряд той же
цели — 60-140 точек за 45-80 ночей. Порог доверия в конвейере стоит на 25
ночах, то есть часть прежних вердиктов «no-signal» и «few-nights-signal» была
вынесена по ряду, которого просто не хватало.

Скрипт НЕ трогает основной state: результаты пишутся в
`state/rerun_archive.json`, а решение о переносе принимается глазами.

Запуск: python rerun_archive.py [сколько целей]
"""

import json
import sys
from pathlib import Path

import warnings
warnings.filterwarnings("ignore")

HERE = Path(__file__).parent
TARGETS = HERE / "state" / "asteroid_targets.json"
OUT = HERE / "state" / "rerun_archive.json"

# Что имеет смысл пересчитывать: вердикты, которые могли упереться в короткий ряд.
STALE = {"no-signal", "few-nights-signal", "few-points", "few-nights",
         "weak-candidate", "ztf-unavailable"}


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else None
    from fink_asteroid import fetch_fink, best_apparition, summarize_fink
    from run_ztf_periods import analyze_ztf
    from run_daily import cross_check, same_family

    state = json.loads(TARGETS.read_text(encoding="utf-8"))
    todo = [v for v in state["done"]
            if v.get("status") in STALE and not str(v.get("manual_check", "")).startswith("reject")]
    if limit:
        todo = todo[:limit]
    print(f"целей на перепрогон: {len(todo)}\n")

    out, changed = [], 0
    for v in todo:
        num, name = v["number"], v.get("name", "")
        old = v.get("status")
        try:
            d = fetch_fink(num, verbose=False)
            if len(d["mjd"]) < 25:
                print(f"  ({num}) {name}: Fink дал {len(d['mjd'])} точек — пропуск")
                continue
            d, info = best_apparition(d, verbose=False)
            if len(d["mjd"]) < 25:
                print(f"  ({num}) {name}: лучшая оппозиция бедная — пропуск")
                continue
            res, _ = analyze_ztf(num, name, data=d, summary=summarize_fink(d), verbose=False)
        except Exception as e:
            print(f"  ({num}) {name}: ошибка {type(e).__name__}: {e}")
            continue

        new = res["status"]
        rec = {"number": num, "name": name, "old_status": old, "new_status": new,
               "old_nights": v.get("n_nights"), "new_nights": res.get("n_nights"),
               "period_h": res.get("best_period_lc_h"), "amplitude": res.get("amplitude"),
               "reproduced": res.get("reproduced"), **info}
        # Ряд стал длиннее — если появился сигнал, стоит подключить второй ряд.
        if new in ("CANDIDATE", "weak-candidate"):
            try:
                cross, _ = cross_check(num, res, ztf_data=d,
                                       ztf_summary=summarize_fink(d))
                if cross:
                    rec.update(cross)
            except Exception as e:
                rec["cross_error"] = type(e).__name__
        out.append(rec)
        mark = ""
        if new != old:
            changed += 1
            mark = f"  ⬅ БЫЛО {old}"
        print(f"  ({num:>7}) {str(name)[:20]:20s} {old:18s} -> {new:18s} "
              f"ночей {v.get('n_nights')}->{res.get('n_nights')}, "
              f"P={res.get('best_period_lc_h')}ч A={res.get('amplitude')}m{mark}")

    OUT.write_text(json.dumps({"rerun": out}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nпересчитано: {len(out)}; статус изменился у {changed}")
    ups = [r for r in out if r["new_status"] in ("CANDIDATE", "weak-candidate")
           and r["old_status"] not in ("CANDIDATE", "weak-candidate")]
    if ups:
        print("ПОДНЯЛИСЬ до кандидатов/weak:")
        for r in ups:
            print(f"  ({r['number']}) {r['name']}: {r['old_status']} -> {r['new_status']}, "
                  f"P={r['period_h']}ч, ночей {r['old_nights']}->{r['new_nights']}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
