#!/usr/bin/env python3
"""Nebo: отбор целей по сводной таблице IMCCE ssoBFT.

Зачем новый отборщик. Прежний (`select_asteroid_targets.py`) строил очередь по
LCDB, а публичная выгрузка LCDB заморожена на Oct 2023 — за это время вышла
пачка работ по разреженной фотометрии (те же Gaia DR3 / ZTF, что и у нас), и
73 цели из 100 оказались уже измеренными. Проверять это по одной через ssoCard
дорого (запрос на объект). ssoBFT — та же база одним файлом: 1.55 млн объектов,
244 поля, включая `spins.period.value`.

Критерий «не измерен» здесь ЖЁСТКИЙ: у объекта нет НИ ОДНОГО решения с
непустым `spins.period.value`. Важно: наличие записи в spins само по себе
ничего не значит — например, решения Carry+2024 дают только ориентацию оси
(метод Amplitude-Magnitude), period там null. Ровно на этом прежний
`check_novelty.py` ошибался и записывал свободные цели в «уже измеренные».

Отбор (все пороги — константы ниже):
  * главный пояс: 2.0 < a < 3.5 а.е. (троянцы и Hilda уезжают отдельным списком);
  * H в диапазоне, где объект доступен ZTF по яркости;
  * период не опубликован;
  * сортировка по H (ярче — лучше ряд).

Запуск:
  python select_targets_bft.py            — сводка по популяциям + полный список в state/targets_bft.json
  python select_targets_bft.py --write N  — записать N целей в очередь
"""

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).parent
BFT = HERE / "data" / "ssobft" / "ssoBFT-latest_Asteroid.parquet"
LCDB = HERE / "data" / "lcdb" / "lc_summary_pub.txt"
TARGETS = HERE / "state" / "asteroid_targets.json"
OUT = HERE / "state" / "targets_bft.json"

COLS = ["number", "name", "class",
        "spins.period.value", "spins.period_flag",
        "orbital_elements.semi_major_axis.value",
        "orbital_elements.inclination.value",
        "absolute_magnitude.H.value", "diameter.value"]

# Главный пояс. Троянцы (a≈5.2) дают V 19-20.3 — на пределе ZTF, поэтому
# держим их отдельным списком, а не в основной очереди.
A_MIN, A_MAX = 2.0, 3.5
# H 11-14.5 — на этих размерах объект в оппозиции ярче V≈19 и ряд ZTF плотный.
H_MIN, H_MAX = 11.0, 14.5


def lcdb_measured():
    """Номера астероидов, у которых период есть в LCDB (выгрузка Oct 2023).

    Нужно потому, что ssoBFT НЕ содержит исторический LCDB: проверка 2026-08-05
    показала, что у (объект X) период 10.0819 ч с качеством U=3 и у
    (2000) Herschel 133.6 ч (U=3) в ssoBFT периода нет вовсе. Одного ssoBFT для
    вывода «не измерен» недостаточно — нужен И LCDB.
    """
    import re
    lines = LCDB.read_text(encoding="latin-1").splitlines()
    hdr = lines[3]
    i_per, i_desc = hdr.index("PERIOD"), hdr.index("P DESC")
    out = set()
    for ln in lines[5:]:
        m = re.match(r"\s*(\d+)\s", ln)
        if m and ln[i_per:i_desc].strip():
            out.add(int(m.group(1)))
    return out


def load():
    t = pq.read_table(BFT, columns=COLS)
    d = {c: t.column(c).to_pylist() for c in COLS}
    n = len(d["number"])

    def arr(c):
        """Скаляр на объект. Поля spins.* приходят СПИСКОМ (решений может быть
        несколько) — берём первое непустое значение, а для периода важно лишь,
        есть ли оно вообще."""
        out = np.full(n, np.nan)
        for i, v in enumerate(d[c]):
            if isinstance(v, list):
                v = next((x for x in v if x is not None), None)
            if v is not None:
                try:
                    out[i] = float(v)
                except (TypeError, ValueError):
                    pass
        return out

    return d, n, arr


def main():
    if not BFT.exists():
        sys.exit(f"нет файла {BFT} — скачай ssoBFT (см. README)")
    if not LCDB.exists():
        sys.exit(f"нет файла {LCDB} — скачай публичную выгрузку LCDB (см. README)")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    d, n, arr = load()
    a = arr("orbital_elements.semi_major_axis.value")
    H = arr("absolute_magnitude.H.value")
    inc = arr("orbital_elements.inclination.value")
    per = arr("spins.period.value")
    numbered = np.array([v is not None for v in d["number"]])

    in_lcdb = lcdb_measured()
    lcdb_hit = np.array([(v is not None and int(v) in in_lcdb) for v in d["number"]])
    measured = (~np.isnan(per)) | lcdb_hit
    print(f"объектов в ssoBFT: {n}")
    print(f"  номерных: {numbered.sum()}")
    print(f"  период есть в ssoBFT: {(~np.isnan(per)).sum()}")
    print(f"  период есть в LCDB (Oct 2023): {len(in_lcdb)}")
    print(f"  измерены хоть где-то (объединение): {measured.sum()}")

    mb = numbered & (a > A_MIN) & (a < A_MAX) & (H >= H_MIN) & (H <= H_MAX)
    print(f"\nглавный пояс a={A_MIN}-{A_MAX}, H={H_MIN}-{H_MAX}: {mb.sum()}")
    print(f"  из них период уже есть: {(mb & measured).sum()}")
    free = mb & ~measured
    print(f"  СВОБОДНЫХ (период не публиковался): {free.sum()}")

    # Для сравнения — популяции, которые прежний отбор затягивал случайно.
    troj = numbered & (a > 4.8) & (a < 5.6) & (H >= H_MIN) & (H <= H_MAX)
    hilda = numbered & (a >= 3.5) & (a <= 4.2) & (H >= H_MIN) & (H <= H_MAX)
    print(f"\nтроянцы a=4.8-5.6: всего {troj.sum()}, свободных {(troj & ~measured).sum()}")
    print(f"Hilda a=3.5-4.2:   всего {hilda.sum()}, свободных {(hilda & ~measured).sum()}")

    idx = np.where(free)[0]
    idx = idx[np.argsort(H[idx])]
    rows = [{"number": int(d["number"][i]), "name": d["name"][i],
             "class": d["class"][i], "a": round(float(a[i]), 3),
             "inc": None if np.isnan(inc[i]) else round(float(inc[i]), 1),
             "H": round(float(H[i]), 2),
             "diameter_km": (None if d["diameter.value"][i] is None
                             else round(float(d["diameter.value"][i]), 1))}
            for i in idx]

    print("\nсамые яркие свободные цели главного пояса:")
    for r in rows[:15]:
        print(f"  ({r['number']:>6}) {str(r['name'])[:22]:22s} H={r['H']:5.2f} "
              f"a={r['a']:.2f} i={r['inc']} {r['class']}")

    OUT.write_text(json.dumps({"generated": "ssoBFT", "criteria":
                               {"a": [A_MIN, A_MAX], "H": [H_MIN, H_MAX],
                                "rule": "нет ни одного spins.period.value"},
                               "targets": rows}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"\n-> {OUT} ({len(rows)} целей)")

    if len(sys.argv) > 2 and sys.argv[1] == "--write":
        want = int(sys.argv[2])
        state = (json.loads(TARGETS.read_text(encoding="utf-8")) if TARGETS.exists()
                 else {"queue": [], "done": []})
        have = {int(t["number"]) for t in state["queue"]}
        have |= {int(v["number"]) for v in state["done"]}
        add = [r for r in rows if r["number"] not in have][:want]
        state["queue"].extend(add)
        if add:  # пустое добавление происхождение очереди не меняет
            src = f"{BFT.name} без периода, минус {LCDB.name}"
            old = state.get("queue_source")
            state["queue_source"] = src if not old or src in old else f"{old}; {src}"
        TARGETS.write_text(json.dumps(state, ensure_ascii=False, indent=1),
                           encoding="utf-8")
        print(f"добавлено в очередь: {len(add)} целей")


if __name__ == "__main__":
    main()
