#!/usr/bin/env python3
"""Nebo: отбор целей для АУДИТА сомнительных литературных периодов.

Идея (Codex, 2026-08-07, ранг 1 в разборе направлений): среди опубликованных
периодов есть слабые решения — старые однонаблюдательные работы, суточные
алиасы, гармоники P/2, прямо конфликтующие публикации. Наши два независимых
ряда (Fink/ZTF × Gaia DR3) могут такие случаи разрешать. Канал — MPB.

Четыре класса сомнительности (приоритет в этом порядке):
  ambiguous     — объект в lc_ambiguous_pub.txt: в литературе конфликтующие
                  решения (готовый список конфликтов от кураторов LCDB);
                  внутри класса сомнительное U идёт раньше надёжного;
  base-conflict — периоды LCDB и ssoBFT не сводятся друг к другу ни ×1, ни
                  ×2/×0.5 (агрегаторы приняли РАЗНЫЕ решения — межбазовый
                  конфликт, который никто явно не разбирал);
  lowU          — качество принятого решения U ≤ 2 (1, 1+, 2-, 2; «2+» не
                  берём — это «почти надёжно», аудит там даст мало);
  old-single    — единственное решение с периодом, и оно старше OLD_YEAR
                  (одноаппаратурная работа, перепроверок не было).

Яркость/орбиту берём из ssoBFT (не парсим H из LCDB — там свои шкалы и дыры).
Года работ в ssoBFT-выгрузке нет (только spins.period/ориентация/technique),
поэтому «переизмерен ли объект после заморозки LCDB Oct 2023» отборщик знать
не может — это выясняет run_audit на этапе новизны (check_survey_catalogs).

Наблюдаемость по склонению НЕ проверяется здесь — её на лету считает
ztf_visibility() в конвейере (эфемерида нужна на момент прогона).

Запуск:
  python select_audit_targets.py              — сводка, топ очереди, ничего не пишет
  python select_audit_targets.py --write      — записать state/audit_targets.json
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).parent
LCDB_DIR = HERE / "data" / "lcdb"
SUMMARY = LCDB_DIR / "lc_summary_pub.txt"
AMBIGUOUS = LCDB_DIR / "lc_ambiguous_pub.txt"
DETAILS = LCDB_DIR / "lc_details_pub.txt"
BFT = HERE / "data" / "ssobft" / "ssoBFT-latest_Asteroid.parquet"
OUT = HERE / "state" / "audit_targets.json"

# Популяция: главный пояс + Hilda + троянцы — то, что ZTF реально
# фотометрирует и на чём конвейер откалиброван. ТНО (сортировка по H тащит
# их в топ — грабля прогона №2) и NEA с их быстрой геометрией — вон.
A_MIN, A_MAX = 2.0, 5.6
# Ярче — лучше ряд; H<=15 в оппозиции даёт V<~19 для главного пояса.
# H_MIN отсекает гигантов: ярче V~13 ZTF сатурируется, алертов почти нет.
H_MIN, H_MAX = 9.0, 15.0
# «Старым» считаем решение до этого года: сплошная ПЗС-эра и survey-перепроверки
# начались позже, а фотографическая фотометрия 60-90-х регулярно давала алиасы.
OLD_YEAR = 2000
LOW_U = {"1", "1-", "1+", "2-", "2"}
# Допуск сведения периодов двух баз: относительное отклонение от отношений
# 1, 2, 1/2 (разные работы часто публикуют гармоники одного решения).
FAMILY_TOL = 0.02


def head_number(ln):
    """Номер астероида из первой колонки (ширина 10), терпимо к флагу «*».

    Формат LCDB: «   1543 * Bourgeois…» — звёздочка сразу после номера.
    Прежний regex `\\s*(\\d+)\\s{2,}` такие строки терял, и у объектов со
    звёздочкой не находились ни решения, ни сам объект.
    """
    s = ln[:10].replace("*", " ").strip()
    return int(s) if s.isdigit() else None


def is_solution_line(ln):
    """Строка-решение: первая колонка пуста (учитывая «*»), дальше текст."""
    return bool(ln.strip()) and not ln[:10].replace("*", " ").strip()


def same_family(p1, p2, tol=None):
    """Сводятся ли периоды как одно решение (равенство или гармоника ×2/×0.5).

    Для сверхмедленных допуск шире: у периодов в сотни-тысячи часов сама
    точность измерения — часы и десятки часов, 1170 против 1200 — согласие,
    а не конфликт. Гармоники ×3 сознательно НЕ в семье: трёхгорбые кривые
    редки, и такое расхождение пусть разбирает аудит.
    """
    try:
        p1, p2 = float(p1), float(p2)
    except (TypeError, ValueError):
        return True
    if not (np.isfinite(p1) and np.isfinite(p2) and p1 > 0 and p2 > 0):
        return True  # нечего сравнивать — конфликтом не считаем
    if tol is None:
        tol = FAMILY_TOL if max(p1, p2) < 100.0 else 0.05
    # лог-дистанция симметрична к перестановке аргументов (рулинг Codex:
    # abs(r-k)/k у порога давал разный ответ для (a,b) и (b,a))
    r = np.log(p1 / p2)
    return any(abs(r - np.log(k)) < np.log1p(tol) for k in (0.5, 1.0, 2.0))


def parse_summary():
    """Главные строки lc_summary: number -> dict(name, period, u).

    Формат фиксированных колонок; позиции берём из заголовка (строка 3),
    как в select_targets_bft.lcdb_measured().
    """
    lines = SUMMARY.read_text(encoding="latin-1").splitlines()
    hdr = lines[3]
    i_name = hdr.index("NAME")
    i_desig = hdr.index("DESIG")
    i_per, i_desc = hdr.index("PERIOD"), hdr.index("P DESC")
    i_amax = hdr.index("AMAX")
    i_u = hdr.index("U  NOTES")
    i_notes = hdr.index("NOTES")
    out = {}
    for ln in lines[5:]:
        num = head_number(ln)
        if num is None:
            continue
        per = ln[i_per:i_desc].strip()
        if not per:
            continue
        try:
            per_val = float(per.replace(" ", ""))
        except ValueError:
            continue  # «периоды» вида ">24." или "~12" аудиту не мешают, но числом не являются
        out[num] = {
            "name": ln[i_name:i_desig].strip(),
            "period_lit": per_val,
            "u": ln[i_u:i_notes].strip(),
            "amax": ln[i_amax:i_u].strip(),
        }
    return out


def parse_ambiguous():
    """number -> список альтернативных периодов из строк-решений.

    Периоды берём из фиксированных колонок Per1..Per4 заголовка — regex по
    хвосту строки путал периоды с амплитудами, когда часть колонок пуста
    (у (объект X) в альтернативы попадала амплитуда 0.02).
    """
    lines = AMBIGUOUS.read_text(encoding="latin-1").splitlines()
    hdr = lines[3]
    spans = []
    for a, b in (("Per1", "Amp1"), ("Per2", "Amp2"),
                 ("Per3", "Amp3"), ("Per4", "Amp4")):
        spans.append((hdr.index(a), hdr.index(b)))

    def periods(ln):
        out = []
        for i0, i1 in spans:
            s = ln[i0:i1].strip()
            if s:
                try:
                    out.append(float(s))
                except ValueError:
                    pass
        return out

    out = {}
    cur = None
    for ln in lines[5:]:
        num = head_number(ln)
        if num is not None:
            cur = num
            out.setdefault(cur, [])
            continue
        if cur is None:
            continue
        if is_solution_line(ln):
            out[cur].extend(periods(ln))
        elif not ln.strip():
            cur = None
    return {k: sorted(set(v)) for k, v in out.items() if v}


def parse_details():
    """number -> (n_solutions_with_period, последний год решения)."""
    lines = DETAILS.read_text(encoding="latin-1").splitlines()
    hdr = lines[3]
    i_per, i_desc = hdr.index("PERIOD"), hdr.index("P DESC")
    out = {}
    cur = None
    for ln in lines[5:]:
        num = head_number(ln)
        if num is not None:
            cur = num
            out[cur] = {"n_sol": 0, "years": []}
            continue
        if cur is None:
            continue
        if is_solution_line(ln):
            per = ln[i_per:i_desc].strip().replace(" ", "")
            try:
                float(per)  # решением считаем только ЧИСЛОВОЙ период
            except ValueError:
                continue    # «>24.», «~12», пусто — не решение (рулинг Codex)
            out[cur]["n_sol"] += 1
            # без \b: год часто приклеен к суффиксу («Behrend 2005web»)
            ym = re.search(r"(19\d{2}|20[0-2]\d)", ln[10:40])
            if ym:
                out[cur]["years"].append(int(ym.group(1)))
    return out


def bft_lookup():
    """number -> H, a, class и периоды решений ssoBFT (может быть несколько)."""
    cols = ["number", "class", "spins.period.value",
            "orbital_elements.semi_major_axis.value",
            "absolute_magnitude.H.value"]
    t = pq.read_table(BFT, columns=cols)
    d = {c: t.column(c).to_pylist() for c in cols}
    out = {}
    for i, num in enumerate(d["number"]):
        if num is None:
            continue
        spins = d["spins.period.value"][i]
        if not isinstance(spins, list):
            spins = [spins]
        out[int(num)] = {
            "H": d["absolute_magnitude.H.value"][i],
            "a": d["orbital_elements.semi_major_axis.value"][i],
            "class": d["class"][i],
            "periods_bft": [float(x) for x in spins if x is not None],
        }
    return out


def main():
    for p in (SUMMARY, AMBIGUOUS, DETAILS, BFT):
        if not p.exists():
            sys.exit(f"нет файла {p}")

    summary = parse_summary()
    ambig = parse_ambiguous()
    details = parse_details()
    bft = bft_lookup()
    print(f"LCDB summary: {len(summary)} объектов с числовым периодом")
    print(f"LCDB ambiguous: {len(ambig)} объектов с конфликтом решений")

    # Ранг сомнительности принятого решения — для сортировки внутри классов:
    # объекты с ambiguous-конфликтом при слабом U интереснее, чем при U=3.
    def u_rank(u):
        if u in LOW_U:
            return 0
        if u.startswith("2"):
            return 1
        return 2

    rows = []
    for num, s in summary.items():
        info = bft.get(num)
        if (info is None or info["H"] is None
                or not (H_MIN <= float(info["H"]) <= H_MAX)
                or info["a"] is None
                or not (A_MIN <= float(info["a"]) <= A_MAX)):
            continue
        det = details.get(num, {"n_sol": 0, "years": []})
        # Межбазовый конфликт = НИ ОДНО решение ssoBFT не сводится с LCDB.
        # Смешанный набор (есть и совпадающее, и постороннее решение) — это
        # внутренняя неоднозначность ssoBFT, не конфликт баз (рулинг Codex:
        # прежний any() объявлял конфликтом объект с совпадающим решением).
        bft_off = [p for p in info["periods_bft"]
                   if not same_family(s["period_lit"], p)]
        bft_confl = bool(bft_off) and len(bft_off) == len(info["periods_bft"])
        bft_mixed = bool(bft_off) and not bft_confl
        # Несводимая альтернатива = в литературе есть период ВНЕ семьи
        # принятого (не просто выбор P против 2P — тот наши данные тоже
        # не всегда разводят, harmonic_test подтверждает только 2P).
        alt_nonfam = [p for p in ambig.get(num, [])
                      if not same_family(s["period_lit"], p)]
        why = None
        if num in ambig:
            why = "ambiguous"
        elif bft_confl:
            why = "base-conflict"
        elif s["u"] in LOW_U:
            why = "lowU"
        elif (det["n_sol"] == 1 and det["years"]
              and max(det["years"]) < OLD_YEAR):
            why = "old-single"
        if why is None:
            continue
        rows.append({
            "number": num, "name": s["name"], "why": why,
            "period_lit": s["period_lit"], "u": s["u"],
            "alt_periods": ambig.get(num, []),
            "alt_nonfamily": alt_nonfam,
            "periods_bft": info["periods_bft"],
            "bft_mixed": bft_mixed,
            "n_solutions": det["n_sol"],
            "last_year": max(det["years"]) if det["years"] else None,
            "H": round(float(info["H"]), 2),
            "a": (None if info["a"] is None else round(float(info["a"]), 3)),
            "class": info["class"],
        })

    prio = {"ambiguous": 0, "base-conflict": 1, "lowU": 2, "old-single": 3}
    # Внутри ambiguous вперёд идут настоящие конфликты (alt вне семьи
    # принятого), гармонические «P или 2P» — следом.
    rows.sort(key=lambda r: (prio[r["why"]],
                             0 if r["alt_nonfamily"] else 1,
                             u_rank(r["u"]), r["H"]))

    n_by = {}
    for r in rows:
        n_by[r["why"]] = n_by.get(r["why"], 0) + 1
    print(f"\nцелей аудита после фильтра H<={H_MAX}: {len(rows)}")
    for k, v in sorted(n_by.items(), key=lambda kv: prio[kv[0]]):
        print(f"  {k}: {v}")

    print("\nтоп очереди:")
    for r in rows[:20]:
        extra = f" alt={r['alt_periods']}" if r["alt_periods"] else ""
        if r["why"] == "base-conflict":
            extra = f" bft={r['periods_bft']}"
        print(f"  ({r['number']:>6}) {r['name'][:20]:20s} {r['why']:13s} "
              f"P_lit={r['period_lit']:>9.4f}ч U={r['u']:2s} H={r['H']:5.2f} "
              f"sol={r['n_solutions']} y={r['last_year']}{extra}")

    if "--write" in sys.argv:
        # done СЛИВАЕТСЯ, а не затирается: пересборка очереди не должна
        # уничтожать историю аудитов (рулинг Codex).
        done = []
        if OUT.exists():
            done = json.loads(OUT.read_text(encoding="utf-8")).get("done", [])
        OUT.write_text(json.dumps(
            {"generated": "select_audit_targets.py",
             "criteria": {"H": [H_MIN, H_MAX], "a": [A_MIN, A_MAX],
                          "old_year": OLD_YEAR, "low_u": sorted(LOW_U)},
             "note": "аудит вслепую: конвейер НЕ должен видеть period_lit "
                     "до вынесения собственного вердикта (run_audit.py)",
             "queue": rows, "done": done},
            ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n-> {OUT} ({len(rows)} целей; done сохранён: {len(done)})")


if __name__ == "__main__":
    main()
