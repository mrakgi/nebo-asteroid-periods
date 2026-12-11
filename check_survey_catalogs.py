#!/usr/bin/env python3
"""Nebo: проверка кандидата по свежим survey-каталогам периодов.

Зачем отдельно от `check_novelty.py`. LCDB заморожен на Oct 2023, а ssoBFT/
ssoCard собирают не всё: проверка 2026-08-05 через реестр IVOA показала четыре
каталога периодов, которых нет ни там, ни там. Все они вышли после заморозки
LCDB и сделаны ровно на тех же разреженных данных, что и наш конвейер, — то
есть это самые вероятные места, где «наш» период уже опубликован.

Каталоги (VizieR, тянутся astroquery):
  J/A+A/710/A27   Euclid Ecliptic Survey, периоды вращения (июль 2026)
  J/AJ/168/181    TESS, периоды и амплитуды (SS1+TESSC1)
  J/A+A/703/A302  Kepler K2
  J/AJ/159/25     Pan-STARRS 1, кривые блеска и периоды
  локально        Li+2025 (троянцы) — data/li2025/Summary_Table.csv

Запуск: python check_survey_catalogs.py 9410 2412 ...
"""

import re
import sys
from pathlib import Path

import warnings
warnings.filterwarnings("ignore")

HERE = Path(__file__).parent
LI2025 = HERE / "data" / "li2025" / "Summary_Table.csv"

CATALOGS = [
    ("Euclid (A&A 710/A27)", "J/A+A/710/A27", ["Name"],
     ["P1h", "P2h", "P3h", "Ap2pmag"]),
    ("TESS (AJ 168/181)", "J/AJ/168/181", ["MPC", "Astorb"],
     ["Prot", "Amp", "ProtT", "ProtS", "ProtL"]),
    ("Kepler K2 (A&A 703/A302)", "J/A+A/703/A302", ["Name", "Number"],
     ["Per", "e_Per", "Ampl", "Fap"]),
    ("Pan-STARRS (AJ 159/25)", "J/AJ/159/25", ["ID"],
     ["Prot", "Per", "e_Per", "Diam"]),
]


def _norm(v):
    """Номер объекта из ячейки: '(9410)', '9410 1995 BJ1', ' 9410 ' -> '9410'."""
    s = str(v).strip().strip("()")
    m = re.match(r"^\s*(\d+)\b", s)
    return m.group(1) if m else s


def check(number, verbose=True):
    from astroquery.vizier import Vizier
    V = Vizier(columns=["**"], row_limit=-1)
    hits = []
    num = str(int(number))
    for label, cat, idcols, valcols in CATALOGS:
        try:
            tables = V.get_catalogs(cat)
        except Exception as e:
            if verbose:
                print(f"  {label}: не скачался ({type(e).__name__})")
            continue
        found = False
        for t in tables:
            for c in idcols:
                if c not in t.colnames:
                    continue
                for i, v in enumerate(t[c]):
                    if _norm(v) == num:
                        vals = {k: t[k][i] for k in valcols if k in t.colnames}
                        hits.append((label, vals))
                        found = True
        if verbose and not found:
            print(f"  {label}: нет")
    if LI2025.exists():
        import csv
        with LI2025.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if _norm(row.get("Designation", "")) == num:
                    hits.append(("Li+2025 (троянцы)", {
                        k: row.get(k) for k in
                        ("Best_Period [hours]", "Peak_Period", "Reliability_Flag")}))
    elif verbose:
        print("  Li+2025: файла нет")
    return hits


def main():
    nums = [a for a in sys.argv[1:] if a.isdigit()]
    if not nums:
        sys.exit("укажи номера астероидов")
    for n in nums:
        print(f"\n=== ({n}) ===")
        hits = check(n)
        if hits:
            print("  ⚠️ НАЙДЕН в survey-каталогах:")
            for label, vals in hits:
                print(f"    {label}: {vals}")
        else:
            print("  ✅ ни в одном из survey-каталогов не найден")


if __name__ == "__main__":
    main()
