# -*- coding: utf-8 -*-
"""Запрос к ЖИВОМУ LCDB (minplanobs.org) — не к замороженной выгрузке Oct 2023.

Публичный файл lc_summary_pub.txt заморожен, а сайт отдаёт свежие работы
(проверено на (6137): 6.932ч Fauerbach+2024, которого в файле нет).
Обязательный шаг проверки новизны кандидата.

    python check_lcdb_live.py 2412 3475 7605
"""
import re
import sys
import urllib.parse
import urllib.request

URL = "https://minplanobs.org/mpinfo/php/lcdbsummaryquery.php"
TAG = re.compile(r"<[^>]+>")


def query(number: int, timeout: int = 60) -> list[str]:
    """Строки таблицы LCDB по номеру астероида (пустой список = записи нет)."""
    fields = [("submit", "Submit"), ("Fields[]", "Number"), ("Fields[]", "Name"),
              ("NumberLow", str(number)), ("NumberHigh", str(number)),
              ("NameOptions", "Any"), ("NameSearch", ""),
              ("Fields[]", "Period"), ("PeriodDisplay", "Hours"),
              ("Fields[]", "BlankPeriods"), ("MaxRows", "50")]
    data = urllib.parse.urlencode(fields).encode()
    req = urllib.request.Request(URL, data=data,
                                 headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        html = resp.read().decode("utf-8", "replace")
    rows = []
    for chunk in html.split('<tr valign="center">')[1:]:
        text = TAG.sub(" ", chunk.split("</tr>")[0])
        text = " ".join(text.split())
        if text:
            rows.append(text)
    return rows


def published_period(number: int, timeout: int = 60):
    """Опубликованный период из ЖИВОГО LCDB или None.

    Живой LCDB отдаёт строку одним куском без разметки полей, поэтому период
    вылавливается по самопроверяющемуся признаку: в выгрузке рядом стоят
    Period (часы) и Freq (оборотов в сутки), и их произведение равно 24.
    Так парсер не зависит от порядка и числа колонок — он либо находит
    согласованную пару, либо честно возвращает None.

    Заведено 11.08.2026 после того, как (26187) 1996 XA27 прошёл весь конвейер
    и вышел в CANDIDATE-crossvalidated, хотя его период 6.510 ч (U=3) лежал
    в живом LCDB: очередь целей строится по ssoBFT + ЗАМОРОЖЕННОЙ выгрузке
    LCDB (Oct 2023), а результат опубликован в MPB 51-4 (2024).
    """
    try:
        rows = query(number, timeout=timeout)
    except Exception:
        return None                      # сеть молчит — не блокируем прогон
    for row in rows:
        if not row.split() or not row.split()[0].isdigit():
            continue                     # шапка таблицы
        if int(row.split()[0]) != number:
            continue
        nums = []
        for tok in row.split():
            try:
                nums.append(float(tok))
            except ValueError:
                nums.append(None)
        for a, b in zip(nums, nums[1:]):
            if a and b and a > 0 and b > 0 and abs(a * b - 24.0) < 0.24:
                return a
    return None


def main() -> None:
    for arg in sys.argv[1:]:
        num = int(arg)
        print(f"=== ({num}) ===")
        try:
            rows = query(num)
        except Exception as exc:  # сеть/сайт — не роняем прогон
            print(f"  ⚠ запрос не прошёл: {exc}")
            continue
        if not rows:
            print("  ✅ в живом LCDB записи нет")
            continue
        for row in rows:
            print(f"  {row}")
        has_period = any(re.search(r"\d+\.\d+", r.split(str(num), 1)[-1]) for r in rows)
        print("  ⚠ есть числа в строке — смотреть глазами"
              if has_period else "  ✅ период пуст")


if __name__ == "__main__":
    main()
