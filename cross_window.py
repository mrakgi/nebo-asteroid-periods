# -*- coding: utf-8 -*-
"""Nebo: процентиль Gaia на периоде ZTF с УЧЁТОМ РАЗНОГО РАЗРЕШЕНИЯ.

Зачем. Действующий критерий кросс-валидации (`combine_periods.gaia_pct_at_ztf`)
берёт мощность Gaia в ОДНОЙ точке частоты — ровно на периоде ZTF. Но базы рядов
разные: оппозиция ZTF ~200-280 сут, ряд Gaia ~700-1000 сут, то есть частотный
элемент Gaia в 3-5 раз уже. Период, известный из ZTF с точностью до его
собственного элемента, накрывает несколько элементов Gaia, и попадание «мимо
на один элемент» читается как «Gaia не подтверждает».

Честная версия: берём максимум мощности Gaia в окне шириной с частотный элемент
ZTF вокруг периода ZTF, а нулевое распределение строим из максимумов по ВСЕМ
окнам той же ширины (иначе максимум по окну сам по себе завысит процентиль).

Запуск: python cross_window.py <номер> [...]
"""

import sys

import numpy as np

import warnings
warnings.filterwarnings("ignore")

from combine_periods import common_grid, gaia_power, ztf_power, peaks_of  # noqa: E402
from run_daily import collect_series  # noqa: E402


def window_pct(freq, power, f0, half_width):
    """(значение, процентиль) максимума мощности в окне ±half_width вокруг f0.

    Нулевое распределение — максимумы по скользящим окнам той же ширины, так
    что сравнение честное: максимум по окну сравнивается с максимумами по окну.
    """
    step = freq[1] - freq[0]
    half = max(int(round(half_width / step)), 1)
    sel = (freq >= f0 - half_width) & (freq <= f0 + half_width)
    if not sel.any():
        return None, None
    value = float(power[sel].max())
    n = len(power)
    win = 2 * half + 1
    if win >= n:
        return value, 100.0
    # максимумы по всем непересекающимся окнам ширины win
    trimmed = power[: (n // win) * win].reshape(-1, win).max(axis=1)
    return value, 100.0 * float((trimmed < value).mean())


def analyze(number, verbose=True):
    freq = common_grid(1200.0)
    d, summary, _ = collect_series(number, "", verbose=False)
    if d is None:
        print(f"({number}): ряда ZTF нет")
        return None
    pz, info_z = ztf_power(number, freq, data=d, summary=summary)
    pg, info_g = gaia_power(number, freq)
    if pz is None or pg is None:
        print(f"({number}): второго ряда нет — {info_g}")
        return None

    t_ztf = float(d["mjd"].max() - d["mjd"].min())
    df_ztf = 1.0 / max(t_ztf, 1.0)          # частотный элемент ZTF, 1/сут
    p_ztf = peaks_of(freq, pz)[0][0]

    rows = []
    for k in (1.0, 0.5, 2.0):
        f0 = 24.0 / (p_ztf * k)
        if not (freq[0] <= f0 <= freq[-1]):
            continue
        val, pct = window_pct(freq, pg, f0, df_ztf / 2.0)
        if pct is not None:
            rows.append((k, 24.0 / f0, val, pct))
    best = max(rows, key=lambda r: r[3]) if rows else None

    if verbose:
        print(f"=== ({number}) окно-совместимый процентиль Gaia ===")
        print(f"  {info_z}")
        print(f"  {info_g}")
        print(f"  база ZTF {t_ztf:.0f} сут -> элемент {df_ztf:.5f} 1/сут; "
              f"период ZTF {p_ztf:.4f} ч")
        for k, p_h, val, pct in rows:
            print(f"    ×{k:<4g} P={p_h:8.4f}ч  max(Gaia в окне)={val:.3f}  "
                  f"процентиль {pct:.1f}%")
        if best:
            print(f"  -> лучший: ×{best[0]:g}, процентиль {best[3]:.1f}%")
    return {"number": number, "p_ztf_h": p_ztf, "t_ztf_days": t_ztf,
            "rows": rows, "best_pct": best[3] if best else None,
            "best_k": best[0] if best else None}


def main():
    for arg in sys.argv[1:]:
        analyze(int(arg))
        print()


if __name__ == "__main__":
    main()
