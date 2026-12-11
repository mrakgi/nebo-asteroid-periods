#!/usr/bin/env python3
"""Nebo: совместная проверка периода по Gaia DR3 и ZTF.

Смысл: у каждого ряда своя оконная функция и своё семейство алиасов. У Gaia
(25-60 транзитов за 3 года, наблюдатель в L2) алиасы одни, у ZTF (десятки ночей
одной оппозиции с Паломара) — совсем другие. Ложный пик живёт в одном ряду и
умирает в другом; истинный период обязан быть силён в обоих. Поэтому решающий
критерий — не значимость в одном наборе, а СОВПАДЕНИЕ двух независимых.

Считаем нормированные периодограммы обоих рядов на общей сетке частот и берём
произведение. Отдельно печатаем перекрёстную таблицу: где стоят топ-пики одного
ряда по мощности другого (с учётом отношений 1:2 и 2:1 — форма кривой меняется
с аспектом, и фундаментальная гармоника может отличаться вдвое).

Запуск: python combine_periods.py <номер> [...]
"""

import sys

import numpy as np

import warnings
warnings.filterwarnings("ignore")

from astropy.timeseries import LombScargle, LombScargleMultiband  # noqa: E402

from run_asteroids import (fetch_gaia, fetch_ephem, reduce_mags,  # noqa: E402
                           PERIOD_MIN_H, PERIOD_MAX_H, MIN_POINTS)
from ztf_asteroid import fetch_ztf, summarize, FID_NAME  # noqa: E402
from run_ztf_periods import reduce_ztf  # noqa: E402

FREQ_MIN, FREQ_MAX = 24.0 / PERIOD_MAX_H, 24.0 / PERIOD_MIN_H   # 1/сут


def common_grid(baseline_days, oversample=8):
    """Сетка частот с шагом по самому длинному ряду."""
    df = 1.0 / (oversample * max(baseline_days, 1.0))
    return np.arange(FREQ_MIN, FREQ_MAX, df)


def gaia_power(number, freq):
    jd, g, err = fetch_gaia(number)
    if len(jd) < MIN_POINTS:
        return None, f"Gaia: точек {len(jd)} — мало"
    r, delta, alpha = fetch_ephem(number, jd)
    m_red, _ = reduce_mags(g, r, delta, alpha)
    t = jd - jd[0]
    ls = LombScargle(t, m_red, err)
    return ls.power(freq), (f"Gaia: {len(jd)} транзитов, база {t[-1]:.0f} сут, "
                            f"σ={np.median(err):.3f}")


def ztf_power(number, freq, days_back=200, data=None, summary=None):
    """Периодограмма ряда ZTF на общей сетке частот.

    `data` — уже собранный ряд (с 2026-08-05 первичный источник Fink, и ряд
    приходит уже обрезанным по лучшей оппозиции). Без него функция сама лезет
    в ALeRCE, как раньше; в связке с Fink это давало «пусто в конусах» и
    срывало кросс-проверку.
    """
    if data is not None:
        d = data
        if len(d.get("mjd", [])) < 25:
            return None, summary or "ряд слишком короткий"
        m_red, _, _ = reduce_ztf(d)
        t = d["mjd"] - d["mjd"][0]
        bands = np.array([FID_NAME.get(f, str(f)) for f in d["fid"]])
        ls = LombScargleMultiband(t, m_red, bands, dy=d["err"],
                                  nterms_base=2, nterms_band=0)
        return ls.power(freq), (summary or "ряд передан вызывающим кодом")
    d = fetch_ztf(number, days_back=days_back, verbose=False)
    if len(d.get("mjd", [])) < 25:
        return None, f"ZTF: {summarize(d)}"
    m_red, _, _ = reduce_ztf(d)
    t = d["mjd"] - d["mjd"][0]
    bands = np.array([FID_NAME.get(f, str(f)) for f in d["fid"]])
    ls = LombScargleMultiband(t, m_red, bands, dy=d["err"],
                              nterms_base=2, nterms_band=0)
    return ls.power(freq), summarize(d)


def peaks_of(freq, power, n=5, sep=0.05):
    out = []
    for i in np.argsort(power)[::-1]:
        p_h = 24.0 / freq[i]
        if any(abs(p_h - q[0]) / q[0] < sep for q in out):
            continue
        out.append((float(p_h), float(power[i])))
        if len(out) >= n:
            break
    return out


def pct_rank(power, value):
    """Процентиль мощности: 99.9 = пик стоит выше 99.9% сетки."""
    return 100.0 * float((power < value).mean())


def at_period(freq, power, p_h):
    i = int(np.argmin(np.abs(freq - 24.0 / p_h)))
    return float(power[i])


def analyze(number, days_back=200, ztf_data=None, ztf_summary=None):
    print(f"=== ({number}) Gaia × ZTF ===")
    freq = common_grid(1200.0)
    pg, info_g = gaia_power(number, freq)
    print("  " + info_g)
    pz, info_z = ztf_power(number, freq, days_back, data=ztf_data, summary=ztf_summary)
    print("  " + info_z)
    if pg is None or pz is None:
        print("  → совместная проверка невозможна\n")
        return None

    top_g, top_z = peaks_of(freq, pg), peaks_of(freq, pz)
    print(f"  топ Gaia: " + ", ".join(f"{p:.3f}ч({w:.2f})" for p, w in top_g))
    print(f"  топ ZTF : " + ", ".join(f"{p:.3f}ч({w:.2f})" for p, w in top_z))

    joint = (pg / pg.max()) * (pz / pz.max())
    top_j = peaks_of(freq, joint)
    print(f"  топ произведения: " + ", ".join(f"{p:.3f}ч({w:.3f})" for p, w in top_j))

    # ВЕРДИКТ даёт именно пик ПРОИЗВЕДЕНИЯ, а не топы отдельных рядов.
    # Проверено на двух астероидах с опубликованным периодом: (объект X) — пик
    # произведения 22.559ч при опубликованных 45.196ч (ровно вдвое, кривая
    # двугорбая), (21930) — 39.270ч при опубликованных 39.378ч (0.3%). При
    # этом в топ-3 СВОЕГО ряда верный период не входил ни у одного из двух:
    # каждый ряд по отдельности показывал на свой алиас.
    j_best, j_pow = top_j[0]
    j_alt = next((q for q in top_j[1:] if abs(q[0] - j_best) / j_best > 0.05), None)
    j_margin = j_pow / j_alt[1] if j_alt else float("inf")
    print(f"  → период по произведению: {j_best:.4f} ч "
          f"(отрыв от второго {j_margin:.2f}×), вращение {j_best:.4f} или {2*j_best:.4f} ч")

    print("  перекрёстная проверка (процентиль мощности в ЧУЖОМ ряду):")
    rows = []
    for src, lst, other, oname in (("Gaia", top_g, pz, "ZTF"), ("ZTF", top_z, pg, "Gaia")):
        for p_h, _ in lst[:3]:
            best = max(((k, pct_rank(other, at_period(freq, other, p_h * k)))
                        for k in (1.0, 0.5, 2.0)), key=lambda x: x[1])
            rows.append((src, p_h, oname, best[0], best[1]))
            print(f"    {src:4s} {p_h:8.3f}ч → в {oname:4s} на "
                  f"{'том же' if best[0]==1 else f'×{best[0]:g}'} периоде: "
                  f"процентиль {best[1]:.1f}%")
    agree = [r for r in rows if r[4] >= 99.0]
    if agree:
        print("  дополнительно: топ-пики, подтверждённые чужим рядом (>99 проц.): "
              + ", ".join(f"{r[1]:.3f}ч ({r[0]})" for r in agree))
    # Главное число для вердикта: насколько высоко стоит НАШ период (лидер ZTF)
    # в ряду Gaia. Совпадение пика произведения само по себе слабое — оно лишь
    # означает, что Gaia в этом месте не подавила сильный пик ZTF.
    p_ztf = top_z[0][0] if top_z else None
    pct_ztf_in_gaia = None
    if p_ztf:
        pct_ztf_in_gaia = max(pct_rank(pg, at_period(freq, pg, p_ztf * k))
                              for k in (1.0, 0.5, 2.0))
        print(f"  мощность Gaia на периоде ZTF ({p_ztf:.4f}ч, с учётом ×0.5 и ×2): "
              f"{pct_ztf_in_gaia:.1f}-й процентиль")
    print()
    return {"top_gaia": top_g, "top_ztf": top_z, "top_joint": top_j, "agree": agree,
            "gaia_pct_at_ztf": None if pct_ztf_in_gaia is None else round(float(pct_ztf_in_gaia), 1),
            "joint_period_h": round(j_best, 4), "joint_margin": round(float(j_margin), 3)}


if __name__ == "__main__":
    for a in sys.argv[1:] or ["9410"]:
        analyze(int(a))
