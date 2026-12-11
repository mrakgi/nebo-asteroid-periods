# -*- coding: utf-8 -*-
"""Меряет не предпосылку загрязнения, а сам сдвиг фотометрии.

Ответ на рецензию Codex 2026-08-14: `cutout_check.py` показывал, насколько
яркий стационарный источник МОГ бы оставить остаток вычитания, но не величину
остатка. Правильная конечная величина — стандартизованный остаток точки
относительно модели, подогнанной ТОЛЬКО по чистым точкам. Если наложение
портит `magpsf`, помеченные точки обязаны систематически уезжать от модели,
а величина отъезда — коррелировать с мерами загрязнения.

Заодно закрываются ещё три замечания:
  - метрика яркого соседа (кольцо 3-8 px) теперь тоже участвует в маске;
  - удаление идёт БЛОКАМИ ПО НОЧАМ, а не отдельными точками (десять точек
    (объект X) сидят всего на трёх ночах, и ночной бутстрэп — единственный
    честный способ считать их вклад);
  - период уточняется на тонкой сетке, а не берётся узлом основной.

Запуск: python cutout_residuals.py 9410 --period <P, ч>
"""
import argparse
import json
from pathlib import Path

import numpy as np

import fink_asteroid as fa
import run_ztf_periods as rz

HERE = Path(__file__).parent
NEIGH_SIGMA = 20.0     # яркий сосед в кольце 3-8 px — тоже повод пометить кадр


def load_metrics(number):
    p = HERE / "state" / "cutouts" / f"{number}_check.json"
    return json.loads(p.read_text(encoding="utf-8"))


def masks(rows, thresh, neigh_sigma=NEIGH_SIGMA):
    """Три маски: центральное наложение, яркий сосед, объединение."""
    def val(r, k):
        v = r.get(k)
        return v if (v is not None and np.isfinite(v)) else np.nan

    centre, neigh = set(), set()
    for r in rows:
        if not r.get("ok"):
            continue
        mjd = round(float(r["mjd"]), 5)
        if (val(r, "ratio") > thresh) or (val(r, "snr_tmpl") > 5.0):
            centre.add(mjd)
        if val(r, "neigh_sigma") > neigh_sigma:
            neigh.add(mjd)
    return centre, neigh, centre | neigh


def refine(d, p0, half_width=0.02, n=8001, passes=3):
    """Период на тонкой сетке вокруг p0 (half_width — в долях периода).

    Сетка сужается вокруг найденного максимума `passes` раз. Один проход
    из 8001 узлов на полуширине 2 % даёт шаг около 4.9e-5 ч — этого мало,
    чтобы говорить о сдвигах в единицы 1e-5 ч (замечание Codex, круг 2,
    2026-08-14: заявленное число не воспроизводилось приложенным кодом).
    Три прохода доводят шаг до ~1e-8 ч, то есть заведомо ниже любой
    обсуждаемой величины.
    """
    m, _b, _f = rz.reduce_ztf(d)
    ls, _f2, _p2 = rz.multiband_ls(d["mjd"], m, d["err"], d["fid"])
    f0, w = 24.0 / p0, half_width
    best, pw_max = f0, 0.0
    for _ in range(passes):
        grid = np.linspace(best * (1 - w), best * (1 + w), n)
        pw = ls.power(grid)
        best, pw_max = grid[np.argmax(pw)], float(pw.max())
        w = 4.0 * w / n          # новая полуширина — пара шагов прошлой сетки
    return 24.0 / best, pw_max


def residuals(d, period, fit_idx):
    """Стандартизованные остатки ВСЕХ точек к модели, подогнанной по fit_idx."""
    m, _b, _f = rz.reduce_ztf(d)
    phase = np.mod(d["mjd"] * 24.0 / period, 1.0)
    X = np.vstack([np.ones_like(phase),
                   np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase),
                   np.sin(4 * np.pi * phase), np.cos(4 * np.pi * phase)]).T
    W = 1.0 / d["err"][fit_idx]
    cf, *_ = np.linalg.lstsq(X[fit_idx] * W[:, None], m[fit_idx] * W, rcond=None)
    return (m - X @ cf) / d["err"], cf


def spearman(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 8:
        return np.nan
    rx = np.argsort(np.argsort(x[ok])).astype(float)
    ry = np.argsort(np.argsort(y[ok])).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("number", type=int)
    ap.add_argument("--period", type=float, required=True, help="период кривой блеска, ч")
    ap.add_argument("--thresh", type=float, default=0.30)
    args = ap.parse_args()

    rows = load_metrics(args.number)
    centre, neigh, both = masks(rows, args.thresh)
    print(f"маски: центральное наложение {len(centre)}, яркий сосед >{NEIGH_SIGMA:g}σ "
          f"{len(neigh)}, объединение {len(both)}")

    d = fa.fetch_fink(args.number, verbose=False)
    d, _ = fa.best_apparition(d, verbose=False)
    key = np.round(d["mjd"], 5)
    is_bad = np.isin(key, list(both))
    clean = np.where(~is_bad)[0]
    print(f"точек {len(key)}, помечено {int(is_bad.sum())}, "
          f"ночей всего {fa.n_nights(d)}")

    # --- главный тест: уезжают ли помеченные точки от чистой модели
    # И период, и модель подгоняются ТОЛЬКО по чистым точкам, иначе помеченные
    # участвуют в определении того, от чего их же отклонение меряется
    # (замечание Codex, круг 2, 2026-08-14).
    P, _pw = refine(fa.subset(d, clean), args.period)
    P_all, _ = refine(d, args.period)
    print(f"период по ЧИСТЫМ точкам: {P:.6f} ч; по всем: {P_all:.6f} ч; "
          f"расхождение {abs(P - P_all) / P * 100:.4f}%")
    res, _cf = residuals(d, P, clean)
    rb, rc = res[is_bad], res[~is_bad]
    print(f"\nмодель подогнана по {len(clean)} чистым точкам при P={P:.5f} ч")
    print(f"  стандартизованный остаток, чистые:    среднее {rc.mean():+.3f}, "
          f"медиана |r| {np.median(np.abs(rc)):.3f}, размах {rc.min():+.1f}..{rc.max():+.1f}")
    print(f"  стандартизованный остаток, помеченные: среднее {rb.mean():+.3f}, "
          f"медиана |r| {np.median(np.abs(rb)):.3f}, размах {rb.min():+.1f}..{rb.max():+.1f}")
    obs = rb.mean() - rc.mean()
    # Значимость смещения — перестановками ЦЕЛЫМИ НОЧАМИ, а не по точкам:
    # наивная ошибка среднего игнорирует и разброс самих помеченных точек, и
    # то, что они сидят кучами по ночам (замечание Codex, круг 2, 2026-08-14).
    nights_all = rz.night_blocks(d["mjd"])
    bad_n = set(nights_all[is_bad])
    uniq_n = np.unique(nights_all)
    rng_p = np.random.default_rng(17)
    null = []
    for _ in range(2000):
        pick = set(rng_p.choice(uniq_n, size=len(bad_n), replace=False))
        sel = np.isin(nights_all, list(pick))
        if sel.sum() and (~sel).sum():
            null.append(res[sel].mean() - res[~sel].mean())
    null = np.array(null)
    p_perm = float((np.abs(null) >= abs(obs)).mean())
    print(f"  смещение помеченных относительно чистых: {obs:+.3f} сигмы точки")
    print(f"  перестановка ЦЕЛЫМИ ночами x{len(null)}: нулевое распределение "
          f"sd={null.std():.3f}, доля |нуль| >= |набл.| = {p_perm:.3f} "
          f"-> {'значимо' if p_perm < 0.05 else 'НЕ значимо'}")

    # --- коррелирует ли отъезд с мерами загрязнения
    by_mjd = {round(float(r["mjd"]), 5): r for r in rows if r.get("ok")}
    for k, lab in (("snr_tmpl", "SNR шаблона"), ("ratio", "шаблон/астероид"),
                   ("neigh_sigma", "яркий сосед")):
        v = np.array([by_mjd.get(x, {}).get(k, np.nan) for x in key], dtype=float)
        print(f"  ранговая корреляция |остаток| с «{lab}»: "
              f"{spearman(v, np.abs(res)):+.3f}   (со знаковым остатком: "
              f"{spearman(v, res):+.3f})")

    # --- удаление БЛОКАМИ ПО НОЧАМ + сравнение с удалением случайных ночей
    nights = rz.night_blocks(d["mjd"])
    bad_nights = set(nights[is_bad])
    keep = np.where(~np.isin(nights, list(bad_nights)))[0]
    P_cut, _ = refine(fa.subset(d, keep), args.period)
    print(f"\nудаление ЦЕЛИКОМ {len(bad_nights)} ночей с наложениями "
          f"({len(key) - len(keep)} точек): P={P_cut:.5f} ч, "
          f"сдвиг {abs(P_cut - P) / P * 100:.4f}%")
    rng = np.random.default_rng(5)
    uniq = np.unique(nights)
    sh = []
    for _ in range(60):
        drop = rng.choice(uniq, size=len(bad_nights), replace=False)
        idx = np.where(~np.isin(nights, drop))[0]
        sh.append(abs(refine(fa.subset(d, idx), args.period)[0] - P) / P * 100)
    print(f"контроль: удаление такого же числа СЛУЧАЙНЫХ ночей x60 — сдвиг "
          f"медиана {np.median(sh):.4f}%, 90-й проц. {np.percentile(sh, 90):.4f}%, "
          f"макс {max(sh):.4f}%")
    q = float((np.array(sh) >= abs(P_cut - P) / P * 100).mean())
    print(f"наблюдённый сдвиг лежит на {100 * (1 - q):.0f}-м процентиле случайных "
          f"— {'типичен' if q > 0.1 else 'ВЫДЕЛЯЕТСЯ'}")

    # --- ночной блочный бутстрэп: доверительный интервал периода
    boots = []
    for _ in range(200):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.where(nights == n)[0] for n in pick])
        try:
            boots.append(refine(fa.subset(d, idx), args.period)[0])
        except (ValueError, np.linalg.LinAlgError):
            pass
    boots = np.array(boots)
    inside = np.abs(boots - P) / P < 0.01
    print(f"\nночной блочный бутстрэп x{len(boots)}: в семье {inside.sum()}/{len(boots)}; "
          f"P = {np.median(boots):.4f} ч, 68% интервал "
          f"[{np.percentile(boots[inside], 16):.4f}, {np.percentile(boots[inside], 84):.4f}]")


if __name__ == "__main__":
    main()
