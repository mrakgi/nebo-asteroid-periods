#!/usr/bin/env python3
"""Nebo: поиск СВЕРХМЕДЛЕННЫХ ротаторов (P > 100 ч).

Зачем. Сетка основного конвейера 2-100 ч, а объекты без периода в каталогах
смещены к медленным именно потому, что их трудно мерить (грабля 2026-08-04:
(3181) Ahnert 461 ч и (5079) Brubeck 332 ч лежат вне сетки в принципе, и
конвейер выдавал по ним уверенные ложные 4-164 ч). Codex 2026-08-07 ставит
направление вторым по эффекту и предупреждает: расширять надо МОДЕЛЬ, а не
просто диапазон LS.

Модель (совместная, ЕДИНЫЙ фит на каждой пробной частоте — рецензия Codex
2026-08-07: раздельная оценка фазового наклона γ до скана поглощала медленный
сигнал, коррелирующий с фазовым углом; вероятная причина потери Herschel):
    m(t) = C_s + γ·α(t) + Σ_{k=1,2} [A_{s,k} sin(2πk f t) + B_{s,k} cos(...)]
  где s — СЕГМЕНТ (оппозиция × фильтр): свой ноль на сегмент; гармоники —
  только у БОГАТЫХ сегментов (≥ MIN_SEG_NIGHTS ночей и ≥ MIN_SEG_POINTS
  точек), бедные удерживают нули, не раздувая модель (рецензия: 5 параметров
  на 10 точек — переобучение). γ общий. Нули по ОППОЗИЦИЯМ, не по ночам:
  ночные offsets поглотили бы медленный сигнал. Null-модель — те же нули и
  γ·α, но без гармоник; решение обеих — взвешенные нормальные уравнения.

Гейт кандидата (машинный, чтобы отрицательный контроль мог ПРОВАЛИТЬСЯ, а не
только напечатать предупреждение — рецензия Codex):
  - пик не в PEAK_EDGE от краёв сетки;
  - ΔBIC периодической модели против null ≥ DBIC_MIN;
  - джекнайф по оппозициям: оценивается заново ВЕСЬ фит; неоценимые фолды
    (осталось слишком мало) НЕ засчитываются успехом; оценимых ≥ 2 и все
    держат семью {P/2, P, 2P};
  - ≥ MIN_APPARITIONS оппозиций с данными.
  Итог в поле status: candidate-slow / scanned (пик есть, гейт не пройден,
  причина в gate_fail) / few-points. margin оставлен как ИНФОРМАЦИЯ, не
  критерий (у ложного пика Gryphia он был выше, чем у верного Brubeck).

Известные ограничения (статус после рецензии): FAP по сетке не калибрована
(в очереди — block-bootstrap максимума), выбор внутри семьи P/2P моделью не
делается, периоды у верхнего края чувствительности честнее давать как
нижнюю границу. Вердикты модуля — материал для ручной фазы и Codex-рецензии,
НЕ для прямых алертов.

Запуск:
  python slow_rotator.py <number> [--pmax 1200]  — разбор одной цели
  python slow_rotator.py --controls              — контрольный набор
  python slow_rotator.py --inject <number>       — инъекционный тест
"""

import sys
from pathlib import Path

import numpy as np

import warnings
warnings.filterwarnings("ignore")

from fink_asteroid import fetch_fink, split_apparitions, subset  # noqa: E402

HERE = Path(__file__).parent

P_MIN_H, P_MAX_H = 30.0, 2000.0  # перекрытие с основной сеткой — для сшивки
OVERSAMPLE = 10                  # плотность сетки: Δf = 1/(OVERSAMPLE·база)
MIN_SEG_POINTS = 12              # богатый сегмент: и точки,
MIN_SEG_NIGHTS = 8               # и уникальные ночи
MIN_KEEP_POINTS = 6              # совсем бедные сегменты выбрасываются
MIN_POINTS_TOTAL = 60
MIN_APPARITIONS = 3
HARMONICS = (1, 2)
PEAK_SEP = 0.05                  # пики ближе 5% по периоду — один пик
PEAK_EDGE_LO = 0.03              # зона недоверия у нижнего края сетки
# Верхний (низкочастотный) край коварнее: пик, липнущий к нему — признак
# тренда длиннее чувствительности, а не периода (контроль: Ahnert 461 ч дал
# 1160 у края 1200 и проскочил 3%-порог). Поэтому зона широкая.
PEAK_EDGE_HI = 0.15
DBIC_MIN = 30.0                  # порог ΔBIC против null (стартовый, жёсткий)
# Известные медленные ротаторы для контроля (период, ч; LCDB/журнал).
CONTROLS = [
    (2000, "Herschel", 133.6),
    (5079, "Brubeck", 332.0),
    (3181, "Ahnert", 461.08),
    (496, "Gryphia", 1049.0),
]


def in_family(p1, p2, tol=PEAK_SEP):
    return any(abs(p1 - k * p2) / (k * p2) < tol for k in (0.5, 1.0, 2.0))


def build_segments(d):
    """Метки сегментов оппозиция×фильтр; бедные сегменты (< MIN_KEEP_POINTS)
    выбрасываются, средние (< богатых порогов) остаются с одним нулём."""
    app = np.zeros(len(d["mjd"]), int)
    for i, grp in enumerate(split_apparitions(d["mjd"])):
        app[grp] = i
    seg = np.array([f"{a}-{f}" for a, f in zip(app, d["fid"])])
    keep = np.zeros(len(seg), bool)
    for s in set(seg):
        idx = seg == s
        if idx.sum() >= MIN_KEEP_POINTS:
            keep[idx] = True
    return seg, keep, app


def rich_segments(d, seg):
    nights = np.floor(d["mjd"] - 0.5).astype(int)
    rich = set()
    for s in set(seg):
        i = seg == s
        if i.sum() >= MIN_SEG_POINTS and len(set(nights[i])) >= MIN_SEG_NIGHTS:
            rich.add(s)
    return rich


def _design(t_h, alpha, seg, segs, rich, freq):
    """Общая матрица плана: нули сегментов + γ·α (+ гармоники богатых)."""
    cols = [(seg == s).astype(float) for s in segs]
    cols.append(alpha)
    if freq is not None:
        ph = 2 * np.pi * freq * t_h
        for s in segs:
            if s not in rich:
                continue
            mask = (seg == s).astype(float)
            for k in HARMONICS:
                cols.append(np.sin(k * ph) * mask)
                cols.append(np.cos(k * ph) * mask)
    return np.vstack(cols).T


def _wchi2(X, y, w):
    """Взвешенный χ² наименьших квадратов через нормальные уравнения."""
    Xw = X * w[:, None]
    yw = y * w
    A = Xw.T @ Xw
    A.flat[:: A.shape[0] + 1] += 1e-9
    cf = np.linalg.solve(A, Xw.T @ yw)
    r = yw - Xw @ cf
    return float(r @ r), cf


def scan(d, seg, freqs):
    """χ²(f) единого фита и χ² null-модели (нули + γ·α, без гармоник)."""
    t_h = (d["mjd"] - d["mjd"].min()) * 24.0
    m = d["mag"] - 5 * np.log10(d["r"] * d["delta"])
    w = 1.0 / d["err"]
    segs = sorted(set(seg))
    rich = rich_segments(d, seg)
    if not rich:
        return None
    X0 = _design(t_h, d["alpha"], seg, segs, rich, None)
    chi2_null, _ = _wchi2(X0, m, w)
    chi2 = np.empty(len(freqs))
    for j, f in enumerate(freqs):
        X = _design(t_h, d["alpha"], seg, segs, rich, f)
        chi2[j], _ = _wchi2(X, m, w)
    n_par_extra = 2 * len(HARMONICS) * len(rich)
    return {"t_h": t_h, "chi2": chi2, "chi2_null": chi2_null,
            "n": len(m), "n_par_extra": n_par_extra, "rich": rich}


def top_peaks(freqs, power, n=5, sep=PEAK_SEP):
    out = []
    for i in np.argsort(power)[::-1]:
        p_h = 1.0 / freqs[i]
        if any(abs(p_h - q[0]) / q[0] < sep for q in out):
            continue
        out.append((float(p_h), float(power[i])))
        if len(out) >= n:
            break
    return out


def make_grid(baseline_h, p_min=P_MIN_H, p_max=P_MAX_H):
    df = 1.0 / (OVERSAMPLE * baseline_h)
    return np.arange(1.0 / p_max, 1.0 / p_min, df)


def analyze(number, name="", p_max=P_MAX_H, verbose=True, d=None,
            jackknife=True):
    """Полный разбор одной цели: скан + гейт кандидата."""
    if d is None:
        d = fetch_fink(number, verbose=False)
    if len(d["mjd"]) < MIN_POINTS_TOTAL:
        return {"number": number, "status": "few-points",
                "n_points": int(len(d["mjd"]))}
    seg, keep, app = build_segments(d)
    d = subset(d, keep)
    seg, app = seg[keep], app[keep]
    if len(d["mjd"]) < MIN_POINTS_TOTAL:
        return {"number": number, "status": "few-points",
                "n_points": int(len(d["mjd"]))}

    freqs = make_grid((d["mjd"].max() - d["mjd"].min()) * 24.0, p_max=p_max)
    sc = scan(d, seg, freqs)
    if sc is None:
        return {"number": number, "status": "no-rich-segments",
                "n_points": int(len(d["mjd"]))}
    power = 1.0 - sc["chi2"] / sc["chi2_null"]
    peaks = top_peaks(freqs, power)
    p_best, pw_best = peaks[0]
    margin = pw_best / peaks[1][1] if len(peaks) > 1 and peaks[1][1] > 0 else None

    # ΔBIC периодической модели против null (штраф за доп. параметры).
    i_best = int(np.argmin(sc["chi2"]))
    dbic = float(sc["chi2_null"] - sc["chi2"][i_best]
                 - sc["n_par_extra"] * np.log(sc["n"]))

    near_edge = (abs(p_best - (1.0 / freqs[-1])) / p_best < PEAK_EDGE_LO
                 or p_best > (1.0 - PEAK_EDGE_HI) * p_max)

    # Джекнайф по оппозициям: ПОЛНЫЙ пересчёт (сегменты, rich, скан) без
    # одной оппозиции; неоценимые фолды не засчитываются (рецензия Codex).
    apps = sorted(set(app))
    n_app = len(apps)
    jk_ok = jk_eval = 0
    if jackknife and n_app >= MIN_APPARITIONS:
        for a in apps:
            hold = app != a
            if hold.sum() < MIN_POINTS_TOTAL:
                continue
            d2 = subset(d, hold)
            sc2 = scan(d2, seg[hold], freqs)
            if sc2 is None:
                continue
            jk_eval += 1
            p2 = 1.0 / freqs[int(np.argmin(sc2["chi2"]))]
            jk_ok += in_family(p2, p_best)
    jk_frac = (jk_ok / jk_eval) if jk_eval else None

    gate_fail = []
    if near_edge:
        gate_fail.append("peak-at-grid-edge")
    if dbic < DBIC_MIN:
        gate_fail.append(f"dBIC {dbic:.0f} < {DBIC_MIN:.0f}")
    if n_app < MIN_APPARITIONS:
        gate_fail.append(f"apparitions {n_app} < {MIN_APPARITIONS}")
    if jackknife and (jk_eval < 2 or jk_ok < jk_eval):
        gate_fail.append(f"jackknife {jk_ok}/{jk_eval}")

    res = {"number": number, "name": name,
           "status": "candidate-slow" if not gate_fail else "scanned",
           "gate_fail": gate_fail,
           "n_points": int(len(d["mjd"])), "n_apparitions": n_app,
           "n_rich_segments": len(sc["rich"]),
           "baseline_days": round(float((d["mjd"].max() - d["mjd"].min())), 1),
           "best_period_h": round(p_best, 2), "best_power": round(pw_best, 3),
           "delta_bic": round(dbic, 1),
           "margin_info": None if margin is None else round(margin, 2),
           "top": [(round(p, 2), round(w, 3)) for p, w in peaks],
           "jackknife": f"{jk_ok}/{jk_eval}" if jk_eval else None}
    if verbose:
        print(f"  точек {res['n_points']}, оппозиций {n_app}, богатых "
              f"сегментов {res['n_rich_segments']}, база {res['baseline_days']} сут")
        print("  топ: " + ", ".join(f"{p:.1f}ч({w:.3f})" for p, w in peaks))
        print(f"  лидер {p_best:.2f}ч, ΔBIC={dbic:.0f}, джекнайф {res['jackknife']}"
              f" -> {res['status']}"
              + (f" [{', '.join(gate_fail)}]" if gate_fail else ""))
    return res


def inject_recovery(number, periods_h=(130.0, 300.0, 600.0, 1000.0),
                    amp=0.2, n_trials=6, n_null=2, seed=7):
    """Инъекции: реальные времена/ошибки; настоящий сигнал разрушен блочной
    перестановкой целых ночей ВНУТРИ сегмента (пары mag/err сохраняются —
    переставляются индексы); поверх — синус. Восстановление = семья
    {P/2, P, 2P}. Плюс null-инъекции: перемешанный ряд БЕЗ сигнала не должен
    проходить полный гейт analyze()."""
    d0 = fetch_fink(number, verbose=False)
    seg, keep, app = build_segments(d0)
    d0 = subset(d0, keep)
    seg = seg[keep]
    t_h = (d0["mjd"] - d0["mjd"].min()) * 24.0
    m_dist = d0["mag"] - 5 * np.log10(d0["r"] * d0["delta"])
    W2 = 1.0 / d0["err"] ** 2
    seg_mean = np.zeros_like(m_dist)
    for s in sorted(set(seg)):
        i = seg == s
        seg_mean[i] = np.average(m_dist[i], weights=W2[i])
    nights = np.floor(d0["mjd"] - 0.5).astype(int)
    rng = np.random.default_rng(seed)
    freqs = make_grid(t_h.max() - t_h.min())

    def shuffled_indices():
        """Индексная перестановка целых ночей внутри сегмента."""
        idx = np.arange(len(t_h))
        for s in sorted(set(seg)):
            si = np.where(seg == s)[0]
            un = sorted(set(nights[si]))
            perm = rng.permutation(len(un))
            for a, b in zip(un, [un[i] for i in perm]):
                ia, ib = si[nights[si] == a], si[nights[si] == b]
                take = min(len(ia), len(ib))
                idx[ia[:take]] = ib[:take]
                if take < len(ia):
                    idx[ia[take:]] = rng.choice(si, len(ia) - take)
        return idx

    print(f"инъекции на временах ({number}): {len(t_h)} точек, A={amp}m")
    for p_inj in periods_h:
        ok = 0
        for _ in range(n_trials):
            idx = shuffled_indices()
            resid = m_dist[idx] - seg_mean[idx]
            y = seg_mean + resid + amp * np.sin(
                2 * np.pi * t_h / p_inj + rng.uniform(0, 2 * np.pi))
            d2 = dict(d0)
            d2["mag"] = y + 5 * np.log10(d0["r"] * d0["delta"])
            d2["err"] = d0["err"][idx]
            sc = scan(d2, seg, freqs)
            if sc is None:
                continue
            p_got = 1.0 / freqs[int(np.argmin(sc["chi2"]))]
            ok += in_family(p_got, p_inj)
        print(f"  P={p_inj:6.1f}ч: восстановлено {ok}/{n_trials} (семья)")

    fp = 0
    for _ in range(n_null):
        idx = shuffled_indices()
        d2 = dict(d0)
        d2["mag"] = (seg_mean + (m_dist[idx] - seg_mean[idx])
                     + 5 * np.log10(d0["r"] * d0["delta"]))
        d2["err"] = d0["err"][idx]
        r = analyze(number, "null-inj", verbose=False, d=d2)
        fp += r["status"] == "candidate-slow"
    print(f"  null-инъекции (сигнала нет): ложных кандидатов {fp}/{n_null}")


def run_controls():
    print(f"КОНТРОЛЬ медленных ротаторов (сетка {P_MIN_H:.0f}-{P_MAX_H:.0f} ч, "
          f"гейт: ΔBIC≥{DBIC_MIN:.0f} + джекнайф + не-край):")
    n_ok = n_tot = 0
    for num, name, p_known in CONTROLS:
        try:
            res = analyze(num, name, verbose=False)
        except Exception as e:
            print(f"  ({num}) {name}: ошибка {type(e).__name__}: {e}")
            continue
        if res["status"] in ("few-points", "no-rich-segments"):
            print(f"  ({num}) {name}: {res['status']} — не в счёт")
            continue
        p = res["best_period_h"]
        rel = in_family(p, p_known)
        n_tot += 1
        n_ok += bool(rel and res["status"] == "candidate-slow")
        print(f"  ({num}) {name}: известный {p_known}ч; наш {p}ч "
              f"[{res['status']}] ΔBIC={res['delta_bic']}, "
              f"джекнайф {res['jackknife']}"
              + (f", гейт: {', '.join(res['gate_fail'])}" if res["gate_fail"] else "")
              + f" {'✅ семья' if rel else '❌'}")
    print(f"ИТОГО кандидатов с верной семьёй: {n_ok}/{n_tot}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        sys.exit("укажи номер астероида, --controls или --inject <номер>")
    if args[0] == "--controls":
        run_controls()
    elif args[0] == "--inject":
        inject_recovery(int(args[1]))
    else:
        p_max = float(args[args.index("--pmax") + 1]) if "--pmax" in args else P_MAX_H
        num = int(args[0])
        print(f"=== ({num}) поиск медленного вращения ===")
        analyze(num, p_max=p_max)
