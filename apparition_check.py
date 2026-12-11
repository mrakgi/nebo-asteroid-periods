# -*- coding: utf-8 -*-
"""Воспроизводится ли период в ДРУГИХ оппозициях ряда — и что там побеждает по BIC.

Зачем. Рабочая оппозиция выбирается как самая населённая, и все стандартные проверки
(половины, полосы, джекнайф) живут внутри неё, наследуя одно и то же наземное окно.
Остальные оппозиции — независимые данные с другой геометрией и другим окном; если
период там воспроизводится, это самый сильный довод из доступных архивному проекту.
Требование Codex-рецензии 13.08.2026 по (объект X): показывать ВСЕ оппозиции, а не только
удобные, и давать ΔBIC между конкурирующими периодами в каждой.

ВАЖНО: периодограмма считается тем же инструментом, что и конвейер —
`run_ztf_periods.multiband_ls`. Обычный `LombScargle` по сведённым величинам на (объект X)
давал 2.18 ч вместо 9.7638 ч, то есть ломал воспроизведение.

Запуск: python apparition_check.py <номер> <P1> [P2 ...]
  P1 — основной период (по нему считается «в семье / мимо»), дальше конкуренты.
"""
import sys

import numpy as np

import fink_asteroid as fa
import run_ztf_periods as rz

MIN_POINTS = 12   # 7-параметрическая модель: меньше — не судим
GAP_DAYS = 100    # разрыв, разделяющий оппозиции (как в fink_asteroid.best_apparition)


def split_apparitions(mjd):
    order = np.argsort(mjd)
    groups, cur = [], [order[0]]
    for i in order[1:]:
        if mjd[i] - mjd[cur[-1]] > GAP_DAYS:
            groups.append(cur)
            cur = [i]
        else:
            cur.append(i)
    groups.append(cur)
    return groups


def bic(mjd, mag, err, fid, alpha, period_h, nterms=2):
    """Нули полос + линейный фазовый член + nterms гармоник; веса по ошибкам."""
    cols = [(fid == v).astype(float) for v in np.unique(fid)]
    cols.append(alpha)
    ph = 2 * np.pi * (mjd * 24.0 / period_h)
    for k in range(1, nterms + 1):
        cols += [np.cos(k * ph), np.sin(k * ph)]
    A = np.vstack(cols).T
    w = 1.0 / err
    coef, *_ = np.linalg.lstsq(A * w[:, None], mag * w, rcond=None)
    r = (mag - A @ coef) * w
    return float(r @ r) + A.shape[1] * np.log(len(mjd))


def main():
    number = int(sys.argv[1])
    cands = [float(x) for x in sys.argv[2:]]
    if not cands:
        print("укажи хотя бы один период: apparition_check.py <номер> <P1> [P2 ...]")
        return
    p0 = cands[0]

    d = fa.fetch_fink(number, verbose=False)
    mjd = np.asarray(d["mjd"], float)
    if not len(mjd):
        print(f"({number}): ряда нет")
        return
    groups = split_apparitions(mjd)
    print(f"=== ({number}) оппозиций в ряду: {len(groups)}; эталон {p0} ч ===")

    n_indep = n_family = 0
    total = {p: 0.0 for p in cands}
    for g in sorted(groups, key=lambda q: mjd[q].min()):
        idx = np.array(g)
        sub = {k: (v[idx] if isinstance(v, np.ndarray) and len(v) == len(mjd) else v)
               for k, v in d.items()}
        m = np.asarray(sub["mjd"], float)
        nights = len(set(np.floor(m - 0.5).astype(int)))
        tag = f"  MJD {m.min():.0f}-{m.max():.0f}: {len(m):3d} точек / {nights:3d} ночей"
        if len(m) < MIN_POINTS:
            print(tag + f" -> пропуск (< {MIN_POINTS} точек)")
            continue
        mag, _b, _f = rz.reduce_ztf(sub)
        mag = np.asarray(mag, float)
        err = np.asarray(sub["err"], float)
        fid = np.asarray(sub["fid"])
        alpha = np.asarray(sub["alpha"], float)

        bics = {p: bic(m, mag, err, fid, alpha, p) for p in cands}
        best = min(bics, key=bics.get)
        for p in cands:
            total[p] += bics[p] - bics[best]
        s = "; ".join(f"{p:g}ч {bics[p] - bics[best]:+6.1f}" for p in cands)

        lead = ""
        if len(m) >= 30:
            _ls, freq, power = rz.multiband_ls(m, mag, err, fid)
            lp = 24.0 / freq[int(np.argmax(power))]
            fam = min([p0 / 2, p0, p0 * 2], key=lambda q: abs(lp - q) / q)
            dev = 100 * abs(lp - fam) / fam
            lead = f"; лидер {lp:.4f} ч ({'в семье' if dev < 3 else 'МИМО'})"
            n_indep += 1
            n_family += dev < 3
        print(tag + f" -> лучший по BIC {best:g} ч (ΔBIC: {s}){lead}")

    print(f"\n  сумма ΔBIC по всем оценённым оппозициям (0 = лучший): "
          + "; ".join(f"{p:g}ч {total[p]:+.1f}" for p in cands))
    print(f"  оппозиций с оценённым лидером: {n_indep}, из них в семье {p0} ч: {n_family}")
    print("  (рабочая оппозиция входит в этот счёт — независимых на одну меньше)")


if __name__ == "__main__":
    main()
