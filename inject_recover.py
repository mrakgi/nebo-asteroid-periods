"""Инъекционно-восстановительный тест на РЕАЛЬНЫХ моментах наблюдений.

По требованию рецензии Codex 10.08.2026: берём фактические mjd/фильтр/ошибки цели,
вкладываем синтетический двугорбый сигнал заданного периода и амплитуды, прогоняем
тот же конвейер (многополосная Ломб-Скаргл) и считаем долю восстановлений.

Запуск: python inject_recover.py <номер> <P_ч> [<A_mag>] [<N>]
Восстановлением считается попадание лидера в гармоническую семью вложенного периода
(×0.5, ×1, ×2) с относительной точностью 2%.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fink_asteroid as fa
import run_ztf_periods as rz

RTOL = 0.02


def in_family(p, p_true, rtol=RTOL):
    for mult in (0.5, 1.0, 2.0):
        if abs(p - p_true * mult) <= rtol * p_true * mult:
            return True
    return False


def main():
    number = int(sys.argv[1])
    p_true = float(sys.argv[2])
    amp = float(sys.argv[3]) if len(sys.argv) > 3 else 0.4
    ntrial = int(sys.argv[4]) if len(sys.argv) > 4 else 24

    d = fa.fetch_fink(number, verbose=False)
    d, _info = fa.best_apparition(d, verbose=False)
    mjd = np.asarray(d["mjd"], float)
    err = np.asarray(d["err"], float)
    fid = np.asarray(d["fid"])
    n = len(mjd)
    print(f"=== ({number}) инъекция P={p_true}ч A={amp}m на {n} реальных моментах "
          f"({fa.n_nights(d)} ночей), {ntrial} реализаций ===")

    dist = np.asarray(d["r"], float) * np.asarray(d["delta"], float)
    alpha = np.asarray(d["alpha"], float)
    beta0 = 0.04  # типичный фазовый наклон mag/град

    rng = np.random.default_rng(20260810 + number)
    hits = 0
    leaders = []
    for i in range(ntrial):
        ph = 2 * np.pi * mjd * 24.0 / p_true + rng.uniform(0, 2 * np.pi)
        # двугорбая кривая: основная 2-я гармоника + слабая 1-я (несимметрия)
        sig = 0.5 * amp * np.sin(2 * ph) + 0.12 * amp * np.sin(ph)
        # наблюдаемая величина = редуцированная + расстояние + фазовый наклон,
        # иначе редукция оставит в ряде мощный тренд и всё уедет на суточный алиас
        mag = (17.0 + sig + 5 * np.log10(dist) + beta0 * alpha
               + rng.normal(0.0, err))
        dd = dict(d)
        dd["mag"] = mag
        m_red, _b, _f = rz.reduce_ztf(dd)
        _ls, freq, power = rz.multiband_ls(mjd, m_red, err, fid)
        peaks = rz.top_peaks(freq, power)
        p_lead = peaks[0][0]
        leaders.append(p_lead)
        if in_family(p_lead, p_true):
            hits += 1
    print(f"  восстановлено {hits}/{ntrial} = {100.0 * hits / ntrial:.0f}%")
    lead = np.array(leaders)
    print("  лидеры (первые 12): " + ", ".join(f"{x:.3f}" for x in lead[:12]))

    # нулевая инъекция: только шум, сколько раз лидер случайно попадёт в семью
    null_hits = 0
    for i in range(ntrial):
        mag = (17.0 + 5 * np.log10(dist) + beta0 * alpha
               + rng.normal(0.0, err))
        dd = dict(d)
        dd["mag"] = mag
        m_red, _b, _f = rz.reduce_ztf(dd)
        _ls, freq, power = rz.multiband_ls(mjd, m_red, err, fid)
        peaks = rz.top_peaks(freq, power)
        if in_family(peaks[0][0], p_true):
            null_hits += 1
    print(f"  нулевая инъекция (чистый шум): ложных попаданий {null_hits}/{ntrial}")


if __name__ == "__main__":
    main()
