#!/usr/bin/env python3
"""Nebo: копание в каталоге COSMOS2020 (VizieR J/ApJS/258/11).

Прогон 1: кандидаты в очень далёкие галактики (z > 7) с согласием двух
независимых оценок photo-z (LePhare lpzBEST и EAZY EZzphot) и чистой
фотометрией (FlagCOMBINED = 0). Список с координатами + ссылки на Aladin.

Результат: results/cosmos_z7_<дата>.csv + report_cosmos.txt
"""

import warnings
from datetime import datetime, timezone
from pathlib import Path

warnings.filterwarnings("ignore")

from astroquery.vizier import Vizier  # noqa: E402

HERE = Path(__file__).parent
RESULTS = HERE / "results"

CAT = "J/ApJS/258/11/classic"
Z_MIN = 7.0
AGREE = 1.0     # |lpzBEST - EZzphot| допуск согласия двух методов
TOP_N = 15


def main():
    v = Vizier(
        catalog=CAT,
        columns=["Classic", "RAJ2000", "DEJ2000", "lpzBEST", "EZzphot",
                 "UVISTAKsmagAuto", "HSCimagAuto", "FlagCOMBINED"],
        column_filters={"lpzBEST": f">{Z_MIN}"},
    )
    v.ROW_LIMIT = -1
    t = v.get_catalogs(CAT)[0]
    total_lp = len(t)

    # согласие двух методов + чистая фотометрия
    ok = t[
        (t["EZzphot"] > Z_MIN - 1)
        & (abs(t["lpzBEST"] - t["EZzphot"]) < AGREE)
        & (t["FlagCOMBINED"] == 0)
    ]
    ok.sort("lpzBEST", reverse=True)

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"🌌 Небо: COSMOS2020, кандидаты z>{Z_MIN:.0f} — {stamp}",
        "",
        f"LePhare даёт z>{Z_MIN:.0f} у {total_lp} объектов; после требования "
        f"согласия с EAZY (±{AGREE}) и чистой фотометрии — {len(ok)}.",
        f"Топ-{min(TOP_N, len(ok))} по z (это свет возрастом >13 млрд лет):",
        "",
    ]
    for row in ok[:TOP_N]:
        ra, dec = float(row["RAJ2000"]), float(row["DEJ2000"])
        lines.append(
            f"z={row['lpzBEST']:.2f} (EAZY {row['EZzphot']:.2f})  "
            f"Ks={row['UVISTAKsmagAuto']:.1f}  id {row['Classic']}\n"
            f"    RA={ra:.5f} Dec={dec:.5f}  "
            f"https://aladin.cds.unistra.fr/AladinLite/?target={ra}%20{dec}&fov=0.02"
        )

    report = "\n".join(lines)
    print(report)

    RESULTS.mkdir(exist_ok=True)
    day = datetime.now(timezone.utc).strftime("%Y%m%d")
    ok.write(RESULTS / f"cosmos_z7_{day}.csv", format="csv", overwrite=True)
    (HERE / "report_cosmos.txt").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
