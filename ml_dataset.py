#!/usr/bin/env python3
"""Nebo: экспорт датасета диагностик для ML-контролёра периода.

Направление (Codex 2026-08-07, ранг 3): обучаемая модель поверх ДИАГНОСТИК
конвейера (не сырых кривых) с калиброванными вероятностями «P верен / алиас».
Нейросеть не нужна — логрегрессия/бустинг; но сначала нужен объём: сотни
протоколированных прогонов и метки. Этот скрипт только СОБИРАЕТ датасет;
обучение начнём, когда размеченных строк станет ~200+ (сейчас копятся по
~4/день из контрольных прогонов — см. run_daily.log_control).

Источники и метки:
  controls  — state/controls_log.jsonl: истина известна (LCDB U=3),
              label_family_ok проставлена конвейером. ЕДИНСТВЕННЫЙ источник
              меток. Повторы одного объекта дедуплицируются (повторный
              прогон на том же кэше — не новый независимый пример), сплит
              при обучении — строго по объектам (group split).
  audit     — state/audit_targets.json done: фичи БЕЗ меток. Рулинг Codex:
              метка из вердикта confirms-* эндогенна — цели выбраны из
              сомнительной литературы, а вердикт порождён этим же
              конвейером (круговая разметка).
  daily     — state/asteroid_targets.json done: фичи без меток (для
              полуразметки и статистики распределений).

Запуск: python ml_dataset.py    ->  state/ml_dataset.csv + сводка
"""

import csv
import json
from pathlib import Path

HERE = Path(__file__).parent
STATE = HERE / "state"
OUT = STATE / "ml_dataset.csv"

# Единый набор фичей: всё берётся из done-записей конвейера как есть.
FEATURES = [
    "n_points", "n_nights", "n_apparitions", "apparition_span_days",
    "amplitude", "median_err", "resid_sd", "alias_margin",
    "second_harm_frac", "reproduced", "empty_phase_bins", "beta",
    "gaia_pct_at_ztf", "joint_margin", "agree_periods_only",
    "best_period_lc_h",
]
# Доверенная зона сетки как в run_audit (2.2-80): края 2/100 — аттракторы
# алиасов, и пик 90 ч уже «у края», хотя формально внутри сетки.
GRID_TRUST_MIN_H, GRID_TRUST_MAX_H = 2.2, 80.0


def derive(row):
    """Производные фичи."""
    out = {}
    amp, err = row.get("amplitude"), row.get("median_err")
    out["amp_over_err"] = (round(amp / err, 2)
                           if amp and err else None)
    p = row.get("best_period_lc_h")
    out["near_grid_edge"] = (int(not (GRID_TRUST_MIN_H <= p <= GRID_TRUST_MAX_H))
                             if p else None)
    # harmonic бывает строкой-заглушкой ("тест не гонялся" и т.п.)
    harm = row.get("harmonic")
    harm = harm if isinstance(harm, dict) else {}
    out["harm_delta_bic"] = harm.get("delta_BIC")
    out["harm_boot_2p"] = harm.get("bootstrap_2P_win_frac")
    return out


def to_row(rec, source, label=None, p_true=None):
    row = {"source": source, "number": rec.get("number"),
           "checked": rec.get("checked"), "status": rec.get("status"),
           "label_family_ok": label, "p_known_h": p_true}
    for f in FEATURES:
        row[f] = rec.get(f)
    row.update(derive(rec))
    return row


def main():
    rows = []

    p = STATE / "controls_log.jsonl"
    if p.exists():
        seen = set()
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            # дедуп: объект + день (повтор на том же кэше — не новый пример)
            key = (r.get("number"), str(r.get("checked", ""))[:10])
            if key in seen:
                continue
            seen.add(key)
            # метка только если поле реально есть; None НЕ превращать в 0
            label = (int(bool(r["label_family_ok"]))
                     if "label_family_ok" in r else None)
            rows.append(to_row(r, "control", label=label,
                               p_true=r.get("p_known_h")))

    p = STATE / "audit_targets.json"
    if p.exists():
        for r in json.loads(p.read_text(encoding="utf-8")).get("done", []):
            rows.append(to_row(r, "audit", p_true=r.get("period_lit")))

    p = STATE / "asteroid_targets.json"
    if p.exists():
        for r in json.loads(p.read_text(encoding="utf-8")).get("done", []):
            if r.get("best_period_lc_h") is not None:
                rows.append(to_row(r, "daily"))

    if not rows:
        print("данных нет")
        return
    cols = list(rows[0].keys())
    with OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    n_lab = sum(1 for r in rows if r["label_family_ok"] is not None)
    n_pos = sum(1 for r in rows if r["label_family_ok"] == 1)
    n_obj = len({r["number"] for r in rows if r["label_family_ok"] is not None})
    by_src = {}
    for r in rows:
        by_src[r["source"]] = by_src.get(r["source"], 0) + 1
    print(f"-> {OUT}: строк {len(rows)} ({by_src}); "
          f"с метками {n_lab} (верных {n_pos}; уникальных объектов {n_obj})")
    if n_lab < 200:
        print(f"   до обучения модели нужно ~200+ размеченных (сейчас {n_lab}) "
              "— копятся контрольными прогонами; сплит при обучении — "
              "строго по объектам")


if __name__ == "__main__":
    main()
