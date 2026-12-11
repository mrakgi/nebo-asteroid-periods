#!/usr/bin/env python3
"""Nebo: слепой аудит сомнительных литературных периодов.

Направление (Codex 2026-08-07, ранг 1): среди опубликованных периодов есть
слабые решения — конфликтующие публикации (lc_ambiguous), низкое качество
U<=2, расхождения агрегаторов (LCDB против ssoBFT), старые одиночные работы.
Наши два независимых ряда (Fink/ZTF × Gaia DR3) могут их разрешать.

ПРОТОКОЛ СЛЕПОТЫ (требование Codex: «анализировать вслепую, не подгоняя
настройки под опубликованное значение»):
  1. Слепая фаза — стандартный конвейер run_daily с его константами:
     collect_series (Fink -> ALeRCE) -> analyze_ztf -> cross_check (Gaia) ->
     тест P против 2P. Литературные значения в этой фазе не читаются и не
     печатаются; настройки от цели не зависят.
  2. Раскрытие — сравнение нашего периода с P_lit и альтернативами.

Вердикты (audit_verdict):
  confirms-lit[-strong|-ztf|-weak] — наш период сводится с принятым
      решением. Для U<=2 это тоже результат: независимое подтверждение
      слабого решения повышает его качество (материал для MPB).
  supports-alt[-crossvalidated|-ztf] / tentative-alt — наш период сводится
      с одной из конфликтующих альтернатив и НЕ сводится с принятым.
      Сильная форма требует CANDIDATE + подтверждение Gaia (процентиль
      >= CROSS_PCT_MIN) — требование Codex «независимое согласие двух рядов
      на альтернативе».
  new-period[-crossvalidated|-ztf] / tentative-new — наш период не сводится
      ни с чем из литературы (третье решение). Требования как у alt.
  out-of-grid — литературное решение (или его альтернативы) лежит за
      доверенной зоной сетки [GRID_TRUST_MIN, GRID_TRUST_MAX]: наш пик может
      быть алиасом сверхмедленного вращения (урок (3181) Ahnert: истина
      461 ч, конвейер уверенно давал 81.8 ч). Цель ждёт slow_rotator.
  inconclusive — наши данные не позволяют аудит (мало точек/ночей/сигнала).

После сильного вердикта — руками, как для обычных кандидатов: первоисточник
(lc_references_pub.txt + ADS), свежие survey-каталоги (check_survey_catalogs),
Codex-рецензия, и только потом алерт/оформление.

Запуск: python run_audit.py [N]            (по умолчанию 2 цели)
        python run_audit.py --why ambiguous [N]
        python run_audit.py --list          (показать верх очереди)
"""

import json
import sys
from pathlib import Path

import warnings
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402

from run_daily import collect_series, cross_check, stamp  # noqa: E402
from run_ztf_periods import analyze_ztf, reduce_ztf, plot  # noqa: E402
from harmonic_test import test_p_vs_2p, bootstrap_nights  # noqa: E402
from select_audit_targets import same_family  # noqa: E402

HERE = Path(__file__).parent
AUDIT = HERE / "state" / "audit_targets.json"

# Доверенная зона периодограммы: края сетки 2-100 ч работают как аттракторы
# алиасов (грабля 2026-08-04: пики массово ложатся на нижний край 2 ч).
GRID_TRUST_MIN, GRID_TRUST_MAX = 2.2, 80.0


def control_fresh(max_age_h=48.0, min_frac=0.7):
    """Валиден ли недавний контроль основного конвейера (controls_log.jsonl).

    Аудит сам контроль не гоняет (дорого), но его вердикты честны только при
    живом конвейере — поле control_fresh идёт в done-запись, и при False
    сильные вердикты трактовать с осторожностью.
    """
    from datetime import datetime, timezone
    log = HERE / "state" / "controls_log.jsonl"
    if not log.exists():
        return None
    now = datetime.now(timezone.utc)
    rows = []
    for ln in log.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        r = json.loads(ln)
        try:
            t = datetime.strptime(r["checked"], "%Y-%m-%d %H:%M UTC")
            t = t.replace(tzinfo=timezone.utc)
        except (KeyError, ValueError):
            continue
        if (now - t).total_seconds() < max_age_h * 3600:
            rows.append(r)
    if len(rows) < 3:
        return None
    frac = sum(bool(r.get("label_family_ok")) for r in rows) / len(rows)
    return frac >= min_frac


def lit_match(p_ours, p_lit):
    """Сводится ли наш период с литературным (семья ×1, ×2, ×0.5)."""
    if not p_ours or not p_lit:
        return False
    return same_family(p_ours, p_lit)


def off_grid(p):
    return p is not None and not (GRID_TRUST_MIN <= p <= GRID_TRUST_MAX)


def blind_phase(num, name):
    """Слепая фаза: конвейер run_daily без знания литературы."""
    blind = {}
    d0, summary, meta = collect_series(num, name)
    blind.update(meta)
    if d0 is None:
        blind["status"] = "ztf-unavailable"
        return blind, None
    ztf, d = analyze_ztf(num, name, verbose=True, data=d0, summary=summary)
    blind.update({k: v for k, v in ztf.items() if k not in ("number", "name")})

    if ztf["status"] in ("CANDIDATE", "weak-candidate", "few-nights-signal"):
        cross, msg = cross_check(num, ztf, ztf_data=d, ztf_summary=summary)
        print(f"   {msg}")
        if cross:
            blind.update(cross)

    p_lc = ztf.get("best_period_lc_h")
    if p_lc and ztf["status"] in ("CANDIDATE", "weak-candidate"):
        try:
            m_red, _, _ = reduce_ztf(d)
            boot = bootstrap_nights(d["mjd"], m_red, d["err"], p_lc)
            harm = test_p_vs_2p(d["mjd"], m_red, d["err"], p_lc, boot=boot)
            blind["harmonic"] = {k: harm[k] for k in
                                 ("delta_BIC", "bootstrap_2P_win_frac", "verdict")}
            print(f"   P/2P: ΔBIC={harm['delta_BIC']}, бутстрэп={boot} — "
                  f"{harm['verdict'].split(':')[0]}")
        except Exception as e:
            blind["harmonic"] = {"error": type(e).__name__}
    return blind, d


def reveal_and_judge(tgt, blind):
    """Раскрытие литературы и вердикт аудита."""
    p_lit = tgt["period_lit"]
    alts = [a for a in tgt.get("alt_periods", []) if a != p_lit]
    bft = tgt.get("periods_bft", [])
    # Альтернативы = конфликтующие решения из lc_ambiguous + несводимые
    # с принятым периоды ssoBFT (для класса base-conflict).
    alt_all = sorted(set(alts + [p for p in bft if not same_family(p_lit, p)]))

    status = blind.get("status", "?")
    p_ours = blind.get("best_period_lc_h")
    solid = status == "CANDIDATE"
    weakish = status == "weak-candidate"
    # Сильные формы вердикта требуют исправного теста P/2P: упавший тест —
    # неполный протокол (рулинг Codex: тест считался, но не влиял).
    harm_ok = "error" not in (blind.get("harmonic") or {})
    gaia_strong = bool(blind.get("agree_with_ztf")) and harm_ok

    lit_family_offgrid = (off_grid(p_lit)
                          or any(off_grid(a) for a in alt_all))

    if not p_ours or not (solid or weakish):
        verdict = "out-of-grid" if lit_family_offgrid else "inconclusive"
        return verdict, p_lit, alt_all, []

    # РАННИЙ гейт по НАШЕМУ пику: у края сетки он сам может быть алиасом,
    # и на нём нельзя строить ни подтверждение, ни опровержение (рулинг
    # Codex: пик 90 ч «подтверждал» литературные 45 ч как 2P).
    if off_grid(p_ours):
        return "out-of-grid-own-peak", p_lit, alt_all, []

    m_lit = lit_match(p_ours, p_lit)
    m_alts = [a for a in alt_all if lit_match(p_ours, a)
              and not same_family(a, p_lit)]

    if m_lit and not lit_family_offgrid:
        if solid and gaia_strong:
            verdict = "confirms-lit-strong"
        elif solid:
            verdict = "confirms-lit-ztf"
        else:
            verdict = "confirms-lit-weak"
    elif m_lit:
        # совпадение через гармонику с внесеточным решением — не судим
        verdict = "out-of-grid"
    elif m_alts:
        if solid and gaia_strong:
            verdict = "supports-alt-crossvalidated"
        elif solid:
            verdict = "supports-alt-ztf"
        else:
            verdict = "tentative-alt"
    else:
        # Наш период не сводится ни с чем. Если в литературной семье есть
        # сверхмедленные решения — наш пик сам может быть их алиасом.
        if lit_family_offgrid:
            verdict = "out-of-grid"
        elif solid and gaia_strong:
            verdict = "new-period-crossvalidated"
        elif solid:
            verdict = "new-period-ztf"
        else:
            verdict = "tentative-new"
    return verdict, p_lit, alt_all, m_alts


def audit_target(tgt):
    num, name = tgt["number"], tgt["name"]
    print(f"\n=== АУДИТ ({num}) {name} [{tgt['why']}] ===")
    print("  (слепая фаза: литературный период не раскрывается)")
    res = {"number": num, "name": name, "why": tgt["why"], "checked": stamp()}

    blind, d = blind_phase(num, name)
    res.update(blind)
    res["control_fresh"] = control_fresh()

    verdict, p_lit, alt_all, m_alts = reveal_and_judge(tgt, blind)
    res["audit_verdict"] = verdict
    res["period_lit"] = p_lit
    res["alt_periods_all"] = alt_all
    res["matched_alt"] = m_alts

    p_ours = blind.get("best_period_lc_h")
    print(f"  РАСКРЫТИЕ: P_lit={p_lit}ч (U={tgt['u']}); альтернативы {alt_all}")
    print(f"  наш период: {p_ours}ч [{blind.get('status')}] -> "
          f"ВЕРДИКТ АУДИТА: {verdict}")
    if verdict.startswith(("supports-alt", "new-period", "confirms-lit-strong")):
        if d is not None:
            try:
                plot({**blind, "number": num, "name": name}, d)
            except Exception:
                pass
        print("  ⚠️ дальше руками: первоисточник (lc_references + ADS), "
              "check_survey_catalogs, Codex-рецензия — до любого алерта")
    return res


def main():
    args = sys.argv[1:]
    state = json.loads(AUDIT.read_text(encoding="utf-8"))
    # Ошибки НЕ считаются сделанными: цель остаётся в очереди на повтор
    # (рулинг Codex: exception навсегда удалял цель из аудита).
    done_nums = {r["number"] for r in state.get("done", [])
                 if not str(r.get("audit_verdict", "")).startswith("error")}
    queue = [t for t in state["queue"] if t["number"] not in done_nums]

    if "--why" in args:
        why = args[args.index("--why") + 1]
        queue = [t for t in queue if t["why"] == why]
    nums = [a for a in args if a.isdigit()]
    n_want = int(nums[0]) if nums else 2

    if "--list" in args:
        # Литературные периоды НЕ печатаются — оператор ведёт слепые прогоны
        # и не должен видеть P_lit до раскрытия (рулинг Codex).
        for t in queue[:25]:
            print(f"({t['number']:>6}) {t['name'][:20]:20s} {t['why']:13s} "
                  f"U={t['u']} H={t['H']}")
        print(f"... всего в очереди: {len(queue)}")
        return

    print(f"🔍 Небо: аудит литературных периодов — {stamp()}")
    print(f"очередь: {len(queue)}; берём {min(n_want, len(queue))}")

    for tgt in queue[:n_want]:
        try:
            res = audit_target(tgt)
        except Exception as e:
            res = {"number": tgt["number"], "name": tgt["name"],
                   "why": tgt["why"], "checked": stamp(),
                   "audit_verdict": f"error: {type(e).__name__}: {e}"}
            print(f"  ошибка: {res['audit_verdict']}")
        state.setdefault("done", []).append(res)
        AUDIT.write_text(json.dumps(state, ensure_ascii=False, indent=1),
                         encoding="utf-8")

    done = state.get("done", [])
    print(f"\nаудитов сделано всего: {len(done)}")
    strong = [r for r in done if str(r.get("audit_verdict", "")).startswith(
        ("supports-alt", "new-period"))]
    if strong:
        print("⚡ несогласия с литературой (нужна ручная фаза): "
              + ", ".join(f"({r['number']}) {r['name']} "
                          f"{r.get('best_period_lc_h')}ч vs lit {r.get('period_lit')}ч "
                          f"[{r['audit_verdict']}]" for r in strong))


if __name__ == "__main__":
    main()
