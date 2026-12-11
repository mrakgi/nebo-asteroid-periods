#!/usr/bin/env python3
"""Nebo: ежедневный прогон периодов вращения астероидов.

Источники (решение 2026-08-05 «главным — тот, кто даёт больше данных,
но не исключаем и других»):
  * **Fink** `api.ztf.fink-portal.org` — ПЕРВИЧНЫЙ. Готовая фотометрия ZTF
    одним запросом за секунды: 300-500 точек за 200-300 ночей против 30-40
    точек за 7 минут сбора конусами. Анализируется НЕ весь ряд, а самая
    населённая оппозиция (см. `fink_asteroid.best_apparition` — контроль
    89% против 44% на склеенном ряде).
  * **ALeRCE** (конусы вдоль эфемериды) — запасной путь, если Fink молчит или
    дал мало точек. Прежний первичный источник, код не тронут.
  * **Gaia DR3** — независимый второй ряд для кросс-проверки.

Прежняя мотивация (2026-08-04), почему ZTF вообще стал важнее Gaia.

Почему перевёрнуто. До 04.08 воротами стояла Gaia: ZTF подтягивался только у
целей, которым Gaia уже дала «weak-candidate». Но именно Gaia и ошибается —
её ряд (25-60 транзитов за 3 года, жёсткая структура сканирования) не разводит
семейство алиасов: калибровка на 20 астероидах с известным периодом дала 55%
восстановления, а контроль в прогонах устойчиво показывает 4/7 = 57%. То есть
фильтр на входе отбрасывал цели по вердикту того источника, который врёт в
половине случаев. ZTF за одну оппозицию даёт десятки ночей при фиксированном
аспекте — замер на (объект X): 109 точек за 60 ночей против 25 у Gaia.

Порядок на каждой цели:
  1. Fink                — один запрос; ряд режется по оппозициям, берётся
                           самая населённая. Если точек мало — шаг 2.
  2. ztf_visibility() + ALeRCE — запасной путь: 1.5 с на проверку (Dec > -28,
                           элонгация, V < 20.3), затем семиминутный сбор.
  3. Периодограмма       — analyze_ztf: многополосная LS, воспроизводимость по
                           половинам НОЧЕЙ, покрытие фазы. Решающий признак —
                           число ночей (>=25 -> верны 4/4 на контроле).
  4. Gaia (вторичный)    — если есть >=25 транзитов: своя периодограмма.
  5. Произведение        — у рядов разные оконные функции, ложный пик живёт в
                           одном и умирает в другом. Согласие двух рядов —
                           высшая категория доверия.
  6. scan_registry       — обход публичных каталогов: не появилось ли новых
                           сервисов и статей, не ожил или не упал ли источник.

Статусы: CANDIDATE-crossvalidated (два ряда согласны) > CANDIDATE-ztf (ZTF один,
Gaia недоступна) > cross-conflict (ряды спорят — разбирать руками) > weak /
few-nights-signal / no-signal / ztf-unavailable.

Запуск: python run_daily.py [N_целей]        (по умолчанию 3)
        python run_daily.py --controls-only   (только контроль)
        python run_daily.py --skip-controls N (контроль пропустить)
Прогон долгий (~7 мин на цель) — запускать в фоне с логом в файл.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import warnings
warnings.filterwarnings("ignore")

from ztf_asteroid import (fetch_ztf, ztf_visibility, summarize,  # noqa: E402
                          CACHE_AGE_CONTROL)
from fink_asteroid import (fetch_fink, summarize_fink, best_apparition,  # noqa: E402
                           n_nights as fink_nights)
from run_ztf_periods import analyze_ztf, plot, MIN_POINTS, NIGHTS_TRUSTED  # noqa: E402

HERE = Path(__file__).parent
TARGETS = HERE / "state" / "asteroid_targets.json"
CONTROLS_STATE = HERE / "state" / "ztf_controls.json"
# Журнал контрольных прогонов: каждая запись — полный набор диагностик
# analyze_ztf + известный период + вердикт. Это РАЗМЕЧЕННЫЕ примеры для
# будущего ML-контролёра надёжности периода (Codex 2026-08-07: копить
# протоколированные прогоны, метка — «период прошёл заранее зафиксированные
# проверки»); до модели нужен объём ~300-500 записей. Формат JSONL: строка-
# запись атомарным append (рецензия Codex: read-modify-write целого JSON
# терял бы записи при параллельных прогонах). Повторы одного объекта на том
# же кэше НЕ независимые примеры — дедуп на стороне ml_dataset.py.
CONTROLS_LOG = HERE / "state" / "controls_log.jsonl"
REPORTS = HERE / "reports"

# Контроль считается пройденным при такой доле восстановленных периодов.
# Калибровка ZTF 2026-08-03: 5/6 = 83% (у Gaia на том же наборе было 55%),
# поэтому планка выше прежней Gaia-шной 0.6.
CONTROL_MIN_RECOVERED = 0.7
CONTROL_N = 4          # столько контролей в счёт; каждый ~7 мин при холодном кэше
# Согласие периодов двух рядов: то же семейство {P/2, P, 2P} с допуском.
# Заранее объявлено, что восстанавливается именно семейство, а не одно число —
# замечание Codex 2026-08-03 про post hoc выбор между P и 2P.
AGREE_TOL = 0.03
# Процентиль мощности НАШЕГО периода в ряду Gaia, ниже которого совпадение
# периодов подтверждением не считается (см. cross_check).
CROSS_PCT_MIN = 99.0


def stamp():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def same_family(p1, p2, tol=AGREE_TOL):
    """Совпадают ли периоды с точностью до множителя 1, 2 или 1/2."""
    if not p1 or not p2:
        return False
    return min(abs(p1 - k * p2) / (k * p2) for k in (1.0, 0.5, 2.0)) < tol


def pick_controls(n_want=CONTROL_N):
    """Стабильный набор контрольных астероидов с известным периодом.

    Набор ФИКСИРУЕТСЯ в state и переиспользуется: иначе каждый прогон собирал бы
    новые ряды по 7 минут, и кэш не работал бы вовсе.
    """
    if CONTROLS_STATE.exists():
        saved = json.loads(CONTROLS_STATE.read_text(encoding="utf-8"))
        if len(saved.get("controls", [])) >= n_want:
            return saved["controls"][:n_want]
    from select_asteroid_targets import parse_lcdb, SRC
    rows = []
    for r in parse_lcdb(Path(SRC)):
        if r["U"] != "3" or not r["period_lcdb"]:
            continue
        try:
            p = float(r["period_lcdb"])
        except ValueError:
            continue
        if 2.5 <= p <= 30 and 11.0 <= r["H"] <= 14.0:
            rows.append({"number": r["number"], "name": r["name"], "period_h": p})
    rng = np.random.default_rng(11)
    order = rng.permutation(len(rows))
    picked = []
    for i in order:
        if len(picked) >= n_want:
            break
        c = rows[int(i)]
        v = ztf_visibility(c["number"])
        # Мало «виден в принципе» — нужен ряд, на котором метод вообще способен
        # работать. Первый набор (04.08) отбирался только по ok=True, и трое из
        # четырёх выпали в few-points (7-14 точек): цель, доступная 10% окна и
        # слабее V=19, даёт огрызок ряда, и контроль вырождается в один объект.
        if not v["ok"] or v.get("frac_window", 0) < 0.5 or (v.get("v_min") or 99) > 18.5:
            continue
        c["visibility"] = v["reason"]
        picked.append(c)
        print(f"  контроль отобран: ({c['number']}) {c['name']}, "
              f"LCDB P={c['period_h']}ч — {v['reason']}")
    CONTROLS_STATE.parent.mkdir(exist_ok=True)
    CONTROLS_STATE.write_text(json.dumps({"picked": stamp(), "controls": picked},
                                         ensure_ascii=False, indent=1), encoding="utf-8")
    return picked


def log_control(row):
    """Дописать размеченный контрольный прогон в CONTROLS_LOG (для ML)."""
    try:
        with CONTROLS_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"  (журнал контролей не записан: {type(e).__name__}: {e})")


def run_controls():
    """Валидация конвейера на астероидах с известным периодом."""
    print("КОНТРОЛЬ (Fink — первичный источник, лучшая оппозиция):")
    controls = pick_controls()
    n_ok = n_tot = 0
    for c in controls:
        num, p_known = c["number"], c["period_h"]
        try:
            d0, summary, _ = collect_series(num, c["name"], verbose=False)
            if d0 is None:
                print(f"  ({num}) {c['name']}: недоступен — не в счёт")
                continue
            res, d = analyze_ztf(num, c["name"], verbose=False, data=d0,
                                 summary=summary, max_age_days=CACHE_AGE_CONTROL)
        except Exception as e:
            print(f"  ({num}) {c['name']}: ошибка {type(e).__name__}: {e}")
            continue
        if res["status"] in ("few-points", "few-nights"):
            print(f"  ({num}) {c['name']}: {res['status']} ({res.get('ztf_summary')}) — не в счёт")
            continue
        n_tot += 1
        p_ls = res["best_period_lc_h"]
        rel = next((lbl for k, lbl in ((1.0, "P"), (0.5, "P/2"), (2.0, "2P"))
                    if abs(p_ls - k * p_known) / (k * p_known) < 0.02), None)
        n_ok += bool(rel)
        print(f"  ({num}) {c['name']}: LCDB P_rot={p_known}ч; пик LS={p_ls}ч "
              f"(отн. {p_ls / p_known:.2f}); ночей={res['n_nights']}; "
              f"A={res['amplitude']}m; {'✅ ' + rel if rel else '❌ НЕ СОВПАЛО'}")
        log_control({**{k: v for k, v in res.items() if k != "name"},
                     "number": num, "name": c["name"], "checked": stamp(),
                     "p_known_h": p_known, "family_rel": rel,
                     "label_family_ok": bool(rel)})
    frac = n_ok / n_tot if n_tot else 0.0
    ok = n_tot >= 3 and frac >= CONTROL_MIN_RECOVERED
    print(f"КОНТРОЛЬ ИТОГО: восстановлено {n_ok}/{n_tot} ({frac:.0%}); "
          + ("✅ конвейер валиден" if ok
             else "❌ конвейер НЕ валидирован — результатам ниже не доверять"))
    return ok, n_ok, n_tot


def cross_check(number, ztf_res, ztf_data=None, ztf_summary=None):
    """Вторичный ряд Gaia и произведение периодограмм.

    Возвращает (dict|None, строка для лога). ZTF-ряд к этому моменту в кэше,
    так что стоимость — только TAP-запрос к Gaia (секунды).
    """
    try:
        from combine_periods import analyze as joint_analyze
        cross = joint_analyze(number, ztf_data=ztf_data, ztf_summary=ztf_summary)
    except Exception as e:
        return None, f"кросс-проверка не удалась: {type(e).__name__}: {e}"
    if not cross:
        return None, "Gaia недоступна или ряд слишком редкий — вердикт по одному ZTF"
    p_ztf = ztf_res.get("best_period_lc_h")
    p_joint = cross["joint_period_h"]
    agree = same_family(p_ztf, p_joint)

    # Согласия периодов МАЛО. Произведение позволяет узкому пику ZTF выбрать
    # любой из множества пиков редкой Gaia — и вердикт «ряды согласны» выходит
    # даром. Разбор 05.08.2026: у (объект X) произведение дало 5.4839ч
    # «согласно с ZTF», а мощность Gaia на этой частоте — лишь 82-й процентиль
    # (0.195 против максимума 0.662), то есть Gaia период НЕ подтверждает.
    # Для сравнения, у (объект X) на его периоде Gaia даёт 99.8-й процентиль.
    # Поэтому кросс-валидацией теперь считается только высокий процентиль
    # НАШЕГО периода в ЧУЖОМ ряду.
    pct = cross.get("gaia_pct_at_ztf")
    strong = agree and (pct is not None and pct >= CROSS_PCT_MIN)
    msg = (f"произведение Gaia×ZTF: {p_joint}ч (отрыв {cross['joint_margin']}×) — "
           + ("СОГЛАСНО с ZTF" if agree else f"РАСХОДИТСЯ с ZTF ({p_ztf}ч)"))
    if agree and pct is not None:
        msg += (f"; мощность Gaia на периоде ZTF — {pct:.1f}-й процентиль"
                + ("" if strong else f" (< {CROSS_PCT_MIN} — подтверждением НЕ считается)"))
    return ({"joint_period_h": p_joint, "joint_margin": cross["joint_margin"],
             "cross_top_joint_h": [round(p, 4) for p, _ in cross["top_joint"][:3]],
             "gaia_pct_at_ztf": pct,
             "agree_with_ztf": bool(strong), "agree_periods_only": bool(agree)}, msg)


def collect_series(num, name, verbose=True):
    """Ряд ZTF для цели: сперва Fink, при неудаче — сбор конусами через ALeRCE.

    Возвращает (данные, сводка, пометки для отчёта) либо (None, None, пометки)
    если оба источника пусты.
    """
    meta = {}
    try:
        d = fetch_fink(num, verbose=False)
        if len(d["mjd"]) >= MIN_POINTS:
            d, info = best_apparition(d, verbose=verbose)
            meta.update({"primary": "fink", **info})
            if len(d["mjd"]) >= MIN_POINTS:
                s = summarize_fink(d)
                if verbose:
                    print("  " + s)
                return d, s, meta
            meta["fink_note"] = "лучшая оппозиция слишком бедная — откат на ALeRCE"
        else:
            meta["fink_note"] = f"Fink дал {len(d['mjd'])} точек — откат на ALeRCE"
    except Exception as e:
        meta["fink_note"] = f"Fink не ответил ({type(e).__name__}) — откат на ALeRCE"
    if verbose and meta.get("fink_note"):
        print("  " + meta["fink_note"])

    # Запасной путь: старый сбор конусами. Он дороже (7 минут), поэтому сперва
    # дешёвая проверка наблюдаемости.
    vis = ztf_visibility(num)
    meta["ztf_visibility"] = vis["reason"]
    if not vis["ok"]:
        meta["unavailable"] = True
        return None, None, meta
    d = fetch_ztf(num, verbose=verbose)
    meta["primary"] = "alerce"
    return d, summarize(d), meta


def process_target(num, name):
    """Полный разбор одной цели: ZTF (Fink/ALeRCE) -> Gaia -> вердикт."""
    res = {"number": num, "name": name, "checked": stamp()}

    # Новизна — ДО обработки, а не после (правило из грабель 2026-08-03).
    # Очередь строится по ssoBFT + ЗАМОРОЖЕННОЙ выгрузке LCDB (Oct 2023), и свежая
    # публикация в неё не попадает: 11.08.2026 (26187) 1996 XA27 отработал весь
    # конвейер и вышел в CANDIDATE-crossvalidated, хотя живой LCDB отдаёт по нему
    # 6.510 ч U=3 (MPB 51-4, 2024). Один POST на цель, секунда; сеть молчит -> None,
    # и прогон идёт как раньше.
    try:
        from check_lcdb_live import published_period
        p_pub = published_period(num)
    except Exception:
        p_pub = None
    if p_pub:
        res["status"] = "reject-published"
        res["published_period_h"] = p_pub
        res["manual_check"] = f"reject:живой LCDB отдаёт период {p_pub} ч (проверка до обработки)"
        print(f"({num}) {name}: пропуск — живой LCDB уже знает период {p_pub} ч")
        return res

    d0, summary, meta = collect_series(num, name)
    res.update(meta)
    if d0 is None:
        res["status"] = "ztf-unavailable"
        print(f"({num}) {name}: ztf-unavailable — {meta.get('ztf_visibility')}")
        return res

    try:
        ztf, d = analyze_ztf(num, name, verbose=True, data=d0, summary=summary)
    except Exception as e:
        res["status"] = f"error: {type(e).__name__}"
        print(f"({num}) {name}: ошибка анализа {type(e).__name__}: {e}")
        return res
    res.update({k: v for k, v in ztf.items() if k not in ("number", "name")})
    print(f"({num}) {name}: ZTF -> {ztf['status']}"
          + (f", пик={ztf.get('best_period_lc_h')}ч, P_spin={ztf.get('spin_period_h')}ч, "
             f"A={ztf.get('amplitude')}m, ночей={ztf.get('n_nights')}, "
             f"repro={ztf.get('reproduced')}, пустых бинов={ztf.get('empty_phase_bins')}"
             if ztf.get("best_period_lc_h") else ""))

    if ztf["status"] not in ("CANDIDATE", "weak-candidate", "few-nights-signal"):
        return res

    # Значимая переменность есть — подключаем второй ряд.
    cross, msg = cross_check(num, ztf, ztf_data=d, ztf_summary=summary)
    print(f"   {msg}")
    if cross:
        res.update(cross)

    if ztf["status"] == "CANDIDATE":
        if cross and cross["agree_with_ztf"]:
            res["status"] = "CANDIDATE-crossvalidated"
        elif cross and not cross["agree_with_ztf"]:
            res["status"] = "cross-conflict"
        else:
            res["status"] = "CANDIDATE-ztf"
    if res["status"].startswith("CANDIDATE"):
        try:
            plot(ztf, d)
            print(f"   ✨ {res['status']}: свёртки reports/ztf_{num}_*.png; "
                  f"дальше — новизна (ssoCard/ADS) + Codex-рецензия + алерт")
        except Exception as e:
            print(f"   график не построен: {type(e).__name__}")
    return res


def main():
    args = sys.argv[1:]
    skip_controls = "--skip-controls" in args
    controls_only = "--controls-only" in args
    nums = [a for a in args if a.isdigit()]
    n_targets = int(nums[0]) if nums else 3

    print(f"🔭 Небо: ежедневный прогон (Fink первичный) — {stamp()}\n")
    REPORTS.mkdir(exist_ok=True)

    control_ok = True
    if not skip_controls:
        control_ok, n_ok, n_tot = run_controls()
        print()
        if controls_only:
            return

    state = json.loads(TARGETS.read_text(encoding="utf-8"))
    done_nums = {d["number"] for d in state.get("done", [])}
    # Очередь строилась под Gaia и сортирована по n_gaia_phot. Для ZTF это не
    # критерий вовсе: цель с нулём транзитов Gaia может иметь отличный ряд ZTF.
    # Отбираем по опубликованности периода, порядок оставляем как есть.
    todo = [t for t in state["queue"]
            if t["number"] not in done_nums
            and t.get("period_published") is not True and not t.get("period_refs")]
    print(f"свободных целей в очереди: {len(todo)}; берём {min(n_targets, len(todo))}\n")

    processed = []
    for tgt in todo:
        if len(processed) >= n_targets:
            break
        res = process_target(tgt["number"], tgt["name"])
        res["control_ok"] = control_ok
        state.setdefault("done", []).append(res)
        processed.append(res)
        TARGETS.write_text(json.dumps(state, ensure_ascii=False, indent=1),
                           encoding="utf-8")

    print(f"\nобработано: {len(processed)}; всего done: {len(state.get('done', []))}")
    cands = [r for r in processed if r["status"].startswith("CANDIDATE")]
    if cands:
        print("✨ КАНДИДАТЫ этого прогона: "
              + ", ".join(f"({r['number']}) {r['name']} P_spin={r.get('spin_period_h')}ч "
                          f"[{r['status']}]" for r in cands))
    else:
        print("кандидатов нет")

    # Обход публичных каталогов (решение 2026-08-05). Секунды, молчит
    # когда нового нет. Неглавные ресурсы смотрим наравне с главными: именно так
    # 05.08 нашлись четыре каталога периодов, которых нет ни в LCDB, ни в ssoBFT.
    print("\nОБХОД КАТАЛОГОВ:")
    try:
        from scan_registry import main as scan_main
        news = scan_main() or []
        if news:
            print("НОВОСТИ ОБХОДА:")
            for line in news:
                print("  " + line)
    except Exception as e:
        print(f"  обход не выполнен: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
