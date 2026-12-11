#!/usr/bin/env python3
"""Nebo: прогон ленты транзиентов через ALeRCE (ZTF).

Корзины:
  fresh   - новорождённые SN-кандидаты по снимку (stamp_classifier, за FRESH_DAYS сут)
  rising  - молодые сверхновые с кривой блеска (BHRF: SNIa/SESN/SNII/SNIIn, за RISING_DAYS)
  exotic  - редкая экзотика: TDE / SLSN / Microlensing (BHRF, за EXOTIC_DAYS)

ВАЖНО (грабля 2026-08-02): параметр фильтра по классу в /objects называется
`class` (см. swagger), НЕ `class_name` - незнакомые параметры API молча
игнорирует, и тогда фильтр по классу не применяется вовсе.

Дедуп против state/reported.json (показанное раньше не повторяем).
Результат: results/transients_<дата>.json + report_transients.txt.

Запуск:  python run_transients.py            (обычный прогон)
         python run_transients.py --no-state (state не обновлять, сухой прогон)
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests
from astropy.time import Time

BASE = "https://api.alerce.online/ztf/v1"
HERE = Path(__file__).parent
STATE = HERE / "state" / "reported.json"
WATCHLIST = HERE / "state" / "watchlist.json"
RESULTS = HERE / "results"

FRESH_DAYS = 2      # "новорождённые" - первая детекция за столько суток
RISING_DAYS = 21    # молодые SN с кривой (BHRF-классификатору нужен разгон;
                    # калибровка 02.08.2026: prob 0.5/14д - пусто, 0.4/21д - ~13 шт)
EXOTIC_DAYS = 90    # экзотика - первая детекция текущей кривой за столько суток
TOP_N = 10          # максимум объектов на корзину в отчёте


def query_class(classifier, cls, min_prob, firstmjd_min, page_size=50):
    """Объекты, у которых класс `cls` ведущий (ranking=1 по умолчанию) с prob>=min_prob."""
    params = {
        "classifier": classifier,
        "class": cls,
        "probability": min_prob,
        "firstmjd": round(firstmjd_min, 2),
        "order_by": "probability",
        "order_mode": "DESC",
        "page_size": page_size,
        "count": "false",
    }
    r = requests.get(BASE + "/objects", params=params, timeout=60)
    r.raise_for_status()
    items = r.json().get("items", [])
    for o in items:
        o["class"] = cls
    return items


def verify_class(o, classifier):
    """Контроль: класс корзины действительно ведущий у объекта (страховка).

    При сетевой ошибке пропускаем объект в отчёт (мягкая деградация).
    """
    try:
        r = requests.get(f"{BASE}/objects/{o['oid']}/probabilities", timeout=30)
        r.raise_for_status()
    except requests.RequestException:
        return True
    leading = [
        p["class_name"] for p in r.json()
        if p["classifier_name"] == classifier and p["ranking"] == 1
    ]
    return o["class"] in leading


def fmt_obj(o, now_mjd):
    # истинный возраст - от ПЕРВОЙ детекции в истории (mjdstarthist);
    # firstmjd относится к текущей кривой и у переоткрытых объектов "молодой"
    hist = o.get("mjdstarthist") or o["firstmjd"]
    age = now_mjd - hist
    rebright = ""
    if age - (now_mjd - o["firstmjd"]) > 30:
        rebright = "  (повторная активность старого объекта)"
    return (
        f"{o['oid']}  класс {o['class']} p={o['probability']:.2f}  "
        f"дет.{o['ndet']}  возраст {age:.0f}д{rebright}\n"
        f"    https://alerce.online/object/{o['oid']}"
    )


def load_state():
    if STATE.exists():
        return json.loads(STATE.read_text(encoding="utf-8"))
    return {"reported_oids": []}


def field_coverage(obj, after_mjd, radius=900, n_ref=4):
    """Снималось ли поле объекта после его последней детекции.

    Берём соседей в конусе radius" с длинной историей (они в каждом кадре) и
    смотрим их детекции после after_mjd. Ночь, в которую сосед задетектирован,
    а наш объект молчит, - это настоящий верхний предел, а не пропуск.
    """
    try:
        nb = requests.get(
            f"{BASE}/objects/",
            params={"ra": obj["ra"], "dec": obj["dec"], "radius": radius,
                    "page_size": 200, "order_by": "ndet", "order_mode": "DESC"},
            timeout=60,
        ).json().get("items", [])
    except (requests.RequestException, ValueError):
        return "покрытие поля: ALeRCE не ответил"
    nights = set()
    for o in [x for x in nb if x["oid"] != obj["oid"] and x["ndet"] > 200][:n_ref]:
        try:
            det = requests.get(f"{BASE}/objects/{o['oid']}/detections", timeout=45).json()
        except (requests.RequestException, ValueError):
            continue
        nights.update(round(d["mjd"]) for d in det if d["mjd"] > after_mjd + 0.5)
    if not nights:
        return "поле НЕ снималось с тех пор — тишина ничего не значит"
    return (f"поле снималось {len(nights)} ночей после последней точки "
            f"(последняя MJD {max(nights)}) — объект ниже порога, реальное угасание")


def check_watchlist(dry):
    """Объекты на персональном мониторинге: тянем свежие детекции.

    Возвращает строки для отчёта; обновляет last_mjd_seen в watchlist.json.
    """
    if not WATCHLIST.exists():
        return []
    wl = json.loads(WATCHLIST.read_text(encoding="utf-8"))
    lines = ["⭐ Watchlist (наши объекты на мониторинге)"]
    changed = False
    for obj in wl.get("objects", []):
        try:
            dets = requests.get(
                f"{BASE}/objects/{obj['oid']}/detections", timeout=45
            ).json()
        except requests.RequestException:
            lines.append(f"{obj['oid']}: ALeRCE недоступен, пропуск")
            continue
        last_seen = obj.get("last_mjd_seen", 0)
        fresh = sorted(
            (d for d in dets if d["mjd"] > last_seen + 1e-6),
            key=lambda d: d["mjd"],
        )
        now_mjd = Time.now().mjd
        last_any = max((d["mjd"] for d in dets), default=last_seen)
        if fresh:
            pts = ", ".join(
                f"mjd {d['mjd']:.1f} {'g' if d['fid']==1 else 'r'}={d.get('magpsf'):.2f}"
                for d in fresh[-6:]
            )
            lines.append(
                f"{obj['oid']} ({obj.get('tns','')}): {len(fresh)} НОВЫХ точек: {pts}"
            )
            obj["last_mjd_seen"] = last_any
            changed = True
        else:
            # Тишина сама по себе НИЧЕГО не значит: non_detections в ALeRCE
            # пополняются только вместе с новым алертом объекта, поэтому их
            # отсутствие != "поле не снимали". Единственный честный способ -
            # спросить соседей по чипу: снимались ли они после нашей последней
            # точки. (Урок 2026-08-04: объект 10 дней числился "поле не
            # наблюдалось", а поле снимали 5 ночей - он реально угас.)
            field = field_coverage(obj, last_any)
            lines.append(
                f"{obj['oid']} ({obj.get('tns','')}): новых детекций нет, "
                f"молчит {now_mjd - last_any:.0f}д; {field}"
            )
    if changed and not dry:
        WATCHLIST.write_text(
            json.dumps(wl, ensure_ascii=False, indent=1), encoding="utf-8"
        )
    lines.append("")
    return lines


def main():
    dry = "--no-state" in sys.argv
    now_mjd = Time.now().mjd
    state = load_state()
    seen = set(state["reported_oids"])

    stamp_cls = "stamp_classifier"
    lc_cls = "lc_classifier_BHRF_forced_phot"
    buckets = {}

    # 1. Новорождённые SN-кандидаты по снимку
    fresh = query_class(stamp_cls, "SN", 0.8, now_mjd - FRESH_DAYS)
    buckets["fresh"] = ("stamp", [o for o in fresh if o["oid"] not in seen])

    # 2. Молодые сверхновые с кривой блеска
    rising = []
    for cls in ("SNIa", "SESN", "SNII", "SNIIn"):
        rising.extend(query_class(lc_cls, cls, 0.4, now_mjd - RISING_DAYS))
    rising.sort(key=lambda o: o["firstmjd"], reverse=True)
    buckets["rising"] = ("lc", [o for o in rising if o["oid"] not in seen])

    # 3. Экзотика: TDE, SLSN, микролинзирование
    exotic = []
    for cls in ("TDE", "SLSN", "Microlensing"):
        exotic.extend(query_class(lc_cls, cls, 0.4, now_mjd - EXOTIC_DAYS, page_size=20))
    buckets["exotic"] = ("lc", [o for o in exotic if o["oid"] not in seen])

    # Контроль кандидатов отчёта: класс корзины действительно ведущий
    for key, classifier in (("rising", lc_cls), ("exotic", lc_cls)):
        kind, items = buckets[key]
        buckets[key] = (kind, [o for o in items[: TOP_N * 2] if verify_class(o, classifier)])

    # --- отчёт ---
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [f"🔭 Небо: транзиенты ZTF/ALeRCE — {stamp}", ""]
    lines += check_watchlist(dry)
    titles = {
        "exotic": f"💎 Экзотика: TDE/SLSN/линзирование (новые кривые за {EXOTIC_DAYS}д)",
        "rising": f"📈 Молодые сверхновые с кривой блеска (<{RISING_DAYS}д)",
        "fresh": f"🆕 Новорождённые SN-кандидаты по снимку (<{FRESH_DAYS}д)",
    }
    new_oids = []
    for key in ("exotic", "rising", "fresh"):  # экзотика первой - самое интересное
        _, items = buckets[key]
        lines.append(titles[key])
        if not items:
            lines.append("    (нового ничего)")
        for o in items[:TOP_N]:
            lines.append(fmt_obj(o, now_mjd))
            new_oids.append(o["oid"])
        if len(items) > TOP_N:
            lines.append(f"    ... и ещё {len(items) - TOP_N}")
        lines.append("")

    report = "\n".join(lines)
    print(report)

    # --- сохранение ---
    RESULTS.mkdir(exist_ok=True)
    day = datetime.now(timezone.utc).strftime("%Y%m%d")
    (RESULTS / f"transients_{day}.json").write_text(
        json.dumps(
            {k: items for k, (_, items) in buckets.items()},
            ensure_ascii=False, indent=1,
        ),
        encoding="utf-8",
    )
    (HERE / "report_transients.txt").write_text(report, encoding="utf-8")

    if not dry and new_oids:
        state["reported_oids"] = sorted(seen | set(new_oids))
        STATE.parent.mkdir(exist_ok=True)
        STATE.write_text(json.dumps(state, indent=1), encoding="utf-8")
        print(f"[state] добавлено {len(new_oids)} oid, всего {len(state['reported_oids'])}")


if __name__ == "__main__":
    main()
