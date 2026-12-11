"""desk_plan.py — 📅 Plan: topic plans made on the day by GitHub (11 Dec 2026), and the shared 29-day overview.

The plan lives in the private news-metrics repo (main branch):
  plans/topic_plan.yml      entries (Telegram 📅 Plan adds / lists / stops them)
  plans/known_dates.yml     upcoming scheduled events (RBA, ABS CPI / jobs, holidays…), off until switched on
  plans/evergreen.yml       stable explainer topics for days without enough fresh news
  plans/whatif_calendar.json  the What If calendar (written by Newsdesk's autopilot), shown in the same overview

An entry:
  {id, topic, channels: [australia], langs: [en, es], time: "18:30", tz: Australia/Sydney,
   format: special | explainer, mode: review | auto, auto_if_no_answer: false,
   one of:  dates: [2026-12-20, …]  |  from: 2026-12-12, to: 2026-12-18  |  every: monday (+ slot: {en, es})
            |  countdown: {event: {en: Christmas, es: Navidad}, date: 2026-12-25, from: 2026-12-18},
   stopped: false}

On the day (tick, every bot run = every 10 min): LEAD minutes before the time, the news on the topic from the last
48 h is counted (GNews). 3+ articles → a special written by the usual writer (Gemini, Claude fallback) from today's
news; fewer → an explainer on the topic (stable facts); fallback: evergreen = a topic from plans/evergreen.yml
instead; fallback: skip = nothing, and you're told. The job
is a normal desk job (render, duplicate guard, ✅ Post / ✖ Cancel unless mode: auto) that waits for the time before
posting. Done days are remembered in the bot state (plan_done), so nothing is made twice.
"""
import base64
import json
import re
import uuid
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import yaml

A = D = None                       # alerts module, desk module (set by the caller)
PLAN, KNOWN, EVERGREEN, WHATIF = "plans/topic_plan.yml", "plans/known_dates.yml", "plans/evergreen.yml", \
    "plans/whatif_calendar.json"
LEAD_MIN = 35                      # start this long before the time (writing + rendering take ~10–20 min)
LATE_H = 3                         # after this, a missed slot is dropped (and you're told)
MIN_FRESH = 3
DAYS = 29
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MENU_TEXT = "📅 Plan"


# ── the files ───────────────────────────────────────────────────────────────
def _get(path):
    try:
        r = A.gh("GET", f"/repos/{A.STATE_REPO}/contents/{path}")
        return base64.b64decode(r["content"]).decode(), r["sha"]
    except Exception:
        return None, None


def _put(path, text, sha, msg):
    body = {"message": msg, "content": base64.b64encode(text.encode()).decode()}
    if sha:
        body["sha"] = sha
    A.gh("PUT", f"/repos/{A.STATE_REPO}/contents/{path}", body)


def load():
    txt, sha = _get(PLAN)
    entries = (yaml.safe_load(txt or "") or {}).get("entries") or []
    return [e for e in entries if isinstance(e, dict)], sha


def save(entries, sha, msg="Topic plan"):
    _put(PLAN, yaml.safe_dump({"entries": entries}, allow_unicode=True, sort_keys=False, width=1000), sha, msg)


def known():
    txt, _ = _get(KNOWN)
    return [k for k in (yaml.safe_load(txt or "") or {}).get("events") or [] if isinstance(k, dict)]


# ── when does an entry run ──────────────────────────────────────────────────
def _d(x):
    return x if isinstance(x, date) else date.fromisoformat(str(x))


def runs_on(e, day):
    """→ None, or the extra title line {en, es} (may be empty) when the entry makes a video on `day`."""
    if e.get("stopped"):
        return None
    if e.get("dates"):
        return {} if day in {_d(x) for x in e["dates"]} else None
    if e.get("from") and e.get("to"):
        return {} if _d(e["from"]) <= day <= _d(e["to"]) else None
    if e.get("every"):
        if WEEKDAYS[day.weekday()] != str(e["every"]).lower() or (e.get("from") and day < _d(e["from"])):
            return None
        s = e.get("slot") or {}
        return s if isinstance(s, dict) else {"en": str(s), "es": str(s)}
    cd = e.get("countdown")
    if isinstance(cd, dict):
        end, start = _d(cd["date"]), _d(cd.get("from") or cd["date"])
        if not start <= day <= end:
            return None
        n = (end - day).days
        ev = cd.get("event") or {}
        ev = ev if isinstance(ev, dict) else {"en": str(ev), "es": str(ev)}
        if n == 0:
            return {"en": f"{ev.get('en', '')} is here!".upper(), "es": f"¡Ya es {ev.get('es') or ev.get('en', '')}!".upper()}
        return {"en": f"{n} day{'s' if n > 1 else ''} to {ev.get('en', '')}".upper(),
                "es": f"Falta{'n' if n > 1 else ''} {n} día{'s' if n > 1 else ''} para {ev.get('es') or ev.get('en', '')}".upper()}
    return None


def at_time(e, day):
    z = ZoneInfo(e.get("tz") or "Australia/Sydney")
    h, m = (int(x) for x in str(e.get("time") or "18:30").split(":"))
    return datetime(day.year, day.month, day.day, h, m, tzinfo=z)


# ── on the day ──────────────────────────────────────────────────────────────
def fresh_count(topic, ck):
    region = {"australia": " Australia", "europe": " Europe"}.get(ck, "")
    since = (A.now() - timedelta(hours=48)).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        return len(A.gnews("search", q=f"{topic}{region}", sortby="publishedAt", **{"from": since}) or [])
    except Exception:
        return -1                      # unknown: the writer still searches; treat as enough


def _retitle(y, extra):
    """The second title line ("Special Edition") becomes the slot / countdown line."""
    for l in ("en", "es"):
        k = f"title_{l}"
        if extra.get(l) and isinstance(y.get(k), str):
            lines = y[k].split("\n")
            if len(lines) >= 2:
                lines[1] = extra[l]
                y[k] = "\n".join(lines)
    return y


def make(st, e, ck, day, extra):
    """Write the texts and queue the desk job. → job id or None."""
    topic = str(e["topic"])
    langs = [l for l in e.get("langs") or ["en", "es"] if l in ("en", "es", "pt", "id")]
    fmt = e.get("format") or "special"
    n = fresh_count(topic, ck) if fmt == "special" else 0
    if fmt == "special" and 0 <= n < MIN_FRESH:
        if e.get("fallback") == "skip":
            A.say(f"📅 Plan: “{topic}” ({D.CH[ck]}) skipped today — only {n} fresh article(s) in 48 h. Nothing invented.")
            return None
        if e.get("fallback") == "evergreen":           # a stable topic from the bank, not used in the last 30 days
            topic = evergreen_pick(st, ck) or topic
        A.say(f"📅 Plan: “{e['topic']}” ({D.CH[ck]}): only {n} fresh article(s) in 48 h → an explainer instead: “{topic}”.")
        fmt = "explainer"
    tasks = []
    try:
        if fmt == "special":
            day_topic = f"{topic} — {extra['en']}" if extra.get("en") else topic
            y, who = A.write_special(ck, day_topic, day_topic, "gemini")
            if any(l in langs for l in ("pt", "id")):
                A.add_extra(ck, y, who)
            y = _retitle(y, extra)
            tasks = [{"type": "special", "kind": "special", "channel": ck, "lang": l, "yaml": y,
                      "label": f"{D.CH[ck].split()[0]} 📅 {topic[:24]} {l.upper()}"} for l in langs if y.get(f"news_{l}")]
        else:
            y, who = D.write_explainer(ck, topic, "gemini")
            tasks = [D.explainer_task(ck, l, y) for l in langs if l in ("en", "es")]
    except Exception as ex:
        A.say(f"⚠️ 📅 Plan: “{topic}” ({D.CH[ck]}): couldn't write it today ({type(ex).__name__}).")
        return None
    if not tasks:
        return None
    jid = D.new_job(st, tasks, "plan")
    job = st["jobs"][jid]
    job["auto"] = (e.get("mode") == "auto")
    job["plan"] = {"id": e.get("id"), "topic": topic, "post_at": at_time(e, day).isoformat(),
                   "auto_if_no_answer": bool(e.get("auto_if_no_answer"))}
    A.say(f"📅 Plan: making “{topic}” for {D.CH[ck]} ({fmt}, {'+'.join(x.upper() for x in langs)}), "
          f"to post at {at_time(e, day):%H:%M}" + ("" if job["auto"] else " — it'll come here for ✅ first."))
    return jid


def evergreen_pick(st, ck):
    txt, _ = _get(EVERGREEN)
    topics = ((yaml.safe_load(txt or "") or {}).get("topics") or {}).get(ck) or []
    used = st.setdefault("evergreen_used", {})
    cut = str(A.now().date() - timedelta(days=30))
    for t in topics:
        if used.get(f"{ck}:{t}", "") < cut:
            used[f"{ck}:{t}"] = str(A.now().date())
            return t
    return None


def tick(st):
    """Called on every bot run. Queues at most one plan job per run (the bot then makes it)."""
    try:
        entries, _ = load()
    except Exception:
        return None
    entries += [dict(k, id=f"known-{k.get('id') or k.get('date')}", dates=[k["date"]]) for k in known()
                if k.get("on") and k.get("topic") and k.get("date")]
    today = A.now().astimezone(ZoneInfo("Australia/Sydney")).date()
    if today.day == 1 and st.get("known_reminded") != str(today)[:7]:      # refresh the known dates monthly
        st["known_reminded"] = str(today)[:7]
        A.say("📆 Monthly reminder: refresh plans/known_dates.yml (RBA, ABS releases, holidays) and the evergreen "
              "topics — ask Claude to check the official dates.")
    done = st.setdefault("plan_done", {})
    for k in [k for k in done if k.split(":")[1] < str(A.now().date() - timedelta(days=7))]:
        done.pop(k, None)
    for e in entries:
        z = ZoneInfo(e.get("tz") or "Australia/Sydney")
        day = A.now().astimezone(z).date()
        extra = runs_on(e, day)
        if extra is None:
            continue
        when = at_time(e, day)
        now = A.now().astimezone(z)
        for ck in e.get("channels") or ["australia"]:
            key = f"{e.get('id')}:{day}:{ck}"
            if key in done or now < when - timedelta(minutes=LEAD_MIN):
                continue
            if now > when + timedelta(hours=LATE_H):
                done[key] = "missed"
                A.say(f"⚠️ 📅 Plan: “{e.get('topic')}” ({D.CH.get(ck, ck)}) at {when:%H:%M} was missed (GitHub didn't run in time).")
                continue
            done[key] = "making"
            jid = make(st, e, ck, day, extra)
            done[key] = jid or "skipped"
            A.save_state(st)
            if jid:
                return jid
    return None


def wait_for_time(job):
    """Before posting a plan job: wait until its time (the job starts LEAD_MIN early). Seconds waited."""
    import time
    p = job.get("plan") or {}
    if not p.get("post_at"):
        return 0
    s = (datetime.fromisoformat(p["post_at"]) - A.now()).total_seconds()
    if 0 < s < 3 * 3600:
        A.log(f"Plan: waiting {s / 60:.0f} min for the posting time")
        time.sleep(s)
        return s
    return 0


# ── 📅 Plan in Telegram ─────────────────────────────────────────────────────
def overview(entries=None):
    """The next 29 days: What If calendar + topic plans + known dates that are on. Empty days marked."""
    if entries is None:
        entries, _ = load()
    z = ZoneInfo("Australia/Sydney")
    start = A.now().astimezone(z).date()
    days = {start + timedelta(days=k): [] for k in range(DAYS + 1)}
    try:
        wi = json.loads(A.gh_raw(WHATIF))
        for d, items in (wi.get("days") or {}).items():
            dd = date.fromisoformat(d)
            if dd in days:
                for it in items:
                    icon = {"scheduled": "✅", "posted": "✔️", "waiting": "⏳", "newsdesk": "🖥️"}.get(it.get("state"), "•")
                    days[dd].append(f"{it['time']} 🔮 {icon} {it['title'][:40]}" + (" ⏳upload" if it.get("waiting_upload") else ""))
    except Exception:
        pass
    ks = [dict(k, id=f"known-{k.get('id')}", dates=[k["date"]]) for k in known() if k.get("on")]
    for e in list(entries) + ks:
        for dd in days:
            extra = runs_on(e, dd)
            if extra is None:
                continue
            chans = "".join(D.CH.get(c, c).split()[0] for c in e.get("channels") or ["australia"])
            tag = f" · {extra['en'].title()}" if extra.get("en") else ""
            days[dd].append(f"{e.get('time', '18:30')} 📰 {chans} {e.get('topic', '')[:34]}{tag}"
                            f" ({e.get('format', 'special')}, {e.get('mode', 'review')})")
    lines = ["📅 Next 29 days (Sydney time) — 🔮 What If · 📰 topic plan"]
    for dd, items in days.items():
        if not items:
            lines.append(f"{dd:%a %d %b}: — empty")
        else:
            for it in sorted(items):
                lines.append(f"{dd:%a %d %b} {it}")
    return "\n".join(lines)


def begin(st):
    D.start_flow(st, "plan", step="menu")
    txt = overview()
    for k in range(0, len(txt), 3800):                  # long: split into messages
        A.say(txt[k:k + 3800])
    D.ask_buttons("📅 Plan:", [[("➕ Add", "pl:add"), ("📋 Entries", "pl:list"), ("📆 Known dates", "pl:known")],
                              [("✖ Close", "x:cancel")]])
    return None


PARSE_SYSTEM = (
    "Turn the request into ONE topic-plan entry as YAML, nothing else. Keys: topic (short), channels (list of australia, "
    "world, europe), langs (default [en, es]), time (HH:MM, 24 h), tz (default Australia/Sydney), format (special or "
    "explainer; default special), mode (review or auto; default review), auto_if_no_answer (default false), and ONE of: "
    "dates (list of YYYY-MM-DD) | from + to (YYYY-MM-DD) | every (a weekday name in English, lowercase) + slot "
    "({en: …, es: …}, a short recurring name like 'Cost of living Monday' / 'Lunes del coste de vida') | countdown "
    "({event: {en, es}, date: YYYY-MM-DD, from: YYYY-MM-DD}). Today is {today} (Sydney).")


def parse(text):
    today = A.now().astimezone(ZoneInfo("Australia/Sydney")).date()
    out, _ = A.ask(f"Request: {text}", PARSE_SYSTEM.replace("{today}", f"{today:%A %Y-%m-%d}"), search=False)
    m = re.search(r"```(?:ya?ml)?\s*\n(.*?)```", out, flags=re.S)
    e = yaml.safe_load(m.group(1) if m else out) or {}
    if not isinstance(e, dict) or not e.get("topic"):
        raise ValueError("no topic")
    e["channels"] = [c for c in e.get("channels") or ["australia"] if c in D.CH] or ["australia"]
    e["langs"] = [l for l in e.get("langs") or ["en", "es"] if l in ("en", "es", "pt", "id")] or ["en", "es"]
    if not re.fullmatch(r"\d{1,2}:\d{2}", str(e.get("time") or "")):
        e["time"] = "18:30"
    e["format"] = e.get("format") if e.get("format") in ("special", "explainer") else "special"
    e["mode"] = e.get("mode") if e.get("mode") in ("review", "auto") else "review"
    if not any(e.get(k) for k in ("dates", "from", "every", "countdown")):
        raise ValueError("no dates")
    for k in ("dates",):
        if e.get(k):
            e[k] = [str(_d(x)) for x in e[k]]
    for k in ("from", "to"):
        if e.get(k):
            e[k] = str(_d(e[k]))
    if e.get("every") and str(e["every"]).lower() not in WEEKDAYS:
        raise ValueError("weekday")
    e["id"] = uuid.uuid4().hex[:6]
    return e


def describe(e):
    when = (", ".join(e["dates"]) if e.get("dates") else f"{e['from']} → {e['to']}" if e.get("from") and e.get("to")
            else f"every {e['every']}" + (f" ({(e.get('slot') or {}).get('en', '')})" if e.get("slot") else "")
            if e.get("every") else f"countdown to {(e['countdown'].get('event') or {}).get('en', '')} "
            f"{e['countdown'].get('date')}" if e.get("countdown") else "?")
    return (f"“{e['topic']}” · {' '.join(D.CH.get(c, c).split()[0] for c in e['channels'])} · "
            f"{'+'.join(l.upper() for l in e['langs'])} · {when} · {e.get('time')} · {e.get('format')} · {e.get('mode')}"
            + (" · posts if no answer" if e.get("auto_if_no_answer") else "") + (" · ⏸ stopped" if e.get("stopped") else ""))


def text(st, f, t):
    """A typed message while 📅 Plan waits for a new entry."""
    try:
        e = parse(t)
    except Exception as ex:
        A.say(f"I couldn't read that as a plan ({ex}). Try e.g. “cost of living, Australia, next 7 days, specials, 6:30 pm”.")
        return None
    f["new"], f["step"] = e, "confirm"
    D.ask_buttons("📅 New entry:\n" + describe(e), [[("✅ Save", "pl:save"), ("✖ Cancel", "x:cancel")]])
    return None


def tap(st, parts, msg):
    f = D.flow(st)
    k = parts[1]
    A.drop_buttons(msg)
    if k == "add":
        if not f or f.get("flow") != "plan":
            f = D.start_flow(st, "plan", step="text")
        f["step"] = "text"
        A.say("Type the plan in your own words, e.g.\n• cost of living, Australia, next 7 days, specials, 6:30 pm\n"
              "• every Monday: cost of living, Australia, EN + ES, 6:30 pm, “Cost of living Monday”\n"
              "• countdown to Christmas from 18 Dec, Australia and World, 7 pm")
        return None
    entries, sha = load()
    if k == "save" and f and f.get("new"):
        entries.append(f["new"])
        save(entries, sha, f"Topic plan: add {f['new']['topic']}")
        st.pop("desk", None)
        D.menu("✅ Saved: " + describe(f["new"]))
        return None
    if k == "list":
        if not entries:
            D.menu("📋 No entries yet. 📅 Plan → ➕ Add.")
            return None
        rows = [[(f"{'▶️' if e.get('stopped') else '⏸'} {e['topic'][:20]}", f"pl:stop:{e['id']}"),
                 (f"🗑 {e['topic'][:20]}", f"pl:del:{e['id']}")] for e in entries[:12]]
        A.say("📋 Entries:\n" + "\n".join(f"• {describe(e)}" for e in entries))
        D.ask_buttons("⏸ stop / ▶️ start again · 🗑 remove:", rows + [[("✖ Close", "x:cancel")]])
        return None
    if k in ("stop", "del") and len(parts) == 3:
        e = next((x for x in entries if x.get("id") == parts[2]), None)
        if not e:
            D.menu("That entry isn't there any more.")
            return None
        if k == "del":
            entries.remove(e)
        else:
            e["stopped"] = not e.get("stopped")
        save(entries, sha, f"Topic plan: {k} {e['topic']}")
        D.menu(("🗑 Removed: " if k == "del" else ("⏸ Stopped: " if e.get("stopped") else "▶️ On again: ")) + e["topic"])
        return None
    if k == "known":
        ks = known()
        if not ks:
            D.menu("No known dates list yet.")
            return None
        A.say("📆 Known dates (switch on the ones you want; on the day they become a special with the real numbers):\n" +
              "\n".join(f"{'🟢' if x.get('on') else '⚪'} {x['date']} {x.get('name')}" for x in ks[:30]))
        rows = [[(f"{'🟢' if x.get('on') else '⚪'} {x['date'][5:]} {x.get('name', '')[:22]}", f"pl:kn:{x.get('id')}")]
                for x in ks[:14]]
        D.ask_buttons("Tap to switch on / off:", rows + [[("✖ Close", "x:cancel")]])
        return None
    if k == "kn" and len(parts) == 3:
        txt, ksha = _get(KNOWN)
        data = yaml.safe_load(txt or "") or {}
        for x in data.get("events") or []:
            if str(x.get("id")) == parts[2]:
                x["on"] = not x.get("on")
                _put(KNOWN, yaml.safe_dump(data, allow_unicode=True, sort_keys=False, width=1000), ksha,
                     f"Known dates: {'on' if x['on'] else 'off'} {x.get('name')}")
                D.menu(f"{'🟢 On' if x['on'] else '⚪ Off'}: {x['date']} {x.get('name')}")
                return None
        return None
    return None
