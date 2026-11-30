"""
desk_chart.py — 📈 Create chart (stage 39, 30 Nov 2026). Replaces 🔎 Fact check on the Telegram menu.

You pick the channel and the languages, then type the topic and roughly which data ("Australian visa fees, compared
with the last 10 years"). It researches the topic on the web (Gemini with Google Search; Claude with web search if
Gemini can't search, fails, or you pick Claude), writes 2–5 animated charts with sources and a voice-over, and sends
the videos for review (the usual ✅ Post / ✖️ Cancel). Tick "Post without review" before typing the topic and it posts
straight away instead — but only when every check passes (sources, second source or hedge, every spoken number in
the data); otherwise it falls back to review. The same daily cap as ⚡ Auto Post All.

The videos are made by the reels repos' chart_reel.py (the Charts of the Week renderer, research mode): one chart
per scene, two spoken lines each, so the length follows the data (about 25 s for 2 charts, 60–80 s for 5).
Button codes: cx:auto (toggle), cx:w (writer), cx:rw (rewrite with Claude). Public-log rule: only short status lines.
"""
import random
import re
from datetime import date

import yaml

A = None                                       # alerts module (set by desk.py)
D = None                                       # desk module
TEMPLATES = ("bars", "line", "donut", "slope", "bignum", "race", "waffle", "scale", "area", "range", "ladder", "versus")
PALETTE = ["#2163D6", "#009688", "#2EA043", "#E8AA00", "#F06E28", "#7E46C8", "#D63384", "#008CBA", "#CD7800", "#5A6EDC"]
RIBBON = {"en": "THE DATA", "es": "LOS DATOS", "pt": "OS DADOS", "id": "DATANYA"}
OUTRO = {"en": "Follow for more stories told with data.", "es": "Síguenos para más historias contadas con datos.",
         "pt": "Siga para mais histórias contadas com dados.", "id": "Ikuti untuk cerita lain lewat data."}
CTA = {"en": "Follow for more data stories", "es": "Síguenos: más historias con datos",
       "pt": "Siga: mais histórias com dados", "id": "Ikuti: cerita lewat data"}
TAGS = {"en": "#Data #News #Explained #Charts", "es": "#Datos #Noticias #Explicado #Gráficos",
        "pt": "#Dados #Notícias #Explicado #Gráficos", "id": "#Data #Berita #Penjelasan #Grafik"}
LANG_NAMES = {"en": "English", "es": "Spanish from Spain", "pt": "Brazilian Portuguese", "id": "Indonesian"}

FORMAT = """type: charts_week
research: true
topic_en: "Visa fees in Australia"      # 2-5 words, one per language
topic_es: "Visados en Australia"
claim_en: "Student visa fee up 180% in ten years"   # the first spoken line: the most striking fact, max 10 words
claim_es: "El visado de estudiante, un 180 % más caro en diez años"
charts:                                 # 2 to 5 charts, in the order of the story
  - chart: line                         # bars | line | donut | slope | bignum | race | waffle | scale | area | range | ladder | versus
    title_en: "Student visa fee (AUD)"
    title_es: "Tasa del visado de estudiante (AUD)"
    labels: ["2016", "2018", "2020", "2022", "2024", "2026"]   # or labels_en / labels_es when they are words
    values: [550, 575, 620, 650, 1600, 2000]                 # numbers only, exactly as the source gives them
    unit: ""                            # "%", "pp", "bn", "°C"… (short units only); prefix: "$" if money
    decimals: 0
    highlight: 5
    period: "2016-2026"
    source: "Home Affairs"              # SHORT name (shown on screen, max 45 characters)
    source_url: "https://immi.homeaffairs.gov.au/..."
    source_date: "2026-07-01"
    confirmed_by: "ABC News, 2026-07-02" # a second source with the same numbers, OR hedge: true
    lines_en: ["The student visa fee went from 550 to 2,000 dollars.", "Studying in Australia now costs more before you even arrive."]
    lines_es: ["La tasa pasó de 550 a 2.000 dólares.", "Estudiar en Australia cuesta más antes incluso de llegar."]
"""

RULES = """Rules:
- Research first: the sites that publish the data (government departments, statistics offices, central banks, IMF,
  World Bank, OECD, Eurostat, ABS, BLS, UN, WHO, IEA, company reports) and the latest news. Prefer the newest release.
  Fer may say which data he wants and over which years: follow that (e.g. "the last 10 years" = 10 years of values).
- Every number must come from a page you found: source (SHORT name), source_url (the exact page) and source_date.
  Copy numbers exactly; don't compute new ones except simple differences / % changes that you also say.
- Every number needs a second source (confirmed_by) OR hedge: true — and then the spoken lines say "about" / "reports
  suggest" ("alrededor de" / "según…"). Never invent a number to fill a chart. If you can't find the data, say so in a
  YAML comment and make fewer charts.
- As many charts as the topic needs, 2 to 5, telling ONE story in order: what is happening → how big → compared with
  what → what it means. Chart types: line = change over time (4+ evenly spaced points; fewer → bars); bars = compare
  2–8 things; bignum = one key number with its change; slope / versus = before → after; donut / waffle = shares of a
  whole; ladder = a ranking; scale = sizes side by side; race = a ranking over time; area = shares over time; range =
  estimates with low / high.
- lines_<lang>: exactly 2 sentences per chart, max 18 words each: the point, then what it means / the consequence.
  Numbers said aloud must be in that chart's values or labels.
- Neutral and factual; no opinions; consequences only when sources support them.
- Reply with ONE yaml code block containing only the YAML."""


def _region(ck):
    return {"australia": "Australia (and how it compares)", "europe": "Europe / the EU"}.get(ck, "the world")


def prompt(ck, topic, langs):
    ln = ", ".join(f"{l} = {LANG_NAMES[l]}" for l in langs)
    return (f"Make a short data video (2–5 animated charts) about: {topic}\nFocus: {_region(ck)}. Today's date: "
            f"{date.today().isoformat()}. Languages: {ln} — every text field in each language (title_<lang>, claim_<lang>, "
            f"topic_<lang>, lines_<lang>, labels_<lang> when labels are words).\n\n{RULES}\n\nYAML format (follow it exactly):\n{FORMAT}")


SYSTEM = ("You are a data journalist. You research a topic on the web and turn it into a short, accurate chart video "
          "script in YAML. Accuracy beats drama.")


def _gemini_search(user):
    """Gemini WITH Google Search, or an error (no quiet fallback to writing without search: data must be looked up)."""
    import os
    import urllib.parse
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise Exception("no Gemini key")
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/{A.GEMINI_MODEL}:generateContent?key="
           f"{urllib.parse.quote(key)}")
    body = {"contents": [{"parts": [{"text": user}]}], "system_instruction": {"parts": [{"text": SYSTEM}]},
            "generationConfig": {"maxOutputTokens": 6000}, "tools": [{"google_search": {}}]}
    d = A.http_json("POST", url, body, timeout=180)
    return "".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"])


def _strip(out):
    out = re.sub(r"</?cite\b[^>]*>", "", out or "")
    m = re.search(r"```(?:ya?ml)?\s*\n(.*?)```", out, re.S)
    if m:
        return m.group(1)
    i = out.find("type:")
    return out[i:] if i >= 0 else out


def repair(text):
    """Rebuild a chart list that lost its "- " / indentation. → fixed text or None."""
    lines = _strip(text).splitlines()
    starts = [i for i, l in enumerate(lines) if re.match(r"^\s*-?\s*chart:\s*\S", l)]
    if not starts:
        return None
    out = [l for l in lines[:starts[0]] if not re.match(r"^\s*charts:\s*$", l)] + ["charts:"]
    for n, i in enumerate(starts):
        block = [l.strip() for l in lines[i:(starts[n + 1] if n + 1 < len(starts) else len(lines))] if l.strip()]
        block[0] = re.sub(r"^-?\s*", "", block[0])
        out += ["  - " + block[0]] + ["    " + l for l in block[1:]]
    return "\n".join(out) + "\n"


def parse(out):
    d = {}
    for text in (_strip(out), re.sub(r"</?cite\b[^>]*>", "", out or "")):
        try:
            d = yaml.safe_load(text) or {}
        except Exception:
            d = {}
        if isinstance(d, dict) and d.get("charts"):
            break
    if not isinstance(d, dict) or not d.get("charts"):
        fixed = repair(out)
        try:
            d = (yaml.safe_load(fixed) or {}) if fixed else d
        except Exception:
            pass
    if not isinstance(d, dict) or not isinstance(d.get("charts"), list) or not d["charts"]:
        raise Exception("the answer had no charts")
    return d


def finish(d, langs):
    d["type"], d["research"] = "charts_week", True
    d.setdefault("accent", random.choice(PALETTE))
    for l in langs:
        d.setdefault(f"ribbon_{l}", RIBBON[l])
        d.setdefault(f"outro_{l}", OUTRO[l])
        d.setdefault(f"cta_{l}", CTA[l])
        d.setdefault(f"tags_{l}", TAGS[l])
    d["charts"] = [c for c in d["charts"] if isinstance(c, dict)][:5]
    for sc in d["charts"]:
        if sc.get("chart") == "bignum" and str(sc.get("unit")) == "%":
            sc.setdefault("change_unit", "pts")
    return d


def _derived(vals):
    out = set()
    for a in vals:
        for b in vals:
            if a != b:
                out |= {round(abs(b - a)), round(abs(b - a), 1)}
                if a:
                    out |= {round(abs((b - a) / a * 100)), round(abs((b - a) / a * 100), 1)}
        for k in (1000, 1000000, 0.001):
            out |= {round(abs(a) * k), round(abs(a) * k, 1)}
        if a:
            out |= {round(b / a, 1) for b in vals if b} | {round(b / a) for b in vals if b}   # "3 times higher"
    return out


def check(d, langs):
    """→ list of problems (empty = safe to post without review)."""
    warn = []
    charts = d.get("charts") or []
    if not 2 <= len(charts) <= 5:
        warn.append(f"{len(charts)} charts (the video needs 2–5)")
    for n, sc in enumerate(charts, 1):
        if sc.get("chart") not in TEMPLATES:
            warn.append(f"Chart {n}: chart type '{sc.get('chart')}'")
        for k in ("source", "source_url", "source_date"):
            if not sc.get(k):
                warn.append(f"Chart {n}: {k} is missing")
        if sc.get("source_url") and not str(sc["source_url"]).startswith("http"):
            warn.append(f"Chart {n}: source_url isn't a link")
        if not sc.get("confirmed_by") and not sc.get("hedge"):
            warn.append(f"Chart {n}: one source only and no hedge")
        try:
            vals = D.spec_values(sc)
        except Exception:
            vals = []
            warn.append(f"Chart {n}: a value isn't a number")
        if sc.get("labels") is not None and sc.get("values") is not None and len(sc["labels"]) != len(sc["values"]):
            warn.append(f"Chart {n}: {len(sc['labels'])} labels but {len(sc['values'])} values")
        ok = set(round(v, 1) for v in vals) | set(round(v) for v in vals) | _derived(vals)
        labs = " ".join(str(x) for l in langs for x in (sc.get(f"labels_{l}") or sc.get("labels") or []))
        ok |= set(round(v) for v in D.nums(labs))
        for l in langs:
            lines = sc.get(f"lines_{l}") or []
            if len(lines) < 2:
                warn.append(f"Chart {n} {l.upper()}: needs 2 lines")
            for ln in lines:
                if len(str(ln).split()) > 22:
                    warn.append(f"Chart {n} {l.upper()}: a line is long ({len(str(ln).split())} words)")
                bad = [x for x in D.nums(ln) if round(abs(x), 1) not in ok and round(abs(x)) not in ok
                       and not (abs(x) == int(abs(x)) and 1800 <= abs(x) <= 2200)]
                if bad:
                    warn.append(f"Chart {n} {l.upper()}: “{str(ln)[:60]}” says {bad[0]:g}, not in the data")
    allv = set()
    for sc in charts:
        try:
            v = D.spec_values(sc)
            allv |= set(round(x, 1) for x in v) | set(round(x) for x in v) | _derived(v)
        except Exception:
            pass
    for l in langs:
        c = str(d.get(f"claim_{l}") or "")
        if not c:
            warn.append(f"{l.upper()}: no claim (first line)")
        elif any(round(abs(x), 1) not in allv and round(abs(x)) not in allv and not 1800 <= abs(x) <= 2200
                 for x in D.nums(c)):
            warn.append(f"{l.upper()} claim: a number isn't in the charts")
    return list(dict.fromkeys(warn))


def research(ck, topic, langs, writer="gemini"):
    """→ (yaml dict, who, problems). Gemini (with search) first unless writer is claude; the other one if it fails."""
    user = prompt(ck, topic, langs)
    order = ["claude", "gemini"] if writer == "claude" else ["gemini", "claude"]
    last, best = None, None
    for who in order:
        try:
            out = _gemini_search(user) if who == "gemini" else A.claude(user, SYSTEM, search=True, max_tokens=6000)
            d = finish(parse(out), langs)
            probs = check(d, langs)
            if not probs:
                return d, who, []
            if best is None or len(probs) < len(best[2]):
                best = (d, who, probs)
            A.log(f"chart: {who} text has {len(probs)} problem(s)")
        except Exception as e:
            last = e
            A.log(f"chart: {who} failed ({type(e).__name__}: {str(e)[:80]})")
    if best:
        return best
    raise Exception(f"no writer could research it ({type(last).__name__ if last else 'no answer'})")


# ── the flow ────────────────────────────────────────────────────────────────
def topic_rows(f):
    rv = "☑️ Post without review" if f.get("noreview") else "☐ Post without review"
    wr = "✍️ Writer: Claude" if f.get("writer") == "claude" else "✍️ Writer: Gemini (Claude if it can't)"
    return [[(rv, "cx:auto")], [(wr, "cx:w")], [("✖ Cancel", "x:cancel")]]


def ask_topic(st, f):
    f["step"] = "topic"
    f.setdefault("writer", "gemini")
    m = D.ask_buttons("📈 Type the topic and, roughly, which data — for example:\n“increase of visa prices in Australia, "
                      "compared with the last 10 years”.\n\nIt researches it, makes 2–5 charts with sources and a "
                      "voice-over, and sends you the videos to approve. Tick the box first to post without review.",
                      topic_rows(f))
    f["msg"] = (m or {}).get("message_id")
    return None


def tap(st, parts, msg):
    f = D.flow(st)
    if not f or f.get("flow") != "chartx":
        A.drop_buttons(msg)
        A.say("⌛ That choice has expired — start again from the menu.")
        return None
    k = parts[1] if len(parts) > 1 else ""
    if k == "auto":
        f["noreview"] = not f.get("noreview")
    elif k == "w":
        f["writer"] = "gemini" if f.get("writer") == "claude" else "claude"
    elif k == "rw" and f.get("step") == "drafted":
        A.drop_buttons(msg)
        return got_topic(st, f, f.get("topic", ""), "claude")
    if f.get("step") == "topic":
        D.edit_buttons(msg.get("message_id"), topic_rows(f))
    return None


def preview(ck, d, langs, who, probs):
    out = [f"📈 {D.CH[ck]} chart video ({'Claude' if who == 'claude' else 'Gemini'}) — {len(d['charts'])} charts"]
    for l in langs:
        out.append(f"\n{A.FLAGS[l]} {d.get(f'claim_{l}', '')}")
        for n, sc in enumerate(d["charts"], 1):
            out.append(f"{n}. {sc.get(f'title_{l}') or sc.get('title_en', '')} ({sc.get('chart')}): "
                       + " ".join(str(x) for x in (sc.get(f'lines_{l}') or [])))
    out.append("\nSources:")
    for n, sc in enumerate(d["charts"], 1):
        out.append(f"{n}. {sc.get('source', '?')} {sc.get('source_date', '')} — {sc.get('source_url', '')}"
                   + (f" · ✔ {sc['confirmed_by']}" if sc.get("confirmed_by") else " · hedged" if sc.get("hedge") else ""))
    if probs:
        out.append("\n⚠️ " + "\n⚠️ ".join(probs[:8]))
    return "\n".join(out)


def task(ck, lang, d):
    flag = D.CH[ck].split()[0]
    name = D.NAMES[ck][0 if lang == "en" else 1]
    topic = str(d.get(f"topic_{lang}") or d.get("topic_en") or "").strip()
    claim = str(d.get(f"claim_{lang}") or "").strip()
    title = f"{topic + ': ' if topic and topic.lower() not in claim.lower() else ''}{claim} 📊 | {name} {flag} #Shorts"
    return {"type": "charts", "kind": "charts_week", "channel": ck, "lang": lang, "yaml": d, "title": title[:100],
            "label": f"{flag} Chart video {lang.upper()} · {topic[:28]}"}


def got_topic(st, f, topic, writer=None):
    f["topic"] = topic
    ck, langs = f["channels"][0], f["langs"]
    writer = writer or f.get("writer", "gemini")
    A.say(f"🔎 Researching “{topic[:80]}” for {D.CH[ck]} ({' + '.join(l.upper() for l in langs)})… "
          f"about 1–2 minutes.")
    try:
        d, who, probs = research(ck, topic, langs, writer)
    except Exception as e:
        f["step"] = "topic"
        A.say(f"⚠️ Couldn't research it ({str(e)[:120]}). Type the topic again (more precise helps), or ✖ Cancel.")
        return None
    f["drafts"], f["step"], f["who"] = {ck: d}, "drafted", who
    if f.get("noreview"):
        n = len(D.AUTO.used_today(st))
        if probs:
            A.say(preview(ck, d, langs, who, probs) + "\n\n⚠️ Not posted automatically: it didn't pass every check. "
                  "Review it instead:")
        elif n >= D.AUTO.CAP:
            A.say(preview(ck, d, langs, who, probs) + f"\n\n⚠️ Today's automatic-post limit is reached ({n} of "
                  f"{D.AUTO.CAP}). Review it instead:")
        else:
            tasks = [task(ck, l, d) for l in langs]
            jid = D.new_job(st, tasks, "chart video (auto)")
            st["jobs"][jid]["auto"] = True
            st.setdefault("auto_log", []).append(A.iso())
            st["auto_log"] = st["auto_log"][-30:]
            st.pop("desk", None)
            A.say(preview(ck, d, langs, who, probs))
            mins = 4 + 2 * len(tasks)
            D.menu(f"⚡ Making and posting {len(tasks)} video{'s' if len(tasks) > 1 else ''} without review (about "
                   f"{mins}–{mins + 6} min). You'll get the links and a 🗑 Delete button for {D.AUTO.DELETE_MIN} min.")
            return ("post", jid)
    else:
        A.say(preview(ck, d, langs, who, probs))
    D.ask_buttons("Check the numbers and sources, then:", [[("🎬 Make the videos", "g:make")],
                  [("✍️ Rewrite with Claude", "cx:rw"), ("✖ Cancel", "x:cancel")]])
    return None
