"""write.py — topic → researched facts → checked shot list (EN) → trial version → ES/PT/ID + titles.

research(topic, link)        facts with sources (Gemini + Google Search, GNews articles; Claude fallback)
verify(facts)                a second, separate search pass: facts it can't confirm are dropped
write_script(res, secs)      the EN shot list (QUICK_STYLE.md rules), then a code check: every number on screen
                             or in the voice must be in the confirmed facts, every visual must be one we can draw
trial_of(script, res)        a different hook + a different order of the middle sections
translate(script, lang)      every on-screen / spoken text, numbers kept; key words re-matched
texts(script, res, lang)     title, description (with the source list), hashtags
channels(res)                which channels fit (australia / world / europe / crypto)
"""
import concurrent.futures as cf
import copy
import datetime as dt
import html as _html
import json
import os
import re
import urllib.parse
import urllib.request

from . import ai
from . import library as L
from . import objects as O
from .builder import ELEMENTS

LANG_NAME = {"en": "English", "es": "Spanish from Spain", "pt": "Brazilian Portuguese", "id": "Indonesian"}
WPS = 3.1                                           # SPOKEN words per second, gaps included (measured 18 Dec: 308 in 98.7 s)
VISUALS = set(ELEMENTS) | {"map"}
HOOKS = ["contrast", "same-day surprise", "number first", "question first"]


def _log(*a):
    print(*a, flush=True)


# ── 1. research ──────────────────────────────────────────────────────────────────────────────────────────────
def _page_text(url, n=9000):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (newsbot)"})
        with urllib.request.urlopen(req, timeout=25) as r:
            raw = r.read(1_500_000).decode("utf-8", "ignore")
        raw = re.sub(r"(?is)<(script|style|nav|footer|header)[^>]*>.*?</\1>", " ", raw)
        t = _html.unescape(re.sub(r"<[^>]+>", " ", raw))
        return re.sub(r"\s+", " ", t)[:n]
    except Exception:
        return ""


def _resolve(url):
    """Gemini's grounding links are redirects: follow them to the real page (and check that it exists)."""
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0 (newsbot)"})
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.geturl()
    except urllib.error.HTTPError as e:
        if e.code in (403, 405, 429):                 # the page is there but doesn't like HEAD/bots
            return e.geturl() or url
        return None
    except Exception:
        return None


RESEARCH_SYS = """You research one news story for a 60–180 second vertical explainer video. Search the web for the newest
reporting AND the background numbers that make it understandable (history, comparisons, who is affected, what's next).

Rules:
- Every fact must come from a page you actually found. Give the publisher name and the exact page URL.
- Numbers exactly as reported, with units and dates. Prefer official sources (statistics offices, central banks,
  governments, company filings) and major outlets. No rumours; if outlets disagree, leave the number out.
- No quotes unless a source quotes the words exactly; then copy them word for word with who said them.
- 'series' = time series good for a line chart (4–12 points, same unit), only if a source gives the numbers.
- 'compare' = sets of comparable values (countries, companies, years) good for a bar chart, same unit.

Reply with JSON only:
{"headline": "...", "summary": "3-4 plain sentences", "date": "YYYY-MM-DD of the news",
 "countries": ["countries the story is about, in English"], "places": ["cities/regions named"],
 "topic_kind": "economy|politics|conflict|crypto|science|climate|business|other",
 "sources": [{"id": "s1", "name": "Publisher", "url": "https://..."}],
 "facts": [{"id": "f1", "text": "one plain sentence", "numbers": ["395 tonnes"], "date": "...", "src": "s1"}],
 "quotes": [{"id": "q1", "text": "exact words", "who": "name, role", "src": "s1"}],
 "series": [{"id": "t1", "label": "what it measures, unit", "x": ["1996", "..."], "y": [388, 331], "src": "s2"}],
 "compare": [{"id": "c1", "label": "what it measures, unit", "rows": [{"name": "Germany", "value": 3352}], "src": "s3"}]}
Aim for 10–16 facts. For economy stories try hard to find a 'series' (e.g. the last 6–12 months or years of the
main number) — a line chart makes the video."""


STOP = set("a an the of in on at to for and or is are was were be by with from as into over after before about its it this "
           "that than falls fall rises rise hits new says said will".split())


def _news(topic):
    """GNews wants plain key words: try the 6 most telling words, then 4, then 3."""
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z'-]+", topic) if w.lower() not in STOP]
    seen = []
    for n in (6, 4, 3):
        q = " ".join(words[:n])
        if not q or q in seen:
            continue
        seen.append(q)
        arts = ai.gnews(q, n=10)
        if len(arts) >= 3:
            return arts
    return ai.gnews(" ".join(words[:2]), n=10) if len(words) >= 2 else []


def gather(topic, link=None, n_fetch=7, log=_log):
    """The story's own page + the newest GNews articles, with their text where the site lets us read it."""
    docs = []
    if link:
        docs.append({"name": urllib.parse.urlparse(link).netloc.replace("www.", ""), "url": link, "date": "", "text": ""})
    for a in _news(topic):
        if a.get("url") and all(a["url"] != d["url"] for d in docs):
            docs.append({"name": (a.get("source") or {}).get("name", ""), "url": a["url"], "date": a.get("publishedAt", "")[:10],
                         "text": "", "desc": f"{a.get('title', '')}. {a.get('description', '')} {a.get('content', '')}"})
    with cf.ThreadPoolExecutor(8) as ex:
        texts = list(ex.map(lambda d: _page_text(d["url"], 7000), docs[:n_fetch]))
    for d, t in zip(docs, texts + [""] * len(docs)):
        d["text"] = t if len(t) > 600 else d.get("desc", "")
    docs = [d for d in docs if d["text"]]
    for i, d in enumerate(docs):
        d["id"] = f"s{i + 1}"
        d.pop("desc", None)
    log(f"gather: {len(docs)} articles ({sum(len(d['text']) > 1500 for d in docs)} full pages)")
    return docs


def _docs_blob(docs, n=5500):
    return "\n\n".join(f"[{d['id']}] {d['name']} · {d['date']} · {d['url']}\n{d['text'][:n]}" for d in docs)


def research(topic, link=None, log=_log, query=None):
    """query (🔁 Replicate): 3–6 plain key words for the news search when the topic is a long sentence."""
    today = dt.date.today().isoformat()
    docs = gather(query or topic, link, log=log)
    if len(docs) < 3 and query:
        docs = gather(topic, link, log=log) or docs
    ctx = (f"Story: {topic}\nToday: {today}\n\nArticles (their ids are source ids — reuse them; give new sources "
           f"ids from s{len(docs) + 1}):\n" + _docs_blob(docs))
    res, who, grounded = None, None, []
    tries = [("gemini+search", lambda: ai.gemini(ctx, RESEARCH_SYS, search=True, max_tokens=12000)),
             ("gemini", lambda: (_ for _ in ()).throw(RuntimeError("no articles to read")) if len(docs) < 3 else ai.gemini(ctx + "\n\nNo web search this time: use ONLY these articles; every source id must be one of them.",
                                          RESEARCH_SYS, json_out=True, max_tokens=12000)),
             ("claude+search", lambda: ai.claude(ctx, RESEARCH_SYS, search=True, max_tokens=12000))]
    for name, fn in tries:
        try:
            text, grounded = fn()
            res, who = ai.json_from(text), name
            break
        except Exception as e:
            log(f"research: {name} unavailable ({type(e).__name__}: {str(e)[:60]})")
    if res is None and len(docs) >= 3:
        text, who, _ = ai._wait_for_gemini(ctx + "\n\nNo web search this time: use ONLY these articles; every source id "
                                           "must be one of them.", RESEARCH_SYS, False, 12000, True, log)
        res, who = ai.json_from(text), "gemini"
    if res is None:
        raise RuntimeError("no AI could research the story")
    res["writer"] = who.split("+")[0]
    res["research_by"] = who
    by_id = {d["id"]: d for d in docs}
    real = []
    for g in grounded[:20]:
        u = _resolve(g["url"]) if "grounding-api-redirect" in g["url"] else g["url"]
        if u:
            real.append({"name": g.get("name", ""), "url": u})
    srcs = []
    for s in res.get("sources", []):
        if s.get("id") in by_id:                               # an article we read: keep our name/url/text
            d = by_id[s["id"]]
            srcs.append({"id": d["id"], "name": d["name"], "url": d["url"]})
            continue
        ok = s.get("url") and _resolve(s["url"])
        if not ok:
            dom = re.sub(r"^www\.", "", urllib.parse.urlparse(s.get("url", "")).netloc)
            alt = next((r for r in real if dom and dom in r["url"]), None)
            ok = alt["url"] if alt else ""
        srcs.append({"id": s.get("id"), "name": s.get("name", ""), "url": ok, "unchecked_link": not ok})
    for d in docs:                                             # articles the model used but didn't list
        if d["id"] not in {s["id"] for s in srcs}:
            srcs.append({"id": d["id"], "name": d["name"], "url": d["url"]})
    res["sources"] = srcs
    res["docs"] = docs
    log(f"research ({who}): {len(res.get('facts', []))} facts, {len(res.get('series', []))} series, "
        f"{len(res.get('compare', []))} comparisons, {len(res.get('quotes', []))} quotes")
    return res


VERIFY_SYS = """You are a strict fact checker. For each item, search the web and decide whether a reliable source
confirms it as written (numbers, units, dates, who). Rounding is fine; a different number is not. A quote must
match word for word. If you can't find confirmation, it is NOT confirmed. Reply with JSON only:
{"items": [{"id": "f1", "ok": true, "fix": "only if a small correction makes it right, else empty", "url": "page that confirms it"}]}"""


def _in_text(n, text_nums):
    for a in text_nums:
        for scale in (1, 1e3, 1e6, 1e9):
            b = a / scale
            if b and abs(n - b) / abs(b) <= .006:
                return True
    return False


def _item_numbers(key, it):
    if key == "series":
        return [float(y) for y in it.get("y", []) if isinstance(y, (int, float))]
    if key == "compare":
        return [float(r["value"]) for r in it.get("rows", []) if isinstance(r.get("value"), (int, float))]
    return [n for n in _nums(" ".join([it.get("text", "")] + [str(x) for x in it.get("numbers", [])])) if not (1900 <= n <= 2100)]


def verify(res, log=_log):
    """Pass 1 (free, no AI): numbers/quotes found in the text of the article they cite → confirmed.
    Pass 2: the rest goes to a separate search check (Gemini, Claude as fallback); unconfirmed items are dropped."""
    docs = {d["id"]: d for d in res.get("docs", [])}
    doc_nums = {k: _nums(d["text"]) for k, d in docs.items()}
    confirmed, ask = set(), []
    for key in ("facts", "quotes", "series", "compare"):
        for it in res.get(key, []):
            d = docs.get(it.get("src"))
            if d and key == "quotes":
                if _norm(it.get("text", "")) in _norm(d["text"]):
                    confirmed.add(it["id"])
                    continue
            elif d:
                ns = _item_numbers(key, it)
                if ns and all(_in_text(n, doc_nums[d["id"]]) for n in ns):
                    confirmed.add(it["id"])
                    continue
            ask.append((key, it))
    log(f"verify: {len(confirmed)} items confirmed in the cited article text; {len(ask)} need a search check")
    verdict = {}
    if ask:
        items = [{"id": it["id"], key: it.get("text") or it.get("label"), **({"x": it["x"], "y": it["y"]} if key == "series" else {}),
                  **({"rows": it["rows"]} if key == "compare" else {}), **({"who": it.get("who")} if key == "quotes" else {})}
                 for key, it in ask]
        for name, fn in [("gemini+search", lambda: ai.gemini(json.dumps({"items": items}, ensure_ascii=False), VERIFY_SYS, search=True, max_tokens=6000)),
                         ("claude+search", lambda: ai.claude(json.dumps({"items": items}, ensure_ascii=False), VERIFY_SYS, search=True, max_tokens=6000))]:
            try:
                text, _ = fn()
                verdict = {v["id"]: v for v in ai.json_from(text).get("items", [])}
                log(f"verify ({name}): {sum(1 for v in verdict.values() if v.get('ok'))} of {len(items)} confirmed by search")
                break
            except Exception as e:
                log(f"verify: {name} unavailable ({type(e).__name__})")
    dropped = []
    for key in ("facts", "quotes", "series", "compare"):
        keep = []
        for it in res.get(key, []):
            v = verdict.get(it["id"])
            if it["id"] in confirmed or (v and v.get("ok")):
                if v and v.get("fix") and key == "facts":
                    it["text"] = v["fix"]
                keep.append(it)
            else:
                dropped.append(it["id"])
        res[key] = keep
    res["dropped"] = dropped
    log(f"verify: kept {len(res['facts'])} facts, {len(res['quotes'])} quotes, {len(res['series'])} series, "
        f"{len(res['compare'])} comparisons; dropped {len(dropped)} ({', '.join(dropped) or 'none'})")
    return res


# ── 2. the shot list ─────────────────────────────────────────────────────────────────────────────────────────
VISUAL_DOC = """Visual types (one per beat; "at": a word of "say" the visual lands on, optional):
- number {value, decimals?, prefix?, suffix?, caption?, object?, tone?}: a big counting number. suffix like " TONNES" or "%".
- line {points:[...], x_labels:[...], prefix?, caption, show_to?, tags:[{i, text, tone}], drop_from?}; a later beat can
  continue the same chart with {type:"line", update:true, show_to:N}. From a 'series', or 3+ dated values of the same
  measure in the facts (e.g. a year ago / last month / now) with their real dates as x_labels — never invent points.
- bars {rows:[{country?: "DEU", label?, value, text, tone?}], caption}: 2–6 rows, flags shown for countries. From
  'compare' or comparable values in the facts.
- donut {value: 0-100, center: "40%", caption, above?}; update with {type:"donut", update:true, value, center, tone}.
- compare {left:{title, object?|icon?|country?, points:[..max 3, start with "✗ " for a minus]}, right:{same}}.
- card {title, value, caption?, tone?, object?|icon?|country?}: a fact card (value is short text, e.g. "−$11 BILLION").
- tag {text, tone}: a short label pill (e.g. "58% OF RESERVES").  stamp {text, tone}: a big stamp over the current visual.
- timeline {a:{date, label}, b:{date, label}, caption}.  year {year, top?, caption}.  months {lit: 1-12, caption}.
- breaking {headline, object?}: hook card.  quote {text, who}: only exact quotes from 'quotes'.
- icons {items:[{icon: a plain word, label}]} up to 4.  flags {countries:[...], caption}.  table {title, rows:[[name, value]]}.
- object {name, count?: 1-6, caption?}.  flow {from:{object?|country?|icon?, label}, to:{...}}.
- counter {title, start, per_second, prefix?, caption}: a running clock (debt, population) — only with a confirmed rate.
- map {countries:[...], highlight: "flag"|"red"|"gold", pins:[{place: "a city", label, sub?}], lines:[{from, to, tone}], focus?:[...]}:
  map beats in one section share one map; each adds pins/lines and moves the camera.
Objects must show the actual thing (banknotes/coins only for money, oil_barrel only for oil…); leave "object" out
when nothing fits. Objects (drawn): """ + ", ".join(sorted(O.OBJECTS)) + """.
Tones: gold, red, green, white.  Moods (light colour of a section): gold (money/neutral), red (bad news, danger),
green (growth, good), slate (politics, calm facts)."""

WRITE_SYS = """You write the script for a fast vertical news explainer (YouTube Short / Instagram reel) in plain English.
One voice explains one story with big numbers, charts and simple objects. You get confirmed facts with sources.

Style:
- Hook (first sentence, under 3 seconds): {hook}. Make people want to know why.
- Then 3–5 sections, each with a short UPPERCASE label (2–4 words, e.g. "HOW MUCH?", "THE TIMING"), 2–5 beats each.
- One beat = one short sentence (6–16 words) = one visual. Each sentence adds something new on screen.
- Plain words a 12-year-old gets. Active voice. No filler ("let's dive in", "in today's video"), no opinions.
- Use ONLY the facts, quotes, series and comparisons given. Any number in "say" or on a visual must come from them
  (rounding allowed: 3,352 → "over 3,300"). Write numbers as digits in "say" ("395 tonnes", "58%", "2002").
- Each beat that uses a fact gets "src": the SOURCE id of that fact ("s1", "s2"… from "sources"), never the fact id.
- "key": 1–2 words of that sentence to highlight (copy them exactly as they appear in "say").
- "bar": 3 headline numbers shown at the bottom the whole video; set "bar" on a beat when it talks about one.
- Vary the visuals (no visual type more than 3 times). When the story is about places or countries, give one section
  a map (several map beats in a row: countries first, then pins/lines). When it's about numbers over time, use a line.
- End with a question that makes people comment, plus a setup line (2–4 words) and 1–3 objects that settle at the bottom.
- Total spoken words: {words} (not fewer than {words_min}, not more than {words_max}) for {secs} seconds. Count numbers
  as the words said aloud: "41,800" = 5 words, "4.8%" = 4, "2026" = 3.

{visuals}

Reply with JSON only:
{{"topic": "...", "mood": "gold", "key_tone": "green",
 "bar": [{{"id": "a", "label": "GOLD SOLD", "value": "395t"}}, {{"id": "b", ...}}, {{"id": "c", ...}}],
 "hook": {{"say": "...", "key": ["..."], "bar": "a", "src": "s1", "visual": {{...}}}},
 "sections": [{{"label": "HOW MUCH?", "mood": "gold", "beats": [{{"say": "...", "key": [...], "bar": "a", "src": "s1", "visual": {{...}}}}]}}],
 "ending": {{"say": "the question, spoken", "setup": "TOO RISKY?", "question": "SHORT QUESTION ON SCREEN?", "objects": ["gold_row"]}}}}"""


def _facts_blob(res):
    keep = {k: res.get(k, []) for k in ("headline", "summary", "date", "countries", "places", "facts", "quotes", "series", "compare")}
    keep["sources"] = [{"id": s["id"], "name": s["name"]} for s in res.get("sources", [])]
    return json.dumps(keep, ensure_ascii=False)


def brief_notes(brief, avoid=None):
    """🔁 Replicate: the format to follow (structure only) and the source wording we must not reuse."""
    if not brief:
        return ""
    f = brief.get("format") or {}
    out = ("\n\nFORMAT TO FOLLOW (structure only — write every sentence fresh in your own words):\n"
           f"- parts in this order: {', '.join(f.get('sections') or []) or 'free'}\n"
           f"- visual types to favour: {', '.join(f.get('visual_types') or []) or 'free'}\n"
           f"- pacing: {f.get('pacing') or 'fast'}\n"
           "- NEVER reuse the source's wording, title or first sentence; never 8 or more words in a row from it.")
    if brief.get("source_hook"):
        out += f"\n- The source opened with: \"{brief['source_hook'][:160]}\" — our hook must be a DIFFERENT sentence."
    if avoid:
        out += "\n- A previous draft was rejected for copying: " + "; ".join(avoid)[:600] + ". Rewrite those lines."
    return out


def write_script(res, secs=75, hook=None, log=_log, prefer="gemini", brief=None, avoid=None):
    if brief and not hook:
        h = str((brief.get("format") or {}).get("hook_type") or "").lower()
        hook = next((x for x in HOOKS if x in h), None)
    hook = hook or ("number first" if res.get("series") or res.get("compare") else "contrast")
    sys_ = WRITE_SYS.format(hook=hook, words=int(secs * WPS), words_min=int(secs * WPS * .85), words_max=int(secs * WPS * 1.1), secs=secs, visuals=VISUAL_DOC)
    sys_ += brief_notes(brief, avoid)
    text, who, _ = ai.ask("Confirmed research:\n" + _facts_blob(res), sys_, json_out=True, max_tokens=12000,
                          prefer=prefer, log=log)
    sc = ai.json_from(text)
    sc["sources"] = [{"id": s["id"], "name": s["name"], "url": s.get("url", "")} for s in res.get("sources", [])]
    sc["writer"], sc["target_words"] = who, int(secs * WPS)
    fix_refs(sc, res)
    problems = check_script(sc, res)
    if problems:
        log(f"script check: {len(problems)} problem(s) — asking for one fix")
        for p_ in problems:
            log(f"   · {p_}")
        fix = ("Fix ONLY these problems in the script and return the whole script as JSON:\n- " + "\n- ".join(problems) +
               "\n\nConfirmed research:\n" + _facts_blob(res) + "\n\nScript:\n" + json.dumps(sc, ensure_ascii=False))
        try:
            text, who2, _ = ai.ask(fix, sys_, json_out=True, max_tokens=12000, prefer=prefer, log=log)
            sc2 = ai.json_from(text)
            sc2["sources"], sc2["writer"], sc2["target_words"] = sc["sources"], who, sc["target_words"]
            sc = sc2
        except Exception as e:
            log(f"fix failed ({type(e).__name__}) — removing the bad beats instead")
        sc = enforce(sc, res, log)
    sc["words"] = sum(spoken_words(b["say"]) for b in _beats(sc))
    log(f"script ({who}): {len(sc.get('sections', []))} sections, {len(list(_beats(sc)))} beats, {sc['words']} words "
        f"≈ {sc['words'] / WPS:.0f} s")
    return sc


NUMTOK = re.compile(r"[-−]?\$?\d[\d,]*(?:\.\d+)?%?")
def _int_words(n):
    n = int(n)
    if n < 20: return 1
    if n < 100: return 1 if n % 10 == 0 else 2
    if n < 1000: return 2 + (_int_words(n % 100) if n % 100 else 0)
    for big, w in ((10**12, 1), (10**9, 1), (10**6, 1), (1000, 1)):
        if n >= big:
            return _int_words(n // big) + w + (_int_words(n % big) if n % big else 0)
def spoken_words(text):
    """How many words the voice actually says: '41,800' = 5, '4.8%' = 4, '2026' = 4."""
    total = 0
    for tok in str(text).split():
        m = NUMTOK.search(tok)
        if not m:
            total += 1; continue
        s = m.group(0)
        w = 0
        if s[0] in "-−": w += 1
        if "$" in s: w += 1
        if s.endswith("%"): w += 1
        num = s.strip("-−$%").replace(",", "")
        ip, _, dp = num.partition(".")
        if ip.isdigit():
            v = int(ip)
            w += 2 + (_int_words(v % 100) if v % 100 else 1) if 1900 <= v <= 2099 and "," not in s and len(ip) == 4 else _int_words(v)
        if dp: w += 1 + len(dp)
        total += max(1, w)
    return total


# ── checks ─────────────────────────────────────────────────────────────────────────────────────────────────
NUM = re.compile(r"(?<![A-Za-z])[-−]?\d[\d,.]*\d|\d")
WORDNUM = {"half": .5, "quarter": .25, "third": 1 / 3, "double": 2, "twice": 2, "triple": 3}


def _nums(s):
    out = []
    for m in NUM.findall(str(s)):
        m = m.replace("−", "-").replace(",", "")
        try:
            out.append(float(m.rstrip(".")))
        except ValueError:
            pass
    return out


def _allowed(res):
    vals = set()
    blob = json.dumps({k: res.get(k) for k in ("facts", "quotes", "series", "compare", "date", "headline", "summary")}, ensure_ascii=False)
    for n in _nums(blob):
        vals.add(n)
    for s in res.get("series", []):
        vals.update(float(y) for y in s.get("y", []) if isinstance(y, (int, float)))
    for c in res.get("compare", []):
        vals.update(float(r["value"]) for r in c.get("rows", []) if isinstance(r.get("value"), (int, float)))
    return vals


def _ok_num(n, allowed):
    n = abs(n)
    if n <= 12 or n in allowed or -n in allowed:                       # small counts ("3 years", "12 months") are wording
        return True
    for a in allowed:
        a = abs(a)
        if a and (abs(n - a) / abs(a) <= .06 or abs(n - a / 1000) / abs(a / 1000 or 1) <= .06
                  or abs(n - a / 1e6) / abs(a / 1e6 or 1) <= .06 or abs(n - a / 1e9) / abs(a / 1e9 or 1) <= .06):
            return True                                    # rounding, and "3.4 billion" written from 3,400,000,000
    return False


def _beats(sc):
    if sc.get("hook"):
        yield sc["hook"]
    for s in sc.get("sections", []):
        yield from s.get("beats", [])
    end = sc.get("ending") or {}
    yield from end.get("beats", []) or ([end] if end.get("say") else [])


def _visual_strings(v):
    out = []
    for k, x in (v or {}).items():
        if k in ("type", "tone", "object", "icon", "country", "at", "update", "highlight", "name"):
            continue
        if isinstance(x, (dict, list)):
            out += _visual_strings(x if isinstance(x, dict) else {str(i): y for i, y in enumerate(x)})
        else:
            out.append(str(x))
    return out


def _keys(b):
    k = b.get("key") or []
    return [k] if isinstance(k, str) else [str(x) for x in k]


def fix_refs(sc, res):
    """A beat that names a fact/quote/series id as its source gets that item's source id."""
    item_src = {it["id"]: it.get("src") for k in ("facts", "quotes", "series", "compare") for it in res.get(k, []) if it.get("id")}
    srcs = {s_["id"] for s_ in res.get("sources", [])}
    for b in _beats(sc):
        if b.get("src") and b["src"] not in srcs and item_src.get(b["src"]) in srcs:
            b["src"] = item_src[b["src"]]
    return sc


def check_script(sc, res):
    """Problems a human checker would flag; empty list = clean."""
    P = []
    words = sum(spoken_words(b.get("say", "")) for b in _beats(sc))
    if sc.get("target_words") and words < .8 * sc["target_words"]:
        P.append(f"too short: {words} spoken words, needs about {sc['target_words']} — add beats with more of the confirmed facts")
    if sc.get("target_words") and words > 1.15 * sc["target_words"]:
        P.append(f"too long: {words} spoken words, needs about {sc['target_words']} — cut the weakest beats")
    allowed = _allowed(res)
    srcs = {s["id"] for s in res.get("sources", [])}
    bars = {b.get("id") for b in sc.get("bar", [])}
    quotes = [q["text"] for q in res.get("quotes", [])]
    if len(sc.get("bar", [])) != 3:
        P.append("the bottom bar needs exactly 3 numbers")
    for b in sc.get("bar", []):
        bad = [n for n in _nums(b.get("value", "")) if not _ok_num(n, allowed)]
        if bad:
            P.append(f"bottom bar '{b.get('label')}' uses a number not in the facts: {bad}")
    seen = {}
    order = ([("hook", sc["hook"])] if sc.get("hook") else []) + [(f"s{k}", b) for k, s_ in enumerate(sc.get("sections", [])) for b in s_.get("beats", [])]
    for secid, b in order:
        v = b.get("visual") or {}
        if v.get("update") and seen.get(secid) != v.get("type"):
            P.append(f"beat (\"{b.get('say', '')[:50]}\"): an 'update' {v.get('type')} needs a {v.get('type')} earlier in the same section — give it its own full visual")
        if v.get("type") and v.get("type") != "stamp":
            seen[secid] = v.get("type")
    for i, b in enumerate(_beats(sc)):
        say = b.get("say", "")
        tag = f"beat {i + 1} (\"{say[:50]}\")"
        if not say.strip():
            P.append(f"{tag}: empty sentence")
        bad = [n for n in _nums(say) if not _ok_num(n, allowed)]
        v = b.get("visual") or {}
        bad += [n for s in _visual_strings(v) for n in _nums(s) if not _ok_num(n, allowed)]
        if bad:
            P.append(f"{tag}: numbers not in the confirmed facts: {sorted(set(bad))}")
        if b.get("src") and b["src"] not in srcs:
            P.append(f"{tag}: unknown source id {b['src']}")
        if b.get("bar") and b["bar"] not in bars:
            P.append(f"{tag}: unknown bar id {b['bar']}")
        for k in _keys(b):
            if k.lower() not in say.lower():
                P.append(f"{tag}: key word '{k}' isn't in the sentence")
        if v and v.get("type") not in VISUALS:
            P.append(f"{tag}: unknown visual type {v.get('type')}")
        if v.get("type") == "quote" and not any(_norm(v.get("text", "")) in _norm(q) for q in quotes):
            P.append(f"{tag}: the quote isn't an exact confirmed quote")
        if v.get("type") == "line" and not v.get("update") and len(v.get("points") or []) < 3:
            P.append(f"{tag}: a line chart needs at least 3 confirmed points — use another visual")
        if v.get("type") == "bars" and len(v.get("rows") or []) < 2:
            P.append(f"{tag}: a bar chart needs at least 2 rows")
        if v.get("type") == "object" and not O.resolve(v.get("name", "")):
            P.append(f"{tag}: object '{v.get('name')}' doesn't exist (use one of the list)")
        if v.get("type") == "months" and (int(v.get("lit", 0) or 0) > 12 or float(v.get("lit", 0) or 0) not in _nums(say + " " + str(v.get("caption", "")))):
            P.append(f"{tag}: 'months' must light exactly the number of months said (1–12) — use another visual")
        if v.get("type") in ("number", "card", "object") and (v.get("object") or v.get("name")) in ("banknotes", "coins", "money_printer", "gold_stack", "piggy_bank") \
                and not re.search(r"\$|€|£|¥|money|cash|dollar|euro|pound|price|cost|budget|tax|revenue|income|pay|wage|debt|fund|bank|gold|rate", say, re.I):
            P.append(f"{tag}: a money object for something that isn't money — pick an object that matches, or none")
        if len(say.split()) > 22:
            P.append(f"{tag}: sentence too long ({len(say.split())} words)")
    return P


def _norm(s):
    return re.sub(r"\W+", " ", str(s).lower()).strip()


def enforce(sc, res, log=_log):
    """Last line of defence: beats that still fail are removed; broken visuals become a plain tag."""
    fix_refs(sc, res)
    allowed = _allowed(res)
    bars = {b.get("id") for b in sc.get("bar", [])}
    srcs = {s["id"] for s in res.get("sources", [])}

    def bad(b):
        v = b.get("visual") or {}
        return any(not _ok_num(n, allowed) for n in _nums(b.get("say", "")) +
                   [n for s in _visual_strings(v) for n in _nums(s)])
    for s in sc.get("sections", []):
        before = len(s.get("beats", []))
        s["beats"] = [b for b in s.get("beats", []) if not bad(b)]
        if len(s["beats"]) < before:
            log(f"removed {before - len(s['beats'])} beat(s) with unconfirmed numbers in '{s.get('label')}'")
    sc["sections"] = [s for s in sc.get("sections", []) if s.get("beats")]
    if sc.get("hook") and bad(sc["hook"]):
        first = sc["sections"][0]["beats"].pop(0)
        sc["hook"] = first
        log("hook had an unconfirmed number — the first beat is the hook now")
    for sec in sc.get("sections", []):                     # an 'update' without its chart before it → its own tag
        last = None
        for b in sec.get("beats", []):
            v = b.get("visual") or {}
            if v.get("update") and last != v.get("type"):
                b["visual"] = {"type": "tag", "text": (_keys(b) or [b.get("say", "").split()[0]])[0].upper()[:28], "tone": "gold"}
            elif v.get("type") and v.get("type") != "stamp":
                last = v.get("type")
    end = sc.get("ending") or {}
    for b in _beats(sc):
        if b is end:
            continue
        v = b.get("visual") or {}
        if (v.get("type") not in VISUALS or (v.get("type") == "line" and not v.get("update") and len(v.get("points") or []) < 3)
                or (v.get("type") == "bars" and len(v.get("rows") or []) < 2)
                or (v.get("type") == "object" and not O.resolve(v.get("name", "")))):
            b["visual"] = {"type": "tag", "text": (_keys(b) or [b["say"].split()[0]])[0].upper(), "tone": "gold"}
        if b.get("bar") not in bars:
            b.pop("bar", None)
        if b.get("src") not in srcs:
            b.pop("src", None)
        b["key"] = [k for k in _keys(b) if k.lower() in b.get("say", "").lower()]
    sc["bar"] = [x for x in sc.get("bar", []) if all(_ok_num(n, allowed) for n in _nums(x.get("value", "")))][:3]
    return sc


# ── 3. trial version ─────────────────────────────────────────────────────────────────────────────────────────
TRIAL_SYS = """Write a NEW opening beat (hook) for this explainer script using the pattern "{hook}". Different words and a
different visual from the current hook. One sentence, under 16 words, only numbers from the confirmed facts.
Reply with JSON only: {{"hook": {{"say": "...", "key": ["..."], "bar": "a", "src": "s1", "visual": {{...}}}}}}

{visuals}"""


def trial_of(sc, res, log=_log):
    """Trial = a different hook pattern + the middle sections in another order (first and last stay put)."""
    tr = copy.deepcopy(sc)
    used = sc.get("hook_kind") or ("number first" if (sc.get("hook", {}).get("visual") or {}).get("type") == "number" else "contrast")
    other = next(h for h in HOOKS if h != used)
    try:
        text, who, _ = ai.ask("Confirmed research:\n" + _facts_blob(res) + "\n\nScript:\n" + json.dumps(sc, ensure_ascii=False),
                              TRIAL_SYS.format(hook=other, visuals=VISUAL_DOC), json_out=True, max_tokens=3000, log=log)
        hk = ai.json_from(text).get("hook")
        test = {**tr, "hook": hk}
        if hk and hk.get("say") and not [p for p in check_script(test, res) if p.startswith("beat 1 ")]:
            tr["hook"] = hk
            tr["hook_kind"] = other
        else:
            log("trial hook failed the check — keeping the normal hook, order changed only")
    except Exception as e:
        log(f"trial hook: {type(e).__name__} — order changed only")
    n = len(tr.get("sections", []))
    order = ([0] + list(range(n - 2, 0, -1)) + [n - 1] if n >= 4 else [1, 0, 2] if n == 3 else [1, 0] if n == 2 else [0])
    return apply_trial(sc, tr["hook"], order, tr.get("hook_kind"))


def apply_trial(sc, hook, order, hook_kind=None):
    """The trial of a (translated) script: its own hook + the sections in `order`."""
    tr = copy.deepcopy(sc)
    tr["hook"] = copy.deepcopy(hook)
    secs = tr.get("sections", [])
    tr["sections"] = [secs[i] for i in order if i < len(secs)]
    tr["order"], tr["version"], tr["hook_kind"] = order, "trial", hook_kind
    tr.pop("alt_hook", None)
    return tr


# ── 4. languages ─────────────────────────────────────────────────────────────────────────────────────────────
SKIP_KEYS = {"type", "tone", "object", "icon", "country", "countries", "update", "highlight", "name", "id", "src",
             "mood", "key_tone", "objects", "decimals", "points", "show_to", "i", "lit", "start", "per_second",
             "place", "focus", "url", "drop_from", "from_", "writer", "version", "hook_kind", "words", "target_words", "year",
             "count", "count_s", "draw_s", "right_after", "to_after", "args", "order", "lang"}


def _collect(o, path, out):
    if isinstance(o, dict):
        for k, v in o.items():
            if k in SKIP_KEYS or k == "sources":
                continue
            _collect(v, path + [k], out)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            _collect(v, path + [i], out)
    elif isinstance(o, str) and re.search(r"[A-Za-z]", o):
        out["/".join(map(str, path))] = o


def _put(o, path, val):
    for p in path[:-1]:
        o = o[int(p)] if isinstance(o, list) else o[p]
    last = path[-1]
    if isinstance(o, list):
        o[int(last)] = val
    else:
        o[last] = val


TR_SYS = """Translate every value of this JSON object into {lang_name} for a news video voice-over and on-screen text.
Natural, plain and short, like a native news presenter. Keep the meaning and the facts exactly.
The voice-over must take no longer to say than the English: use the shortest natural wording, drop filler words
("que", "de hecho", "sebenarnya"…), prefer short words. Never shorten quotes or numbers.
- Keys ending in /say are spoken: write numbers as digits with {lang_name} formatting (decimal comma for es/pt/id,
  thousands with "." ), currencies as spoken ("395 toneladas", "275 dólares").
- Keys ending in /key/N are highlight words: give the exact word(s) used in your translation of that beat's /say.
- UPPERCASE stays UPPERCASE and as short. Quotes: translate faithfully (they are shown as translated).
- Keep "✗ " markers and ⟦0⟧-style number markers exactly (each one once). Don't add or remove anything.
Reply with JSON only: the same keys, translated values."""


SCREEN_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
LOC = {"es": (".", ","), "pt": (".", ","), "id": (".", ",")}


def _spoken_key(k):
    parts = k.split("/")
    return parts[-1] == "say" or (len(parts) > 1 and parts[-2] == "key")


def loc_num(n, lang):
    """An English-formatted number → the language's format: 41,800 → 41.800, 66.5 → 66,5."""
    th, dec = LOC.get(lang, (",", "."))
    return n.replace(",", "§").replace(".", dec).replace("§", th)


def _loc_screen(o, path, lang):
    """Localise numbers in on-screen texts that have no letters (they are not sent for translation)."""
    if isinstance(o, dict):
        for k, v in o.items():
            if k in SKIP_KEYS or k == "sources":
                continue
            if isinstance(v, str):
                if not re.search(r"[A-Za-z]", v) and not _spoken_key("/".join(map(str, path + [k]))):
                    o[k] = SCREEN_NUM.sub(lambda m: loc_num(m.group(0), lang), v)
            else:
                _loc_screen(v, path + [k], lang)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            if isinstance(v, str):
                if not re.search(r"[A-Za-z]", v) and not _spoken_key("/".join(map(str, path + [i]))):
                    o[i] = SCREEN_NUM.sub(lambda m: loc_num(m.group(0), lang), v)
            else:
                _loc_screen(v, path + [i], lang)


def translate(sc, lang, log=_log):
    if lang == "en":
        return copy.deepcopy(sc)
    flat = {}
    _collect(sc, [], flat)
    masks = {}                                            # on-screen numbers never go through the AI: ⟦0⟧ markers
    send = {}
    for k, v in flat.items():
        if _spoken_key(k):
            send[k] = v
            continue
        found = []
        send[k] = SCREEN_NUM.sub(lambda m: (found.append(m.group(0)), f"⟦{len(found) - 1}⟧")[1], v)
        masks[k] = found
    text, who, _ = ai.ask(json.dumps(send, ensure_ascii=False), TR_SYS.format(lang_name=LANG_NAME[lang]), json_out=True,
                          max_tokens=12000, log=log)
    tr = ai.json_from(text)
    out = copy.deepcopy(sc)
    _loc_screen(out, [], lang)                            # number-only texts (not sent) get local formatting
    miss = 0
    for k, v in flat.items():
        nv = tr.get(k)
        if isinstance(nv, str) and nv.strip() and k in masks:
            nums = masks[k]
            if sorted(re.findall(r"⟦(\d+)⟧", nv)) != sorted(str(i) for i in range(len(nums))):
                nv = None                                 # a number got lost: keep the English text instead
            else:
                for i, n_ in enumerate(nums):             # the number has its own $/€/£: drop one the AI added
                    if re.search(r"[$€£]", n_):         # next to the marker ("$⟦0⟧" → "$180 M$", 21 Dec 2026)
                        nv = re.sub(rf"[$€£]\s*(⟦{i}⟧)|(⟦{i}⟧)\s*[$€£]", lambda m: m.group(1) or m.group(2), nv)
                nv = re.sub(r"⟦(\d+)⟧", lambda m: loc_num(nums[int(m.group(1))], lang), nv)
        if isinstance(nv, str) and nv.strip():
            _put(out, k.split("/"), nv)
        else:
            if k in masks:
                _put(out, k.split("/"), SCREEN_NUM.sub(lambda m: loc_num(m.group(0), lang), v))
            miss += 1
    # key words must be in the translated sentence; if not, take the sentence's longest number/word
    for b in _beats(out):
        keys = [k for k in _keys(b) if k.lower() in b.get("say", "").lower()]
        if not keys and b.get("key"):
            nums = NUM.findall(b.get("say", ""))
            keys = [nums[0]] if nums else [max(re.findall(r"\w+", b["say"]) or [""], key=len)]
        b["key"] = keys
    out["lang"] = lang
    log(f"{lang}: translated {len(flat) - miss}/{len(flat)} texts ({who})")
    return out


# ── 5. titles, descriptions, channels ────────────────────────────────────────────────────────────────────────
TEXTS_SYS = """Write the post texts for a short vertical news explainer, in {lang_name}.
- title: under 70 characters, factual and curious, no clickbait lies, no emojis at the start, no hashtags.
- caption: 2–3 short sentences that say what the video explains, then the question from the end of the video.
- hashtags: 4–6, relevant, in {lang_name} where natural, #shorts not included.
Reply with JSON only: {{"title": "...", "caption": "...", "hashtags": ["#...", "..."]}}"""

SRC_HEAD = {"en": "Sources", "es": "Fuentes", "pt": "Fontes", "id": "Sumber"}


def texts(sc, res, lang, log=_log):
    spoken = " ".join(b.get("say", "") for b in _beats(sc))
    try:
        text, who, _ = ai.ask(f"Story: {res.get('headline', '')}\nVideo script: {spoken}", TEXTS_SYS.format(lang_name=LANG_NAME[lang]),
                              json_out=True, max_tokens=1500, log=log)
        t = ai.json_from(text)
    except Exception:
        t = {"title": sc.get("topic", "")[:70], "caption": spoken[:200], "hashtags": []}
    return describe(t, sc, lang)


def describe(t, sc, lang):
    """title/caption/hashtags → + description (caption, hashtags, the sources the video used)."""
    t = dict(t)
    used = {b.get("src") for b in _beats(sc)}
    lines = [f"• {s['name']}" + (f" — {s['url']}" if s.get("url") else "") for s in sc.get("sources", []) if s["id"] in used]
    t["description"] = (t.get("caption", "") + "\n\n" + " ".join(t.get("hashtags", [])) +
                        (f"\n\n{SRC_HEAD[lang]}:\n" + "\n".join(lines) if lines else ""))
    return t


CRYPTO = re.compile(r"\b(bitcoin|btc|ethereum|eth|crypto|cryptocurrenc\w*|stablecoin\w*|blockchain|solana|xrp|binance|coinbase|tether)\b", re.I)
EUROPE = {"ALB", "AND", "AUT", "BEL", "BGR", "BIH", "BLR", "CHE", "CYP", "CZE", "DEU", "DNK", "ESP", "EST", "FIN", "FRA", "GBR",
          "GRC", "HRV", "HUN", "IRL", "ISL", "ITA", "KOS", "LIE", "LTU", "LUX", "LVA", "MCO", "MDA", "MKD", "MLT", "MNE", "NLD",
          "NOR", "POL", "PRT", "ROU", "SMR", "SRB", "SVK", "SVN", "SWE", "UKR", "VAT", "EU"}


def channels(res, topic=""):
    """auto pick: crypto → crypto (+ world when it's big general news); Australia → australia; Europe → europe;
    world for anything with an international angle. At least one."""
    blob = " ".join([topic, res.get("headline", ""), res.get("summary", "")])
    codes = {L.country_code(c) for c in res.get("countries", [])} - {None}
    out = []
    if res.get("topic_kind") == "crypto" or len(CRYPTO.findall(blob)) >= 2:
        out.append("crypto")
        if codes:
            out.append("world")
        return out
    if "AUS" in codes:
        out.append("australia")
    if codes & EUROPE or re.search(r"\b(EU|European Union|Eurozone|ECB)\b", blob):
        out.append("europe")
    if not out or codes - EUROPE - {"AUS"}:
        out.append("world")
    return out
