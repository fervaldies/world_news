"""special_photos.py — a photo and a category for each story of a special edition (12 Dec 2026).

Special editions are only headlines, so the new looks had nothing to show (a placeholder icon, or just words).
Here, before the reels are made:
  1. one small AI call (Gemini, then Claude) reads the English headlines and gives, per story, a 2–4 word photo
     search phrase (a place, building, object or symbol — never a person), the category and the people named;
  2. the same open-licence search the daily news uses (Wikimedia Commons, then Openverse; clear matches only,
     no portraits, none of the people named) finds one photo per story;
  3. the result goes into the special's YAML as `stories: [{cat, photo: {url, credit, page, query}}]`, which the
     reels' looks read. A story with no clear photo gets {cat} only (the look then shows a map or a backdrop).
Never fatal: any error → the special is made exactly as before.
"""
import json
import re
import time
import urllib.parse
import urllib.request

UA = "NewsReels/1.0 (automated news videos)"
CATS = ("POLITICS", "ECONOMY", "BUSINESS", "TECH", "CLIMATE", "ENERGY", "HEALTH", "JUSTICE", "TRANSPORT", "WEATHER",
        "SPORT", "SCIENCE", "SOCIETY", "CONFLICT", "WORLD")
LICENCE = re.compile(r"^(cc0|cc[ -]by(-sa)?[ -]?\d|public domain|pd\b|pdm)", re.I)
SKIP = re.compile(r"\b(portrait|selfie|headshot|mugshot|people|person|man|woman|men|women|girl|boy|child|children|"
                  r"crowd|protest|funeral|victim|logo|poster|screenshot|diagram|chart|map|graph|signature|"
                  r"meeting|conference|speech|rally|wedding|official|minister|president|senator|mp)\b", re.I)
STOP = set("the and for with from into over under near about after before this that its his her their of in on at "
           "to by a an new old".split())

PROMPT = """These are the headlines of one special edition about "{topic}":
{lines}

For EACH headline give:
- "photo": a 2-4 word English search phrase for a real photo that fits it: a place, building, object, vehicle or
  symbol (e.g. "Woolworths supermarket", "Australia Post van", "server room", "Parliament House Canberra").
  NEVER a person or a face. Prefer something specific to the story (a company's store, a landmark) over generic words,
  and add the country or city when the thing is generic (e.g. "Sydney bank branch", not "bank building").
- "alt": a second, more generic phrase in case the first finds nothing (e.g. "supermarket aisle").
- "cat": one of {cats}.
- "people": the names of people in the headline (can be empty).
Reply with JSON only: {{"stories": [{{"photo": "...", "alt": "...", "cat": "...", "people": []}}, ...]}} — exactly
{n} items, same order."""


def _json(url, data=None, headers=None, timeout=25):
    req = urllib.request.Request(url, data=json.dumps(data).encode() if data is not None else None,
                                 headers={"User-Agent": UA, **({"Content-Type": "application/json"} if data else {}),
                                          **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _plain(s):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", str(s or ""))).strip()


def _clear_match(query, text, avoid):
    t = " " + re.sub(r"[_\-.,()/]+", " ", str(text).lower()) + " "
    if any(len(n) >= 3 and n.lower() in t for p in avoid for n in [p] + p.split()[-1:]):
        return False
    if SKIP.search(t):
        return False
    words = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) >= 3 and w not in STOP]
    if not words:
        return False
    hit = sum(1 for w in words if re.search(rf"\b{re.escape(w[:max(4, len(w) - 1)])}", t))
    return hit >= len(words)                         # every key word (a "Canberra bridge" is not Parliament House)


def commons(query, avoid):
    url = ("https://commons.wikimedia.org/w/api.php?action=query&format=json&generator=search&gsrnamespace=6"
           f"&gsrlimit=20&gsrsearch={urllib.parse.quote('filetype:bitmap ' + query)}"
           "&prop=imageinfo&iiprop=url|extmetadata|size|mime&iiurlwidth=1280")
    pages = sorted(((_json(url).get("query") or {}).get("pages") or {}).values(), key=lambda x: x.get("index", 99))
    for strict in (True, False):                     # first the file names that say it, then descriptions too
        for pg in pages:
            hit = _commons_one(pg, query, avoid, strict)
            if hit:
                return hit
    return None


def _commons_one(pg, query, avoid, strict):
    if True:
        ii = (pg.get("imageinfo") or [{}])[0]
        meta = ii.get("extmetadata") or {}
        lic = _plain((meta.get("LicenseShortName") or {}).get("value"))
        if ii.get("mime") not in ("image/jpeg", "image/png") or (ii.get("width") or 0) < 1000 or not LICENCE.match(lic):
            return None
        title = _plain(pg.get("title", "")).replace("File:", "")
        desc = _plain((meta.get("ImageDescription") or {}).get("value"))[:300]
        if not _clear_match(query, title if strict else f"{title} {desc}", avoid) or \
                not _clear_match(query, f"{title} {desc}", avoid):
            return None
        artist = _plain((meta.get("Artist") or {}).get("value")) or "Unknown author"
        return {"url": ii.get("thumburl") or ii.get("url"), "credit": f"{artist[:50]} · {lic} · Wikimedia Commons",
                "page": ii.get("descriptionurl"), "query": query}


def openverse(query, avoid):
    url = (f"https://api.openverse.org/v1/images/?q={urllib.parse.quote(query)}&license=cc0,pdm,by,by-sa"
           "&page_size=20&mature=false&extension=jpg,png")
    for r in _json(url).get("results") or []:
        if (r.get("width") or 0) and r["width"] < 1000:
            continue
        if not _clear_match(query, f"{r.get('title') or ''} {' '.join(t.get('name', '') for t in r.get('tags') or [])}", avoid):
            continue
        lic = {"cc0": "CC0", "pdm": "Public domain"}.get(r.get("license"),
                                                          f"CC {str(r.get('license', '')).upper()} {r.get('license_version', '')}".strip())
        src = str(r.get("source") or "").replace("_", " ").title()
        return {"url": r.get("url"), "credit": f"{(r.get('creator') or 'Unknown author')[:50]} · {lic} · {src}",
                "page": r.get("foreign_landing_url"), "query": query}
    return None


def _ask_ai(vault, cfg, topic, titles):
    prompt = PROMPT.format(topic=topic or "the news", lines="\n".join(f"{i + 1}. {t}" for i, t in enumerate(titles)),
                           cats=", ".join(CATS), n=len(titles))

    def check(d):
        st = d.get("stories")
        if not isinstance(st, list) or len(st) != len(titles):
            raise ValueError("wrong number of stories")
        return st
    errors = []
    gkey = vault.get("GEMINI_API_KEY")
    if gkey:
        model = (cfg or {}).get("ai_model_gemini", "gemini-3.5-flash-lite")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={urllib.parse.quote(gkey)}"
        for _ in range(2):
            try:
                d = _json(url, {"contents": [{"parts": [{"text": prompt}]}],
                                "generationConfig": {"maxOutputTokens": 1200, "responseMimeType": "application/json"}},
                          timeout=60)
                text = "".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"])
                return check(json.loads(text[text.find("{"):text.rfind("}") + 1]))
            except Exception as e:
                errors.append(f"Gemini: {str(e)[:80]}")
    if vault.get("ANTHROPIC_API_KEY"):
        try:
            from .services import claude
            text = claude(vault, "Reply with JSON only.", prompt, (cfg or {}).get("ai_model", "claude-haiku-5-5"), 1200)
            text = text if isinstance(text, str) else (text[0] if text else "")
            return check(json.loads(text[text.find("{"):text.rfind("}") + 1]))
        except Exception as e:
            errors.append(f"Claude: {str(e)[:80]}")
    raise ValueError(" | ".join(errors) or "no AI key")


def _fallback_phrases(title):
    """No AI: the capitalised words (not the first) as the phrase, the longest word as the alternative."""
    words = re.findall(r"[A-Za-z][A-Za-z'-]+", title)
    caps = [w for w in words[1:] if w[0].isupper()]
    long_ = sorted((w for w in words if len(w) > 5 and w.lower() not in STOP), key=len, reverse=True)
    return {"photo": " ".join(caps[:3]) or (long_[0] if long_ else ""), "alt": long_[0] if long_ else "",
            "cat": "WORLD", "people": []}


def find(vault, cfg, data, log=print):
    """→ the `stories` list for the special's YAML (one dict per English headline), or None."""
    titles = [str(t) for t in (data.get("news_en") or [])][:5]
    if not titles:
        return None
    lines = [l.strip() for l in str(data.get("title_en", "")).split("\n") if l.strip()]
    topic = lines[2] if len(lines) >= 4 else (lines[-2] if len(lines) >= 2 else "")
    try:
        ideas = _ask_ai(vault, cfg, topic, titles)
    except Exception as e:
        log(f"⚠️ Photo ideas: AI not usable ({str(e)[:120]}) — simple keywords instead")
        ideas = [_fallback_phrases(t) for t in titles]
    out, used, notes = [], set(), []
    for i, idea in enumerate(ideas):
        idea = idea if isinstance(idea, dict) else {}
        cat = str(idea.get("cat") or "WORLD").upper()
        avoid = [str(p) for p in (idea.get("people") or []) if str(p).strip()]
        found = None
        for q in (idea.get("photo"), idea.get("alt"), topic):
            q = re.sub(r"[^\w\s'-]", " ", str(q or "")).strip()[:60]
            if not q:
                continue
            for fn in (commons, openverse):
                try:
                    f = fn(q, avoid)
                except Exception as e:
                    notes.append(f"story {i + 1}: {fn.__name__} didn't answer ({str(e)[:40]})")
                    f = None
                if f and f["url"] not in used:
                    found = f
                    break
                time.sleep(0.3)
            if found:
                break
        if found:
            used.add(found["url"])
        out.append({"cat": cat if cat in CATS else "WORLD", **({"photo": found} if found else {})})
        notes.append(f"✅ {i + 1}: {found['query']}" if found else f"✖ {i + 1}: no clear photo")
    log("🖼️ Special photos: " + " · ".join(notes))
    return out
