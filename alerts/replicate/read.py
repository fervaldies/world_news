"""read.py — what we may read about a reel, free and allowed, and the Gemini "brief" (🔁 Replicate, 21 Dec 2026).

Never scrapes Instagram's website and never downloads any video, audio or image of the source.
  Instagram: Meta oEmbed needs an app review we don't have (tested 21 Dec: "(#10) … must be reviewed"), so: the
             username comes from an "@account" typed with the link, or from the watched accounts' recent posts
             (business discovery: caption, likes, comments, date, type — business/creator accounts only).
  YouTube:   the public oEmbed (title, channel), and Gemini watches the URL itself (spoken content + structure).
  TikTok:    the public oEmbed (caption, author).
Gemini (free tier) only; no Claude anywhere in Replicate. Nothing read here is ever printed to the public log.
"""
import base64
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request

GRAPH = "https://graph.facebook.com/v21.0"
THIN_WORDS = 12                          # a caption shorter than this (without hashtags) can't tell the story


def _get(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (newsdesk replicate)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def ig_account(username, tok, ig, n=30, fields="caption,permalink,like_count,comments_count,timestamp,media_product_type"):
    """The account's newest posts via business discovery, or None (not a business/creator account, or no access)."""
    f = f"business_discovery.username({username}){{followers_count,media.limit({n}){{{fields}}}}}"
    d = None
    for attempt in range(2):                      # one retry on a network blip (not on Instagram's "no")
        try:
            d = _get(f"{GRAPH}/{ig}?" + urllib.parse.urlencode({"fields": f, "access_token": tok}), timeout=20).get("business_discovery") or {}
            break
        except urllib.error.HTTPError as e:
            try:
                msg = e.read().decode("utf-8", "ignore")
            except Exception:
                msg = ""
            if '"code":4,' in msg.replace(" ", "") or '"code":32,' in msg.replace(" ", "") or "request limit" in msg:
                raise RateLimited("Instagram's hourly request limit is reached")
            return None
        except Exception:
            import time
            time.sleep(3)
    if d is None:
        return None
    return {"followers": d.get("followers_count"), "media": (d.get("media") or {}).get("data") or []}


def instagram(media_id, username=None, watch=(), tok=None, ig=None, cache=None):
    """Find the post among @username's (or the watched accounts') newest posts by its link code."""
    tok, ig = tok or os.environ.get("INSTAGRAM_TOKEN", ""), ig or _ig_id()
    if not (tok and ig):
        return {"found": False, "why": "no Instagram login here"}
    tried = []
    for u in ([username] if username else []) + [w for w in watch if w != username]:
        try:
            acc = (cache or {}).get(u) or ig_account(u, tok, ig)
        except RateLimited:
            return {"found": False, "why": "Instagram's hourly limit is reached — try again in an hour"}
        tried.append(u)
        for m in (acc or {}).get("media", []):
            if f"/{media_id}/" in (m.get("permalink") or "") + "/":
                return {"found": True, "account": u, "caption": m.get("caption") or "", "likes": m.get("like_count"),
                        "comments": m.get("comments_count"), "date": m.get("timestamp"),
                        "type": m.get("media_product_type"), "followers": (acc or {}).get("followers")}
        if len(tried) >= 12:                       # keep within the Graph API limits
            break
    return {"found": False, "why": "not among the newest posts of " + (f"@{username}" if username else "the watched accounts")}


def _ig_id():
    return next((os.environ.get(k) for k in ("IG_WORLD_EN", "IG_AUSTRALIA_EN", "IG_EUROPE_EN", "WORLD_INSTAGRAM_EN_USER_ID")
                 if os.environ.get(k)), "")


def youtube(url):
    try:
        d = _get("https://www.youtube.com/oembed?" + urllib.parse.urlencode({"url": url, "format": "json"}))
        return {"found": True, "title": d.get("title", ""), "account": d.get("author_name", ""), "caption": d.get("title", "")}
    except Exception as e:
        return {"found": False, "why": f"YouTube oEmbed: {type(e).__name__}"}


def tiktok(url):
    try:
        d = _get("https://www.tiktok.com/oembed?" + urllib.parse.urlencode({"url": url}))
        if not d.get("title") and not d.get("author_unique_id"):
            return {"found": False, "why": "TikTok shows nothing for this link (removed or private)"}
        return {"found": True, "caption": d.get("title", ""), "account": d.get("author_unique_id") or d.get("author_name", "")}
    except Exception as e:
        return {"found": False, "why": f"TikTok oEmbed: {type(e).__name__}"}


def read(platform, url, media_id, username=None, watch=(), cache=None):
    if platform == "instagram":
        r = instagram(media_id, username, watch, cache=cache)
    elif platform in ("youtube", "youtube_long"):
        r = youtube(url)
    else:
        r = tiktok(url)
    r["platform"] = platform
    return r


def is_thin(src, note=""):
    cap = re.sub(r"#\w+|@\w+|https?://\S+", " ", (src.get("caption") or "") + " " + (note or ""))
    return len(re.findall(r"\w+", cap)) < THIN_WORDS and src.get("platform") not in ("youtube", "youtube_long")


# ── the brief (Gemini, free tier) ─────────────────────────────────────────────────────────────────────────────
BRIEF_SYS = """You plan OUR OWN short vertical video on the same topic and in the same FORMAT as a reel someone liked.
You never copy: not its wording, title, hook sentence, music, footage or images. Read what we know about the reel
(caption, title, and/or the video itself or a screenshot) and describe it. Reply with JSON only:
{"topic": "the story in plain words (under 12 words)",
 "query": "3–5 plain key words a news search engine would match (e.g. 'box office record weekend')",
 "claims": ["each fact or number the reel states, as a claim to re-check (max 8)"],
 "format": {"hook_type": "number first | question first | contrast | same-day surprise | shock reveal | what if",
            "sections": ["the order of the parts, e.g. 'the event', 'the numbers', 'why it matters', 'question'"],
            "visual_types": ["e.g. map, big number, chart, 3D object, timeline, text cards"],
            "length_s": 60, "pacing": "fast | medium | slow"},
 "kind": "news | whatif",
 "channels": ["world | australia | europe | crypto (news) — or whatif"],
 "langs": ["en", "es"],
 "risk": {"celebrity": false, "unverified": false, "copyright_heavy": false, "graphic": false,
          "note": "one short line, or empty"},
 "source_hook": "the reel's first sentence/line as far as you can tell, or empty",
 "summary": ["3 short lines: what it's about · how it's built · what we'd do differently"]}
kind = whatif for hypothetical / animated science "what would happen if" stories; news for real current events.
celebrity = a living famous person is central. Never invent facts; claims are what the reel says, not the truth."""


def brief(src, url, note="", screenshot=None, log=print):
    """Gemini writes the brief. screenshot = (bytes, mime). Raises GeminiLimit if Gemini can't answer."""
    import quick.ai as ai
    parts = []
    if src.get("platform") == "youtube":
        parts.append({"file_data": {"file_uri": url}})
    if screenshot:
        parts.append({"inline_data": {"mime_type": screenshot[1], "data": base64.b64encode(screenshot[0]).decode()}})
    known = {k: src.get(k) for k in ("platform", "account", "title", "caption", "likes", "comments", "date", "type") if src.get(k)}
    prompt = ("What we know about the reel:\n" + json.dumps(known, ensure_ascii=False)
              + (f"\nThe editor says it's about: {note}" if note else "")
              + ("\nThe video itself is attached (watch it: spoken content, structure, visuals)." if src.get("platform") == "youtube" else "")
              + ("\nA screenshot of it is attached." if screenshot else ""))
    try:
        text, _ = ai.gemini(prompt, BRIEF_SYS, json_out=True, max_tokens=3000, parts=parts)
        b = ai.json_from(text)
    except Exception as e:
        if parts and src.get("platform") == "youtube":          # the video couldn't be watched: from the title only
            try:
                text, _ = ai.gemini(prompt.replace("The video itself is attached", "(video not available)"), BRIEF_SYS,
                                    json_out=True, max_tokens=3000, parts=[p for p in parts if "file_data" not in p])
                b = ai.json_from(text)
                b["watched"] = False
            except Exception as e2:
                raise GeminiLimit(str(e2)[:120])
        else:
            raise GeminiLimit(str(e)[:120])
    b.setdefault("watched", src.get("platform") == "youtube")
    b["kind"] = "whatif" if str(b.get("kind", "")).lower().startswith("what") else "news"
    f = b.setdefault("format", {})
    try:
        f["length_s"] = max(30, min(180, int(f.get("length_s") or 75)))
    except (TypeError, ValueError):
        f["length_s"] = 75
    chs = [c for c in (b.get("channels") or []) if c in ("world", "australia", "europe", "crypto")]
    b["channels"] = chs or (["whatif"] if b["kind"] == "whatif" else ["world"])
    b["langs"] = [l for l in (b.get("langs") or ["en", "es"]) if l in ("en", "es", "pt", "id")] or ["en", "es"]
    return b


# ── 🎬 Long (21 Dec 2026): a long YouTube video → the brief for OUR OWN long story (Story Simulator, laptop) ──
LONG_MIN_S, LONG_MAX_S = 240, 900             # our story: 4–15 min (about the source's length, capped at 15 min)
LONG_FPS = 0.2                                # Gemini looks at 1 frame every 5 s: a 20-min video ≈ 100k tokens (free tier)

LONG_BRIEF_SYS = """You plan OUR OWN long video (an animated What If / science / history explainer, 16:9 + 9:16)
on the same topic and in the same FORMAT as a long YouTube video someone liked. You never copy: not its wording, title,
hook sentence, script, jokes, characters, music, footage or images. Watch the video and describe it. JSON only:
{"topic": "the question or story in plain words (under 14 words)",
 "query": "3–6 plain key words to research it",
 "claims": ["each fact or number the video states, as a claim to re-check (max 15)"],
 "format": {"hook_type": "question first | shock reveal | number first | what if | contrast | story first",
            "chapters": [{"t": "0:00", "what": "what this part does, in our words (no quotes)"}],
            "structure": "one line: how it escalates (e.g. 'year by year, each step bigger, then the far future')",
            "visual_types": ["e.g. animated characters, maps, charts, big numbers, timeline, 3D scenes"],
            "narration": "one line: tone and voice (e.g. 'calm, curious, one narrator, dry jokes')",
            "length_s": 600, "pacing": "fast | medium | slow"},
 "length_s": 600,
 "langs": ["en", "es"],
 "risk": {"celebrity": false, "unverified": false, "copyright_heavy": false, "graphic": false,
          "note": "one short line, or empty"},
 "source_hook": "the video's first spoken sentence as far as you can tell, or empty",
 "summary": ["3 short lines: what it's about · how it's built · what we'd do differently"]}
length_s = the source video's real length in seconds. claims are what the video says, not the truth."""


def long_brief(src, url, note="", log=print):
    """Gemini (free tier) watches the long video and writes the brief. Raises GeminiLimit if it can't."""
    import quick.ai as ai
    known = {k: src.get(k) for k in ("account", "title") if src.get(k)}
    prompt = ("What we know about the video:\n" + json.dumps(known, ensure_ascii=False)
              + (f"\nThe editor says: {note}" if note else "")
              + "\nThe video itself is attached (watch it: spoken content, chapters, visuals, length).")
    vid = {"file_data": {"file_uri": url}, "video_metadata": {"fps": LONG_FPS}}
    b, last = None, None
    old = ai.GEMINI_TIMEOUT, ai.GEMINI_BUDGET
    ai.GEMINI_TIMEOUT, ai.GEMINI_BUDGET = max(old[0], 300), max(old[1], 420)     # watching 20 min takes a while
    try:
        for parts in ([vid], []):                               # the video, then the title only
            try:
                text, _ = ai.gemini(prompt if parts else prompt.replace("The video itself is attached", "(video not available)"),
                                    LONG_BRIEF_SYS, json_out=True, max_tokens=6000, parts=parts)
                b = ai.json_from(text)
                b["watched"] = bool(parts)
                break
            except Exception as e:
                last = e
    finally:
        ai.GEMINI_TIMEOUT, ai.GEMINI_BUDGET = old
    if b is None:
        raise GeminiLimit(str(last)[:120])
    f = b.setdefault("format", {})
    try:
        src_len = int(b.get("length_s") or f.get("length_s") or 0)
    except (TypeError, ValueError):
        src_len = 0
    b["source_length_s"] = src_len or None
    f["length_s"] = max(LONG_MIN_S, min(LONG_MAX_S, src_len or 600))
    b["kind"], b["channels"] = "long", ["whatif"]
    b["langs"] = [l for l in (b.get("langs") or ["en", "es"]) if l in ("en", "es")] or ["en", "es"]
    return b


class GeminiLimit(RuntimeError):
    pass


class RateLimited(RuntimeError):
    """Meta's app request limit (#4 / #32): stop calling Instagram for now (it's shared with the posting)."""
