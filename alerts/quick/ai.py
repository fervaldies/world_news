"""ai.py — the writers: Gemini first (free), Claude as fallback, like the bot's other flows (plain HTTP, stdlib only).

ask(prompt, system, search, prefer) → (text, who, sources, usage)
    sources: [{"name", "url"}] the engine actually used (Gemini grounding / Claude web-search citations)
    usage: tokens and web searches, for the cost line
gnews(q) → the newest articles from GNews (the source list the news bots already use).
Keys come from the environment (GitHub secrets on GitHub, ~/.config/newsdesk/secrets.env on the laptop). Nothing is printed.
"""
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import claude_pro                                         # noqa: E402  Claude Code on Fer's Pro plan: no money, so no budget

GEMINI_MODEL = os.environ.get("QUICK_GEMINI_MODEL") or "gemini-3.8-flash"
GEMINI_FALLBACK = os.environ.get("ALERT_GEMINI_MODEL") or "gemini-3.5-flash-lite"
GEMINI_TIMEOUT = int(os.environ.get("QUICK_GEMINI_TIMEOUT") or 150)     # a slow model is skipped, not waited for
GEMINI_BUDGET = int(os.environ.get("QUICK_GEMINI_BUDGET") or 210)       # all Gemini models together, per call
CLAUDE_MODEL = os.environ.get("QUICK_CLAUDE_MODEL") or "claude-opus-5-5"
PRICE = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (.10, .50)}
SEARCH_PRICE = .01                                           # USD per Claude web search (Anthropic pricing)
USAGE = {"gemini_calls": 0, "claude_in": 0, "claude_out": 0, "claude_searches": 0}


def _post(url, body, headers=None, timeout=240):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"content-type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def gemini(prompt, system=None, search=False, max_tokens=8000, json_out=False, model=None, parts=None):
    """parts: extra Gemini parts put before the prompt (🔁 Replicate: a YouTube URL to watch, a screenshot)."""
    if os.environ.get("QUICK_NO_AI") == "1":
        raise RuntimeError("no-AI mode: an AI API call was blocked")
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("no Gemini key")
    last = None
    models = [model] if model else list(dict.fromkeys([GEMINI_MODEL, "gemini-3.5-flash", GEMINI_FALLBACK]))
    t_end = time.time() + GEMINI_BUDGET
    for m in models:
        if time.time() > t_end - 20:                      # out of patience: let Claude answer instead
            break
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={urllib.parse.quote(key)}"
        body = {"contents": [{"parts": list(parts or []) + [{"text": prompt}]}], "generationConfig": {"maxOutputTokens": max_tokens}}
        if system:
            body["system_instruction"] = {"parts": [{"text": system}]}
        if search:
            body["tools"] = [{"google_search": {}}]
        elif json_out:
            body["generationConfig"]["responseMimeType"] = "application/json"
        for attempt in range(2):
            try:
                d = _post(url, body, timeout=max(20, min(GEMINI_TIMEOUT, t_end - time.time())))
                USAGE["gemini_calls"] += 1
                c = d["candidates"][0]
                text = "".join(p.get("text", "") for p in c["content"]["parts"])
                srcs = []
                for ch in (c.get("groundingMetadata") or {}).get("groundingChunks", []):
                    w = ch.get("web") or {}
                    if w.get("uri"):
                        srcs.append({"name": w.get("title", ""), "url": w["uri"]})
                return text, srcs
            except urllib.error.HTTPError as e:
                last = e
                if e.code == 429:
                    try:
                        if "quota" in e.read().decode("utf-8", "ignore").lower() and not search:
                            QUOTA_OUT.add(m)                    # daily free quota used up (search has its own)
                    except Exception:
                        pass
                if e.code in (400, 403, 404, 429):            # quota / not allowed: the next model, no retry
                    break
                time.sleep(3 * (attempt + 1))
            except Exception as e:                            # timeout / bad reply: the next model
                last = e
                break
    raise RuntimeError(f"Gemini failed ({type(last).__name__}{' ' + str(last.code) if hasattr(last, 'code') else ''})")


def claude(prompt, system=None, search=False, max_tokens=16000, json_out=False):
    if os.environ.get("QUICK_NO_AI") == "1":
        raise RuntimeError("no-AI mode: an AI API call was blocked")
    if claude_pro.on():                                      # QUICK_CLAUDE=off and the budget are about the paid API only
        return claude_pro.ask_sources(prompt, system, search, model="opus")
    if os.environ.get("QUICK_CLAUDE", "").lower() in ("off", "0", "no"):
        raise RuntimeError("Claude switched off (QUICK_CLAUDE=off)")    # no Claude spend at all
    if not claude_ok():
        raise RuntimeError(f"Claude would pass the ${BUDGET:.2f} budget")  # hard cap, whoever calls
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("no Anthropic key")
    body = {"model": CLAUDE_MODEL, "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}],
            "output_config": {"effort": "medium"}}
    if system:
        body["system"] = system
    if search:
        body["tools"] = [{"type": "web_search_20260318", "name": "web_search", "max_uses": 6}]
    body["fallbacks"] = "default"                            # a declined request is re-run on a fallback model server-side
    d = _post("https://api.anthropic.com/v1/messages", body,
              {"x-api-key": key, "anthropic-version": "2023-06-01", "anthropic-beta": "server-side-fallback-2026-07-01"},
              timeout=600)
    if d.get("stop_reason") == "refusal":
        raise RuntimeError("Claude declined")
    u = d.get("usage") or {}
    USAGE["claude_in"] += int(u.get("input_tokens", 0)) + int(u.get("cache_read_input_tokens", 0) or 0)
    USAGE["claude_out"] += int(u.get("output_tokens", 0))
    USAGE["claude_searches"] += int((u.get("server_tool_use") or {}).get("web_search_requests", 0) or 0)
    text, srcs = "", []
    for b in d.get("content", []):
        if b.get("type") == "text":
            text += b.get("text", "")
            for c in b.get("citations") or []:
                if c.get("url"):
                    srcs.append({"name": c.get("title", ""), "url": c["url"]})
        elif b.get("type") == "web_search_tool_result" and isinstance(b.get("content"), list):
            for r in b["content"]:
                if r.get("url"):
                    srcs.append({"name": r.get("title", ""), "url": r["url"]})
    return text, srcs


# ── Claude budget (Fer, 18 Dec 2026: never more than $2 per explainer; if it could be more, wait for Gemini) ──
BUDGET = float(os.environ.get("QUICK_CLAUDE_BUDGET") or 2.0)
GEMINI_WAIT = int(os.environ.get("QUICK_GEMINI_WAIT") or 1800)   # seconds to wait for Gemini when Claude can't pay
# worst case if Claude does the whole step (Opus 5.5, measured 17–18 Dec 2026)
STEP_COST = {"research": 1.20, "verify": 0.25, "script": 0.35, "review_fix": 0.15, "trial": 0.05,
             "translate": 0.10, "texts": 0.02}
PLAN = {"steps": [], "now": None}                     # steps still to come, the one running now


def plan(steps):
    """run.py: the steps this explainer still needs (names from STEP_COST, repeats allowed)."""
    PLAN["steps"] = list(steps)


def step(name):
    if name in PLAN["steps"]:
        PLAN["steps"].remove(name)
    PLAN["now"] = name


def worst_case(steps=None):
    return round(sum(STEP_COST.get(x, .1) for x in (PLAN["steps"] if steps is None else steps)), 2)


def claude_ok():
    """May Claude answer now? Only if what's spent + this step + every step still to come stays within budget."""
    if claude_pro.on():
        return True
    if os.environ.get("QUICK_CLAUDE", "").lower() in ("off", "0", "no"):
        return False
    return cost_usd() + STEP_COST.get(PLAN["now"], .1) + worst_case() <= BUDGET


def _wait_for_gemini(prompt, system, search, max_tokens, json_out, log):
    """Claude would break the budget: keep asking Gemini (every 2 min) instead."""
    t_end = time.time() + GEMINI_WAIT
    log(f"Claude off or over the ${BUDGET:.2f} budget (spent ${cost_usd():.2f}) — waiting for Gemini "
        f"(up to {GEMINI_WAIT // 60} min)")
    while time.time() < t_end:
        if {GEMINI_MODEL, "gemini-3.5-flash"} <= QUOTA_OUT:   # waiting won't help: it resets at midnight US Pacific
            raise QuotaOut("Gemini's free daily quota is used up — it resets at midnight US Pacific "
                           "(7 pm Sydney in summer). Try again after that.")
        time.sleep(min(120, max(0, t_end - time.time())))
        try:
            text, srcs = gemini(prompt, system, search, max_tokens=max_tokens, json_out=json_out)
            if text.strip():
                _DOWN["gemini"] = 0.0
                return text, "gemini", srcs
        except Exception:
            pass
    raise RuntimeError("Gemini stayed busy and Claude would pass the budget — try again later")


def ask(prompt, system=None, search=False, prefer="gemini", json_out=False, max_tokens=8000, log=print):
    order = [("gemini", gemini), ("claude", claude)] if prefer == "gemini" else [("claude", claude), ("gemini", gemini)]
    if not claude_ok():
        order = [("gemini", gemini)]                     # over budget: Gemini only (waits for it below)
    last = None
    for who, fn in order:
        if who == "gemini" and time.time() < _DOWN["gemini"] and len(order) > 1:
            continue                                     # Gemini failed a moment ago: don't wait for it again
        try:
            text, srcs = fn(prompt, system, search, max_tokens=max_tokens, json_out=json_out)
            if text.strip():
                return text, who, srcs
        except Exception as e:
            last = e
            if who == "gemini":
                _DOWN["gemini"] = time.time() + GEMINI_REST
            log(f"{who} unavailable ({type(e).__name__})" + (f" — skipping it for {GEMINI_REST // 60} min" if who == "gemini" else ""))
    if not claude_ok():                                  # Claude off or over budget: wait for Gemini
        return _wait_for_gemini(prompt, system, search, max_tokens, json_out, log)
    raise RuntimeError(f"no AI answered ({type(last).__name__ if last else 'skipped'})")


_DOWN = {"gemini": 0.0}
QUOTA_OUT = set()                                         # Gemini models whose daily quota is used up


class QuotaOut(RuntimeError):
    pass
GEMINI_REST = 300


def cost_usd():
    pin, pout = PRICE.get(CLAUDE_MODEL, (4.0, 20.0))
    return round(USAGE["claude_in"] / 1e6 * pin + USAGE["claude_out"] / 1e6 * pout + USAGE["claude_searches"] * SEARCH_PRICE, 4)


def gnews(q, n=10, lang="en"):
    key = os.environ.get("GNEWS_API_KEY")
    if not key:
        return []
    q = " ".join(re.sub(r"[^\w\s]|_", " ", str(q)).split())     # GNews refuses signs such as "-" in a search (400)
    url = "https://gnews.io/api/v4/search?" + urllib.parse.urlencode({"q": q, "lang": lang, "max": n, "sortby": "publishedAt", "apikey": key})
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            return json.loads(r.read().decode()).get("articles", [])
    except Exception:
        return []


def json_from(text):
    """The first complete JSON object in a reply (code fences and chatter around it are ignored)."""
    s = text.find("{")
    if s < 0:
        raise ValueError("no JSON in reply")
    depth, ins, esc = 0, False, False
    for i in range(s, len(text)):
        ch = text[i]
        if ins:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                ins = False
            continue
        if ch == '"':
            ins = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[s:i + 1])
    raise ValueError("unfinished JSON")
