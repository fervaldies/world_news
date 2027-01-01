"""
desk_replicate.py — 🔁 Replicate and 🔥 Viral on Telegram (21 Dec 2026).

🔁 Replicate: I send a reel I like (Instagram / YouTube Shorts / TikTok link — menu button, or any message with such a
link → "Replicate this?"). We make OUR OWN video on the same topic and format: fresh research, our words, our visuals,
our voices. Never the source's video, audio, images or wording (replicate/original.py checks: 8+ words in a row, the
title, the hook). Steps:
  read (replicate/read.py: free, allowed sources only) → if the caption is too thin, ONE question (a line, a screenshot
  or Skip) → Gemini brief → duplicate guard (same link / same topic in 7 days) → the choice message:
      [GitHub] [GitHub + Autopost] [Laptop] / [Laptop + Autopost] [Edit channels] [Skip]     (What If: Laptop only)
  → daily limits (settings: 2 news + 1 What If; ➕ Allow one more today / Tomorrow)
  GitHub: a "quick" job in the post job (no new workflow): Quick explainer engine with the brief, Gemini only
          (QUICK_CLAUDE=off and no Anthropic key in the process: no Claude API anywhere), originality guard, one
          Gemini review fix. Videos → private draft release (replicate/vault.py) → preview here.
  Laptop: status "laptop" in the inbox; Newsdesk's listener runs Claude Code on Fer's Pro login (never the API) and
          puts the videos in the same place → preview here. Newsdesk closed → "⏳ Waiting for your laptop".
  Preview: EN videos + texts + sources + originality → [Post] [Post later] [Edit text] [Re-render] [Cancel].
          Post (news): a post job takes the videos from the vault, posts with the ⚡ Quick posting (kind "replicate",
          source link in the private records only), deletes the vault copy. What If: the laptop schedules it with
          the What If calendar (autopilot). No automatic retries.
🎬 Long (21 Dec 2026): a long YouTube video (🎬 Long video button inside 🔁 Replicate, /long, or any youtube.com/watch
  link) → Gemini watches it (free tier, 1 frame / 5 s) → the long brief → laptop only: Claude Code makes OUR OWN Story
  Simulator story (EN + ES, 16:9 + 9:16, about the source's length, 4–15 min). Preview = a 60 s sample per language
  (a full video is too big for Telegram); the full videos stay on the laptop. Post → the laptop schedules it with the
  What If autopilot (YouTube long + Facebook). Daily limit settings.long_per_day (1).
🔥 Viral: replicate/digest.py, daily at settings.digest_hour_sydney and from the menu (replaces the 📈 trend alerts).
Inbox / settings / watchlist: replicate/store.py (private news-metrics, alerts-state). Public log: ids + status only.
Button codes: rp:<action>:<rid> · rq:<action>:<rid> (preview) · rh:<ch>:<rid> (channels) · rx:r|s:<n> (digest).
"""
import json
import math
import os
import re
import time
import uuid
from datetime import datetime, timedelta

from replicate import links as LK
from replicate import original as OG
from replicate import read as RD
from replicate import store as SR
from replicate import vault as VT
from replicate import digest as DG

A = None                                      # alerts module
D = None                                      # desk module
MENU_TEXT = "🔁 Replicate"
LONG_TEXTS = ("🎬 Long", "🎬 Long video", "/long")
LAPTOP_ONLY = ("whatif", "long")                # kinds made on the laptop only (Story Simulator)
VIRAL_TEXT = "🔥 Viral"
KIND = "replicate"
CHS = {"world": "🌍 World", "europe": "🇪🇺 Europe", "australia": "🇦🇺 Australia", "crypto": "🪙 Crypto"}
LAPTOP_TELL_MIN = 6                           # the listener checks every 2 min: still "laptop" after this = closed
MAX_RERENDERS = 2
_STORE = {}


def store():
    if "s" not in _STORE:
        _STORE["s"] = SR.Store(A.PAT)
    return _STORE["s"]


def R(st):
    return st.setdefault("replicate", {"items": {}, "overrides": {}, "digest": {}, "digest_day": None})


def _syd_day(t=None):
    return (t or A.now()).astimezone(A.SYD).strftime("%Y-%m-%d")


def _k(it):
    """the daily-limit kind: news | whatif | long"""
    k = (it or {}).get("kind")
    return k if k in LAPTOP_ONLY else "news"


def _mins(s):
    return f"{int(s) // 60}:{int(s) % 60:02d}"


def _log(rid, what):
    A.log(f"Replicate {rid}: {what}")              # ids and statuses only (public log)


def set_status(it, status, **extra):
    it["status"] = status
    it.update(extra)
    it.setdefault("history", []).append({"t": A.iso(), "status": status})
    store().save(it)
    _log(it["id"], status)


def _index(st, it):
    x = R(st)["items"].setdefault(it["id"], {})
    x.update({"status": it["status"], "kind": it.get("kind"), "where": it.get("where"), "t": it.get("created")})
    if it.get("started_day"):
        x["started_day"] = it["started_day"]


# ── 1. input ──────────────────────────────────────────────────────────────────────────────────────────────────
def begin(st):
    waiting = [(rid, x) for rid, x in R(st)["items"].items() if x.get("status") == "preview"]
    for rid, x in waiting[:5]:                                   # videos still waiting for my OK
        it = store().item(rid)
        if it and it.get("status") == "preview":
            x["buttons"] = send_buttons(rid, f"⏳ Waiting for your OK: {(it.get('brief') or {}).get('topic') or it['link']}")
    D.start_flow(st, "replicate", step="link")
    D.ask_buttons("🔁 Send me the reel link (Instagram, YouTube Shorts or TikTok).\n"
                  "Tip: in Instagram, Share → Telegram → this bot, or paste the copied link. Add @account if you know it.\n"
                  "🎬 A long YouTube video instead? Tap 🎬 Long video (made on the laptop).",
                  [[("🎬 Long video", "rp:L:0"), ("✖ Cancel", "x:cancel")]])
    return None


def begin_long(st):
    D.start_flow(st, "replicate", step="long_link")
    D.ask_buttons("🎬 Send me the YouTube link of the long video (youtube.com/watch… or youtu.be/…).\n"
                  "We make OUR OWN story on that topic and format, about the same length (4–15 min), EN + ES, "
                  "16:9 + 9:16 — on your laptop (Newsdesk must be open). Add a line if you want to steer it.",
                  [[("✖ Cancel", "x:cancel")]])
    return None


def new_item(st, text, ask=True, long=False, onetap=None):
    got = LK.find(text, long)
    if not got:
        return None
    platform, url, media_id = got
    is_long = platform == "youtube_long"
    hint = re.search(r"(?<![\w/])@([A-Za-z0-9._]{2,30})", text)
    rid = uuid.uuid4().hex[:6]
    it = {"id": rid, "created": A.iso(), "status": "new", "link": url, "platform": platform, "media_id": media_id,
          "account_hint": hint.group(1) if hint else None, "where": None, "history": []}
    if onetap:                                                   # 🔥 Viral: Fer's tap is the only step
        it["onetap"], it["note"] = True, str(onetap)[:300]
    if is_long:
        it.update(kind="long", channels=["whatif"], langs=["en", "es"])
        note = LK._FIND.sub(" ", text or "").strip()
        if len(note) > 3:
            it["note"] = note[:500]
    dup = _dup_link(url)
    store().save(it)
    _index(st, it)
    _log(rid, "new")
    if dup and (ask or dup.get("status") in ("posted", "preview", "post_queued")):
        D.ask_buttons(f"⚠️ You sent this reel before ({dup['created'][:10]}, {dup['status']}). Replicate it again?",
                      [[("Yes, again", f"rp:y:{rid}"), ("No", f"rp:n:{rid}")]])
        return rid
    if ask:
        q = "🎬 Make our own long video on this YouTube video?" if is_long else f"🔁 Replicate this {platform} reel?"
        D.ask_buttons(q, [[("Yes", f"rp:y:{rid}"), ("No", f"rp:n:{rid}")]])
        return rid
    return start(st, it)


def _dup_link(url, days=7):
    cut = (A.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    for name, path in store().inbox_list():
        if name[:10] < cut:
            continue
        it = store().get(path) or {}
        if it.get("link") == url and it.get("status") not in ("new", "skipped"):
            return it
    return None


def _recent_topics(days=7):
    cut = (A.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    out = []
    for name, path in store().inbox_list():
        if name[:10] >= cut:
            it = store().get(path) or {}
            if it.get("status") in ("posted", "post_queued", "posting", "preview") and (it.get("brief") or {}).get("topic"):
                out.append(it["brief"]["topic"])
    return out


def _watch():
    w = store().get(f"{SR.DIR}/watchlist.json")
    if w is None:
        w = DG.WATCHLIST
        store().put(f"{SR.DIR}/watchlist.json", w, "[skip ci] replicate watchlist (start list)")
    return w


def start(st, it):
    """Yes → read the source → (one question) → brief → choice."""
    if it.get("platform") == "youtube_long":
        A.say("🎬 Gemini is watching the video (free tier, no download) — about 1–3 min…")
        it["source"] = RD.read(it["platform"], it["link"], it["media_id"])
        return make_brief(st, it)
    A.say("🔎 Reading what's allowed about the reel (no download)…")
    watch = [u for g, us in _watch().items() if g != "motivation" for u in us]
    hint = it.get("account_hint")
    if not hint and it["platform"] == "instagram":            # the 🔥 digest's index: reel code → account
        hint = (store().get(f"{SR.DIR}/viral_index.json", {}) or {}).get(it["media_id"])
    src = RD.read(it["platform"], it["link"], it["media_id"], hint, watch, cache=None)
    it["source"] = src
    if RD.is_thin(src) and not it.get("onetap"):               # (one tap: the digest already knows the topic)
        set_status(it, "asking")
        _index(st, it)
        D.start_flow(st, "replicate", step="about", rid=it["id"])
        D.ask_buttons("What's it about? (send a line, a screenshot, or Skip)"
                      + ("" if src.get("found") else f"\n(I couldn't read it: {src.get('why', 'not found')})"),
                      [[("Skip", f"rp:k:{it['id']}")]])
        return None
    return make_brief(st, it)


def skip_question(st, it):
    """Skip: a brief from the little we have — or, with nothing at all, say so instead of guessing."""
    src = it.get("source") or {}
    if not (src.get("caption") or src.get("title") or it.get("note")):
        set_status(it, "skipped", error="nothing known about the reel")
        _index(st, it)
        A.say("🤷 I can't tell what that reel is about (no caption I'm allowed to read, no line from you) — skipped. "
              "Send the link again with a line or a screenshot.")
        return None
    return make_brief(st, it)


def got_about(st, f, obj, text):
    it = store().item(f.get("rid"))
    st.pop("desk", None)
    if not it:
        return None
    shot = None
    if obj.get("photo"):
        try:
            fid = obj["photo"][-1]["file_id"]
            fp = A.tg("getFile", file_id=fid)["file_path"]
            import urllib.request
            with urllib.request.urlopen(f"https://api.telegram.org/file/bot{A.BOT}/{fp}", timeout=60) as r:
                shot = (r.read(), "image/jpeg")
        except Exception as e:
            A.log(f"Replicate: screenshot not read ({type(e).__name__})")
    it["note"] = (text or obj.get("caption") or "").strip()[:500]
    it["had_screenshot"] = bool(shot)
    return make_brief(st, it, shot)


def make_brief(st, it, shot=None):
    import quick.ai as ai
    before = ai.USAGE["gemini_calls"]
    try:
        if it.get("platform") == "youtube_long":
            b = RD.long_brief(it.get("source") or {}, it["link"], it.get("note", ""), log=A.log)
        else:
            b = RD.brief(it.get("source") or {}, it["link"], it.get("note", ""), shot, log=A.log)
    except RD.GeminiLimit:
        it["gemini_calls"] = it.get("gemini_calls", 0) + ai.USAGE["gemini_calls"] - before
        set_status(it, "choosing", brief=None)
        _index(st, it)
        D.ask_buttons("⚠️ Gemini limit reached — try again later or tap Laptop (Claude Code writes the brief there).",
                      [[("🔁 Try again", f"rp:y:{it['id']}"), ("💻 Laptop", f"rp:l:{it['id']}"), ("Skip", f"rp:s:{it['id']}")]])
        return None
    it["gemini_calls"] = it.get("gemini_calls", 0) + ai.USAGE["gemini_calls"] - before
    it["brief"], it["kind"], it["channels"], it["langs"] = b, b["kind"], b["channels"], b["langs"]
    it["secs"] = b["format"]["length_s"]
    recent = _recent_topics()
    words = set(re.findall(r"[a-z0-9]{4,}", b.get("topic", "").lower()))
    clash = next((t for t in recent if len(words & set(re.findall(r"[a-z0-9]{4,}", t.lower()))) >= max(2, len(words) // 2)), None)
    set_status(it, "choosing")
    _index(st, it)
    if clash:
        D.ask_buttons(f"⚠️ We posted a similar topic in the last 7 days: \"{clash}\". Go on anyway?",
                      [[("Go on", f"rp:c:{it['id']}"), ("Skip", f"rp:s:{it['id']}")]])
        return None
    return onward(st, it)


def onward(st, it):
    """one tap in 🔥 Viral = made on GitHub and posted without more questions; anything risky or not news still asks"""
    risk = (it.get("brief") or {}).get("risk") or {}
    if it.get("onetap") and it["kind"] == "news" and not any(risk.get(k) for k in ("celebrity", "unverified", "graphic")):
        return go(st, it, "github", True, None)                 # made and posted without more questions
    return choice(st, it)


# ── 2. the choice ─────────────────────────────────────────────────────────────────────────────────────────────
def choice(st, it, edit_msg=None):
    b = it.get("brief") or {}
    risk = b.get("risk") or {}
    flags = [k for k in ("celebrity", "unverified", "copyright_heavy", "graphic") if risk.get(k)]
    chs = ", ".join(CHS.get(c, "🤯 What If") for c in it.get("channels") or [])
    summ = b.get("summary") or []
    if isinstance(summ, str):
        summ = [x.strip() for x in re.split(r"\s+·\s+|\n", summ) if x.strip()]
    if it.get("kind") == "long":
        f = b.get("format") or {}
        lines = [f"🎬 {b.get('topic', '?')} · long · {chs}"] + [f"• {x}" for x in summ[:3]]
        lines.append(f"Source: {(it.get('source') or {}).get('title', '?')} — "
                     + (_mins(b["source_length_s"]) if b.get("source_length_s") else "length unknown")
                     + ("" if b.get("watched") else " (Gemini couldn't watch it: from the title only)"))
        lines.append(f"Ours: ~{_mins(it.get('secs') or 600)}, {len(f.get('chapters') or [])} chapters, "
                     f"{f.get('hook_type', '?')} hook — EN + ES, 16:9 + 9:16")
    else:
        lines = [f"🔁 {b.get('topic', '?')} · {it.get('kind', '?')} · {chs}"] + [f"• {x}" for x in summ[:3]]
        lines.append(f"Format: {b.get('format', {}).get('hook_type', '?')} hook, ~{it.get('secs', 75)} s, "
                     f"{', '.join((b.get('format') or {}).get('visual_types') or [])[:80]}")
    if flags or risk.get("note"):
        lines.append(f"⚠️ Risk: {', '.join(flags) or ''} {risk.get('note', '')}".strip())
    if risk.get("celebrity"):
        lines.append("(Living celebrities: facts only — never in invented scenes or words.)")
    rid = it["id"]
    if it.get("kind") in LAPTOP_ONLY:
        rows = [[("💻 Laptop", f"rp:l:{rid}"), ("💻 Laptop + Autopost", f"rp:la:{rid}")], [("Skip", f"rp:s:{rid}")]]
        lines.append("(Long videos are made on the laptop only — about 1–4 h, Claude Pro usage.)" if it.get("kind") == "long"
                     else "(What If is made on the laptop only.)")
    else:
        rows = [[("GitHub", f"rp:g:{rid}"), ("GitHub + Autopost", f"rp:ga:{rid}"), ("💻 Laptop", f"rp:l:{rid}")],
                [("💻 Laptop + Autopost", f"rp:la:{rid}"), ("Edit channels", f"rp:e:{rid}"), ("Skip", f"rp:s:{rid}")]]
    lines.append("Default: preview first. Autopost only with an Autopost button.")
    D.ask_buttons("\n".join(lines), rows)
    return None


def counts(st, day=None):
    day = day or _syd_day()
    c = {"news": 0, "whatif": 0, "long": 0, "overrides": R(st)["overrides"].get(day, 0)}
    for rid, x in R(st)["items"].items():
        if x.get("started_day") == day and x.get("status") not in ("skipped", "failed"):
            c[_k(x)] += 1
    return c


def over_limit(st, it):
    """(made today, limit) when today's limit for this kind is reached, else None."""
    if it.get("started_day") == _syd_day():                    # already counted (e.g. Laptop → GitHub instead)
        return None
    s = store().settings()
    k = _k(it)
    lim = s[f"{k}_per_day"] + R(st).get("overrides_by_kind", {}).get(f"{_syd_day()}:{k}", 0)
    made = counts(st)[k]
    return (made, lim) if made >= lim else None


def go(st, it, where, autopost, msg):
    lim = over_limit(st, it)
    if lim:
        it["want"] = f"{where}:{int(autopost)}"
        store().save(it)
        D.ask_buttons(f"Daily limit reached ({lim[0]}/{lim[1]}).",
                      [[("➕ Allow one more today", f"rp:m:{it['id']}"), ("Tomorrow", f"rp:t:{it['id']}")]])
        return None
    it["started_day"], it["autopost"] = _syd_day(), autopost
    if where == "github":
        return github_job(st, it)
    set_status(it, "laptop", where="laptop", laptop_t=A.iso())
    _index(st, it)
    A.say(f"💻 Sent to the laptop{' (autopost)' if autopost else ' (preview first)'} — Newsdesk picks it up within 2 min "
          "if it's open." + (" A long video takes about 1–4 h." if it.get("kind") == "long" else ""))
    return None


def github_job(st, it):
    """news-runner/viral.yml (28 Dec 2026): Claude Code writes on Fer's Pro plan, four machines draw EN + ES (up to 3 min).
    This bot only starts it and posts the result, so a long render never keeps the bot busy."""
    try:
        set_status(it, "rendering", where="runner", runner_t=A.iso())       # first: the workflow reads this order
        A.gh("POST", f"/repos/{A.OWNER}/news-runner/actions/workflows/viral.yml/dispatches",
             {"ref": "main", "inputs": {"id": it["id"]}})
    except Exception as e:
        set_status(it, "choosing", error=f"start: {type(e).__name__}")
        _index(st, it)
        D.ask_buttons("⚠️ GitHub didn't start it — nothing was made.", [[("🔁 Try again", f"rp:g{'a' if it.get('autopost') else ''}:{it['id']}"), ("Skip", f"rp:s:{it['id']}")]])
        return None
    _index(st, it)
    A.say(f"🔁 Making our own video: {(it.get('brief') or {}).get('topic', '')}\nClaude writes it on GitHub, EN + ES, about 45–60 min. "
          + ("If every check is fine it's posted by itself; if not, the preview comes here." if it.get("autopost") else "The preview comes here first."))
    return None


# ── taps ──────────────────────────────────────────────────────────────────────────────────────────────────────
def tap(st, parts, msg):
    code, act = parts[0], parts[1]
    if code == "rx":                                             # 🔥 digest buttons
        return digest_tap(st, act, parts[2], msg)
    if code == "rp" and act == "L":                              # 🎬 Long video (inside 🔁 Replicate)
        A.drop_buttons(msg)
        return begin_long(st)
    rid = parts[2]
    it = store().item(rid)
    if code == "rh":                                             # channel toggles
        if not it:
            return None
        if act == ">":
            A.drop_buttons(msg)
            store().save(it)
            return choice(st, it)
        chs = it.get("channels") or []
        it["channels"] = [c for c in chs if c != act] if act in chs else chs + [act]
        store().save(it)
        D.edit_buttons(msg.get("message_id"), ch_rows(it))
        return None
    A.drop_buttons(msg)
    if not it:
        A.say("⌛ That reel is no longer in the inbox.")
        return None
    if code == "rq":
        return preview_tap(st, it, act, msg)
    if act == "n":
        set_status(it, "skipped")
        _index(st, it)
        A.say("OK — not replicated.")
        return None
    if act == "y":
        return start(st, it)
    if act == "k":                                               # Skip the question
        st.pop("desk", None)
        return skip_question(st, it)
    if act == "c":
        return onward(st, it)
    if act == "s":
        set_status(it, "skipped")
        _index(st, it)
        A.say("⏭️ Skipped.")
        return None
    if act == "e":
        D.ask_buttons("Which channels?", ch_rows(it))
        return None
    if act == "w":
        A.say("OK — still waiting for the laptop.")
        return None
    if act in ("g", "ga", "l", "la"):
        if it.get("status") not in ("choosing", "laptop", "failed"):
            A.say(f"That reel is already {it.get('status')}.")
            return None
        if act.startswith("g") and it.get("kind") in LAPTOP_ONLY:
            A.say("Long videos and What If are made on the laptop only.")
            return choice(st, it)
        if act.startswith("g") and not it.get("brief"):
            A.say("No brief yet (Gemini was busy) — tap 🔁 Try again first, or Laptop.")
            return None
        return go(st, it, "github" if act.startswith("g") else "laptop", act.endswith("a"), msg)
    if act == "m":                                               # ➕ one more today
        k = _k(it)
        day = _syd_day()
        R(st)["overrides"][day] = R(st)["overrides"].get(day, 0) + 1
        ob = R(st).setdefault("overrides_by_kind", {})
        ob[f"{day}:{k}"] = ob.get(f"{day}:{k}", 0) + 1
        it["override"] = True
        where, auto = (it.pop("want", "github:0") or "github:0").split(":")
        return go(st, it, where, auto == "1", msg)
    if act == "t":                                               # Tomorrow
        set_status(it, "tomorrow", tomorrow=_syd_day(A.now() + timedelta(days=1)))
        _index(st, it)
        A.say("📅 OK — I'll offer it again tomorrow with the 🔥 Viral digest.")
        return None
    return None


def ch_rows(it):
    chs = it.get("channels") or []
    row = [(("✅ " if k in chs else "⬜ ") + lab, f"rh:{k}:{it['id']}") for k, lab in CHS.items()]
    return [row[:2], row[2:], [("Done ➡️", f"rh:>:{it['id']}")]]


# ── 3. the GitHub job (inside the post job; alerts/desk.run_job sends label "quick" + "replicate" here) ─────────
def run_job(st, jid):
    D.QUICK.A, D.QUICK.D = A, D                     # the ⚡ Quick code (render, ensure_reels, post_all) needs the bot
    job = st["jobs"][jid]
    if job.get("replicate_do") == "post":
        return post_job(st, jid)
    rid = job["replicate"]
    it = store().item(rid)
    if not it:
        job["status"] = "failed"
        A.save_state(st)
        return
    os.environ["QUICK_CLAUDE"] = "off"                    # money rule: no paid Claude API in Replicate, ever (claude_pro = the Pro plan may help)
    os.environ.pop("ANTHROPIC_API_KEY", None)
    t0 = time.time()
    job["status"] = "making"
    A.save_state(st)
    set_status(it, "rendering")
    os.makedirs("logs", exist_ok=True)
    logf = os.path.abspath(f"logs/replicate_{rid}.log")

    def plog(t):
        with open(logf, "a", encoding="utf-8") as fh:
            fh.write(t + "\n")
    import quick.ai as ai
    import quick.run as QR
    ai.GEMINI_WAIT = 120
    q = job["quick"]
    out = os.path.abspath(f"replicate_{rid}")
    for ck in ("australia", "world", "europe"):
        D.QUICK.ensure_reels(ck, logf)
    src_text = "\n".join(x for x in [(it.get("source") or {}).get("caption", ""), (it.get("source") or {}).get("title", ""),
                                      "\n".join((it.get("brief") or {}).get("claims") or [])] if x)
    src_hook = (it.get("brief") or {}).get("source_hook") or OG.first_line(src_text)

    def guard(sc):
        return OG.check(sc, src_text, our_hook=None, source_hook=src_hook)
    before = ai.USAGE["gemini_calls"]
    try:
        m = QR.run(q["topic"], None, q["secs"], [l for l in D.AUTO.langs_for() if l in ("en", "es", "pt", "id")],
                   q["channels"], trial=True, review=True, quality="standard", out=out, jobs=1,
                   logo_for=D.QUICK._logo, log=plog, brief=it.get("brief"), guard=guard)
    except Exception as e:
        plog(f"{type(e).__name__}: {e}")
        gem = "gemini" in str(e).lower() or "quota" in str(e).lower() or isinstance(e, ai.QuotaOut)
        it["gemini_calls"] = it.get("gemini_calls", 0) + ai.USAGE["gemini_calls"] - before
        it["render"] = {"gh_min": math.ceil((time.time() - t0) / 60)}
        set_status(it, "choosing" if gem else "failed", error=("gemini_limit" if gem else type(e).__name__))
        job["status"] = "failed"
        A.save_state(st)
        if gem:
            D.ask_buttons("⚠️ Gemini limit reached — try again later or tap Laptop.",
                          [[("🔁 Try again on GitHub", f"rp:g:{rid}"), ("💻 Laptop", f"rp:l:{rid}")]])
        elif "originality" in str(e):
            A.say("❌ Our script stayed too close to the source after one rewrite — nothing made. Try Laptop.")
        else:
            A.tg_file("sendDocument", "document", logf, chat_id=A.CHAT, caption="⚠️ Replicate failed — log")
        return
    it["gemini_calls"] = it.get("gemini_calls", 0) + ai.USAGE["gemini_calls"] - before
    # titles must not copy the source either
    m["originality"] = title_check(m, it, m.get("originality"), out)
    it["render"] = {"secs": round(time.time() - t0), "gh_min": math.ceil((time.time() - t0) / 60), "where": "github"}
    it["originality"] = m["originality"]
    to_vault_and_preview(st, it, m, out, logf)
    job["status"] = "preview"
    A.save_state(st)


def title_check(m, it, orig, out=None):
    """+ the titles/descriptions and the trial version's new hook must not copy the source either."""
    src = it.get("source") or {}
    stitle = src.get("title") or OG.first_line(src.get("caption", ""))
    probs = list((orig or {}).get("problems") or [])
    tp = os.path.join(out or "", "script_en_trial.json")
    if out and os.path.exists(tp):
        r = OG.check(json.load(open(tp)), src.get("caption", "") + "\n" + src.get("title", ""),
                     source_hook=(it.get("brief") or {}).get("source_hook"))
        probs += [f"trial version: {p}" for p in r["problems"]]
    for v in m.get("videos", []):
        if v["lang"] == "en":
            r = OG.check(v.get("title", "") + "\n" + v.get("description", ""), src.get("caption", ""),
                         our_title=v.get("title", ""), source_title=stitle)
            probs += [p for p in r["problems"] if p not in probs]
            orig = {**(orig or {}), "title_overlap": r["title_overlap"]}
            break
    res = {**(orig or {"longest_run": 0, "hook_overlap": 0, "limit": OG.RUN}), "problems": probs, "ok": not probs}
    res.setdefault("title_overlap", 0)
    return res


def to_vault_and_preview(st, it, m, out, logf=None):
    files, vids = {}, []
    for v in m["videos"]:
        name = f"{v['channel']}_{v['lang']}_{v['version']}.mp4"
        files[name] = v["video"]
        vids.append({**{k: v.get(k) for k in ("channel", "lang", "version", "dur", "title", "description", "music")}, "file": name})
    for lang in sorted({v["lang"] for v in m["videos"]}):
        for ver in ("normal", "trial"):
            p = os.path.join(out, f"{lang}_{ver}.mp4")
            if os.path.exists(p):
                files[f"plain_{lang}_{ver}.mp4"] = p
    man = {"rid": it["id"], "topic": m.get("topic"), "channels": m.get("channels"), "sources": m.get("sources", []),
           "videos": vids, "originality": m.get("originality"), "review": m.get("review"), "kind": it.get("kind", "news")}
    VT.put(A.PAT, it["id"], man, files, log=lambda t: None)
    if it.get("autopost") and (m.get("originality") or {}).get("ok", True):
        set_status(it, "post_queued", post_at=A.iso())
        _index(st, it)
        A.say("🔁 Made — posting now (Autopost).")
        return
    set_status(it, "preview")
    _index(st, it)
    R(st)["items"][it["id"]]["buttons"] = bool(send_preview(it, man, out))


def send_preview(it, man, folder=None):
    """the EN videos + all texts + sources + originality → the 5 buttons."""
    rid = it["id"]
    long = it.get("kind") == "long"
    names = ((("sample_en", "🎬 EN — a 60 s sample (the full video is on the laptop)"), ("sample_es", "🎬 ES — a 60 s sample"))
             if long else (("en_normal", "🔁 EN normal"), ("en_trial", "🔁 EN trial (other hook + order)"), ("es_normal", "🔁 ES normal")))
    if folder is None:
        folder = os.path.abspath(f"replicate_prev_{rid}")
        try:
            VT.download(A.PAT, rid, folder, only={f"{n}.mp4" for n, _ in names} | {f"plain_{n}.mp4" for n, _ in names})
        except Exception as e:
            A.log(f"Replicate {rid}: preview videos not fetched ({type(e).__name__})")
    for name, cap in names:
        p = next((x for x in (os.path.join(folder, f"{name}.mp4"), os.path.join(folder, f"plain_{name}.mp4")) if os.path.exists(x)), None)
        if p:
            A.tg_file("sendVideo", "video", p, chat_id=A.CHAT, supports_streaming="true", caption=cap)
    say_long(preview_text(it, man))
    return send_buttons(rid, "Post it?")


def send_buttons(rid, text):
    """the 5 preview buttons; one retry (a network blip lost them on 21 Dec). True when Telegram took them."""
    for attempt in range(2):
        if D.ask_buttons(text, preview_rows(rid)):
            return True
        time.sleep(5)
    A.log(f"Replicate {rid}: preview buttons not sent (will retry next run)")
    return False


def say_long(txt):
    for i in range(0, len(txt), 3900):
        A.say(txt[i:i + 3900])


def preview_rows(rid):
    return [[("✅ Post", f"rq:p:{rid}"), ("🕒 Post later (best time)", f"rq:l:{rid}")],
            [("✍️ Edit text", f"rq:e:{rid}"), ("🔄 Re-render", f"rq:r:{rid}"), ("✖ Cancel", f"rq:x:{rid}")]]


def preview_text(it, man):
    vids = man.get("videos", [])
    langs = sorted({v["lang"] for v in vids})
    if it.get("kind") == "long":
        head = [f"🎬 {man.get('topic')} (long — Story Simulator)", "Goes to: the What If calendar (YouTube long + Facebook)",
                "Videos: " + ", ".join(f"{v['lang'].upper()} {_mins(v['dur'])}" if v.get("dur") else v["lang"].upper()
                                       for v in vids) + " — 16:9 + 9:16 each, on the laptop"
                + (f" (story {man['pid']})" if man.get("pid") else "")]
    else:
        head = [f"🔁 {man.get('topic')} ({it.get('kind', 'news')})",
                f"Channels: {', '.join(CHS.get(c, c) for c in man.get('channels') or [])}",
                f"Videos: {len(vids)} — " + ", ".join(sorted({v["lang"].upper() + ("·trial" if v["version"] == "trial" else "") for v in vids}))]
    lines = head + [
             OG.summary(man.get("originality") or {"ok": True, "longest_run": 0, "limit": OG.RUN, "title_overlap": 0, "hook_overlap": 0})]
    rv = man.get("review") or {}
    if rv.get("skipped"):
        lines.append(f"🔎 Review: {rv['skipped']}")
    elif rv.get("problems"):
        lines.append(f"🔎 Gemini review: {len(rv['problems'])} problem(s)" + (" → fixed once" if rv.get("fixed_and_rerendered") else ""))
    edits = it.get("texts") or {}
    for lang in langs:
        v = next(x for x in vids if x["lang"] == lang)
        t = edits.get(lang) or {}
        lines.append(f"\n{A.FLAGS.get(lang, '')} {t.get('title') or v.get('title', '')}\n{(t.get('description') or v.get('description', ''))[:600]}")
    if man.get("sources") and "http" not in "".join(v.get("description", "") for v in vids):   # (the texts list them)
        lines.append("\nSources: " + " · ".join(f"{s.get('name', '')} {s.get('url', '')}".strip() for s in man["sources"][:6]))
    if it.get("render"):
        r = it["render"]
        lines.append(f"\n⏱ Made in {r.get('secs', 0) // 60} min on {r.get('where', '?')}"
                     + (f" ({r['gh_min']} GitHub min, free public repo)" if r.get("where") == "github" else ""))
    return "\n".join(lines)[:11000]


# ── 5. preview buttons ────────────────────────────────────────────────────────────────────────────────────────
def preview_tap(st, it, act, msg):
    rid = it["id"]
    if it.get("status") not in ("preview",) and act != "x":
        A.say(f"That one is already {it.get('status')}.")
        return None
    if act == "p":
        return _approve(st, it, A.iso())
    if act == "l":
        at = best_time(it)
        A.say(f"🕒 Posting at {A.parse_iso(at).astimezone(A.SYD):%a %H:%M} Sydney (best time for these accounts).")
        return _approve(st, it, at)
    if act == "e":
        D.start_flow(st, "replicate", step="edit", rid=rid)
        A.say("✍️ Send the change in one message:\nline 1: the language (EN, ES, PT or ID)\nline 2: the new title\n"
              "then: the new description (or leave it out to keep it).")
        return None
    if act == "r":
        n = it.get("rerenders", 0)
        if n >= MAX_RERENDERS:
            A.say(f"Already re-rendered {n} times — Post or Cancel.")
            D.ask_buttons("Post it?", preview_rows(rid))
            return None
        it["rerenders"] = n + 1
        if it.get("where") == "laptop":
            set_status(it, "laptop", laptop_t=A.iso())
            _index(st, it)
            A.say("🔄 Sent back to the laptop for a new version.")
            return None
        return github_job(st, it)
    if act == "x":
        try:
            VT.delete(A.PAT, rid)
        except Exception:
            pass
        set_status(it, "skipped")
        _index(st, it)
        A.say("✖ Cancelled — nothing posted, the videos are deleted.")
        return None
    return None


def _approve(st, it, at):
    if it.get("kind") in LAPTOP_ONLY:                   # What If / 🎬 Long: the laptop schedules it (calendar rules)
        set_status(it, "post_approved", post_at=at)
        _index(st, it)
        A.say("✅ OK — Newsdesk will schedule it in the What If calendar (next time it's open).")
        return None
    set_status(it, "post_queued", post_at=at)
    _index(st, it)
    return due_posts(st) if A.parse_iso(at) <= A.now() else None


def got_edit(st, f, text):
    st.pop("desk", None)
    it = store().item(f.get("rid"))
    if not it:
        return None
    lines = [x for x in text.strip().split("\n")]
    lang = (lines[0].strip().lower() if lines else "")[:2]
    if lang not in ("en", "es", "pt", "id") or len(lines) < 2:
        A.say("Line 1 must be EN, ES, PT or ID and line 2 the title — try ✍️ Edit text again.")
        D.ask_buttons("Post it?", preview_rows(it["id"]))
        return None
    e = it.setdefault("texts", {}).setdefault(lang, {})
    e["title"] = lines[1].strip()[:95]
    if len(lines) > 2 and "\n".join(lines[2:]).strip():
        e["description"] = "\n".join(lines[2:]).strip()[:2000]
    store().save(it)
    A.say(f"✍️ {lang.upper()} text changed.")
    man, _ = VT.manifest(A.PAT, it["id"])
    if man:
        say_long(preview_text(it, man))
    D.ask_buttons("Post it?", preview_rows(it["id"]))
    return None


def best_time(it):
    """The next best hour for these accounts (median views by posting hour, from the news-metrics index)."""
    import statistics
    hours = {}
    try:
        posts = json.loads(A.gh_raw("index/posts.json"))
        latest = json.loads(A.gh_raw("index/latest.json")).get("posts", {})
        chs = set(it.get("channels") or [])
        for p in posts:
            if p.get("trial") or p.get("channel") not in chs or p.get("kind") not in ("quick_explainer", "replicate", "special", "daily"):
                continue
            v = (latest.get(f"{p.get('platform')}:{p.get('post_id')}") or {}).get("views")
            t = p.get("posted_at")
            if v is None or not t:
                continue
            h = A.parse_iso(t[:19] + "Z").astimezone(A.SYD).hour
            hours.setdefault(h, []).append(float(v))
    except Exception:
        pass
    good = {h: statistics.median(v) for h, v in hours.items() if len(v) >= 3}
    best_h = max(good, key=good.get) if good else 19                   # no data yet: 7 pm Sydney
    now = A.now().astimezone(A.SYD)
    at = now.replace(hour=best_h, minute=0, second=0, microsecond=0)
    if at < now + timedelta(minutes=20):
        at += timedelta(days=1)
    from datetime import timezone
    return A.iso(at.astimezone(timezone.utc))                # (A.iso writes "Z": convert from Sydney first)


def due_posts(st):
    """a news item whose post time has come → a post job (one at a time). Returns ('post', jid) or None."""
    for rid, x in R(st)["items"].items():
        if x.get("status") != "post_queued":
            continue
        it = store().item(rid)
        if not it or it.get("status") != "post_queued" or A.parse_iso(it.get("post_at", A.iso())) > A.now():
            continue
        jid = D.new_job(st, [{"type": "quick", "kind": KIND, "channel": "quick", "lang": "all", "label": "🔁 Replicate post"}], "quick")
        st["jobs"][jid].update({"quick": {"mode": "replicate"}, "topic": (it.get("brief") or {}).get("topic", ""),
                                "replicate": rid, "replicate_do": "post"})
        set_status(it, "posting", job=jid)
        _index(st, it)
        return ("post", jid)
    return None


def went_viral(st, rid):
    """🎭 desk_trials: the avatar's daily trial passed the viral mark → its video goes out on YouTube and Facebook, once"""
    it = store().item(rid)
    if not it or it.get("status") != "posted" or it.get("went_viral"):
        return
    it["went_viral"] = A.iso()
    set_status(it, "post_queued", post_at=A.iso())
    _index(st, it)
    A.say("🚀 It goes out on YouTube and Facebook too (Instagram shows it to your followers by itself).")


def forget(rid):
    try:
        VT.delete(A.PAT, rid)
    except Exception as e:
        A.log(f"Replicate {rid}: video not deleted ({type(e).__name__})")


def post_job(st, jid):
    job = st["jobs"][jid]
    rid = job["replicate"]
    it = store().item(rid)
    job["status"] = "posting"
    A.save_state(st)
    os.makedirs("logs", exist_ok=True)
    logf = os.path.abspath(f"logs/replicate_post_{rid}.log")
    try:
        man, _ = VT.manifest(A.PAT, rid)
        folder = os.path.abspath(f"replicate_post_{rid}")
        files = VT.download(A.PAT, rid, folder)
    except Exception as e:
        set_status(it, "failed", error=f"vault: {type(e).__name__}")
        job["status"] = "failed"
        A.save_state(st)
        A.say(f"⚠️ Replicate: the videos couldn't be fetched ({type(e).__name__}) — nothing posted.")
        return
    for ck in set(v["channel"] for v in man["videos"]):
        D.QUICK.ensure_reels(ck, logf)
    edits = it.get("texts") or {}
    m = {"topic": man["topic"], "channels": man["channels"], "videos": []}
    for v in man["videos"]:
        t = edits.get(v["lang"]) or {}
        m["videos"].append({**v, "video": files[v["file"]], "title": t.get("title") or v.get("title"),
                            "description": t.get("description") or v.get("description", "")})
    meta = {"source_link": it["link"], "replicate_id": rid, "source_platform": it.get("platform"),
            "replicate_where": it.get("where")}
    if it.get("skip_youtube"):                            # a post that failed only on Instagram/Facebook: never a second copy on YouTube
        m["videos"] = [{**v, "skip_youtube": True} for v in m["videos"]]
    if it.get("went_viral"):                              # 🎭 an avatar trial that went viral: YouTube + Facebook
        m["videos"] = [{**v, "version": "normal", "viral": True} for v in m["videos"]]
    done, failed, skipped = D.QUICK.post_all(st, jid, m, logf, kind=KIND, meta_extra=meta)
    if not (done and any(v.get("watch") for v in man["videos"]) and not it.get("went_viral")):      # a watched trial's video waits 48 h
        VT.delete(A.PAT, rid)                             # no automatic retries: the videos are gone either way
    set_status(it, "posted" if done else "failed", posted=done, post_failed=failed, posted_at=A.iso())
    _index(st, it)
    A.save_state(st)


# ── ticks (every bot run) ─────────────────────────────────────────────────────────────────────────────────────
def tick(st):
    """laptop status changes → messages; post-later items that are due; the daily digest. Returns ('post', jid)|None."""
    r = R(st)
    s = None
    for rid, x in list(r["items"].items()):
        if x.get("status") in ("skipped", "failed", "posted") and A.now() - A.parse_iso(x.get("t") or A.iso()) > timedelta(days=8):
            r["items"].pop(rid, None)
            continue
        if x.get("where") not in ("laptop", "runner") or x.get("status") not in ("laptop", "rendering", "waiting_claude", "post_approved"):
            continue
        it = store().item(rid)
        if not it:
            continue
        told = x.get("told") or {}
        if it["status"] != x["status"]:
            x["status"] = it["status"]
            if it["status"] == "rendering":
                A.say(f"💻 The laptop started: {(it.get('brief') or {}).get('topic') or it['link']}")
            elif it["status"] == "waiting_claude":
                A.say("⏳ Claude usage limit reached on the laptop — I'll retry after it resets"
                      + (f" ({it['claude_reset']})" if it.get("claude_reset") else "") + ". Never switching to the API.")
            elif it["status"] == "preview":
                man, _ = VT.manifest(A.PAT, rid)
                if man:
                    if it.get("autopost") and it.get("why"):
                        A.say("👀 Made, but not posted — please look:\n" + "\n".join(f"• {w[:200]}" for w in it["why"][:5]))
                    x["buttons"] = bool(send_preview(it, man))
            elif it["status"] == "failed" and x.get("where") == "runner":
                D.ask_buttons(f"⚠️ \"{(it.get('brief') or {}).get('topic') or it['link']}\" wasn't made: {it.get('error', '?')[:200]}",
                              [[("🔁 Try again", f"rp:g{'a' if it.get('autopost') else ''}:{rid}"), ("Skip", f"rp:s:{rid}")]])
            elif it["status"] == "failed":
                A.say(f"⚠️ The laptop couldn't make it: {it.get('error', '?')[:200]}")
            elif it["status"] == "posted":
                A.say("✅ Scheduled in the What If calendar: " + str(it.get("scheduled", ""))[:200])
            elif it["status"] == "post_queued":
                pass
        if x.get("where") == "runner" and it["status"] == "rendering" and A.now() - A.parse_iso(it.get("runner_t") or it["created"]) > timedelta(hours=5):
            set_status(it, "failed", error="no answer from GitHub after 5 hours")
            _index(st, it)
            A.say(f"⚠️ \"{(it.get('brief') or {}).get('topic') or it['link']}\" wasn't made: GitHub gave no answer in 5 hours.")
            continue
        if it["status"] == "laptop":
            waited = A.now() - A.parse_iso(it.get("laptop_t") or it["created"])
            s = s or store().settings()
            if waited > timedelta(minutes=LAPTOP_TELL_MIN) and not told.get("closed"):
                told["closed"] = A.iso()
                rows = [[("Do it on GitHub instead", f"rp:g:{rid}")]] if it.get("kind") not in LAPTOP_ONLY else [[("Skip", f"rp:s:{rid}")]]
                D.ask_buttons("⏳ Waiting for your laptop (Newsdesk closed).", rows)
            elif told.get("closed") and A.now() - A.parse_iso(told["closed"]) > timedelta(hours=s["laptop_wait_ask_h"]) \
                    and not told.get("asked12"):
                told["asked12"] = A.iso()
                rows = [[("Keep waiting", f"rp:w:{rid}")] + ([("GitHub instead", f"rp:g:{rid}")] if it.get("kind") not in LAPTOP_ONLY else []),
                        [("Skip", f"rp:s:{rid}")]]
                D.ask_buttons(f"⏳ Still waiting for the laptop after {s['laptop_wait_ask_h']} h: "
                              f"{(it.get('brief') or {}).get('topic') or it['link']}", rows)
        x["told"] = told
    for rid, x in list(r["items"].items()):                     # previews whose buttons didn't reach Telegram
        if x.get("status") == "preview" and not x.get("buttons"):
            it = store().item(rid)
            if it and it.get("status") == "preview":
                x["buttons"] = send_buttons(rid, f"🔁 {(it.get('brief') or {}).get('topic') or it['link']} — post it?")
    for rid, x in list(r["items"].items()):                     # a post / render job that crashed (no auto retry)
        if x.get("status") not in ("posting", "github", "rendering") or x.get("where") in ("laptop", "runner") and x["status"] == "rendering":
            continue
        it = store().item(rid)
        job = (st.get("jobs") or {}).get((it or {}).get("job") or "", {})
        if not it or it.get("status") != x["status"] or job.get("status") not in ("making", "posting", "queued"):
            continue
        if A.now() - A.parse_iso(job.get("t") or A.iso()) < timedelta(minutes=20) or job.get("status") == "queued":
            continue                                             # still running / about to run
        job["status"] = "failed"
        topic = (it.get("brief") or {}).get("topic") or it["link"]
        if it["status"] == "posting":
            set_status(it, "preview", error="post job stopped")
            _index(st, it)
            A.say(f"⚠️ Posting \"{topic}\" stopped with an error before it finished. Check your channels: if it isn't "
                  "there, tap ✅ Post again (nothing is retried by itself).")
            x["buttons"] = send_buttons(rid, "Post it?")
        else:
            set_status(it, "choosing", error="render job stopped")
            _index(st, it)
            D.ask_buttons(f"⚠️ Making \"{topic}\" on GitHub stopped with an error — nothing was made.",
                          [[("🔁 Try again on GitHub", f"rp:g:{rid}"), ("💻 Laptop", f"rp:l:{rid}"), ("Skip", f"rp:s:{rid}")]])
    # items whose time has come
    got = due_posts(st)
    if got:
        return got
    viral_due(st)
    return None


# ── 🔥 Viral ──────────────────────────────────────────────────────────────────────────────────────────────────
def viral_due(st):
    s = store().settings()
    now = A.now().astimezone(A.SYD)
    today = now.strftime("%Y-%m-%d")
    if not s.get("digest") or R(st).get("digest_day") == today or now.hour < int(s["digest_hour_sydney"]) or now.hour > 22:
        return
    retry = R(st).get("digest_retry")
    if retry and A.parse_iso(retry) > A.now():
        return
    if viral(st) == "limit":                                    # Instagram's hourly limit: try again in an hour
        R(st)["digest_retry"] = A.iso(A.now() + timedelta(minutes=65))
        return
    R(st)["digest_day"] = today
    for rid, x in R(st)["items"].items():                       # "Tomorrow" items come back now
        if x.get("status") == "tomorrow":
            it = store().item(rid)
            if it and it.get("tomorrow", "9999") <= today:
                set_status(it, "choosing")
                _index(st, it)
                choice(st, it)


def viral(st, dry=False):
    tok, ig = os.environ.get("INSTAGRAM_TOKEN", ""), RD._ig_id()
    if not (tok and ig):
        A.say("🔥 Viral: no Instagram login here.")
        return
    s = store().settings()
    med = store().get(f"{SR.DIR}/medians.json", {}) or {}
    cands, cache, failed = DG.collect(_watch(), tok, ig, med, log=A.log)
    if any("hourly limit" in f for f in failed) and len(cache) < 10:
        A.say("🔥 Viral: Instagram's hourly request limit is reached (it's shared with posting) — I'll try again in an hour.")
        return "limit"
    index = {}                                                    # reel code → account (for links Fer sends)
    for u, acc in cache.items():
        for m in acc.get("media", []):
            got = LK.clean(m.get("permalink") or "")
            if got:
                index[got[2]] = u
    store().put(f"{SR.DIR}/medians.json", med)                     # (also in a dry run: caches only)
    store().put(f"{SR.DIR}/viral_index.json", index)
    seen = {(store().get(path) or {}).get("link") for name, path in store().inbox_list()[-60:]}
    for c in cands:
        c["link"] = (LK.clean(c["link"]) or (0, c["link"]))[1]
    recent = _recent_topics() + [p.get("topic", "") for p in st.get("quick_posted", [])[-40:]]
    news, wi = DG.pick(cands, seen, recent, s["digest_news"], s["digest_whatif"], s["min_lift"], log=A.log)
    R(st)["digest"] = {str(i + 1): {"link": c["link"], "account": c["account"], "topic": c["topic"],
                                    "kind": "whatif" if c["group"] == "whatif" else "news"}
                       for i, c in enumerate(news + wi)}
    lim = {"news_per_day": s["news_per_day"], "whatif_per_day": s["whatif_per_day"]}
    text, rows = DG.message(news, wi, counts(st), lim, failed, dry)
    if rows:
        text += "\n📰 News: one tap and it's made on GitHub and posted by itself. 🤯 What If: I ask first."
    D.ask_buttons(text, rows) if rows else A.say(text)


def digest_tap(st, act, n, msg):
    d = (R(st).get("digest") or {}).get(n)
    if not d:
        A.say("⌛ That digest has expired.")
        return None
    if act == "s":
        A.say(f"⏭️ Skipped {n}.")
        return None
    return new_item(st, d["link"] + f" @{d['account']}", ask=False, onetap=d.get("topic") or "the reel")


def watch_cmd(st, text):
    m = re.match(r"^\s*(?:➕\s*)?(watch|unwatch|➖)\s+@?([A-Za-z0-9._]{2,30})(?:\s+(\w+))?", text, re.I)
    if not m:
        return False
    verb, user, group = m.group(1).lower(), m.group(2).lower(), (m.group(3) or "world").lower()
    w = _watch()
    if verb == "watch":
        try:
            ok = RD.ig_account(user, os.environ.get("INSTAGRAM_TOKEN", ""), RD._ig_id(), n=1)
        except RD.RateLimited:
            A.say("⏳ Instagram's hourly limit is reached — send it again in an hour.")
            return True
        if not ok:
            A.say(f"⚠️ @{user} isn't readable (not a business/creator account, or the name is wrong) — not added.")
            return True
        w.setdefault(group, [])
        if user not in w[group]:
            w[group].append(user)
        A.say(f"➕ Watching @{user} ({group}).")
    else:
        for g in w.values():
            if user in g:
                g.remove(user)
        A.say(f"➖ Not watching @{user} any more.")
    store().put(f"{SR.DIR}/watchlist.json", w)
    return True


# ── routing (called from desk.route) ──────────────────────────────────────────────────────────────────────────
def route_text(st, t, obj, f):
    """None = handled; False = not mine."""
    if t in (MENU_TEXT, "/replicate"):
        return begin(st)
    if t in LONG_TEXTS:
        return begin_long(st)
    if t in (VIRAL_TEXT, "/viral", "/trends", "trends"):
        A.say("🔥 Reading the watched accounts… (a minute)")
        viral(st, dry=t.endswith("dry"))
        return None
    if t.lower() in ("/viral dry", "viral dry"):
        viral(st, dry=True)
        return None
    if re.match(r"^\s*(➕\s*)?(watch|unwatch)\s+@", t, re.I):
        return None if watch_cmd(st, t) else False
    if f and f.get("flow") == "replicate" and f.get("step") == "about" and LK.find(t):   # (not in ✍️ Edit text:
                                                                                             # a description may hold a link)
        old = store().item(f.get("rid"))                       # a NEW reel link while I was asking: start fresh
        if old and old.get("status") == "asking":
            set_status(old, "skipped", error="replaced by a new link")
            _index(st, old)
        st.pop("desk", None)
        f = None
    if f and f.get("flow") == "replicate":
        if f.get("step") == "long_link":
            got = LK.find(t, long=True)
            if not got or got[0] != "youtube_long":
                A.say("That isn't a long YouTube video link (youtube.com/watch… or youtu.be/…) — send it again, or ✖ Cancel.")
                return None
            st.pop("desk", None)
            new_item(st, t, ask=False, long=True)
            return None
        if f.get("step") == "link":
            if not LK.find(t):
                A.say("That isn't an Instagram, YouTube Shorts or TikTok reel link — send it again, or ✖ Cancel.")
                return None
            st.pop("desk", None)
            new_item(st, t, ask=False)
            return None
        if f.get("step") == "about":
            if t.lower() in ("skip", "/skip"):
                st.pop("desk", None)
                it = store().item(f.get("rid"))
                return skip_question(st, it) if it else None
            return got_about(st, f, obj, t)
        if f.get("step") == "edit":
            return got_edit(st, f, t)
    if not f and LK.find(t):                                   # a reel link at any time
        new_item(st, t, ask=True)
        return None
    return False


def route_photo(st, obj, f):
    if f and f.get("flow") == "replicate" and f.get("step") == "about":
        return got_about(st, f, obj, obj.get("caption") or "")
    return False
