"""
desk_record.py — 🎥 RECORD: short videos of Fer talking about the news, recorded by Fer in Spanish and in English.

  🎥 Record → 5 of today's top stories (the day files the daily videos use) or ✍️ My own topic
            → 🇪🇸 ES only · 🇬🇧 EN only · Both → the scripts (Gemini; Claude when asked or if Gemini fails),
              each 40–60 s, with a code (R0012) → 📜 Teleprompter (the page, scripts in the link's #fragment)
              · 📋 Copy scripts (plain text, for a floating teleprompter app)
  Videos come back by: the page's share sheet (≤ 20 MB) · Drive › Newsdesk Record (checked every ~10 min)
            · sending a video to this chat. Each one → a post job: 9:16, subtitles, layout (record_video.py)
            → preview → accounts ✅/⬜ · 🤖 Post automatically / 📲 Send to my phone → ✅ Post · ✖ Cancel · ↺ Re-record
  If only one language arrives it can be posted alone; one reminder after REMIND_H hours for the other.

Scripts, facts and codes live in the bot state (private news-metrics, alerts-state) and in news-metrics
record_scripts/; never in this public repo. Public-log rule: only short status lines, no script text, no names.
Button codes: rc:<what>:… (bot job), rv:<job>:<n>:… (the preview in the post job).
"""
import base64
import glob
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
import zlib
from datetime import datetime, timedelta

import yaml

A = None                                     # alerts module
D = None                                     # desk module
MENU_TEXT = "🎥 Record"
PAGE_URL = (os.environ.get("RECORD_PAGE_URL") or "https://fervaldies.github.io/world_news/record/").strip()
GCLIENT = (os.environ.get("RECORD_GOOGLE_CLIENT_ID") or "").strip()      # OAuth client ID (public by design)
TG_MAX = 20 * 1000 * 1000                    # bots can download files up to 20 MB
TG_SEND_MAX = 49 * 1000 * 1000               # bots can send files up to 50 MB
REMIND_H = float(os.environ.get("RECORD_REMIND_H") or 4)
DRIVE_EVERY_MIN = 9
KEEP_DAYS = 21
STATS_EVERY_H = 20                                          # design results refreshed from news-metrics about daily
STATS_MIN_AGE_D = 3                                         # a post counts once it is 3 days old (views settled)
REGION = {"australia": "AUS", "europe": "EUROPE", "world": "WORLD"}
LANG_NAME = {"es": "🇪🇸 ES", "en": "🇬🇧 EN"}
WORDS = {"es": (110, 155), "en": (95, 145)}                  # 40–60 s read aloud
WPS = {"es": 2.7, "en": 2.5}
CODE_RE = re.compile(r"\b(R\d{4})(?:[_\- ]?(es|en))?\b", re.I)


def CH(ck):
    return D.CH.get(ck, ck)


def flag(ck):
    return CH(ck).split()[0]


# ── small helpers ────────────────────────────────────────────────────────────
def markup(rows):
    """rows of (label, data); data starting with http becomes a link button."""
    return {"inline_keyboard": [[({"text": t, "url": d} if d.startswith("http") else {"text": t, "callback_data": d})
                                 for t, d in row] for row in rows]}


def send(text, rows=None):
    p = {"chat_id": A.CHAT, "text": text[:4000], "disable_web_page_preview": True}
    if rows:
        p["reply_markup"] = markup(rows)
    return A.tg("sendMessage", **p)


def edit(mid, text=None, rows=None):
    if not mid:
        return
    if text is None:
        A.tg("editMessageReplyMarkup", chat_id=A.CHAT, message_id=mid, reply_markup=markup(rows or []))
    else:
        A.tg("editMessageText", chat_id=A.CHAT, message_id=mid, text=text[:4000], disable_web_page_preview=True,
             reply_markup=markup(rows or []))


def records(st):
    return st.setdefault("records", {})


def new_code(st):
    n = int(st.get("record_seq") or 0) + 1
    while f"R{n % 10000:04d}" in records(st):
        n += 1
    st["record_seq"] = n
    return f"R{n % 10000:04d}"


def word_count(lines):
    return len(" ".join(lines).split())


def secs(lines, lang):
    return round(word_count(lines) / WPS.get(lang, 2.5))


def teleprompter_url(rec, langs=None, rerecord=False):
    """The page with the scripts in the #fragment (never sent to any server): deflate + base64url JSON."""
    langs = [l for l in (langs or rec["langs"]) if rec["scripts"].get(l)]
    payload = {"v": 1, "c": rec["code"], "l": langs, "t": {l: rec["titles"].get(l, "") for l in langs},
               "s": {l: "\n".join(rec["scripts"][l]) for l in langs}}
    if GCLIENT:
        payload["g"] = GCLIENT
    if rerecord:
        payload["r"] = 1
    c = zlib.compressobj(9, zlib.DEFLATED, -15)
    raw = c.compress(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()) + c.flush()
    return PAGE_URL + "#" + base64.urlsafe_b64encode(raw).decode().rstrip("=")


# ── 1. the menu option ───────────────────────────────────────────────────────
def today_stories(n=5):
    """Today's top stories from the three day files (the same sources the daily videos use), round robin."""
    day = datetime.now(A.SYD)
    per = {}
    for ck in ("world", "australia", "europe"):
        for back in (0, 1):                                  # today's file; yesterday's if today's isn't there yet
            d = day - timedelta(days=back)
            url = f"https://raw.githubusercontent.com/{A.OWNER}/{D.NEWS_REPO[ck]}/main/{d:%A}NewsEN.yml"
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "news-alerts"}),
                                            timeout=20) as r:
                    y = yaml.safe_load(r.read().decode("utf-8")) or {}
            except Exception:
                continue
            if str(y.get("date", "")) < (day - timedelta(days=2)).strftime("%Y-%m-%d"):
                continue
            per[ck] = [{"channel": ck, "title": str(it.get("title", "")).strip(), "source": str(it.get("source", "")),
                        "url": str(it.get("url", ""))} for it in (y.get("news") or []) if (it or {}).get("title")]
            break
    out, i = [], 0
    while len(out) < n and any(i < len(v) for v in per.values()):
        for ck in ("world", "australia", "europe"):
            if i < len(per.get(ck, [])) and len(out) < n:
                out.append(per[ck][i])
        i += 1
    return out


def begin(st):
    f = D.start_flow(st, "record", step="pick")
    try:
        f["stories"] = today_stories()
    except Exception as e:
        A.log(f"Record: stories not read ({type(e).__name__})")
        f["stories"] = []
    lines = [f"{i + 1}. {flag(s['channel'])} {s['title']} — {s['source']}" for i, s in enumerate(f["stories"])]
    rows = [[(f"{i + 1}. {flag(s['channel'])} {s['title']}"[:60], f"rc:s:{i}")] for i, s in enumerate(f["stories"])]
    rows += [[("✍️ My own topic", "rc:own")], [("✖ Cancel", "x:cancel")]]
    m = send("🎥 Record — what will you talk about?\n\n" + ("\n".join(lines) if lines else
             "(today's stories couldn't be read — type your own topic)"), rows)
    f["msg"] = (m or {}).get("message_id")
    return None


def lang_rows():
    return [[("🇪🇸 ES only", "rc:l:es"), ("🇬🇧 EN only", "rc:l:en"), ("Both", "rc:l:both")], [("✖ Cancel", "x:cancel")]]


def got_topic(st, f, t):
    f["topic"], f["story"], f["step"] = t.strip(), None, "langs"
    m = send(f"🎥 “{f['topic']}” — which languages will you record?", lang_rows())
    f["msg"] = (m or {}).get("message_id")
    return None


def tap(st, parts, msg):
    """rc:… taps (bot job). rv:… here = a preview whose post job has ended."""
    if parts[0] == "rv":
        A.drop_buttons(msg)
        A.say("⌛ That preview has expired — nothing was posted. Send the take again, or use 🔁 on its message.")
        return None
    what = parts[1] if len(parts) > 1 else ""
    mid = (msg or {}).get("message_id")
    if what in ("cp", "tp", "rw", "again", "rem"):                     # on a saved record (no open flow needed)
        rec = records(st).get(parts[2]) if len(parts) > 2 else None
        if not rec:
            A.say("⌛ That record code isn't saved any more — start again with 🎥 Record.")
            return None
        if what == "cp":
            return copy_scripts(rec)
        if what == "tp":
            return send_teleprompter(rec, parts[3:4] or None)
        if what == "rw":
            A.drop_buttons(msg)
            return write(st, {"topic": rec["topic"], "story": rec.get("story"), "langs": rec["langs"]}, "claude",
                         code=rec["code"])
        if what == "again":                                             # make the preview again (after a timeout)
            A.drop_buttons(msg)
            lang = parts[3]
            src = (rec.get("src") or {}).get(lang)
            if not src:
                A.say("⚠️ I don't have that take any more — send it again.")
                return None
            return queue(st, [{"code": rec["code"], "lang": lang, "src": src, "name": f"{rec['code']}_{lang}"}],
                         f"🔁 Making the {rec['code']}_{lang} preview again")
    f = D.flow(st)
    if not f or f.get("flow") != "record":
        A.drop_buttons(msg)
        A.say("⌛ That choice has expired — start again with 🎥 Record.")
        return None
    if what == "s" and f.get("step") == "pick":
        s = (f.get("stories") or [])[int(parts[2])]
        f["topic"], f["story"], f["step"] = s["title"], s, "langs"
        edit(mid, f"🎥 {flag(s['channel'])} {s['title']} — {s['source']}\n\nWhich languages will you record?", lang_rows())
        return None
    if what == "own":
        f["step"] = "topic"
        A.drop_buttons(msg)
        A.say("✍️ Type your topic (a few words, or paste a headline).")
        return None
    if what == "l" and f.get("step") == "langs":
        f["langs"] = ["es", "en"] if parts[2] == "both" else [parts[2]]
        A.drop_buttons(msg)
        st.pop("desk", None)
        return write(st, f, "gemini")
    return None


# ── 2. the scripts ───────────────────────────────────────────────────────────
def system_text(langs):
    want = {"es": "Spanish as spoken in Spain (natural, not a translation; numbers in Spanish format: 3.200; 2,5 %; "
                  "12.000 millones)",
            "en": "natural spoken English written for English speakers from scratch (NOT a translation of the Spanish; "
                  "its own wording and rhythm)"}
    lw = "; ".join(f"{l.upper()} {WORDS[l][0]}–{WORDS[l][1]} words" for l in langs)
    blocks = ",\n".join(f'  "{l}": {{"title": "<topic title, 3–6 words>", "script": ["<line>", "..."], '
                        f'"description": "<1–2 sentences for YouTube/Instagram>", "hashtags": ["#..", "#..", "#.."]}}'
                        for l in langs)
    return (
        "You write the script that a news presenter reads aloud on camera for a 40–60 second vertical news video on "
        "his channels (Australia News, World News, Europe News). He reads it from a teleprompter.\n"
        "FACTS: use ONLY facts from the articles given below or from established news outlets you find with search. "
        "Every fact must be about THIS story (the headline); ignore other news that appears on the same page. "
        "Never invent, estimate or round a number differently from the source. Choose 2 or 3 key facts, each with an "
        "exact number as reported. Name the main source ONCE in the script (\"según Reuters\" / \"Reuters reports\"). "
        "If something isn't confirmed, say so. Add no detail the sources don't give.\n"
        "SHAPE (every language): line 1 is the hook (max 8 words: the most surprising fact, or a sharp question); then "
        "the 2–3 facts; one line on why it matters; then END with two lines: (1) a question for viewers about THIS story "
        "(specific, easy to answer, not generic), (2) a short invitation to comment that fits the story, e.g. \"Leave "
        "your comments and let us know what you think\" / \"Déjanoslo en los comentarios\" — natural in each language "
        "and worded differently each time, not always the same phrase. "
        "Short lines of 3–8 words, one phrase per line, easy to read on a teleprompter. Plain words, no jargon, no "
        "emojis, no hashtags, no stage directions. Numbers in digits. Neutral: no opinions of his own.\n"
        f"LENGTH: {lw} (about 14–22 short lines) — count them.\nLanguages: " + "; ".join(f"{l.upper()} = {want[l]}" for l in langs) + ".\n"
        "Region: australia = it happens in or mainly affects Australia; europe = a European country or the EU; "
        "world = anything else. fits = every channel whose audience it also clearly matters to.\n"
        "Reply with JSON only, no code fences:\n"
        '{"region": "australia|europe|world", "fits": ["world", "..."], "source": "<main source, e.g. Reuters>", '
        '"facts": [{"fact": "<fact in English, with the number>", "number": "<the number as reported>", '
        '"source": "<outlet>"}],\n' + blocks + "}")


STOP = set("the a an of in on at to for and or with from by as is are was were be been has have had it its this that "
           "after over into than more about how why what who new says said".split())


def keywords(topic, n=5):
    w = [x for x in re.findall(r"[A-Za-zÀ-ÿ0-9']+", topic) if x.lower() not in STOP and len(x) > 2]
    return " ".join(w[:n])


def article_text(url, limit=5000):
    """The story's own article (from the day file): its paragraphs as plain text, or ''."""
    if not str(url).startswith("http"):
        return ""
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                                                                 "(KHTML, like Gecko) Chrome/126 Safari/537.36"})
        with urllib.request.urlopen(req, timeout=20) as r:
            html = r.read(2_000_000).decode("utf-8", "ignore")
    except Exception:
        return ""
    import html as H
    paras = [H.unescape(re.sub(r"<[^>]+>", "", p_)).strip() for p_ in re.findall(r"<p\b[^>]*>(.*?)</p>", html, re.S | re.I)]
    paras = [re.sub(r"\s+", " ", p_) for p_ in paras if len(p_.split()) >= 8]
    return "\n".join(paras)[:limit]


def sources(topic, story):
    """What the writer may use: the story's article + the newest GNews articles (short keyword query)."""
    out, n_art = [], 0
    body = article_text((story or {}).get("url", ""))
    if body:
        out.append(f"ARTICLE ({story.get('source', '')}, {story.get('url', '')}):\n{body}")
    arts = []
    for q in (keywords(topic, 5), keywords(topic, 3)):
        if not q:
            continue
        try:
            arts = A.gnews("search", q=q, sortby="publishedAt")
        except Exception as e:
            A.log(f"GNews (record): {type(e).__name__}")
            break
        if arts:
            break
    for a in arts[:8]:
        out.append(f"- {a.get('publishedAt', '')[:10]} · {(a.get('source') or {}).get('name', '')}: {a.get('title', '')} — "
                   f"{a.get('description', '')}")
        n_art += 1
    return "\n".join(out), bool(body), n_art


def parse_scripts(out, story, langs):
    j = A.json_from(re.sub(r"</?cite\b[^>]*>", "", out))
    y = {"region": j.get("region") if j.get("region") in REGION else "world", "fits": [c for c in j.get("fits") or []
                                                                                       if c in REGION],
         "source": str(j.get("source") or (story or {}).get("source") or "").strip()[:40],
         "facts": [x for x in j.get("facts") or [] if isinstance(x, dict)][:4], "scripts": {}, "titles": {},
         "desc": {}, "tags": {}}
    for l in langs:
        b = j.get(l) or {}
        lines = [re.sub(r"\s+", " ", str(x)).strip() for x in b.get("script") or [] if str(x).strip()]
        if len(lines) < 5 or not b.get("title"):
            raise ValueError(f"the {l.upper()} script is missing or too short")
        y["scripts"][l], y["titles"][l] = lines, str(b["title"]).strip()[:70]
        y["desc"][l] = str(b.get("description") or "").strip()[:500]
        y["tags"][l] = [("#" + str(t).lstrip("#")).replace(" ", "") for t in b.get("hashtags") or [] if str(t).strip()][:6]
    return y


def write_scripts(topic, story, langs, prefer="gemini"):
    material, has_article, n_art = sources(topic, story)
    user = f"Topic: {topic}\nToday's date: {D.date_texts()[0]}."
    if story:
        user += f"\nToday's headline: {story['title']} ({story.get('source', '')})"
    user += ("\n\nSOURCES (use only these facts, and what search finds in established outlets):\n" + material
             if material else "\n\n(No articles could be read: use search; if you find nothing, keep to the headline.)")
    system = system_text(langs)
    out, who = A.ask(user, system, search=True, prefer=prefer, max_tokens=3000)
    y = parse_scripts(out, story, langs)
    off = {l: word_count(y["scripts"][l]) for l in langs
           if not 0.85 * WORDS[l][0] <= word_count(y["scripts"][l]) <= 1.15 * WORDS[l][1]}
    if off:                                                    # one retry with the length feedback
        fb = "; ".join(f"{l.upper()} has {n} words but must have {WORDS[l][0]}–{WORDS[l][1]}" for l, n in off.items())
        try:
            out2, who = A.ask(user + f"\n\nYour previous answer:\n{out}\n\nFix this: {fb}. Keep the facts exact and "
                              "only from the sources; for more length, add context the sources give (who, where, when, "
                              "what happens next). Reply with the same JSON only, nothing else.", system, search=False, prefer=who, max_tokens=3000)
            y = parse_scripts(out2, story, langs)
        except Exception as e:
            A.log(f"Record: length retry failed ({type(e).__name__})")
    y["thin"] = not has_article and not n_art
    return y, who


def nums(text):
    """Numbers in a text: 150,000 / 150.000 → 150000; 2,5 / 2.5 → 2.5."""
    out = []
    for m in re.findall(r"\d[\d.,]*", str(text)):
        m = m.rstrip(".,")
        if re.fullmatch(r"\d{1,3}([.,]\d{3})+", m):
            m = re.sub(r"[.,]", "", m)
        try:
            out.append(float(m.replace(",", ".")))
        except ValueError:
            pass
    return out


def check(y, langs):
    """Warnings for the preview (the script is still shown)."""
    warn = []
    fact_nums = [v for x in y["facts"] for v in nums(f"{x.get('fact', '')} {x.get('number', '')}")]
    if sum(1 for x in y["facts"] if nums(f"{x.get('fact', '')} {x.get('number', '')}")) < 2:
        warn.append("Fewer than 2 facts with a number — try ✍️ Rewrite with Claude, or add your own")
    for l in langs:
        lines, L = y["scripts"][l], l.upper()
        n = word_count(lines)
        lo, hi = WORDS[l]
        if not lo <= n <= hi:
            warn.append(f"{L}: {n} words (about {secs(lines, l)} s; aim for {lo}–{hi})")
        if len(lines[0].split()) > 10:
            warn.append(f"{L}: the hook (line 1) is long")
        if not any(x.rstrip().endswith("?") for x in lines[-3:]):
            warn.append(f"{L}: no question for viewers at the end")
        if not re.search(r"coment|comment", " ".join(lines[-2:]), re.I):
            warn.append(f"{L}: the last line doesn't invite comments")
        long_ = [x for x in lines if len(x.split()) > 10]
        if long_:
            warn.append(f"{L}: {len(long_)} line(s) over 10 words")
        txt = " ".join(lines)
        src = y.get("source") or ""
        if src and txt.lower().count(src.lower()) != 1:
            warn.append(f"{L}: the source “{src}” is named {txt.lower().count(src.lower())} times (once is the rule)")
        for x in nums(txt):
            if 1990 <= x <= 2100 or any(abs(x - v) < 0.051 or abs(x - v) / max(abs(v), 1) < 0.001 for v in fact_nums):
                continue
            warn.append(f"{L}: the number {x:g} isn't in the facts — check it")
    return warn


def write(st, f, prefer, code=None):
    langs, topic = f["langs"], f["topic"]
    A.say(f"✍️ Writing your script{'s' if len(langs) > 1 else ''}{' with Claude' if prefer == 'claude' else ''}… "
          "(about a minute)")
    try:
        y, who = write_scripts(topic, f.get("story"), langs, prefer)
    except Exception as e:
        A.log(f"Record: script failed ({type(e).__name__})")
        try:                                                         # the other writer once
            y, who = write_scripts(topic, f.get("story"), langs, "claude" if prefer == "gemini" else "gemini")
        except Exception as e2:
            A.log(f"Record: script failed again ({type(e2).__name__})")
            D.menu("⚠️ Couldn't write the scripts (the AI didn't answer usefully). Try 🎥 Record again, or another topic.")
            return None
    code = code or new_code(st)
    rec = records(st).get(code) or {}
    rec.update({"code": code, "t": A.iso(), "topic": topic, "story": f.get("story"), "langs": langs,
                "channel": y["region"], "fits": y["fits"], "source": y["source"], "facts": y["facts"],
                "scripts": y["scripts"], "titles": y["titles"], "desc": y["desc"], "tags": y["tags"],
                "writer": who})
    rec.setdefault("got", {})
    rec.setdefault("src", {})
    records(st)[code] = rec
    save_script_file(rec)
    warn = check(y, langs)
    if y.get("thin"):
        warn.insert(0, "Only the headline could be read (no article, no GNews) — check every fact")
    for l in langs:
        send(f"{LANG_NAME[l]} {code}_{l} · {rec['titles'][l]} · {word_count(rec['scripts'][l])} words ≈ "
             f"{secs(rec['scripts'][l], l)} s\n\n" + "\n".join(rec["scripts"][l]))
    facts = "\n".join(f"• {x.get('fact', '')} ({x.get('source', '')})" for x in rec["facts"])
    send(f"🎥 {code} · {flag(rec['channel'])} {REGION[rec['channel']]} · written by {who.capitalize()}\n"
         f"Source: {rec['source'] or '—'}\nFacts used:\n{facts or '—'}"
         + ("\n\n⚠️ " + "\n⚠️ ".join(warn[:8]) if warn else "")
         + f"\n\nRecord in the 📜 Teleprompter, or copy the scripts for your own app. Name the files {code}_es / "
           f"{code}_en if you send them yourself.",
         [[("📜 Teleprompter", teleprompter_url(rec)), ("📋 Copy scripts", f"rc:cp:{code}")],
          [("✍️ Rewrite with Claude", f"rc:rw:{code}")]])
    A.log(f"Record: scripts written ({'+'.join(langs)})")
    D.menu("Record when you're ready — the videos come back here to approve.")
    return None


def copy_scripts(rec):
    for l in rec["langs"]:
        A.tg("sendMessage", chat_id=A.CHAT, text=f"{LANG_NAME[l]} {rec['code']}_{l} — copy the next message:")
        A.tg("sendMessage", chat_id=A.CHAT, text="\n".join(rec["scripts"][l])[:4000])
    A.say(f"Send the videos here (up to 20 MB) or put them in Drive › Newsdesk Record as {rec['code']}_es.mp4 / "
          f"{rec['code']}_en.mp4.")
    return None


def send_teleprompter(rec, langs=None, note=""):
    url = teleprompter_url(rec, langs, rerecord=bool(langs))
    m = send((note or f"📜 {rec['code']}: open the teleprompter") + " (Chrome works best).",
             [[("📜 Teleprompter" + (f" · {'+'.join(l.upper() for l in langs)}" if langs else ""), url)]])
    if not m:                                                        # a link too long for a button: send it as text
        A.tg("sendMessage", chat_id=A.CHAT, text=url[:4000], disable_web_page_preview=True)
    return None


def save_script_file(rec):
    """A copy of the scripts + facts in the private news-metrics repo (record_scripts/YYYY-MM/<code>.json)."""
    try:
        path = f"record_scripts/{rec['t'][:7]}/{rec['code']}.json"
        body = {"message": f"[skip ci] record script {rec['code']}",
                "content": base64.b64encode(json.dumps({k: v for k, v in rec.items() if k not in ("src",)},
                                                       ensure_ascii=False, indent=1).encode()).decode()}
        try:
            body["sha"] = A.gh("GET", f"/repos/{A.STATE_REPO}/contents/{path}")["sha"]
        except Exception:
            pass
        A.gh("PUT", f"/repos/{A.STATE_REPO}/contents/{path}", body)
    except Exception as e:
        A.log(f"Record: script copy not saved ({type(e).__name__})")


# ── 3. videos arriving (bot job) ─────────────────────────────────────────────
def media_of(m):
    v = m.get("video") or m.get("video_note")
    if not v and (m.get("document") or {}).get("mime_type", "").startswith("video/"):
        v = m["document"]
    return v


def code_lang(*texts):
    for t in texts:
        mm = CODE_RE.search(str(t or ""))
        if mm:
            return mm.group(1).upper(), (mm.group(2) or "").lower() or None
    return None, None


def got_media(st, m):
    """A video sent to the chat."""
    v = media_of(m)
    name = v.get("file_name") or ""
    code, lang = code_lang(name, m.get("caption"))
    if code and code not in records(st):
        code = None
    if not code:                                         # no code: the newest open record, if there is exactly one
        open_ = [r for r in records(st).values() if any(r.get("got", {}).get(l) in (None, "rerecord")
                                                         for l in r["langs"])]
        if len(open_) == 1:
            code = open_[0]["code"]
    if (v.get("file_size") or 0) > TG_MAX:
        nm = f"{code or 'R0000'}_{lang or 'es'}.mp4"
        A.say(f"Too big: upload it to Drive › Newsdesk Record as {nm}" + ("" if code else
              " (use the code the bot gave you with the script)") + ".")
        return None
    label = f"{code or 'video'}" + (f"_{lang}" if lang else "")
    return queue(st, [{"code": code, "lang": lang, "src": {"tg": v["file_id"]}, "name": name or label}],
                 f"📥 Got {label}: processing")


def queue(st, items, note=None):
    tasks = [{"type": "record", "kind": "record", "channel": "record", "lang": it.get("lang") or "", "code": it.get("code"),
              "src": it["src"], "name": it.get("name", ""), "label": f"🎥 {it.get('code') or 'Record'} "
                                                                     f"{(it.get('lang') or '').upper()}".strip()}
             for it in items]
    for it in items:
        rec = records(st).get(it.get("code") or "")
        if rec and it.get("lang"):
            rec["got"][it["lang"]] = "processing"
            rec["src"][it["lang"]] = it["src"]
    jid = D.new_job(st, tasks, "record")
    if note:
        A.say(f"{note} (about 5–8 min) — the preview comes here.")
    return ("post", jid)


def tick(st):
    """Bot run: the Drive folder (every ~10 min), one reminder per record, old records pruned. Returns a job id."""
    now = A.now()
    for code, r in list(records(st).items()):
        if now - A.parse_iso(r.get("t", "")) > timedelta(days=KEEP_DAYS):
            records(st).pop(code, None)
    for r in records(st).values():                         # one reminder: a language still missing after REMIND_H h
        got = r.get("got") or {}
        missing = [l for l in r["langs"] if got.get(l) in (None, "rerecord")]
        if (missing and len(missing) < len(r["langs"]) and not r.get("reminded")
                and now - A.parse_iso(r.get("first_at") or r["t"]) > timedelta(hours=REMIND_H)):
            r["reminded"] = A.iso()
            send(f"⏰ {r['code']} “{r['titles'].get(missing[0], r['topic'])}”: the "
                 f"{' + '.join(l.upper() for l in missing)} take hasn't arrived yet.",
                 [[("📜 Teleprompter", teleprompter_url(r, missing, rerecord=True))]])
    if now - A.parse_iso(st.get("record_stats_at") or "2000-01-01T00:00:00Z") > timedelta(hours=STATS_EVERY_H):
        refresh_design_stats(st)
    last = st.get("record_drive_at")
    if last and now - A.parse_iso(last) < timedelta(minutes=DRIVE_EVERY_MIN):
        return None
    st["record_drive_at"] = A.iso()
    import record_drive as RD
    if not RD.configured():
        return None
    try:
        seen = st.setdefault("drive_seen", [])
        files = RD.new_videos(set(x["id"] for x in seen))
    except Exception as e:
        A.log(f"Record: Drive not read ({type(e).__name__})")
        return None
    st["drive_seen"] = [x for x in seen if now - A.parse_iso(x["t"]) < timedelta(days=KEEP_DAYS)][-300:]
    if not files:
        return None
    items = []
    for fl in files[:6]:
        code, lang = code_lang(fl["name"])
        if code and code not in records(st):
            code = None
        st["drive_seen"].append({"id": fl["id"], "t": A.iso()})
        items.append({"code": code, "lang": lang, "src": {"drive": fl["id"]}, "name": fl["name"]})
        A.say(f"📥 Found {os.path.splitext(fl['name'])[0][:60]} in Drive: processing")
    A.log(f"Record: {len(items)} new in Drive")
    return queue(st, items)[1]


# ── 4–6. the post job: process, preview, ask, post ───────────────────────────
def download(task, path, logf):
    src = task["src"]
    if src.get("tg"):
        info = A.tg("getFile", file_id=src["tg"]) or {}
        if not info.get("file_path"):
            raise RuntimeError("Telegram didn't give the file (over 20 MB?)")
        urllib.request.urlretrieve(f"https://api.telegram.org/file/bot{A.BOT}/{info['file_path']}", path)
        ext = os.path.splitext(info["file_path"])[1] or ".mp4"
    else:
        import record_drive as RD
        RD.download(src["drive"], path)
        ext = os.path.splitext(task.get("name") or "")[1] or ".mp4"
    final = path + ext.lower()
    os.replace(path, final)
    return final


def ensure_reels(ck, logf):
    """reels_<ck>: a light sparse clone of the private reels repo (upload scripts + logos, no videos or music)."""
    d = D.reels_dir(ck)
    if os.path.isfile(os.path.join(d, "upload_youtube.py")):
        return d
    local = os.environ.get("RECORD_LOCAL_REELS")                   # tests: a local copy of the reels repos
    if local:
        subprocess.run(["cp", "-r", os.path.join(local, A.CHANNELS[ck]["repo"]), d], check=True)
        return d
    auth = base64.b64encode(f"x-access-token:{A.PAT}".encode()).decode()
    env = {**os.environ, "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "http.extraHeader",
           "GIT_CONFIG_VALUE_0": f"AUTHORIZATION: basic {auth}", "GIT_TERMINAL_PROMPT": "0"}
    url = f"https://github.com/{A.OWNER}/{A.CHANNELS[ck]['repo']}.git"
    with open(logf, "a") as f:
        for cmd in (["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--no-checkout", url, d],
                    ["git", "-C", d, "sparse-checkout", "set", "--no-cone", "/*.py", "/*.yml", "/*.yaml", "/*.json",
                     "/*.txt", "/sting_*.png"],
                    ["git", "-C", d, "checkout", "-q"]):         # videos and music are never downloaded
            subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=300)
    return d


def accounts_for(rec, lang):
    first = rec.get("channel") or "world"
    out = [first] + [c for c in rec.get("fits") or [] if c != first]
    return [c for c in dict.fromkeys(out) if c in A.CHANNELS and (os.environ.get(f"YT_{c.upper()}_{lang.upper()}") or
                                                                   os.environ.get(f"IG_{c.upper()}_{lang.upper()}") or
                                                                   os.environ.get("RECORD_TEST"))] or [first]


def caption_text(rec, lang):
    q = next((x for x in reversed(rec["scripts"].get(lang) or []) if x.strip().endswith("?")), "")
    src = f"{'Fuente' if lang == 'es' else 'Source'}: {rec['source']}" if rec.get("source") else ""
    title = f"{rec['titles'].get(lang, rec['topic'])} 🎥"
    body = [title, "", rec["desc"].get(lang, "")] + ([src] if src else []) + (["", q + " 👇"] if q else [])
    body += ["", " ".join(rec["tags"].get(lang) or [])]
    return "\n".join(x for x in body if x is not None).strip() + "\n"


def write_post_files(rec, lang, ck, folder, video, dur, style=None):
    os.makedirs(folder, exist_ok=True)
    cap = os.path.join(folder, f"caption_{lang}_record.txt")
    with open(cap, "w", encoding="utf-8") as f:
        f.write(caption_text(rec, lang))
    q = next((x for x in reversed(rec["scripts"].get(lang) or []) if x.strip().endswith("?")), "")
    with open(os.path.join(folder, f"meta_{lang}_record.json"), "w", encoding="utf-8") as f:
        json.dump({"channel": ck, "lang": lang, "kind": "record", "trial": False, "voice": True, "presenter": True,
                   "duration_s": dur, "source": "telegram", "record_code": rec["code"], "topic": rec["topic"],
                   "news_source": rec.get("source", ""), "comment": (q + " 👇") if q else None, "created_at": A.iso(),
                   **(style or {})}, f, ensure_ascii=False)
    return cap


def match_record(st, words, lang):
    """A take without a code: the open record whose script it matches best (≥ 35 % of the script's words)."""
    import record_video as RV
    heard = {RV.norm(w["w"]) for w in words if len(RV.norm(w["w"])) >= 4}
    best, score = None, 0.0
    for r in records(st).values():
        for l, lines in r["scripts"].items():
            if lang and l != lang:
                continue
            sc = {RV.norm(x) for x in " ".join(lines).split() if len(RV.norm(x)) >= 4}
            s = len(sc & heard) / max(1, len(sc))
            if s > score:
                best, score = (r["code"], l), s
    return best if score >= 0.35 else None


def adhoc_record(st, words, lang):
    """A take with no script (any name in Drive, no match): title, region and caption from what was said."""
    said = " ".join(w["w"] for w in words)[:3000]
    out, who = A.ask("A presenter recorded this short news video. From the transcript, return JSON only: "
                     '{"topic": "<2-5 words in English>", "title": "<title in the language spoken, 3-6 words>", '
                     '"region": "australia|europe|world", "fits": ["..."], "source": "<news outlet he names, or empty>", '
                     '"description": "<1-2 sentences in the language spoken>", "hashtags": ["#..", "#..", "#.."]}\n\n'
                     f"Language: {lang}\nTranscript: {said}", max_tokens=600)
    j = A.json_from(out)
    code = new_code(st)
    region = j.get("region") if j.get("region") in REGION else "world"
    rec = {"code": code, "t": A.iso(), "topic": str(j.get("topic") or "My topic"), "story": None, "langs": [lang],
           "channel": region, "fits": [c for c in j.get("fits") or [] if c in REGION], "source": str(j.get("source") or ""),
           "facts": [], "scripts": {lang: []}, "titles": {lang: str(j.get("title") or j.get("topic") or "")[:70]},
           "desc": {lang: str(j.get("description") or "")[:500]},
           "tags": {lang: [("#" + str(t).lstrip("#")).replace(" ", "") for t in j.get("hashtags") or []][:6]},
           "writer": who, "got": {}, "src": {}, "adhoc": True}
    records(st)[code] = rec
    return rec


def make_variant(item, ck, logf):
    """The finished video with this account's logo (rendered once per account)."""
    import record_video as RV
    if ck in item["variants"]:
        return item["variants"][ck]
    rec, lang = item["rec"], item["lang"]
    d = ensure_reels(ck, logf)
    folder = os.path.join(d, f"tg_record_{rec['code']}_{lang}")
    os.makedirs(folder, exist_ok=True)
    out = os.path.join(folder, f"reel_{lang}_record.mp4")
    logo = os.path.join(d, f"sting_{lang}.png")
    t0 = time.time()
    title = rec["titles"].get(lang) or rec["topic"]
    logo = logo if os.path.exists(logo) else None
    try:
        import record_style as RS
        r = RS.render(item["src_path"], out, item["words"], title, rec.get("channel") or "world", logo,
                      rec.get("source", ""), lang, design=item.get("design"), pops=item.get("pops") or [],
                      work=folder, log=logf, zoom="pulse", music=item.get("music"))
    except Exception as e:                                      # the plain look, so a take is never lost
        with open(logf, "a") as f:
            f.write(f"\nrecord_style failed: {type(e).__name__}: {e}\n")
        A.log(f"Record: designed render failed ({type(e).__name__}): plain look used")
        r = RV.render(item["src_path"], out, item["words"], title, REGION.get(rec.get("channel"), "WORLD"),
                      logo, rec.get("source", ""), lang, work=folder, log=logf)
        r["design"] = "00_plain"
        item["design"], item["pop_used"], item["music"] = "00_plain", [], None
    A.log(f"Record: {rec['code']} {lang} rendered for {ck} in {time.time() - t0:.0f} s ({r['design']})")
    used = item.get("pop_used") or []
    cap = write_post_files(rec, lang, ck, folder, out, r["duration"],
                           {"record_design": r["design"], "record_popups": len(used), "record_music": r.get("music"),
                            "record_zoom": r.get("zoom"),
                            "record_photos": [u["photo"] for u in used if u.get("photo")]})
    item["variants"][ck] = (out, cap, r)
    return item["variants"][ck]


def clean_and_hear(raw, lang, script, n, logf):
    """The clean copy of the take (record_align.normalize) and what was heard. Without stable-ts: the old way."""
    import record_video as RV
    try:
        import record_align as RA
        import stable_whisper  # noqa: F401  (the aligner must be there before the clean copy is used)
    except Exception as e:
        with open(logf, "a") as f:
            f.write(f"\nrecord_align not usable ({type(e).__name__}: {e}): old timing\n")
        A.log("Record: forced alignment not available — old timing used")
        heard, lang = RV.transcribe(raw, lang, script, work="record_work")
        return raw, heard, lang, None
    clean = RA.normalize(raw, os.path.abspath(f"record_work/clean_{n}.mp4"), log=logf)
    with open(logf, "a") as f:
        f.write(f"\ntake: {RA.av_info(raw)}\nclean: {RA.av_info(clean)}\n")
    heard, lang = RA.transcribe(clean, lang, "record_work", script)
    return clean, heard, lang, RA


def time_words(RA, src, lang, script, heard, logf):
    """Subtitle words with their times: forced alignment of what was said (script + changes heard)."""
    import record_video as RV
    if RA is None:
        return RV.align(heard, script), {}
    try:
        words, said = RA.timed_words(src, lang, script, heard, work="record_work")
    except Exception as e:
        with open(logf, "a") as f:
            f.write(f"\nforced alignment failed ({type(e).__name__}: {e}): old timing\n")
        A.log(f"Record: forced alignment failed ({type(e).__name__}) — old timing used")
        return RV.align(heard, script), {}
    with open(logf, "a") as f:                                   # the private log (sent to Telegram on failure)
        f.write(f"\nalignment: {json.dumps(said, ensure_ascii=False)}\n")
    A.log(f"Record: {said.get('words')} words timed · heard {int(said.get('coverage', 0) * 100)} % of the script · "
          f"{len(said.get('changes') or [])} changes · {said.get('repaired', 0)} repaired")
    return words, said


def sync_check(RA, item, vid, cap, r, logf):
    """Hears the finished preview again: subtitles more than 0.3 s off in a stretch → moved once and re-rendered;
    still off → said in the preview message (item['sync_text'])."""
    if RA is None:
        item["sync_text"] = "⚠️ Subtitle timing not checked (old timing used)"
        return vid, cap, r
    script = " ".join(item["rec"]["scripts"].get(item["lang"]) or [])
    try:
        t0 = time.time()
        rep = RA.check(vid, item["words"], item["lang"], "record_work", script)
        if not rep["ok"] and rep["off"]:
            words, moved = RA.fix_from_check(item["words"], vid, item["lang"], "record_work")
            if moved:
                item["words"], item["variants"] = words, {}
                vid, cap, r = make_variant(item, item["options"][0], logf)
                rep = RA.check(vid, item["words"], item["lang"], "record_work", script)
                rep["fixed"] = moved
        item["sync"] = rep
        item["sync_text"] = RA.check_text(rep) + (f" (moved {rep['fixed']} words and made it again)" if rep.get("fixed") else "")
        with open(logf, "a") as f:
            f.write(f"\nsubtitle check: {json.dumps(rep, default=float)}\n")
        A.log(f"Record: subtitle check {'ok' if rep['ok'] else 'NOT ok'} in {time.time() - t0:.0f} s")
    except Exception as e:
        item["sync_text"] = f"⚠️ Subtitle timing not checked ({type(e).__name__})"
        A.log(f"Record: subtitle check failed ({type(e).__name__})")
    return vid, cap, r


def control_text(item):
    rec, lang = item["rec"], item["lang"]
    acc = " · ".join(f"{'✅' if c in item['acc'] else '⬜'} {flag(c)} {A.CHANNELS[c]['name']} {lang.upper()}"
                     for c in item["options"])
    how = "🤖 Post automatically" if item["how"] == "auto" else "📲 Send to my phone"
    used = item.get("pop_used") or []
    nph = sum(1 for u in used if u.get("photo"))
    look = (f"🎨 Design: {design_label(item.get('design'))} · {len(used)} pop-ups" + (f" ({nph} photo{'' if nph == 1 else 's'})" if nph else "")
            + " · " + " ".join(u["emoji"] for u in used)
            + "\n🎵 Music: " + (f"{item['music'].replace('_', ' ')} ({item.get('mood') or 'any'} mood)" if item.get("music") else "none"))
    said = item.get("said") or {}
    ch = said.get("changes") or []
    subs = (item.get("sync_text") or "⚠️ Subtitle timing not checked") + (
        "\n✍️ Subtitles show what you said, not the script, in " + str(len(ch)) + " place" + ("" if len(ch) == 1 else "s")
        + ": " + "; ".join(f"“{c['script'] or '—'}” → “{c['said'] or '—'}”" for c in ch[:6]) if ch else "")
    return (f"🎥 {rec['code']}_{lang} · {rec['titles'].get(lang, '')} · {item['dur']:.0f} s\n{look}\n{subs}\n\n"
            f"Caption:\n{caption_text(rec, lang)}\nAccounts: {acc}\nHow: {how}")


def control_rows(jid, n, item):
    p = f"rv:{jid}:{n}"
    rows = [[(f"{'✅' if c in item['acc'] else '⬜'} {flag(c)} {A.CHANNELS[c]['name']}", f"{p}:a:{c}")
             for c in item["options"]]]
    rows.append([(("🔘 " if item["how"] == "auto" else "⚪ ") + "🤖 Post automatically", f"{p}:h:auto"),
                 (("🔘 " if item["how"] == "phone" else "⚪ ") + "📲 Send to my phone", f"{p}:h:phone")])
    rows.append([("✅ Post" if item["how"] == "auto" else "📲 Send", f"{p}:ok"), ("✖ Cancel", f"{p}:no"),
                 ("↺ Re-record", f"{p}:rr")])
    return rows


def already(code, ck, lang):
    """Duplicate guard: the platforms this record code is already posted on (news-metrics records)."""
    try:
        tree = A.gh("GET", f"/repos/{A.STATE_REPO}/git/trees/main?recursive=1").get("tree", [])
    except Exception:
        return set()
    days = {(A.now() - timedelta(days=k)).strftime("%Y-%m-%d") for k in range(KEEP_DAYS)}
    out = set()
    for t in tree:
        p = t["path"]
        if p.startswith("posts/") and "_record_" in p and f"_{ck}_{lang}_" in p and p.split("/")[-1][:10] in days:
            try:
                r = json.loads(base64.b64decode(A.gh("GET", f"/repos/{A.STATE_REPO}/contents/{p}")["content"]))
            except Exception:
                continue
            if r.get("record_code") == code:
                out.add(r.get("platform"))
    return out


def post_one(item, ck, logf):
    """YouTube Short + Instagram/Facebook for one account, with the existing upload scripts. Returns (ok, note)."""
    rec, lang = item["rec"], item["lang"]
    vid, cap, _ = make_variant(item, ck, logf)
    cwd = D.reels_dir(ck)
    have = already(rec["code"], ck, lang)
    env = D.post_env(ck, lang)
    env["YT_TITLE"] = f"{rec['titles'].get(lang, rec['topic'])} 🎥 | {D.NAMES[ck][0 if lang == 'en' else 1]} {flag(ck)} #Shorts"[:100]
    rv, rc = os.path.relpath(vid, cwd), os.path.relpath(cap, cwd)
    yt = "youtube" in have or A.sh(["python", "upload_youtube.py", rv, rc, lang], logf, env, cwd=cwd)
    ig_file = os.path.join(os.path.dirname(rv), f"reel_{lang}_instagram.mp4")
    ig = "instagram" in have or (A.sh(["ffmpeg", "-y", "-loglevel", "error", "-i", rv, "-vf",
                                       "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=30",
                                       "-c:v", "libx264", "-profile:v", "baseline", "-level", "3.0", "-pix_fmt", "yuv420p",
                                       "-b:v", "3500k", "-maxrate", "3500k", "-bufsize", "7000k", "-c:a", "aac", "-b:a",
                                       "128k", "-ar", "44100", "-ac", "2", "-movflags", "+faststart", "-t", "90", ig_file],
                                      logf, cwd=cwd)
                                 and A.sh(["python", "upload_instagram.py", ig_file, rc, lang], logf, env, cwd=cwd))
    note = "" if not have else f" (already on {', '.join(sorted(have))}: not posted twice)"
    A.log(f"Record {ck} {lang}: YouTube {'ok' if yt else 'failed'} · Instagram/Facebook {'ok' if ig else 'failed'}")
    return yt and ig, ("" if yt else " YouTube") + ("" if ig else " Instagram/Facebook"), note


def to_phone(item, ck, logf):
    import shutil
    vid, cap, r = make_variant(item, ck, logf)
    name = f"{item['rec']['code']}_{item['lang']}_{ck}.mp4"
    tmp = os.path.join(os.path.dirname(vid), name)
    if not os.path.exists(tmp):
        shutil.copyfile(vid, tmp)
    if os.path.getsize(tmp) > TG_SEND_MAX:
        A.say(f"⚠️ {name} is {os.path.getsize(tmp) / 1e6:.0f} MB — too big for Telegram (50 MB). Post it with 🤖 instead.")
        return False
    A.tg_file("sendDocument", "document", tmp, chat_id=A.CHAT,
              caption=f"📲 {name} — {flag(ck)} {A.CHANNELS[ck]['name']} {item['lang'].upper()}")
    A.tg("sendMessage", chat_id=A.CHAT, text=open(cap, encoding="utf-8").read()[:4000])
    return True


def run_job(st, jid):
    """The post job for 🎥 Record takes."""
    import record_video as RV
    os.environ["GITHUB_TOKEN"] = A.PAT
    job = (st.get("jobs") or {}).get(jid)
    if not job or job["status"] != "queued":
        A.log("Nothing queued")
        return
    job["status"] = "making"
    A.save_state(st)
    os.makedirs("logs", exist_ok=True)
    os.makedirs("record_work", exist_ok=True)
    items = []
    for n, task in enumerate(job["tasks"]):
        logf = os.path.abspath(f"logs/record_{n}.log")
        t0 = time.time()
        try:
            raw = download(task, os.path.abspath(f"record_work/take_{n}"), logf)
            w, h, dur, aud = RV.probe(raw)
            if not aud:
                raise ValueError("the video has no sound")
            code, lang = task.get("code"), task.get("lang") or None
            rec = records(st).get(code or "")
            script = " ".join((rec or {}).get("scripts", {}).get(lang or "", [])) if rec else ""
            t1 = time.time()
            src, heard, lang, RA = clean_and_hear(raw, lang, script, n, logf)     # 18 Dec 2026: one clean copy
            if not rec:
                m = match_record(st, heard, lang)
                rec = records(st)[m[0]] if m else adhoc_record(st, heard, lang)
                A.say(f"🔎 {task.get('name') or 'The video'}: " + (f"matches {rec['code']} ({lang.upper()})." if m else
                      f"no script matched — titled from what you said ({rec['code']}, {lang.upper()})."))
            if lang not in rec["langs"]:
                rec["langs"].append(lang)
            rec["src"][lang] = task["src"]
            rec.setdefault("first_at", A.iso())
            words, said = time_words(RA, src, lang, " ".join(rec["scripts"].get(lang) or []), heard, logf)
            A.log(f"Record {n + 1}: timed in {time.time() - t1:.0f} s")
            item = {"rec": rec, "lang": lang, "src_path": src, "words": words, "variants": {}, "logf": logf,
                    "options": accounts_for(rec, lang), "how": "auto", "state": "open", "dur": dur, "said": said}
            item["acc"] = [item["options"][0]]
            for c in item["options"][1:]:
                if c in (rec.get("fits") or []):
                    item["acc"].append(c)
            style_item(st, item, os.path.abspath(f"record_work/style_{n}"), logf)
            vid, cap, r = make_variant(item, item["options"][0], logf)
            vid, cap, r = sync_check(RA, item, vid, cap, r, logf)               # 18 Dec 2026: heard again
            item["dur"] = r["duration"]
            A.log(f"Record {n + 1}: ready in {time.time() - t0:.0f} s ({r['size'] / 1e6:.0f} MB)")
            items.append(item)
            rec["got"][lang] = "ready"
            if task["src"].get("drive"):
                import record_drive as RD
                if not RD.move_to_done(task["src"]["drive"]):
                    A.log("Record: Drive file not moved to done (kept as seen)")
        except Exception as e:
            with open(logf, "a") as f:
                f.write(f"\n{type(e).__name__}: {e}\n")
            A.log(f"Record {n + 1}: failed ({type(e).__name__})")
            A.tg_file("sendDocument", "document", logf, chat_id=A.CHAT,
                      caption=f"⚠️ {task['label']}: the video couldn't be processed — log")
    if not items:
        job["status"] = "failed"
        A.save_state(st)
        D.menu("⚠️ Nothing to post.")
        return
    job["status"] = "review"
    for n, it in enumerate(items):                               # 5. the previews
        vid = it["variants"][it["options"][0]][0]
        if os.path.getsize(vid) <= TG_SEND_MAX:
            A.tg_file("sendVideo", "video", vid, chat_id=A.CHAT, supports_streaming="true",
                      caption=f"🎥 {it['rec']['code']}_{it['lang']} preview ({flag(it['options'][0])} logo)")
        else:
            A.say(f"🎥 {it['rec']['code']}_{it['lang']}: the preview is over 50 MB, so it can't come here — decide from "
                  "the caption, or 📲 Send to my phone won't work either.")
        m = send(control_text(it), control_rows(jid, n, it))
        it["msg"] = (m or {}).get("message_id")
    A.save_state(st)
    posted = []
    end = time.time() + 60 * A.APPROVE_WAIT_MIN
    while time.time() < end and any(it["state"] == "open" for it in items):
        for u in A.updates(st, 25):
            got = A.mine(u)
            if not got:
                continue
            kind, data, obj = got
            if kind == "tap" and data.startswith(f"rv:{jid}:"):
                A.tg("answerCallbackQuery", callback_query_id=obj["id"])
                posted += decide(st, jid, items, data.split(":"))
                end = max(end, time.time() + 60 * 10)               # still deciding: a few more minutes
                A.save_state(st)
                continue
            A.handle(st, u, allow_publish=False)                    # other taps keep working; new jobs wait their turn
        A.save_state(st)
    for n, it in enumerate(items):
        if it["state"] == "open":
            it["rec"]["got"][it["lang"]] = "waiting"
            edit(it.get("msg"), control_text(it) + "\n\n⌛ No answer in time — nothing posted.",
                 [[("🔁 Make the preview again", f"rc:again:{it['rec']['code']}:{it['lang']}")]])
    if posted:
        try:
            D.AUTO.A, D.AUTO.D = A, D
            D.AUTO.after_post(st, jid, posted)
        except Exception as e:
            A.log(f"Record: links not sent ({type(e).__name__})")
    job["status"] = "posted" if posted else ("cancelled" if all(it["state"] != "open" for it in items) else "waiting")
    A.save_state(st)
    D.menu("🎥 Record: done." if posted else "🎥 Record: nothing posted.")


def decide(st, jid, items, parts):
    """A tap on a preview: rv:<job>:<n>:a:<ck> | h:auto|phone | ok | no | rr. Returns [(task, logf)] posted."""
    n, what = int(parts[2]), parts[3]
    if n >= len(items) or items[n]["state"] != "open":
        return []
    it = items[n]
    rec, lang = it["rec"], it["lang"]
    if what == "a" and parts[4] in it["options"]:
        c = parts[4]
        it["acc"] = [x for x in it["options"] if (x in it["acc"]) != (x == c)]
        edit(it["msg"], control_text(it), control_rows(jid, n, it))
        return []
    if what == "h":
        it["how"] = parts[4]
        edit(it["msg"], control_text(it), control_rows(jid, n, it))
        return []
    if what == "no":
        it["state"] = "done"
        rec["got"][lang] = "cancelled"
        edit(it["msg"], control_text(it) + "\n\n✖ Cancelled — nothing posted.")
        return []
    if what == "rr":
        it["state"] = "done"
        rec["got"][lang] = "rerecord"
        edit(it["msg"], control_text(it) + "\n\n↺ Take thrown away — record it again:")
        send_teleprompter(rec, [lang], f"↺ {rec['code']}_{lang}: record it again")
        return []
    if what != "ok":
        return []
    if not it["acc"]:
        A.tg("sendMessage", chat_id=A.CHAT, text="Tick at least one account first.")
        return []
    it["state"] = "done"
    edit(it["msg"], control_text(it) + ("\n\n🎬 Posting…" if it["how"] == "auto" else "\n\n📲 Sending…"))
    done, failed, notes, out = [], [], [], []
    for ck in it["acc"]:
        label = f"{flag(ck)} {A.CHANNELS[ck]['name']} {lang.upper()}"
        alog = it["logf"].replace(".log", f"_{ck}.log")              # one log per account: the right links / 🗑
        try:
            if it["how"] == "phone":
                (done if to_phone(it, ck, alog) else failed).append(label)
                continue
            ok, what_failed, note = post_one(it, ck, alog)
            if note:
                notes.append(note)
            if ok:
                done.append(label)
                out.append(({"channel": ck, "lang": lang, "label": f"🎥 {rec['code']} {label}"}, alog))
            else:
                failed.append(label + what_failed)
        except Exception as e:
            with open(alog, "a") as f:
                f.write(f"\n{type(e).__name__}: {e}\n")
            failed.append(label)
        if label in failed or any(label in x for x in failed):
            A.tg_file("sendDocument", "document", alog, chat_id=A.CHAT, caption=f"⚠️ {rec['code']}_{lang} {label}: problem — log")
    rec["got"][lang] = "posted" if (done and it["how"] == "auto") else ("phone" if done else "failed")
    if done and it.get("design"):
        uses = st.setdefault("record_design_uses", {})
        uses[it["design"]] = uses.get(it["design"], 0) + 1
    if done and it.get("music"):
        mu = st.setdefault("record_music_uses", {})
        mu[it["music"]] = mu.get(it["music"], 0) + 1
    A.say(f"{'✅' if done and not failed else '⚠️'} {rec['code']}_{lang}: "
          + (("posted on " if it["how"] == "auto" else "sent to your phone: ") + ", ".join(done) if done else "nothing done")
          + (f"\n⚠️ Failed: {', '.join(failed)}" if failed else "") + "".join(notes))
    missing = [l for l in rec["langs"] if rec["got"].get(l) in (None, "rerecord")]
    if missing and done:
        A.say(f"⏳ Still waiting for the {' + '.join(l.upper() for l in missing)} take of {rec['code']} — "
              f"I'll remind you once in {REMIND_H:g} h.")
    return out


# ── designs: pick one per video, pop-ups, and which design does best ──────────
def design_label(name):
    if name == "00_plain":
        return "plain (fallback)"
    import record_style as RS
    return f"{name[:2]} {RS.nice(name)}" if name in RS.DESIGNS else (name or "?")


def style_item(st, item, work, logf):
    """Chooses the design (least used so far) and plans the pop-ups for one take. Never fatal."""
    try:
        import record_style as RS
        miss = RS.ensure_assets()
        if miss:
            A.log(f"Record: style assets missing: {', '.join(miss)}")
        item["design"] = RS.pick_design(st.get("record_design_uses") or {})
        rec, lang = item["rec"], item["lang"]
        # 18 Dec 2026: the pop-ups follow what was said (the timed words: script + what was said differently),
        # so every planned phrase can be found in the subtitles; the script only when no words were timed
        script = " ".join(w["w"] for w in item["words"]) or "\n".join(rec["scripts"].get(lang) or [])
        plan, item["mood"] = RS.plan_popups(A.ask, A.json_from, script, lang, rec["titles"].get(lang) or rec["topic"])
        item["music"] = RS.pick_music(item["mood"], st.get("record_music_uses") or {})
        pop_kind = RS.DESIGNS[item["design"]].pop
        item["pops"], item["pop_used"] = RS.schedule(plan, item["words"], item["dur"], work, pop_kind=pop_kind)
        with open(logf, "a") as f:
            f.write(f"\nstyle: {item['design']} · music {item['music']} ({item['mood'] or 'no'} mood) · planned {len(plan)} pop-ups, used {len(item['pop_used'])}: "
                    + json.dumps(item["pop_used"], ensure_ascii=False) + "\n")
    except Exception as e:
        with open(logf, "a") as f:
            f.write(f"\nstyle planning failed: {type(e).__name__}: {e}\n")
        item.setdefault("design", None)
        item["pops"], item["pop_used"] = [], []
        if "music" not in item:                          # music never depends on the pop-up planning
            try:
                import record_style as RS
                item["mood"], item["music"] = "", RS.pick_music("", st.get("record_music_uses") or {})
            except Exception:
                item["mood"], item["music"] = "", None


def refresh_design_stats(st):
    """Once a day: the views of every posted Record video, kept in the bot's state (news-metrics only keeps
    recent days in latest.json), each with the account's usual views at the time as the baseline."""
    st["record_stats_at"] = A.iso()
    try:
        posts = json.loads(A.gh_raw("index/posts.json"))
        latest = json.loads(A.gh_raw("index/latest.json")).get("posts") or {}
    except Exception as e:
        A.log(f"Record: design stats not read ({type(e).__name__})")
        return False
    stats = st.setdefault("record_stats", {})
    rec_posts = [p for p in posts if p.get("kind") == "record" and p.get("record_design")]
    if not rec_posts:
        return True
    others = {}
    for p in posts:
        if p.get("kind") != "record" and not p.get("trial") and p.get("posted_at"):
            k = f"{p.get('platform')}:{p.get('post_id')}"
            v = (latest.get(k) or {}).get("views")
            if v is not None:
                others.setdefault((p.get("channel"), p.get("lang"), p.get("platform")), []).append(
                    (A.parse_iso(p["posted_at"]), v))
    for p in rec_posts:
        k = f"{p.get('platform')}:{p.get('post_id')}"
        m = latest.get(k)
        if not m or not p.get("posted_at"):
            continue
        when = A.parse_iso(p["posted_at"])
        near = sorted(v for t, v in others.get((p.get("channel"), p.get("lang"), p.get("platform")), [])
                      if abs((t - when).days) <= 14)
        base = near[len(near) // 2] if near else None
        old = stats.get(k) or {}
        stats[k] = {"design": p["record_design"], "ch": p.get("channel"), "lang": p.get("lang"),
                    "pf": p.get("platform"), "at": p["posted_at"], "views": max(m.get("views") or 0, old.get("views") or 0),
                    "watch": m.get("avg_watch_time_s") or old.get("watch"), "dur": p.get("duration_s"),
                    "base": base if base is not None else old.get("base"), "pops": p.get("record_popups")}
    return True


def designs_report(st):
    """/designs — which design does best: views compared with each account's usual views (median), per design."""
    import record_style as RS
    refresh_design_stats(st)
    now = A.now()
    rows = {}
    for s in (st.get("record_stats") or {}).values():
        if now - A.parse_iso(s["at"]) < timedelta(days=STATS_MIN_AGE_D) or not s.get("base"):
            continue
        r = rows.setdefault(s["design"], {"rel": [], "watch": [], "views": []})
        r["rel"].append(s["views"] / max(1, s["base"]))
        r["views"].append(s["views"])
        if s.get("watch") and s.get("dur"):
            r["watch"].append(min(1.5, s["watch"] / s["dur"]))
    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else None
    uses = st.get("record_design_uses") or {}
    lines = ["🎨 Record designs — views compared with each account's usual views (1.0× = usual).",
             "Each design is used in turn, so they all get about the same number of videos.", ""]
    ranked = sorted(RS.DESIGNS, key=lambda n: -(med(rows.get(n, {}).get("rel", [])) or -1))
    for n in ranked + (["00_plain"] if "00_plain" in rows else []):
        r = rows.get(n) or {}
        k = len(r.get("rel") or [])
        if k:
            w = med(r["watch"])
            lines.append(f"{design_label(n)}: {med(r['rel']):.2f}× · {k} posts · median {med(r['views']):,} views"
                         + (f" · watched {w * 100:.0f}%" if w else ""))
        else:
            k = uses.get(n, 0)
            lines.append(f"{design_label(n)}: no results yet · {k} video{'' if k == 1 else 's'} posted")
    total = sum(len(r["rel"]) for r in rows.values())
    lines += ["", f"{total} posts counted (older than {STATS_MIN_AGE_D} days)."
              + (" Too few to judge yet: wait for ~6 posts per design." if total < 6 * len(RS.DESIGNS) else "")]
    A.tg("sendMessage", chat_id=A.CHAT, text="\n".join(lines)[:4000])
