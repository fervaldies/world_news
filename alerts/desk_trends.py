"""
desk_trends.py — 📈 Instagram trends → Telegram (TODO item 6, 7 Dec 2026).

1. Trend check (with each breaking check, 6 times a day): reads the newest ~30 posts of the news accounts below
   (Instagram business discovery, with the existing INSTAGRAM_TOKEN), finds the posts doing far better than that
   account usually does, and lets the AI keep the real news stories. They arrive like 🚨 Breaking, with the same
   buttons (draft a special edition, ⚡ auto post with Gemini or Claude) plus 📚 Explainer. Nothing posts by itself.
2. 🎬 Story ideas (once a week, Sunday; or send /ideas): the best-performing reels of the story accounts below
   → 5 ideas for our own 10-minute YouTube story + Shorts, in our style (never a copy).
   /trends runs the trend check now.

Hashtag search needs Meta's app review (Instagram Public Content Access), so this watches named accounts instead.
Public-log rule: only counts are printed — never the token, the account IDs or the answers.
"""
import json
import os
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone

A = None                                         # alerts module (set by alerts.py / desk.py)
D = None                                         # desk module
GRAPH = "https://graph.facebook.com/v21.0"

NEWS_ACCOUNTS = {"world": ["bbcnews", "cnn", "reuters", "nytimes", "dailymail"],
                 "australia": ["abcnews_au", "9news", "7newsaustralia", "sbsnews_au"]}
IDEA_ACCOUNTS = ["zackdfilms", "kurzgesagt", "natgeo", "sciencechannel", "insider", "historyhit", "nasa", "ted"]
RATIO = 5.0                                      # a post at 5× its account's usual
MAX_AGE_H = 36
MAX_ITEMS = 4
IDEAS_DAY = 6                                    # Sunday (Sydney)
TEXT_CMDS = {"/ideas": "ideas", "ideas": "ideas"}          # /trends → 🔥 Viral (desk_replicate) since 21 Dec 2026


def _env():
    tok = os.environ.get("INSTAGRAM_TOKEN", "")
    ig = next((os.environ.get(k) for k in ("IG_WORLD_EN", "IG_AUSTRALIA_EN", "IG_EUROPE_EN") if os.environ.get(k)), "")
    return tok, ig


def account(username, tok, ig, n=30, opener=None):
    """the account's newest posts (or None if Instagram won't show it)."""
    fields = (f"business_discovery.username({username}){{followers_count,media.limit({n})"
              "{caption,permalink,like_count,comments_count,timestamp,media_product_type,view_count}}")
    url = f"{GRAPH}/{ig}?" + urllib.parse.urlencode({"fields": fields, "access_token": tok})
    try:
        with (opener or urllib.request.urlopen)(url, timeout=30) as r:
            d = json.loads(r.read()).get("business_discovery") or {}
    except Exception:
        return None
    return (d.get("media") or {}).get("data") or []


def _age_h(x, now):
    try:
        return (now - datetime.strptime(x["timestamp"], "%Y-%m-%dT%H:%M:%S%z")).total_seconds() / 3600
    except Exception:
        return 1e9


def scored(posts, now):
    """each post with how many times its account's usual it is doing (views for reels, likes+comments otherwise)."""
    def eng(x):
        return (x.get("like_count") or 0) + 3 * (x.get("comments_count") or 0)
    views = [x["view_count"] for x in posts if x.get("view_count")]
    base_v = statistics.median(views) if len(views) >= 5 else None
    base_e = statistics.median([eng(x) for x in posts]) if len(posts) >= 5 else None
    out = []
    for x in posts:
        r = 0.0
        if base_v and x.get("view_count"):
            r = x["view_count"] / max(base_v, 1)
        if base_e:
            r = max(r, eng(x) / max(base_e, 1))
        out.append((r, _age_h(x, now), x))
    return out


def _clip(s, n):
    s = " ".join(str(s or "").split())
    return s if len(s) <= n else s[:n - 1] + "…"


# ── 1. trends ────────────────────────────────────────────────────────────────
def candidates(now=None, opener=None):
    tok, ig = _env()
    if not (tok and ig):
        return [], 0
    now = now or datetime.now(timezone.utc)
    cands, read = [], 0
    for ck, users in NEWS_ACCOUNTS.items():
        for u in users:
            posts = account(u, tok, ig, opener=opener)
            if posts is None:
                continue
            read += 1
            for r, age, x in scored(posts, now):
                if r >= RATIO and age <= MAX_AGE_H and x.get("caption"):
                    cands.append({"channel": ck, "user": u, "ratio": round(r, 1), "age": round(age),
                                  "caption": _clip(x["caption"], 300), "link": x.get("permalink", ""),
                                  "id": x.get("id", "")})
            time.sleep(0.3)
    cands.sort(key=lambda c: -c["ratio"])
    return cands[:20], read


def trend_check(st, now=None, opener=None):
    """→ new trend items ({channel, topic, headline, link, ratio, user}); not ones already alerted."""
    cands, read = candidates(now, opener)
    done = set(st.get("trend_ids") or [])
    cands = [c for c in cands if c["id"] not in done]
    A.log(f"Trend check: {read} accounts, {len(cands)} posts far above usual")
    if not cands:
        return []
    chans = {k: A.CHANNELS[k]["name"] for k in A.CHANNELS}
    prompt = (
        "You run the news desk of short-video news channels. Below are Instagram posts from news outlets that are "
        f"doing far better than usual right now (ratio = times the outlet's usual). Channels: {json.dumps(chans)}. "
        "Keep only real news stories our channels could cover (not ads, promos, quizzes, horoscopes, celebrity "
        "birthdays or posts in other languages about local trivia). Group duplicates. Pick the channel that fits best "
        "(Europe for European stories). Return 0 to 4, most important first, as JSON only:\n"
        '{"items":[{"n":<post number>,"channel":"<channel key>","topic":"<2-3 word topic>",'
        '"headline":"<what happened, max 15 words, in English>"}]}\n\n' +
        "\n".join(f"{i}. [{c['channel']}] @{c['user']} {c['ratio']}× {c['age']}h ago: {c['caption']}"
                  for i, c in enumerate(cands, 1)))
    out, _ = A.ask(prompt, max_tokens=700)
    seen = st.get("seen", [])
    items = []
    for it in (A.json_from(out).get("items") or [])[:MAX_ITEMS]:
        try:
            c = cands[int(it["n"]) - 1]
        except Exception:
            continue
        ck = it.get("channel") if it.get("channel") in A.CHANNELS else c["channel"]
        topic, head = str(it.get("topic") or "")[:40], str(it.get("headline") or "")[:160]
        if not topic:
            continue
        w = A.words(topic + " " + head)
        if any(s["channel"] == ck and len(w & set(s["w"])) >= 3 for s in seen):    # already alerted (breaking too)
            continue
        seen.append({"t": A.iso(), "channel": ck, "w": sorted(w)})
        items.append({"channel": ck, "topic": topic, "headline": head, "link": c["link"], "ratio": c["ratio"],
                      "user": c["user"]})
    st["seen"] = seen
    st["trend_ids"] = (list(done) + [c["id"] for c in cands])[-300:]
    return items


def send_trends(st, items):
    """the same shape as a 🚨 Breaking alert, so its buttons (s: ba: bx: bc: d:) work unchanged; tx: = explainer."""
    aid = uuid.uuid4().hex[:6]
    st["alerts"][aid] = {"t": A.iso(), "items": items, "kind": "trend"}
    ch = A.CHANNELS
    text = "📈 Trending on Instagram — news posts doing far better than usual:\n\n" + "\n\n".join(
        f"{i + 1}. {ch[it['channel']]['flag']} {it['topic']} — {it['headline']}\n"
        f"   @{it['user']} · {it['ratio']:g}× usual · {it['link']}" for i, it in enumerate(items)) + \
        "\n\nTap 🔴 for a special edition draft, 📚 for an explainer draft, or ⚡ to post without review."
    rows = [[(f"🔴 {i + 1}. {it['topic']}"[:40], f"s:{aid}:{i}"), (f"📚 {i + 1}", f"tx:{aid}:{i}")]
            for i, it in enumerate(items)]
    many = len(items) > 1
    rows.append([(f"⚡ Auto post all {len(items)}" if many else "⚡ Auto post it", f"bx:{aid}"),
                 (f"⚡ … with Claude", f"bc:{aid}")])
    rows.append([("✖️ Dismiss", f"d:{aid}")])
    A.say(text, rows)
    A.log(f"Trend alert sent ({len(items)} stories)")


def explainer_tap(st, parts, msg):
    """📚 on a trend: an explainer draft for that story (channel picked, EN + ES), then Make / Rewrite / Cancel."""
    a = (st.get("alerts") or {}).get(parts[1])
    if not a or A.now() - A.parse_iso(a["t"]) > timedelta(hours=A.ALERT_TTL_H):
        A.say("⌛ That alert has expired.")
        return None
    try:
        it = a["items"][int(parts[2])]
    except Exception:
        return None
    A.drop_buttons(msg)
    f = D.start_flow(st, "explainer", channels=[it["channel"]], langs=["en", "es"], step="drafted",
                     topic=f"{it['topic']}: {it['headline']}")
    return D.draft(st, f, "gemini")


# ── 2. story ideas ───────────────────────────────────────────────────────────
def top_reels(now=None, opener=None, days=7, k=12):
    tok, ig = _env()
    if not (tok and ig):
        return []
    now = now or datetime.now(timezone.utc)
    out = []
    for u in IDEA_ACCOUNTS:
        posts = account(u, tok, ig, opener=opener)
        if not posts:
            continue
        for r, age, x in scored(posts, now):
            if age <= days * 24 and x.get("media_product_type") == "REELS" and x.get("caption"):
                out.append({"user": u, "ratio": round(r, 1), "views": x.get("view_count") or 0,
                            "caption": _clip(x["caption"], 220), "link": x.get("permalink", "")})
        time.sleep(0.3)
    out.sort(key=lambda c: -c["ratio"])
    return out[:k]


def story_ideas(st, now=None, opener=None):
    reels = top_reels(now, opener)
    A.log(f"Story ideas: {len(reels)} top reels")
    if not reels:
        A.say("🎬 Story ideas: no reels to look at this week (Instagram didn't answer).")
        return
    prompt = (
        "We make animated 'what if' and story videos (10-minute YouTube stories in English and Spanish, plus Shorts) "
        "with our own characters, explained simply. Below are this week's best-performing story/science reels from big "
        "accounts (ratio = times that account's usual). Find what made them work (the question, the twist, the "
        "topic) and give 5 ORIGINAL ideas of ours — never a copy of a reel. For each: a title in English and Spanish, "
        "the hook (one sentence), the 10-minute story in two sentences, two Shorts angles, and which reel(s) inspired "
        "it (numbers). No analysis section. Plain text only: no markdown (#, *, **, ---). Each idea under 75 words, "
        "numbered 1-5.\n\n" +
        "\n".join(f"{i}. @{r['user']} {r['ratio']}× ({r['views']:,} views): {r['caption']}" for i, r in enumerate(reels, 1)))
    out, who = A.ask(prompt, max_tokens=1800)
    out = "\n".join(l.lstrip("#").strip() for l in out.replace("**", "").splitlines() if l.strip() not in ("---", "***"))
    links = "\n".join(f"{i}. {r['link']}" for i, r in enumerate(reels, 1))
    A.say(f"🎬 Story ideas of the week ({who.capitalize()})\n\n{out.strip()[:3300]}\n\nThe reels:\n{links}"[:4000])
    st["ideas_last"] = A.iso()


def ideas_due(st, now=None):
    now = (now or datetime.now(timezone.utc)).astimezone(A.SYD)
    last = A.parse_iso(st["ideas_last"]) if st.get("ideas_last") else None
    return now.weekday() == IDEAS_DAY and now.hour >= 10 and (last is None or now - last > timedelta(days=5))


def tick(st):
    """called with each breaking check (alerts.run_bot)."""
    # 21 Dec 2026 (Fer): the 6-a-day trend alerts are replaced by the single 🔥 Viral digest (desk_replicate.py).
    # TRENDS_ALERTS=on (repo variable) brings them back.
    items = trend_check(st) if os.environ.get("TRENDS_ALERTS", "").lower() == "on" else []
    if items:
        send_trends(st, items)
    if ideas_due(st):
        story_ideas(st)
    return bool(items)


def command(st, which):
    """/trends or /ideas typed in the chat."""
    if which == "trends":
        A.say("📈 Checking Instagram trends now…")
        items = trend_check(st)
        send_trends(st, items) if items else A.say("📈 No news posts far above usual right now.")
    else:
        A.say("🎬 Looking at this week's best story reels… (a minute)")
        story_ideas(st)
    return None
