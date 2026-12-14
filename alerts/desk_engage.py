"""
desk_engage.py — 🤝 Engage: comment on the day's best posts in our niche (14 Dec 2026).

🤝 Engage → how many (3 / 6 / 10), Gemini by default (tap to switch to Claude) → for each of our accounts
(World / Australia / Europe × EN / ES) the bot finds today's strongest post in the niche and writes one comment:
  - Instagram: the big news accounts below (business discovery, read only), posts under 24 h, scored by how far
    above that account's usual they are doing;
  - YouTube: videos of the last 24 h for the account's topic (search, most viewed), replying to a top comment
    when there is a good one.
Each suggestion arrives as two messages: (1) where + which of our accounts to use + the post, with an 📲 Open
button; (2) the comment alone, to copy and paste. Nothing is posted by the bot: Instagram's and Facebook's APIs can't
comment on other accounts' posts, so Fer pastes it in the app. Facebook: no public posts can be read → not covered.
A post is never suggested twice. Free: Instagram + YouTube reads; Gemini; Claude only when chosen.
Public-log rule: counts only.
"""
import json
import os
import re
import statistics
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

A = None                                         # alerts module
D = None                                         # desk module
GRAPH = "https://graph.facebook.com/v21.0"
YT = "https://www.googleapis.com/youtube/v3"
ACCOUNTS = [(ck, l) for ck in ("world", "australia", "europe") for l in ("en", "es")]
NAME = {"world": "World", "australia": "Australia", "europe": "Europe"}
FLAG = {"world": "🌍", "australia": "🇦🇺", "europe": "🇪🇺"}
# checked 14 Dec 2026: all readable with business discovery (elpais, euronews, theguardianaus… are not)
IG_SOURCES = {("world", "en"): ["bbcnews", "cnn", "nytimes", "apnews", "aljazeeraenglish", "dailymail"],
              ("world", "es"): ["bbcmundo", "cnnee", "infobae", "dw_espanol", "france24_es", "rtvenoticias"],
              ("australia", "en"): ["abcnews_au", "9news", "7newsaustralia", "sbsnews_au"],
              ("australia", "es"): ["bbcmundo", "cnnee", "infobae", "dw_espanol", "rtvenoticias"],
              ("europe", "en"): ["dwnews", "skynews", "france24_en", "politicoeurope"],
              ("europe", "es"): ["euronewses", "rtvenoticias", "dw_espanol"]}
AU_WORDS = ('australia', 'australian', 'australiano', 'australiana', 'sydney', 'sídney', 'melbourne', 'brisbane', 'perth', 'adelaide', 'canberra', 'queensland', 'victoria', 'nsw', 'new south wales', 'tasmania', 'darwin', 'albanese')
EU_WORDS = ('europe', 'europa', 'european', 'europeo', 'europea', ' eu ', ' ue ', 'brussels', 'bruselas', 'nato', 'otan', 'uk', 'britain', 'british', 'britán', 'london', 'londres', 'france', 'francia', 'french', 'paris', 'parís', 'germany', 'alemania', 'german', 'berlin', 'berlín', 'spain', 'españa', 'spanish', 'madrid', 'italy', 'italia', 'rome', 'roma', 'ukrain', 'ucrania', 'poland', 'polonia', 'greece', 'grecia', 'netherlands', 'países bajos', 'belgium', 'bélgica', 'portugal', 'sweden', 'suecia', 'norway', 'noruega', 'denmark', 'dinamarca', 'finland', 'finlandia', 'ireland', 'irlanda', 'austria', 'switzerland', 'suiza', 'hungary', 'hungría', 'romania', 'rumania', 'serbia', 'czech', 'checa', 'baltic', 'báltic', 'moscow', 'moscú', 'russia', 'rusia', 'kremlin', 'scotland', 'escocia')
# Australia / Europe accounts: the post must name a place of that region (the writer didn't skip reliably)
MUST_MENTION = {("australia", "en"): AU_WORDS, ("australia", "es"): AU_WORDS, ("europe", "en"): EU_WORDS,
                ("europe", "es"): EU_WORDS}


def about_region(ck, l, text):
    words = MUST_MENTION.get((ck, l))
    t = " " + " ".join(str(text).lower().replace(",", " ").replace(".", " ").split()) + " "
    return not words or any(w in t for w in words)
YT_QUERY = {("world", "en"): "world news", ("world", "es"): "noticias internacionales",
            ("australia", "en"): "Australia news", ("australia", "es"): "noticias Australia",
            ("europe", "en"): "Europe news", ("europe", "es"): "noticias Europa"}
MAX_AGE_H = 24
LIVE = re.compile(r"\b(live|en vivo|en directo|full episode|episodio completo|livestream|24/7)\b", re.I)
LANG = {"en": "English", "es": "Spanish (neutral, natural)"}


# ── Telegram flow ────────────────────────────────────────────────────────────
def rows(f):
    c = f.get("writer") == "claude"
    return [[(f"{n} suggestions", f"eg:{n}") for n in (3, 6, 10)],
            [(("✅ " if c else "⬜ ") + "Write with Claude (default: Gemini)", "eg:w")],
            [("✖ Cancel", "x:cancel")]]


def begin(st):
    f = D.start_flow(st, "engage", step="count", writer="gemini")
    m = D.ask_buttons("🤝 Engage — I find today's strongest posts in your niche (Instagram + YouTube) and write a "
                      "comment for each, for one of your accounts. You open the link with that account and paste the "
                      "comment (it comes as its own message).\nHow many?", rows(f))
    f["msg"] = (m or {}).get("message_id")
    return None


def tap(st, parts, msg):
    f = D.flow(st)
    if not f or f.get("flow") != "engage":
        A.drop_buttons(msg)
        A.say("⌛ That choice has expired — start again with 🤝 Engage.")
        return None
    if parts[1] == "w":
        f["writer"] = "gemini" if f.get("writer") == "claude" else "claude"
        D.edit_buttons((msg or {}).get("message_id"), rows(f))
        return None
    if parts[1].isdigit():
        A.drop_buttons(msg)
        st.pop("desk", None)
        run(st, max(1, min(10, int(parts[1]))), f.get("writer", "gemini"))
    return None


# ── finding posts ────────────────────────────────────────────────────────────
def _get(url, headers=None):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def _age_h(ts, now):
    try:
        return (now - datetime.fromisoformat(ts.replace("Z", "+00:00").replace("+0000", "+00:00"))).total_seconds() / 3600
    except Exception:
        return 1e9


def _clip(s, n):
    s = " ".join(str(s or "").split())
    return s if len(s) <= n else s[:n - 1] + "…"


def ig_name(st, ck, l):
    names = st.setdefault("engage_names", {})
    key = f"ig:{ck}:{l}"
    if key not in names:
        uid = os.environ.get(f"IG_{ck.upper()}_{l.upper()}", "")
        try:
            names[key] = "@" + _get(f"{GRAPH}/{uid}?" + urllib.parse.urlencode(
                {"fields": "username", "access_token": os.environ.get("INSTAGRAM_TOKEN", "")}))["username"]
        except Exception:
            return f"your {NAME[ck]} {l.upper()} Instagram"
    return names[key]


def ig_candidates(ck, l, seen, now):
    tok = os.environ.get("INSTAGRAM_TOKEN", "")
    me = os.environ.get(f"IG_{ck.upper()}_{l.upper()}", "")
    if not (tok and me):
        return []
    out = []
    for u in IG_SOURCES[(ck, l)]:
        f = (f"business_discovery.username({u}){{media.limit(25){{id,caption,permalink,like_count,comments_count,"
             "timestamp,media_product_type}}")
        try:
            posts = (_get(f"{GRAPH}/{me}?" + urllib.parse.urlencode({"fields": f, "access_token": tok}))
                     .get("business_discovery", {}).get("media", {}).get("data", []))
        except Exception:
            continue
        eng = [(p.get("like_count") or 0) + 3 * (p.get("comments_count") or 0) for p in posts]
        base = statistics.median(eng) if len(eng) >= 5 else None
        for p, e in zip(posts, eng):
            age = _age_h(p.get("timestamp", ""), now)
            cap = p.get("caption") or ""
            if age > MAX_AGE_H or p["id"] in seen or len(cap) < 40 or not base:
                continue
            if not about_region(ck, l, cap):
                continue
            out.append({"platform": "instagram", "id": p["id"], "score": (e / max(base, 1)) / (1 + age / 12),
                        "source": "@" + u, "text": _clip(cap, 700), "link": p.get("permalink"), "age": age,
                        "stats": f"{p.get('like_count') or 0:,} likes · {p.get('comments_count') or 0:,} comments"})
    return out


def yt_token(ck, l):
    data = urllib.parse.urlencode({"client_id": os.environ.get("YOUTUBE_CLIENT_ID", ""),
                                   "client_secret": os.environ.get("YOUTUBE_CLIENT_SECRET", ""),
                                   "refresh_token": os.environ.get(f"YT_{ck.upper()}_{l.upper()}", ""),
                                   "grant_type": "refresh_token"}).encode()
    with urllib.request.urlopen("https://oauth2.googleapis.com/token", data, timeout=30) as r:
        return json.loads(r.read())["access_token"]


def yt_candidates(st, ck, l, seen, now):
    if not os.environ.get(f"YT_{ck.upper()}_{l.upper()}"):
        return [], None
    try:
        tok = yt_token(ck, l)
    except Exception:
        return [], None
    h = {"Authorization": f"Bearer {tok}"}
    try:
        mine = _get(f"{YT}/channels?part=id,snippet&mine=true", h)["items"][0]
    except Exception:
        return [], None
    try:
        found = _get(f"{YT}/search?" + urllib.parse.urlencode({
            "part": "snippet", "type": "video", "q": YT_QUERY[(ck, l)], "order": "viewCount", "maxResults": 15,
            "relevanceLanguage": l, "publishedAfter": (now - timedelta(hours=MAX_AGE_H)).strftime("%Y-%m-%dT%H:%M:%SZ")}),
            h).get("items", [])
        ids = [x["id"]["videoId"] for x in found if x["snippet"].get("channelId") != mine["id"]]
        vids = _get(f"{YT}/videos?part=snippet,statistics&id={','.join(ids)}", h).get("items", []) if ids else []
    except Exception:
        return [], mine["snippet"]["title"]
    out = []
    for v in sorted(vids, key=lambda v: -int(v["statistics"].get("viewCount", 0)))[:4]:
        sn, views = v["snippet"], int(v["statistics"].get("viewCount", 0))
        lang = (sn.get("defaultAudioLanguage") or sn.get("defaultLanguage") or l)[:2].lower()
        if v["id"] in seen or lang != l:                   # a video in another language: not for this account
            continue
        if not about_region(ck, l, sn.get("title", "") + " " + sn.get("description", "")[:400]):
            continue
        if LIVE.search(sn.get("title", "")) or sn.get("liveBroadcastContent") not in (None, "none"):
            continue                                       # 24/7 streams and full bulletins: nothing to react to
        c = {"platform": "youtube", "id": v["id"], "score": views / 1e4, "source": sn.get("channelTitle", ""),
             "text": _clip(sn.get("title", "") + " — " + sn.get("description", ""), 700),
             "link": f"https://www.youtube.com/watch?v={v['id']}", "age": _age_h(sn.get("publishedAt", ""), now),
             "stats": f"{views:,} views"}
        try:                                           # a top comment with likes → reply to it (more people see it)
            th = _get(f"{YT}/commentThreads?" + urllib.parse.urlencode(
                {"part": "snippet", "videoId": v["id"], "order": "relevance", "maxResults": 10}), h).get("items", [])
            for t in th:
                s = t["snippet"]["topLevelComment"]["snippet"]
                if s.get("likeCount", 0) >= 3 and 25 <= len(s.get("textOriginal", "")) <= 400 and t["snippet"].get("canReply", True):
                    c.update(reply_to=_clip(s["textOriginal"], 400), reply_author=s.get("authorDisplayName", ""),
                             link=f"https://www.youtube.com/watch?v={v['id']}&lc={t['id']}")
                    break
        except Exception:
            pass                                       # comments off: then it's a comment on the video
        out.append(c)
    return out, mine["snippet"]["title"]


# ── writing ──────────────────────────────────────────────────────────────────
def write(c, ck, l, writer):
    reply = c.get("reply_to")
    prompt = (
        f"You help '{NAME[ck]} news', a small {NAME[ck].lower()} news channel, take part in conversations under bigger "
        f"news accounts' posts. Write ONE {c['platform'].title()} comment in {LANG[l]}"
        + (" as a reply to the comment below" if reply else " on this post") + ".\n\n"
        f"Post by {c['source']}: \"{c['text']}\"\n"
        + (f"Comment by {c.get('reply_author') or 'someone'}: \"{reply}\"\n" if reply else "") +
        "\nRules: sound like a real, well-informed person; react to something specific in the post"
        + (" or answer the person's point politely" if reply else "") + "; add one fact or piece of context only if "
        "it is in the post or certain, otherwise ask a thoughtful question; never agree with or confirm a claim (in the "
        "post or the comment) that the post itself doesn't show; 1–2 short sentences, max 200 characters; "
        "no links, no hashtags, never mention or promote our channel, no flattery like 'great post', at most one "
        "emoji; neutral and respectful on politics, war and religion; on deaths or tragedies only a short "
        "respectful line. If the post isn't suitable (an ad, a giveaway, graphic violence, too little to react "
        "to)" + ("" if ck == "world" else f", or if it isn't about {NAME[ck]} or clearly relevant to people in {NAME[ck]}")
        + ", skip it.\nReturn ONLY raw JSON: {\"skip\": false, \"comment\": \"...\"} or {\"skip\": true}")
    for who in (writer, writer):
        try:
            out, _ = A.ask(prompt, prefer=who, max_tokens=1200)
            j = A.json_from(out)
            if j.get("skip"):
                return None
            txt = " ".join(str(j.get("comment") or "").split())
            if 10 <= len(txt) <= 280 and "http" not in txt and "#" not in txt:
                return txt
        except Exception:
            continue
    return None


# ── the run ──────────────────────────────────────────────────────────────────
def run(st, n, writer="gemini", now=None):
    now = now or datetime.now(timezone.utc)
    A.say(f"🔎 Looking for today's best posts and writing {n} comment{'s' if n > 1 else ''} with "
          f"{'Claude' if writer == 'claude' else 'Gemini'}… (a minute or two)")
    seen = set(st.get("engage_seen") or [])
    pools, yt_names = {}, {}
    for ck, l in ACCOUNTS:
        pools[(ck, l, "instagram")] = sorted(ig_candidates(ck, l, seen, now), key=lambda c: -c["score"])
        yt, yt_names[(ck, l)] = yt_candidates(st, ck, l, seen, now)
        pools[(ck, l, "youtube")] = sorted(yt, key=lambda c: -c["score"])
    order = []                                             # every account once (platforms alternating), then again
    for rnd in range(2):
        for i, (ck, l) in enumerate(ACCOUNTS):
            plats = ("instagram", "youtube") if (i + rnd) % 2 == 0 else ("youtube", "instagram")
            order.append((ck, l, plats[0]))
    sent, used = 0, set()
    for _ in range(3):                                     # up to 3 passes, in case some posts are skipped
        for ck, l, plat in order:
            if sent >= n:
                break
            pool = pools.get((ck, l, plat)) or pools.get((ck, l, "youtube" if plat == "instagram" else "instagram")) or []
            while pool:
                c = pool.pop(0)
                if c["id"] in used:
                    continue
                used.add(c["id"])
                txt = write(c, ck, l, writer)
                if not txt:
                    continue
                sent += 1
                send(st, sent, n, ck, l, c, txt, yt_names.get((ck, l)))
                break
    st["engage_seen"] = (list(seen) + list(used))[-500:]
    A.log(f"Engage: {sent} suggestions")
    D.menu(f"🤝 {sent} suggestion{'s' if sent != 1 else ''} sent." if sent else
           "🤝 Nothing good to comment on right now (no fresh posts, or the writer skipped them). Try again later.")


def send(st, k, n, ck, l, c, txt, yt_name):
    who = ig_name(st, ck, l) if c["platform"] == "instagram" else f"YouTube channel «{yt_name or NAME[ck] + ' ' + l.upper()}»"
    head = (f"🤝 {k}/{n} · {FLAG[ck]} {NAME[ck]} {l.upper()} · {'📸 Instagram' if c['platform'] == 'instagram' else '▶️ YouTube'}\n"
            f"Comment as: {who}\n"
            f"On: {c['source']} · {c['stats']} · {c['age']:.0f} h ago\n"
            f"“{_clip(c['text'], 220)}”"
            + (f"\n\n↪️ Reply to {c.get('reply_author') or 'this comment'}: “{_clip(c['reply_to'], 200)}”" if c.get("reply_to") else "")
            + "\n\nThe comment is the next message — copy it, tap Open, switch to that account, paste.")
    A.tg("sendMessage", chat_id=A.CHAT, text=head[:4000], disable_web_page_preview=True,
         reply_markup={"inline_keyboard": [[{"text": "📲 Open " + ("the post" if c["platform"] == "instagram" else
                                                                   "the video" + (" at that comment" if c.get("reply_to") else "")),
                                            "url": c["link"]}]]})
    A.tg("sendMessage", chat_id=A.CHAT, text=txt, disable_web_page_preview=True)
