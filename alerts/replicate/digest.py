"""digest.py — 🔥 Viral today: the watched accounts' posts doing far better than usual (21 Dec 2026).

Replaces the 6-a-day 📈 trend alerts (Fer, 21 Dec). Once a day (bot, default 8:00 Sydney) and from the 🔥 Viral button.
  • Watchlist: replicate/watchlist.json in news-metrics (alerts-state); ➕ Watch @account / ➖ Unwatch @account.
  • One Graph API call per account per day (business discovery, newest 30 posts); the result is cached for the day.
  • lift = engagement (likes + comments) ÷ that account's median at a similar age. The medians come from what we saw
    on earlier days (replicate/medians.json: posts seen at 6–48 h old); until an account has 5 such samples, its
    older posts are used, scaled down to the candidate's age ("est." in the message).
  • Left out: links already in the Replicate inbox, topics we posted in the last 7 days, celebrity gossip, graphic.
    Gemini (free tier) names the topics and flags gossip / graphic in ONE call; if it can't, a word list does it.
Public-log rule: counts only.
"""
import json
import re
import statistics
from datetime import datetime, timedelta, timezone

from . import read as RD

# Verified 21 Dec 2026 with business discovery (all readable). Fer's guesses corrected: euronews → euronews.tv
# (+ euronewses for ES), elpais → el_pais, antena3noticias → a3noticias, g1 → portalg1, visualcapitalist → visualcap.
# Dropped: theinfographicsshow (no post since 24 Oct), whatifscience (1 post), minuteearth / minutephysics / teded /
# thewhatifshow / realengineering / ridddle (not readable: personal accounts or wrong names).
WATCHLIST = {
    "world": ["bbcnews", "cnn", "reuters", "aljazeeraenglish", "apnews", "nytimes"],
    "australia": ["abcnews_au", "9news", "7newsaustralia", "newscomauhq", "guardianaustralia"],
    "europe": ["euronews.tv", "dwnews", "politicoeurope"],
    "es": ["el_pais", "elmundo_es", "rtvenoticias", "a3noticias", "euronewses"],
    "pt": ["portalg1", "folhadespaulo"],
    "id": ["kompascom", "detikcom", "cnnindonesia"],
    "crypto": ["cointelegraph", "coindesk", "bitcoinmagazine", "visualcap"],
    # Fer's 4 + 5 picked 21 Dec: zackdfilms 11.6M (3D "what happens if" shorts), brightside.official 1.7M (animated
    # "what would happen if"), kurzgesagt 1.6M (animated science, What If episodes), sciencealert 906k (science news:
    # topic source), asapscience 634k (animated science). Growth can't be read yet (Graph gives today's followers
    # only) — the daily cache records followers, so growth is measurable from early January.
    "whatif": ["neuronvisuals", "lumo.wins", "s.implyanimated", "unstuck_stick",
               "zackdfilms", "brightside.official", "kurzgesagt", "sciencealert", "asapscience"],
    "motivation": ["innertune.affirmations"],          # its own group: tracked, never shown as What If
}
NEWS_GROUPS = ("world", "australia", "europe", "es", "pt", "id", "crypto")
MAX_AGE_H, MIN_AGE_H = 36, 2
MIN_BASE = 30                    # an account's usual below 30 likes+comments: too small to rank fairly
GOSSIP = re.compile(r"\b(kardashian|jenner|dating|split|breakup|engaged|divorce|red carpet|outfit|baby bump|"
                    r"cheating|romance|girlfriend|boyfriend|feud|influencer)\b", re.I)
GRAPHIC = re.compile(r"\b(graphic|gore|beheaded|corpse|bloodied|dismembered|warning: disturbing)\b", re.I)


def _ts(x):
    try:
        return datetime.strptime(x, "%Y-%m-%dT%H:%M:%S%z")
    except Exception:
        return None


def eng(m):
    return int(m.get("like_count") or 0) + int(m.get("comments_count") or 0)


def visible(m):
    """likes hidden by the account → no like_count: such posts can't be compared."""
    return m.get("like_count") is not None


def baseline(acc, age_h, media, now, samples):
    """(median engagement at a similar age, estimated?)"""
    near = [e for a, e in samples if abs(a - age_h) <= max(6, age_h * .35) and e > 0]
    if len(near) >= 5:
        return statistics.median(near), False
    older = [eng(m) for m in media if visible(m) and _ts(m.get("timestamp"))
             and 48 <= (now - _ts(m["timestamp"])).total_seconds() / 3600 <= 24 * 21]
    if len(older) < 6:
        return None, True                                     # too little to know what's usual
    return statistics.median(older) * min(1.0, (max(age_h, 1) / 48) ** .6), True


def collect(watch, tok, ig, medians, now=None, fetch=None, log=print):
    """→ (candidates, cache {account: {media, followers}}, medians updated)."""
    now = now or datetime.now(timezone.utc)
    fetch = fetch or (lambda u: RD.ig_account(u, tok, ig))
    cands, cache, failed = [], {}, []
    for group, accounts in watch.items():
        if group == "motivation":
            continue
        for u in accounts:
            if u in cache:
                continue
            try:
                acc = fetch(u)
            except RD.RateLimited:
                failed.append(f"{u} (Instagram's hourly limit reached — stopped here)")
                log("Viral: Instagram request limit reached — stopped reading")
                return cands, cache, failed
            if not acc:
                failed.append(u)
                continue
            cache[u] = acc
            med = medians.setdefault(u, {"samples": [], "followers": []})
            if acc.get("followers"):
                med["followers"] = (med.get("followers") or [])[-60:] + [[now.strftime("%Y-%m-%d"), acc["followers"]]]
            for m in acc["media"]:
                t = _ts(m.get("timestamp"))
                if not t:
                    continue
                age = (now - t).total_seconds() / 3600
                if 6 <= age <= 48 and visible(m):
                    med["samples"] = (med.get("samples") or [])[-300:] + [[round(age, 1), eng(m)]]
            for m in acc["media"]:
                t = _ts(m.get("timestamp"))
                if not t:
                    continue
                age = (now - t).total_seconds() / 3600
                if not MIN_AGE_H <= age <= MAX_AGE_H or not visible(m):
                    continue
                base, est = baseline(u, age, acc["media"], now, med["samples"])
                if not base or base < MIN_BASE:
                    continue
                cands.append({"account": u, "group": group, "link": m.get("permalink", ""), "caption": (m.get("caption") or "")[:600],
                              "eng": eng(m), "lift": round(eng(m) / max(base, 1), 1), "est": est, "age_h": round(age),
                              "type": m.get("media_product_type")})
    log(f"Viral: {len(cache)} accounts read, {len(failed)} not readable, {len(cands)} recent posts")
    return cands, cache, failed


CLASSIFY_SYS = """For each numbered social post caption, reply with JSON only:
{"items": [{"n": 1, "topic": "the story in under 10 plain words", "gossip": false, "graphic": false, "whatif": false, "story": true}]}
story = there is a real news event or explainable topic we could research (false for memes, promos, staff/career
profiles, feel-good clips with nothing to explain).
gossip = celebrity private life / relationships / looks; graphic = gore, dead bodies, injuries shown.
Ads and pure promos: gossip true. whatif = the post is (or could be told as) a "what would happen if" / science /
history / space / body / nature explainer with a clear hypothetical or how-it-works question — NOT motivation,
self-help, psychology tips, quotes or relationship advice."""


def classify(items, log=print):
    """Gemini names the topics and flags gossip / graphic (one call); a word list when Gemini can't."""
    if not items:
        return items
    try:
        import quick.ai as ai
        caps = [re.sub(r"\s+", " ", it["caption"])[:200] for it in items]          # (no backslash inside f-strings:
        text, _ = ai.gemini("\n".join(f"{i + 1}. {c}" for i, c in enumerate(caps)),   #  the post job runs Python 3.11)
                            CLASSIFY_SYS, json_out=True, max_tokens=12000)       # (3000 was cut short: 21 Dec)
        got = {int(x["n"]): x for x in ai.json_from(text).get("items", []) if str(x.get("n", "")).isdigit()}
        for i, it in enumerate(items):
            g = got.get(i + 1) or {}
            it["topic"] = (g.get("topic") or "").strip() or _topic(it["caption"])
            it["gossip"], it["graphic"] = bool(g.get("gossip")), bool(g.get("graphic"))
            it["whatif_fit"] = bool(g.get("whatif"))
            it["story"] = g.get("story", True) is not False
        return items
    except Exception as e:
        log(f"Viral: topics by word list (Gemini {type(e).__name__})")
    for it in items:
        it["topic"] = _topic(it["caption"])
        it["gossip"], it["graphic"] = bool(GOSSIP.search(it["caption"])), bool(GRAPHIC.search(it["caption"]))
        it["whatif_fit"] = bool(re.search(r"\bwhat (?:if|would happen|happens)\b|\bscience\b|\bspace\b", it["caption"], re.I))
    return items


def _topic(cap):
    line = RD_first(cap)
    return (line[:70] + "…") if len(line) > 70 else line or "(no caption)"


def RD_first(cap):
    for line in re.split(r"[\n.!?]", re.sub(r"#\w+|@\w+|https?://\S+", "", cap or "")):
        if len(line.split()) >= 3:
            return line.strip()
    return (cap or "").strip()[:70]


def _norm(t):
    return set(w for w in re.findall(r"[a-z0-9]+", (t or "").lower()) if len(w) > 3)


def pick(cands, seen_links, recent_topics, n_news=5, n_whatif=3, min_lift=2.0, log=print):
    pool = [c for c in cands if c["lift"] >= min_lift and c["link"] and c["link"] not in seen_links]
    pool.sort(key=lambda c: -c["lift"])
    news = [c for c in pool if c["group"] in NEWS_GROUPS][: n_news * 3]
    wi = [c for c in pool if c["group"] == "whatif"][: n_whatif * 5]
    classify(news + wi, log=log)

    def ok(c):
        if c.get("gossip") or c.get("graphic") or c.get("story") is False:
            return False
        words = _norm(c["topic"])
        return not any(len(words & _norm(t)) >= max(2, len(words) // 2) for t in recent_topics)
    out_news, topics, accs = [], [], set()
    for c in news:                                     # one per story, one per account
        if ok(c) and c["account"] not in accs and not any(len(_norm(c["topic"]) & _norm(t)) >= 3 for t in topics):
            out_news.append(c)
            topics.append(c["topic"])
            accs.add(c["account"])
    out_wi, accs = [], set()
    for c in wi:
        if ok(c) and c.get("whatif_fit") and c["account"] not in accs:
            out_wi.append(c)
            accs.add(c["account"])
    return out_news[:n_news], out_wi[:n_whatif]


def message(news, whatif, counts, limits, failed=(), dry=False):
    lines = [("🧪 DRY RUN — " if dry else "") + "🔥 Viral today (vs each account's usual at the same age)"]
    rows = []
    for title, group, off in (("📰 News", news, 0), ("🤯 What If", whatif, len(news))):
        lines.append(f"\n{title}" + ("" if group else ": nothing far above usual"))
        for i, c in enumerate(group):
            n = off + i + 1
            lines.append(f"{n}. {c['topic']} — @{c['account']} · {c['lift']}× usual{' (est.)' if c['est'] else ''}\n   {c['link']}")
            rows.append([(f"🔁 {n}. {c['topic'][:28]}", f"rx:r:{n}"), (f"Skip {n}", f"rx:s:{n}")])
    lines.append(f"\nToday: news {counts.get('news', 0)}/{limits['news_per_day']} · What If "
                 f"{counts.get('whatif', 0)}/{limits['whatif_per_day']}"
                 + (f" · extra allowed: {counts['overrides']}" if counts.get("overrides") else ""))
    if failed:
        lines.append(f"Not readable today: {', '.join('@' + f for f in failed[:8])}" + (f" +{len(failed) - 8} more" if len(failed) > 8 else ""))
    return "\n".join(lines), rows
