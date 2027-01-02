"""
desk_breaking.py — 🧪 every breaking story also goes out as an Instagram trial reel (Fer, 1 Jan 2027).

The alert comes to Telegram as always, with its buttons. Right after it the bot starts breaking_trials.yml, a job of its own, so the
buttons never wait. For each story: Gemini writes it from the news articles and checks it against them (two checks at most; it fails =
no trial), then one trial reel per account, each in its own colour, background and music:
  every Spanish account that can post trials; Australian stories also on Australia EN.
Only trial reels: never YouTube, Facebook or a normal post. Instagram shows a good one to the followers by itself, like the daily trial.
When Gemini fails, Claude Code does it on Fer's Pro plan (claude_pro.py), never the paid API. At most LIMITS.TRIALS_DAY a day and account, two places kept for the two automatic
ones (daily + avatar). If today's posts can't be counted, nothing is posted.
Telegram: one video per story with 🗑 buttons for 30 minutes, and "📤 Post it as a normal video" when one goes viral.
On / off: type /breakingtrials on | off (off at first). This job never writes the bot's state: it lists its posts in trial_file.SIDE, which the bot reads.

    python3 alerts/desk_breaking.py check | make      env ALERT_ID (empty = the newest), TEST=true (make + send, post nothing)
Button codes: bd:<channel>:<lang>:<media>:<minute> (delete), bn:<media> (post as normal). Public log: counts only.
"""
import json
import os
import statistics
import random
import re
import sys
import time
import unicodedata

import claude_pro
from datetime import timedelta

A = None                                       # alerts module
D = None                                       # desk module
WF = "breaking_trials.yml"
SUM_H = 9                                      # Sydney hour of the daily summary
OWN = 2                                        # the daily trial and the avatar trial go out by themselves
OWN_KINDS = ("daily", "replicate")
DELETE_MIN = 30
PAUSE = 1.5
ORDER = ("australia", "world", "europe")       # the account that gains most from trials first


# ── in the bot ───────────────────────────────────────────────────────────────
def on(st):
    return st.get("breaking_trials") == "on"            # off until Fer types /breakingtrials on


def start(st, aid):
    """After the state is saved (the job reads the alert from it). Never fatal: the alert itself is already sent."""
    if not aid or not on(st):
        return
    try:
        A.gh("POST", f"/repos/{A.OWNER}/world_news/actions/workflows/{WF}/dispatches", {"ref": "main", "inputs": {"alert": aid}})
        A.log("Breaking trials started")
    except Exception as e:
        A.log(f"Breaking trials not started ({type(e).__name__} {getattr(e, 'code', '')})")
        A.say("⚠️ The trial reels of this alert couldn't be started. The buttons above work as always.")


def switch(st, word):
    if word in ("on", "off"):
        st["breaking_trials"] = word
    A.say(f"🧪 Breaking news as trial reels: {'on' if on(st) else 'off'}.\nChange it with /breakingtrials on or /breakingtrials off.")
    return None


def delete_tap(st, parts, msg):
    ck, lang, media, until = parts[1], parts[2], parts[3], int(parts[4])
    if A.now().timestamp() / 60 > until:
        A.drop_buttons(msg)
        A.say("⌛ The delete buttons have expired: delete it in the Instagram app.")
        return None
    try:
        D.AUTO.delete_one(ck, lang, "ig", media)
        for p in st.get("trial_posts", []):
            if p.get("media") == media:
                p["final"] = True
        st.setdefault("trial_deleted", []).append(media)            # its post may not be in the list yet
        st["trial_deleted"] = st["trial_deleted"][-50:]
        A.say(f"🗑 Trial deleted: {D.TRIALS.label(ck, lang)}.")
    except Exception as e:
        A.say(f"⚠️ {D.TRIALS.label(ck, lang)}: not deleted ({str(e)[:100]}). Delete it in the app.")
    return None


def viral_buttons(p):
    return [[("📤 Post it as a normal video", f"bn:{p['media']}")]] if p.get("yaml") else None


def normal_tap(st, parts, msg):
    """A trial that did well → the usual special edition in EN + ES, shown here to approve first."""
    A.drop_buttons(msg)
    p = next((x for x in st.get("trial_posts", []) if x.get("media") == parts[1]), None)
    if not p or not p.get("yaml"):
        A.say("⌛ I no longer have that text. Use 🔴 Special with the same topic.")
        return None
    if p.get("normal"):
        A.say("That one was already started.")
        return None
    p["normal"] = A.iso()
    ck, y = p["channel"], {k: v for k, v in p["yaml"].items() if k != "breaking_lead"}      # hours later: no longer "breaking"
    jid = D.new_job(st, [{"type": "special", "kind": "special", "channel": ck, "lang": l, "yaml": y,
                          "label": f"{D.CH[ck].split()[0]} Special {l.upper()}"} for l in ("en", "es")], "breaking")
    A.say("🎬 Making the normal EN + ES videos. They come here to approve before posting.")
    return ("post", jid)


def daily_summary(st):
    """Once a day from SUM_H Sydney: the breaking trials whose 48 h are over. Uses the views already read: nothing is asked to Instagram."""
    now = A.now().astimezone(A.SYD)
    day = now.date().isoformat()
    if now.hour < SUM_H or st.get("brk_summary") == day:
        return
    gone, stories = set(st.get("trial_deleted") or []), {}
    for p in st.get("trial_posts", []):
        if str(p.get("batch", "")).startswith("brk-") and not p.get("told") and p.get("media") not in gone:
            stories.setdefault(p["batch"], []).append(p)
    ready = [ps for ps in stories.values() if all(p.get("final") for p in ps)]
    posts = [p for ps in ready for p in ps]
    if posts:
        A.say(summary_text(ready, posts))
    for p in posts:
        p["told"] = True
    st["brk_summary"] = day


def summary_text(ready, posts):
    read = [p for p in posts if p.get("views") is not None]
    viral = sum(1 for p in posts if p.get("viral"))
    lines = [f"🧪 Breaking trials: results after 48 h\n{len(ready)} {'story' if len(ready) == 1 else 'stories'} · {len(posts)} {'trial' if len(posts) == 1 else 'trials'} · "
             f"{sum(p['views'] for p in read):,} views · {viral} went viral" + (" 🔥" if viral else "")]
    if len(read) < len(posts):
        lines.append(f"({len(posts) - len(read)} without views: Instagram didn't give them)")
    accs = sorted({(p["channel"], p["lang"]) for p in read}, key=lambda a: (ORDER.index(a[0]), a[1] != "es"))
    if accs:
        lines.append("\nBy account (typical views of a trial):")
    for a in accs:
        mine = [p for p in read if (p["channel"], p["lang"]) == a]
        usual = next((p["usual"] for p in reversed(mine) if p.get("usual")), None)
        lines.append(f"• {D.TRIALS.label(*a)}: {len(mine)} {'trial' if len(mine) == 1 else 'trials'}, {statistics.median(p['views'] for p in mine):,.0f} views"
                     + (f" (usual reel: {usual:,.0f})" if usual else ""))
    rank = sorted(([p for p in ps if p.get("views") is not None] for ps in ready), key=lambda ps: -sum(p["views"] for p in ps))
    rank = [ps for ps in rank if ps]

    def one(ps):
        each = " · ".join(f"{A.CHANNELS[p['channel']]['flag']} {p['lang'].upper()} {p['views']:,}" for p in ps)
        return f"{ps[0]['topic']}: {sum(p['views'] for p in ps):,} views" + (f" ({each})" if len(ps) > 1 else f" ({each.rsplit(' ', 1)[0]})") \
            + (" 🔥" if any(p.get("viral") for p in ps) else "")
    if rank:
        lines.append("\nBest stories:")
        lines += [f"{i}. {one(ps)}" for i, ps in enumerate(rank[:3], 1)]
    if len(rank) > 3:
        lines.append(f"\nWeakest: {one(rank[-1])}")
    return "\n".join(lines)


# ── in the job ───────────────────────────────────────────────────────────────
def load():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import alerts as a
    import desk_breaking as me                 # the copy the other modules see
    for m in (me, sys.modules[__name__]):
        m.A, m.D = a, a.DESK
    for m in (a.DESK.TRIALS, a.DESK.AUTO, a.DESK.LIMITS):
        m.A, m.D = a, a.DESK


def the_alert(st):
    aid = (os.environ.get("ALERT_ID") or "").strip()
    al = st.get("alerts") or {}
    if not aid and al:
        aid = max(al, key=lambda k: al[k]["t"])
    return aid, (al.get(aid) or {}).get("items") or []


def accounts_for(item, accounts):
    acc = [(c, l) for c, l in accounts if l == "es" or (c, l) == ("australia", "en") == (item["channel"], "en")]
    return sorted(acc, key=lambda a: (ORDER.index(a[0]), a[1] != "es"))


def rooms(accounts):
    """{account: trials that may still go out today}. Raises when today's posts can't be read: then nothing is posted."""
    today = A.now().astimezone(A.SYD).date()
    n, own = {}, {}
    for ck, lang, kind, trial, at in D.LIMITS._records():
        if trial and at.astimezone(A.SYD).date() == today:
            n[ck, lang] = n.get((ck, lang), 0) + 1
            if kind in OWN_KINDS:
                own[ck, lang] = own.get((ck, lang), 0) + 1
    return {a: max(0, D.LIMITS.TRIALS_DAY - n.get(a, 0) - max(0, OWN - own.get(a, 0))) for a in accounts}


def articles(item):
    out = []
    for q in (item["topic"], " ".join(sorted(A.words(item["headline"]), key=len, reverse=True)[:3])):
        try:
            out += [f"- {x.get('publishedAt', '')[:10]} · {(x.get('source') or {}).get('name', '')}: {x.get('title', '')} — "
                    f"{x.get('description', '')} {str(x.get('content') or '')[:400]} [{x.get('url', '')}]" for x in A.gnews("search", q=q, sortby="publishedAt")]
        except Exception as e:
            A.log(f"GNews (check): {type(e).__name__}")
        if len(out) >= 3:
            break
        time.sleep(PAUSE)
    return out


def check(y, item, arts, only=None):
    """[] when every line holds, else what is wrong. No readable answer = not checked = wrong.
    only: the repaired lines {number: evidence} — the other lines already passed."""
    todo = [i for i in range(len(y["news_en"])) if only is None or i + 1 in only]
    lines = "\n".join(f"{i + 1}. EN: {y['news_en'][i]}\n   ES: {y['news_es'][i]}" + (f"\n   Evidence: {only[i + 1]}" if only else "") for i in todo)
    ask = (
        "You are a strict fact checker for a news channel. Nobody reads this before it is published. Check each numbered line against the "
        "articles below and a web search. A line is WRONG if a source contradicts it, if it states as fact what the sources only "
        "suspect, claim or plan, if it has a number, name, quote, place or date you can't find in any source, or if the Spanish says "
        f"something else than the English. Older background that is correct is fine, and so is a weekday that fits a date in the sources. "
        "The articles below are only a few of those that exist: search the web for anything they don't mention before you call a line wrong. "
        + ("Each line comes with the evidence it was written from: use it as a source too. " if only else "") +
        f"Today is {A.now().astimezone(A.SYD):%d %B %Y}.\n"
        'Answer with JSON only: {"checked": <number of lines checked>, "wrong": [{"line": <n>, "why": "<max 15 words>"}]}\n\n'
        f"Story: {item['headline']}\n\nLines:\n{lines}\n\nArticles:\n" + ("\n".join(arts) or "(none)"))
    for who in (A.gemini, A.claude):                                # Claude Code only if Gemini gives no usable check
        try:
            d = A.json_from(who(ask, search=True, max_tokens=1500))
            if int(d.get("checked") or 0) >= len(todo) and isinstance(d.get("wrong"), list):
                return [f"line {w.get('line')}: {str(w.get('why'))[:120]}" for w in d["wrong"]]
        except Exception as e:
            A.log(f"Check by {who.__name__}: {type(e).__name__}")
    raise ValueError("nobody could check it")


def repair(y, item, arts, wrong):
    """Claude Code looks up the lines that failed and corrects them, or puts another proven fact there. → (new text, {line: evidence}).
    A line counts only with a page its own search really opened, or one of the articles."""
    ask = (
        "You repair a short news text before it is published without anyone reading it. Lines marked FAILED didn't pass a fact check, sometimes "
        "only because the checker found no source. Search the web for each of them. If a reliable source proves it, keep it. If not, correct it "
        "to what the sources say, or replace it with another recent, proven fact of the same story that no other line tells. Under 18 words, "
        "factual, no source names; claims stay claims (\"according to ...\"). The Spanish is natural Spain Spanish and says exactly the same.\n"
        'Answer with JSON only: {"lines": [{"line": <n>, "en": "...", "es": "...", "url": "<the page that proves it>", "quote": "<the words of that '
        'page that prove it, max 40 words>"}]} with every FAILED line and no other.\n\n'
        f"Story: {item['headline']}\nToday: {A.now().astimezone(A.SYD):%d %B %Y}\n\n"
        + "\n".join(f"{i + 1}. {'FAILED (' + wrong[i + 1] + ')' if i + 1 in wrong else 'ok'} EN: {e} | ES: {s}"
                    for i, (e, s) in enumerate(zip(y["news_en"], y["news_es"]))) + "\n\nArticles:\n" + "\n".join(arts))
    text, found = claude_pro.ask_sources(ask, search=True)
    known = {u["url"].rstrip("/") for u in found} | {u.rstrip("/") for u in re.findall(r"\[(https?://[^\]\s]+)\]", "\n".join(arts))}
    new, proof = {**y, "news_en": list(y["news_en"]), "news_es": list(y["news_es"])}, {}
    for x in A.json_from(text)["lines"]:
        n = int(x["line"])
        if n in wrong and str(x.get("url") or "").rstrip("/") in known and all(str(x.get(k) or "").strip() for k in ("en", "es", "quote")):
            new["news_en"][n - 1], new["news_es"][n - 1] = str(x["en"]).strip(), str(x["es"]).strip()
            proof[n] = f"{str(x['quote'])[:400]} [{x['url']}]"
    if set(proof) != set(wrong):
        raise ValueError("lines without a source")
    return new, proof


def write(item):
    """The checked text, or an exception. Two checks at most."""
    arts = articles(item)
    if not arts:
        raise Exception("no articles to check it with")
    note = D.AUTO.HEDGE
    for k, first in ((1, "gemini"), (2, "claude")):               # the other one writes when the first can't
        time.sleep(PAUSE)                                          # GNews: one search a second
        y, who = A.write_special(item["channel"], item["topic"], item["headline"] + note, first)
        bad = D.AUTO.check_special(y, ["en", "es"])
        form = bool(bad)
        bad = [bad] if bad else check(y, item, arts)
        A.log(f"Text {k} by {who}: {len(bad)} problem(s)")
        if not bad:
            return y
        if k == 1 and not form and claude_pro.on():             # keep the good lines, repair only the others
            try:
                wrong = {int(re.match(r"line (\d+)", b)[1]): b.split(": ", 1)[1] for b in bad}
                new, proof = repair(y, item, arts, wrong)
                worse = D.AUTO.check_special(new, ["en", "es"])
                left = [worse] if worse else check(new, item, arts, proof)
                A.log(f"{len(wrong)} line(s) repaired: {len(left)} problem(s)")
                if not left:
                    return new
                bad = left
                break
            except Exception as e:
                A.log(f"Repair: {type(e).__name__}")              # then the other writer starts again, as before
        note = D.AUTO.HEDGE + "\nAn earlier version had these mistakes, avoid them: " + "; ".join(bad)
    raise Exception("the facts didn't pass the check (" + "; ".join(bad)[:200] + ")")


def for_channel(y, ck):
    """The same text under the name of the account it goes to."""
    out = {**y, "breaking_lead": True}
    for l, name in zip(("en", "es"), A.CHANNELS[ck]["names"]):
        out[f"title_{l}"] = "\n".join([name] + str(y[f"title_{l}"]).split("\n")[1:])
    return out


TAGS = {("australia", "es"): "#Noticias #UltimaHora #Australia #NoticiasAustralia", ("australia", "en"): "#News #Breaking #Australia #AustraliaNews",
        ("world", "es"): "#Noticias #UltimaHora #NoticiasDelMundo", ("europe", "es"): "#Noticias #UltimaHora #Europa"}


def caption(y, ck, lang):
    """The news first (only the first line shows before "more"), then the rest, the topic as a hashtag."""
    es, news = lang == "es", y[f"news_{lang}"]
    topic = (str(y[f"title_{lang}"]).split("\n") + ["", "", ""])[2]
    plain = "".join(c for c in unicodedata.normalize("NFD", topic.title()) if c.isascii() and c.isalnum())
    return "\n".join([f"🚨 {news[0]}", "", "Lo que se sabe hasta ahora:" if es else "What we know so far:", *(f"• {x}" for x in news[1:]), "",
                      "Síguenos para saber cómo continúa esta noticia." if es else "Follow us to see how this story develops.", "",
                      TAGS.get((ck, lang), "#Noticias" if es else "#News") + (f" #{plain}" if plain and not plain.isdigit() else "")]) + "\n"


def posted_before(aid):
    """{(batch, channel, lang)} already out: a job started twice posts nothing twice. Unreadable = stop."""
    import base64
    import urllib.error
    import trial_file as F
    try:
        r = A.gh("GET", f"/repos/{A.STATE_REPO}/contents/{F.SIDE}?ref={A.STATE_BRANCH}")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return set()
        raise
    return {(p.get("batch"), p["channel"], p["lang"]) for p in json.loads(base64.b64decode(r["content"]).decode() or "[]")
            if str(p.get("batch", "")).startswith(f"brk-{aid}-")}


def gh_out(**kv):
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.writelines(f"{k}={v}\n" for k, v in kv.items())


def plan(st):
    """(alert id, [(number, story, accounts)]): the most important story first, while the accounts have room."""
    aid, items = the_alert(st)
    acc = D.TRIALS.accounts()
    room, done, out = rooms(acc), posted_before(aid), []
    for i, it in enumerate(items):
        mine = [a for a in accounts_for(it, acc) if room[a] > 0 and (f"brk-{aid}-{i}", *a) not in done]
        for a in mine:
            room[a] -= 1
        if mine:
            out.append((i, it, mine))
    return aid, out


def check_step():
    st = A.load_state()
    test = os.environ.get("TEST") == "true"
    aid, todo = plan(st) if test or on(st) else ("", [])
    need = {a[0] for _, _, acc in todo for a in acc}
    A.log(f"{len(todo)} stories, {sum(len(x[2]) for x in todo)} trial reels" if todo else "Nothing to make (off, no alert, or today's trials are used up)")
    gh_out(go="true" if todo else "false", alert=aid, **{f"need_{c}": "true" if c in need else "false" for c in ORDER})


def make():
    import trial_file as F
    test = os.environ.get("TEST") == "true"
    os.environ["GITHUB_TOKEN"] = A.PAT
    os.makedirs("logs", exist_ok=True)
    st = A.load_state()
    aid, todo = plan(st)
    total, skipped = 0, []
    for i, it, acc in todo:
        try:
            text = write(it)
        except Exception as e:
            A.log(f"Story {i + 1}: no text ({type(e).__name__})")
            skipped.append(f"{it['topic']}: {str(e)[:220] or type(e).__name__}")
            continue
        job = {"jobs": {"brk": {"t": A.iso(), "topic": it["topic"]}}, "trial_posts": []}
        cols, out, first, failed = random.sample(D.TRIALS.TINTS, len(acc)), [], None, []
        for n, (ck, lang) in enumerate(acc):
            logf = os.path.abspath(f"logs/{i}_{ck}_{lang}.log")
            task = {"type": "special", "kind": "trial", "trial": True, "channel": ck, "lang": lang, "yaml": for_channel(text, ck), "order": "",
                    "tint": cols[n][1], "tint_name": cols[n][0], "slot": n + 1, "batch": f"brk-{aid}-{i}", "graduation": "SS_PERFORMANCE",
                    "label": D.TRIALS.label(ck, lang)}
            ok = False
            try:
                r = D.render(task, logf)
                if r:
                    with open(r[1], "w", encoding="utf-8") as f:       # instead of the weekly-style caption of the video maker
                        f.write(caption(task["yaml"], ck, lang))
                ok = bool(r) and (test or D.TRIALS.post_trial(task, r[0], r[1], logf, D.reels_dir(ck), "brk", job))
            except Exception as e:
                with open(logf, "a") as f:
                    f.write(f"\n{type(e).__name__}: {e}\n")
            A.log(f"Story {i + 1}, {ck} {lang}: {'ok' if ok else 'failed'}")
            if not ok:
                failed.append(task["label"])
                A.tg_file("sendDocument", "document", logf, chat_id=A.CHAT, caption=f"⚠️ Breaking trial, {task['label']}: failed — log")
                continue
            out.append(task)
            first = first or r[0]
            if not test:
                job["trial_posts"][-1]["yaml"] = task["yaml"]       # for "post it as a normal video"
                try:
                    F.save_posts(A, [job["trial_posts"][-1]])
                except Exception as e:
                    A.log(f"Not saved for the viral watch ({type(e).__name__})")
        total += len(out)
        if out:
            report(it, text, out, [] if test else job["trial_posts"], failed, first, test)
    if skipped:
        A.say("🧪 No trial reel for:\n" + "\n".join("• " + s for s in skipped) + "\nYou can still post it with the buttons of the alert.")
    A.log(f"{total} trial reels {'made, none posted (test)' if test else 'posted'}, {len(skipped)} stories skipped")


def report(it, text, out, posts, failed, video, test):
    cap = (("🧪 TEST, not posted: " if test else "🧪 Posted as trial reels: ") + it["topic"] + "\n" + " · ".join(t["label"] for t in out)
           + ("\n⚠️ Failed: " + ", ".join(failed) if failed else "") + "\n\nCaption:\n" + caption(text, it["channel"], "es"))
    until = int((A.now() + timedelta(minutes=DELETE_MIN)).timestamp() // 60)
    extra = {}
    if posts:
        cap = cap[:960] + f"\n\nWrong? Delete within {DELETE_MIN} min:"
        extra["reply_markup"] = json.dumps({"inline_keyboard": [[{"text": f"🗑 {D.TRIALS.label(p['channel'], p['lang'])}",
                                            "callback_data": f"bd:{p['channel']}:{p['lang']}:{p['media']}:{until}"}] for p in posts]})
    A.tg_file("sendVideo", "video", video, chat_id=A.CHAT, supports_streaming="true", caption=cap[:1020], **extra)


if __name__ == "__main__":
    load()
    try:
        {"check": check_step, "make": make}[sys.argv[1]]()
    except Exception as e:
        A.log(f"Stopped: {type(e).__name__}")                      # no details in the public log
        A.say(f"⚠️ The breaking-news trial reels stopped ({type(e).__name__}). The normal buttons of the alert still work.")
        sys.exit(1)
