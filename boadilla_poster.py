#!/usr/bin/env python3
"""Posts the Hola Boadilla videos Fer approved in Telegram (boadilla_poster.yml).
list → due=<n> for the workflow · post → posts what is approved and due, with world-news-reels' upload_instagram.py,
and then on YouTube (boadilla_youtube.py). A YouTube problem never touches the other posts.
youtube <id> → only YouTube, for a video that is already posted and isn't there yet.
Never twice: "posting" is saved first; if a run dies after that, or the uploader fails once it may have published, it is
never tried again by itself. Same-day check: a changed or cancelled source page stops the post and asks Fer."""
import html
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "alerts"))
from boadilla_queue import Queue, now, when  # noqa: E402  (the same file the bot uses)

UPLOADER = os.path.abspath(os.environ.get("UPLOADER_DIR", "wnr"))
TOO_LATE_H, TRIES = 12, 3
BAD = r"\b(cancelad[oa]s?|suspendid[oa]s?|aplazad[oa]s?)\b"
# the news uploader, without its news parts: no location, no news records, only our own comment
RUN = """
import json, os, sys, types
sys.path.insert(0, os.getcwd())
m = json.load(open(sys.argv[1], encoding="utf-8"))
X = types.ModuleType("post_extras")
X.cover_path = lambda *a: m["cover_path"]
X.location_id = lambda *a, **k: None
sys.modules["post_extras"] = X
import upload_instagram as U
U.push_record = lambda *a, **k: None
U.push_pending_records = lambda *a, **k: None
if not m.get("comment"):
    U.post_instagram_comment = lambda *a, **k: None
U.COMMENT_ES = U.COMMENT_EN = m.get("comment") or ""
U.upload_to_instagram(m["video_path"], m["caption"], m["lang"], caption_path="")
"""


def tell(text):
    bot, chat = os.environ.get("TELEGRAM_ALERTS_BOT_TOKEN"), os.environ.get("TELEGRAM_ALERTS_CHAT_ID")
    try:
        data = urllib.parse.urlencode({"chat_id": chat, "text": text}).encode()
        urllib.request.urlopen(f"https://api.telegram.org/bot{bot}/sendMessage", data=data, timeout=20).read()
    except Exception:
        print("(Telegram message not sent)")


def page(url):
    r = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; source-check/1.0)"})
    with urllib.request.urlopen(r, timeout=40) as f:
        t = f.read().decode("utf-8", "replace")
    t = re.sub(r"<(script|style)\b.*?</\1>", " ", t, flags=re.S | re.I)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", t))).lower()


def source_problem(m):
    """checks = [{"url", "must": [words that must still be there], "bad": how many "cancelado…" words it had when written}]"""
    for n, c in enumerate(m.get("checks") or []):
        if n:
            time.sleep(10)                                   # the town hall asks for 10 s between pages
        try:
            t = page(c["url"])
        except Exception as e:
            return f"I couldn't open the source to check it today ({type(e).__name__}): {c['url']}"
        gone = [w for w in c.get("must") or [] if w.lower() not in t]
        if gone:
            return f"The source page no longer says: {', '.join(gone)}\n{c['url']}"
        if len(re.findall(BAD, t)) > c.get("bad", 0):
            return f"The source page now mentions something cancelled or postponed:\n{c['url']}"
    return None


def upload(m, video, cover, td):
    L, job = m["lang"].upper(), os.path.join(td, "job.json")
    with open(job, "w", encoding="utf-8") as f:
        json.dump({"video_path": video, "cover_path": cover, "caption": m["caption"], "comment": m.get("comment"), "lang": m["lang"]}, f)
    keep = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG")}
    env = {**keep, f"INSTAGRAM_{L}_TOKEN": os.environ["INSTAGRAM_TOKEN"], f"INSTAGRAM_{L}_USER_ID": os.environ["BOADILLA_INSTAGRAM_USER_ID"],
           f"FACEBOOK_{L}_PAGE_ID": os.environ["BOADILLA_FACEBOOK_PAGE_ID"], "GITHUB_TOKEN": os.environ["GH_PAT"], "PYTHONUNBUFFERED": "1",
           "GITHUB_REPOSITORY": "fervaldies/world-news-reels", "IG_STORY": "1"}
    p = subprocess.run([sys.executable, "-c", RUN, job], cwd=UPLOADER, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, timeout=1800)
    return p.stdout                                          # never printed: this log is public


def youtube(q, m, video, td):
    """→ (is it there, the sentence for Telegram). "uploading" is saved first: after a crash nobody uploads it again by itself"""
    if not os.environ.get("BOADILLA_YOUTUBE_REFRESH_TOKEN") or m.get("youtube"):
        return False, ""
    q.save(m, youtube="uploading")
    job = os.path.join(td, "yt.json")
    with open(job, "w", encoding="utf-8") as f:
        json.dump({"video_path": video, "title": m["title"], "caption": m["caption"], "lang": m["lang"]}, f)
    keep = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG", "YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET")}
    env = {**keep, "YOUTUBE_REFRESH_TOKEN": os.environ["BOADILLA_YOUTUBE_REFRESH_TOKEN"], "CHANNEL_ID": os.environ.get("BOADILLA_YOUTUBE_CHANNEL_ID", ""),
           "GITHUB_TOKEN": os.environ["GH_PAT"], "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        p = subprocess.run([sys.executable, os.path.join(HERE, "boadilla_youtube.py"), job], cwd=UPLOADER, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=900)
        out, code = p.stdout, p.returncode
    except subprocess.TimeoutExpired:
        out, code = "", None
    vid = re.search(r"YOUTUBE ID (\S+)", out)
    if vid:
        q.save(m, youtube=vid.group(1))
        return True, f"\n▶️ https://youtube.com/shorts/{vid.group(1)}"
    why = ("today's YouTube limit is reached" if code == 75 else "the login belongs to another channel" if "WRONG CHANNEL" in out
           else "YouTube's login has expired: renew it with boadilla/youtube_token.py" if "invalid_grant" in out else "YouTube's answer wasn't clear, look at the channel first")
    q.save(m, youtube="" if code == 75 or "WRONG CHANNEL" in out or "invalid_grant" in out else "failed")
    return False, f"\n⚠️ Not on YouTube: {why}."


def post(q, m):
    m = q.fresh(m)
    if m["status"] == "posting":                             # an earlier run died half way: it may be online
        q.save(m, "failed", why="stopped half way")
        return tell(f"⚠️ «{m['title']}»: the posting stopped half way. Look at Instagram and Facebook before posting it again; I won't retry.")
    if m["status"] != "approved":
        return
    if (now() - when(m["when"])).total_seconds() > TOO_LATE_H * 3600:
        return q.save(m, "held", why="It is more than 12 hours late.", told=False)
    bad = source_problem(m)
    if bad:
        return q.save(m, "held", why=bad, told=False)
    with tempfile.TemporaryDirectory() as td:
        video = q.download(m, m["video"], td)
        cover = q.download(m, m["cover"], td) if m.get("cover") else None
        if q.fresh(m)["status"] != "approved":               # Fer tapped "Don't post it" meanwhile
            return
        q.save(m, "posting")
        try:
            out = upload(m, video, cover, td)
        except subprocess.TimeoutExpired as e:
            out = e.stdout or b""
            out = out.decode("utf-8", "replace") if isinstance(out, bytes) else out
    ig = re.search(r"✅ Published! Post ID: (\S+)", out)
    fb = "✅ Facebook Reel submitted" in out
    if ig:
        q.save(m, "posted", instagram=ig.group(1), facebook=fb)
        yt, line = only_youtube(q, m)
        on = ["Instagram"] + ["Facebook"] * fb + ["YouTube"] * yt
        return tell(f"🏰 Posted on {' and '.join([', '.join(on[:-1]), on[-1]]) if len(on) > 1 else on[0]}: «{m['title']}»" + line
                    + ("" if fb else "\n⚠️ Facebook did NOT take it: share it there by hand."))
    if "🚀 Publishing to Instagram" in out:                   # it asked Instagram to publish: maybe online
        q.save(m, "failed", why="unclear answer from Instagram")
        return tell(f"⚠️ «{m['title']}»: Instagram's answer wasn't clear. Look at the account before posting it again; I won't retry.")
    n = m.get("tries", 0) + 1                                # failed before publishing: safe to try again
    q.save(m, "approved" if n < TRIES else "failed", tries=n)
    tell(f"⚠️ «{m['title']}» is not posted yet (try {n} of {TRIES})." + (" I'll try again soon." if n < TRIES else " I've stopped trying."))


def only_youtube(q, m):
    try:
        with tempfile.TemporaryDirectory() as td:
            return youtube(q, m, q.download(m, m["video"], td), td)
    except Exception as e:                                   # never an error for the posts that are already out
        print(f"YouTube: {type(e).__name__}")
        return False, "\n⚠️ Not on YouTube: something broke. Look at the channel first."


def main():
    q = Queue(os.environ["GH_PAT"])
    if sys.argv[1:2] == ["youtube"]:
        m = next((m for m in q.items() if m["id"] == sys.argv[2]), None)
        if not m or m["status"] != "posted" or m.get("youtube"):
            sys.exit("not a posted video, or already on YouTube")
        return tell(f"🏰 «{m['title']}»: " + (lambda ok, line: ("now also on YouTube" if ok else "") + line)(*only_youtube(q, m)))
    due = [m for m in q.items() if m["status"] in ("approved", "posting") and when(m["when"]) <= now()]
    print(f"{len(due)} due")
    if sys.argv[1:] == ["list"]:
        if os.environ.get("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"], "a") as f:
                f.write(f"due={len(due)}\n")
        return
    for m in due:
        post(q, m)


if __name__ == "__main__":
    main()
