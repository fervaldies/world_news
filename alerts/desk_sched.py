"""
desk_sched.py — the bot starts the daily / weekly jobs on time (14 Dec 2026).

GitHub's own schedules ran 15–16 h late in December (and the dailies then posted last week's news). This bot is
started every 10 min from outside GitHub and is on time, so on every run it:
  1. starts each job below once its time (UTC) has come (window: 8 h; if the bot was off longer, that one is skipped);
  2. 20+ min later looks at that run: success → done; failed (e.g. the news file isn't fresh yet: the daily script
     stops with "Today's news isn't ready yet") → starts it again an hour later, TRIES times at most, then tells
     Telegram once.
The jobs keep their own GitHub schedules as a backup: they skip what's already posted, and the news fetch skips when
today's file is there. BOT_SCHEDULE=off (repo variable) turns this off. Public log: short lines, no titles.
"""
import os
import urllib.parse
from datetime import datetime, timedelta, timezone

A = None                                         # alerts module
TRIES = 4
WINDOW_H = 8
CHECK_MIN, RETRY_MIN = 20, 60
SUN = 6

# (label, repo, workflow, "HH:MM" UTC, weekday or None) — the times of the workflows' own crons; PT / ID: the times
# written in their (switched-off) crons: 11:00 Brasília, 18:00 Jakarta
JOBS = []
for ch, news, reels, fetch, en, es, wen, wes, pt, idn in (
        ("World", "world_news", "world-news-reels", "02:00", "07:15", "15:15", "07:00", "15:00", "14:20", "11:20"),
        ("Australia", "aus_news", "australia-news-reels", "02:00", "07:30", "16:00", "04:00", "11:00", "14:00", "11:00"),
        ("Europe", "europe_news", "europe-news-reels", "05:00", "09:00", "17:00", "08:30", "16:30", "14:40", "11:40")):
    JOBS += [(f"{ch} news fetch", news, "daily-news.yml", fetch, None),
             (f"{ch} daily EN", reels, "daily_en.yml", en, None), (f"{ch} daily ES", reels, "daily_es.yml", es, None),
             (f"{ch} daily PT", news, "daily_pt.yml", pt, None), (f"{ch} daily ID", news, "daily_id.yml", idn, None),
             (f"{ch} weekly EN", reels, "weekly_en.yml", wen, SUN), (f"{ch} weekly ES", reels, "weekly_es.yml", wes, SUN),
             (f"{ch} weekly PT", news, "weekly_pt.yml", pt, SUN), (f"{ch} weekly ID", news, "weekly_id.yml", idn, SUN)]


def _iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _start(repo, wf):
    A.gh("POST", f"/repos/{A.OWNER}/{repo}/actions/workflows/{wf}/dispatches", {"ref": "main"})


def _last_run(repo, wf, since):
    q = urllib.parse.urlencode({"event": "workflow_dispatch", "per_page": 1, "created": ">=" + since})
    runs = (A.gh("GET", f"/repos/{A.OWNER}/{repo}/actions/workflows/{wf}/runs?{q}") or {}).get("workflow_runs") or []
    return runs[0] if runs else None


def tick(st, now=None):
    if (os.environ.get("BOT_SCHEDULE") or "on").lower() == "off":
        return
    now = now or datetime.now(timezone.utc)
    book = st.setdefault("sched", {})
    for k in [k for k, v in book.items() if v.get("day", "") < (now - timedelta(days=3)).strftime("%Y-%m-%d")]:
        book.pop(k, None)                                            # forget after 3 days
    for label, repo, wf, hm, wd in JOBS:
        h, m = map(int, hm.split(":"))
        at = now.replace(hour=h, minute=m, second=0, microsecond=0)
        if (wd is not None and at.weekday() != wd) or not at <= now < at + timedelta(hours=WINDOW_H):
            continue
        key = f"{repo}/{wf}/{at:%Y-%m-%d}"
        rec = book.get(key)
        try:
            if rec is None:
                _start(repo, wf)
                book[key] = {"day": f"{at:%Y-%m-%d}", "n": 1, "t": _iso(now), "state": "started"}
                A.log(f"Schedule: started {label}")
                continue
            if rec["state"] != "started":
                continue
            since = datetime.fromisoformat(rec["t"].replace("Z", "+00:00"))
            mins = (now - since).total_seconds() / 60
            if mins < CHECK_MIN:
                continue
            run = _last_run(repo, wf, _iso(since - timedelta(minutes=2)))
            if run and run.get("status") != "completed":
                continue                                             # still running
            if run and run.get("conclusion") == "success":
                rec["state"] = "done"
                continue
            if mins < RETRY_MIN:
                continue
            if rec["n"] >= TRIES:
                rec["state"] = "gave_up"
                A.log(f"Schedule: {label} failed {TRIES} times")
                A.say(f"⚠️ {label} wasn't posted today: it failed {TRIES} times (one try an hour). Usually today's "
                      f"news isn't fetched yet — nothing old was posted. Start it from 📰 Daily / 🗓️ Weekly when ready.")
                continue
            _start(repo, wf)
            rec.update(n=rec["n"] + 1, t=_iso(now))
            A.log(f"Schedule: {label} again (try {rec['n']})")
        except Exception as e:
            A.log(f"Schedule: {label} — {type(e).__name__}")
