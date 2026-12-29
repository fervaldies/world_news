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
import re
import urllib.parse
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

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
             (f"{ch} weekly EN", reels, "weekly_en.yml", wen, SUN), (f"{ch} weekly ES", reels, "weekly_es.yml", wes, SUN)]

# PT / ID weekly (28 Dec 2026): Sunday at the best local time of each account, summer time included. Indonesia: its best hours
# in December were 10:00-13:00 Jakarta; Portuguese Australia: 14:00-17:00 Sydney
WEEKLY_X = [("Australia weekly ID", "aus_news", "weekly_id.yml", "Asia/Jakarta", "11:00"),
            ("World weekly ID", "world_news", "weekly_id.yml", "Asia/Jakarta", "11:30"),
            ("Europe weekly ID", "europe_news", "weekly_id.yml", "Asia/Jakarta", "12:00"),
            ("Australia weekly PT", "aus_news", "weekly_pt.yml", "Australia/Sydney", "16:00"),
            ("World weekly PT", "world_news", "weekly_pt.yml", "America/Sao_Paulo", "11:20"),
            ("Europe weekly PT", "europe_news", "weekly_pt.yml", "America/Sao_Paulo", "11:40")]


def _weekly_x(now):
    """the same shape as JOBS, with today's UTC times (all six are on Sunday in UTC too)"""
    out = []
    for label, repo, wf, zone, hm in WEEKLY_X:
        at = datetime.combine(now.date(), datetime.strptime(hm, "%H:%M").time(), ZoneInfo(zone))
        out.append((label, repo, wf, f"{at.astimezone(timezone.utc):%H:%M}", SUN))
    return out


# Avatar news (28 Dec 2026): (label, videos, zone, local time the first one goes out). news-runner writes and makes them; started LEAD_MIN
# before, so the news are fresh. To stop only these: variable AVATAR_NEWS=off in news-runner.
LEAD_MIN = 90
AVATAR = [("Avatar news Australia", "au_es au_en", "Australia/Sydney", "07:30"),
          ("Avatar news World + Europe ES", "world_es eu_es", "Europe/Madrid", "08:00"),
          ("Avatar news World + Europe EN", "world_en eu_en", "Europe/London", "12:30"),
          # one surprising story in depth, an Instagram trial reel on the Spanish accounts (posted 30-60 min after these times)
          ("Avatar trial Australia", "au-deep_es", "Australia/Sydney", "21:00"),
          ("Avatar trial World + Europe", "world-deep_es eu-deep_es", "Europe/Madrid", "20:00")]


def _avatar(now):
    """the same shape as JOBS, with today's UTC time (summer time included) and the videos"""
    out = []
    for label, videos, zone, hm in AVATAR:
        at = datetime.combine(now.astimezone(ZoneInfo(zone)).date(), datetime.strptime(hm, "%H:%M").time(), ZoneInfo(zone))
        out.append((label, "news-runner", "pack.yml", f"{at.astimezone(timezone.utc) - timedelta(minutes=LEAD_MIN):%H:%M}", None, videos))
    return out


def _on(job):
    """False for a PT / ID daily or weekly whose accounts are all paused (world_news/pt_id_accounts.yml)."""
    m = re.fullmatch(r"(daily|weekly)_(pt|id)\.yml", job[2])
    return not m or A.pt_id.any_allowed(job[0].split()[0].lower(), m.group(2), m.group(1))


# Paused for some days (29 Dec 2026, to save the private repos' minutes): (from, until, the workflows), in UTC. The bot switches them off on
# GitHub, so their own backup schedule stays quiet too, and on again at "until". Old lines can be deleted 3 days after that.
_REELS = ("world-news-reels", "australia-news-reels", "europe-news-reels")
PAUSE = [("2026-12-29T04:00:00Z", "2027-01-01T00:00:00Z", [("news-metrics", "compile.yml")] + [(r, "collect_metrics.yml") for r in _REELS]),
         ("2026-12-30T00:00:00Z", "2027-01-01T00:00:00Z", [(r, f"daily_{lang}.yml") for r in _REELS for lang in ("en", "es")])]


def _paused(repo, wf, now):
    return any(a <= _iso(now) < b and (repo, wf) in jobs for a, b, jobs in PAUSE)


def _pause(book, now):
    """each workflow off once and on once; a failure is tried again on every run and told once"""
    for a, b, jobs in PAUSE:
        end = datetime.fromisoformat(b.replace("Z", "+00:00"))
        if _iso(now) < a or now >= end + timedelta(days=2):
            continue
        do = "disable" if now < end else "enable"
        for repo, wf in jobs:
            rec = book.setdefault(f"{do}/{repo}/{wf}/{b[:10]}", {"n": 0, "state": "trying"})
            rec["day"] = f"{now:%Y-%m-%d}"                           # not forgotten while the pause lasts
            if rec["state"] == "done":
                continue
            try:
                w = f"/repos/{A.OWNER}/{repo}/actions/workflows/{wf}"     # GitHub answers 403 when it is off already
                if ((A.gh("GET", w) or {}).get("state") == "active") != (do == "enable"):
                    A.gh("PUT", f"{w}/{do}", {})
                rec["state"] = "done"
                A.log(f"Schedule: {do}d {repo} {wf}")
            except Exception as e:
                rec["n"] += 1
                A.log(f"Schedule: {do} {repo} {wf} — {type(e).__name__} {getattr(e, 'code', '')}")
                if rec["n"] == 3:
                    A.say(f"⚠️ I couldn't {do} {wf} in {repo} on GitHub. I keep trying; you can also do it there: Actions → the workflow → ⋯.")


def _iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _start(repo, wf, videos=None):
    A.gh("POST", f"/repos/{A.OWNER}/{repo}/actions/workflows/{wf}/dispatches", {"ref": "main", **({"inputs": {"videos": videos}} if videos else {})})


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
    _pause(book, now)
    for label, repo, wf, hm, wd, *more in [j for j in JOBS + _weekly_x(now) if _on(j)] + _avatar(now):
        videos = more[0] if more else None
        if _paused(repo, wf, now):
            continue
        h, m = map(int, hm.split(":"))
        at = now.replace(hour=h, minute=m, second=0, microsecond=0)
        if (wd is not None and at.weekday() != wd) or not at <= now < at + timedelta(hours=WINDOW_H):
            continue
        key = f"{repo}/{wf}/{at:%Y-%m-%d}" + (f"/{videos.split()[0]}" if videos else "")
        rec = book.get(key)
        try:
            if rec is None:
                _start(repo, wf, videos)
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
            if rec["n"] >= (2 if videos else TRIES):
                rec["state"] = "gave_up"
                A.log(f"Schedule: {label} failed {rec['n']} times")
                if videos:
                    A.say(f"⚠️ {label}: GitHub couldn't start writing, tried {rec['n']} times. The other news aren't affected.")
                    continue
                A.say(f"⚠️ {label} wasn't posted today: it failed {TRIES} times (one try an hour). Usually today's "
                      f"news isn't fetched yet — nothing old was posted. Start it from 📰 Daily / 🗓️ Weekly when ready.")
                continue
            _start(repo, wf, videos)
            rec.update(n=rec["n"] + 1, t=_iso(now))
            A.log(f"Schedule: {label} again (try {rec['n']})")
        except Exception as e:
            A.log(f"Schedule: {label} — {type(e).__name__}")
