"""
desk_limits.py — how much is posted per account and day (Fer, 23 Dec 2026).

News: a suggestion, never a block. When a news job started in Telegram would take an account over its suggested number
of posts today, the bot asks first: post them all, only the accounts with room, or don't post.
Suggested: NEWS_TOP a day on the strong accounts (STRONG), NEWS_OTHER on the rest.
Trials: at most TRIALS_DAY trial reels per account and day, everything counted: 2 go out by themselves (the daily job's own and
the avatar's story), the breaking news (desk_breaking.py) and the ones made from Telegram (10 since 1 Jan 2027, was 3).

"Today" is Sydney's day. Counted from the post records in news-metrics (posts/…, written after every Instagram post) and
from the jobs still on their way. If the records can't be read: news goes on without asking, trials keep the cap of the
run. Not counted and never asked: Record, Quick explainers, Replicate (they aren't news) and 📅 Plan (already chosen).
Button codes: lim:<job>:all|room|no. Public log: counts only.
"""
import os
from datetime import timedelta

A = None                                       # alerts module
D = None                                       # desk module
NEWS_TOP = int(os.environ.get("NEWS_PER_DAY_TOP") or 3)
NEWS_OTHER = int(os.environ.get("NEWS_PER_DAY_OTHER") or 1)
TRIALS_DAY = int(os.environ.get("TRIALS_PER_DAY") or 10)
TAP_MAX = 3                                    # from one tap in Telegram
STRONG = {("australia", "es"), ("world", "es"), ("europe", "es"), ("australia", "en")}
NOT_NEWS_JOBS = ("record", "quick")
NOT_NEWS_KINDS = ("record", "quick_explainer", "replicate", "longform", "longform_reel", "story")
LIVE = ("queued", "making", "posting")
ASK_H = 12                                     # an unanswered question is dropped after this


def suggested(ck, lang):
    return NEWS_TOP if (ck, lang) in STRONG else NEWS_OTHER


def _records():
    """[(channel, lang, kind, trial, posted_at)] of the Instagram posts of the last two UTC days (one GraphQL call per 60)."""
    today = A.now()
    days = [(today - timedelta(days=k)).strftime("%Y-%m-%d") for k in (0, 1)]
    owner, repo = A.STATE_REPO.split("/")

    def q(body):
        r = A.gh("POST", "/graphql", {"query": f'{{repository(owner:"{owner}",name:"{repo}"){{{body}}}}}'})
        if r.get("errors") or not (r.get("data") or {}).get("repository"):
            raise RuntimeError("records not readable")
        return r["data"]["repository"]
    months = sorted({d[:7] for d in days})
    got = q(" ".join(f'm{i}:object(expression:"main:posts/{m}"){{...on Tree{{entries{{name}}}}}}' for i, m in enumerate(months)))
    names = [f"posts/{m}/{e['name']}" for i, m in enumerate(months) for e in ((got.get(f"m{i}") or {}).get("entries") or [])
             if e["name"][:10] in days and "_instagram_" in e["name"]]
    import json
    out = []
    for k in range(0, len(names), 60):
        part = names[k:k + 60]
        got = q(" ".join(f'f{i}:object(expression:"main:{n}"){{...on Blob{{text}}}}' for i, n in enumerate(part)))
        for i in range(len(part)):
            try:
                r = json.loads((got.get(f"f{i}") or {}).get("text") or "")
                out.append((r["channel"], r["lang"], str(r.get("kind")), bool(r.get("trial")), A.parse_iso(r["posted_at"])))
            except Exception:
                continue
    return out


def counts(st=None, skip=None):
    """({(channel, lang): news posts today}, {(channel, lang): trials today}), or None when the records can't be read."""
    try:
        rec = _records()
    except Exception as e:
        A.log(f"Post count not available ({type(e).__name__})")
        return None
    today = A.now().astimezone(A.SYD).date()
    news, trials = {}, {}
    for ck, lang, kind, trial, at in rec:
        if at.astimezone(A.SYD).date() == today and (trial or kind not in NOT_NEWS_KINDS):
            d = trials if trial else news
            d[ck, lang] = d.get((ck, lang), 0) + 1
    for jid, j in ((st or {}).get("jobs") or {}).items():      # on their way, not in the records yet
        if jid == skip or j.get("status") not in LIVE or A.now() - A.parse_iso(j["t"]) > timedelta(hours=6):
            continue
        if j.get("label") in NOT_NEWS_JOBS or j.get("replicate"):
            continue
        for t in j.get("tasks") or []:
            d = trials if t.get("trial") else news
            k = (t.get("channel"), t.get("lang"))
            d[k] = d.get(k, 0) + 1
    return news, trials


# ── 🧪 trials: a cap ─────────────────────────────────────────────────────────
def trials_room(st=None):
    """f(channel, lang) → how many trials may still go out today."""
    c = counts(st)
    return lambda ck, lang: max(0, TRIALS_DAY - ((c[1].get((ck, lang), 0)) if c else 0))


def trials_full(acc):
    return (f"🧪 {', '.join(D.TRIALS.label(c, l) for c, l in acc)}: already {TRIALS_DAY} trial reels today, the most per "
            "account and day. More tomorrow (Sydney time).")


# ── news: a suggestion ───────────────────────────────────────────────────────
def _who(ck, lang):
    return f"{A.CHANNELS[ck]['flag']} {A.CHANNELS[ck]['name']} {lang.upper()}"


def split(job, news):
    """(tasks with room, {(channel, lang): (posted today, new ones, suggested)} of the accounts that would go over)."""
    left, room, over = {}, [], {}
    for t in job["tasks"]:
        k = (t["channel"], t["lang"])
        left.setdefault(k, suggested(*k) - news.get(k, 0))
        if left[k] > 0:
            left[k] -= 1
            room.append(t)
        else:
            n = sum(1 for x in job["tasks"] if (x["channel"], x["lang"]) == k)
            over[k] = (news.get(k, 0), n, suggested(*k))
    return room, over


def gate(st, jid):
    """The job id when it may start now; None when Fer is asked first (the job waits as "asking")."""
    for k, j in (st.get("jobs") or {}).items():                  # old questions: dropped
        if j.get("status") == "asking" and A.now() - A.parse_iso(j["t"]) > timedelta(hours=ASK_H):
            j["status"] = "cancelled"
    job = (st.get("jobs") or {}).get(jid)
    if (not job or job.get("limits_ok") or job.get("plan") or job.get("replicate") or job.get("label") in NOT_NEWS_JOBS
            or not job.get("tasks") or all(t.get("trial") for t in job["tasks"])):
        return jid
    try:
        c = counts(st, skip=jid)
        if not c:
            return jid
        room, over = split(job, c[0])
        if not over:
            return jid
        lines = [f"• {_who(*k)}: {n} today, {new} more would make {n + new} (suggested: {s})" for k, (n, new, s) in over.items()]
        rows = [[(f"📤 Post {'all ' + str(len(job['tasks'])) if len(job['tasks']) > 1 else 'it'} anyway", f"lim:{jid}:all")]]
        if room:
            rows.append([(f"✅ Only the {len(room)} with room", f"lim:{jid}:room")])
        rows.append([("✖️ Don't post", f"lim:{jid}:no")])
        ok = D.ask_buttons("💡 I'd stop here for today on:\n" + "\n".join(lines[:14]) +
                           "\n\nFewer, stronger posts reach more people. Nothing is made until you choose.", rows)
        if not ok:
            return jid                                           # the question didn't arrive: never lose the job
        job["status"] = "asking"
        A.log(f"Asked about {len(job['tasks'])} post(s): over the suggested number")
        return None
    except Exception as e:
        A.log(f"Limit check skipped ({type(e).__name__})")
        return jid


def tap(st, parts, msg):
    job = (st.get("jobs") or {}).get(parts[1])
    A.drop_buttons(msg)
    if not job or job.get("status") != "asking" or A.now() - A.parse_iso(job["t"]) > timedelta(hours=ASK_H):
        A.say("⌛ That choice has expired or was already answered.")
        return None
    if parts[2] == "no":
        job["status"] = "cancelled"
        D.menu("✖️ Not posted.")
        return None
    if parts[2] == "room":
        c = counts(st, skip=parts[1])
        room = split(job, c[0])[0] if c else job["tasks"]
        if not room:
            job["status"] = "cancelled"
            D.menu("✖️ No account has room any more today. Nothing was posted.")
            return None
        job["tasks"] = room
    job["limits_ok"], job["status"] = True, "queued"
    n = len(job["tasks"])
    A.say(f"👍 Making {n} video{'s' if n > 1 else ''}.")
    return ("post", parts[1])


def after_line(tasks):
    """A line for the "Posted" message when accounts have reached their suggested number. '' otherwise. Never fatal."""
    try:
        keys = list(dict.fromkeys((t["channel"], t["lang"]) for t in tasks if not t.get("trial")))
        c = counts() if keys else None
        full = [f"{_who(*k)} {c[0].get(k, 0)}" for k in keys if c[0].get(k, 0) >= suggested(*k)] if c else []
        return ("\n💡 Enough for today on: " + " · ".join(full) + ". I'd wait until tomorrow; I'll ask if you post more."
                if full else "")
    except Exception:
        return ""
