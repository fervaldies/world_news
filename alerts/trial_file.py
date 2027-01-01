"""
trial_file.py — 🧪 All Trials from a file (18 Dec 2026): the 🎨 Design test (6) without any AI call.

Fer writes the text in the "All Trials" Claude project, pastes it into trial_all_post.yml (repo root) and commits it.
The workflow "🧪 All Trials — from trial_all_post.yml" then makes, for every account that can post trial reels, the
same trials as the Telegram button 🎨 Design test (since 23 Dec 2026: 2 a day per account, the 6 looks take turns): current look with voice, current look without voice, looks
A cinematic, B data, C newsroom, D bold — same render (desk.render) and same posting (desk_trials.post_trial:
Instagram trial reels only, never promoted, nothing on YouTube / Facebook). Story photos come from the same
open-licence search; the photo phrases come from the file (`photos:`), so no AI is asked (simple keywords if absent).

    python3 alerts/trial_file.py check     → GITHUB_OUTPUT go=true|false, need_<channel>=true|false
    python3 alerts/trial_file.py post      → make + post; results to Telegram; the posted trials go to
                                             news-metrics alerts-state:alerts/trial_file_posts.json, which the bot
                                             merges into its 48 h viral watch (desk_trials.merge_file_posts).
The bot's own state file is never written here (the bot may be running at the same time).
Public-log rule: only short status lines (no titles).
"""
import base64
import json
import os
import sys
import time
import urllib.error
import uuid
from datetime import timedelta

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FILE = os.path.join(ROOT, "trial_all_post.yml")
SIDE = "alerts/trial_file_posts.json"
CHANNELS = ("australia", "world", "europe")


def read_file(path=FILE):
    try:
        d = yaml.safe_load(open(path, encoding="utf-8")) or {}
    except FileNotFoundError:
        return {}, ["trial_all_post.yml not found"]
    except Exception as e:
        return {}, [f"trial_all_post.yml couldn't be read ({type(e).__name__})"]
    if not isinstance(d, dict):
        return {}, ["trial_all_post.yml is not a YAML mapping"]
    return d, []


def sections(d):
    """{channel: {title_en, title_es, news_en, news_es, photos?}} with the texts that pass the checks, + problems."""
    out, bad = {}, []
    for ck in CHANNELS:
        s = d.get(ck)
        if not isinstance(s, dict):
            continue
        y = {}
        for lang in ("en", "es"):
            t, n = s.get(f"title_{lang}"), [str(x).strip() for x in (s.get(f"news_{lang}") or []) if str(x).strip()]
            if isinstance(t, str) and t.strip() and len(n) >= 5:
                y[f"title_{lang}"], y[f"news_{lang}"] = t, n[:5]
        if not y.get("news_en"):
            bad.append(f"{ck}: needs title_en + 5 news_en (the photos and the looks read the English)")
            continue
        for lang in ("en", "es"):                         # the video maker reads both; a missing one = the other
            other = "es" if lang == "en" else "en"
            y.setdefault(f"title_{lang}", y.get(f"title_{other}"))
            y.setdefault(f"news_{lang}", y.get(f"news_{other}"))
        ph = s.get("photos")
        if isinstance(ph, list) and ph:
            y["_photos"] = [p if isinstance(p, dict) else {"photo": str(p)} for p in ph][:5]
        out[ck] = y
    return out, bad


def wanted(d, secs, accounts):
    """The (channel, lang) to post: the file's `accounts:` (e.g. [world:es]) or all trial accounts, with a text."""
    acc = [tuple(a) for a in accounts]
    pick = d.get("accounts")
    if isinstance(pick, list) and pick:
        want = {tuple(str(x).strip().lower().split(":")) for x in pick if ":" in str(x)}
        acc = [a for a in acc if a in want]
    return [(ck, l) for ck, l in acc if ck in secs and secs[ck].get(f"news_{l}")]


def gh_out(**kv):
    p = os.environ.get("GITHUB_OUTPUT")
    if p:
        with open(p, "a") as f:
            for k, v in kv.items():
                f.write(f"{k}={v}\n")


def load_modules():
    sys.path.insert(0, HERE)
    import alerts as A                                   # importing it does nothing else (no bot run)
    D = A.DESK
    D.TRIALS.A, D.TRIALS.D = A, D
    return A, D


def check():
    d, err = read_file()
    secs, bad = sections(d)
    for e in err + bad:
        print(e)
    if not secs:
        print("No channel sections in trial_all_post.yml — nothing to post")
        gh_out(go="false", **{f"need_{c}": "false" for c in CHANNELS})
        return
    A, D = load_modules()
    acc = wanted(d, secs, D.TRIALS.accounts())
    chans = {c for c, _ in acc}
    print(f"{len(acc)} account(s), at most {D.LIMITS.TRIALS_DAY} trials a day each" if acc else "No trial account matches the file — nothing to post")
    gh_out(go="true" if acc else "false", **{f"need_{c}": "true" if c in chans else "false" for c in CHANNELS})


def photo_ideas(secs):
    """The photo search uses the file's phrases (no AI); without them, simple keywords from the headlines."""
    from nd import special_photos as SPH
    by_title = {tuple(y["news_en"]): y.get("_photos") for y in secs.values()}

    def ideas(vault, cfg, topic, titles):
        got = by_title.get(tuple(titles))
        if not got:
            raise RuntimeError("no photo phrases in the file")
        return (got + [SPH._fallback_phrases(t) for t in titles])[:len(titles)]
    SPH._ask_ai = ideas


def save_posts(A, posts, tries=4):
    """Adds the posted trials to alerts-state:alerts/trial_file_posts.json (read → add → write, retried on a clash)."""
    path = f"/repos/{A.STATE_REPO}/contents/{SIDE}"
    for k in range(tries):
        sha, old = None, []
        try:
            r = A.gh("GET", f"{path}?ref={A.STATE_BRANCH}")
            sha, old = r["sha"], json.loads(base64.b64decode(r.get("content") or "").decode() or "[]")
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
        cut = A.iso(A.now() - timedelta(hours=50))                  # the texts of old breaking trials aren't needed any more
        old = [{k_: v for k_, v in p.items() if k_ != "yaml" or p.get("t", "") > cut} for p in old]
        body = {"message": "[skip ci] trial_all_post.yml trials", "branch": A.STATE_BRANCH,
                "content": base64.b64encode(json.dumps((old + posts)[-200:], ensure_ascii=False, indent=1)
                                            .encode()).decode(), **({"sha": sha} if sha else {})}
        try:
            A.gh("PUT", path, body)
            return True
        except urllib.error.HTTPError as e:
            if e.code in (409, 422) and k + 1 < tries:
                time.sleep(2 + 3 * k)
                continue
            raise
    return False


def post():
    os.makedirs("logs", exist_ok=True)
    d, err = read_file()
    secs, bad = sections(d)
    A, D = load_modules()
    os.environ["GITHUB_TOKEN"] = A.PAT
    acc = wanted(d, secs, D.TRIALS.accounts())
    if not acc:
        A.log("Nothing to post")
        return
    photo_ideas(secs)
    drafts = {ck: {k: v for k, v in y.items() if not k.startswith("_")} for ck, y in secs.items()}
    tasks = D.TRIALS.make_tasks(drafts, [f"{c}:{l}" for c, l in acc], D.LIMITS.TAP_MAX, design=True)   # today's looks: 2 a day at most
    if not tasks:
        A.log("Today's trials are used up: nothing to post")          # make_tasks told Telegram
        return
    lines = [x.strip() for x in str(drafts[acc[0][0]]["title_en"]).split("\n") if x.strip()]
    topic = str(d.get("topic") or "").strip() or (lines[2] if len(lines) >= 4 else "trials")
    jid = "f" + uuid.uuid4().hex[:5]                                # a job id only (the bot's state isn't used)
    st = {"jobs": {jid: {"t": A.iso(), "label": "file trials", "topic": topic, "tasks": tasks, "status": "making"}},
          "trial_posts": []}
    A.say(f"🧪 All Trials (from trial_all_post.yml): making {len(tasks)} trial reels (today's looks) for "
          + ", ".join(D.TRIALS.label(c, l) for c, l in acc) + f".\nTopic: {topic}\n(about {4 + 2 * len(tasks)} min; "
          "Instagram trial reels only, never promoted)")
    done, failed = [], []
    for n, task in enumerate(tasks):
        logf = os.path.abspath(f"logs/{n}_{task['channel']}_{task['lang']}.log")
        try:
            r = D.render(task, logf)
        except Exception as e:
            r = None
            with open(logf, "a") as f:
                f.write(f"\n{type(e).__name__}: {e}\n")
        if not r:
            failed.append(task["label"] + " (video)")
            A.log(f"{n + 1}: video failed")
            A.tg_file("sendDocument", "document", logf, chat_id=A.CHAT, caption=f"⚠️ {task['label']}: video failed — log")
            continue
        A.log(f"{n + 1}: video made")
        if D.TRIALS.post_trial(task, r[0], r[1], logf, D.reels_dir(task["channel"]), jid, st):
            done.append(task["label"])
        else:
            failed.append(task["label"] + " (Instagram trial)")
            A.tg_file("sendDocument", "document", logf, chat_id=A.CHAT, caption=f"⚠️ {task['label']}: posting problem — log")
        A.log(f"{n + 1}: trial {'ok' if task['label'] in done else 'failed'}")
    saved = True
    if st["trial_posts"]:
        try:
            saved = save_posts(A, st["trial_posts"])
        except Exception as e:
            saved = False
            A.log(f"Posted trials not saved for the viral watch ({type(e).__name__})")
    A.say(("✅ All Trials posted: " + ", ".join(done) if done else "⚠️ All Trials: nothing posted")
          + (f"\n⚠️ Failed: {', '.join(failed)}" if failed else "")
          + ("" if saved else "\n⚠️ The viral watch won't follow these (couldn't save them)")
          + ("\nI'll tell you if one goes viral (48 h watch)." if done and saved else ""))
    if not done:
        sys.exit(1)


if __name__ == "__main__":
    {"check": check, "post": post}[sys.argv[1] if len(sys.argv) > 1 else "check"]()
