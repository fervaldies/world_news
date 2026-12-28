"""
desk_quick.py — ⚡ Quick explainer from Telegram (18 Dec 2026).

⚡ Quick (menu) → type a topic or paste a news link, or tap one of today's top 5 stories → length (45 s / 60–90 s /
2 min / 3 min) → channels (🤖 Auto = the code picks · 🌐 All · ✋ Pick) → 👀 Review or ⚡ Auto post.
The post job then (alerts/quick/): researches with sources, checks every number against the article it came from
(or a second search), writes the shot list, renders EN, lets Gemini watch it (one fix + re-render at most),
makes the trial version (other hook + other order), translates (EN ES PT ID), renders all, adds each channel's logo.
  👀 Review: the EN videos + every text come here → ✅ Post / ✍️ Edit (type what to change, max 2) / ✖ Cancel.
  ⚡ Auto post: posts straight away; shares Auto Post All's daily cap (AUTO_DAILY_CAP).
Normal version → YouTube Short + Instagram reel + Facebook reel; trial version → Instagram trial reel (accounts
with TRIAL_LANGS), graduation MANUAL. news-metrics records via meta_<lang>_quick_explainer.json (kind
"quick_explainer"). Duplicate guard: the same topic on the same account within 24 h is skipped.
Button codes: qk:t:<n> top story · qk:l:<secs> · qk:c:auto|all|pick · qk:p:<ck>|> · qk:m:review|auto ·
qa:<job>:ok|ed|no (review). Public-log rule: counts and short status only; details go to the job's log file.
"""
import json
import os
import re
import shutil
import subprocess
import time
from datetime import timedelta

A = None                                        # alerts module (set by desk.py)
D = None                                        # desk module
MENU_TEXT = "⚡ Quick"
KIND = "quick_explainer"
LENGTHS = [("45 s", 45), ("60–90 s", 75), ("2 min", 120), ("3 min", 180)]
CHS = {"australia": "🇦🇺 Australia", "world": "🌍 World", "europe": "🇪🇺 Europe", "crypto": "🪙 Crypto"}
CRYPTO_REPO = "crypto-news-reels"
MAX_EDITS = 2
FB_ONLY = ("import sys, upload_instagram as U\nv, c, l = sys.argv[1:4]\nt = U.build_caption(c, l)\nt = t[0] if isinstance(t, tuple) else t\ni = U.post_to_facebook(v, t, l)\n"
           "if i: U.push_record(U.build_record('facebook', i, f'https://www.facebook.com/reel/{i}', c, l, title=t.split('\\n')[0][:150]))\nsys.exit(0 if i else 1)")
IG_MAX_S = 180                                   # Instagram reels take up to 3 min; quick explainers can be 3 min
IG_MAX_MB = 38                                   # GitHub refuses the temporary copy of a bigger file (422 "too large", 29 Dec 2026: 107 s = 48 MB)


def ig_kbps(dur):
    """the picture's bitrate for Instagram: 3500, less when a long video would be over IG_MAX_MB"""
    return int(min(3500, IG_MAX_MB * 8000 / min(max(float(dur or IG_MAX_S), 1), IG_MAX_S) - 160))


# ── the flow (bot job) ────────────────────────────────────────────────────────────────────────────────────────
def top_stories():
    out = []
    for cat in ("world", "business"):
        try:
            for a in A.gnews("top-headlines", category=cat, max=6):
                t = (a.get("title") or "").strip()
                if t and all(t[:40] != o["title"][:40] for o in out):
                    out.append({"title": t, "url": a.get("url", "")})
        except Exception as e:
            A.log(f"Quick: top stories ({type(e).__name__})")
    return out[:5]


def begin(st):
    top = top_stories()
    f = D.start_flow(st, "quick", step="topic", top=top, channels=[])
    rows = [[(f"{i + 1}. {s['title'][:60]}", f"qk:t:{i}")] for i, s in enumerate(top)] + [[("✖ Cancel", "x:cancel")]]
    m = D.ask_buttons("⚡ Quick explainer — type a topic or paste a news link"
                      + (", or pick one of today's top stories:" if top else ":"), rows)
    f["msg"] = (m or {}).get("message_id")
    return None


def got_topic(st, f, text):
    link = re.search(r"https?://\S+", text)
    f["link"] = link.group(0) if link else None
    f["topic"] = (text.replace(f["link"], "").strip() if link else text.strip()) or "the story in this link"
    return ask_length(f)


def ask_length(f):
    f["step"] = "length"
    D.ask_buttons(f"⚡ {f['topic'][:80]}\nHow long?", [[(lab, f"qk:l:{s}") for lab, s in LENGTHS], [("✖ Cancel", "x:cancel")]])
    return None


def tap(st, parts, msg):
    f = D.flow(st)
    toggle = len(parts) > 2 and parts[1] == "p" and parts[2] != ">"
    if not toggle:
        A.drop_buttons(msg)
    if not f or f.get("flow") != "quick":
        A.say("⌛ That choice has expired — start again from the menu.")
        return None
    k, v = parts[1], parts[2] if len(parts) > 2 else ""
    if k == "t" and v.isdigit() and int(v) < len(f.get("top") or []):
        s = f["top"][int(v)]
        f["topic"], f["link"] = s["title"], s.get("url")
        return ask_length(f)
    if k == "l" and v.isdigit():
        f["secs"], f["step"] = int(v), "channels"
        D.ask_buttons("Which channels?\n🤖 Auto = I pick the ones that fit (Australia / World / Europe; Crypto for crypto)",
                      [[("🤖 Auto", "qk:c:auto"), ("🌐 All", "qk:c:all"), ("✋ Pick", "qk:c:pick")], [("✖ Cancel", "x:cancel")]])
        return None
    if k == "c":
        if v == "pick":
            f["channels"] = []
            D.ask_buttons("Pick the channels:", D.toggles("qk:p", list(CHS.items()), []))
            return None
        f["channels"] = v                                       # "auto" or "all"
        return ask_mode(st, f)
    if k == "p":
        if v == ">":
            if not f.get("channels"):
                D.ask_buttons("Pick at least one:", D.toggles("qk:p", list(CHS.items()), []))
                return None
            return ask_mode(st, f)
        ch = f["channels"] if isinstance(f["channels"], list) else []
        f["channels"] = [c for c in ch if c != v] if v in ch else ch + [v]
        D.edit_buttons(msg.get("message_id"), D.toggles("qk:p", list(CHS.items()), f["channels"]))
        return None
    if k == "m":
        return make_job(st, f, v)
    return None


def ask_mode(st, f):
    f["step"] = "mode"
    n = len(D.AUTO.used_today(st))
    D.ask_buttons("👀 Review = the videos and texts come here first (Post / Edit / Cancel).\n"
                  f"⚡ Auto post = posted without review (today {n} of {D.AUTO.CAP} auto posts used).",
                  [[("👀 Review", "qk:m:review"), ("⚡ Auto post", "qk:m:auto")], [("✖ Cancel", "x:cancel")]])
    return None


def make_job(st, f, mode):
    if mode == "auto" and len(D.AUTO.used_today(st)) >= D.AUTO.CAP:
        D.menu(f"⚡ Today's auto post limit is reached ({D.AUTO.CAP}). Choose 👀 Review instead.")
        return None
    q = {"topic": f.get("topic", ""), "link": f.get("link"), "secs": int(f.get("secs") or 75),
         "channels": f.get("channels") or "auto", "mode": mode}
    jid = D.new_job(st, [{"type": "quick", "kind": KIND, "channel": "quick", "lang": "all", "label": "⚡ Quick"}], "quick")
    st["jobs"][jid]["quick"] = q
    st["jobs"][jid]["topic"] = q["topic"]
    if mode == "auto":
        st["jobs"][jid]["auto"] = True
        st.setdefault("auto_log", []).append(A.iso())
        st["auto_log"] = st["auto_log"][-30:]
    st.pop("desk", None)
    D.menu(f"⚡ Quick explainer: researching, writing and making the videos (about 10–25 min).\n"
           + ("They'll come here to review." if mode == "review" else "They'll be posted without review; you get the links "
              f"and 🗑 Delete buttons for {D.AUTO.DELETE_MIN} min."))
    return ("post", jid)


# ── the post job ──────────────────────────────────────────────────────────────────────────────────────────────
def _logo(ck, lang):
    d = D.reels_dir(ck)
    p = os.path.join(d, f"sting_{lang}.png")
    return p if os.path.exists(p) else None


def ensure_reels(ck, logf):
    if ck == "crypto":
        if "crypto" not in A.CHANNELS:
            return None
    D.RECORD.A, D.RECORD.D = A, D
    try:
        return D.RECORD.ensure_reels(ck, logf)
    except Exception:
        return None


def _channels_ok(chs):
    """Crypto posts need the crypto logins in this repo (CRYPTO_* secrets) — until then it's skipped."""
    return [c for c in chs if c != "crypto" or "crypto" in A.CHANNELS]


def _norm(t):
    return re.sub(r"\W+", " ", t.lower()).strip()[:80]


def _dup(st, ck, lang, topic):
    cut = A.now() - timedelta(hours=24)
    return any(p["channel"] == ck and p["lang"] == lang and p["topic"] == _norm(topic) and A.parse_iso(p["t"]) > cut
               for p in st.get("quick_posted", []))


def run_job(st, jid):
    os.environ["GITHUB_TOKEN"] = A.PAT
    job = st["jobs"][jid]
    q = job["quick"]
    job["status"] = "making"
    A.save_state(st)
    os.makedirs("logs", exist_ok=True)
    logf = os.path.abspath(f"logs/quick_{jid}.log")

    def plog(t):
        with open(logf, "a", encoding="utf-8") as fh:
            fh.write(t + "\n")
    import quick.run as QR
    import quick.review as QRV
    out = os.path.abspath(f"quick_{jid}")
    langs = [l for l in D.AUTO.langs_for() if l in ("en", "es", "pt", "id")]
    for ck in ("australia", "world", "europe"):
        ensure_reels(ck, logf)
    A.log("Quick: researching and making the videos")
    try:
        m = QR.run(q["topic"], q.get("link"), q["secs"], langs, q["channels"] if isinstance(q["channels"], str) else ",".join(q["channels"]),
                   trial=True, review=True, quality="standard", out=out, jobs=1, logo_for=_logo, log=plog)
    except Exception as e:
        plog(f"{type(e).__name__}: {e}")
        job["status"] = "failed"
        A.save_state(st)
        A.tg_file("sendDocument", "document", logf, chat_id=A.CHAT, caption="⚠️ Quick explainer failed — log")
        D.menu(f"⚠️ Quick explainer stopped: {str(e)[:150]}. Nothing was posted.")
        return
    A.log(f"Quick: {len(m['videos'])} videos made in {m['times']['total']:.0f} s")
    edits = 0
    while q["mode"] == "review":
        ans, note = review_in_chat(st, jid, m, out)
        if ans == "ok":
            break
        if ans == "edit" and edits < MAX_EDITS:
            edits += 1
            A.say(f"✍️ Changing it… (edit {edits} of {MAX_EDITS})")
            res = json.load(open(os.path.join(out, "res.json")))
            sc = json.load(open(os.path.join(out, "script_en_normal.json")))
            new = QRV.fix_script(sc, res, [{"kind": "edit from the editor", "what": note}], log=plog)
            if not new:
                A.say("⚠️ Couldn't apply that change — the videos are as before.")
                continue
            try:
                m = QR.run(q["topic"], q.get("link"), q["secs"], langs, ",".join(m["channels"]), trial=True, review=False,
                           quality="standard", out=out, jobs=1, logo_for=_logo, log=plog, research=res, script=new)
            except Exception as e:
                plog(f"edit failed: {type(e).__name__}: {e}")
                A.say("⚠️ The edit failed — the videos are as before.")
            continue
        job["status"] = "cancelled"
        A.save_state(st)
        D.menu("✖️ Not posted." if ans != "timeout" else "⌛ No answer — not posted.")
        return
    job["status"] = "posting"
    A.save_state(st)
    post_all(st, jid, m, logf)


def _texts_message(m):
    vids = m["videos"]
    lines = [f"⚡ {m['topic']}", f"Channels: {', '.join(CHS.get(c, c) for c in m['channels'])}",
             f"Videos: {len(vids)} ({', '.join(sorted({v['lang'].upper() + ('·trial' if v['version'] == 'trial' else '') for v in vids}))})"]
    rv = m.get("review") or {}
    if rv.get("skipped"):
        lines.append(f"🔎 Gemini review: skipped ({rv['skipped']})")
    elif rv.get("problems"):
        lines.append(f"🔎 Gemini review found {len(rv['problems'])} problem(s)" + (" → fixed and re-made" if rv.get("fixed_and_rerendered") else ""))
    else:
        lines.append("🔎 Gemini review: no problems")
    if m.get("dropped"):
        lines.append(f"🗑 Left out (not confirmed): {len(m['dropped'])} item(s)")
    seen = set()
    for v in vids:
        if v["lang"] in seen:
            continue
        seen.add(v["lang"])
        lines.append(f"\n{A.FLAGS.get(v['lang'], '')} {v.get('title', '')}\n{v.get('description', '')[:700]}")
    return "\n".join(lines)


def review_in_chat(st, jid, m, out):
    msgs = []
    for lang, ver in (("en", "normal"), ("en", "trial")):
        p = os.path.join(out, f"{lang}_{ver}.mp4")
        if os.path.exists(p):
            A.tg_file("sendVideo", "video", p, chat_id=A.CHAT, supports_streaming="true",
                      caption=f"⚡ {lang.upper()} {'trial (other hook + order)' if ver == 'trial' else 'normal'}")
    txt = _texts_message(m)
    for chunk in [txt[i:i + 3900] for i in range(0, len(txt), 3900)]:
        A.say(chunk)
    ask = A.say("Post them? (normal → YouTube, Instagram, Facebook · trial → Instagram trial reel)",
                [[("✅ Post", f"qa:{jid}:ok"), ("✍️ Edit", f"qa:{jid}:ed"), ("✖ Cancel", f"qa:{jid}:no")]])
    msgs.append(ask)
    A.save_state(st)
    end, editing = time.time() + 60 * A.APPROVE_WAIT_MIN, False
    while time.time() < end:
        for u in A.updates(st, 25):
            got = A.mine(u)
            if not got:
                continue
            kind, data, obj = got
            if kind == "tap" and data in (f"qa:{jid}:ok", f"qa:{jid}:ed", f"qa:{jid}:no"):
                A.tg("answerCallbackQuery", callback_query_id=obj["id"])
                for mm in msgs:
                    A.drop_buttons(mm)
                if data.endswith(":ok"):
                    return "ok", None
                if data.endswith(":no"):
                    return "no", None
                editing = True
                msgs.append(A.say("✍️ Type what to change (one message), e.g. \"say 'jobless rate' instead of "
                                  "'unemployment'\" or \"drop the quote\"."))
                continue
            if editing and kind == "text" and data.strip() and not data.startswith("/"):
                return "edit", data.strip()[:600]
            A.handle(st, u, allow_publish=False)
        A.save_state(st)
    return "timeout", None


def _folder(ck, lang, ver, jid):
    d = os.path.join(D.reels_dir(ck), f"tg_quick_{jid}_{ver}_{lang}")
    os.makedirs(d, exist_ok=True)
    return d


def post_all(st, jid, m, logf, kind=KIND, meta_extra=None, only=None):
    """kind / meta_extra / only: 🔁 Replicate posts with kind "replicate" (+ its source link, private records only)
    and only the (channel, lang, version) it was told to."""
    KIND = kind
    job = st["jobs"][jid]
    trial_ok = set()
    try:
        D.TRIALS.A, D.TRIALS.D = A, D
        trial_ok = set(D.TRIALS.accounts())
    except Exception:
        pass
    done, failed, skipped, posted = [], [], [], []
    for v in m["videos"]:
        ck, lang, ver = v["channel"], v["lang"], v["version"]
        label = f"{CHS.get(ck, ck).split()[-1]} {lang.upper()}{' trial' if ver == 'trial' else ''}"
        if only is not None and (ck, lang, ver) not in only:
            continue
        if ck not in A.CHANNELS:
            skipped.append(f"{label} (no logins for this channel here)")
            continue
        if not A.pt_id.any_allowed(ck, lang):
            continue                                            # paused PT / ID account
        if ver == "trial" and (ck, lang) not in trial_ok:
            continue                                            # trials only where the account allows them
        if ver == "normal" and _dup(st, ck, lang, m["topic"]):
            skipped.append(f"{label} (posted in the last 24 h)")
            continue
        cwd = D.reels_dir(ck)
        folder = _folder(ck, lang, ver, jid)
        vid = os.path.join(folder, f"reel_{lang}_{KIND}.mp4")
        shutil.copy(v["video"], vid)
        cap = os.path.join(folder, f"caption_{lang}_{KIND}.txt")
        with open(cap, "w", encoding="utf-8") as fh:
            fh.write((v.get("title") or m["topic"]).strip() + "\n" + v.get("description", "") + "\n")   # line 1 = title (upload scripts)
        with open(os.path.join(folder, f"meta_{lang}_{KIND}.json"), "w", encoding="utf-8") as fh:
            json.dump({"channel": ck, "lang": lang, "kind": KIND, "trial": ver == "trial", "voice": True,
                       "duration_s": v["dur"], "music": v.get("music"), "comment": "", "cover": None, "source": "telegram",
                       "topic": m["topic"], "version": ver, "created_at": A.iso(), **(meta_extra or {})}, fh, ensure_ascii=False)
        task = {"channel": ck, "lang": lang, "label": label, "kind": KIND}
        vlog = os.path.abspath(f"logs/quick_{jid}_{ck}_{lang}_{ver}.log")
        rv, rc = os.path.relpath(vid, cwd), os.path.relpath(cap, cwd)
        ig_file = os.path.join(os.path.dirname(rv), f"reel_{lang}_instagram.mp4")
        kbps = ig_kbps(v.get("dur"))
        enc = A.sh(["ffmpeg", "-y", "-loglevel", "error", "-i", rv, "-vf",
                    "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=30", "-c:v", "libx264",
                    "-profile:v", "baseline", "-level", "3.0", "-pix_fmt", "yuv420p", "-b:v", f"{kbps}k", "-maxrate", f"{kbps}k",
                    "-bufsize", f"{2 * kbps}k", "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2", "-movflags", "+faststart",
                    "-t", str(IG_MAX_S), ig_file], vlog, cwd=cwd)
        env = D.post_env(ck, lang)
        if ver == "trial":
            env = {k: x for k, x in env.items() if not k.startswith("FACEBOOK_")}
            env.update({"IG_TRIAL_GRADUATION": v.get("graduation") or "MANUAL", "IG_STORY": "0"})      # 🎭 the daily avatar trial: Instagram promotes it itself
            ok = enc and A.sh(["python", "upload_instagram.py", ig_file, rc, lang, "--trial"], vlog, env, cwd=cwd)
            (done if ok else failed).append(label)
            if ok and v.get("watch"):
                D.TRIALS.watch(st, vlog, ck, lang, m["topic"], (meta_extra or {}).get("replicate_id"))
            continue
        if v.get("viral"):                                      # a trial that went viral: Instagram has it already → YouTube + Facebook only
            env["YT_TITLE"] = (v.get("title") or m["topic"])[:95] + " #Shorts"
            yt = A.sh(["python", "upload_youtube.py", rv, rc, lang], vlog, env, cwd=cwd)
            fb = A.sh(["python", "-c", FB_ONLY, rv, rc, lang], vlog, env, cwd=cwd)
            (done if yt or fb else failed).append(f"{label} YouTube {'✓' if yt else '✗'} Facebook {'✓' if fb else '✗'}")
            continue
        env["YT_TITLE"] = (v.get("title") or m["topic"])[:95] + " #Shorts"
        yt = bool(v.get("skip_youtube")) or A.sh(["python", "upload_youtube.py", rv, rc, lang], vlog, env, cwd=cwd)      # skip_youtube: YouTube has it already
        ig = enc and A.sh(["python", "upload_instagram.py", ig_file, rc, lang], vlog, env, cwd=cwd)
        if yt and ig:
            done.append(label)
            posted.append((task, vlog))
            st.setdefault("quick_posted", []).append({"channel": ck, "lang": lang, "topic": _norm(m["topic"]), "t": A.iso()})
            st["quick_posted"] = st["quick_posted"][-200:]
        else:
            failed.append(label + (" (YouTube)" if not yt else "") + (" (Instagram/Facebook)" if not ig else ""))
            A.tg_file("sendDocument", "document", vlog, chat_id=A.CHAT, caption=f"⚠️ {label}: posting problem — log")
        A.log(f"Quick {ck} {lang} {ver}: {'ok' if label in done else 'failed'}")
    if job.get("auto") and posted:
        try:
            D.AUTO.A, D.AUTO.D = A, D
            D.AUTO.after_post(st, jid, posted)
        except Exception as e:
            A.log(f"Quick: links not sent ({type(e).__name__})")
    job["status"] = "posted" if done else "failed"
    A.save_state(st)
    D.menu(("✅ Posted: " + ", ".join(done) if done else "⚠️ Nothing posted")
           + (f"\n⚠️ Failed: {', '.join(failed)}" if failed else "") + (f"\n⏭️ Skipped: {', '.join(skipped)}" if skipped else ""))
    return done, failed, skipped
