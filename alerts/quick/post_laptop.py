"""post_laptop.py — post a finished ⚡ Quick explainer from the laptop (18 Dec 2026).

    python -m quick.post_laptop <out dir with manifest.json> [--dry-run] [--channels australia,world] [--yes]

Same posts as the Telegram ⚡ Quick (desk_quick.post_all): normal → YouTube Short + Instagram reel (+ Facebook reel and
story, done by upload_instagram.py); trial → Instagram trial reel (manual graduation, no Facebook) only where the
channel's TRIAL_LANGS allows it. Uses the channels' own upload scripts (repos/<channel>-news-reels), run from a
throwaway copy in a temp folder (with throwaway clones of the public repos they use for the temporary video link),
so nothing in the real repos is touched. Secrets come from ~/.config/newsdesk/secrets.env under the same names the
GitHub workflow uses; they are passed to the upload scripts only, never printed.
A 24 h duplicate guard: ~/.local/share/newsdesk/quick/posted.json.
"""
import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPOS = os.path.abspath(os.path.join(HERE, "..", "..", ".."))          # …/repos
WORKFLOW = os.path.join(REPOS, "world_news", ".github", "workflows", "breaking_alerts.yml")
SECRETS = os.path.expanduser("~/.config/newsdesk/secrets.env")
POSTED = os.path.expanduser("~/.local/share/newsdesk/quick/posted.json")
KIND = "quick_explainer"
PUBLIC = {"australia": "aus_news", "world": "world_news", "europe": "europe_news"}
IG_MAX_S = 180


def _secrets():
    out = {}
    for line in open(SECRETS, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            v = v.split(" #", 1)[0].strip().strip('"').strip("'")
            if v:
                out[k.strip()] = v
    return out


def _mapping():
    """YT_/IG_/FB_<CH>_<L> → secret name, read from the bot's workflow (one source of truth)."""
    m = {}
    for k, s in re.findall(r"^\s+((?:YT|IG|FB)_[A-Z]+_[A-Z]+): \$\{\{ secrets\.([A-Z0-9_]+) \}\}", open(WORKFLOW).read(), re.M):
        m[k] = s
    return m


def post_env(ck, lang, S, M):
    C, L = ck.upper(), lang.upper()
    need = {"YOUTUBE_REFRESH_TOKEN": M.get(f"YT_{C}_{L}"), f"INSTAGRAM_{L}_USER_ID": M.get(f"IG_{C}_{L}"),
            f"FACEBOOK_{L}_PAGE_ID": M.get(f"FB_{C}_{L}")}
    env = {k: S.get(v or "", "") for k, v in need.items()}
    env.update({f"INSTAGRAM_{L}_TOKEN": S.get("INSTAGRAM_TOKEN", ""), "GITHUB_TOKEN": S.get("GH_PAT", ""),
                "YOUTUBE_CLIENT_ID": S.get("YOUTUBE_CLIENT_ID", ""), "YOUTUBE_CLIENT_SECRET": S.get("YOUTUBE_CLIENT_SECRET", "")})
    missing = [k for k, v in env.items() if not v]
    return env, missing


def trial_langs(ck):
    try:
        r = subprocess.run(["gh", "api", f"repos/fervaldies/{ck}-news-reels/actions/variables/TRIAL_LANGS", "--jq", ".value"],
                           capture_output=True, text=True, timeout=30)
        return {x.strip() for x in r.stdout.split(",") if x.strip()}
    except Exception:
        return set()


def workspace(chs):
    """Temp copies of the reels repos' scripts + throwaway sparse clones of the public repos."""
    w = tempfile.mkdtemp(prefix="quick_post_")
    for ck in chs:
        src, dst = os.path.join(REPOS, f"{ck}-news-reels"), os.path.join(w, f"{ck}-news-reels")
        os.makedirs(dst)
        for f in os.listdir(src):
            p = os.path.join(src, f)
            if os.path.isfile(p) and os.path.getsize(p) < 3e6 and f.rsplit(".", 1)[-1] in ("py", "png", "json", "yml", "yaml", "txt", "jpg"):
                shutil.copy(p, dst)
        pub = PUBLIC[ck]
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse",
                        f"git@github.com:fervaldies/{pub}.git", os.path.join(w, pub)], check=True, timeout=600)
        subprocess.run(["git", "-C", os.path.join(w, pub), "sparse-checkout", "set", "--no-cone", "/temp_upload/"],
                       check=True, timeout=120)
    return w


def _posted():
    try:
        return json.load(open(POSTED))
    except Exception:
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--dry-run", action="store_true", help="show what would be posted, post nothing")
    ap.add_argument("--channels")
    ap.add_argument("--yes", action="store_true", help="really post (without it: dry run)")
    a = ap.parse_args()
    dry = a.dry_run or not a.yes
    m = json.load(open(os.path.join(a.out, "manifest.json")))
    S, M = _secrets(), _mapping()
    chs = sorted({v["channel"] for v in m["videos"]} & (set(a.channels.split(",")) if a.channels else set(PUBLIC)))
    trials = {ck: trial_langs(ck) for ck in chs}
    cut = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None) - dt.timedelta(hours=24)
    done = _posted()
    plan = []
    for v in m["videos"]:
        ck, lang, ver = v["channel"], v["lang"], v["version"]
        if ck not in chs:
            continue
        if ver == "trial" and lang not in trials[ck]:
            continue
        key = (ck, lang, ver, m["topic"].lower().strip())
        if any(tuple(p["key"]) == key and dt.datetime.fromisoformat(p["t"]) > cut for p in done):
            print(f"skip {ck} {lang} {ver}: already posted in the last 24 h")
            continue
        env, missing = post_env(ck, lang, S, M)
        if ver == "trial":
            missing = [k for k in missing if k not in ("YOUTUBE_REFRESH_TOKEN",) and not k.startswith("FACEBOOK_")]
        if missing:
            print(f"skip {ck} {lang} {ver}: missing logins {', '.join(missing)}")
            continue
        plan.append((v, env, key))
        where = "Instagram trial reel" if ver == "trial" else "YouTube Short + Instagram reel + Facebook reel"
        print(f"{'WOULD POST' if dry else 'POST'}: {ck} {lang} {ver} ({v['dur']:.0f} s) → {where} · title: {v.get('title', '')[:70]}")
    if dry or not plan:
        print("dry run — nothing posted" if dry else "nothing to post")
        return
    w = workspace(chs)
    results = []
    try:
        for v, env, key in plan:
            ck, lang, ver = v["channel"], v["lang"], v["version"]
            cwd = os.path.join(w, f"{ck}-news-reels")
            folder = os.path.join(cwd, f"quick_{ver}_{lang}")
            os.makedirs(folder, exist_ok=True)
            vid = os.path.join(folder, f"reel_{lang}_{KIND}.mp4")
            shutil.copy(v["video"], vid)
            cap = os.path.join(folder, f"caption_{lang}_{KIND}.txt")
            open(cap, "w", encoding="utf-8").write((v.get("title") or m["topic"]).strip() + "\n" + v.get("description", "") + "\n")
            json.dump({"channel": ck, "lang": lang, "kind": KIND, "trial": ver == "trial", "voice": True, "duration_s": v["dur"],
                       "music": v.get("music"), "comment": "", "cover": None, "source": "laptop", "topic": m["topic"],
                       "version": ver, "created_at": dt.datetime.now(dt.timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds")},
                      open(os.path.join(folder, f"meta_{lang}_{KIND}.json"), "w", encoding="utf-8"), ensure_ascii=False)
            ig = os.path.join(folder, f"reel_{lang}_instagram.mp4")
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", vid, "-vf",
                            "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=30", "-c:v", "libx264",
                            "-profile:v", "baseline", "-level", "3.0", "-pix_fmt", "yuv420p", "-b:v", "3500k", "-maxrate", "3500k",
                            "-bufsize", "7000k", "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2", "-movflags", "+faststart",
                            "-t", str(IG_MAX_S), ig], check=True)
            run_env = {**os.environ, **env}
            log = os.path.join(a.out, f"post_{ck}_{lang}_{ver}.log")
            with open(log, "w") as lf:
                def sh(cmd, extra=None, drop=()):
                    e = {k: x for k, x in {**run_env, **(extra or {})}.items() if not k.startswith(drop or "\0")}
                    return subprocess.run(cmd, cwd=cwd, env=e, stdout=lf, stderr=lf, timeout=1800).returncode == 0
                if ver == "trial":                       # as desk_quick.post_all: no Facebook, no story, manual graduation
                    e2 = {"IG_TRIAL_GRADUATION": "MANUAL", "IG_STORY": "0"}
                    ok = {"instagram_trial": sh([sys.executable, "upload_instagram.py", ig, cap, lang, "--trial"], e2, drop=("FACEBOOK_",))}
                else:
                    ok = {"youtube": sh([sys.executable, "upload_youtube.py", vid, cap, lang],
                                        {"YT_TITLE": (v.get("title") or m["topic"])[:95] + " #Shorts"}),
                          "instagram_facebook": sh([sys.executable, "upload_instagram.py", ig, cap, lang])}
            txt = open(log, encoding="utf-8", errors="replace").read()
            links = re.findall(r"https://(?:youtube\.com/shorts|www\.instagram\.com|www\.facebook\.com)/\S+", txt)
            links += [f"https://youtube.com/shorts/{i}" for i in re.findall(r"Video ID: ([\w-]{6,})", txt)]
            links += [f"instagram post {i}" for i in re.findall(r"Published! Post ID: (\d+)", txt)]
            results.append({"channel": ck, "lang": lang, "version": ver, "ok": ok, "links": sorted(set(links)), "log": log})
            print(f"{ck} {lang} {ver}: " + ", ".join(f"{k} {'✅' if x else '❌'}" for k, x in ok.items()))
            if all(ok.values()):
                done.append({"key": list(key), "t": dt.datetime.now(dt.timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds")})
                os.makedirs(os.path.dirname(POSTED), exist_ok=True)
                json.dump(done[-500:], open(POSTED, "w"))
    finally:
        shutil.rmtree(w, ignore_errors=True)
        json.dump(results, open(os.path.join(a.out, "posted.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
