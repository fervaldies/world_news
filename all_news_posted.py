"""
all_news_posted.py — stage 55. Which platforms already have a daily of this channel + language since a moment
(the commit of all_news_cl_gen.yml), so a re-run or a retry never posts the same video twice.

    python3 all_news_posted.py <channel> <lang> <since ISO time>      → prints e.g. "youtube instagram" (or nothing)

Reads news-metrics with GH_PAT. If it can't be read it prints "?" (the caller then doesn't retry Instagram, and
posts YouTube as normal). Public-log rule: only short status lines.
"""
import glob
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone


def main():
    ch, lang, since = sys.argv[1], sys.argv[2], sys.argv[3]
    try:
        cut = datetime.fromisoformat(since.replace("Z", "+00:00"))
        if cut.tzinfo is None:
            cut = cut.replace(tzinfo=timezone.utc)
    except ValueError:
        print("?")
        return
    d = tempfile.mkdtemp()
    months = sorted({cut.strftime("%Y-%m"), datetime.now(timezone.utc).strftime("%Y-%m")})
    try:
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse",
                        f"https://x-access-token:{os.environ['GH_PAT']}@github.com/fervaldies/news-metrics.git", d],
                       check=True, capture_output=True, timeout=180)
        subprocess.run(["git", "-C", d, "sparse-checkout", "set"] + [f"posts/{m}" for m in months],
                       check=True, capture_output=True, timeout=180)
    except Exception:
        print("?")
        return
    done = set()
    for p in glob.glob(os.path.join(d, "posts", "*", "*.json")):
        n = os.path.basename(p)
        if f"_{ch}_{lang}_" not in n or "_daily_" not in n or "_trial_" in n:
            continue
        try:
            r = json.load(open(p))
            t = datetime.fromisoformat(str(r.get("posted_at")).replace("Z", "+00:00"))
        except Exception:
            continue
        if r.get("channel") == ch and r.get("lang") == lang and not r.get("trial") and t >= cut:
            done.add(str(r.get("platform")))
    print(" ".join(sorted(done)))


if __name__ == "__main__":
    main()
