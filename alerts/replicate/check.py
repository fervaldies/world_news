"""check.py — the originality check from the command line (the laptop job runs it before rendering).

    python -m replicate.check <job dir> <our script.json or .txt> [--title "our EN title"]
Compares with <job dir>/source.json (caption / title) and brief.json (source hook). Prints the result; exit 1 if it fails.
"""
import argparse
import json
import os
import sys

from . import original as OG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("ours")
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    src = (json.load(open(os.path.join(a.job, "source.json"))).get("source") or {})
    brief = json.load(open(os.path.join(a.job, "brief.json"))) if os.path.exists(os.path.join(a.job, "brief.json")) else {}
    ours = json.load(open(a.ours)) if a.ours.endswith(".json") else open(a.ours, encoding="utf-8").read()
    r = OG.check(ours, "\n".join(x for x in [src.get("caption", ""), src.get("title", "")] if x), our_title=a.title,
                 source_title=src.get("title") or OG.first_line(src.get("caption", "")), source_hook=brief.get("source_hook"))
    print(OG.summary(r))
    print(json.dumps(r, indent=1))
    sys.exit(0 if r["ok"] else 1)


if __name__ == "__main__":
    main()
