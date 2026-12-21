"""render_test.py — one 🔁 Replicate render exactly like the GitHub path, without Telegram and without posting.

    python -m replicate.render_test <inbox id>      (from alerts/; GH_PAT, GEMINI_API_KEY in the environment)
Reads the item from the private inbox, renders with the brief (Gemini only, QUICK_CLAUDE=off, no Anthropic key),
runs the originality checks, puts the videos in the private vault (rp-<id>) so they can be looked at, and prints only
timings and counts (public log). Used to measure GitHub minutes per replicated video.
"""
import json
import math
import os
import sys
import time

os.environ["QUICK_CLAUDE"] = "off"
os.environ.pop("ANTHROPIC_API_KEY", None)


def main():
    rid = sys.argv[1]
    from replicate import store as SR, original as OG, vault as VT
    import quick.ai as ai
    import quick.run as QR
    ai.GEMINI_WAIT = 120
    S = SR.Store(os.environ["GH_PAT"])
    it = S.item(rid)
    if not it:
        sys.exit("no such item")
    src = it.get("source") or {}
    src_text = "\n".join(x for x in [src.get("caption", ""), src.get("title", ""), "\n".join((it.get("brief") or {}).get("claims") or [])] if x)
    hook = (it.get("brief") or {}).get("source_hook") or OG.first_line(src_text)
    out = os.path.abspath(f"replicate_{rid}")
    logf = open(os.path.abspath(f"replicate_{rid}.log"), "w")
    t0 = time.time()
    m = QR.run(it["brief"]["topic"], None, int(it.get("secs") or 75), ["en", "es", "pt", "id"],
               ",".join(c for c in it.get("channels") or [] if c != "whatif") or "auto", trial=True, review=True,
               quality="standard", out=out, jobs=1, logo_for=lambda c, l: None,
               log=lambda t: (logf.write(t + "\n"), logf.flush()), brief=it["brief"],
               guard=lambda sc: OG.check(sc, src_text, source_hook=hook))
    secs = time.time() - t0
    files = {f"{v['channel']}_{v['lang']}_{v['version']}.mp4": v["video"] for v in m["videos"]}
    for n in os.listdir(out):
        if n.endswith(".mp4"):
            files[f"plain_{n}"] = os.path.join(out, n)
    man = {"rid": rid, "topic": m["topic"], "channels": m["channels"], "sources": m.get("sources", []),
           "videos": [{**{k: v.get(k) for k in ("channel", "lang", "version", "dur", "title", "description")},
                       "file": f"{v['channel']}_{v['lang']}_{v['version']}.mp4"} for v in m["videos"]],
           "originality": m.get("originality"), "review": m.get("review"), "times": m.get("times"),
           "gemini_calls": ai.USAGE["gemini_calls"], "claude_cost_usd": ai.cost_usd(), "test": True}
    VT.put(os.environ["GH_PAT"], rid, man, files, log=lambda t: None)
    print(f"render: {secs / 60:.1f} min ({math.ceil(secs / 60)} runner min) · videos {len(m['videos'])} · "
          f"originality {'ok' if (m.get('originality') or {}).get('ok') else 'FAILED'} · gemini calls {ai.USAGE['gemini_calls']} · "
          f"claude ${ai.cost_usd():.2f}")
    print("times: " + json.dumps(m.get("times")))


if __name__ == "__main__":
    main()
