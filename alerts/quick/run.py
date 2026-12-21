"""run.py — ⚡ Quick explainer, start to finish (never posts anything).

  python -m quick.run "UK gold sale 1999" [--link URL] [--secs 75] [--langs en es pt id] [--channels auto|all|world,europe]
                      [--no-trial] [--no-review] [--quality draft|standard|premium] [--out DIR] [--jobs 2]

Steps: research → verify → EN script (+ code checks) → render EN → Gemini review (one fix + re-render at most)
→ trial version → translate → render the rest → logo per channel → titles/descriptions → manifest.json.
Everything lands in DIR: res.json, script_<lang>_<version>.json, <lang>_<version>.mp4, <channel>/…, manifest.json.
"""
import argparse
import concurrent.futures as cf
import json
import os
import shutil
import time

from . import ai
from . import render as R
from . import review as RV
from . import write as WR

TRIAL_LANGS = ("en", "es")                       # Instagram trial reels: the accounts with trials on


def _j(path, o):
    json.dump(o, open(path, "w"), ensure_ascii=False, indent=1)


def laptop_logo(ch, lang):
    """The channel's logo: the reels repo next to world_news (same sting_<lang>.png the bot uses), else profile_images."""
    here = os.path.dirname(os.path.abspath(__file__))           # repos/world_news/alerts/quick
    repos = os.path.abspath(os.path.join(here, "..", "..", ".."))
    for p in (os.path.join(repos, f"{ch}-news-reels", f"sting_{lang}.png"),
              os.path.join(repos, "..", "profile_images", f"{ch.capitalize()} {lang.upper()}.png")):
        if os.path.exists(p):
            return os.path.abspath(p)
    return None


def run(topic, link=None, secs=75, langs=("en", "es", "pt", "id"), channels="auto", trial=True, review=True,
        quality="standard", out=None, jobs=1, workers=None, logo_for=laptop_logo, log=print, research=None, script=None,
        stills_only=False, prepared=None, brief=None, guard=None):
    """brief / guard (🔁 Replicate): brief = the format to follow; guard(script) → originality result dict
    ({"ok", "problems"}); a script that fails is rewritten once, then the run stops (nothing is rendered)."""
    t0 = time.time()
    out = out or os.path.join(os.getcwd(), "quick_out")
    os.makedirs(out, exist_ok=True)
    times = {}

    # 0. Claude budget: the steps this run needs, and their worst case if Claude had to do all of them
    if prepared:                                  # no-AI mode: everything was written in Claude Code
        os.environ["QUICK_NO_AI"] = "1"
        review = False
    n_tr = len([l for l in langs if l != "en"])
    ai.plan((["research", "verify"] if research is None else []) + ([] if script else ["script"]) +
            (["review_fix"] if review else []) + (["trial"] if trial else []) + ["translate"] * n_tr + ["texts"] * len(langs))
    if prepared:
        log("no-AI mode: every text was written in Claude Code — no Gemini or Claude API call can be made")
    else:
        log(f"Claude backup: worst case ${ai.worst_case():.2f} if Gemini fails at every step (budget ${ai.BUDGET:.2f}; "
            "Claude is used only while the rest still fits — otherwise it waits for Gemini)")

    # 1. research + verify
    if research is None:
        ai.step("research")
        res = WR.research(topic, link, log=log, query=(brief or {}).get("query"))
        ai.step("verify")
        res = WR.verify(res, log=log)
    else:
        res = research
    _j(os.path.join(out, "res.json"), res)
    if len(res.get("facts", [])) < 4:
        raise RuntimeError(f"only {len(res.get('facts', []))} confirmed facts — not enough for an explainer")
    times["research"] = round(time.time() - t0, 1)

    # 2. EN script
    t = time.time()
    ai.step("script")
    sc = script or WR.write_script(res, secs, log=log, brief=brief)
    originality = None
    if guard:
        originality = guard(sc)
        if not originality["ok"] and not script:
            log(f"originality: {len(originality['problems'])} problem(s) — rewriting once")
            sc = WR.write_script(res, secs, log=log, brief=brief, avoid=originality["problems"])
            originality = guard(sc)
        _j(os.path.join(out, "originality_en.json"), originality)
        if not originality["ok"]:
            raise RuntimeError("originality check failed twice: " + "; ".join(originality["problems"])[:200])
    _j(os.path.join(out, "script_en_normal.json"), sc)
    times["script"] = round(time.time() - t, 1)

    chs = WR.channels(res, topic) if channels == "auto" else \
        ["australia", "world", "europe"] if channels == "all" else [c.strip() for c in channels.split(",") if c.strip()]
    if channels == "all" and WR.CRYPTO.search(topic + " " + res.get("headline", "")):
        chs.append("crypto")
    log(f"channels: {', '.join(chs)}")
    langs = [l for l in langs if l in ("en", "es") or "crypto" not in chs or len(chs) > 1]

    if stills_only:                              # premium step 1: look at these, then run again without it
        sheet = R.stills(sc, "en", os.path.join(out, "work_en_normal"), log=log)
        shutil.copy(sheet, os.path.join(out, "stills_en.png"))
        log(f"stills ready: {os.path.join(out, 'stills_en.png')} — check them, then run again with --script")
        return {"stills": os.path.join(out, "stills_en.png"), "script": os.path.join(out, "script_en_normal.json")}

    # 3. EN normal render + review (+ one fix)
    t = time.time()
    en_dir = os.path.join(out, "work_en_normal")
    r_en = R.render_version(sc, "en", en_dir, quality, workers, log=log)
    times["render_en"] = r_en["secs"]
    rev = {"skipped": "no-AI mode (frames are checked in Claude Code)" if prepared else "turned off"}
    if review:
        rev = RV.review(r_en["video"], sc, res, log=log)
        _j(os.path.join(out, "review_1.json"), rev)
        if rev.get("skipped"):
            log(f"review skipped: {rev['skipped']}")
        elif rev["problems"]:
            for p in rev["problems"]:
                log(f"  • {p.get('t', '?')} s beat {p.get('beat', '?')} [{p.get('kind')}]: {p.get('what')}")
            ai.step("review_fix")
            fixed = RV.fix_script(sc, res, rev["problems"], log=log)
            if fixed:
                sc = fixed
                _j(os.path.join(out, "script_en_normal.json"), sc)
                shutil.rmtree(en_dir, ignore_errors=True)
                r_en = R.render_version(sc, "en", en_dir, quality, workers, log=log)
                rev["fixed_and_rerendered"] = True
                times["render_en_2"] = r_en["secs"]
    if "review_fix" in ai.PLAN["steps"]:                 # no fix needed: free its share of the budget
        ai.PLAN["steps"].remove("review_fix")
    times["review"] = round(time.time() - t - times["render_en"] - times.get("render_en_2", 0), 1)

    # 4. trial + translations
    t = time.time()
    versions = {"normal": sc}
    if prepared:
        scripts = {}
        order = prepared["scripts"]["en"].get("trial_order")
        for lang in langs:
            base = prepared["scripts"][lang]
            scripts[(lang, "normal")] = {k: v for k, v in base.items() if k not in ("alt_hook", "trial_order")}
            if trial and lang in TRIAL_LANGS and base.get("alt_hook") and order:
                scripts[(lang, "trial")] = WR.apply_trial(base, base["alt_hook"], order, "prepared")
        scripts[("en", "normal")] = sc
    elif trial:
        ai.step("trial")
        tr = WR.trial_of(sc, res, log=log)
        versions["trial"] = tr
        sc_alt = {**sc, "alt_hook": tr["hook"]}
    else:
        sc_alt = sc
    if not prepared:
      scripts = {}
      for lang in langs:
          if lang != "en":
              ai.step("translate")
          base = WR.translate(sc_alt, lang, log=log) if lang != "en" else dict(sc_alt)
          scripts[(lang, "normal")] = {k: v for k, v in base.items() if k != "alt_hook"}
          if trial and lang in TRIAL_LANGS:
              scripts[(lang, "trial")] = WR.apply_trial(base, base["alt_hook"], versions["trial"]["order"], versions["trial"].get("hook_kind"))
    for (lang, ver), s in scripts.items():
        _j(os.path.join(out, f"script_{lang}_{ver}.json"), s)
    times["translate"] = round(time.time() - t, 1)

    # 5. render the rest
    t = time.time()
    done = {("en", "normal"): r_en}
    todo = [k for k in scripts if k not in done]

    def one(k):
        return k, R.render_version(scripts[k], k[0], os.path.join(out, f"work_{k[0]}_{k[1]}"), quality, workers, log=log)
    with cf.ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
        for k, r in ex.map(one, todo):
            done[k] = r
    times["render_rest"] = round(time.time() - t, 1)

    # 6. per channel: logo + texts
    t = time.time()
    manifest = {"topic": topic, "channels": chs, "langs": langs, "review": rev, "dropped": res.get("dropped", []),
                "originality": originality,
                "sources": sc.get("sources", []), "videos": []}
    text_cache = {}
    for (lang, ver), r in sorted(done.items()):
        plain = os.path.join(out, f"{lang}_{ver}.mp4")
        shutil.copy(r["video"], plain)
        if lang not in text_cache:
            ai.step("texts")
            text_cache[lang] = (WR.describe(prepared["texts"][lang], scripts[(lang, "normal")], lang) if prepared
                                else WR.texts(scripts[(lang, "normal")], res, lang, log=log))
        for ch in chs:
            if ch == "crypto" and lang not in ("en", "es"):
                continue
            os.makedirs(os.path.join(out, ch), exist_ok=True)
            vid = os.path.join(out, ch, f"{lang}_{ver}.mp4")
            R.with_logo(r["video"], logo_for(ch, lang), vid)
            manifest["videos"].append({"channel": ch, "lang": lang, "version": ver, "video": vid, "dur": round(r["dur"], 1),
                                       "render_s": r["secs"], "music": r.get("music"), **text_cache[lang]})
    times["logos_texts"] = round(time.time() - t, 1)
    times["total"] = round(time.time() - t0, 1)
    manifest["times"] = times
    manifest["ai"] = {**ai.USAGE, "claude_cost_usd": ai.cost_usd(), "claude_model": ai.CLAUDE_MODEL}
    _j(os.path.join(out, "manifest.json"), manifest)
    log(f"done in {times['total']:.0f} s → {out}")
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("topic")
    ap.add_argument("--link")
    ap.add_argument("--secs", type=int, default=75)
    ap.add_argument("--langs", nargs="+", default=["en", "es", "pt", "id"])
    ap.add_argument("--channels", default="auto")
    ap.add_argument("--no-trial", action="store_true")
    ap.add_argument("--no-review", action="store_true")
    ap.add_argument("--quality", default="standard")
    ap.add_argument("--out")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--research", help="reuse a res.json (skips research + verify)")
    ap.add_argument("--script", help="reuse an EN script json (skips writing; it is checked again)")
    ap.add_argument("--stills-only", action="store_true", help="premium step 1: EN stills on one sheet, no videos")
    ap.add_argument("--prepared", help="no-AI mode: a folder written in Claude Code (res.json, script_<lang>.json, "
                                       "texts_<lang>.json) — no AI API is called; see quick/prepared.py")
    a = ap.parse_args()
    if a.prepared:
        from . import prepared as PR
        os.environ["QUICK_NO_AI"] = "1"
        pr = PR.load(a.prepared, a.langs)
        problems = PR.check(pr, a.secs)
        if problems:
            raise SystemExit("prepared folder has problems:\n- " + "\n- ".join(problems))
        run(a.topic, a.link, a.secs, a.langs, a.channels, not a.no_trial, False, a.quality, a.out, a.jobs, a.workers,
            log=lambda t: print(t, flush=True), research=pr["res"], script=pr["scripts"]["en"], stills_only=a.stills_only,
            prepared=pr)
        return
    res = json.load(open(a.research)) if a.research else None
    sc = None
    if a.script:
        sc = json.load(open(a.script))
        if res is not None:
            sc = WR.enforce(sc, res)
    run(a.topic, a.link, a.secs, a.langs, a.channels, not a.no_trial, not a.no_review, a.quality, a.out, a.jobs,
        a.workers, log=lambda t: print(t, flush=True), research=res, script=sc, stills_only=a.stills_only)


if __name__ == "__main__":
    main()
