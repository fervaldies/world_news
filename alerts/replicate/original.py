"""original.py — the originality check for 🔁 Replicate (21 Dec 2026).

Our script is rejected when it:
  • shares 8 or more consecutive words with the source caption / title / transcript (any language we have);
  • has the same title as the source (or one that is ≥ 85% the same words);
  • opens with the same hook sentence (≥ 60% of the hook's words, in order-free overlap, AND ≥ 5 shared words).
check() returns {"ok": bool, "problems": [...], "longest_run": n, "title_overlap": x, "hook_overlap": y} — the
result is shown in the preview. Only counts and short phrases go into it, never the source text in full.
"""
import re
import unicodedata

RUN = 8


def words(text):
    t = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode().lower()
    t = re.sub(r"https?://\S+|#\w+|@\w+", " ", t)
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", t)


def longest_shared_run(a, b):
    """Longest run of consecutive words that appears in both (word lists)."""
    if not a or not b:
        return 0, []
    pos = {}
    for j, w in enumerate(b):
        pos.setdefault(w, []).append(j)
    best, at = 0, (0, 0)
    prev = {}
    for i, w in enumerate(a):
        cur = {}
        for j in pos.get(w, ()):
            n = prev.get(j - 1, 0) + 1
            cur[j] = n
            if n > best:
                best, at = n, (i, j)
        prev = cur
    return best, a[at[0] - best + 1: at[0] + 1]


def _share(a, b):
    a, b = set(a), set(b)
    stop = {"the", "a", "an", "of", "to", "in", "and", "is", "on", "for", "it", "this", "that", "el", "la", "de", "en",
            "y", "los", "las", "un", "una", "que"}
    a, b = a - stop, b - stop
    if not a or not b:
        return 0.0, 0
    common = len(a & b)
    return common / min(len(a), len(b)), common


def script_text(sc):
    """Every spoken / shown line of a quick script (or a plain string)."""
    if isinstance(sc, str):
        return sc
    out = []
    for b in [sc.get("hook")] + [b for s in sc.get("sections", []) for b in s.get("beats", [])]:
        if b:
            out.append(b.get("say", ""))
    end = sc.get("ending") or {}
    out += [end.get("say", ""), end.get("question", "")]
    return "\n".join(x for x in out if x)


def check(ours, source, our_title="", source_title="", our_hook=None, source_hook=None):
    """ours: script dict or text. source: caption / transcript text (may be several joined)."""
    problems = []
    ow, sw = words(script_text(ours)), words(source)
    run, phrase = longest_shared_run(ow, sw)
    if run >= RUN:
        problems.append(f"{run} words in a row are the same as the source (\"{' '.join(phrase[:12])}…\")")
    # every line of ours on its own too (a run can't cross our sentence boundary, but can cross the source's)
    t_ratio = 0.0
    if our_title and source_title:
        ot, st_ = words(our_title), words(source_title)
        t_ratio, _ = _share(ot, st_)
        if ot == st_ or (t_ratio >= .85 and len(ot) >= 3):
            problems.append("the title is the same as the source's")
        trun, _ = longest_shared_run(ot, sw)
        if trun >= RUN:
            problems.append(f"the title shares {trun} words in a row with the source")
    h_ratio = 0.0
    if our_hook is None and isinstance(ours, dict):
        our_hook = (ours.get("hook") or {}).get("say", "")
    if our_hook and source_hook:
        h_ratio, common = _share(words(our_hook), words(source_hook))
        if h_ratio >= .6 and common >= 5:
            problems.append("the hook sentence is too close to the source's first line")
    return {"ok": not problems, "problems": problems, "longest_run": run, "title_overlap": round(t_ratio, 2),
            "hook_overlap": round(h_ratio, 2), "limit": RUN}


def first_line(text):
    for line in re.split(r"[\n.!?]+", text or ""):
        if len(words(line)) >= 3:
            return line.strip()
    return ""


def summary(r):
    if r.get("ok"):
        return (f"✅ Originality: passed (longest shared run {r['longest_run']} words, limit {r['limit'] - 1}; "
                f"title overlap {int(r['title_overlap'] * 100)}%; hook overlap {int(r['hook_overlap'] * 100)}%)")
    return "❌ Originality: " + "; ".join(r["problems"])
