"""prepared.py — no-AI mode (18 Dec 2026): a Quick explainer written in a Claude Code session, rendered here.

The folder (written by Claude Code, see claude_projects/QUICK_EXPLAINER_PLAYBOOK.md):
  res.json            research: headline, summary, countries, facts[{id,text,numbers,src}], quotes, series, compare,
                      sources[{id,name,url}] — every number in the video must be in a fact
  script_en.json      the EN script (same format the writer makes: hook, sections[{label,mood,beats}], ending, bar);
                      optional "alt_hook" (the trial's hook) and "trial_order" (section order of the trial, e.g. [2,0,1])
  script_<lang>.json  the same script translated (es, pt, id): same beats, same visuals, numbers in local format,
                      its own translated "alt_hook" for es
  texts_<lang>.json   {"title": "...", "caption": "...", "hashtags": ["#...", ...]} per language
Nothing here calls an AI API: run.py sets QUICK_NO_AI=1, and ai.py / review.py refuse every call when it is set.
"""
import json
import os
import re

from . import write as WR

NUM = re.compile(r"\d[\d.,]*")


def load(folder, langs):
    def rd(name):
        p = os.path.join(folder, name)
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}")
        return json.load(open(p, encoding="utf-8"))
    res = rd("res.json")
    scripts = {l: rd(f"script_{l}.json") for l in langs}
    texts = {l: rd(f"texts_{l}.json") for l in langs}
    src = [{"id": s["id"], "name": s["name"], "url": s.get("url", "")} for s in res.get("sources", [])]
    for l, sc in scripts.items():
        sc.setdefault("sources", src)
        sc["lang"] = l
    return {"res": res, "scripts": scripts, "texts": texts, "folder": folder}


def _value(n, lang):
    """'41.800' (es) / '41,800' (en) / '4,8' (es) → 41800 / 4.8"""
    th, dec = (",", ".") if lang == "en" else (".", ",")
    n = n.rstrip(".,")
    return round(float(n.replace(th, "").replace(dec, ".")), 4) if re.fullmatch(r"\d+(?:[.,]\d+)*", n) else None


SKIP = {"type", "tone", "object", "icon", "country", "countries", "place", "mood", "id", "src", "name"}


def _visual_numbers(b, lang):
    """Every number on screen in a beat's visual: JSON numbers as they are, numbers inside texts in local format."""
    out = []

    def walk(o, k=None):
        if k in SKIP:
            return
        if isinstance(o, bool):
            return
        if isinstance(o, (int, float)):
            out.append(round(float(o), 4))
        elif isinstance(o, str):
            out.extend(x for x in (_value(n, lang) for n in NUM.findall(o)) if x is not None)
        elif isinstance(o, dict):
            for kk, vv in o.items():
                walk(vv, kk)
        elif isinstance(o, list):
            for vv in o:
                walk(vv, k)
    walk(b.get("visual") or {})
    return sorted(out)


def check(pr, secs):
    P = []
    res, en = pr["res"], pr["scripts"]["en"]
    sc = dict(en)
    sc["target_words"] = int(secs * WR.WPS)
    P += [f"EN: {p}" for p in WR.check_script(sc, res)]
    en_beats = list(WR._beats(en))
    if en.get("alt_hook") and not en.get("trial_order"):
        P.append("EN: alt_hook given but no trial_order")
    from . import library as L
    for i, b in enumerate(en_beats + [en.get("alt_hook") or {}]):
        for pin in (b.get("visual") or {}).get("pins", []) or []:
            if not L.city(pin.get("place") or pin.get("label") or ""):
                P.append(f"EN beat {i + 1}: map pin place '{pin.get('place')}' is not in quick/assets/cities.json "
                         "(add it: \"name\": [lat, lon]) — it would be left out of the video")
    for lang, s in pr["scripts"].items():
        t = pr["texts"].get(lang) or {}
        if not t.get("title") or len(t["title"]) > 100:
            P.append(f"{lang}: texts title missing or over 100 characters")
        if not t.get("caption"):
            P.append(f"{lang}: texts caption missing")
        if lang == "en":
            continue
        bs = list(WR._beats(s))
        if len(bs) != len(en_beats):
            P.append(f"{lang}: {len(bs)} beats, EN has {len(en_beats)}")
            continue
        for i, (a, b) in enumerate(zip(en_beats, bs)):
            va, vb = (a.get("visual") or {}).get("type"), (b.get("visual") or {}).get("type")
            if va != vb:
                P.append(f"{lang} beat {i + 1}: visual {vb}, EN has {va}")
            na, nb = _visual_numbers(a, "en"), _visual_numbers(b, lang)
            if na != nb:
                P.append(f"{lang} beat {i + 1}: on-screen numbers {nb} ≠ EN {na}")
        if [c.get("id") for c in s.get("bar", [])] != [c.get("id") for c in en.get("bar", [])]:
            P.append(f"{lang}: stat bar ids differ from EN")
        if en.get("alt_hook") and lang in ("es",) and not s.get("alt_hook"):
            P.append(f"{lang}: no translated alt_hook (the trial)")
    return P


if __name__ == "__main__":
    import sys
    folder, langs = sys.argv[1], (sys.argv[2:] or ["en", "es", "pt", "id"])
    probs = check(load(folder, langs), 75)
    print("OK — ready to render" if not probs else "Problems:\n- " + "\n- ".join(probs))
