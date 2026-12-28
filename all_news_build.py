"""
all_news_build.py — stage 54 (2 Dec 2026). Turns all_news_cl_gen.yml (written by the "Daily News — All Channels"
Claude project) into one daily-video file per channel, in the same shape the reels repos' make_daily_reels.py makes
(title_<l>, news_<l>, details_<l>, question_<l>), so make_reels_es_en.py draws the normal daily style.

    python3 all_news_build.py [all_news_cl_gen.yml] [out folder]     (defaults: the file in this folder, all_news_out/)

Writes <out>/daily_<channel>.yml, <out>/plan.json ({"jobs": ["australia:en", …], "problems": [...], "date": …}) and
prints a short report. Stops (exit 1) when the file can't be read or its date isn't today / yesterday in Sydney.
Photos: the same free photo search as the normal daily (fetch_news.find_story_photos), never fatal.
Public-log rule: only short status lines (the repo is public).
"""
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "alerts"))
import pt_id                                     # noqa: E402  which PT / ID accounts may post

CHANNELS = ("australia", "world", "europe")
LANGS = ("en", "es", "pt", "id")
CATEGORIES = ["POLITICS", "ECONOMY", "BUSINESS", "TECH", "CLIMATE", "ENERGY", "HEALTH", "JUSTICE", "TRANSPORT",
              "WEATHER", "SPORT", "SCIENCE", "SOCIETY", "CONFLICT", "WORLD", "GOOD NEWS"]
# the same titles as each reels repo's make_daily_reels.py
TITLES = {"australia": {"en": "Australia news", "es": "Noticias de Australia", "pt": "Notícias da Austrália",
                        "id": "Berita Australia"},
          "world": {"en": "World news", "es": "Noticias del mundo", "pt": "Notícias do mundo", "id": "Berita dunia"},
          "europe": {"en": "Europe News", "es": "Noticias de Europa", "pt": "Notícias da Europa", "id": "Berita Eropa"}}
MONTHS = {"pt": ["jan.", "fev.", "mar.", "abr.", "mai.", "jun.", "jul.", "ago.", "set.", "out.", "nov.", "dez."],
          "id": ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]}
SYDNEY = timezone(timedelta(hours=11))           # AEDT; a day either way doesn't matter for the date check


def title(ch, lang, d):
    if lang in ("en", "es"):
        return f"{TITLES[ch][lang]}\n{d.strftime('%b')} {d.day}, {d.year}"
    return f"{TITLES[ch][lang]}\n{d.day} {MONTHS[lang][d.month - 1]} {d.year}"


def txt(v):
    return re.sub(r"\s+", " ", str(v or "")).strip()


def loc(s, key, lang):
    """A per-language field: key_<lang>, or a {en:, es:} dict, or (for en only) the bare key."""
    v = s.get(f"{key}_{lang}")
    if v is None and isinstance(s.get(key), dict):
        v = s[key].get(lang)
    if v is None and lang == "en" and not isinstance(s.get(key), dict):
        v = s.get(key)
    return txt(v)


def num(x):
    try:
        f = float(x)
        return f if f == f else None
    except (TypeError, ValueError):
        return None


def visual(v, lang, probs, where):
    """The day-file visual for one language: map / number / icon (charts stay with the normal daily)."""
    v = v if isinstance(v, dict) else {}
    t = str(v.get("type") or "icon")
    if t == "map":
        lat, lon = num(v.get("lat")), num(v.get("lon"))
        if v.get("country") and lat is not None and lon is not None and -90 <= lat <= 90 and -180 <= lon <= 180:
            out = {"type": "map", "country": txt(v["country"]), "place": loc(v, "place", lang) or loc(v, "place", "en"),
                   "lat": lat, "lon": lon, "span": num(v.get("span")) or 12}
            lat2, lon2 = num(v.get("lat2")), num(v.get("lon2"))
            if v.get("country2") and lat2 is not None and lon2 is not None:
                out.update(country2=txt(v["country2"]), place2=loc(v, "place2", lang) or loc(v, "place2", "en"),
                           lat2=lat2, lon2=lon2)
            return out
        probs.append(f"{where}: map without country / lat / lon — shown as an icon")
    elif t == "number":
        n = txt(v.get("number"))
        if n and re.search(r"\d", n):
            out = {"type": "number", "number": n}
            lab = loc(v, "label", lang)
            if lab:
                out["label"] = lab
            return out
        probs.append(f"{where}: number visual without a number — shown as an icon")
    return {"type": "icon"}


def build(d, today):
    """→ ({channel: daily yml dict}, jobs, problems)."""
    probs, out, jobs = [], {}, []
    langs = [l for l in (d.get("langs") or LANGS) if l in LANGS]
    for ch in CHANNELS:
        sec = d.get(ch)
        if not isinstance(sec, dict):
            continue
        stories = [s for s in sec.get("stories") or [] if isinstance(s, dict)]
        if len(stories) < 5:
            probs.append(f"{ch}: {len(stories)} stories (5 needed) — not posted")
            continue
        stories = stories[:5]
        day = {}
        for lang in [l for l in langs if pt_id.any_allowed(ch, l)]:      # paused PT / ID accounts are left out
            heads = [loc(s, "title", lang) for s in stories]
            if not all(heads):
                if lang in ("en", "es") or any(heads):
                    probs.append(f"{ch} {lang.upper()}: a headline is missing — not posted")
                continue
            long_ = [i + 1 for i, h in enumerate(heads) if len(h.split()) > 22]
            if long_:
                probs.append(f"{ch} {lang.upper()}: headline {', '.join(map(str, long_))} is long (over 22 words)")
            det = []
            for i, s in enumerate(stories):
                good = bool(s.get("good"))
                cat = str(s.get("cat") or "WORLD").upper()
                if cat not in CATEGORIES:
                    cat = "WORLD"
                url = txt(s.get("url"))
                if not url.startswith("http") and lang == langs[0]:
                    probs.append(f"{ch} story {i + 1}: no source link")
                det.append({"source": txt(s.get("source")), "url": url, "good": good, "trending": False,
                            "why": loc(s, "why", lang), "cat": "GOOD NEWS" if good else cat,
                            "visual": visual(s.get("visual"), lang, probs if lang == langs[0] else [],
                                             f"{ch} story {i + 1}")})
            day[f"title_{lang}"] = title(ch, lang, today)
            day[f"news_{lang}"] = heads
            day[f"details_{lang}"] = det
            q = loc(sec, "question", lang)
            if q:
                day[f"question_{lang}"] = q
            jobs.append(f"{ch}:{lang}")
        if day:
            day["_photo_queries"] = [{"photo": txt(s.get("photo")), "people": s.get("people") or []} for s in stories]
            out[ch] = day
    return out, jobs, probs


def add_photos(days):
    """The normal daily's photo search, once per channel (the same photo in every language). Never fatal."""
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import fetch_news as FN
    except Exception as e:
        print(f"🖼️ Photos skipped ({type(e).__name__})")
        for day in days.values():
            day.pop("_photo_queries", None)
        return
    for ch, day in days.items():
        qs = day.pop("_photo_queries", [])
        try:
            photos = FN.find_story_photos(qs)
        except Exception as e:
            print(f"🖼️ {ch}: photos skipped ({type(e).__name__})")
            continue
        for k, v in day.items():
            if k.startswith("details_"):
                for i, it in enumerate(v):
                    if i < len(photos) and photos[i]:
                        it["photo"] = photos[i]


def main():
    src = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] else next((p for p in ("all_news_cl_gen.yml", "all_news_cl_gen.yaml",
                                                                 "all_news_cl_gen") if os.path.exists(p)), "")
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "all_news_out"
    os.makedirs(out_dir, exist_ok=True)
    plan = {"jobs": [], "problems": [], "date": None, "stop": None}

    def stop(msg):
        plan["stop"] = msg
        json.dump(plan, open(os.path.join(out_dir, "plan.json"), "w"), ensure_ascii=False)
        print("⛔ " + msg)
        sys.exit(1)

    if not src:
        stop("all_news_cl_gen.yml not found")
    raw = open(src, encoding="utf-8").read()
    m = re.search(r"```(?:ya?ml)?\s*\n(.*?)```", raw, re.S)        # pasted with the code fence: fine
    try:
        d = yaml.safe_load(m.group(1) if m else raw) or {}
    except Exception as e:
        stop(f"the file isn't valid YAML ({str(e).splitlines()[0][:100]})")
    if not isinstance(d, dict):
        stop("the file has no channels")
    now = datetime.now(SYDNEY).date()
    try:
        fd = datetime.strptime(str(d.get("date")), "%Y-%m-%d").date()
    except ValueError:
        stop("no date: in the file (date: YYYY-MM-DD, today in Sydney)")
    plan["date"] = fd.isoformat()
    if not (now - timedelta(days=1) <= fd <= now + timedelta(days=1)):
        stop(f"the file is for {fd.isoformat()}, not today ({now.isoformat()}) — old news isn't posted")
    days, jobs, probs = build(d, fd)
    if not jobs:
        stop("nothing to post: " + ("; ".join(probs[:4]) or "no channel sections"))
    add_photos(days)
    for ch, day in days.items():
        yaml.safe_dump(day, open(os.path.join(out_dir, f"daily_{ch}.yml"), "w", encoding="utf-8"),
                       allow_unicode=True, sort_keys=False, width=1000)
    plan.update(jobs=jobs, problems=probs)
    json.dump(plan, open(os.path.join(out_dir, "plan.json"), "w"), ensure_ascii=False)
    print(f"✅ {len(jobs)} videos to post ({fd.isoformat()}): {' '.join(jobs)}")
    for p in probs:
        print("⚠️ " + p)


if __name__ == "__main__":
    main()
