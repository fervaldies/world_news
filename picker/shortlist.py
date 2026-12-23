"""Window → stories → a ranked shortlist per account. python shortlist.py <end YYYYmmddHHMM> <gdelt folder> <model folder> <out.json> [hours]"""
import collections, glob, json, os, pickle, sys, time
from datetime import datetime, timedelta, timezone
import numpy as np, yaml
import gdelt, pick as P

HOME = os.environ.get("NEWS_REPOS", os.path.expanduser("~/Documents/Softwares/Newsdesk/repos/"))      # GitHub: the job sets it
REPO = {"world": "world_news", "australia": "aus_news", "europe": "europe_news"}


def history(ch, end):
    """Titles this channel used in the last days (day files; specials and trials come from news-metrics on GitHub)."""
    out = []
    for f in glob.glob(f"{HOME}{REPO[ch]}/*NewsEN.yml"):
        d = yaml.safe_load(open(f, encoding="utf-8")) or {}
        age = (end.date() - datetime.strptime(str(d.get("date"))[:10], "%Y-%m-%d").date()).days
        if 1 <= age <= P.R["history_days"]:
            out += [(str(d["date"])[:10], n["title"]) for n in d.get("news") or []]
    return out


def main(end, folder, model, out, hours=None):
    T = time.time()
    rows, miss = gdelt.window(end, hours or P.R["hours"], folder)
    A = P.prepare(rows, end)
    print(f"{len(A)} different articles, {sum(a['trust'] for a in A)} from trusted outlets", flush=True)
    E = P.Embed(model)
    t = time.time()
    more, A = [a for a in A if not a["trust"]], [a for a in A if a["trust"]]      # only trusted outlets can start a story
    A = [a for a in A if not P.LOWER.search(a["t"])]                   # lotteries, live blogs, recipes: never a story
    uniq = list(dict.fromkeys(a["t"] for a in A))                      # agency copies: worked out once
    at = {t: i for i, t in enumerate(uniq)}
    U = E(uniq)
    P.V = V = U[[at[a["t"]] for a in A]]
    print(f"text model: {time.time() - t:.0f} s", flush=True)
    t = time.time()
    st, doubt = P.group(A, V)
    t2 = time.time()
    n = P.widen(A, st, more)
    print(f"grouping {t2 - t:.0f} s · {n} small-outlet articles added in {time.time() - t2:.0f} s · {len(doubt)} doubtful pairs", flush=True)
    for s in st:
        P.facts(A, s, end)
    print(f"{len(st)} stories, {sum(s['owners'] > 1 for s in st)} with 2+ independent sources ({time.time() - t:.0f} s)")
    if os.environ.get("PICK_DUMP"):
        big = sorted(st, key=lambda s: -s["owners"])[:60]
        json.dump([{"o": s["owners"], "loc": s["loc"], "t": [f"{A[i]['l']} [{A[i]['d']}] {A[i]['t']}" for i in s["ix"]]} for s in big], open(os.environ["PICK_DUMP"], "w"), ensure_ascii=False)
    res = {}
    for ch, c in P.S["channels"].items():
        H = history(ch, end)
        HV = E([h[1] for h in H]) if H else np.zeros((0, 384), np.float32)
        sub = [s for s in st if P.about(s, c["subject"])]
        for lang, a in c["accounts"].items():
            res[f"{ch}_{lang}"] = {}
            for part, langs in (("shared", None), ("own", a["pool"])):
                L = []
                for s in sub:
                    if part == "own" and not any(s["langs"].get(l) for l in langs):
                        continue
                    if s["owners"] < (c["min_owners"] if part == "shared" else 2):
                        continue
                    pts, why = P.score(s, a["home"] if part == "own" else (), a.get("likes") if part == "own" else None, langs if part == "own" else None)
                    h = (HV @ s["v"]) if len(H) else np.zeros(0)
                    used = [H[int(k)] for k in np.argsort(-h)[:1] if h[k] >= .6] if len(h) else []
                    first = langs if part == "own" else ["en"]
                    head = sorted(s["head"], key=lambda i: first.index(A[i]["l"]) if A[i]["l"] in first else 9)       # its own language first
                    L.append({"v": [round(float(x) * 127) for x in s["v"]], "points": round(pts - (2.5 if used else 0), 1), "why": why, "titles": [f"[{A[i]['d']}] {A[i]['t']}" for i in head[:4]],
                              "links": [{"outlet": A[i]["d"], "title": A[i]["t"], "url": A[i]["u"], "time": A[i]["at"].isoformat()} for i in head[:3]],
                              "outlets": s["owners"], "trusted": s["trusted"], "articles": s["articles"], "langs": s["langs"], "age_h": round(s["age"], 1),
                              "first_h": round((end - s["first"]).total_seconds() / 3600, 1), "growth": round(s["growth"], 1), "loc": s["loc"], "used": used})
                L.sort(key=lambda x: -x["points"])
                res[f"{ch}_{lang}"][part] = L[:40]
                if part == "shared" and lang != "en":
                    del res[f"{ch}_{lang}"]["shared"]          # one shared list per channel
    json.dump({"end": end.isoformat(), "missing_files": miss, "stats": {"articles": P.V.shape[0], "stories": len(st)}, "lists": res}, open(out, "w"), ensure_ascii=False, indent=1)
    print(f"total {time.time() - T:.0f} s → {out}")


if __name__ == "__main__":
    main(datetime.strptime(sys.argv[1], "%Y%m%d%H%M").replace(tzinfo=timezone.utc), sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else None)
