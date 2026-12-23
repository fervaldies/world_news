"""Shortlist → the final 5 per account. One Gemini call per channel (free tier) judges; code then enforces the rules.
No Gemini key or a bad answer → the code's own ranking is used. No Claude API anywhere."""
import json, os, re, time, urllib.request, urllib.error
import numpy as np
import pick as P
MODEL = "gemini-3.5-flash-lite"
N_SHARED, N_OWN = 24, 16
SAME = .66                         # stories this alike never go in one video


def ask(prompt):
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise ValueError("no Gemini key")
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"maxOutputTokens": 16384, "responseMimeType": "application/json"}}).encode()
    for a in range(5):
        try:
            req = urllib.request.Request(f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent", data=body,
                                         headers={"Content-Type": "application/json", "x-goog-api-key": key})
            with urllib.request.urlopen(req, timeout=90) as r:
                j = json.loads(r.read())
            return json.loads("".join(p.get("text", "") for p in j["candidates"][0]["content"]["parts"] if not p.get("thought")))
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 503) or a == 4:
                raise ValueError(f"Gemini said {e.code}") from None        # never print the answer or the key
            time.sleep(20 * (a + 1))                            # busy: 20 + 40 + 60 + 80 s, then code only


PROMPT = """You are the editor of a news channel about {subject}. Below are candidate stories found automatically, with numbers of
independent outlets. SHARED go to every language; OWN lists are per language, for that audience ({aud}).
Return JSON only:
{{"stories": {{"<id>": {{"topic": "politics|conflict|economy|business|tech|climate|weather|health|justice|crime|transport|science|society|sport|celebrity|opinion|advert|other",
 "country": "<main country, English>", "people": 0-3 (how many people it affects), "about": true/false ({about}),
 "mixed": true/false (the titles are about different events), "serious": true/false (accuses someone or reports deaths),
 "same_as": "<id of another candidate about the same event, or ''>", {more}"changed": "<only when 'used before' is given: what is new, max 8 words, or ''>"}}}}}}
Judge every id. Two events of the same type in different places are different stories.{rules}

{blocks}"""
# Channels with `rank` in picker.yml (Australia, Europe): how much a story matters there beats how many outlets copied it.
MORE = """"matters": 0-5, "local": true/false, "incident": true/false, "useful": 0-3, """
RULES = """
"matters" = how much people living anywhere in {subject} need to know it or will talk about it: 5 the story of the day; 4 a big national or
 cross-border decision, inquiry, disaster or economic change; 3 clearly important to many; 2 interesting; 1 minor; 0 a routine police, court,
 accident or local event report. The number of outlets is not a reason by itself: agencies copy small stories everywhere.
"local" = mainly matters to one town, suburb or region. "incident" = one crime, arrest, court case, accident, missing person or police matter
 (not a national inquiry, a law, an attack on a country's systems or a major disaster).
"useful" = helps newcomers, workers, students or travellers there decide something: visas, jobs, pay, rent, prices, transport, safety."""


def fake(L):
    """Without Gemini: only what the code knows."""
    return {i: {"topic": "sport" if "sport" in s["pen"] else "celebrity" if "celebrity" in s["pen"] else f"?{i}", "country": (s["loc"] or [i])[0], "people": 1,
                "about": True, "mixed": False, "serious": False, "same_as": "", "changed": ""} for i, s in L.items()}


def twins(L, J):
    """id → ids of candidates about the same event: Gemini's links followed both ways, plus very alike titles (any language)."""
    ids = list(L)
    root = {i: i for i in ids}

    def r(i):
        while root[i] != i:
            i = root[i]
        return i
    for i in ids:
        k = (J.get(i) or {}).get("same_as")
        if k in root:
            root[r(i)] = r(k)
    V = np.array([L[i]["v"] for i in ids], np.float32)
    V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-9
    near = V @ V.T
    return {i: {k for b, k in enumerate(ids) if k != i and (r(i) == r(k) or near[a, b] >= SAME)} for a, i in enumerate(ids)}


def final(L, J, ids, have, need, spread, tw, rank=None, newcomers=False):
    """Best first; different topics (2 at most of one) and, when `spread`, different countries; same event never twice."""
    def pts(i):
        j = J.get(i) or {}
        p = L[i]["points"] + 1.2 * min(3, max(0, int(j.get("people") or 0)))
        if rank:
            p += rank["matters"] * min(5, max(0, int(j.get("matters") or 0))) + (rank["local"] if j.get("local") else 0)
            p += rank.get("useful", 0) * min(3, max(0, int(j.get("useful") or 0))) if newcomers else 0
        return p
    got = list(have)
    links = {l["url"] for i in got for l in L[i]["links"]}
    for strict in (True, False):
        for i in sorted(ids, key=lambda i: -pts(i)):
            j = J.get(i)
            if len(got) >= need:
                return got
            if i in got or not j or not j.get("about", True) or j.get("mixed") or j.get("topic") in ("sport", "celebrity", "opinion", "advert"):
                continue
            if L[i]["used"] and not j.get("changed"):
                continue
            if j.get("serious") and L[i]["outlets"] < 2:
                continue
            if strict and L[i]["age_h"] > P.S["rules"]["hours"]:
                continue
            if rank and j.get("incident") and sum(bool(J[k].get("incident")) for k in got) >= rank["incidents"]:
                continue
            if tw[i] & set(got) or links & {l["url"] for l in L[i]["links"]}:
                continue
            tops, lands = [J[k]["topic"] for k in got], [J[k]["country"] for k in got]
            if strict and (tops.count(j["topic"]) >= 2 or (spread and j["country"] in lands)):
                continue
            got.append(i)
            links |= {l["url"] for l in L[i]["links"]}
    return got


def channel(ch, lists, log=print):
    c, L, ids = P.S["channels"][ch], {}, {"shared": []}
    rank = c.get("rank")
    for i, s in enumerate(lists[f"{ch}_en"]["shared"][:(rank or {}).get("shared", N_SHARED)]):
        L[f"S{i}"] = s
        ids["shared"].append(f"S{i}")
    for lg in c["accounts"]:
        ids[lg] = []
        for i, s in enumerate(lists[f"{ch}_{lg}"]["own"][:(rank or {}).get("own", N_OWN)]):
            L[f"{lg}{i}"] = s
            ids[lg].append(f"{lg}{i}")
    for s in L.values():
        s["pen"] = [k for k in s["why"] if k in ("sport", "celebrity", "single source", "live blog / opinion / advert")]
    blocks = "\n".join(f"{i} | {s['outlets']} outlets | {' / '.join(re.sub(r'^.[^]]*. ', '', t)[:110] for t in s['titles'][:3])}" + (f" | used before: {s['used'][0][1][:90]}" if s["used"] else "") for i, s in L.items())
    subject = {"world": "the world", "australia": "Australia", "europe": "Europe"}[ch]
    aud = "es: Spanish speakers; pt: Brazil; id: Indonesia" + ("; living in or interested in Australia: visas, jobs, rent, travel" if ch == "australia" else "")
    how = "Gemini"
    try:
        J = ask(PROMPT.format(subject=subject, aud=aud, blocks=blocks, more=MORE if rank else "", rules=RULES.format(subject=subject) if rank else "",
                              about="always true" if ch == "world" else f"really about {subject}"))["stories"]
        if sum(i in J for i in L) < .8 * len(L):
            raise ValueError("too few stories judged")
    except Exception as e:
        log(f"{ch}: judged by code only ({str(e)[:80]})")
        J, how = fake(L), "code only"
    if ch == "world":                              # any country belongs there: national stories must not be dropped
        for j in J.values():
            j["about"] = True
    out, tw = {}, twins(L, J)
    shared = final(L, J, ids["shared"], [], 5, ch != "australia", tw, rank)
    for lg, a in c["accounts"].items():
        k = {"shared": 5, "mixed": 2, "local": 0}[a["mode"]]
        got = final(L, J, ids[lg], shared[:k], 5, ch != "australia", tw, rank, lg != "en")
        got = final(L, J, ids["shared"], got, 5, ch != "australia", tw, rank, lg != "en")            # thin day in that language: fill from the shared list
        out[lg] = [{**{x: L[i][x] for x in ("titles", "links", "outlets", "age_h", "why", "points", "used")}, "shared": i in shared[:k], **{x: J[i][x] for x in ("topic", "country", "changed")}, **({x: J[i].get(x) for x in ("matters", "local", "incident", "useful")} if rank else {})} for i in got]
    return out, how
