"""Groups the news, counts independent outlets, ranks, and picks 5 per account. Facts only: titles, links, times."""
import collections, json, math, os, re, sys, unicodedata
from datetime import datetime, timedelta, timezone
import numpy as np, yaml
HERE = os.path.dirname(os.path.abspath(__file__))
S = yaml.safe_load(open(os.path.join(HERE, "picker.yml"), encoding="utf-8"))
R = S["rules"]
OWNER = {d: o for o, ds in {**S["owners"], **S["own_chain_suffix"]}.items() for d in ds}
TRUST = {l: set(v) for l, v in S["trusted"].items()}
LOWER, SPORT, CELEB = (re.compile(rf"(?i)\b(?:{R[k]})") for k in ("lower", "sport", "celebrity"))
TAIL = re.compile(r"\s+[|\-–—:·]\s+[^|\-–—]{2,40}$")


def clean(t):
    """The title without ' | Outlet', ' - Section' tails."""
    t = re.sub(r"\s+", " ", t).strip()
    for _ in range(3):
        s = TAIL.sub("", t)
        if s == t or len(s) < 25:
            break
        t = s
    return t


def norm(t):
    t = unicodedata.normalize("NFKD", t.lower())
    return frozenset(w for w in re.findall(r"[a-z0-9]{3,}", "".join(c for c in t if not unicodedata.combining(c))))


def when(s):
    return datetime.strptime(s[:14].ljust(14, "0"), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)


class Embed:
    """paraphrase-multilingual-MiniLM-L12-v2 (Apache 2.0), small int8 version, on the processor."""
    def __init__(self, folder):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        self.tk = Tokenizer.from_file(f"{folder}/tokenizer.json")
        self.tk.enable_truncation(48)
        self.tk.enable_padding()
        o = ort.SessionOptions()
        o.intra_op_num_threads = min(4, os.cpu_count() or 2)
        self.s = ort.InferenceSession(f"{folder}/model_quantized.onnx", o, providers=["CPUExecutionProvider"])
        self.need = {i.name for i in self.s.get_inputs()}

    def __call__(self, texts, n=64):
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = np.zeros((len(texts), 384), np.float32)
        for a in range(0, len(order), n):
            ix = order[a:a + n]
            e = self.tk.encode_batch([texts[i] for i in ix])
            f = {"input_ids": np.array([x.ids for x in e], np.int64), "attention_mask": np.array([x.attention_mask for x in e], np.int64)}
            if "token_type_ids" in self.need:
                f["token_type_ids"] = np.zeros_like(f["input_ids"])
            h, m = self.s.run(None, f)[0], f["attention_mask"][..., None]
            v = (h * m).sum(1) / m.sum(1)
            out[ix] = v / np.linalg.norm(v, axis=1, keepdims=True)
        return out


def prepare(rows, end):
    """One row per article: clean title, real publish time when known; old re-published pages are dropped."""
    seen, out = set(), []
    lo = end - timedelta(hours=R["hours"] + 12)
    for r in rows:
        t = clean(r["t"])
        k = (r["d"], t.lower())
        if k in seen or len(t) < 25:
            continue
        seen.add(k)
        at = when(r["seen"])
        if r["pub"]:
            p = when(r["pub"])
            if p < lo:
                continue
            at = min(at, p) if p <= at else at
        out.append({**r, "t": t, "at": at, "w": norm(t), "owner": OWNER.get(r["d"], r["d"]),
                    "trust": r["d"] in TRUST[r["l"]]})
    return out


def group(A, V):
    """Same event = one story. Leader grouping: an article joins the closest story whose average title is near enough,
    and shares a name, a place or a number with it. Doubtful pairs are returned for the AI's one call."""
    order = sorted(range(len(A)), key=lambda i: (not A[i]["trust"], A[i]["at"]))
    C, cen = [], np.zeros((len(A), V.shape[1]), np.float32)
    for i in order:
        a, n = A[i], len(C)
        j = -1
        if n:
            sim = cen[:n] @ V[i]
            for k in np.argsort(-sim)[:5]:
                if sim[k] < R["same_story"] - .06:
                    break
                c = C[k]
                same = max(len(a["w"] & w) / max(1, min(len(a["w"]), len(w), 8)) for w in c["heads"])   # against single titles
                place = bool(set(a["loc"][:3]) & c["loc"])
                nums = {w for w in a["w"] if w.isdigit() and len(w) < 4}
                clash = bool(nums and c["nums"] and not nums & c["nums"]) and sim[k] < .8
                near = place or not a["loc"] or not c["loc"]                # two places that don't meet = two events
                if not clash and near and (sim[k] >= R["same_story"] + .06 or (sim[k] + .12 * same >= R["same_story"] and same >= .2)):
                    j = k
                    break
        if j < 0:
            C.append({"ix": [], "heads": [], "loc": set(), "nums": set(), "sum": np.zeros(V.shape[1], np.float32)})
            j = n
        c = C[j]
        c["ix"].append(i)
        if len(c["ix"]) <= 6:
            c["heads"].append(a["w"])
            c["loc"] |= set(a["loc"][:3])
            c["nums"] |= {w for w in a["w"] if w.isdigit() and len(w) < 4}
        c["sum"] = c["sum"] + V[i]
        cen[j] = c["sum"] / np.linalg.norm(c["sum"])
    # second pass: whole stories that are the same event
    n = len(C)
    M = cen[:n] @ cen[:n].T
    up = list(range(n))

    def f(x):
        while up[x] != x:
            x = up[x]
        return x
    doubt = []
    for x, y in zip(*np.where(np.triu(M, 1) >= R["doubtful"])):
        near = bool(C[x]["loc"] & C[y]["loc"])
        if M[x, y] >= R["same_story"] + .06 and near:
            up[f(y)] = f(x)
        elif near:
            doubt.append((int(x), int(y), float(M[x, y])))
    G = collections.defaultdict(list)
    for x in range(n):
        G[f(x)].append(x)
    stories, where = [], {}
    for r, xs in G.items():
        for x in xs:
            where[x] = len(stories)
        s = sum(C[x]["sum"] for x in xs)
        keep = [i for x in xs for i in C[x]["ix"] if V[i] @ s / np.linalg.norm(s) >= .55]      # weak members leave
        stories.append({"ix": keep or [i for x in xs for i in C[x]["ix"]], "v": s / np.linalg.norm(s)})
    return stories, [(where[x], where[y], s) for x, y, s in doubt if where[x] != where[y]]


def widen(A, stories, more):
    """Adds the small outlets' articles to a story when their titles share enough uncommon words (no model needed)."""
    df = collections.Counter(w for a in A for w in a["w"])
    inv = collections.defaultdict(set)
    for n, s in enumerate(stories):
        for i in s["ix"][:15]:
            for w in A[i]["w"]:
                if df[w] < 250:
                    inv[(A[i]["l"], w)].add((n, i))
    base = len(A)
    for b in more:
        hit = collections.Counter(x for w in b["w"] for x in inv.get((b["l"], w), ()))
        for (n, i), k in hit.most_common(3):
            if k >= 3 and len(b["w"] & A[i]["w"]) >= .55 * min(len(b["w"]), len(A[i]["w"])):
                stories[n]["ix"].append(len(A))
                A.append(b)
                break
    return len(A) - base


def sources(A, ix):
    """Independent sources: one per owner, and outlets with (nearly) the same title count once (one agency text)."""
    kept = []
    for i in sorted(ix, key=lambda i: (not A[i]["trust"], A[i]["at"])):
        a = A[i]
        if any(a["owner"] == A[k]["owner"] or (a["l"] == A[k]["l"] and len(a["w"] & A[k]["w"]) >= .8 * max(1, len(a["w"] | A[k]["w"]))) for k in kept):
            continue
        kept.append(i)
    return kept


CC = {"au": "AS", "nz": "NZ", "uk": "UK", "ie": "EI", "es": "SP", "mx": "MX", "ar": "AR", "br": "BR", "pt": "PO", "id": "ID", "cl": "CI",
      "pe": "PE", "in": "IN", "ca": "CA", "za": "SF", "my": "MY", "sg": "SN", "tr": "TU", "ng": "NI", "ph": "RP", "eu": "EU", "py": "PA"}


def facts(A, s, end):
    ix = s["ix"]
    src = sources(A, ix)
    tr = [i for i in src if A[i]["trust"]]
    first = min(A[i]["at"] for i in ix)
    # the median time: how fresh the coverage is (one early article doesn't make a story old)
    ages = sorted((end - A[i]["at"]).total_seconds() / 3600 for i in ix)
    last6, before = sum(x <= 6 for x in ages), sum(6 < x <= 12 for x in ages)
    loc = collections.Counter(l for i in ix for l in A[i]["loc"][:2] if l)
    langs = collections.Counter(A[i]["l"] for i in src)
    land = {CC.get(A[i]["d"].rsplit(".", 1)[-1], A[i]["d"].rsplit(".", 1)[-1]) for i in src}
    head = sorted(tr, key=lambda i: -float(V_(s, i)))
    t = " ".join(A[i]["t"] for i in ix[:8])
    pen = []
    if sum(bool(LOWER.search(A[i]["t"])) for i in ix) > len(ix) / 3:
        pen.append("live blog / opinion / advert")
    if sum(bool(SPORT.search(A[i]["t"])) for i in ix) >= len(ix) / 3:
        pen.append("sport")
    if sum(bool(CELEB.search(A[i]["t"])) for i in ix) >= len(ix) / 3:
        pen.append("celebrity")
    if len(src) < 2:
        pen.append("single source")
    s["near"] = lambda sub: sum(bool(set(A[i]["loc"][:2]) & sub) for i in s["ix"]) / len(s["ix"])      # share of its articles set there
    s.update(src=src, trusted=len(tr), owners=len(src), articles=len(ix), langs=dict(langs), lands=len(land), loc=[l for l, _ in loc.most_common(4)],
             locn=dict(loc), first=first, age=ages[len(ages) // 2], growth=(last6 + 1) / (before + 1), pen=pen, head=head[:4] + [i for i in head[4:] if A[i]["l"] not in {A[k]["l"] for k in head[:4]}][:6], text=t)
    return s


V = None


def V_(s, i):
    return V[i] @ s["v"]


def score(s, home=(), likes=None, langs=None):
    """Points with their reasons, so every choice can be explained."""
    own = s["owners"] if not langs else sum(s["langs"].get(l, 0) for l in langs)
    why = {"outlets": 2.2 * math.log2(1 + own), "countries": 1.0 * math.log2(1 + s["lands"]),
           "growing": max(-1, min(1.5, .7 * math.log2(s["growth"]))), "fresh": 1.5 * max(0, 1 - s["age"] / 24)}
    if home and set(s["loc"][:2]) & set(home):
        why["near the audience"] = 2.0
    if likes and re.search(rf"(?i)\b(?:{likes})", s["text"]):
        why["useful for them"] = 3.0
    for p in s["pen"]:
        why[p] = {"sport": -6, "celebrity": -7, "single source": -4}.get(p, -5)
    return sum(why.values()), {k: round(v, 1) for k, v in why.items()}


def about(s, subject):
    if not subject:
        return True
    return s["loc"][:1] != [] and s["loc"][0] in subject and s["near"](set(subject)) >= .6
