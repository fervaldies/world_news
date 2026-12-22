"""GDELT bulk files (free for any use with a citation and link: https://www.gdeltproject.org/).
Keeps only title, link, outlet, time, language, places, names and amounts. Never the article text."""
import gzip, html, io, json, os, re, sys, time, urllib.request, urllib.error, zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
BASE = "https://data.gdeltproject.org/gdeltv2/"
LANGS = {"eng": "en", "spa": "es", "por": "pt", "ind": "id"}
UA = {"User-Agent": "NewsReelsBot/1.0"}


def _pick(rx, s):
    m = re.search(rx, s)
    return m[1] if m else ""


def parse(raw):
    out = []
    z = zipfile.ZipFile(io.BytesIO(raw))
    for line in z.read(z.namelist()[0]).decode("utf-8", "replace").splitlines():
        r = line.split("\t")
        if len(r) < 27:
            continue
        lang = LANGS.get(_pick(r"srclc:(\w+)", r[25]) or "eng")
        title = html.unescape(_pick(r"<PAGE_TITLE>(.*?)</PAGE_TITLE>", r[26])).strip()
        if not lang or len(title) < 20:
            continue
        locs = list(dict.fromkeys((p.split("#") + [""] * 3)[2] for p in r[9].split(";") if p))[:6]
        names = list(dict.fromkeys(x.rsplit(",", 1)[0] for x in r[23].split(";") if x))[:12]
        amounts = [" ".join(x.split(",")[:2]) for x in r[24].split(";") if x][:12]
        out.append({"t": title, "u": r[4], "d": r[3], "l": lang, "seen": r[1],
                    "pub": _pick(r"<PAGE_PRECISEPUBTIMESTAMP>(\d+)", r[26]), "loc": locs, "n": names, "a": amounts})
    return out


def one(name, tries=3):
    for a in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(BASE + name, headers=UA), timeout=60) as r:
                return parse(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None                      # GDELT skips a file now and then
        except Exception:
            pass
        time.sleep(3 * (a + 1))
    return None


def cached(name, folder):
    """One parsed file, kept as a small .gz so a stopped run goes on where it was. '' = GDELT has no such file."""
    p = os.path.join(folder, name.replace(".gkg.csv.zip", ".jsonl.gz"))
    if not os.path.exists(p):
        rows = one(name)
        if rows is None:
            return None
        with gzip.open(p + ".part", "wt", encoding="utf-8") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
        os.replace(p + ".part", p)
    return p


def window(end, hours, folder, workers=4):
    """Every article GDELT saw in the `hours` before `end`. Returns (rows, files missing)."""
    os.makedirs(folder, exist_ok=True)
    end = end.replace(minute=end.minute // 15 * 15, second=0, microsecond=0)
    names = [f"{(end - timedelta(minutes=15 * i)):%Y%m%d%H%M%S}{k}.gkg.csv.zip"
             for i in range(hours * 4) for k in ("", ".translation")]
    t = time.time()
    with ThreadPoolExecutor(workers) as ex:
        paths = list(ex.map(lambda n: cached(n, folder), names))
    rows = [json.loads(l) for p in paths if p for l in gzip.open(p, "rt", encoding="utf-8")]
    miss = sum(p is None for p in paths)
    print(f"{len(rows)} articles from {len(names) - miss}/{len(names)} files in {time.time() - t:.0f} s", flush=True)
    return rows, miss


if __name__ == "__main__":
    window(datetime.strptime(sys.argv[1], "%Y%m%d%H%M").replace(tzinfo=timezone.utc), int(sys.argv[2]), sys.argv[3])
