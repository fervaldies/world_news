"""library.py — flags (flag-icons, MIT), icons (Tabler, MIT), maps and cities (Natural Earth, public domain).

Node packages are installed next to this file (package.json: npm ci), never committed.
    flag(code)            → <img> of a country flag (ISO alpha-2 or alpha-3 or a name), or None
    icon(word, color)     → inline <svg> of the closest Tabler icon by name/tags (always returns one)
    country(code_or_name) → maps.json record {n, es, pt, id, a, l, r}
    city(name)            → (lat, lon) or None
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
NM = os.path.join(HERE, "node_modules")
_MAPS = _CITIES = _ICONS = _A2 = None

# alpha-3 → alpha-2 for the countries maps.json knows (the flag files are alpha-2)
A3A2 = {}


def maps():
    global _MAPS
    if _MAPS is None:
        _MAPS = json.load(open(os.path.join(HERE, "assets", "maps.json"), encoding="utf-8"))
    return _MAPS


def cities():
    global _CITIES
    if _CITIES is None:
        _CITIES = json.load(open(os.path.join(HERE, "assets", "cities.json"), encoding="utf-8"))
    return _CITIES


def _norm(s):
    return re.sub(r"[^a-z0-9 ]", "", str(s).lower().replace("-", " ").replace("_", " ")).strip()


SYN = {"usa": "USA", "us": "USA", "united states": "USA", "america": "USA", "uk": "GBR", "britain": "GBR",
       "great britain": "GBR", "england": "GBR", "russia": "RUS", "china": "CHN", "south korea": "KOR",
       "north korea": "PRK", "iran": "IRN", "syria": "SYR", "venezuela": "VEN", "czechia": "CZE", "uae": "ARE",
       "taiwan": "TWN", "vietnam": "VNM", "laos": "LAO", "bolivia": "BOL", "tanzania": "TZA", "moldova": "MDA",
       "palestine": "PSE", "gaza": "PSE", "eu": "EU", "european union": "EU", "europe": "EU"}


def country_code(x):
    """'Spain' / 'ESP' / 'es' / 'España' → 'ESP' (None if unknown)."""
    if not x:
        return None
    m = maps()["countries"]
    s = str(x).strip()
    if s.upper() in m:
        return s.upper()
    k = _norm(s)
    if k in SYN:
        return SYN[k]
    for c, v in m.items():
        if k in (_norm(v["n"]), _norm(v.get("es", "")), _norm(v.get("pt", "")), _norm(v.get("id", ""))):
            return c
    if len(s) == 2:
        a2 = s.lower()
        for c in m:
            if alpha2(c) == a2:
                return c
    return None


def country(x):
    c = country_code(x)
    return maps()["countries"].get(c) if c else None


def alpha2(a3):
    """ISO alpha-3 → flag-icons file name (alpha-2), from flag-icons' country.json."""
    global _A2
    if _A2 is None:
        _A2 = {}
        p = os.path.join(NM, "flag-icons", "country.json")
        if os.path.exists(p):
            for r in json.load(open(p, encoding="utf-8")):
                n = _norm(r.get("name", ""))
                _A2[n] = r["code"]
        m = maps()["countries"]
        for c, v in m.items():
            code = _A2.get(_norm(v["n"]))
            if code:
                A3A2[c] = code
        A3A2.update({"USA": "us", "GBR": "gb", "RUS": "ru", "KOR": "kr", "PRK": "kp", "IRN": "ir", "SYR": "sy",
                     "VEN": "ve", "CZE": "cz", "TWN": "tw", "VNM": "vn", "LAO": "la", "BOL": "bo", "TZA": "tz",
                     "MDA": "md", "PSE": "ps", "EU": "eu", "COD": "cd", "COG": "cg", "CIV": "ci", "MKD": "mk"})
    return A3A2.get(str(a3).upper())


def flag_path(x):
    s = str(x or "").strip()
    a2 = s.lower() if len(s) == 2 else alpha2(country_code(s) or "")
    if s.lower() in ("eu", "european union"):
        a2 = "eu"
    p = os.path.join(NM, "flag-icons", "flags", "4x3", f"{a2}.svg") if a2 else ""
    return p if p and os.path.exists(p) else None


def icon_index():
    global _ICONS
    if _ICONS is None:
        p = os.path.join(NM, "@tabler", "icons", "icons.json")
        _ICONS = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}
    return _ICONS


ICON_PICK = {"power": "bolt", "electricity": "bolt", "energy": "bolt", "water": "droplet", "nuclear": "radioactive",
             "peace": "dove", "war": "sword", "missile": "rocket", "drone": "drone", "hack": "bug", "cyber": "shield-lock",
             "attack": "target-arrow", "army": "military-rank", "police": "shield", "fire": "flame", "flood": "ripple",
             "health": "heart-rate-monitor", "hospital": "building-hospital", "school": "school", "jobs": "briefcase",
             "people": "users", "vote": "checkbox", "election": "checkbox", "law": "gavel", "court": "gavel",
             "debt": "receipt", "tax": "receipt-tax", "inflation": "trending-up", "rates": "percentage",
             "warning": "alert-triangle", "alert": "alert-triangle", "time": "clock", "deal": "heart-handshake",
             "trade": "arrows-exchange", "sanctions": "ban", "ai": "brain", "internet": "world-www", "food": "salad",
             "rain": "cloud-rain", "storm": "storm", "heat": "temperature-sun", "sun": "sun", "snow": "snowflake"}


def icon_name(word):
    idx = icon_index()
    w = _norm(word).replace(" ", "-")
    if not idx:
        return None
    if w in ICON_PICK and ICON_PICK[w] in idx:
        return ICON_PICK[w]
    if w in idx:
        return w
    best, score = None, 0
    words = set(_norm(word).split())
    for name, rec in idx.items():
        if "outline" not in rec.get("styles", {}):
            continue
        tags = set(_norm(" ".join([name.replace("-", " ")] + [str(t) for t in rec.get("tags", [])])).split())
        s = len(words & tags) * 2 + (1 if any(x in name for x in words) else 0) - (1 if "off" in name else 0)
        if s > score:
            best, score = name, s
    return best or "point"


def icon(word, color="#ffc83c", size=96, stroke=1.8):
    n = icon_name(word)
    p = os.path.join(NM, "@tabler", "icons", "icons", "outline", f"{n}.svg") if n else ""
    if not (p and os.path.exists(p)):
        return f'<svg width="{size}" height="{size}" viewBox="0 0 24 24"><circle cx="12" cy="12" r="8" fill="{color}"/></svg>'
    body = open(p, encoding="utf-8").read()
    inner = body[body.index(">", body.index("<svg")) + 1: body.rindex("</svg>")]
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="{stroke}" '
            f'stroke-linecap="round" stroke-linejoin="round" style="filter:drop-shadow(0 0 10px {color})">{inner}</svg>')


def city(name):
    c = cities().get(_norm(name))
    return (c[0], c[1]) if c else None
