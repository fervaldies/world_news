"""builder.py — a shot list (one language, one version) + its voice timings → a HyperFrames project (index.html).

Follows claude_projects/QUICK_STYLE.md: charcoal background with one coloured beam per section mood, dust,
karaoke captions at the top, the section pill, one scene per section that BUILDS UP (each sentence adds an element,
earlier ones move up / shrink, the oldest leave when there's no room), the bottom stat bar, the question ending.

    build(script, timing, outdir, lang, opts) → dict(duration, sfx=[(t, kind)], …)

script: see SCRIPT_FORMAT in write.py. timing: voice.speak() result: {"beats": [{"t0", "t1", "words": [{w,t0,t1}]}], "dur"}.
Everything visible is a function of timeline time (HyperFrames contract): no timers, no random without a seed.
"""
import html
import copy
import json
import math
import os
import random
import re
import shutil

from . import library as L
from . import objects as O

W, H, FPS = 1080, 1920, 30
CAP_Y, PILL_Y, VIS_Y0, VIS_Y1, SRC_Y, BAR_Y, SIDE = 262, 404, 486, 1240, 1252, 1290, 70
GAP = 34
MOOD = {"gold": "#f2b33d", "red": "#d23a40", "green": "#3ccf7a", "slate": "#8fa0b8"}
TONE = {"gold": ("#ffe28a", "#f5a524", "#ffb02e"), "red": ("#ff7a6a", "#ff3030", "#ff2a2a"),
        "green": ("#9af5be", "#2fcf6e", "#2fe07a"), "white": ("#ffffff", "#e6e6ee", "#9aa6c0")}
KEY = {"green": "#4ade80", "red": "#ff4d4d", "gold": "#ffc83c"}
TAIL = 3.2                                          # ending hold after the last word
LOCALE = {"en": (",", "."), "es": (".", ","), "pt": (".", ","), "id": (".", ",")}
e = html.escape


def fmt(n, decimals=0, lang="en"):
    th, dec = LOCALE.get(lang, (",", "."))
    s = f"{abs(n):,.{decimals}f}".replace(",", "§").replace(".", dec).replace("§", th)
    return ("−" if n < 0 else "") + s


# ── one element per visual type: html (natural size), height, and its tweens ──────────────────────────────────
class El:
    def __init__(self, eid, html_, h, kind, overlay=False):
        self.id, self.html, self.h, self.kind, self.overlay = eid, html_, h, kind, overlay
        self.js = []                                   # list of (time, js string with {T})
        self.sfx = []                                  # (time offset, kind)


TONE_ALIAS = {"slate": "white", "blue": "white", "grey": "white", "gray": "white", "yellow": "gold", "orange": "gold",
              "neutral": "white"}


NUM_IN_TEXT = re.compile(r"(?<![\d.,])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+)(?![\d])")
NO_LOC = {"say", "key", "type", "tone", "object", "objects", "icon", "country", "countries", "id", "src", "mood", "points",
          "x", "place", "places", "url", "name"}


def loc_text(text, lang):
    """'66.5%' → '66,5%', '41,800' → '41.800' for es/pt/id (numbers the writer typed into visual texts)."""
    th, dec = LOCALE.get(lang, (",", "."))
    if (th, dec) == (",", "."):
        return text
    return NUM_IN_TEXT.sub(lambda m: m.group(1).replace(",", "§").replace(".", dec).replace("§", th), text)


def localise(o, lang, key=None):
    if isinstance(o, dict):
        for k, v in list(o.items()):
            if k not in NO_LOC:
                o[k] = localise(v, lang, k)
        return o
    if isinstance(o, list):
        return [localise(v, lang, key) for v in o]
    if isinstance(o, str):
        return loc_text(o, lang)
    return o


def clean_tones(o):
    """Any 'tone' the writer made up becomes one we have (slate → white, anything else → gold)."""
    if isinstance(o, dict):
        for k, v in o.items():
            if k == "tone" and v not in TONE:
                o[k] = TONE_ALIAS.get(str(v).lower(), "gold")
            else:
                clean_tones(v)
    elif isinstance(o, list):
        for v in o:
            clean_tones(v)
    return o


def _dec(v):
    """Decimals to show: as given, else as many as the value has (4.8 → 1, 5.25 → 2, 41800 → 0)."""
    if v.get("decimals") is not None:
        return int(v["decimals"])
    s = str(v.get("value", 0))
    return min(2, len(s.split(".")[1].rstrip("0"))) if "." in s and "e" not in s.lower() else 0


def _num_text(v, lang):
    return v.get("prefix", "") + fmt(float(v.get("value", 0)), _dec(v), lang) + v.get("suffix", "")


def _gold_text(tone):
    a, b, g = TONE.get(tone, TONE["gold"])
    return (f"background:linear-gradient(180deg,{a},{b});-webkit-background-clip:text;background-clip:text;color:transparent;"
            f"filter:drop-shadow(0 0 18px {g}aa)")


def _caps(text, size=30, color="rgba(255,255,255,.86)"):
    return (f'<div class="caps" style="font-size:{size}px;color:{color}">{e(str(text))}</div>' if text else "")


def _obj(name, w, uid, **kw):
    s = O.svg(name, w, uid, **kw)
    if s:
        return s
    return L.icon(name, "#ffc83c", int(w * .6)), w * .6


def el_number(eid, v, lang, t, tl):
    tone = v.get("tone", "gold")
    size = int(v.get("size", 140 if len(_num_text(v, lang)) <= 9 else 112))
    obj_h, obj = 0, ""
    if v.get("object"):
        s, obj_h = _obj(v["object"], 300, eid + "o")
        obj = f'<div id="{eid}o" class="row">{s}</div>'
        obj_h += 16
    body = (f'{obj}<div id="{eid}n" class="big" style="font-size:{size}px;{_gold_text(tone)}">{e(_num_text(v, lang))}</div>'
            + _caps(v.get("caption"), 30))
    el = El(eid, body, obj_h + size * 1.1 + (44 if v.get("caption") else 0), "number")
    val, dec = float(v.get("value", 0)), _dec(v)
    th, dc = LOCALE.get(lang, (",", "."))
    count = v.get("count", True) and abs(val) >= 2
    if obj:
        el.js.append((t, f'tl.fromTo("#{eid}o",{{y:40,scale:.6,opacity:0}},{{y:0,scale:1,opacity:1,duration:.45,ease:"back.out(1.8)"}},{{T}});'))
    el.js.append((t, f'tl.fromTo("#{eid}n",{{scale:.6,opacity:0}},{{scale:1,opacity:1,duration:.32,ease:"back.out(1.9)"}},{{T}});'))
    if count:
        start = float(v.get("from", 0))
        el.js.append((t, f'(function(){{var o={{n:{start}}},el=document.getElementById("{eid}n");tl.fromTo(o,{{n:{start}}},{{n:{val},duration:{v.get("count_s", 1.0)},ease:"power3.out",'
                         f'onUpdate:function(){{el.textContent={json.dumps(v.get("prefix", ""))}+fmt(o.n,{dec},"{th}","{dc}")+{json.dumps(v.get("suffix", ""))};}}}},{{T}});}})();'))
        el.sfx.append((0, "count"))
    el.sfx.append((0, "pop"))
    return el


def el_counter(eid, v, lang, t, tl):
    """A live counter (debt clock): starts at `start`, grows `per_second` every second until the video ends."""
    tone = v.get("tone", "red")
    body = (f'<div class="card" style="border-color:{TONE[tone][1]};box-shadow:0 0 30px {TONE[tone][2]}66;padding:22px 30px">'
            + _caps(v.get("title", ""), 26, TONE[tone][0])
            + f'<div id="{eid}n" class="big" style="font-size:78px;{_gold_text(tone)};font-variant-numeric:tabular-nums">'
              f'{e(v.get("prefix", ""))}{fmt(float(v["start"]), 0, lang)}</div>' + _caps(v.get("caption", ""), 24) + '</div>')
    el = El(eid, body, 230, "counter")
    th, dc = LOCALE.get(lang, (",", "."))
    el.js.append((t, f'tl.fromTo("#{eid}",{{scale:.7,opacity:0}},{{scale:1,opacity:1,duration:.35,ease:"back.out(1.7)"}},{{T}});'))
    el.js.append((t, f'(function(){{var o={{n:{float(v["start"])}}},el=document.getElementById("{eid}n");tl.fromTo(o,{{n:{float(v["start"])}}},{{n:{float(v["start"]) + float(v.get("per_second", 1)) * 60},duration:60,ease:"none",'
                     f'onUpdate:function(){{el.textContent={json.dumps(v.get("prefix", ""))}+fmt(o.n,0,"{th}","{dc}");}}}},{{T}});}})();'))
    el.sfx.append((0, "pop"))
    return el


def el_line(eid, v, lang, t, tl):
    """Line chart that draws itself; tags pop on their points; `drop_from` turns the rest of the line red.
    An update beat (`update: true`) reveals points up to `show_to` and adds its own tags."""
    pts_v = [float(x) for x in v["points"]]
    n = len(pts_v)
    w, h = 900, 470
    x0, x1, y0, y1 = 70, w - 30, 70, h - 70
    lo, hi = min(pts_v), max(pts_v)
    pad = (hi - lo) * .15 or 1
    lo, hi = lo - pad, hi + pad
    P = [(x0 + (x1 - x0) * i / (n - 1), y1 - (y1 - y0) * (y - lo) / (hi - lo)) for i, y in enumerate(pts_v)]
    tone = v.get("tone", "gold")
    col = TONE[tone][1]
    drop = v.get("drop_from")
    step = (hi - lo) / 4
    ad = int(v["axis_decimals"]) if v.get("axis_decimals") is not None else (0 if step >= 2 else 1 if step >= .2 else 2)
    ticks = [fmt(hi - step * k, ad, lang) for k in range(5)]
    grid = "".join(f'<line x1="{x0}" x2="{x1}" y1="{y0 + (y1 - y0) * k / 4:.0f}" y2="{y0 + (y1 - y0) * k / 4:.0f}" stroke="rgba(255,255,255,.09)" stroke-width="2"/>'
                   + (f'<text x="{x0 - 10}" y="{y0 + (y1 - y0) * k / 4 + 8:.0f}" class="ax" text-anchor="end">{e(v.get("prefix", ""))}{ticks[k]}{e(v.get("suffix", "") if len(v.get("suffix", "")) <= 2 else "")}</text>'
                      if k == 0 or ticks[k] != ticks[k - 1] else "")
                   for k in range(5))
    xl = v.get("x_labels") or []
    xlab = ""
    if len(xl) == n:
        xlab = "".join(f'<text x="{P[i][0]:.0f}" y="{y1 + 40}" class="ax" text-anchor="middle">{e(str(l))}</text>' for i, l in enumerate(xl) if n <= 8 or i in (0, n - 1))
    elif len(xl) == 2:
        xlab = (f'<text x="{x0}" y="{y1 + 40}" class="ax">{e(str(xl[0]))}</text>'
                f'<text x="{x1}" y="{y1 + 40}" class="ax" text-anchor="end">{e(str(xl[1]))}</text>')

    def path(a, b):
        return "M" + " L".join(f"{P[i][0]:.1f},{P[i][1]:.1f}" for i in range(a, b + 1))
    upto = drop if drop is not None else n - 1
    main = path(0, upto)
    red = path(drop, n - 1) if drop is not None and drop < n - 1 else ""
    svg = (f'<svg width="{w}" height="{h}" style="overflow:visible">{grid}{xlab}'
           f'<path id="{eid}l1" d="{main}" fill="none" stroke="{col}" stroke-width="7" stroke-linejoin="round" stroke-linecap="round" style="filter:drop-shadow(0 0 10px {col})"/>'
           + (f'<path id="{eid}l2" d="{red}" fill="none" stroke="#ff3b3b" stroke-width="7" stroke-linejoin="round" stroke-linecap="round" style="filter:drop-shadow(0 0 10px #ff2a2a)"/>' if red else "")
           + f'<g id="{eid}tip" transform="translate({P[0][0]:.1f},{P[0][1]:.1f})"><circle r="22" fill="#fff" opacity=".18"/><circle r="10" fill="#fff" style="filter:drop-shadow(0 0 12px #fff)"/></g></svg>')
    tags = ""
    for k, tg in enumerate(v.get("tags") or []):
        i = max(0, min(n - 1, int(tg.get("i", n - 1))))
        tt = tg.get("tone", "white")
        bg = {"white": "#f4f6fa", "gold": "#f5a623", "red": "#e0313b", "green": "#2fcf6e"}[tt]
        fg = "#1b1e25" if tt in ("white", "gold") else "#fff"
        above = P[i][1] - 70 if P[i][1] > y0 + 90 else P[i][1] + 40
        left = max(0, min(w - 260, P[i][0] - 130))
        tags += (f'<div id="{eid}t{k}" class="tag" style="left:{left:.0f}px;top:{above:.0f}px;background:{bg};color:{fg}">{e(tg["text"])}</div>')
    body = (_caps(v.get("caption", ""), 28) + f'<div style="position:relative;width:{w}px;height:{h}px;margin:8px auto 0">{svg}{tags}</div>')
    el = El(eid, body, h + 52, "line")
    show_to = int(v.get("show_to", n - 1))
    el.state = {"P": P, "n": n, "drop": drop, "tags": v.get("tags") or [], "show": 0}
    draw_s = float(v.get("draw_s", 1.8))
    el.js.append((t, _line_reveal_js(eid, el, show_to, draw_s)))
    for k, tg in enumerate(v.get("tags") or []):
        if int(tg.get("i", n - 1)) <= show_to and not tg.get("later"):
            dt = draw_s * min(1, int(tg.get("i", n - 1)) / max(1, show_to)) * .8
            el.js.append((t + dt, f'tl.fromTo("#{eid}t{k}",{{scale:0,opacity:0}},{{scale:1,opacity:1,duration:.28,ease:"back.out(2)"}},{{T}});'))
            el.sfx.append((dt, "tick"))
    el.sfx.append((0, "draw"))
    return el


def _line_reveal_js(eid, el, show_to, dur):
    """Reveal the line from the current point to show_to (both paths drawn by length, the tip follows)."""
    st = el.state
    a = st["show"]
    st["show"] = show_to
    drop = st["drop"]
    n = st["n"]
    # fraction of each path to show: path1 covers 0..drop (or n-1), path2 drop..n-1
    end1 = drop if drop is not None else n - 1
    f1a, f1b = min(a, end1) / max(1, end1), min(show_to, end1) / max(1, end1)
    js = (f'(function(){{var L1=document.getElementById("{eid}l1"),l1=L1.getTotalLength(),L2=document.getElementById("{eid}l2"),'
          f'l2=L2?L2.getTotalLength():0,tip=document.getElementById("{eid}tip"),o={{k:0}};L1.style.strokeDasharray=l1;'
          f'if(L2){{L2.style.strokeDasharray=l2;}}'
          f'function put(p1,p2){{L1.style.strokeDashoffset=l1*(1-p1);if(L2)L2.style.strokeDashoffset=l2*(1-p2);'
          f'var pt=(L2&&p2>0)?L2.getPointAtLength(l2*p2):L1.getPointAtLength(l1*p1);tip.setAttribute("transform","translate("+pt.x+","+pt.y+")");}}')
    if drop is not None and show_to > drop:
        f2a = max(0, a - drop) / max(1, n - 1 - drop)
        f2b = (show_to - drop) / max(1, n - 1 - drop)
        js += (f'tl.fromTo(o,{{k:0}},{{k:1,duration:{dur},ease:"power2.inOut",onUpdate:function(){{var q=o.k*({(f1b - f1a) + (f2b - f2a):.4f});'
               f'var p1={f1a:.4f}+Math.min(q,{f1b - f1a:.4f});var p2={f2a:.4f}+Math.max(0,q-{f1b - f1a:.4f});put(p1,p2);}}}},{{T}});}})();')
    else:
        js += (f'tl.fromTo(o,{{k:0}},{{k:1,duration:{dur},ease:"power3.out",onUpdate:function(){{put({f1a:.4f}+o.k*{f1b - f1a:.4f},0);}}}},{{T}});}})();')
    return js


def el_donut(eid, v, lang, t, tl):
    r, sw = 150, 46
    C = 2 * math.pi * r
    tone = v.get("tone", "gold")
    body = (f'<div style="position:relative;width:400px;height:400px;margin:0 auto">'
            f'<svg width="400" height="400" viewBox="0 0 400 400"><circle cx="200" cy="200" r="{r + sw / 2 + 6}" fill="#1e2a40" opacity=".55"/>'
            f'<circle cx="200" cy="200" r="{r}" fill="none" stroke="#2c3a55" stroke-width="{sw}"/>'
            f'<circle id="{eid}a" cx="200" cy="200" r="{r}" fill="none" stroke="{TONE[tone][1]}" stroke-width="{sw}" stroke-dasharray="{C:.1f}" stroke-dashoffset="{C:.1f}" transform="rotate(-90 200 200)" style="filter:drop-shadow(0 0 12px {TONE[tone][2]})"/></svg>'
            f'<div style="position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center">'
            + _caps(v.get("above", ""), 24, TONE[tone][0]) +
            f'<div id="{eid}c" class="big" style="font-size:96px;{_gold_text(tone)}">{e(str(v.get("center", "")))}</div>'
            + _caps(v.get("caption", ""), 22) + '</div></div>')
    el = El(eid, body, 410, "donut")
    el.state = {"C": C}
    el.js.append((t, f'tl.fromTo("#{eid}",{{scale:.6,opacity:0}},{{scale:1,opacity:1,duration:.35,ease:"back.out(1.7)"}},{{T}});'))
    el.js.append((t + .15, f'tl.fromTo("#{eid}a",{{strokeDashoffset:{C:.1f}}},{{strokeDashoffset:{C * (1 - float(v["value"]) / 100):.1f},duration:1.0,ease:"power3.out"}},{{T}});'))
    el.sfx.append((0, "pop"))
    return el


def donut_update(el, v, t):
    C = el.state["C"]
    out = [(t, f'tl.to("#{el.id}a",{{strokeDashoffset:{C * (1 - float(v["value"]) / 100):.1f},duration:.9,ease:"power3.inOut"}},{{T}});')]
    if v.get("center"):
        out.append((t, f'tl.set("#{el.id}c",{{textContent:{json.dumps(str(v["center"]))}}},{{T}});'
                       f'tl.fromTo("#{el.id}c",{{scale:1.25}},{{scale:1,duration:.3,ease:"back.out(2)"}},{{T}});'))
    if v.get("tone"):
        out.append((t, f'tl.to("#{el.id}a",{{stroke:"{TONE[v["tone"]][1]}",duration:.3}},{{T}});'))
    return out


def el_bars(eid, v, lang, t, tl):
    rows = v["rows"][:6]
    mx = max(abs(float(r["value"])) for r in rows) or 1
    html_rows = ""
    for k, r in enumerate(rows):
        fp = L.flag_path(r.get("country") or "")
        flag = f'<img src="{_asset(fp)}" class="flag" style="width:64px;height:48px">' if fp else '<div style="width:64px"></div>'
        name = r.get("label") or (L.country(r.get("country")) or {}).get({"en": "n"}.get(lang, lang), r.get("country", ""))
        tone = r.get("tone", "gold")
        html_rows += (f'<div class="brow">{flag}<div class="bname">{e(str(name))}</div>'
                      f'<div class="btrack"><div id="{eid}b{k}" class="bfill" style="width:{100 * abs(float(r["value"])) / mx:.1f}%;background:linear-gradient(90deg,{TONE[tone][1]},{TONE[tone][0]})"></div></div>'
                      f'<div class="bval" style="color:{TONE[tone][0]}">{e(str(r.get("text", r["value"])))}</div></div>')
    body = _caps(v.get("caption", ""), 26) + f'<div style="width:900px;margin:10px auto 0">{html_rows}</div>'
    el = El(eid, body, 52 + 96 * len(rows), "bars")
    for k in range(len(rows)):
        el.js.append((t + k * .15, f'tl.fromTo("#{eid}b{k}",{{scaleX:0}},{{scaleX:1,transformOrigin:"0 50%",duration:.6,ease:"power3.out"}},{{T}});'))
        el.sfx.append((k * .15, "tick"))
    el.js.append((t, f'tl.fromTo("#{eid}",{{opacity:0,y:30}},{{opacity:1,y:0,duration:.3}},{{T}});'))
    return el


def _side(eid, s, k, lang):
    s = s or {}
    vis = ""
    if s.get("object"):
        vis = _obj(s["object"], 200, f"{eid}{k}")[0]
    elif s.get("icon"):
        vis = L.icon(s["icon"], "#ffc83c", 110)
    elif s.get("country") and L.flag_path(s["country"]):
        vis = f'<img src="{_asset(L.flag_path(s["country"]))}" class="flag" style="width:150px;height:112px">'
    pts = "".join(f'<div class="pt"><span style="color:{"#4ade80" if not str(p).startswith("✗") else "#ff4d4d"}">{"✓" if not str(p).startswith("✗") else "✗"}</span> {e(str(p).lstrip("✗ "))}</div>'
                  for p in s.get("points", [])[:3])
    tone = s.get("tone", "gold")
    return (f'<div id="{eid}s{k}" class="card side" style="border-color:{TONE[tone][1]};box-shadow:0 0 26px {TONE[tone][2]}44">'
            f'<div class="row" style="height:170px;align-items:center">{vis}</div>'
            f'<div class="stitle" style="color:{TONE[tone][0]}">{e(str(s.get("title", "")))}</div>{pts}</div>')


def el_compare(eid, v, lang, t, tl):
    body = f'<div class="row" style="gap:36px;align-items:stretch">{_side(eid, v.get("left"), 0, lang)}{_side(eid, v.get("right"), 1, lang)}</div>'
    el = El(eid, body, 400, "compare")
    el.js.append((t, f'tl.fromTo("#{eid}s0",{{x:-60,opacity:0}},{{x:0,opacity:1,duration:.35,ease:"power3.out"}},{{T}});'))
    el.js.append((t + float(v.get("right_after", .6)), f'tl.fromTo("#{eid}s1",{{x:80,opacity:0}},{{x:0,opacity:1,duration:.35,ease:"power3.out"}},{{T}});'))
    el.sfx += [(0, "pop"), (float(v.get("right_after", .6)), "whoosh")]
    return el


def _fit(text, size, width, k=.68, least=None):
    """Font size so a one-line text fits `width` px (Mont 900 caps ≈ k·size per character)."""
    return int(max(least or min(34, size * .6), min(size, width / (max(1, len(text)) * k))))


def el_card(eid, v, lang, t, tl):
    tone = v.get("tone", "gold")
    vis = ""
    if v.get("object"):
        vis = f'<div style="flex:0 0 auto">{_obj(v["object"], 120, eid + "o")[0]}</div>'
    elif v.get("icon"):
        vis = f'<div style="flex:0 0 auto">{L.icon(v["icon"], TONE[tone][1], 96)}</div>'
    elif v.get("country") and L.flag_path(v["country"]):
        vis = f'<img src="{_asset(L.flag_path(v["country"]))}" class="flag" style="width:110px;height:82px">'
    body = (f'<div class="card" style="display:flex;align-items:center;gap:26px;padding:22px 34px;border-color:{TONE[tone][1]};box-shadow:0 0 30px {TONE[tone][2]}55;max-width:900px">'
            f'{vis}<div style="text-align:left">{_caps(v.get("title", ""), 26, TONE[tone][0])}'
            f'<div class="big" style="font-size:{_fit(str(v.get("value", "")), int(v.get("size", 74)), 830 - (150 if vis else 0))}px;{_gold_text(tone)};text-align:left;white-space:nowrap">{e(str(v.get("value", "")))}</div>'
            f'{_caps(v.get("caption", ""), 22)}</div></div>')
    el = El(eid, body, 200, "card")
    el.js.append((t, f'tl.fromTo("#{eid}",{{scale:.7,opacity:0}},{{scale:1,opacity:1,duration:.32,ease:"back.out(1.8)"}},{{T}});'))
    el.sfx.append((0, "pop"))
    return el


def el_stamp(eid, v, lang, t, tl):
    tone = v.get("tone", "red")
    body = (f'<div class="stamp" style="color:{TONE[tone][1]};border-color:{TONE[tone][1]};text-shadow:0 0 14px {TONE[tone][2]}88">{e(str(v["text"]))}</div>')
    el = El(eid, body, 0, "stamp", overlay=True)
    el.js.append((t, f'tl.fromTo("#{eid}",{{scale:2.3,opacity:0,rotation:-10}},{{scale:1,opacity:1,rotation:-10,duration:.2,ease:"power4.in"}},{{T}});'))
    el.js.append((t + .2, f'tl.fromTo("#{eid}",{{x:-12}},{{x:0,duration:.35,ease:"elastic.out(1,.25)"}},{{T}});'))
    hold = float(v.get("hold", 2.4))                     # a stamp is a moment, not a cover: it fades out
    el.js.append((t + hold, f'tl.to("#{eid}",{{opacity:0,scale:1.15,duration:.3,ease:"power2.in"}},{{T}});'))
    el.sfx.append((.18, "thud"))
    return el


def el_tag(eid, v, lang, t, tl):
    tone = v.get("tone", "gold")
    bg = {"white": "#f4f6fa", "gold": "#f5a623", "red": "#e0313b", "green": "#2fcf6e"}[tone]
    fg = "#1b1e25" if tone in ("white", "gold") else "#fff"
    body = f'<div class="tag static" style="background:{bg};color:{fg};font-size:38px;padding:12px 30px">{e(str(v["text"]))}</div>'
    el = El(eid, body, 76, "tag")
    el.js.append((t, f'tl.fromTo("#{eid}",{{scale:0,opacity:0}},{{scale:1,opacity:1,duration:.3,ease:"back.out(2.2)"}},{{T}});'))
    el.sfx.append((0, "tick"))
    return el


def el_timeline(eid, v, lang, t, tl):
    a, b = v.get("a", {}), v.get("b", {})
    body = (_caps(v.get("caption", ""), 26, "#ffc83c") +
            f'<div style="position:relative;width:820px;height:110px;margin:16px auto 0">'
            f'<div id="{eid}ln" style="position:absolute;left:30px;right:30px;top:30px;height:6px;border-radius:3px;background:#ffc83c;box-shadow:0 0 14px #ffb02e"></div>'
            f'<div class="dot" style="left:16px"></div><div id="{eid}d2" class="dot" style="right:16px"></div>'
            f'<div class="tl" style="left:0">{e(str(a.get("date", "")))}<br><span>{e(str(a.get("label", "")))}</span></div>'
            f'<div class="tl" style="right:0;text-align:right">{e(str(b.get("date", "")))}<br><span>{e(str(b.get("label", "")))}</span></div></div>')
    el = El(eid, body, 170, "timeline")
    el.js.append((t, f'tl.fromTo("#{eid}",{{opacity:0,y:20}},{{opacity:1,y:0,duration:.3}},{{T}});'
                     f'tl.fromTo("#{eid}ln",{{scaleX:0}},{{scaleX:1,transformOrigin:"0 50%",duration:.9,ease:"power2.inOut"}},{{T}});'
                     f'tl.fromTo("#{eid}d2",{{scale:0}},{{scale:1,duration:.25,ease:"back.out(2)"}},{{T}}+.85);'))
    el.sfx.append((0, "draw"))
    return el


def el_months(eid, v, lang, t, tl):
    names = {"en": "JFMAMJJASOND", "es": "EFMAMJJASOND", "pt": "JFMAMJJASOND", "id": "JFMAMJJASOND"}[lang if lang in ("en", "es", "pt", "id") else "en"]
    lit = int(v.get("lit", 3))
    cells = "".join(f'<div id="{eid}m{k}" class="mon">{c}</div>' for k, c in enumerate(names))
    body = f'<div style="display:grid;grid-template-columns:repeat(6,96px);gap:14px;justify-content:center">{cells}</div>' + _caps(v.get("caption", ""), 26, "#ffc83c")
    el = El(eid, body, 270, "months")
    el.js.append((t, f'tl.fromTo("#{eid}",{{opacity:0}},{{opacity:1,duration:.25}},{{T}});'))
    for k in range(lit):
        el.js.append((t + .3 + k * .25, f'tl.to("#{eid}m{k}",{{backgroundColor:"#f5a623",color:"#1b1e25",borderColor:"#ffd27a",duration:.15}},{{T}});'))
        el.sfx.append((.3 + k * .25, "tick"))
    return el


def el_year(eid, v, lang, t, tl):
    s, h = _obj("calendar", 190, eid + "c", top=str(v.get("top", "")), big=str(v["year"]))
    body = f'<div class="row">{s}</div>' + _caps(v.get("caption", ""), 28, "#ffc83c")
    el = El(eid, body, h + 50, "year")
    el.js.append((t, f'tl.fromTo("#{eid}",{{scale:.5,opacity:0,rotation:-8}},{{scale:1,opacity:1,rotation:0,duration:.35,ease:"back.out(1.8)"}},{{T}});'))
    el.sfx.append((0, "pop"))
    return el


def el_breaking(eid, v, lang, t, tl):
    word = {"en": "BREAKING", "es": "ÚLTIMA HORA", "pt": "URGENTE", "id": "BREAKING"}.get(lang, "BREAKING")
    s, _ = _obj(v.get("object", "globe"), 380, eid + "o")
    body = (f'<div class="breaking"><div class="live">● LIVE</div><div class="row" style="height:330px;align-items:center">{s}</div>'
            f'<div class="lower"><span>{word}</span><b style="font-size:{_fit(str(v.get("headline", "")), 32, 2 * (860 - len(word) * 24 - 110), .72, 20)}px">{e(str(v.get("headline", "")))}</b></div></div>')
    el = El(eid, body, 520, "breaking")
    el.js.append((t, f'tl.fromTo("#{eid}",{{scale:.85,opacity:0}},{{scale:1,opacity:1,duration:.35,ease:"power3.out"}},{{T}});'
                     f'tl.fromTo("#{eid} .lower",{{x:-500}},{{x:0,duration:.4,ease:"power3.out"}},{{T}}+.25);'))
    el.sfx += [(0, "whoosh"), (.25, "pop")]
    return el


def el_quote(eid, v, lang, t, tl):
    body = (f'<div class="bubble">“{e(str(v["text"]))}”</div>' + _caps(v.get("who", ""), 24, "#ffc83c"))
    el = El(eid, body, 60 + 64 * max(1, math.ceil(len(str(v["text"])) / 30)) + 40, "quote")
    el.js.append((t, f'tl.fromTo("#{eid}",{{scale:.3,opacity:0,transformOrigin:"20% 100%"}},{{scale:1,opacity:1,duration:.32,ease:"back.out(2)"}},{{T}});'))
    el.sfx.append((0, "pop"))
    return el


def el_icons(eid, v, lang, t, tl):
    items = v["items"][:4]
    cells = "".join(f'<div id="{eid}i{k}" class="itile">{L.icon(it.get("icon", it.get("label", "")), it.get("color", "#ffc83c"), 92)}'
                    f'<div>{e(str(it.get("label", "")))}</div></div>' for k, it in enumerate(items))
    el = El(eid, f'<div class="row" style="gap:28px">{cells}</div>', 230, "icons")
    for k in range(len(items)):
        el.js.append((t + k * .18, f'tl.fromTo("#{eid}i{k}",{{scale:0,opacity:0}},{{scale:1,opacity:1,duration:.3,ease:"back.out(2)"}},{{T}});'))
        el.sfx.append((k * .18, "pop"))
    return el


def el_object(eid, v, lang, t, tl):
    n = max(1, min(6, int(v.get("count", 1))))
    w = {1: 360, 2: 300, 3: 240}.get(n, 170)
    objs, h = [], 0
    for k in range(n):
        s, h = _obj(v["name"], w, f"{eid}{k}", **(v.get("args") or {}))
        objs.append(f'<div id="{eid}o{k}">{s}</div>')
    body = f'<div class="row" style="gap:20px;align-items:flex-end">{"".join(objs)}</div>' + _caps(v.get("caption", ""), 28)
    el = El(eid, body, h + (50 if v.get("caption") else 10), "object")
    for k in range(n):
        el.js.append((t + k * .12, f'tl.fromTo("#{eid}o{k}",{{y:-120,opacity:0}},{{y:0,opacity:1,duration:.55,ease:"bounce.out"}},{{T}});'))
    el.sfx.append((.3, "thud"))
    return el


def el_flags(eid, v, lang, t, tl):
    cs = [c for c in v.get("countries", []) if L.flag_path(c)][:5]
    cells = "".join(f'<div id="{eid}f{k}" class="fcell"><img src="{_asset(L.flag_path(c))}" class="flag" style="width:150px;height:112px">'
                    f'<div>{e(str((L.country(c) or {}).get({"en": "n"}.get(lang, lang), c)).upper())}</div></div>' for k, c in enumerate(cs))
    el = El(eid, f'<div class="row" style="gap:30px">{cells}</div>' + _caps(v.get("caption", ""), 26), 220, "flags")
    for k in range(len(cs)):
        el.js.append((t + k * .15, f'tl.fromTo("#{eid}f{k}",{{y:40,opacity:0}},{{y:0,opacity:1,duration:.3,ease:"back.out(1.8)"}},{{T}});'))
        el.sfx.append((k * .15, "pop"))
    return el


def el_flow(eid, v, lang, t, tl):
    a, b = v.get("from", {}), v.get("to", {})

    def side(s, k):
        vis = (_obj(s["object"], 230, f"{eid}{k}")[0] if s.get("object") else
               f'<img src="{_asset(L.flag_path(s["country"]))}" class="flag" style="width:150px;height:112px">' if s.get("country") and L.flag_path(s["country"])
               else L.icon(s.get("icon", s.get("label", "")), "#ffc83c", 130))
        return f'<div id="{eid}x{k}" class="fside"><div class="row" style="height:190px;align-items:flex-end">{vis}</div>{_caps(s.get("label", ""), 26, "#ffc83c")}</div>'
    body = (f'<div class="row" style="gap:20px;align-items:center">{side(a, 0)}'
            f'<div id="{eid}ar">{O.svg("arrow", 110)[0]}</div>{side(b, 1)}</div>')
    el = El(eid, body, 270, "flow")
    el.js.append((t, f'tl.fromTo("#{eid}x0",{{scale:.6,opacity:0}},{{scale:1,opacity:1,duration:.3,ease:"back.out(1.8)"}},{{T}});'))
    el.js.append((t + .35, f'tl.fromTo("#{eid}ar",{{x:-60,opacity:0}},{{x:0,opacity:1,duration:.3}},{{T}});'))
    el.js.append((t + float(v.get("to_after", .7)), f'tl.fromTo("#{eid}x1",{{scale:.6,opacity:0}},{{scale:1,opacity:1,duration:.3,ease:"back.out(1.8)"}},{{T}});'))
    el.sfx += [(0, "pop"), (.35, "whoosh"), (float(v.get("to_after", .7)), "pop")]
    return el


def el_table(eid, v, lang, t, tl):
    rows = v["rows"][:8]
    trs = "".join(f'<div id="{eid}r{k}" class="trow"><span>{e(str(r[0]))}</span><b>{e(str(r[1]))}</b></div>' for k, r in enumerate(rows))
    body = f'<div class="card" style="width:820px;padding:18px 30px">{_caps(v.get("title", ""), 26, "#ffc83c")}{trs}</div>'
    el = El(eid, body, 80 + 62 * len(rows), "table")
    el.js.append((t, f'tl.fromTo("#{eid}",{{opacity:0,y:30}},{{opacity:1,y:0,duration:.3}},{{T}});'))
    for k in range(len(rows)):
        el.js.append((t + .2 + k * .12, f'tl.fromTo("#{eid}r{k}",{{opacity:0,x:-30}},{{opacity:1,x:0,duration:.25}},{{T}});'))
    return el


ELEMENTS = {"number": el_number, "counter": el_counter, "line": el_line, "donut": el_donut, "bars": el_bars,
            "compare": el_compare, "card": el_card, "stamp": el_stamp, "tag": el_tag, "timeline": el_timeline,
            "months": el_months, "year": el_year, "breaking": el_breaking, "quote": el_quote, "icons": el_icons,
            "object": el_object, "flags": el_flags, "flow": el_flow, "table": el_table}


# ── maps ───────────────────────────────────────────────────────────────────────────────────────────────────────
def _proj(lon, lat, lat0):
    return lon * math.cos(math.radians(lat0)) * 10, -lat * 10


def map_scene(eid, beats_maps, lang):
    """One map per section: every map beat adds pins/lines/highlights and moves the camera. Returns (html, steps)."""
    allc, pts = set(), []
    for v in beats_maps:
        for c in v.get("countries", []):
            cc = L.country_code(c)
            if cc:
                allc.add(cc)
        for p in v.get("pins", []):
            ll = _ll(p)
            if ll:
                pts.append(ll)
    lats = [L.maps()["countries"][c]["l"][1] for c in allc] + [p[0] for p in pts]
    lat0 = sum(lats) / len(lats) if lats else 20
    m = L.maps()["countries"]

    def bbox_of(codes, pins):
        xs, ys = [], []
        for c in codes:
            cc = L.country_code(c)
            if not cc:
                continue
            lx0, ly0 = m[cc]["l"]
            for r in m[cc]["r"]:
                if abs(r[0] - lx0) > 25 or abs(r[1] - ly0) > 20:       # overseas territories don't count
                    continue
                for i in range(0, len(r), 2):
                    x, y = _proj(r[i], r[i + 1], lat0)
                    xs.append(x)
                    ys.append(y)
        for p in pins:
            ll = _ll(p)
            if ll:
                x, y = _proj(ll[1], ll[0], lat0)
                xs += [x - 40, x + 40]
                ys += [y - 40, y + 40]
        return (min(xs), min(ys), max(xs), max(ys)) if xs else None
    steps = []
    for v in beats_maps:
        bb = bbox_of(v.get("focus") or v.get("countries", []), v.get("pins", []) if not v.get("focus") else [])
        steps.append(bb)
    full = None
    for bb in steps:
        if bb:
            full = bb if not full else (min(full[0], bb[0]), min(full[1], bb[1]), max(full[2], bb[2]), max(full[3], bb[3]))
    if not full:
        return None, []
    cx, cy = (full[0] + full[2]) / 2, (full[1] + full[3]) / 2
    span = max(full[2] - full[0], (full[3] - full[1]) * .8, 200) * 2.4
    # draw every country whose label point is near the view (keeps the page light)
    paths, defs = [], []
    hi = {L.country_code(c): v.get("highlight", "flag") for v in beats_maps for c in v.get("countries", []) if L.country_code(c)}
    for c, rec in m.items():
        lx, ly = _proj(rec["l"][0], rec["l"][1], lat0)
        if abs(lx - cx) > span * 1.2 or abs(ly - cy) > span * 1.4:
            if c not in hi:
                continue
        d = " ".join("M" + " L".join(f"{_proj(r[i], r[i + 1], lat0)[0]:.1f},{_proj(r[i], r[i + 1], lat0)[1]:.1f}" for i in range(0, len(r), 2)) + "Z" for r in rec["r"])
        paths.append(f'<path id="{eid}c{c}" d="{d}" fill="#2b3444" stroke="#56637a" stroke-width="1.2" vector-effect="non-scaling-stroke"/>')
        if c in hi:
            fp = L.flag_path(c)
            fill = "#d23a40" if hi[c] == "red" else "#f2b33d" if hi[c] == "gold" else None
            if hi[c] == "flag" and fp:
                main = [r for r in rec["r"] if abs(r[0] - rec["l"][0]) <= 25 and abs(r[1] - rec["l"][1]) <= 20] or rec["r"]
                xs = [_proj(r[i], r[i + 1], lat0)[0] for r in main for i in range(0, len(r), 2)]
                ys = [_proj(r[i], r[i + 1], lat0)[1] for r in main for i in range(0, len(r), 2)]
                defs.append(f'<pattern id="{eid}p{c}" patternUnits="userSpaceOnUse" x="{min(xs):.1f}" y="{min(ys):.1f}" width="{max(xs) - min(xs):.1f}" height="{max(ys) - min(ys):.1f}">'
                            f'<image href="{_asset(fp)}" width="{max(xs) - min(xs):.1f}" height="{max(ys) - min(ys):.1f}" preserveAspectRatio="none"/></pattern>')
                fill = f"url(#{eid}p{c})"
            paths.append(f'<path id="{eid}h{c}" d="{d}" fill="{fill or "#f2b33d"}" stroke="#fff" stroke-width="2.2" vector-effect="non-scaling-stroke" opacity="0" style="filter:drop-shadow(0 0 8px rgba(255,255,255,.35))"/>')
    world = "".join(paths)
    vw, vh = W, VIS_Y1 - VIS_Y0 + 120
    marks = []
    for k, v in enumerate(beats_maps):
        for j, p in enumerate(v.get("pins", [])):
            ll = _ll(p)
            if not ll:
                continue
            x, y = _proj(ll[1], ll[0], lat0)
            marks.append((k, f'<g class="pin" data-x="{x:.1f}" data-y="{y:.1f}" transform="translate({x:.1f},{y:.1f})"><g id="{eid}pin{k}_{j}"><circle r="9" fill="#ff4d4d" stroke="#fff" stroke-width="3"/></g></g>',
                          f'<div id="{eid}pl{k}_{j}" class="pinlab" data-x="{x:.1f}" data-y="{y:.1f}">{e(str(p.get("label", "")).upper())}'
                          + (f'<span>{e(str(p.get("sub", "")).upper())}</span>' if p.get("sub") else "") + '</div>'))
        for j, ln in enumerate(v.get("lines", [])):
            a, b = _ll(ln.get("from")), _ll(ln.get("to"))
            if not (a and b):
                continue
            ax, ay = _proj(a[1], a[0], lat0)
            bx, by = _proj(b[1], b[0], lat0)
            mx, my = (ax + bx) / 2, (ay + by) / 2 - math.hypot(bx - ax, by - ay) * .25
            col = TONE.get(ln.get("tone", "red"), TONE["red"])[1]
            marks.append((k, f'<path id="{eid}ln{k}_{j}" d="M{ax:.1f},{ay:.1f} Q{mx:.1f},{my:.1f} {bx:.1f},{by:.1f}" fill="none" stroke="{col}" stroke-width="4" vector-effect="non-scaling-stroke" stroke-linecap="round" style="filter:drop-shadow(0 0 6px {col})"/>', ""))
    svg = (f'<svg id="{eid}svg" width="{vw}" height="{vh}" style="position:absolute;left:0;top:0;overflow:hidden">'
           f'<defs>{"".join(defs)}</defs><rect width="{vw}" height="{vh}" fill="#0e1622"/>'
           f'<g id="{eid}cam">{world}{"".join(m_[1] for m_ in marks)}</g></svg>')
    labels = "".join(m_[2] for m_ in marks if m_[2])
    html_ = (f'<div id="{eid}" class="mapbox" style="top:{VIS_Y0 - 60}px;height:{vh}px">{svg}{labels}'
             f'<div class="mapfade"></div></div>')
    return html_, {"steps": steps, "marks": marks, "vw": vw, "vh": vh, "hi": hi, "beats": beats_maps}


def _ll(p):
    if not p:
        return None
    if isinstance(p, dict):
        if "lat" in p and "lon" in p:
            return float(p["lat"]), float(p["lon"])
        name = p.get("place") or p.get("city") or p.get("country")
    else:
        name = p
    c = L.city(name or "")
    if c:
        return c
    rec = L.country(name or "")
    if rec:
        return rec["l"][1], rec["l"][0]
    return None


def _cam(bb, vw, vh, top_frac=.55):
    """SVG transform that fits bbox into the upper part of the map box (cards sit below)."""
    x0, y0, x1, y1 = bb
    bw, bh = max(x1 - x0, 60), max(y1 - y0, 60)
    s = min(vw * .78 / bw, vh * top_frac * .85 / bh)
    s = min(s, 40)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return s, vw / 2 - cx * s, vh * top_frac / 2 + 40 - cy * s


# ── the page ────────────────────────────────────────────────────────────────────────────────────────────────────
_ASSETS = {}


def _asset(path):
    """Copy a file into the project's assets/ (once) and return its relative path."""
    if not path:
        return ""
    if path not in _ASSETS:
        name = "lib_" + re.sub(r"[^a-zA-Z0-9_.]", "_", os.path.relpath(path, L.HERE))[-60:]
        _ASSETS[path] = name
    return "assets/" + _ASSETS[path]


def _cap_lines(words, max_chars=28, max_words=6):
    lines, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1]["w"] if i + 1 < len(words) else ""
        text = " ".join(x["w"] for x in cur)
        unit_next = bool(re.match(r"^(%|percent|billion|million|trillion|tonnes|tons|mil|millones|bilhões|miliar|juta|triliun)", nxt.lower()))
        if (len(cur) >= max_words or len(text) + len(nxt) + 1 > max_chars or w["w"][-1:] in ".?!") and not unit_next:
            lines.append(cur)
            cur = []
    if cur:
        if lines and len(cur) == 1 and len(" ".join(x["w"] for x in lines[-1] + cur)) <= max_chars + 6:
            lines[-1] += cur
        else:
            lines.append(cur)
    return lines


def _norm(w):
    return re.sub(r"[^\w%$€£¥]", "", w.lower())


def _check_js(page, outdir):
    """One JavaScript error and the whole video is blank (18 Dec: '--' in a map tween): check it before rendering."""
    import subprocess
    code = "\n".join(re.findall(r"<script>(.*?)</script>", page, flags=re.S))
    if not code.strip() or not shutil.which("node"):
        return
    f = os.path.join(outdir, "_check.js")
    open(f, "w", encoding="utf-8").write(code)
    r = subprocess.run(["node", "--check", f], capture_output=True, text=True)
    os.remove(f)
    if r.returncode != 0:
        err = [l for l in (r.stderr or "").splitlines() if "Error" in l] or ["?"]
        raise RuntimeError("page script has an error: " + err[0][:200])


def build(script, timing, outdir, lang="en", logo=None, key_tone="green", music=None):
    clean_tones(script)
    if script.get("mood") not in MOOD:
        script["mood"] = "gold"
    for s_ in script.get("sections", []):
        if s_.get("mood") not in MOOD:
            s_["mood"] = script["mood"]
    """Write outdir/index.html (+ assets). Returns {"dur", "sfx", "bar_times", "elements"}."""
    _ASSETS.clear()
    os.makedirs(os.path.join(outdir, "assets", "fonts"), exist_ok=True)
    for f in ("Montserrat-VF.ttf", "BebasNeue-Regular.ttf"):
        shutil.copy(os.path.join(L.HERE, "assets", "fonts", f), os.path.join(outdir, "assets", "fonts", f))
    shutil.copy(os.path.join(L.NM, "gsap", "dist", "gsap.min.js"), os.path.join(outdir, "assets", "gsap.min.js"))
    beats = flat_beats(script)
    tb = timing["beats"]
    assert len(tb) == len(beats), f"timing has {len(tb)} beats, script {len(beats)}"
    last_word = max(w["t1"] for b in tb for w in b["words"]) if any(b["words"] for b in tb) else tb[-1]["t1"]
    dur = round(max(timing.get("dur", 0), last_word) + TAIL, 2)
    els_html, js, sfx = [], [], []
    keyc = KEY.get(key_tone, KEY["green"])

    # background: charcoal + one beam per mood (opacity cross-fades) + dust
    moods = sorted({b["mood"] for b in beats} | {"gold"})
    for m_ in moods:
        els_html.append(f'<div id="beam_{m_}" class="beam" style="background:linear-gradient(180deg,{MOOD[m_]}88 0%,{MOOD[m_]}38 45%,transparent 92%);opacity:0"></div>')
    rnd = random.Random(7)
    for i in range(55):
        x, y, r = rnd.uniform(0, W), rnd.uniform(0, H), rnd.uniform(1.5, 5)
        els_html.append(f'<div id="d{i}" class="dust" style="left:{x:.0f}px;top:{y:.0f}px;width:{r * 2:.0f}px;height:{r * 2:.0f}px;opacity:{rnd.uniform(.15, .55):.2f}"></div>')
        js.append(f'tl.fromTo("#d{i}",{{x:0,y:0}},{{x:{rnd.uniform(-90, 90):.0f},y:{rnd.uniform(-260, -80):.0f},duration:{dur},ease:"none"}},0);')
    cur_mood = None
    for b, tm in zip(beats, tb):
        if b["mood"] != cur_mood:
            t0 = max(0, tm["t0"] - .2)
            if cur_mood:
                js.append(f'tl.to("#beam_{cur_mood}",{{opacity:0,duration:.6}},{t0:.3f});')
            js.append(f'tl.to("#beam_{b["mood"]}",{{opacity:1,duration:{.6 if cur_mood else .01}}},{t0:.3f});')
            cur_mood = b["mood"]
    js.append(f'tl.fromTo(".beam",{{scaleX:1}},{{scaleX:1.08,duration:{dur / 2:.2f},yoyo:true,repeat:1,ease:"sine.inOut"}},0);')

    # captions (karaoke)
    lines = []
    for b, tm in zip(beats, tb):
        keys = {_norm(k) for k in b.get("key", [])}
        ws = [{**w, "key": _norm(w["w"]) in keys or bool(re.search(r"\d", w["w"]))} for w in tm["words"]]
        lines += _cap_lines(ws)
    for li, ln in enumerate(lines):
        t0 = ln[0]["t0"] - .05 if li else max(0, ln[0]["t0"] - .05)
        t1 = lines[li + 1][0]["t0"] - .05 if li + 1 < len(lines) else last_word + .6
        spans = "".join(f'<span id="w{li}_{k}" class="w"{" data-k" if w["key"] else ""}>{e(w["w"])}</span> ' for k, w in enumerate(ln))
        n = len(" ".join(w["w"] for w in ln))
        fs = 64 if n <= 25 else max(44, int(64 * 25 / n))       # always one line: long lines get a smaller font
        els_html.append(f'<div id="cap{li}" class="clip cap" style="font-size:{fs}px" data-start="{t0:.3f}" data-duration="{max(.1, t1 - t0):.3f}" data-track-index="5">{spans}</div>')
        for k, w in enumerate(ln):
            col = keyc if w["key"] else "#ffffff"
            js.append(f'tl.fromTo("#w{li}_{k}",{{color:"rgba(255,255,255,.4)"}},{{color:"{col}",duration:.08}},{w["t0"]:.3f});')
        js.append(f'tl.fromTo("#cap{li}",{{y:14,opacity:0}},{{y:0,opacity:1,duration:.14,ease:"power2.out"}},{t0:.3f});')

    # sections → scenes (hook and ending have no pill)
    groups = []
    for i, b in enumerate(beats):
        if not groups or groups[-1]["sec"] != b["sec"]:
            groups.append({"sec": b["sec"], "label": b.get("label", ""), "idx": []})
        groups[-1]["idx"].append(i)
    bar_on = []
    for gi, g in enumerate(groups):
        t0 = max(0, tb[g["idx"][0]]["t0"] - .15)
        t1 = (tb[groups[gi + 1]["idx"][0]]["t0"] - .15) if gi + 1 < len(groups) else dur
        sid = f"s{gi}"
        if g["label"]:
            els_html.append(f'<div id="pill{gi}" class="clip pillh" data-start="{t0:.3f}" data-duration="{t1 - t0:.3f}" data-track-index="6"><div id="pill{gi}i" class="pill">{e(g["label"])}</div></div>')
            js.append(f'tl.fromTo("#pill{gi}i",{{scale:.8,opacity:0}},{{scale:1,opacity:1,duration:.3,ease:"back.out(2)"}},{t0:.3f});')
        if gi:
            sfx.append((t0, "whoosh"))
        if g["sec"] == "ending":
            h_, j_, s_ = _ending(script, beats, g, tb, t0, dur, lang)
            els_html.append(f'<div id="{sid}" class="clip vis" data-start="{t0:.3f}" data-duration="{dur - t0:.3f}" data-track-index="2">{h_}</div>')
            js += j_
            sfx += s_
            continue
        inner, scene_js, scene_sfx = _scene(sid, [beats[i] for i in g["idx"]], [tb[i] for i in g["idx"]], lang, t1)
        els_html.append(f'<div id="{sid}" class="clip vis" data-start="{t0:.3f}" data-duration="{t1 - t0:.3f}" data-track-index="{2 + gi % 2}"><div id="{sid}in" class="visin">{inner}</div></div>')
        js += scene_js
        sfx += scene_sfx
        if gi + 1 < len(groups):
            js.append(f'tl.to("#{sid}in",{{scale:.95,opacity:0,duration:.2,ease:"power2.in"}},{t1 - .2:.3f});')
        for i in g["idx"]:
            bar_on.append((tb[i]["t0"], beats[i].get("bar")))

    # source line (latest source named on a beat)
    srcs = {s["id"]: s for s in script.get("sources", [])}
    last = None
    for b, tm in zip(beats, tb):
        sname = srcs.get(b.get("src"), {}).get("name") if b.get("src") else None
        if sname and sname != last:
            js.append(f'tl.set("#src",{{textContent:{json.dumps(SRC_WORD.get(lang, "Source") + ": " + sname)}}},{tm["t0"]:.3f});'
                      f'tl.fromTo("#src",{{opacity:0}},{{opacity:1,duration:.3}},{tm["t0"]:.3f});')
            last = sname
    els_html.append('<div id="src" class="src"></div>')

    # stat bar
    bar = script.get("bar") or []
    cw = (W - 2 * SIDE - 24) / 3
    for i, c in enumerate(bar[:3]):
        els_html.append(f'<div id="bar{i}" class="cell" style="left:{SIDE + i * (cw + 12):.0f}px;width:{cw:.0f}px">'
                        f'<div class="k" style="font-size:{_fit(str(c["label"]), 22, cw - 40, .78)}px">{e(str(c["label"]))}</div>'
                        f'<div class="v" style="font-size:{_fit(str(c["value"]), 46, cw - 40, .66)}px">{e(str(c["value"]))}</div></div>')
        js.append(f'tl.fromTo("#bar{i}",{{y:140,opacity:0}},{{y:0,opacity:1,duration:.5,ease:"power3.out"}},{.5 + i * .08:.2f});')
    ids = [c.get("id", str(i)) for i, c in enumerate(bar[:3])]
    prev = None
    for t_, on in bar_on:
        if on == prev:
            continue
        for i, cid in enumerate(ids):
            lit = (on == cid)
            js.append(f'tl.to("#bar{i}",{{backgroundColor:"{"#f5a623" if lit else "rgba(18,20,26,.85)"}",borderColor:"{"#ffd27a" if lit else "#3a3f4b"}",y:{-6 if lit else 0},duration:.25}},{t_:.3f});'
                      f'tl.to("#bar{i} .k, #bar{i} .v",{{color:"{"#1b1e25" if lit else ""}",duration:.25}},{t_:.3f});')
        prev = on

    # cold open: the ending's question for the first 0.45 s (works as the cover)
    end = script.get("ending", {})
    if end.get("question"):
        els_html.append(f'<div id="cold" class="clip cold" data-start="0" data-duration="0.45" data-track-index="8">'
                        f'<div class="setup">{e(end.get("setup", ""))}</div><div class="q">{_q_html(end["question"])}</div></div>')

    if logo:
        shutil.copy(logo, os.path.join(outdir, "assets", "logo.png"))
        els_html.append(f'<img id="logo" src="assets/logo.png" style="position:absolute;left:{SIDE - 10}px;top:{VIS_Y1 - 72}px;width:84px;height:84px;border-radius:50%;opacity:.85;z-index:30">')
    for src, name in _ASSETS.items():
        shutil.copy(src, os.path.join(outdir, "assets", name))
    if music:
        pass                                              # mixed after the render (sound.py)
    page = PAGE.format(W=W, H=H, DUR=dur, CSS=CSS, ELS="\n".join(els_html), JS="\n".join(js))
    open(os.path.join(outdir, "index.html"), "w", encoding="utf-8").write(page)
    _check_js(page, outdir)
    return {"dur": dur, "sfx": sorted(sfx), "beats": len(beats)}


SRC_WORD = {"en": "Source", "es": "Fuente", "pt": "Fonte", "id": "Sumber"}


def _q_html(q):
    words = str(q).split()
    if len(words) <= 2:
        return f'<span class="gold">{e(q)}</span>'
    cut = max(1, len(words) - max(1, len(words) // 3))
    return e(" ".join(words[:cut])) + ' <span class="gold">' + e(" ".join(words[cut:])) + "</span>"


def flat_beats(script):
    """hook + sections + ending → one list of beats, each with sec, label, mood."""
    out = []
    hook = script.get("hook")
    if hook:
        out.append({**hook, "sec": "hook", "label": "", "mood": hook.get("mood", script.get("mood", "gold"))})
    for k, s in enumerate(script.get("sections", [])):
        for b in s["beats"]:
            out.append({**b, "sec": f"sec{k}", "label": s.get("label", ""), "mood": s.get("mood", "gold")})
    end = script.get("ending")
    if end:
        for b in end.get("beats") or [{"say": end.get("say", "")}]:
            out.append({**b, "sec": "ending", "label": "", "mood": end.get("mood", script.get("mood", "gold"))})
    return out


def _land(b, tm):
    """When the beat's visual lands: on its `at` word if given, else just after the beat starts."""
    at = (b.get("visual") or {}).get("at")
    if at:
        for w in tm["words"]:
            if _norm(w["w"]).startswith(_norm(str(at).split()[0])):
                return max(tm["t0"], w["t0"] - .08)
    return tm["t0"] + .05


def _scene(sid, beats, tms, lang, t_end):
    """Build one section: elements stacked in the visual area, re-laid out at each beat (the build-up rule)."""
    html_, js, sfx = [], [], []
    stack, all_els = [], []
    map_beats = [b["visual"] for b in beats if (b.get("visual") or {}).get("type") == "map"]
    mapinfo = None
    area0, area1 = VIS_Y0, VIS_Y1
    if map_beats:
        mh, mapinfo = map_scene(sid + "m", map_beats, lang)
        if mh:
            html_.append(mh)
            area0 = VIS_Y0 + (VIS_Y1 - VIS_Y0) * .52            # cards sit in the lower half, the map above
    mk = 0
    last = None
    for bi, (b, tm) in enumerate(zip(beats, tms)):
        v = b.get("visual") or {}
        t = _land(b, tm)
        typ = v.get("type")
        if typ == "map" and mapinfo:
            js += _map_step(sid + "m", mapinfo, mk, t, first=(mk == 0))
            sfx.append((t, "whoosh"))
            mk += 1
            continue
        if not typ:
            continue
        if v.get("update") and last is not None and last.kind == typ:
            if typ == "donut":
                js += [s.replace("{T}", f"{tt:.3f}") for tt, s in donut_update(last, v, t)]
                sfx.append((t, "tick"))
            elif typ == "line":
                js.append(_line_reveal_js(last.id, last, int(v.get("show_to", last.state["n"] - 1)), float(v.get("draw_s", 1.4))).replace("{T}", f"{t:.3f}"))
                for k, tg in enumerate(last.state["tags"]):
                    if tg.get("later") and int(tg.get("i", 0)) <= last.state["show"] and not tg.get("_shown"):
                        tg["_shown"] = True
                        dt = .8 if int(tg.get("i", 0)) > (last.state["drop"] or 0) else .2
                        js.append(f'tl.fromTo("#{last.id}t{k}",{{scale:0,opacity:0}},{{scale:1,opacity:1,duration:.28,ease:"back.out(2)"}},{t + dt:.3f});')
                        sfx.append((t + dt, "tick"))
                sfx.append((t, "draw"))
            elif typ == "number":
                th, dc = LOCALE.get(lang, (",", "."))
                js.append(f'(function(){{var o={{n:0}},el=document.getElementById("{last.id}n");tl.fromTo(o,{{n:{float(v.get("from", 0))}}},{{n:{float(v["value"])},duration:.9,ease:"power3.out",'
                          f'onUpdate:function(){{el.textContent={json.dumps(v.get("prefix", ""))}+fmt(o.n,{_dec(v)},"{th}","{dc}")+{json.dumps(v.get("suffix", ""))};}}}},{t:.3f});}})();')
                if v.get("tone"):
                    js.append(f'tl.set("#{last.id}n",{{attr:{{style:"font-size:120px;{_gold_text(v["tone"])}"}}}},{t:.3f});')
                sfx.append((t, "count"))
            continue
        fn = ELEMENTS.get(typ)
        if not fn:
            continue
        eid = f"{sid}e{bi}"
        try:
            el = fn(eid, v, lang, t, None)
        except Exception:                                  # a broken visual never stops the video: a plain tag instead
            words = [k for k in (b.get("key") or []) if isinstance(k, str)] or (b.get("say") or "").split()[:2] or [""]
            el = ELEMENTS["tag"](eid, {"text": str(words[0]).upper()[:28], "tone": "gold"}, lang, t, None)
        el.t = t
        all_els.append(el)
        js += [s.replace("{T}", f"{tt:.3f}") for tt, s in el.js]
        sfx += [(t + dt, k) for dt, k in el.sfx]
        if el.overlay:
            target = stack[-1] if stack else None
            el.target = target
            html_.append(f'<div id="{eid}w" class="el ov" style="opacity:0"><div id="{eid}" class="elin">{el.html}</div></div>')
            js.append(f'tl.set("#{eid}w",{{opacity:1}},{t:.3f});')
            if target is not None:
                js.append(f'tl.set("#{eid}w",{{top:{target.y_now + target.h * .5 - 95:.0f}}},{t:.3f});')
            continue
        stack.append(el)
        last = el
        # lay out: drop the oldest until everything fits; scale a lone tall element down
        while len(stack) > 1 and sum(x.h for x in stack) + GAP * (len(stack) - 1) > (area1 - area0):
            old = stack.pop(0)
            js.append(f'tl.to("#{old.id}w",{{opacity:0,duration:.22,ease:"power2.in"}},{t - .05:.3f});')
        total = sum(x.h for x in stack) + GAP * (len(stack) - 1)
        sc = min(1, (area1 - area0) / total) if total else 1
        y = area0 + ((area1 - area0) - total * sc) / 2
        for x in stack:
            if x is el:
                html_.append(f'<div id="{x.id}w" class="el" style="top:{y:.0f}px;height:{x.h:.0f}px;opacity:0">'
                             f'<div id="{x.id}" class="elin">{x.html}</div></div>')
                js.append(f'tl.fromTo("#{x.id}w",{{opacity:0,scale:{sc:.3f}}},{{opacity:1,scale:{sc:.3f},transformOrigin:"50% 0",duration:.2}},{t + (.12 if len(stack) > 1 else -.02):.3f});')
            else:
                js.append(f'tl.to("#{x.id}w",{{top:{y:.0f},scale:{sc:.3f},duration:.35,ease:"power2.inOut"}},{t - .05:.3f});')
            x.y_now = y
            y += (x.h + GAP) * sc
    return "".join(html_), js, sfx


def _map_step(mid, info, k, t, first=False):
    bb = info["steps"][k]
    out = []
    if bb:
        s, tx, ty = _cam(bb, info["vw"], info["vh"])
        if first:
            vw, vh = info["vw"], info["vh"]
            s0 = s * .45
            cx_, cy_ = (vw / 2 - tx) / s, (vh * .55 / 2 + 40 - ty) / s        # same centre, zoomed out
            a = (s0, vw / 2 - cx_ * s0, vh * .55 / 2 + 40 - cy_ * s0)
            out.append(f'tl.fromTo("#{mid}",{{opacity:0}},{{opacity:1,duration:.4}},{max(0, t - .3):.3f});')
        else:
            a = info["cam"]
        out.append(f'(function(){{var c=document.getElementById("{mid}cam"),o={{s:0}};function put(k){{'
                   f'var S=({a[0]:.5f})+(({s:.5f})-({a[0]:.5f}))*k,X=({a[1]:.2f})+(({tx:.2f})-({a[1]:.2f}))*k,Y=({a[2]:.2f})+(({ty:.2f})-({a[2]:.2f}))*k;'
                   f'c.setAttribute("transform","translate("+X+","+Y+") scale("+S+")");_mapLabels("{mid}",X,Y,S);}}'
                   f'tl.fromTo(o,{{s:0}},{{s:1,duration:{1.3 if first else .9},ease:"power2.inOut",onUpdate:function(){{put(o.s);}}}},{t:.3f});'
                   + (f'put(0);' if first else '') + '})();')
        info["cam"] = (s, tx, ty)
    for c in info["beats"][k].get("countries", []):
        cc = L.country_code(c)
        if cc:
            out.append(f'tl.to("#{mid}h{cc}",{{opacity:1,duration:.5}},{t + .3:.3f});')
    for idx, (kk, svgm, lab) in enumerate(info["marks"]):
        if kk != k:
            continue
        m = re.search(r'id="([^"]+)"', svgm).group(1)
        if m.startswith(f"{mid}ln"):
            out.append(f'(function(){{var p=document.getElementById("{m}"),l=p.getTotalLength();p.style.strokeDasharray=l;'
                       f'tl.fromTo(p,{{strokeDashoffset:l}},{{strokeDashoffset:0,duration:.9,ease:"power2.inOut"}},{t + .4:.3f});}})();')
        else:
            out.append(f'tl.fromTo("#{m}",{{scale:0,opacity:0}},{{scale:1,opacity:1,duration:.3,ease:"back.out(2.5)"}},{t + .5:.3f});')
            lid = re.search(r'id="([^"]+)"', lab).group(1) if lab else None
            if lid:
                out.append(f'tl.fromTo("#{lid}",{{opacity:0}},{{opacity:1,duration:.3}},{t + .6:.3f});')
    return out


def _ending(script, beats, g, tb, t0, dur, lang):
    end = script.get("ending", {})
    objs = end.get("objects") or ["gold_row"]
    q = end.get("question", "")
    longest = max((len(w) for w in q.split()), default=1)
    sz = int(min(104, 960 / (longest * .72 + 1), 960 * 3 / (max(1, len(q)) * .66)))
    sz = max(sz, 58)
    parts = [f'<div id="endsetup" class="setup" style="top:{VIS_Y0 + 20}px">{e(end.get("setup", ""))}</div>',
             f'<div id="endq" class="q" style="top:{VIS_Y0 + 120}px;font-size:{sz}px">{_q_html(q)}</div>']
    js, sfx = [], []
    js.append(f'tl.fromTo("#endsetup",{{y:30,opacity:0}},{{y:0,opacity:1,duration:.35}},{t0 + .1:.3f});')
    js.append(f'tl.fromTo("#endq",{{scale:.6,opacity:0}},{{scale:1,opacity:1,duration:.45,ease:"back.out(1.7)"}},{t0 + .5:.3f});')
    sfx += [(t0 + .5, "pop")]
    lines, cur = 1, 0
    for w_ in q.split():                                   # word-wrap like the browser (≈ .72·size per char, 960 px)
        wl = (len(w_) + 1) * sz * .72
        if cur and cur + wl > 960:
            lines, cur = lines + 1, wl
        else:
            cur += wl
    q_bottom = VIS_Y0 + 120 + lines * sz * 1.08
    top = max(q_bottom + 30, VIS_Y1 - 250)
    room = VIS_Y1 + 40 - top                               # height left under the question
    size = 220 if len(objs) > 1 else 420
    size = min(size, room - 20)
    row = []
    for k, n in enumerate(objs[:4] if size >= 90 else []):  # no room: no objects
        s_, h = _obj(n, size, f"end{k}")
        if h > room - 10:
            s_, h = _obj(n, size * (room - 10) / h, f"end{k}")
        row.append(f'<div id="endo{k}">{s_}</div>')
        js.append(f'tl.fromTo("#endo{k}",{{y:-700,opacity:0}},{{y:0,opacity:1,duration:1.0,ease:"bounce.out"}},{t0 + 1.0 + k * .2:.3f});')
        sfx.append((t0 + 1.5 + k * .2, "thud"))
    parts.append(f'<div class="row" style="position:absolute;left:0;right:0;top:{top:.0f}px;height:{VIS_Y1 + 40 - top:.0f}px;gap:24px;align-items:flex-end;overflow:visible">{"".join(row)}</div>')
    rnd = random.Random(3)
    for i in range(36):
        x0 = rnd.uniform(60, W - 60)
        parts.append(f'<div id="fl{i}" class="fleck" style="left:{x0:.0f}px;top:{VIS_Y0 - 80}px"></div>')
        js.append(f'tl.fromTo("#fl{i}",{{y:0,rotation:0,opacity:0}},{{y:{rnd.uniform(500, 900):.0f},rotation:{rnd.uniform(-400, 400):.0f},opacity:1,duration:{rnd.uniform(2.2, 3.4):.2f},ease:"power1.in"}},{t0 + .8 + rnd.uniform(0, 1.2):.3f});')
    return "".join(parts), js, sfx


CSS = """
@font-face{font-family:Mont;src:url(assets/fonts/Montserrat-VF.ttf);font-weight:100 900}
@font-face{font-family:Bebas;src:url(assets/fonts/BebasNeue-Regular.ttf)}
html,body{margin:0;background:#14161b}
#root{position:relative;width:1080px;height:1920px;overflow:hidden;font-family:Mont;
 background:radial-gradient(ellipse 85% 70% at 50% 42%,#262a33 0%,#1b1e25 60%,#121419 100%)}
.beam{position:absolute;left:0;right:0;top:-40px;height:1500px;clip-path:polygon(39% 0,61% 0,98% 100%,2% 100%);filter:blur(26px);transform-origin:50% 0;mix-blend-mode:screen}
.dust{position:absolute;border-radius:50%;background:#fff1d6;filter:blur(1.2px)}
.cap{position:absolute;left:40px;right:40px;top:262px;text-align:center;white-space:nowrap;font:800 64px/78px Mont;color:rgba(255,255,255,.4);z-index:20;text-shadow:0 3px 14px rgba(0,0,0,.6)}
.cap .w{display:inline}
.pillh{position:absolute;left:0;right:0;top:404px;text-align:center;z-index:19}
.pill{display:inline-block;padding:10px 26px;border-radius:30px;background:#0d0e12;color:#fff;font:800 30px Mont;letter-spacing:.03em;box-shadow:0 4px 18px rgba(0,0,0,.5)}
.vis{position:absolute;inset:0;z-index:10} .visin{position:absolute;inset:0}
.el{position:absolute;left:0;right:0;display:flex;flex-direction:column;align-items:center}
.el.ov{z-index:12;height:190px;justify-content:center}
.elin{display:flex;flex-direction:column;align-items:center}
.row{display:flex;justify-content:center}
.big{font-weight:900;line-height:1.02;text-align:center;letter-spacing:-.01em;white-space:nowrap}
.caps{font-weight:800;letter-spacing:.08em;text-transform:uppercase;text-align:center;margin-top:6px}
.card{background:rgba(18,20,26,.88);border:3px solid #3a3f4b;border-radius:18px;box-sizing:border-box}
.tag{position:absolute;width:auto;white-space:nowrap;padding:8px 18px;border-radius:12px;font:900 30px Mont;box-shadow:0 6px 18px rgba(0,0,0,.5)}
.tag.static{position:relative}
.ax{font:700 24px Mont;fill:#8b93a3}
.stamp{font:900 120px Mont;border:12px solid;border-radius:22px;padding:6px 34px;letter-spacing:.02em;background:rgba(0,0,0,.25)}
.side{width:420px;padding:20px 24px} .stitle{font:900 36px Mont;text-align:center;margin:10px 0 8px}
.pt{font:700 28px Mont;color:#eee;margin:6px 0}
.brow{display:flex;align-items:center;gap:18px;height:80px;margin-bottom:16px}
.bname{width:180px;font:800 28px Mont;color:#fff;text-transform:uppercase}
.btrack{flex:1;height:30px;border-radius:15px;background:rgba(255,255,255,.08);overflow:hidden}
.bfill{height:100%;border-radius:15px}
.bval{width:170px;text-align:right;font:900 34px Mont}
.flag{border-radius:8px;box-shadow:0 4px 16px rgba(0,0,0,.6);object-fit:cover}
.dot{position:absolute;top:20px;width:26px;height:26px;border-radius:50%;background:#ffc83c;box-shadow:0 0 14px #ffb02e}
.tl{position:absolute;top:60px;font:900 34px Mont;color:#fff} .tl span{font:700 22px Mont;color:#aab}
.mon{height:96px;border-radius:14px;border:3px solid #3a3f4b;background:rgba(18,20,26,.85);color:#6b7383;font:900 40px Mont;display:flex;align-items:center;justify-content:center}
.breaking{position:relative;width:860px;height:500px;border-radius:22px;overflow:hidden;background:radial-gradient(ellipse at 50% 40%,#3a3424,#14161b 75%);border:4px solid #f4f6fa;box-shadow:0 0 40px rgba(0,0,0,.6)}
.live{position:absolute;left:22px;top:18px;background:#e0313b;color:#fff;font:900 26px Mont;padding:4px 14px;border-radius:8px}
.lower{position:absolute;left:0;right:0;bottom:0;display:flex;height:80px;align-items:stretch;font:900 32px Mont}
.lower span{background:#e0313b;color:#fff;padding:0 22px;display:flex;align-items:center}
.lower b{flex:1;background:#f4f6fa;color:#111;padding:0 22px;display:flex;align-items:center;font-weight:900;line-height:1.05;overflow:hidden}
.bubble{max-width:820px;background:#f4f6fa;color:#111;font:900 44px/56px Mont;padding:26px 34px;border-radius:30px;text-align:center;text-transform:uppercase}
.itile{width:190px;padding:20px 0;border-radius:24px;background:rgba(18,20,26,.88);border:3px solid #3a3f4b;display:flex;flex-direction:column;align-items:center;gap:10px;font:800 24px Mont;color:#fff;text-transform:uppercase;text-align:center}
.fcell{display:flex;flex-direction:column;align-items:center;gap:10px;font:900 26px Mont;color:#fff}
.fside{display:flex;flex-direction:column;align-items:center;width:340px}
.trow{display:flex;justify-content:space-between;font:800 30px Mont;color:#fff;padding:12px 0;border-bottom:2px solid rgba(255,255,255,.08)} .trow b{color:#ffc83c}
.mapbox{position:absolute;left:0;right:0;overflow:hidden;opacity:0}
.mapfade{position:absolute;inset:0;background:linear-gradient(180deg,#1b1e25 0%,transparent 14%,transparent 80%,#1b1e25 100%),linear-gradient(90deg,#1b1e25 0%,transparent 10%,transparent 90%,#1b1e25 100%);pointer-events:none}
.pinlab{position:absolute;z-index:3;transform:translate(-50%,-150%);background:#0d0e12;color:#fff;font:900 24px Mont;padding:6px 12px;border-radius:8px;white-space:nowrap;text-align:center;opacity:0}
.pinlab span{display:block;font:800 17px Mont;color:#ffc83c}
.src{position:absolute;right:70px;top:1252px;font:700 22px Mont;color:#8b93a3;z-index:18;opacity:0}
.cell{position:absolute;top:1290px;height:110px;box-sizing:border-box;border:3px solid #3a3f4b;border-radius:14px;background:rgba(18,20,26,.85);z-index:18;padding:12px 18px}
.cell .k{font:800 22px Mont;color:#9aa2b0;letter-spacing:.06em;white-space:nowrap;overflow:hidden}
.cell .v{font:900 46px Mont;color:#fff;text-align:right;margin-top:2px;white-space:nowrap}
.cold{position:absolute;inset:0;z-index:40;background:radial-gradient(ellipse at 50% 40%,#2b2a24,#14161b 80%);display:flex;flex-direction:column;align-items:center;justify-content:center}
.setup{position:absolute;left:70px;right:70px;text-align:center;font:900 50px/60px Mont;color:#fff;text-transform:uppercase}
.cold .setup{position:relative;left:0;right:0;margin-bottom:40px}
.q{position:absolute;left:60px;right:60px;text-align:center;font-weight:900;line-height:1.05;overflow-wrap:break-word;color:#fff;text-transform:uppercase;text-shadow:0 0 30px rgba(0,0,0,.6)}
.cold .q{position:relative;left:0;right:0;font-size:104px;padding:0 60px}
.q .gold{text-shadow:none;background:linear-gradient(180deg,#ffe28a,#f5a524);-webkit-background-clip:text;background-clip:text;color:transparent;filter:drop-shadow(0 0 20px #ffb02e88)}
.fleck{position:absolute;width:12px;height:22px;background:linear-gradient(180deg,#ffe28a,#d99a1e);border-radius:2px;opacity:0}
"""

PAGE = """<!doctype html><html><head><meta charset="utf-8"><style>{CSS}</style><script src="assets/gsap.min.js"></script></head><body>
<div id="root" data-composition-id="main" data-start="0" data-duration="{DUR}" data-width="{W}" data-height="{H}">
{ELS}
</div>
<script>
window.__timelines = window.__timelines || {{}};
function fmt(n,d,th,dc){{var s=Math.abs(n).toFixed(d).split(".");s[0]=s[0].replace(/\\B(?=(\\d{{3}})+(?!\\d))/g,th);return (n<0?"−":"")+s.join(dc);}}
function _mapLabels(mid,X,Y,S){{document.querySelectorAll("#"+mid+" .pinlab,#"+mid+" .pin").forEach(function(el){{var x=+el.dataset.x,y=+el.dataset.y;
 if(el.classList.contains("pin")){{el.setAttribute("transform","translate("+x+","+y+") scale("+(1/S)+")");}}else{{el.style.left=(X+x*S)+"px";el.style.top=(Y+y*S)+"px";}}}});}}
const tl = gsap.timeline({{paused:true}});
{JS}
window.__timelines["main"] = tl;
</script></body></html>"""
