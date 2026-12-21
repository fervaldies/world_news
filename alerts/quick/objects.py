"""objects.py — the ⚡ Quick explainer object library: small, accurate objects drawn in code as SVG.

svg(name, w, uid) → an <svg> string w px wide (height follows the object's own shape). Every object has gradients,
a highlight and a soft shadow so it reads well on the charcoal background. OBJECTS lists them; ALIASES maps other
words to the closest one. When nothing fits, icon.py picks the closest Tabler icon (MIT) instead.
Add a new object: write a function returning (inner_svg, view_w, view_h) and add it to OBJECTS (+ ALIASES), then
regenerate ASSETS.md (see QUICK_STYLE.md). Premium mode adds more detailed ones here so GitHub can reuse them.
"""
import math


def _lg(uid, name, stops, x2=0, y2=1):
    s = "".join(f'<stop offset="{o}" stop-color="{c}"/>' for o, c in stops)
    return f'<linearGradient id="{uid}{name}" x1="0" y1="0" x2="{x2}" y2="{y2}">{s}</linearGradient>'


def _rg(uid, name, stops, cx=.35, cy=.3, r=.8):
    s = "".join(f'<stop offset="{o}" stop-color="{c}"/>' for o, c in stops)
    return f'<radialGradient id="{uid}{name}" cx="{cx}" cy="{cy}" r="{r}">{s}</radialGradient>'


def _shadow(cx, cy, rx, ry=None, a=.45):
    return f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry or rx * .12}" fill="#000" opacity="{a}"/>'


# ── money ────────────────────────────────────────────────────────────────────
def _bar(uid, x, y, w, engrave=True):
    h, top, ins = w * .30, w * .26, w * .15
    g = (f'<polygon points="{x+ins:.1f},{y:.1f} {x+w-ins:.1f},{y:.1f} {x+w:.1f},{y+top:.1f} {x:.1f},{y+top:.1f}" fill="url(#{uid}gt)"/>'
         f'<polygon points="{x:.1f},{y+top:.1f} {x+w:.1f},{y+top:.1f} {x+w-ins*.25:.1f},{y+top+h:.1f} {x+ins*.25:.1f},{y+top+h:.1f}" fill="url(#{uid}gf)"/>'
         f'<polygon points="{x:.1f},{y+top:.1f} {x+ins:.1f},{y:.1f} {x+ins*1.15:.1f},{y+top*.15:.1f} {x+ins*.35:.1f},{y+top:.1f}" fill="#fff6c8" opacity=".55"/>'
         f'<line x1="{x+ins*1.3:.1f}" y1="{y+top*.3:.1f}" x2="{x+w*.55:.1f}" y2="{y+top*.3:.1f}" stroke="#fffbe6" stroke-width="{max(1.5, w*.018):.1f}" stroke-linecap="round" opacity=".8"/>')
    if engrave and w >= 60:
        g += (f'<rect x="{x+w*.3:.1f}" y="{y+top+h*.22:.1f}" width="{w*.4:.1f}" height="{h*.5:.1f}" rx="{w*.02:.1f}" fill="none" stroke="#9a6a10" stroke-width="{w*.012:.1f}" opacity=".7"/>'
              f'<text x="{x+w/2:.1f}" y="{y+top+h*.58:.1f}" font-family="Mont" font-weight="800" font-size="{w*.07:.1f}" fill="#8a5c0a" text-anchor="middle" opacity=".85">FINE GOLD 999.9</text>')
    return g


def _gold_defs(uid):
    return (_lg(uid, "gt", [(0, "#fff3b8"), (.5, "#ffd860"), (1, "#f2b232")], 1, 1)
            + _lg(uid, "gf", [(0, "#f6c04a"), (.6, "#d99a1e"), (1, "#a8700e")]))


def gold_bar(uid):
    return f'<defs>{_gold_defs(uid)}</defs>{_shadow(100, 66, 96)}{_bar(uid, 4, 4, 192)}', 200, 72


def gold_stack(uid, rows=(4, 3, 2, 1)):
    bw, step = 100, 34
    W = bw * rows[0] * .94 + 12
    H = step * len(rows) + bw * .62
    parts = [_shadow(W / 2, H - 4, W * .48)]
    for r, n in enumerate(rows):
        x0 = (W - bw * n * .94) / 2
        y = H - bw * .6 - r * step
        parts += [_bar(uid, x0 + k * bw * .94, y, bw * .92) for k in range(n)]
    return f'<defs>{_gold_defs(uid)}</defs>' + "".join(parts), W, H


def gold_row(uid, n=5):
    bw = 100
    W = bw * n * .94 + 12
    return f'<defs>{_gold_defs(uid)}</defs>{_shadow(W/2, 66, W*.48)}' + "".join(_bar(uid, 6 + k * bw * .94, 4, bw * .92) for k in range(n)), W, 72


def coin(uid, label="$"):
    return (f'<defs>{_rg(uid, "c", [(0, "#fff2b0"), (.55, "#f5c040"), (1, "#b07a12")])}</defs>{_shadow(60, 116, 52)}'
            f'<circle cx="60" cy="60" r="56" fill="url(#{uid}c)" stroke="#a06c10" stroke-width="3"/>'
            f'<circle cx="60" cy="60" r="44" fill="none" stroke="#c58a1a" stroke-width="3" opacity=".8"/>'
            f'<text x="60" y="78" font-family="Mont" font-weight="900" font-size="50" fill="#9a6408" text-anchor="middle">{label}</text>'
            f'<path d="M24 38 A44 44 0 0 1 60 16" stroke="#fffbe0" stroke-width="5" fill="none" stroke-linecap="round" opacity=".7"/>'), 120, 124


def coins(uid):
    out = [f'<defs>{_rg(uid, "c", [(0, "#fff2b0"), (.55, "#f5c040"), (1, "#b07a12")])}</defs>', _shadow(110, 128, 100)]
    for i, (x, y) in enumerate([(20, 60), (100, 70), (60, 20), (140, 30)]):
        out.append(f'<g transform="translate({x},{y})"><ellipse cx="40" cy="44" rx="40" ry="14" fill="#a06c10"/>'
                   f'<ellipse cx="40" cy="36" rx="40" ry="14" fill="url(#{uid}c)" stroke="#a06c10" stroke-width="2"/></g>')
    return "".join(out), 220, 140


def banknotes(uid, symbol="$", color="#3f9a5a"):
    light = "#8fd4a0" if color == "#3f9a5a" else "#d8c8f0"
    out = [f'<defs>{_lg(uid, "n", [(0, light), (1, color)], 1, 1)}</defs>', _shadow(130, 156, 120)]
    for k in range(6):
        y = 120 - k * 12
        out.append(f'<rect x="{18 + k*2}" y="{y}" width="224" height="40" rx="4" fill="{color}" stroke="#1f5a30" stroke-width="2"/>')
    out.append(f'<g transform="rotate(-6 130 50)"><rect x="20" y="20" width="224" height="96" rx="6" fill="url(#{uid}n)" stroke="#1f5a30" stroke-width="3"/>'
               f'<rect x="32" y="30" width="200" height="76" rx="4" fill="none" stroke="#1f5a30" stroke-width="2" opacity=".6"/>'
               f'<circle cx="132" cy="68" r="26" fill="none" stroke="#1f5a30" stroke-width="3"/>'
               f'<text x="132" y="80" font-family="Mont" font-weight="900" font-size="34" fill="#1f5a30" text-anchor="middle">{symbol}</text>'
               f'<text x="52" y="54" font-family="Mont" font-weight="800" font-size="18" fill="#1f5a30">100</text>'
               f'<text x="190" y="98" font-family="Mont" font-weight="800" font-size="18" fill="#1f5a30">100</text>'
               f'<rect x="20" y="58" width="224" height="20" fill="#e8e2c8" opacity=".85"/></g>')
    return "".join(out), 264, 170


def money_printer(uid):
    return (f'<defs>{_lg(uid, "m", [(0, "#7c8494"), (1, "#3c424e")])}{_lg(uid, "n", [(0, "#8fd4a0"), (1, "#3f9a5a")], 1, 1)}</defs>{_shadow(120, 216, 110)}'
            f'<rect x="20" y="70" width="200" height="140" rx="14" fill="url(#{uid}m)" stroke="#262a33" stroke-width="3"/>'
            f'<rect x="40" y="20" width="160" height="60" rx="8" fill="#e9edf2" stroke="#9aa2b0" stroke-width="3"/>'
            f'<rect x="40" y="100" width="160" height="18" rx="9" fill="#1b1e25"/>'
            f'<circle cx="190" cy="150" r="9" fill="#46e68c"/><circle cx="165" cy="150" r="9" fill="#ffc83c"/>'
            f'<g transform="rotate(4 120 150)"><rect x="56" y="112" width="128" height="80" rx="4" fill="url(#{uid}n)" stroke="#1f5a30" stroke-width="2"/>'
            f'<text x="120" y="164" font-family="Mont" font-weight="900" font-size="34" fill="#1f5a30" text-anchor="middle">$</text></g>'), 240, 230


def piggy_bank(uid):
    return (f'<defs>{_rg(uid, "p", [(0, "#ffd0dc"), (1, "#e07a96")])}</defs>{_shadow(120, 196, 96)}'
            f'<ellipse cx="120" cy="110" rx="96" ry="72" fill="url(#{uid}p)"/><circle cx="204" cy="104" r="26" fill="url(#{uid}p)"/>'
            f'<ellipse cx="214" cy="106" rx="10" ry="8" fill="#c45a78"/><path d="M70 50 l14 -30 l18 32 z" fill="#e07a96"/>'
            f'<rect x="96" y="40" width="44" height="8" rx="4" fill="#7a2a40"/><circle cx="170" cy="88" r="6" fill="#3a1a24"/>'
            f'<rect x="56" y="160" width="22" height="34" rx="6" fill="#d06a88"/><rect x="150" y="160" width="22" height="34" rx="6" fill="#d06a88"/>'), 240, 210


# ── energy, transport, home ────────────────────────────────────────────────────
def oil_barrel(uid):
    return (f'<defs>{_lg(uid, "b", [(0, "#1d4f8c"), (.45, "#3b82d6"), (1, "#163c6c")], 1, 0)}</defs>{_shadow(80, 222, 74)}'
            f'<rect x="14" y="20" width="132" height="196" rx="14" fill="url(#{uid}b)"/>'
            f'<ellipse cx="80" cy="20" rx="66" ry="14" fill="#5a9be6" stroke="#163c6c" stroke-width="3"/>'
            f'<circle cx="112" cy="18" r="7" fill="#163c6c"/>'
            + "".join(f'<rect x="12" y="{y}" width="136" height="9" rx="4" fill="#123257" opacity=".9"/>' for y in (70, 150))
            + f'<path d="M80 96 c-14 18 -18 26 -18 34 a18 18 0 0 0 36 0 c0 -8 -4 -16 -18 -34z" fill="#0b0d12" opacity=".85"/>'), 160, 232


def petrol_pump(uid):
    return (f'<defs>{_lg(uid, "p", [(0, "#ff5a4a"), (1, "#b81e1e")])}</defs>{_shadow(90, 236, 80)}'
            f'<rect x="24" y="20" width="110" height="210" rx="12" fill="url(#{uid}p)"/>'
            f'<rect x="38" y="38" width="82" height="58" rx="6" fill="#10141c"/>'
            f'<text x="79" y="76" font-family="Bebas" font-size="34" fill="#46e68c" text-anchor="middle">8.88</text>'
            f'<rect x="38" y="112" width="82" height="12" rx="6" fill="#7a1010"/>'
            f'<path d="M134 70 h22 a10 10 0 0 1 10 10 v96 a10 10 0 0 1 -20 0 v-30" stroke="#2a2e38" stroke-width="9" fill="none" stroke-linecap="round"/>'
            f'<rect x="138" y="132" width="18" height="34" rx="4" fill="#2a2e38"/><rect x="14" y="222" width="130" height="14" rx="6" fill="#3a3f4b"/>'), 180, 248


def car(uid, color="#3b82d6"):
    return (f'<defs>{_lg(uid, "c", [(0, "#9cc8ff"), (1, color)])}</defs>{_shadow(150, 140, 140)}'
            f'<path d="M20 104 q0 -24 24 -28 l40 -6 l34 -34 q10 -8 26 -8 h70 q18 0 28 12 l28 32 l30 6 q20 4 20 26 v20 q0 8 -8 8 h-284 q-8 0 -8 -8z" fill="url(#{uid}c)"/>'
            f'<path d="M98 72 l28 -28 q6 -6 16 -6 h36 v34z" fill="#cfe6ff" opacity=".9"/><path d="M186 38 h22 q12 0 20 10 l20 24 h-62z" fill="#cfe6ff" opacity=".9"/>'
            + "".join(f'<circle cx="{x}" cy="132" r="26" fill="#1b1e25"/><circle cx="{x}" cy="132" r="12" fill="#9aa2b0"/>' for x in (78, 230))
            + '<rect x="270" y="92" width="18" height="8" rx="3" fill="#ffd860"/>'), 300, 160


def plane(uid):
    return (f'<defs>{_lg(uid, "p", [(0, "#ffffff"), (1, "#aeb8c8")])}</defs>'
            f'<path d="M20 98 q0 -16 30 -16 h190 q40 0 56 16 q-16 16 -56 16 h-190 q-30 0 -30 -16z" fill="url(#{uid}p)"/>'
            f'<path d="M120 98 l70 -70 h26 l-40 70z" fill="#c8d0dc"/><path d="M120 98 l70 70 h26 l-40 -70z" fill="#aeb8c8"/>'
            f'<path d="M30 92 l-16 -40 h20 l26 40z" fill="#c8d0dc"/>'
            + "".join(f'<circle cx="{x}" cy="94" r="4" fill="#3b82d6"/>' for x in range(90, 240, 18))), 310, 190


def ship(uid):
    return (f'<defs>{_lg(uid, "h", [(0, "#c0392b"), (1, "#7a1f16")])}</defs>'
            f'<path d="M10 120 h300 l-30 52 h-240z" fill="url(#{uid}h)"/><rect x="10" y="114" width="300" height="10" fill="#1b1e25"/>'
            + "".join(f'<rect x="{x}" y="{y}" width="46" height="26" rx="2" fill="{c}" stroke="#10141c" stroke-width="2"/>'
                      for x, y, c in [(40, 88, "#2e86de"), (88, 88, "#f5a623"), (136, 88, "#46a35a"), (40, 62, "#f5a623"), (88, 62, "#c0392b"), (136, 62, "#2e86de"), (184, 88, "#7a3cc2")])
            + '<rect x="236" y="50" width="48" height="64" rx="4" fill="#e9edf2"/><rect x="244" y="60" width="32" height="10" fill="#2a3240"/>'
            '<rect x="256" y="26" width="12" height="26" fill="#3a3f4b"/>'
            '<path d="M0 182 q20 -8 40 0 t40 0 t40 0 t40 0 t40 0 t40 0 t40 0 t40 0" stroke="#3b82d6" stroke-width="5" fill="none" opacity=".7"/>'), 320, 190


def house(uid):
    return (f'<defs>{_lg(uid, "w", [(0, "#f4efe6"), (1, "#cfc6b4")])}{_lg(uid, "r", [(0, "#e2563f"), (1, "#a8321f")])}</defs>{_shadow(120, 226, 108)}'
            f'<rect x="34" y="104" width="172" height="118" fill="url(#{uid}w)"/>'
            f'<polygon points="120,22 226,108 14,108" fill="url(#{uid}r)"/><rect x="164" y="40" width="20" height="44" fill="#7a3a2a"/>'
            f'<rect x="100" y="150" width="40" height="72" rx="3" fill="#6b4226"/><circle cx="132" cy="188" r="3" fill="#ffd860"/>'
            f'<rect x="52" y="130" width="34" height="32" fill="#9cc8ff" stroke="#fff" stroke-width="4"/>'
            f'<rect x="154" y="130" width="34" height="32" fill="#9cc8ff" stroke="#fff" stroke-width="4"/>'), 240, 236


def shopping_trolley(uid):
    return (f'{_shadow(120, 204, 100)}'
            f'<path d="M14 30 h36 l30 120 h120" stroke="#c8d0dc" stroke-width="10" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
            f'<path d="M58 56 h164 l-22 74 h-124z" fill="#2e86de" opacity=".25" stroke="#c8d0dc" stroke-width="8" stroke-linejoin="round"/>'
            + "".join(f'<line x1="{x}" y1="60" x2="{x - 6}" y2="126" stroke="#c8d0dc" stroke-width="4"/>' for x in (106, 146, 186))
            + '<rect x="96" y="20" width="44" height="40" rx="4" fill="#f5a623"/><rect x="146" y="30" width="36" height="30" rx="4" fill="#46a35a"/>'
            + "".join(f'<circle cx="{x}" cy="184" r="15" fill="#1b1e25" stroke="#9aa2b0" stroke-width="5"/>' for x in (92, 186))), 240, 214


def factory(uid):
    return (f'<defs>{_lg(uid, "f", [(0, "#8a93a6"), (1, "#4a5160")])}</defs>{_shadow(140, 206, 130)}'
            f'<path d="M20 200 v-100 l60 -36 v36 l60 -36 v36 l60 -36 v136z" fill="url(#{uid}f)"/>'
            f'<rect x="210" y="40" width="34" height="160" fill="#5a6272"/><rect x="210" y="56" width="34" height="10" fill="#d23a40"/>'
            + "".join(f'<rect x="{x}" y="140" width="26" height="22" fill="#ffd860" opacity=".85"/>' for x in (40, 96, 152))
            + '<circle cx="232" cy="24" r="14" fill="#9aa2b0" opacity=".5"/><circle cx="250" cy="8" r="10" fill="#9aa2b0" opacity=".35"/>'), 280, 214


def battery(uid, level=.7):
    col = "#46e68c" if level > .5 else "#ffc83c" if level > .2 else "#ff4040"
    return (f'{_shadow(110, 132, 100)}<rect x="10" y="20" width="190" height="104" rx="16" fill="#1b1e25" stroke="#c8d0dc" stroke-width="8"/>'
            f'<rect x="204" y="50" width="16" height="44" rx="5" fill="#c8d0dc"/>'
            f'<rect x="24" y="34" width="{162 * level:.0f}" height="76" rx="8" fill="{col}"/>'
            f'<path d="M110 40 l-24 38 h20 l-6 30 l26 -40 h-20z" fill="#fff" opacity=".9"/>'), 230, 140


def phone(uid):
    return (f'{_shadow(70, 242, 60)}<rect x="10" y="4" width="120" height="236" rx="20" fill="#1b1e25" stroke="#5a6272" stroke-width="4"/>'
            f'<rect x="20" y="22" width="100" height="196" rx="8" fill="#2a3240"/><rect x="52" y="12" width="36" height="6" rx="3" fill="#5a6272"/>'
            + "".join(f'<rect x="30" y="{y}" width="{w}" height="12" rx="6" fill="#4a5568"/>' for y, w in ((40, 80), (62, 60), (84, 70)))
            + '<rect x="30" y="112" width="80" height="60" rx="6" fill="#3b82d6" opacity=".6"/>'), 140, 250


def document(uid, title=""):
    return (f'{_shadow(90, 236, 80)}<path d="M20 10 h110 l40 40 v176 h-150z" fill="#f4f6fa" stroke="#c8d0dc" stroke-width="3"/>'
            f'<path d="M130 10 v40 h40" fill="#dfe4ec" stroke="#c8d0dc" stroke-width="3"/>'
            + "".join(f'<rect x="40" y="{y}" width="{w}" height="9" rx="4" fill="#9aa2b0"/>' for y, w in ((80, 110), (104, 96), (128, 110), (152, 70)))
            + f'<text x="40" y="62" font-family="Mont" font-weight="900" font-size="22" fill="#2a3240">{title[:10]}</text>'
            + '<path d="M110 190 q14 -20 28 0 t28 0" stroke="#2e86de" stroke-width="4" fill="none"/>'), 180, 244


def calendar(uid, top="", big=""):
    return (f'{_shadow(90, 196, 80)}<rect x="10" y="20" width="160" height="170" rx="16" fill="#f4f6fa"/>'
            f'<path d="M10 36 a16 16 0 0 1 16 -16 h128 a16 16 0 0 1 16 16 v34 h-160z" fill="#d23a40"/>'
            f'<rect x="46" y="6" width="12" height="30" rx="6" fill="#3a3f4b"/><rect x="122" y="6" width="12" height="30" rx="6" fill="#3a3f4b"/>'
            f'<text x="90" y="60" font-family="Mont" font-weight="800" font-size="24" fill="#fff" text-anchor="middle">{top}</text>'
            f'<text x="90" y="158" font-family="Mont" font-weight="900" font-size="{60 if len(big) <= 3 else 46}" fill="#1b1e25" text-anchor="middle">{big}</text>'), 180, 200


def thermometer(uid, level=.75):
    return (f'<rect x="44" y="10" width="40" height="180" rx="20" fill="#f4f6fa" stroke="#c8d0dc" stroke-width="4"/>'
            f'<circle cx="64" cy="206" r="36" fill="#ff4040" stroke="#c8d0dc" stroke-width="4"/>'
            f'<rect x="54" y="{30 + 160 * (1 - level):.0f}" width="20" height="{180 - (30 + 160 * (1 - level)) + 10:.0f}" rx="10" fill="#ff4040"/>'
            + "".join(f'<line x1="88" y1="{y}" x2="104" y2="{y}" stroke="#c8d0dc" stroke-width="4"/>' for y in range(30, 180, 30))), 130, 250


def globe(uid):
    return (f'<defs>{_rg(uid, "g", [(0, "#6fb6ff"), (1, "#1b4f8c")])}</defs>'
            f'<circle cx="110" cy="110" r="100" fill="url(#{uid}g)"/>'
            f'<path d="M60 50 q30 -10 44 10 q-6 24 -30 22 q-10 16 -2 34 q-24 -10 -26 -34 q-8 -16 14 -32z M120 120 q30 -6 40 16 q-4 30 -26 40 q-16 -16 -14 -56z M140 40 q24 4 36 28 q-18 6 -30 -6z" fill="#46a35a" opacity=".9"/>'
            f'<ellipse cx="110" cy="110" rx="100" ry="36" fill="none" stroke="#fff" stroke-width="2" opacity=".25"/>'
            f'<ellipse cx="110" cy="110" rx="40" ry="100" fill="none" stroke="#fff" stroke-width="2" opacity=".25"/>'
            f'<path d="M50 60 a80 80 0 0 1 60 -36" stroke="#fff" stroke-width="6" fill="none" stroke-linecap="round" opacity=".35"/>'), 220, 220


def padlock(uid, open_=False):
    shackle = "M50 100 v-36 a40 40 0 0 1 80 0" + (" v-20" if open_ else " v36")
    return (f'<defs>{_lg(uid, "l", [(0, "#ffd860"), (1, "#c58a1a")])}</defs>{_shadow(90, 236, 76)}'
            f'<path d="{shackle}" stroke="#c8d0dc" stroke-width="18" fill="none" stroke-linecap="round"/>'
            f'<rect x="20" y="96" width="140" height="132" rx="18" fill="url(#{uid}l)"/>'
            f'<circle cx="90" cy="150" r="16" fill="#5a3a08"/><rect x="84" y="156" width="12" height="36" rx="6" fill="#5a3a08"/>'), 180, 244


def vault(uid):
    return (f'<defs>{_rg(uid, "v", [(0, "#c8d0dc"), (1, "#5a6272")], .4, .35, .8)}</defs>{_shadow(120, 236, 110)}'
            f'<rect x="10" y="10" width="220" height="220" rx="24" fill="#2a3240" stroke="#5a6272" stroke-width="6"/>'
            f'<circle cx="120" cy="120" r="86" fill="url(#{uid}v)" stroke="#3a3f4b" stroke-width="6"/>'
            f'<circle cx="120" cy="120" r="22" fill="#3a3f4b"/>'
            + "".join(f'<line x1="120" y1="120" x2="{120 + 64 * math.cos(a):.1f}" y2="{120 + 64 * math.sin(a):.1f}" stroke="#3a3f4b" stroke-width="12" stroke-linecap="round"/>'
                      for a in (0.5, 2.6, 4.7))), 240, 244


def bank(uid):
    return (f'<defs>{_lg(uid, "b", [(0, "#f4efe6"), (1, "#bdb5a2")])}</defs>{_shadow(140, 222, 130)}'
            f'<polygon points="140,10 270,70 10,70" fill="url(#{uid}b)"/><rect x="20" y="70" width="240" height="14" fill="#d8d0bc"/>'
            + "".join(f'<rect x="{x}" y="88" width="22" height="104" fill="url(#{uid}b)"/>' for x in (36, 86, 136, 186, 228))
            + '<rect x="14" y="192" width="252" height="16" fill="#d8d0bc"/><rect x="6" y="208" width="268" height="12" fill="#bdb5a2"/>'), 280, 230


def wheat(uid):
    return (''.join(f'<g transform="rotate({a} 80 200)"><line x1="80" y1="200" x2="80" y2="40" stroke="#d9a63a" stroke-width="5"/>'
                    + "".join(f'<ellipse cx="{80 + s * 12}" cy="{y}" rx="9" ry="18" fill="#f2c14e" transform="rotate({s * 30} {80 + s * 12} {y})"/>'
                              for y in range(50, 140, 22) for s in (-1, 1)) + '</g>' for a in (-14, 0, 14))), 160, 210


def chip(uid):
    return (f'{_shadow(100, 196, 90)}<rect x="40" y="40" width="120" height="120" rx="12" fill="#2a3240" stroke="#5a6272" stroke-width="4"/>'
            f'<rect x="66" y="66" width="68" height="68" rx="6" fill="#3b82d6" opacity=".7"/>'
            + "".join(f'<rect x="{x}" y="18" width="8" height="22" fill="#c8d0dc"/><rect x="{x}" y="160" width="8" height="22" fill="#c8d0dc"/>'
                      f'<rect x="18" y="{x}" width="22" height="8" fill="#c8d0dc"/><rect x="160" y="{x}" width="22" height="8" fill="#c8d0dc"/>'
                      for x in (60, 84, 108, 132))), 200, 204


def bitcoin(uid):
    return (f'<defs>{_rg(uid, "c", [(0, "#ffd08a"), (.6, "#f7931a"), (1, "#b8650a")])}</defs>{_shadow(60, 118, 50)}'
            f'<circle cx="60" cy="60" r="56" fill="url(#{uid}c)"/>'
            f'<text x="62" y="82" font-family="Mont" font-weight="900" font-size="64" fill="#fff" text-anchor="middle" transform="rotate(12 60 60)">₿</text>'), 120, 124


def arrow(uid, direction="right", color="#f5f5f5"):
    rot = {"right": 0, "down": 90, "left": 180, "up": -90}[direction]
    return (f'<g transform="rotate({rot} 60 60)"><path d="M10 50 h70 v-24 l34 34 l-34 34 v-24 h-70z" fill="{color}"/></g>'), 120, 120



def _figure(x, color, scale=1.0):
    """One simple person (head + shoulders), feet at y=200, centred on x."""
    s = scale
    return (f'<circle cx="{x:.0f}" cy="{200 - 122 * s:.0f}" r="{30 * s:.0f}" fill="{color}"/>'
            f'<path d="M{x - 52 * s:.0f} 200 v{-40 * s:.0f} a{52 * s:.0f} {52 * s:.0f} 0 0 1 {104 * s:.0f} 0 v{40 * s:.0f} z" fill="{color}"/>')


def people(uid, n=5, highlight=None):
    """A row of people (workers, prisoners, voters…); `highlight` = how many on the left are lit (red)."""
    n = max(1, min(9, int(n)))
    w = 120 * n + 20
    out = _shadow(w / 2, 206, w / 2)
    for i in range(n):
        lit = highlight is not None and i < int(highlight)
        col = "#ff5a4a" if lit else ("#e9edf3" if i % 2 == 0 else "#c9d1dc")
        out += _figure(70 + 120 * i, col, .92 if i % 2 else 1.0)
    return out, w, 214


def person(uid):
    return _figure(70, "#e9edf3") + _shadow(70, 206, 60), 140, 214


def briefcase(uid):
    """Jobs / work."""
    return (f'{_shadow(110, 196, 100)}<rect x="70" y="30" width="80" height="40" rx="12" fill="none" stroke="#5b3b22" stroke-width="12"/>'
            f'<rect x="10" y="60" width="200" height="130" rx="18" fill="#8a5a33"/>'
            f'<rect x="10" y="60" width="200" height="56" rx="18" fill="#a46c3e"/>'
            f'<rect x="96" y="104" width="28" height="26" rx="5" fill="#ffc83c"/>'), 220, 204


# ── cinema / entertainment (added 21 Dec 2026, Replicate t21l01) ─────────────
def ticket(uid, text="ADMIT ONE"):
    """A cinema ticket stub (box office, ticket sales)."""
    return (f'<defs>{_lg(uid, "t", [(0, "#ffd860"), (1, "#e09a1c")], 1, 1)}</defs>{_shadow(130, 172, 116)}'
            f'<g transform="rotate(-8 130 90)">'
            f'<path d="M14 24 h232 v52 a14 14 0 0 0 0 28 v52 h-232 v-52 a14 14 0 0 0 0 -28z" fill="url(#{uid}t)"/>'
            f'<line x1="186" y1="34" x2="186" y2="154" stroke="#8a5c0a" stroke-width="4" stroke-dasharray="8 8" opacity=".7"/>'
            f'<rect x="28" y="38" width="146" height="112" rx="8" fill="none" stroke="#8a5c0a" stroke-width="3" opacity=".55"/>'
            f'<text x="101" y="86" font-family="Mont" font-weight="900" font-size="22" fill="#5a3a08" text-anchor="middle">{text[:10]}</text>'
            f'<text x="101" y="122" font-family="Mont" font-weight="900" font-size="30" fill="#5a3a08" text-anchor="middle">★ ★ ★</text>'
            f'<text x="216" y="100" font-family="Mont" font-weight="900" font-size="20" fill="#5a3a08" text-anchor="middle" transform="rotate(-90 216 94)">No 0001</text>'
            f'<path d="M30 40 h120" stroke="#fff6c8" stroke-width="4" stroke-linecap="round" opacity=".6"/></g>'), 260, 186


def film_reel(uid):
    """A film reel (movies, cinema)."""
    holes = "".join(f'<circle cx="{110 + 52 * math.cos(a):.1f}" cy="{110 + 52 * math.sin(a):.1f}" r="22" fill="#1b1e25"/>'
                    for a in [i * math.pi / 3 + .3 for i in range(6)])
    return (f'<defs>{_rg(uid, "r", [(0, "#e8ecf2"), (1, "#7a8496")], .4, .35, .9)}</defs>{_shadow(130, 226, 110)}'
            f'<path d="M150 190 q60 20 100 -10 l12 30 q-60 30 -118 6z" fill="#2a3240" stroke="#5a6272" stroke-width="3"/>'
            + "".join(f'<rect x="{168 + 20 * i}" y="{196 - 2 * i}" width="9" height="7" fill="#c8d0dc" transform="rotate(-12 {172 + 20 * i} 200)"/>' for i in range(4))
            + f'<circle cx="110" cy="110" r="100" fill="url(#{uid}r)" stroke="#5a6272" stroke-width="5"/>'
            + holes + '<circle cx="110" cy="110" r="14" fill="#3a3f4b"/><circle cx="110" cy="110" r="5" fill="#c8d0dc"/>'
            + '<path d="M40 60 a84 84 0 0 1 56 -36" stroke="#fff" stroke-width="6" fill="none" stroke-linecap="round" opacity=".4"/>'), 270, 236


def popcorn(uid):
    """A striped popcorn box (cinema-goers)."""
    stripes = "".join(f'<polygon points="{40 + 30 * i},80 {70 + 30 * i},80 {66 + 26 * i},210 {44 + 26 * i},210" fill="{c}"/>'
                      for i, c in enumerate(["#d23a40", "#f4f6fa", "#d23a40", "#f4f6fa", "#d23a40"]))
    kernels = "".join(f'<circle cx="{x}" cy="{y}" r="{r}" fill="#fff6dc" stroke="#e8c870" stroke-width="2"/>'
                      for x, y, r in ((58, 70, 20), (90, 58, 22), (124, 60, 22), (158, 70, 20), (74, 44, 18), (110, 36, 20),
                                      (144, 44, 18), (186, 78, 14), (40, 80, 14)))
    return (f'{_shadow(108, 216, 80)}{kernels}<polygon points="34,80 196,80 176,212 54,212" fill="#f4f6fa"/>{stripes}'
            f'<rect x="30" y="76" width="170" height="14" rx="4" fill="#b02a30"/>'), 230, 224


# ── weather / events / landmarks (added 21 Dec 2026, Replicate 7127a9) ──────
def wind(uid):
    """Wind gusts: three curling streaks (storm, gale, gusts)."""
    streaks = ((20, 50, 170, "#e9edf3", 14), (40, 110, 210, "#9fd0ff", 16), (10, 170, 150, "#c9d1dc", 12))
    out = ""
    for x, y, L, c, sw in streaks:
        out += (f'<path d="M{x} {y} h{L} a26 26 0 1 0 -26 -26" stroke="{c}" stroke-width="{sw}" fill="none" '
                f'stroke-linecap="round"/>')
    out += "".join(f'<line x1="{x}" y1="{y}" x2="{x + 36}" y2="{y}" stroke="#9fd0ff" stroke-width="6" stroke-linecap="round" opacity=".5"/>'
                   for x, y in ((200, 160), (230, 74), (0, 132)))
    return out, 280, 200


def led_screen(uid, tilt=-9):
    """A big outdoor event screen on a metal truss, tipping over (event screen, stage)."""
    truss = "".join(f'<line x1="{x}" y1="40" x2="{x}" y2="236" stroke="#8a93a3" stroke-width="10"/>' for x in (40, 240))
    truss += "".join(f'<line x1="{a}" y1="{y}" x2="{b}" y2="{y + 30}" stroke="#6b7484" stroke-width="4"/>'
                     for y in range(150, 230, 30) for a, b in ((40, 54), (240, 226)))
    return (f'<defs>{_lg(uid, "s", [(0, "#4aa3ff"), (.55, "#6a4fd8"), (1, "#d23a8a")], 1, 1)}</defs>{_shadow(140, 242, 130)}'
            f'<g transform="rotate({tilt} 240 236)">{truss}'
            f'<rect x="14" y="10" width="252" height="150" rx="10" fill="#14171d" stroke="#5a6272" stroke-width="6"/>'
            f'<rect x="26" y="22" width="228" height="126" rx="4" fill="url(#{uid}s)"/>'
            f'<path d="M30 26 h120 l-60 118 h-60z" fill="#fff" opacity=".12"/>'
            + "".join(f'<circle cx="{60 + 40 * i}" cy="{70 + (i % 2) * 30}" r="5" fill="#fff6c8" opacity=".9"/>' for i in range(5))
            + '</g>'), 280, 250


def basilica(uid):
    """A basilica with tall spires (cathedral, church, Sagrada Família-style towers)."""
    stone = _lg(uid, "b", [(0, "#efe3c8"), (1, "#b7a27a")])
    spires = ""
    for x, top, w in ((40, 70, 34), (88, 30, 38), (140, 6, 44), (192, 30, 38), (240, 70, 34)):
        spires += (f'<path d="M{x - w / 2:.0f} 200 v{-(150 - top) * .55:.0f} q{w / 2:.0f} {-(150 - top) * .9:.0f} {w:.0f} 0 '
                   f'v{(150 - top) * .55:.0f}z" fill="url(#{uid}b)"/>'
                   f'<circle cx="{x}" cy="{top + 6}" r="7" fill="#ffd860"/>'
                   + "".join(f'<rect x="{x - 4}" y="{y}" width="8" height="12" rx="4" fill="#6b5a3e" opacity=".7"/>'
                             for y in range(int(top + 60), 190, 26)))
    return (f'<defs>{stone}</defs>{_shadow(140, 236, 136)}{spires}'
            f'<rect x="14" y="196" width="252" height="34" fill="#c9b48c"/>'
            f'<path d="M118 230 v-22 a22 22 0 0 1 44 0 v22z" fill="#5a4a30"/>'), 280, 240


OBJECTS = {"gold_bar": gold_bar, "gold_stack": gold_stack, "gold_row": gold_row, "coin": coin, "coins": coins,
           "banknotes": banknotes, "money_printer": money_printer, "piggy_bank": piggy_bank, "oil_barrel": oil_barrel,
           "petrol_pump": petrol_pump, "car": car, "plane": plane, "ship": ship, "house": house,
           "shopping_trolley": shopping_trolley, "factory": factory, "battery": battery, "phone": phone,
           "document": document, "calendar": calendar, "thermometer": thermometer, "globe": globe, "padlock": padlock,
           "vault": vault, "bank": bank, "wheat": wheat, "chip": chip, "bitcoin": bitcoin, "arrow": arrow,
           "people": people, "person": person, "briefcase": briefcase,
           "ticket": ticket, "film_reel": film_reel, "popcorn": popcorn,
           "wind": wind, "led_screen": led_screen, "basilica": basilica}
ALIASES = {"gold": "gold_stack", "gold_bars": "gold_stack", "bullion": "gold_stack", "money": "banknotes", "cash": "banknotes",
           "dollars": "banknotes", "notes": "banknotes", "printer": "money_printer", "oil": "oil_barrel", "barrel": "oil_barrel",
           "petrol": "petrol_pump", "fuel": "petrol_pump", "gas_station": "petrol_pump", "trolley": "shopping_trolley",
           "groceries": "shopping_trolley", "cart": "shopping_trolley", "home": "house", "housing": "house", "rent": "house",
           "airplane": "plane", "flight": "plane", "cargo": "ship", "shipping": "ship", "industry": "factory",
           "ev": "battery", "smartphone": "phone", "report": "document", "law": "document", "date": "calendar",
           "heat": "thermometer", "temperature": "thermometer", "world": "globe", "earth": "globe", "lock": "padlock",
           "safe": "vault", "central_bank": "bank", "grain": "wheat", "food": "wheat", "semiconductor": "chip",
           "crypto": "bitcoin", "btc": "bitcoin", "savings": "piggy_bank",
           "workers": "people", "crowd": "people", "prisoners": "people", "voters": "people", "population": "people",
           "citizens": "people", "jobs": "briefcase", "job": "briefcase", "work": "briefcase", "employment": "briefcase",
           "man": "person", "woman": "person", "worker": "person",
           "tickets": "ticket", "box_office": "ticket", "ticket_sales": "ticket", "admission": "ticket",
           "film": "film_reel", "movie": "film_reel", "movies": "film_reel", "cinema": "film_reel", "reel": "film_reel",
           "theater": "popcorn", "theatre": "popcorn", "moviegoers": "popcorn", "snacks": "popcorn",
           "gust": "wind", "gusts": "wind", "gale": "wind", "storm": "wind", "windstorm": "wind",
           "screen": "led_screen", "big_screen": "led_screen", "event_screen": "led_screen", "stage": "led_screen",
           "cathedral": "basilica", "church": "basilica", "sagrada_familia": "basilica", "temple": "basilica"}


def resolve(name):
    n = str(name or "").strip().lower().replace(" ", "_").replace("-", "_")
    n = ALIASES.get(n, n)
    return n if n in OBJECTS else None


def svg(name, w=200, uid="o", **kw):
    """<svg> of an object, w px wide; None if the object doesn't exist (then use icon.py)."""
    n = resolve(name)
    if not n:
        return None
    inner, vw, vh = OBJECTS[n](uid, **kw)
    h = w * vh / vw
    return (f'<svg viewBox="0 0 {vw:.0f} {vh:.0f}" width="{w:.0f}" height="{h:.0f}" style="overflow:visible;display:block">'
            f'{inner}</svg>'), h
