"""
record_style.py — 🎥 Record: the 10 designs (title, colours, logo, subtitles) and the pop-ups (emoji + photos).

    name = pick_design(uses)                       the least-used design so far (random among ties) → fair test
    plan = plan_popups(ask, json_from, script, lang, title)     6–8 keywords with an emoji, ≤ 3 with a photo query
    pops = schedule(plan, words, duration, work)   matched to the words as spoken; photos from Wikimedia (PD/CC0 only)
    track = pick_music(mood, uses)                 a music bed that fits the story's mood (least used first) → music_path()
    r    = render(src, out, words, title, region, logo, source, lang, design, pops, work, log, zoom, music)
Zoom ("pulse"): the camera picture eases in to 1.07× on each pop-up word and back out; the graphics stay still.
Music: 10 beds composed in code (Newsdesk/music, FluidR3_GM soundfont, MIT) in record_music/, mixed ~22 dB under the
voice and dipping a little more while Fer talks.

Everything is drawn in Python (Pillow) and piped to ffmpeg as frames over the take, so pop-ups can animate.
Safe area (1080×1920), clear of what the apps draw on top: top bar 0–230, caption/name/music 1440+, the right rail
(like / comment / share) x > 950 from y 880. Pop-ups sit beside the head: left x 40–300, right x 790–1045 (y ≤ 880).
Fonts: Google Fonts (SIL OFL). Emoji: Noto Color Emoji (Apache 2.0 / OFL). Photos: Wikimedia Commons, public domain or
CC0 only, the credit kept in the post's metrics record.
Public-log rule: nothing here prints what was said; ffmpeg's output goes only to the caller's log file.
"""
import json
import math
import os
import random
import re
import subprocess
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from functools import lru_cache

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, features

import record_video as RV

W, H, FPS = 1080, 1920, 30
SAFE_TOP, SAFE_BOTTOM = 230, 1440
CACHE = os.path.expanduser(os.environ.get("RECORD_ASSETS") or "~/.cache/newsdesk-record")
GF = "https://raw.githubusercontent.com/google/fonts/main/ofl/"
FONT_URLS = {"anton": GF + "anton/Anton-Regular.ttf", "bebas": GF + "bebasneue/BebasNeue-Regular.ttf",
             "poppinsX": GF + "poppins/Poppins-ExtraBold.ttf", "poppinsB": GF + "poppins/Poppins-Black.ttf",
             "poppinsS": GF + "poppins/Poppins-SemiBold.ttf", "archivo": GF + "archivoblack/ArchivoBlack-Regular.ttf",
             "mont": GF + "montserrat/Montserrat%5Bwght%5D.ttf"}
EMOJI_URLS = ["https://raw.githubusercontent.com/googlefonts/noto-emoji/main/2D/fonts/NotoColorEmoji.ttf",
              "https://raw.githubusercontent.com/googlefonts/noto-emoji/main/fonts/NotoColorEmoji.ttf"]
LOCAL_EMOJI = "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf"
FALLBACK = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]
SERIF = ["/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"]
UA = {"User-Agent": "NewsdeskRecord/1.0 (video captions; public-domain image search)"}
LAYOUT = ImageFont.Layout.RAQM if features.check("raqm") else ImageFont.Layout.BASIC
YELLOW, RED, BLACK, WHITE = (255, 214, 0), (214, 22, 40), (12, 12, 16), (255, 255, 255)
REGION = {"europe": ("EUROPA", "EUROPE", (30, 70, 200), (255, 204, 0), "🇪🇺"),
          "australia": ("AUSTRALIA", "AUSTRALIA", (0, 132, 61), (255, 205, 0), "🇦🇺"),
          "world": ("MUNDO", "WORLD", (214, 22, 40), (255, 255, 255), "🌍")}
MONTHS = {"es": ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"],
          "en": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]}


# ── assets (downloaded once, then cached by the workflow) ────────────────────
def _get(url, path, timeout=60):
    if os.path.exists(path) and os.path.getsize(path) > 10000:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        data = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()
        if len(data) > 10000:
            with open(path + ".part", "wb") as f:
                f.write(data)
            os.replace(path + ".part", path)
            return path
    except Exception:
        pass
    return None


def ensure_assets():
    """Downloads the fonts and the emoji font if missing. Returns what is missing (empty = all there)."""
    miss = [k for k, u in FONT_URLS.items() if not _get(u, os.path.join(CACHE, "fonts", k + ".ttf"))]
    if not emoji_path():
        miss.append("emoji")
    return miss


def emoji_path():
    if os.path.exists(LOCAL_EMOJI):
        return LOCAL_EMOJI
    for u in EMOJI_URLS:
        p = _get(u, os.path.join(CACHE, "NotoColorEmoji.ttf"), timeout=120)
        if p:
            return p
    return None


@lru_cache(None)
def F(name, size, weight=None):
    p = os.path.join(CACHE, "fonts", name + ".ttf") if name != "serif" else None
    for path in ([p] if p else []) + (SERIF if name == "serif" else []) + FALLBACK:
        if path and os.path.exists(path):
            try:
                f = ImageFont.truetype(path, size, layout_engine=LAYOUT)
                if weight and path == p:
                    try:
                        f.set_variation_by_name(weight)
                    except Exception:
                        pass
                return f
            except OSError:
                continue
    return ImageFont.load_default(size)


@lru_cache(None)
def emoji(ch, size):
    """The emoji as an image (None if it can't be drawn)."""
    p = emoji_path()
    if not p:
        return None
    try:
        f = ImageFont.truetype(p, 109, layout_engine=LAYOUT)
        im = Image.new("RGBA", (180, 180))
        ImageDraw.Draw(im).text((10, 10), ch, font=f, embedded_color=True)
        bb = im.getbbox()
        if not bb or bb[2] - bb[0] < 40:
            return None
        im = im.crop(bb)
        s = size / max(im.size)
        return im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    except Exception:
        return None


# ── drawing helpers ──────────────────────────────────────────────────────────
def tw(font, t):
    return font.getlength(t)


def wrap(text, font, max_w):
    lines, cur = [], ""
    for w in text.split():
        nxt = (cur + " " + w).strip()
        if cur and tw(font, nxt) > max_w:
            lines.append(cur)
            cur = w
        else:
            cur = nxt
    return lines + ([cur] if cur else [])


def fit(text, fname, max_w, max_lines, start, stop=40, weight=None, balance=True):
    for s in range(start, stop - 1, -2):
        f = F(fname, s, weight)
        ls = wrap(text, f, max_w)
        if len(ls) <= max_lines:
            if balance and len(ls) == 2:
                ws, best = text.split(), None
                for i in range(1, len(ws)):
                    a, b = " ".join(ws[:i]), " ".join(ws[i:])
                    m = max(tw(f, a), tw(f, b))
                    if m <= max_w and (best is None or m < best[0]):
                        best = (m, [a, b])
                ls = best[1] if best else ls
            return f, ls
    f = F(fname, stop, weight)
    return f, wrap(text, f, max_w)[:max_lines]


def shadow(layer, img, xy, blur=14, offset=(0, 8), alpha=150):
    a = img.split()[-1].point(lambda v: v * alpha // 255)
    sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
    sh.putalpha(a)
    pad = blur * 3
    big = Image.new("RGBA", (img.width + 2 * pad, img.height + 2 * pad))
    big.paste(sh, (pad, pad))
    layer.alpha_composite(big.filter(ImageFilter.GaussianBlur(blur)), (xy[0] - pad + offset[0], xy[1] - pad + offset[1]))


def circle_logo(png, size, ring=6, ring_col=WHITE):
    out = Image.new("RGBA", (size + 2 * ring, size + 2 * ring))
    if ring:
        ImageDraw.Draw(out).ellipse((0, 0, size + 2 * ring - 1, size + 2 * ring - 1), fill=ring_col)
    if png and os.path.exists(png):
        lg = Image.open(png).convert("RGBA").resize((size, size), Image.LANCZOS)
        m = Image.new("L", (size * 4, size * 4))
        ImageDraw.Draw(m).ellipse((0, 0, size * 4 - 1, size * 4 - 1), fill=255)
        lg.putalpha(ImageChops.multiply(lg.split()[-1], m.resize((size, size), Image.LANCZOS)))
        out.alpha_composite(lg, (ring, ring))
    return out


def text_glow(layer, xy, text, font, fill, glow, radius=12, anchor="la", strength=2):
    g = Image.new("RGBA", layer.size)
    ImageDraw.Draw(g).text(xy, text, font=font, fill=glow, anchor=anchor)
    g = g.filter(ImageFilter.GaussianBlur(radius))
    for _ in range(strength):
        layer.alpha_composite(g)
    ImageDraw.Draw(layer).text(xy, text, font=font, fill=fill, anchor=anchor)


def soft_text(layer, xy, text, font, fill, anchor="la", blur=10, alpha=170, stroke=0, stroke_fill=None):
    s = Image.new("RGBA", layer.size)
    ImageDraw.Draw(s).text((xy[0], xy[1] + 6), text, font=font, fill=(0, 0, 0, alpha), anchor=anchor,
                           stroke_width=stroke, stroke_fill=(0, 0, 0, alpha))
    layer.alpha_composite(s.filter(ImageFilter.GaussianBlur(blur)))
    ImageDraw.Draw(layer).text(xy, text, font=font, fill=fill, anchor=anchor, stroke_width=stroke, stroke_fill=stroke_fill)


def rotated(img, deg):
    return img.rotate(deg, resample=Image.BICUBIC, expand=True)


def key_words(title):
    return {w.lower() for w in title.split() if re.search(r"\d", w) or w.lower().strip("¿?¡!.,\"'") in
            {"récord", "record", "histórico", "histórica", "historic", "crisis", "masivo", "masiva", "huge", "massive"}}


def sub_words(group, lang):
    out, prev = [], False
    for w in group:
        t = RV.group_digits(RV.display(w["w"]), lang)
        k = RV.is_key(w["w"], prev)
        prev = k
        out.append((t, k))
    return out


def line_layout(items, font, max_w, space):
    lines, cur, cw = [], [], 0
    for i, (t, _) in enumerate(items):
        w = tw(font, t)
        if cur and cw + space + w > max_w:
            lines.append(cur)
            cur, cw = [], 0
        cw += (space if cur else 0) + w
        cur.append(i)
    return lines + ([cur] if cur else [])


def draw_subs(layer, items, active, font, cy, style, max_w=820):
    if style.get("upper"):
        items = [(t.upper(), k) for t, k in items]
    space = tw(font, " ") * 1.05
    lines = line_layout(items, font, max_w, space)
    asc, desc = font.getmetrics()
    lh = int((asc + desc) * 0.98)
    top = cy - lh * len(lines) // 2
    d = ImageDraw.Draw(layer)
    if style.get("pill"):
        wmax = max(sum(tw(font, items[i][0]) for i in ln) + space * (len(ln) - 1) for ln in lines)
        d.rounded_rectangle((W / 2 - wmax / 2 - 28, top - 12, W / 2 + wmax / 2 + 28, top + lh * len(lines) + 8),
                            radius=26, fill=style["pill"])
    for li, ln in enumerate(lines):
        widths = [tw(font, items[i][0]) for i in ln]
        x = W / 2 - (sum(widths) + space * (len(ln) - 1)) / 2
        y = top + li * lh
        for i, wdt in zip(ln, widths):
            t, k = items[i]
            act = i == active
            fill = style.get("key", style["fill"]) if k else style["fill"]
            if act and style.get("act_box"):
                pad = 14
                box = Image.new("RGBA", (int(wdt + 2 * pad), int(lh * 0.98)))
                ImageDraw.Draw(box).rounded_rectangle((0, 0, box.width - 1, box.height - 1), radius=16, fill=style["act_box"])
                if style.get("act_rot"):
                    box = rotated(box, style["act_rot"])
                layer.alpha_composite(box, (int(x - pad - (box.width - wdt - 2 * pad) / 2),
                                            int(y + lh * 0.03 - (box.height - lh * 0.98) / 2)))
            if act:
                fill = style.get("act_fill", fill)
            if style.get("glow") and (act or k):
                text_glow(layer, (x, y), t, font, fill, style["glow"], radius=14)
            elif style.get("soft"):
                soft_text(layer, (x, y), t, font, fill)
            else:
                d.text((x, y), t, font=font, fill=fill, stroke_width=0 if (act and style.get("act_box")) else style.get("stroke", 0),
                       stroke_fill=style.get("stroke_fill"))
            if act and style.get("underline"):
                d.rounded_rectangle((x, y + lh * 0.86, x + wdt, y + lh * 0.86 + 10), radius=5, fill=style["underline"])
            x += wdt + space
    return top + lh * len(lines)


# ── the 10 designs ───────────────────────────────────────────────────────────
class Design:
    name = ""
    pop = "bubble"                                   # how this design's emoji pop-ups look: bubble | burst
    sub_cy = 1270

    def __init__(self, title, region, logo, source, lang, frame=None, date=""):
        self.title, self.region, self.logo, self.source, self.lang, self.frame = title, region, logo, source, lang, frame
        self.date = date
        self.rname, rname_en, self.rcol, self.racc, self.rflag = REGION.get(region, REGION["world"])
        if lang != "es":
            self.rname = rname_en
        self.src_word = RV.SOURCE_WORD.get(lang, "Source")
        self.keys = key_words(title)

    def sub_font(self):
        return F("poppinsX", 80)

    sub_style = dict(fill=WHITE, key=YELLOW, act_fill=YELLOW, stroke=8, stroke_fill=BLACK)

    def static(self):
        layer = Image.new("RGBA", (W, H))
        self.draw_static(layer)
        return layer

    def subs(self, items, active):
        layer = Image.new("RGBA", (W, H))
        bottom = draw_subs(layer, items, active, self.sub_font(), self.sub_cy, self.sub_style)
        if self.source:
            self.draw_source(layer, bottom)
        return layer

    def draw_source(self, layer, bottom):
        soft_text(layer, (W / 2, max(bottom + 30, 1380)), f"{self.src_word}: {self.source}", F("poppinsS", 34), WHITE,
                  anchor="mt", blur=6, alpha=200)

    def coloured(self, d, x, y, line, font, base, key, upper=False):
        sp = tw(font, " ")
        for w in line.split():
            t = w.upper() if upper else w
            d.text((x, y), t, font=font, fill=key if w.lower() in self.keys else base)
            x += tw(font, t) + sp


class BreakingBold(Design):
    name = "01_breaking_bold"
    sub_style = dict(fill=WHITE, key=YELLOW, act_fill=YELLOW, stroke=9, stroke_fill=BLACK, upper=True)

    def sub_font(self):
        return F("anton", 104)

    def draw_static(self, L):
        d = ImageDraw.Draw(L)
        kf = F("anton", 46)
        d.rounded_rectangle((56, 240, 56 + tw(kf, self.rname) + 84, 306), radius=12, fill=RED)
        d.ellipse((76, 261, 100, 285), fill=WHITE)
        d.text((116, 243), self.rname, font=kf, fill=WHITE)
        L.alpha_composite(circle_logo(self.logo, 112, 6, YELLOW), (900, 236))
        f, lines = fit(self.title.upper(), "anton", 900, 2, 118, 70)
        y, lh = 322, int(f.size * 1.08)
        for ln in lines:
            d.rectangle((56, y, 56 + tw(f, ln) + 44, y + lh - 6), fill=(12, 12, 16, 235))
            d.rectangle((56, y, 68, y + lh - 6), fill=YELLOW)
            self.coloured(d, 86, y - f.size * 0.06, ln, f, WHITE, YELLOW, upper=True)
            y += lh

    def draw_source(self, layer, bottom):
        f, t = F("anton", 38), f"{self.src_word.upper()}: {self.source.upper()}"
        d, y = ImageDraw.Draw(layer), max(bottom + 24, 1372)
        d.rounded_rectangle((W / 2 - tw(f, t) / 2 - 20, y, W / 2 + tw(f, t) / 2 + 20, y + 56), radius=10, fill=(0, 0, 0, 170))
        d.text((W / 2, y + 6), t, font=f, fill=WHITE, anchor="mt")


class Highlighter(Design):
    name = "02_highlighter"
    pop = "burst"
    sub_style = dict(fill=WHITE, key=YELLOW, act_fill=WHITE, act_box=RED, stroke=7, stroke_fill=BLACK)

    def sub_font(self):
        return F("poppinsX", 82)

    def draw_static(self, L):
        d = ImageDraw.Draw(L)
        L.alpha_composite(circle_logo(self.logo, 96, 5), (62, 238))
        kf, fl, x0 = F("poppinsX", 40), emoji(self.rflag, 44), 186
        d.rounded_rectangle((x0, 258, x0 + tw(kf, self.rname) + (104 if fl else 44), 324), radius=33, fill=self.rcol)
        if fl:
            L.alpha_composite(fl, (x0 + 22, 291 - fl.height // 2))
        d.text((x0 + (80 if fl else 22), 291), self.rname, font=kf, fill=WHITE, anchor="lm")
        f, lines = fit(self.title, "poppinsX", 880, 3, 84, 56)
        y, lh = 360, int(f.size * 1.32)
        for ln in lines:
            box = Image.new("RGBA", (int(tw(f, ln) + 52), lh - 8))
            ImageDraw.Draw(box).rounded_rectangle((0, 0, box.width - 1, box.height - 1), radius=18, fill=YELLOW)
            shadow(L, box, (int(W / 2 - box.width / 2), y), blur=10, offset=(0, 6), alpha=110)
            L.alpha_composite(box, (int(W / 2 - box.width / 2), y))
            d.text((W / 2, y + (lh - 8) / 2 + 2), ln, font=f, fill=BLACK, anchor="mm")
            y += lh - 14


class GlassCard(Design):
    name = "03_glass_card"
    pop = "burst"
    sub_style = dict(fill=WHITE, key=(255, 204, 0), act_fill=WHITE, underline=(255, 204, 0), soft=True)

    def sub_font(self):
        return F("mont", 80, "ExtraBold")

    def draw_static(self, L):
        x0, y0, x1 = 48, 236, 1032
        f, lines = fit(self.title, "mont", 740, 3, 70, 48, "Black")
        lh = int(f.size * 1.12)
        y1 = max(y0 + 120 + lh * len(lines), y0 + 250)
        if self.frame is not None:
            crop = self.frame.convert("RGB").crop((x0, y0, x1, y1)).filter(ImageFilter.GaussianBlur(26))
            crop = Image.blend(crop, Image.new("RGB", crop.size, (10, 14, 30)), 0.45).convert("RGBA")
        else:
            crop = Image.new("RGBA", (x1 - x0, y1 - y0), (10, 14, 30, 210))
        m = Image.new("L", crop.size)
        ImageDraw.Draw(m).rounded_rectangle((0, 0, crop.width - 1, crop.height - 1), radius=34, fill=255)
        crop.putalpha(m)
        shadow(L, crop, (x0, y0), blur=18, offset=(0, 10), alpha=120)
        L.alpha_composite(crop, (x0, y0))
        d = ImageDraw.Draw(L)
        d.rounded_rectangle((x0, y0, x1 - 1, y1 - 1), radius=34, outline=(255, 255, 255, 90), width=2)
        d.rounded_rectangle((x0 + 18, y0 + 26, x0 + 30, y1 - 26), radius=6, fill=self.racc)
        L.alpha_composite(circle_logo(self.logo, 118, 4, (255, 255, 255, 200)), (x0 + 50, y0 + 28))
        d.text((x0 + 200, y0 + 40), f"{self.rname}  ·  {self.date}".upper(), font=F("mont", 34, "Bold"), fill=self.racc)
        y = y0 + 92
        for ln in lines:
            d.text((x0 + 200, y), ln, font=f, fill=WHITE)
            y += lh


class GradientPop(Design):
    name = "04_gradient_pop"
    sub_style = dict(fill=(255, 230, 0), key=WHITE, act_fill=WHITE, stroke=9, stroke_fill=BLACK)

    def sub_font(self):
        return F("poppinsB", 92)

    def draw_static(self, L):
        x0, y0, x1 = 60, 252, 1020
        f, lines = fit(self.title, "poppinsB", 840, 2, 82, 54)
        lh = int(f.size * 1.18)
        y1 = y0 + 96 + lh * len(lines)
        g = Image.new("RGBA", (x1 - x0, y1 - y0))
        gd = ImageDraw.Draw(g)
        a, b = (123, 47, 247), (241, 7, 163)
        for x in range(g.width):
            t = x / g.width
            gd.line([(x, 0), (x, g.height)], fill=tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3)))
        m = Image.new("L", g.size)
        ImageDraw.Draw(m).rounded_rectangle((0, 0, g.width - 1, g.height - 1), radius=40, fill=255)
        g.putalpha(m)
        shadow(L, g, (x0, y0), blur=20, offset=(0, 12), alpha=140)
        L.alpha_composite(g, (x0, y0))
        d = ImageDraw.Draw(L)
        kf, k = F("poppinsX", 32), f"{self.rname}  ·  {self.date}".upper()
        d.rounded_rectangle((x0 + 40, y0 + 26, x0 + 40 + tw(kf, k) + 36, y0 + 74), radius=24, outline=WHITE, width=3)
        d.text((x0 + 58, y0 + 50), k, font=kf, fill=WHITE, anchor="lm")
        y = y0 + 86
        for ln in lines:
            soft_text(L, (x0 + 40, y), ln, f, WHITE, blur=8, alpha=120)
            y += lh
        lg = circle_logo(self.logo, 136, 7)
        shadow(L, lg, (x0 - 14, y1 - 64), blur=10, alpha=140)
        L.alpha_composite(lg, (x0 - 14, y1 - 64))


class Newspaper(Design):
    name = "05_newspaper"
    sub_style = dict(fill=BLACK, key=RED, act_fill=RED, pill=(255, 255, 255, 235))
    MAST = {"europe": ("EUROPA HOY", "EUROPE TODAY"), "australia": ("AUSTRALIA HOY", "AUSTRALIA TODAY"),
            "world": ("EL MUNDO HOY", "WORLD TODAY")}

    def sub_font(self):
        return F("poppinsX", 70)

    def draw_static(self, L):
        cw = 930
        f, lines = fit(self.title, "serif", 830, 3, 70, 46)
        lh = int(f.size * 1.18)
        ch = 150 + lh * len(lines) + 70
        card = Image.new("RGBA", (cw, ch))
        d = ImageDraw.Draw(card)
        d.rectangle((0, 0, cw - 1, ch - 1), fill=(250, 247, 238))
        mast = self.MAST.get(self.region, self.MAST["world"])[0 if self.lang == "es" else 1]
        d.text((cw / 2, 40), mast, font=F("serif", 46), fill=BLACK, anchor="mt")
        d.line((40, 104, cw - 40, 104), fill=BLACK, width=4)
        d.line((40, 112, cw - 40, 112), fill=BLACK, width=1)
        sf = F("poppinsS", 24)
        d.text((44, 120), self.date.upper(), font=sf, fill=(90, 90, 90))
        if self.source:
            d.text((cw - 44, 120), f"{self.src_word}: {self.source}", font=sf, fill=(90, 90, 90), anchor="ra")
        y = 162
        for ln in lines:
            d.text((cw / 2, y), ln, font=f, fill=BLACK, anchor="mt")
            y += lh
        d.rectangle((cw / 2 - 60, y + 14, cw / 2 + 60, y + 22), fill=RED)
        card = rotated(card, 1.6)
        shadow(L, card, (75, 228), blur=16, offset=(0, 12), alpha=150)
        L.alpha_composite(card, (75, 228))
        L.alpha_composite(circle_logo(self.logo, 120, 6), (34, 236))

    def draw_source(self, layer, bottom):
        pass                                            # printed in the newspaper card


class NeonNight(Design):
    name = "06_neon_night"
    pop = "burst"
    sub_style = dict(fill=WHITE, key=(0, 240, 255), act_fill=(0, 240, 255), glow=(0, 200, 255, 255), upper=True)

    def sub_font(self):
        return F("bebas", 120)

    def draw_static(self, L):
        f, lines = fit(self.title.upper(), "bebas", 820, 2, 130, 80)
        lh = int(f.size * 0.98)
        y1 = 330 + lh * len(lines) + 30
        band = Image.new("RGBA", (W, y1 - 236))
        bd = ImageDraw.Draw(band)
        for y in range(band.height):
            bd.line([(0, y), (W, y)], fill=(8, 6, 28, int(200 * (1 - 0.25 * y / band.height))))
        L.alpha_composite(band, (0, 236))
        glow = Image.new("RGBA", (W, H))
        ImageDraw.Draw(glow).rectangle((0, y1 - 4, W, y1 + 2), fill=(255, 40, 200, 255))
        L.alpha_composite(glow.filter(ImageFilter.GaussianBlur(8)))
        L.alpha_composite(glow)
        text_glow(L, (60, 254), f"// {self.rname}", F("bebas", 62), (255, 90, 220), (255, 40, 200, 255), radius=10)
        y = 322
        for ln in lines:
            text_glow(L, (60, y), ln, f, WHITE, (0, 200, 255, 230), radius=16)
            y += lh
        lg = circle_logo(self.logo, 118, 5, (0, 230, 255))
        g = Image.new("RGBA", (lg.width + 60, lg.height + 60))
        ImageDraw.Draw(g).ellipse((22, 22, g.width - 22, g.height - 22), fill=(0, 200, 255, 255))
        L.alpha_composite(g.filter(ImageFilter.GaussianBlur(12)), (870, 218))
        L.alpha_composite(lg, (900, 248))

    def draw_source(self, layer, bottom):
        text_glow(layer, (W / 2, max(bottom + 20, 1370)), f"{self.src_word}: {self.source}".upper(), F("bebas", 50), WHITE,
                  (255, 40, 200, 255), radius=8, anchor="mt", strength=1)


class TwoTone(Design):
    name = "07_two_tone_blocks"
    sub_style = dict(fill=WHITE, key=YELLOW, act_fill=(70, 255, 120), stroke=8, stroke_fill=BLACK)
    sub_cy = 1240

    def sub_font(self):
        return F("archivo", 80)

    def draw_static(self, L):
        d = ImageDraw.Draw(L)
        kf = F("archivo", 36)
        d.rectangle((60, 246, 60 + tw(kf, self.rname) + 40, 300), fill=self.rcol)
        d.text((80, 273), self.rname, font=kf, fill=WHITE, anchor="lm")
        f, lines = fit(self.title, "archivo", 900, 3, 76, 50)
        y, lh = 300, int(f.size * 1.36)
        for ln in lines:
            d.rounded_rectangle((60, y, 60 + tw(f, ln) + 44, y + lh - 10), radius=14 if y > 300 else 0, fill=(10, 10, 14, 225))
            self.coloured(d, 82, y + (lh - 10 - f.size * 1.2) / 2, ln, f, WHITE, YELLOW)
            y += lh - 6

    def subs(self, items, active):
        layer = super().subs(items, active)
        if not self.source:                              # the logo still goes next to where the source would be
            layer.alpha_composite(circle_logo(self.logo, 100, 5), (60, 1330))
        return layer

    def draw_source(self, layer, bottom):
        y = max(bottom + 26, 1330)
        layer.alpha_composite(circle_logo(self.logo, 100, 5), (60, y))
        f, d, t = F("archivo", 32), ImageDraw.Draw(layer), f"{self.src_word}: {self.source}"
        d.rounded_rectangle((186, y + 30, 186 + tw(f, t) + 36, y + 82), radius=12, fill=(10, 10, 14, 200))
        d.text((204, y + 56), t, font=f, fill=WHITE, anchor="lm")


class TvTicker(Design):
    name = "08_tv_ticker"
    sub_style = dict(fill=(25, 25, 25), key=RED, act_fill=BLACK, pill=(255, 214, 0, 245))

    def sub_font(self):
        return F("poppinsX", 70)

    def draw_static(self, L):
        d = ImageDraw.Draw(L)
        f, lines = fit(self.title, "poppinsX", 780, 2, 64, 44)
        lh = int(f.size * 1.2)
        bh = max(150, 40 + lh * len(lines))
        d.rectangle((0, 240, W, 240 + bh), fill=RED)
        d.rectangle((0, 240 + bh, W, 240 + bh + 62), fill=WHITE)
        y = 240 + (bh - lh * len(lines)) / 2
        for ln in lines:
            d.text((236, y), ln, font=f, fill=WHITE)
            y += lh
        live = "EN DIRECTO" if self.lang == "es" else "LIVE"
        parts = [self.rname, self.date.upper()] + ([f"{self.src_word.upper()}: {self.source.upper()}"] if self.source else [])
        for sz in range(30, 17, -1):
            sf = F("poppinsX", sz)
            if 270 + tw(sf, live) + sum(tw(sf, p) + 44 for p in parts) + 22 < W - 24:
                break
        y2 = 240 + bh + 31
        d.ellipse((236, y2 - 11, 258, y2 + 11), fill=RED)
        x = 270
        d.text((x, y2), live, font=sf, fill=RED, anchor="lm")
        x += tw(sf, live) + 22
        for part in parts:
            d.text((x, y2), "|", font=sf, fill=(170, 170, 170), anchor="lm")
            x += 22
            d.text((x, y2), part, font=sf, fill=(30, 30, 30), anchor="lm")
            x += tw(sf, part) + 22
        b = Image.new("RGBA", (190, 190), WHITE)
        if self.logo and os.path.exists(self.logo):
            b.alpha_composite(Image.open(self.logo).convert("RGBA").resize((170, 170), Image.LANCZOS), (10, 10))
        shadow(L, b, (30, 236), blur=10, alpha=140)
        L.alpha_composite(b, (30, 236))

    def draw_source(self, layer, bottom):
        pass                                            # in the ticker strip


class Sticker(Design):
    name = "09_sticker"
    pop = "burst"
    sub_style = dict(fill=WHITE, key=YELLOW, act_fill=BLACK, act_box=YELLOW, act_rot=-3, stroke=8, stroke_fill=BLACK)

    def sub_font(self):
        return F("archivo", 84)

    def draw_static(self, L):
        f, lines = fit(self.title, "archivo", 820, 3, 74, 50)
        lh = int(f.size * 1.25)
        sw, sh = int(max(tw(f, ln) for ln in lines) + 90), int(lh * len(lines) + 60)
        st = Image.new("RGBA", (sw + 24, sh + 24))
        d = ImageDraw.Draw(st)
        d.rounded_rectangle((12, 12, sw + 11, sh + 11), radius=30, fill=WHITE, outline=BLACK, width=8)
        y = 42
        for ln in lines:
            sp, x = tw(f, " "), (sw + 24 - tw(f, ln)) / 2
            for w in ln.split():
                d.text((x, y), w, font=f, fill=RED if w.lower() in self.keys else BLACK)
                x += tw(f, w) + sp
            y += lh
        st = rotated(st, 3)
        shadow(L, st, (int(W / 2 - st.width / 2), 300), blur=14, offset=(8, 14), alpha=150)
        L.alpha_composite(st, (int(W / 2 - st.width / 2), 300))
        kf, e = F("archivo", 40), emoji("🚨", 50)
        tag = Image.new("RGBA", (int(tw(kf, self.rname) + (120 if e else 60)), 84))
        td = ImageDraw.Draw(tag)
        td.rounded_rectangle((0, 0, tag.width - 1, 83), radius=20, fill=RED, outline=BLACK, width=6)
        if e:
            tag.alpha_composite(e, (18, 42 - e.height // 2))
        td.text((80 if e else 30, 42), self.rname, font=kf, fill=WHITE, anchor="lm")
        L.alpha_composite(rotated(tag, -5), (70, 238))
        lg = rotated(circle_logo(self.logo, 122, 9), 8)
        shadow(L, lg, (885, 232), blur=8, offset=(4, 8), alpha=150)
        L.alpha_composite(lg, (885, 232))


class CleanMinimal(Design):
    name = "10_clean_minimal"
    pop = "burst"
    sub_style = dict(fill=WHITE, key=YELLOW, act_fill=YELLOW, pill=(0, 0, 0, 140))

    def sub_font(self):
        return F("mont", 66, "Bold")

    def draw_static(self, L):
        d = ImageDraw.Draw(L)
        d.rectangle((62, 262, 122, 268), fill=YELLOW)
        d.text((138, 265), "  ".join(f"{self.rname} · {self.date}".upper()).replace("   ", "  "),
               font=F("mont", 32, "Bold"), fill=YELLOW, anchor="lm")
        f, lines = fit(self.title, "mont", 900, 2, 92, 60, "ExtraBold")
        y, lh = 300, int(f.size * 1.1)
        for ln in lines:
            s = Image.new("RGBA", (W, H))
            ImageDraw.Draw(s).text((60, y + 8), ln, font=f, fill=(0, 0, 0, 200))
            L.alpha_composite(s.filter(ImageFilter.GaussianBlur(14)))
            self.coloured(d, 60, y, ln, f, WHITE, YELLOW)
            y += lh
        L.alpha_composite(circle_logo(self.logo, 92, 4), (926, 238))


DESIGNS = {c.name: c for c in (BreakingBold, Highlighter, GlassCard, GradientPop, Newspaper, NeonNight, TwoTone,
                               TvTicker, Sticker, CleanMinimal)}


def pick_design(uses, rng=random):
    """The least-used design so far (random among ties), so every design gets about the same number of videos."""
    low = min(int((uses or {}).get(n, 0)) for n in DESIGNS)
    return rng.choice([n for n in DESIGNS if int((uses or {}).get(n, 0)) == low])


def nice(name):
    return name[3:].replace("_", " ").capitalize() if name else ""


# ── pop-ups ──────────────────────────────────────────────────────────────────
LEFT, RIGHT = (172, 760), (918, 690)


def bubble(ch, label, accent=YELLOW):
    e = emoji(ch, 116)
    if e is None:
        return None
    D = 186
    lf = fit(label, "poppinsX", 210, 1, 30, 20)[0]
    lw = int(tw(lf, label) + 36)
    wdt = max(D, lw) + 24
    im = Image.new("RGBA", (wdt, D + 70))
    c = Image.new("RGBA", (D, D))
    ImageDraw.Draw(c).ellipse((0, 0, D - 1, D - 1), fill=WHITE, outline=accent, width=8)
    shadow(im, c, ((wdt - D) // 2, 6), blur=10, offset=(0, 8), alpha=120)
    im.alpha_composite(c, ((wdt - D) // 2, 6))
    im.alpha_composite(e, ((wdt - e.width) // 2, 6 + (D - e.height) // 2))
    if label:
        d = ImageDraw.Draw(im)
        d.rounded_rectangle(((wdt - lw) // 2, D - 18, (wdt + lw) // 2, D + 34), radius=26, fill=BLACK)
        d.text((wdt / 2, D + 8), label, font=lf, fill=WHITE, anchor="mm")
    return im


def burst(ch, label=None):
    e = emoji(ch, 150)
    if e is None:
        return None
    lf = fit(label or "x", "poppinsX", 230, 1, 30, 20)[0]
    wdt = int(max(e.width + 50, (tw(lf, label) + 30) if label else 0))
    im = Image.new("RGBA", (wdt, e.height + (80 if label else 40) + 20))
    ex = (wdt - e.width) // 2
    shadow(im, e, (ex, 20), blur=10, offset=(0, 10), alpha=140)
    im.alpha_composite(e, (ex, 20))
    if label:
        soft_text(im, (im.width / 2, e.height + 32), label, lf, WHITE, anchor="mt", blur=6, alpha=220, stroke=4, stroke_fill=BLACK)
    return im


def photo_card(path, label, ch=None, w=196, h=150):
    ph = Image.open(path).convert("RGB")
    s = max(w / ph.width, h / ph.height)
    ph = ph.resize((math.ceil(ph.width * s), math.ceil(ph.height * s)), Image.LANCZOS)
    ph = ph.crop(((ph.width - w) // 2, (ph.height - h) // 2, (ph.width - w) // 2 + w, (ph.height - h) // 2 + h)).convert("RGBA")
    fr = Image.new("RGBA", (w + 16, h + 62))
    d = ImageDraw.Draw(fr)
    d.rounded_rectangle((0, 0, w + 15, h + 61), radius=16, fill=WHITE)
    m = Image.new("L", (w, h))
    ImageDraw.Draw(m).rounded_rectangle((0, 0, w - 1, h - 1), radius=12, fill=255)
    ph.putalpha(m)
    fr.alpha_composite(ph, (8, 8))
    lf = fit(label, "poppinsX", w - 6, 1, 28, 18)[0]
    d.text(((w + 16) / 2, h + 36), label, font=lf, fill=BLACK, anchor="mm")
    im = Image.new("RGBA", (fr.width + 24, fr.height + 34))
    shadow(im, fr, (12, 14), blur=7, offset=(0, 7), alpha=130)
    im.alpha_composite(fr, (12, 14))
    e = emoji(ch, 58) if ch else None
    if e:
        im.alpha_composite(e, (im.width - e.width, 0))
    return im


def ease_back(x):
    c, x = 1.9, x - 1
    return 1 + (c + 1) * x ** 3 + c * x ** 2


def popup_frame(sprite, side, t, t0, t1, kind):
    if t < t0 or t > t1:
        return None
    cx, cy = LEFT if side == "L" else RIGHT
    a_in, a_out = min(1, (t - t0) / 0.28), min(1, (t1 - t) / 0.22)
    bob = math.sin((t - t0) * 3.2) * 6
    if kind == "slide":
        k = ease_back(a_in) if a_in < 1 else 1
        sgn = -1 if side == "L" else 1
        img = rotated(sprite, 4 * sgn)
        x = cx - img.width / 2 + sgn * 420 * ((1 - k) + (1 - a_out))
        y, alpha = cy - img.height / 2 + bob, 1
    else:
        sc = max(0.05, ease_back(a_in) if a_in < 1 else 1) * (0.6 + 0.4 * a_out)
        img = sprite.resize((max(1, int(sprite.width * sc)), max(1, int(sprite.height * sc))), Image.BILINEAR)
        if kind == "burst":
            img = rotated(img, math.sin((t - t0) * 6) * 5)
        x, y, alpha = cx - img.width / 2, cy - img.height / 2 + bob, a_out
    if alpha < 1:
        img = img.copy()
        img.putalpha(img.split()[-1].point(lambda v: int(v * alpha)))
    x = max(20, min(W - 20 - img.width, x))
    y = max(SAFE_TOP + 10, min(SAFE_BOTTOM - img.height, y))
    return img, int(x), int(y)


POPUP_PROMPT = """You choose small pop-ups for a vertical news video. The presenter reads the script below; when he says a
key word, an emoji (sometimes a photo) pops up beside his face.

Return JSON only: {{"mood": "...", "popups": [{{"say": "...", "emoji": "...", "label": "...", "photo": "..."}}]}}
Rules:
- "mood": the tone of the story, for the soft background music: one of calm, serious, tense, warm, relaxed, positive
  (deaths, war, disasters, crime → serious; good news, records, science wins → positive).
- 6 to 8 pop-ups, spread from the start to the end of the script, in the order they are said.
- "say": 1–3 words copied EXACTLY from the script (same spelling), the moment the pop-up appears.
- "emoji": ONE standard emoji that clearly fits (flags are fine: 🇬🇧 🇫🇷 🇺🇸 …). No skin-tone or rare emoji. Keep it neutral,
  never alarmist or mocking: for people use 👥 / 🧍, never 🚨 💀 🤡 for people, victims or migrants.
- "label": 1–3 words in {lang_name}, at most 18 characters (a number with its unit is great: "800 migrantes").
- "photo": only for at most 3 pop-ups, and only for a real place, landmark, map, satellite view, flag, building or
  object (never a person, a victim, a crowd or a disaster scene). Write an English search query for Wikimedia Commons,
  2–5 words (e.g. "Strait of Dover satellite"). Otherwise "".
- The last line of the script invites comments: use 💬 for it.

Title: {title}
Script ({lang_name}):
{script}"""


def plan_popups(ask, json_from, script, lang, title=""):
    """Asks the writer model for the pop-ups and the story's mood. Returns ([{say, emoji, label, photo}], mood or "")."""
    if not script.strip():
        return [], ""
    try:
        out, _ = ask(POPUP_PROMPT.format(lang_name="Spanish (Spain)" if lang == "es" else "English", title=title,
                                         script=script[:3000]), max_tokens=900)
        j = json_from(out) or {}
    except Exception:
        return [], ""
    keep = []
    for p in (j.get("popups") or [])[:10]:
        if not isinstance(p, dict) or not str(p.get("say") or "").strip() or not str(p.get("emoji") or "").strip():
            continue
        keep.append({"say": str(p["say"]).strip()[:40], "emoji": str(p["emoji"]).strip()[:16],
                     "label": str(p.get("label") or "").strip()[:22], "photo": str(p.get("photo") or "").strip()[:60]})
    mood = str(j.get("mood") or "").strip().lower()
    return keep, (mood if mood in MOODS else "")


def find_photo(query, folder):
    """A public-domain / CC0 photo from Wikimedia Commons for the query. Returns (path, credit) or (None, None)."""
    try:
        u = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode(
            {"action": "query", "format": "json", "generator": "search", "gsrnamespace": 6, "gsrsearch": query,
             "gsrlimit": 20, "prop": "imageinfo", "iiprop": "url|extmetadata|mime|size", "iiurlwidth": 600})
        d = json.load(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=20))
        pages = sorted((d.get("query") or {}).get("pages", {}).values(), key=lambda p: p.get("index", 99))
        for p in pages:
            ii = (p.get("imageinfo") or [{}])[0]
            m = ii.get("extmetadata") or {}
            lic = str((m.get("LicenseShortName") or {}).get("value", ""))
            if ii.get("mime") not in ("image/jpeg", "image/png") or (ii.get("width") or 0) < 400:
                continue
            if not re.search(r"public domain|^pd\b|^pd-|cc0", lic, re.I):
                continue
            if re.search(r"logo|icon|coat of arms|signature|portrait", p.get("title", ""), re.I):
                continue
            os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, f"photo_{abs(hash(p['title'])) % 10 ** 8}.jpg")
            data = urllib.request.urlopen(urllib.request.Request(ii["thumburl"], headers=UA), timeout=30).read()
            with open(path, "wb") as f:
                f.write(data)
            Image.open(path).verify()
            return path, {"file": p["title"], "licence": lic,
                          "url": "https://commons.wikimedia.org/wiki/" + urllib.parse.quote(p["title"].replace(" ", "_"))}
    except Exception:
        pass
    return None, None


def schedule(plan, words, duration, work, pop_kind="bubble", photos=True):
    """Pop-ups matched to the words as spoken → [(t0, t1, sprite, side, kind)], plus what was used (for the records)."""
    toks = [RV.norm(w["w"]) for w in words]
    out, used, side, last = [], [], "L", -1.0
    n_photo = 0
    for p in plan:
        want = [RV.norm(x) for x in p["say"].split() if RV.norm(x)]
        if not want:
            continue
        hit = next((i for i in range(len(toks) - len(want) + 1)
                    if toks[i:i + len(want)] == want and words[i]["s"] > last + 1.2), None)
        if hit is None:
            continue
        t0 = max(0.5, words[hit]["s"] - 0.15)
        t1 = min(duration - 0.05, max(words[hit + len(want) - 1]["e"] + 1.2, t0 + 1.8), t0 + 3.0)
        sprite, kind, credit = None, pop_kind, None
        if photos and p.get("photo") and n_photo < 3:
            path, credit = find_photo(p["photo"], os.path.join(work, "photos"))
            if path:
                sprite, kind = photo_card(path, p["label"] or p["say"], ch=p["emoji"]), "slide"
                n_photo += 1
        if sprite is None:
            sprite = bubble(p["emoji"], p["label"]) if pop_kind == "bubble" else burst(p["emoji"], p["label"])
            kind = "pop" if pop_kind == "bubble" else "burst"
        if sprite is None or t1 - t0 < 1.0:
            continue
        out.append((t0, t1, sprite, side, kind))
        used.append({"at": round(t0, 1), "say": p["say"], "emoji": p["emoji"], "label": p["label"], "kind": kind,
                     **({"photo": credit} if credit and kind == "slide" else {})})
        side = "R" if side == "L" else "L"
        last = t0
    return out, used


# ── zoom "pulse": the camera eases in on each pop-up word and back out (title, subtitles, pop-ups stay still) ──
FACE = (0.5, 0.47)                                    # the zoom centre: where the face is in the frame
PULSE = (0.45, 0.9, 0.8, 0.07)                        # ease in (s), hold (s), ease out (s), zoom (+7 %)


def _ease(x):
    return f"(0.5-0.5*cos(PI*clip({x},0,1)))"


def zoom_expr(keys, dur):
    """The zoom over time as an ffmpeg expression in t (1 = no zoom), or None. keys: the pop-up start times."""
    a, h, r, amp = PULSE
    terms, last = [], -9.0
    for k in sorted(keys):
        t0 = max(0.0, k - 0.2)
        if t0 < last + 0.3 or t0 + a > dur:           # never two zooms on top of each other
            continue
        t1, t2 = t0 + a, t0 + a + h
        t3 = min(dur, t2 + r)
        terms.append(f"{amp}*(gte(t,{t0:.3f})*lt(t,{t1:.3f})*{_ease(f'(t-{t0:.3f})/{a}')}+gte(t,{t1:.3f})*lt(t,{t2:.3f})"
                     f"+gte(t,{t2:.3f})*lt(t,{t3:.3f})*(1-{_ease(f'(t-{t2:.3f})/{r}')}))")
        last = t3
    return "1+" + "+".join(terms) if terms else None


def zoom_filter(keys, dur):
    z = zoom_expr(keys, dur)
    if not z:
        return ""
    return (f",scale=w='2*trunc({W}*({z})/2)':h='2*trunc({H}*({z})/2)':eval=frame:flags=bicubic,"
            f"crop={W}:{H}:x='(in_w-{W})*{FACE[0]}':y='(in_h-{H})*{FACE[1]}'")


# ── music beds (made once with Newsdesk/music/make_record_tracks.py) ─────────
MUSIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "record_music")
MOODS = ("calm", "serious", "tense", "warm", "relaxed", "positive")
MUSIC_DB = -18                                        # the bed's loudness against the voice (before the dip)


def music_tracks():
    try:
        return [t for t in json.load(open(os.path.join(MUSIC_DIR, "tracks.json")))["tracks"]
                if os.path.exists(os.path.join(MUSIC_DIR, t["file"]))]
    except Exception:
        return []


def pick_music(mood, uses, rng=random):
    """A track that fits the mood (any track if none fits), the least used so far, random among ties. None if none."""
    tracks = music_tracks()
    fit = [t for t in tracks if mood in t.get("moods", [])] or tracks
    if not fit:
        return None
    low = min(int((uses or {}).get(t["name"], 0)) for t in fit)
    return rng.choice([t["name"] for t in fit if int((uses or {}).get(t["name"], 0)) == low])


def music_path(name):
    p = next((os.path.join(MUSIC_DIR, t["file"]) for t in music_tracks() if t["name"] == name), None)
    return p if p and os.path.exists(p) else None


def music_filter(mus_in, dur):
    """Voice (input 0) + music bed: the bed ~22 dB under the voice, dipping a little more while Fer talks."""
    return (f"[0:a]aresample=48000,aformat=channel_layouts=stereo,loudnorm=I=-16:TP=-2:LRA=11,asplit[vo][vk];"
            f"[{mus_in}:a]aresample=48000,aformat=channel_layouts=stereo,loudnorm=I={-16 + MUSIC_DB}:TP=-6,afade=t=in:d=1.2,"
            f"afade=t=out:st={max(0.0, dur - 2.5):.2f}:d=2.5[mu];"
            f"[mu][vk]sidechaincompress=threshold=0.05:ratio=2:attack=40:release=600:makeup=1[md];"
            f"[vo][md]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.89[a]")


# ── the finished video ───────────────────────────────────────────────────────
def date_text(lang, when=None):
    d = when or datetime.now(timezone.utc)
    return f"{d.day} {MONTHS['es' if lang == 'es' else 'en'][d.month - 1]} {d.year}"


# ── the strips around a zoomed-out picture: smooth blur + darker edges (instead of the page's blocky fill) ──
def picture_box(images, min_strip=40):
    """Where the real camera picture is inside the 9:16 take → (x0, y0, x1, y1), or None if there are no strips.
    The page's fill is a hugely enlarged tiny copy, so its rows/columns have almost no fine detail."""
    import numpy as np
    rows = cols = None
    for im in images:
        a = np.asarray(im.convert("L").resize((W, H)), dtype=float)
        r = np.abs(np.diff(a, axis=1)).mean(axis=1)
        c = np.abs(np.diff(a, axis=0)).mean(axis=0)
        rows = r if rows is None else np.maximum(rows, r)
        cols = c if cols is None else np.maximum(cols, c)
    if rows is None:
        return None

    def span(v, n):
        k = 16
        sm = np.convolve(v, np.ones(k) / k, mode="same")
        th = max(0.3, 0.3 * float(np.median(sm)))
        good = np.where(sm > th)[0]
        if not len(good):
            return 0, n
        lo, hi = int(good[0]), int(good[-1]) + 1
        lo = lo if lo >= min_strip else 0
        hi = hi if n - hi >= min_strip else n
        return lo, hi

    y0, y1 = span(rows, H)
    x0, x1 = span(cols, W)
    if (x0, y0, x1, y1) == (0, 0, W, H) or (y1 - y0) < H * 0.3 or (x1 - x0) < W * 0.3:
        return None
    return x0, y0, x1, y1


def edge_masks(box, work):
    """The darker-edges layer (1080×1920) and the soft-edge mask for the picture, as PNGs for ffmpeg."""
    import numpy as np
    x0, y0, x1, y1 = box
    yy, xx = np.mgrid[0:H, 0:W]
    dist = np.maximum.reduce([y0 - yy, yy - y1, x0 - xx, xx - x1, np.zeros_like(yy)]).astype(float)
    alpha = np.where(dist > 0, np.minimum(0.78, 0.25 + 0.6 * dist / 384), 0.22) * 255
    dark = np.zeros((H, W, 4), dtype=np.uint8)
    dark[..., :3] = (6, 8, 16)
    dark[..., 3] = alpha.astype(np.uint8)
    dp = os.path.join(work, "_rec_edges.png")
    Image.fromarray(dark, "RGBA").save(dp)
    w, h, f = x1 - x0, y1 - y0, 30
    py, px = np.mgrid[0:h, 0:w]
    m = np.ones((h, w))
    if y0 > 0:
        m = np.minimum(m, py / f)
    if y1 < H:
        m = np.minimum(m, (h - 1 - py) / f)
    if x0 > 0:
        m = np.minimum(m, px / f)
    if x1 < W:
        m = np.minimum(m, (w - 1 - px) / f)
    mp = os.path.join(work, "_rec_feather.png")
    Image.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8), "L").save(mp)
    return dp, mp


def still(src, t, path):
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t}", "-i", src, "-frames:v", "1", "-vf",
                    f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}", path], capture_output=True)
    return Image.open(path).convert("RGBA") if os.path.exists(path) else None


def render(src, out, words, title, region, logo_png=None, source="", lang="en", design=None, pops=(), work=".", log=None,
           zoom="pulse", music=None):
    """One finished Short in the given design with pop-ups. Returns {"path", "duration", "size", "groups", "design"}."""
    os.makedirs(work, exist_ok=True)
    w, h, dur, aud = RV.probe(src)
    if not (w and h):
        raise ValueError("no video stream in the file")
    dur = dur or 60
    name = design if design in DESIGNS else pick_design({})
    frame = still(src, min(1.0, dur / 2), os.path.join(work, "_rec_still.png"))
    other = still(src, dur * 0.6, os.path.join(work, "_rec_still2.png"))
    try:
        box = picture_box([x for x in (frame, other) if x is not None])
    except Exception:
        box = None
    Dz = DESIGNS[name](title, region, logo_png, source, lang, frame=frame, date=date_text(lang))
    static = Dz.static()
    groups = RV.chunks(words)
    starts = [g[0]["s"] for g in groups]

    def sub_at(t):
        for gi, g in enumerate(groups):
            end = min(starts[gi + 1] if gi + 1 < len(groups) else 1e9, g[-1]["e"] + 0.6)
            if g[0]["s"] <= t < end:
                return gi, max(i for i, x in enumerate(g) if x["s"] <= t)
        return None

    cache = {}
    extra = []
    base = f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},setsar=1,fps={FPS}"
    if box:                                   # rebuild the strips: smooth blur of the picture + darker edges
        x0, y0, x1, y1 = box
        dp, mp = edge_masks(box, work)
        extra = ["-loop", "1", "-i", dp, "-loop", "1", "-i", mp]
        vf = (f"{base},split[s1][s2];[s1]crop={x1 - x0}:{y1 - y0}:{x0}:{y0},split[p1][p2];"
              f"[p2]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,gblur=sigma=11,"
              f"scale={W}:{H}:flags=bicubic[bg];[bg][2:v]overlay=0:0:format=auto:shortest=1[bgd];"
              f"[3:v]format=gray[fm];[p1][fm]alphamerge=shortest=1[pf];[bgd][pf]overlay={x0}:{y0}:format=auto:shortest=1[base];"
              f"[s2]nullsink;")
    else:
        vf = f"{base}[base];"
    zf = zoom_filter([p[0] for p in pops], dur) if zoom == "pulse" else ""
    vf += f"[base]null{zf}[bz];[bz][1:v]overlay=0:0:format=auto:shortest=1,format=yuv420p[v]"
    af = "[0:a]aresample=48000,aformat=channel_layouts=stereo,loudnorm=I=-16:TP=-1.5:LRA=11[a]"
    mpath = music_path(music) if music else None
    if mpath and aud:
        af = music_filter(2 + (2 if box else 0), dur)
        extra += ["-stream_loop", "-1", "-i", mpath]
    cmd = ["ffmpeg", "-y", "-v", "error", "-fflags", "+genpts", "-i", src, "-f", "rawvideo", "-pix_fmt", "rgba",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-"] + extra + ["-filter_complex", vf + (";" + af if aud else ""), "-map", "[v]"]
    cmd += ["-map", "[a]"] if aud else []
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-maxrate", "6M", "-bufsize", "12M",
            "-profile:v", "high", "-pix_fmt", "yuv420p", "-r", str(FPS), "-c:a", "aac", "-b:a", "160k", "-ar", "48000",
            "-movflags", "+faststart", out]
    errf = os.path.join(work, "_rec_ffmpeg.txt")
    t_start = time.time()
    with open(errf, "w") as ef:
        ff = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=ef)
        try:
            for n in range(int(math.ceil(dur * FPS)) + 1):
                t = n / FPS
                if t < 0.45:                                           # the title slides down and fades in
                    k = 1 - (1 - t / 0.45) ** 3
                    lay = Image.new("RGBA", (W, H))
                    st = static.copy()
                    st.putalpha(st.split()[-1].point(lambda v: int(v * k)))
                    lay.alpha_composite(st, (0, int(-40 * (1 - k))))
                else:
                    lay = static.copy()
                s = sub_at(t)
                if s:
                    if s not in cache:
                        cache.clear() if len(cache) > 40 else None
                        cache[s] = Dz.subs(sub_words(groups[s[0]], lang), s[1])
                    lay.alpha_composite(cache[s])
                for (t0, t1, sp, sd, kind) in pops:
                    p = popup_frame(sp, sd, t, t0, t1, kind)
                    if p:
                        lay.alpha_composite(p[0], (p[1], p[2]))
                ff.stdin.write(lay.tobytes())
        except BrokenPipeError:
            pass
        finally:
            try:
                ff.stdin.close()
            except Exception:
                pass
            rc = ff.wait()
    err = open(errf).read()
    if log:
        with open(log, "a") as f:
            f.write(f"\n$ ffmpeg (record render, {name}) → {os.path.basename(out)} rc={rc} "
                    f"in {time.time() - t_start:.0f} s\n{err[-3000:]}\n")
    if rc != 0 or not os.path.exists(out):
        raise RuntimeError("ffmpeg failed: " + err[-400:])
    return {"path": out, "duration": round(RV.probe(out)[2], 2), "size": os.path.getsize(out), "groups": len(groups),
            "design": name, "strips": list(box) if box else None, "zoom": zoom if zf else None,
            "music": music if (mpath and aud) else None}
