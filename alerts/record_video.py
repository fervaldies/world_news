"""
record_video.py — 🎥 Record: turns a take of Fer talking into a finished 9:16 Short (no translation, no dubbing).

    words = transcribe(src, lang, script)          faster-whisper word timestamps, corrected against the script
    render(src, out, words, ...)                   9:16, Fer centred, light loudness normalisation, the layout
                                                   (ribbon, region box, account logo, word-by-word subtitles, source)

Layout (1080×1920), clear of Instagram's top bar (0–220), the bottom quarter (1440–1920, caption / name / music)
and the right-edge buttons (x > 940 in the lower half):
    ribbon 228–346: red with a thin yellow line, a dark box on the left with AUS / EUROPE / WORLD, the title auto-fitted
    logo   120 px circle just under the ribbon, on the left
    subtitles  big white with a black outline over the chest (centre y 1250), key numbers in yellow
    source  small letters under the subtitles (y ≈ 1385)
Public-log rule: nothing here prints what was said; callers write details only to their own log file.
"""
import difflib
import json
import os
import re
import subprocess
import unicodedata

from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1080, 1920, 30
RIB_Y, RIB_H, BOX_W = 228, 136, 236
LOGO = 120
SUB_Y, SUB_MAX_W, SUB_SIZE = 1250, 800, 84
SRC_Y = 1385
RED, YELLOW, DARK = (204, 18, 38), (255, 214, 0), (18, 18, 24)
FONT_DIRS = ["/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/truetype/liberation"]
FONT_FILES = ["DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"]
MAGNITUDE = {"million", "millions", "billion", "billions", "thousand", "trillion", "percent", "per", "cent",
             "millones", "millón", "mil", "billones", "por", "ciento", "euros", "dollars", "dólares", "libras",
             "pounds", "km", "kilómetros", "kilometres", "years", "años", "%"}
SOURCE_WORD = {"en": "Source", "es": "Fuente"}


def font_path():
    for d in FONT_DIRS:
        for f in FONT_FILES:
            if os.path.exists(os.path.join(d, f)):
                return os.path.join(d, f)
    return None


def font(size):
    p = font_path()
    return ImageFont.truetype(p, size) if p else ImageFont.load_default()


def probe(src):
    """(width, height, duration, has_audio) after rotation."""
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height:stream_side_data=rotation"
                        ":stream_tags=rotate:format=duration", "-of", "json", src], capture_output=True, text=True)
    d = json.loads(r.stdout or "{}")
    w = h = 0
    rot = 0
    aud = False
    for s in d.get("streams", []):
        if s.get("codec_type") == "video" and not w:
            w, h = s.get("width", 0), s.get("height", 0)
            rot = int(float((s.get("tags") or {}).get("rotate", 0) or 0))
            for sd in s.get("side_data_list") or []:
                if "rotation" in sd:
                    rot = int(float(sd["rotation"]))
        if s.get("codec_type") == "audio":
            aud = True
    if abs(rot) % 180 == 90:
        w, h = h, w
    try:
        dur = float((d.get("format") or {}).get("duration") or 0)
    except ValueError:
        dur = 0.0
    if not dur:                                     # MediaRecorder webm often has no duration: decode to find it
        r = subprocess.run(["ffmpeg", "-v", "error", "-i", src, "-map", "0:a:0?", "-f", "null", "-", "-stats"],
                           capture_output=True, text=True)
        m = re.findall(r"time=(\d+):(\d+):([\d.]+)", r.stderr)
        if m:
            hh, mm, ss = m[-1]
            dur = int(hh) * 3600 + int(mm) * 60 + float(ss)
    return w, h, dur, aud


# ── words: faster-whisper, corrected against the script ──────────────────────
_MODEL = {}


def model(name=None):
    from faster_whisper import WhisperModel
    name = name or os.environ.get("RECORD_WHISPER_MODEL") or "small"
    if name not in _MODEL:
        _MODEL[name] = WhisperModel(name, device="cpu", compute_type="int8")
    return _MODEL[name]


def extract_audio(src, wav):
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                        wav], capture_output=True, text=True)        # never to the public log
    if r.returncode != 0 or not os.path.exists(wav):
        raise RuntimeError("couldn't read the sound: " + r.stderr[-300:])


def wav_array(wav):
    import wave
    import numpy as np
    with wave.open(wav, "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def transcribe(src, lang=None, script="", work="."):
    """Returns (words, lang): words = [{"w", "s", "e"}] as spoken (whisper), lang = the language heard."""
    wav = os.path.join(work, "_rec_audio.wav")
    extract_audio(src, wav)
    segs, info = model().transcribe(wav_array(wav), language=lang, word_timestamps=True, vad_filter=True, beam_size=5,
                                    initial_prompt=(script[:800] or None), condition_on_previous_text=False)
    words = []
    for sg in segs:
        for w in sg.words or []:
            t = w.word.strip()
            if t:
                words.append({"w": t, "s": round(w.start, 3), "e": round(w.end, 3)})
    os.remove(wav)
    return words, (lang or info.language)


def norm(t):
    t = unicodedata.normalize("NFKD", str(t).lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    if re.search(r"\d", t):
        t = re.sub(r"(?<=\d)[.,](?=\d{3}\b)", "", t)            # 3,200 / 3.200 → 3200
        t = t.replace(",", ".")
    return re.sub(r"[^\w.%]+", "", t).strip(".")


def script_tokens(script):
    return [t for t in re.split(r"\s+", str(script)) if t.strip()]


def align(words, script):
    """Corrects whisper's words with the script's spelling (names, numbers) where they match; keeps ad-libs."""
    sc = script_tokens(script)
    if not sc or not words:
        return [dict(x) for x in words]
    a, b = [norm(x["w"]) for x in words], [norm(x) for x in sc]
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            out += [{"w": sc[j1 + k], "s": words[i1 + k]["s"], "e": words[i1 + k]["e"]} for k in range(i2 - i1)]
        elif op == "replace":
            n_w, n_s = i2 - i1, j2 - j1
            if max(n_w, n_s) <= 6 and max(n_w, n_s) <= 2 * min(n_w, n_s):       # the same words, heard differently
                s0, e0 = words[i1]["s"], words[i2 - 1]["e"]
                lens = [max(1, len(norm(x))) for x in sc[j1:j2]]
                t = s0
                for k, ln in enumerate(lens):
                    d = (e0 - s0) * ln / sum(lens)
                    out.append({"w": sc[j1 + k], "s": round(t, 3), "e": round(t + d, 3)})
                    t += d
            else:                                                             # he said something else: keep it
                out += [dict(x) for x in words[i1:i2]]
        elif op == "delete":
            out += [dict(x) for x in words[i1:i2]]
        # insert: script words he didn't say — skipped
    return out


# ── subtitles (ASS, word by word) ────────────────────────────────────────────
def is_key(word, prev_key=False):
    if re.search(r"\d", word):
        return True
    return prev_key and norm(word) in MAGNITUDE


def chunks(words, max_words=3, max_chars=20):
    out, cur = [], []
    for i, w in enumerate(words):
        gap = w["s"] - words[i - 1]["e"] if i else 0
        txt = " ".join(x["w"] for x in cur + [w])
        if cur and (len(cur) >= max_words or len(txt) > max_chars or gap > 0.55 or
                    re.search(r"[.?!:;]$", cur[-1]["w"])):
            out.append(cur)
            cur = []
        cur.append(w)
    if cur:
        out.append(cur)
    return out


def group_digits(word, lang):
    """150000 → 150,000 (EN) / 150.000 (ES); years and short numbers stay as they are."""
    return re.sub(r"\d{5,}", lambda m: f"{int(m.group()):,}".replace(",", "." if lang == "es" else ","), word)


def display(word):
    w = re.sub(r"[.,;:]+$", "", word) if not re.search(r"\d[.,]\d", word[-3:] if len(word) > 2 else "") else word
    return w.rstrip(".,;:") if not re.search(r"\d$", w) else w


def ass_escape(t):
    return t.replace("\\", "").replace("{", "(").replace("}", ")")


def ass_time(t):
    t = max(0.0, t)
    h, r = divmod(t, 3600)
    m, s = divmod(r, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def write_ass(words, path, duration, lang="en"):
    fam = "DejaVu Sans" if "DejaVu" in (font_path() or "DejaVu") else "Liberation Sans"
    head = ("[Script Info]\nScriptType: v4.00+\nPlayResX: 1080\nPlayResY: 1920\nWrapStyle: 0\nScaledBorderAndShadow: yes\n\n"
            "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
            "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
            "MarginL, MarginR, MarginV, Encoding\n"
            f"Style: Sub,{fam},{SUB_SIZE},&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,7,2,5,"
            f"{(W - SUB_MAX_W) // 2},{(W - SUB_MAX_W) // 2},0,1\n\n"
            "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n")
    lines = []
    groups = chunks(words)
    yellow = "{\\c&H00D6FF&}"                 # BGR of (255, 214, 0)
    white = "{\\c&HFFFFFF&}"
    for gi, g in enumerate(groups):
        end_g = g[-1]["e"] + 0.35
        if gi + 1 < len(groups):
            end_g = min(end_g if groups[gi + 1][0]["s"] - g[-1]["e"] > 0.6 else groups[gi + 1][0]["s"],
                        groups[gi + 1][0]["s"])
        end_g = min(end_g, duration)
        keys, pk = [], False
        for w in g:
            pk = is_key(w["w"], pk)
            keys.append(pk)
        for k, w in enumerate(g):
            start = w["s"]
            end = g[k + 1]["s"] if k + 1 < len(g) else end_g
            if end <= start:
                continue
            parts = []
            for j in range(k + 1):
                t = ass_escape(group_digits(display(g[j]["w"]), lang))
                parts.append((yellow + t + white) if keys[j] else t)
            pop = "{\\fscx108\\fscy108\\t(0,90,\\fscx100\\fscy100)}" if k == 0 else ""
            lines.append(f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Sub,,0,0,0,,"
                         f"{{\\pos({W // 2},{SUB_Y})}}{pop}" + " ".join(parts))
    with open(path, "w", encoding="utf-8") as f:
        f.write(head + "\n".join(lines) + "\n")
    return len(groups)


# ── the static layer: ribbon, region box, logo, source ───────────────────────
def fit(draw, text, max_w, max_h, start, stop, lines_max=2):
    """Biggest font size (and balanced lines) that fits the box."""
    words_ = text.split()
    for size in range(start, stop - 1, -2):
        f = font(size)
        lh = int(size * 1.08)
        if draw.textlength(text, font=f) <= max_w and lh <= max_h:
            return f, [text], lh
        if lines_max >= 2 and len(words_) > 1 and 2 * lh <= max_h:
            best = min((max(draw.textlength(" ".join(words_[:k]), font=f), draw.textlength(" ".join(words_[k:]), font=f)), k)
                       for k in range(1, len(words_)))
            if best[0] <= max_w:
                k = best[1]
                return f, [" ".join(words_[:k]), " ".join(words_[k:])], lh
    f = font(stop)
    return f, [text], int(stop * 1.08)


def overlay(path, title, region, logo_png=None, source="", lang="en"):
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rectangle((0, RIB_Y, W, RIB_Y + RIB_H), fill=(*RED, 255))
    d.rectangle((0, RIB_Y + RIB_H - 7, W, RIB_Y + RIB_H), fill=(*YELLOW, 255))
    d.rectangle((0, RIB_Y, BOX_W, RIB_Y + RIB_H - 7), fill=(*DARK, 255))
    f, ls, lh = fit(d, region.upper(), BOX_W - 36, RIB_H - 30, 46, 22, 1)
    d.text((BOX_W // 2, RIB_Y + (RIB_H - 7) // 2), ls[0], font=f, fill="white", anchor="mm")
    x0, x1 = BOX_W + 26, W - 30
    f, ls, lh = fit(d, title, x1 - x0, RIB_H - 24, 64, 30, 2)
    y = RIB_Y + (RIB_H - 7) / 2 - lh * len(ls) / 2 + lh / 2
    for l in ls:
        d.text((x0, y), l, font=f, fill="white", anchor="lm")
        y += lh
    if logo_png and os.path.exists(logo_png):
        lg = Image.open(logo_png).convert("RGBA").resize((LOGO, LOGO), Image.LANCZOS)
        mask = Image.new("L", (LOGO, LOGO), 0)
        ImageDraw.Draw(mask).ellipse((0, 0, LOGO - 1, LOGO - 1), fill=255)
        a = Image.composite(lg.getchannel("A"), Image.new("L", (LOGO, LOGO), 0), mask)
        lg.putalpha(a)
        ring = Image.new("RGBA", (LOGO + 8, LOGO + 8), (0, 0, 0, 0))
        ImageDraw.Draw(ring).ellipse((0, 0, LOGO + 7, LOGO + 7), fill=(255, 255, 255, 230))
        img.alpha_composite(ring, (32, RIB_Y + RIB_H + 14))
        img.alpha_composite(lg, (36, RIB_Y + RIB_H + 18))
    if source:
        t = f"{SOURCE_WORD.get(lang, 'Source')}: {source}"
        fs = font(32)
        d.text((W // 2, SRC_Y), t, font=fs, fill=(255, 255, 255, 235), anchor="mm", stroke_width=3,
               stroke_fill=(0, 0, 0, 220))
    img.save(path)
    return path


# ── the finished video ───────────────────────────────────────────────────────
def render(src, out, words, title, region, logo_png=None, source="", lang="en", work=".", log=None):
    """One finished Short. Returns {"path", "duration", "size", "groups"}."""
    os.makedirs(work, exist_ok=True)
    w, h, dur, aud = probe(src)
    if not (w and h):
        raise ValueError("no video stream in the file")
    ov = overlay(os.path.join(work, "_rec_overlay.png"), title, region, logo_png, source, lang)
    ass = os.path.join(work, "_rec_subs.ass")
    groups = write_ass(words, ass, dur or 600, lang)
    fdir = os.path.dirname(font_path() or "/usr/share/fonts")
    vf = (f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},setsar=1,fps={FPS}[base];"
          f"[base][1:v]overlay=0:0:format=auto:shortest=1[ov];"
          f"[ov]subtitles='{ass}':fontsdir='{fdir}',format=yuv420p[v]")
    af = "[0:a]aresample=48000,aformat=channel_layouts=stereo,loudnorm=I=-16:TP=-1.5:LRA=11[a]"
    cmd = ["ffmpeg", "-y", "-v", "error", "-fflags", "+genpts", "-i", src, "-loop", "1", "-i", ov,
           "-filter_complex", vf + (";" + af if aud else ""), "-map", "[v]"]
    cmd += ["-map", "[a]"] if aud else []
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-maxrate", "6M", "-bufsize", "12M",
            "-profile:v", "high", "-pix_fmt", "yuv420p", "-r", str(FPS), "-c:a", "aac", "-b:a", "160k", "-ar", "48000",
            "-movflags", "+faststart", out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if log:
        with open(log, "a") as f:
            f.write(f"\n$ ffmpeg (record render) → {os.path.basename(out)} rc={r.returncode}\n{r.stderr[-3000:]}\n")
    if r.returncode != 0 or not os.path.exists(out):
        raise RuntimeError("ffmpeg failed: " + r.stderr[-400:])
    return {"path": out, "duration": round(probe(out)[2], 2), "size": os.path.getsize(out), "groups": groups}


def frames(video, folder, times):
    os.makedirs(folder, exist_ok=True)
    paths = []
    for t in times:
        p = os.path.join(folder, f"frame_{t:05.1f}.png")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t}", "-i", video, "-frames:v", "1", p], capture_output=True)
        paths.append(p)
    return paths
