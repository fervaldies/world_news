"""render.py — one language + version: voice → page → HyperFrames render → effects + music → MP4.

render_version(script, lang, workdir, quality="draft"|"standard"|"premium") → {"video", "dur", "timing", "secs"}
with_logo(video, logo_png, out) → the same video with a channel's logo (cheap: only the logo corner changes).
The logo is added after the render so one render serves every channel of a language.
"""
import json
import os
import re
import shutil
import subprocess
import time

from . import builder as B
from . import sound as S
from . import voice as V

HERE = os.path.dirname(os.path.abspath(__file__))
QUALITY = {"draft": ["--quality", "draft"], "standard": ["--crf", "20"], "premium": ["--quality", "delivery"]}


def hf_bin():
    p = os.path.join(HERE, "node_modules", ".bin", "hyperframes")
    if not os.path.exists(p):
        raise RuntimeError("HyperFrames isn't installed: run `npm ci` in alerts/quick")
    return p


def render_version(script, lang, workdir, quality="standard", workers=None, log=print):
    t_start = time.time()
    os.makedirs(workdir, exist_ok=True)
    beats = B.flat_beats(script)
    timing = V.speak(beats, lang, os.path.join(workdir, "voice"), log=log)
    proj = os.path.join(workdir, "page")
    shutil.rmtree(proj, ignore_errors=True)
    info = B.build(script, timing, proj, lang=lang, key_tone=script.get("key_tone", "green"))
    json.dump(info, open(os.path.join(workdir, "build.json"), "w"))
    silent = os.path.join(workdir, "silent.mp4")
    cmd = [hf_bin(), "render", proj, "-o", silent, "-f", "30", "--quiet", *QUALITY.get(quality, [])]
    if workers:
        cmd += ["-w", str(workers)]
    env = {**os.environ, "HYPERFRAMES_TELEMETRY": "0", "DO_NOT_TRACK": "1"}
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if r.returncode != 0 or not os.path.exists(silent):
        raise RuntimeError("HyperFrames render failed: " + (r.stderr or r.stdout)[-1500:])
    t_render = time.time() - t_start
    fx = S.effects(info["sfx"], info["dur"], os.path.join(workdir, "fx.wav"))
    end_t = timing["beats"][-1]["t0"] if script.get("ending") else info["dur"] - 3
    music = S.music_for(script.get("mood", "gold"), seed=len(script.get("topic", "")))
    out = os.path.join(workdir, f"quick_{lang}.mp4")
    S.mix(silent, timing["wav"], fx, music, out, info["dur"], end_t)
    secs = round(time.time() - t_start, 1)
    log(f"{lang}: {info['dur']:.0f} s video in {secs:.0f} s (render {t_render:.0f} s, voice {timing['engine']})")
    return {"video": out, "dur": info["dur"], "timing": timing, "secs": secs, "music": os.path.basename(music or "")}


def with_logo(video, logo_png, out):
    """Overlay the account's round logo (84 px, bottom-left of the visual area) — re-encodes once, fast preset."""
    if not logo_png or not os.path.exists(logo_png):
        shutil.copy(video, out)
        return out
    x, y = B.SIDE - 10, B.VIS_Y1 - 72
    fc = ("[1:v]scale=84:84,format=rgba,geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':a='if(lte(hypot(X-42,Y-42),42),alpha(X,Y)*0.85,0)'[lg];"
          f"[0:v][lg]overlay={x}:{y}")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-i", logo_png, "-filter_complex", fc,
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "copy",
                    "-movflags", "+faststart", out], check=True)
    return out


def stills(script, lang, workdir, log=print):
    """Premium step 1: voice + page, then one still per beat (1 s after it lands) on one sheet — no video render."""
    os.makedirs(workdir, exist_ok=True)
    beats = B.flat_beats(script)
    timing = V.speak(beats, lang, os.path.join(workdir, "voice"), log=log)
    proj = os.path.join(workdir, "page")
    shutil.rmtree(proj, ignore_errors=True)
    info = B.build(script, timing, proj, lang=lang, key_tone=script.get("key_tone", "green"))
    at = ",".join(f"{min(info['dur'] - .1, b['t0'] + 1.0):.2f}" for b in timing["beats"])
    out = os.path.join(workdir, "stills")
    shutil.rmtree(out, ignore_errors=True)
    env = {**os.environ, "HYPERFRAMES_TELEMETRY": "0", "DO_NOT_TRACK": "1"}
    r = subprocess.run([hf_bin(), "snapshot", proj, "--at", at, "--no-end", "-o", out, "--timeout", "90000"],
                       capture_output=True, text=True, env=env)
    pngs = sorted((f for f in os.listdir(out) if f.endswith(".png")) if os.path.isdir(out) else [],
                  key=lambda f: float(re.sub(r"[^0-9.]", "", f.rsplit(".", 1)[0].replace("at-", "")) or 0))
    if not pngs:
        raise RuntimeError("no stills: " + (r.stderr or r.stdout)[-800:])
    lst = os.path.join(out, "list.txt")
    with open(lst, "w") as f:
        for p in pngs:
            f.write(f"file '{os.path.join(out, p)}'\n")
    cols = 6
    rows = (len(pngs) + cols - 1) // cols
    sheet = os.path.join(workdir, f"stills_{lang}.png")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-vf",
                    f"scale=270:480,tile={cols}x{rows}:padding=4", "-frames:v", "1", sheet], check=True)
    log(f"{lang}: {len(pngs)} stills → {sheet}")
    return sheet
