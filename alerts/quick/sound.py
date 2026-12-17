"""sound.py — quiet effects made in code + the music bed + the mix (QUICK_STYLE.md §12).

effects(sfx, dur, path): whoosh (section change), pop/tick (elements), thud (stamps, objects landing), count (soft
ticking under counters), draw (a soft rising sweep under charts) → one wav, every sound −24 dB or quieter.
mix(video, voice_wav, fx_wav, music, out, dur, end_t): voice −16 LUFS, bed ~20 dB under it (swells in the ending).
Music: the 🎥 Record beds (composed in code, ../record_music) picked by mood.
"""
import json
import os
import random
import subprocess
import wave

import numpy as np

SR = 48000
HERE = os.path.dirname(os.path.abspath(__file__))
MUSIC_DIRS = [os.path.join(HERE, "..", "record_music"), os.path.join(HERE, "record_music")] + \
    ([os.environ["QUICK_MUSIC_DIR"]] if os.environ.get("QUICK_MUSIC_DIR") else [])
MOOD_BED = {"gold": ["serious", "warm"], "red": ["tense", "serious"], "green": ["positive", "warm"], "slate": ["calm", "serious"]}


def _env(n, a=.004, r=.08):
    t = np.arange(n) / SR
    return np.minimum(1, t / a) * np.exp(-t / r)


def _snd(kind, rnd):
    if kind == "whoosh":
        n = int(.42 * SR)
        noise = rnd.standard_normal(n)
        # band-passed noise swept by a moving one-pole filter
        out, y, a = np.zeros(n), 0.0, 0.0
        for i in range(n):
            a = .02 + .5 * (i / n)
            y += a * (noise[i] - y)
            out[i] = y
        env = np.sin(np.pi * np.arange(n) / n) ** 2
        return out * env * .22
    if kind in ("pop", "tick"):
        n = int(.09 * SR)
        t = np.arange(n) / SR
        f = 1400 if kind == "tick" else 620
        s = np.sin(2 * np.pi * f * t * (1 - t * 3)) * _env(n, .001, .018 if kind == "tick" else .035)
        return s * (.16 if kind == "tick" else .24)
    if kind == "thud":
        n = int(.3 * SR)
        t = np.arange(n) / SR
        return (np.sin(2 * np.pi * 70 * t) * _env(n, .002, .09) + rnd.standard_normal(n) * _env(n, .001, .01) * .3) * .4
    if kind == "count":
        n = int(.9 * SR)
        out = np.zeros(n)
        for k in range(10):
            i = int(k * .085 * SR)
            m = int(.02 * SR)
            tt = np.arange(m) / SR
            out[i:i + m] += np.sin(2 * np.pi * 2200 * tt) * _env(m, .0005, .006) * (1 - k / 12)
        return out * .07
    if kind == "draw":
        n = int(1.2 * SR)
        t = np.arange(n) / SR
        f = 300 + 500 * t / t[-1]
        s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * t / t[-1]) ** 2
        return s * .045
    return np.zeros(1)


def effects(sfx, dur, path, seed=5):
    rnd = np.random.default_rng(seed)
    out = np.zeros(int((dur + 2) * SR))
    last = {}
    for t, kind in sfx:
        if t < 0 or t > dur:
            continue
        if t - last.get(kind, -9) < (.25 if kind != "tick" else .12):     # never a machine-gun of the same sound
            continue
        last[kind] = t
        s = _snd(kind, rnd)
        i = int(t * SR)
        out[i:i + len(s)] += s[:len(out) - i]
    out = np.clip(out, -1, 1)
    st = np.stack([out, out], 1)
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((st * 32767).astype(np.int16).tobytes())
    return path


def music_for(mood, seed=0):
    for d in MUSIC_DIRS:
        p = os.path.join(d, "tracks.json")
        if os.path.exists(p):
            tracks = [t for t in json.load(open(p))["tracks"] if os.path.exists(os.path.join(d, t["file"]))]
            fit = [t for t in tracks if set(t.get("moods", [])) & set(MOOD_BED.get(mood, ["serious"]))] or tracks
            if fit:
                return os.path.join(d, random.Random(seed).choice(fit)["file"])
    return None


def mix(video, voice_wav, fx_wav, music, out, dur, end_t):
    """Silent video + voice + effects + bed → out (H.264 copied, AAC 160k)."""
    inputs = ["-i", video, "-i", voice_wav, "-i", fx_wav]
    fc = (f"[1:a]aresample={SR},aformat=channel_layouts=stereo,loudnorm=I=-16:TP=-2:LRA=11,apad,atrim=0:{dur:.2f},asplit[vo][vk];"
          f"[2:a]aresample={SR},atrim=0:{dur:.2f}[fx];")
    if music:
        inputs += ["-stream_loop", "-1", "-i", music]
        fc += (f"[3:a]aresample={SR},aformat=channel_layouts=stereo,atrim=0:{dur:.2f},loudnorm=I=-36:TP=-9,"
               f"volume='if(gte(t,{end_t:.2f}),min(4,1+3*(t-{end_t:.2f})/1.5),1)':eval=frame,"
               f"afade=t=in:d=1,afade=t=out:st={max(0, dur - 1.8):.2f}:d=1.8[mu];"
               f"[mu][vk]sidechaincompress=threshold=0.04:ratio=3:attack=30:release=500[md];"
               f"[vo][fx][md]amix=inputs=3:duration=first:normalize=0,alimiter=limit=0.89[a]")
    else:
        fc += f"[vk]anullsink;[vo][fx]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.89[a]"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", fc, "-map", "0:v", "-map", "[a]",
                    "-t", f"{dur:.2f}", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", out], check=True)
    return out
