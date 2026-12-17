"""voice.py — the narration: one edge-tts call per sentence (in parallel), word timings, joined with short pauses.

speak(beats, lang, workdir) → {"wav": path, "dur": s, "beats": [{"t0", "t1", "words": [{w, t0, t1}]}], "engine"}
Offline fallback when Microsoft's service fails: Piper (GitHub, EN/ES/PT; downloaded once into ~/.cache/piper_tts)
or Kokoro on the laptop (storysim's offline voice) — both have no word timings, so words are spread over the
sentence by length (captions stay in sync per sentence).
"""
import asyncio
import json
import os
import re
import subprocess
import tarfile
import urllib.request
import wave

VOICES = {"en": "en-GB-RyanNeural", "es": "es-ES-AlvaroNeural", "pt": "pt-BR-AntonioNeural", "id": "id-ID-ArdiNeural"}
RATE = {"en": "+12%", "es": "+10%", "pt": "+12%", "id": "+8%"}     # ES/PT/ID read faster: translations run longer
SR = 24000
GAP_BEAT, GAP_SECTION = .14, .38
PIPER_BIN = "https://github.com/rhasspy/piper/releases/download/2023.11.14-2/piper_linux_x86_64.tar.gz"
PIPER_VOICE = {"en": "https://github.com/rhasspy/piper/releases/download/v0.0.2/voice-en-us-lessac-medium.tar.gz",
               "es": "https://github.com/rhasspy/piper/releases/download/v0.0.2/voice-es-carlfm-x-low.tar.gz",
               "pt": "https://github.com/rhasspy/piper/releases/download/v0.0.2/voice-pt-br-edresson-low.tar.gz"}
PIPER_DIR = os.path.expanduser("~/.cache/piper_tts")


async def _edge_one(text, voice, rate, mp3):
    import edge_tts
    comm = edge_tts.Communicate(text, voice, rate=rate, boundary="WordBoundary")
    words = []
    with open(mp3, "wb") as f:
        async for ch in comm.stream():
            if ch.get("type") == "audio":
                f.write(ch["data"])
            elif ch.get("type") == "WordBoundary":
                words.append({"w": ch["text"], "t0": ch["offset"] / 1e7, "t1": (ch["offset"] + ch["duration"]) / 1e7})
    if os.path.getsize(mp3) == 0:
        raise RuntimeError("empty audio")
    return words


async def _edge_all(texts, voice, rate, workdir):
    sem = asyncio.Semaphore(6)

    async def one(i, t):
        async with sem:
            for attempt in range(3):
                try:
                    return await asyncio.wait_for(_edge_one(t, voice, rate, os.path.join(workdir, f"b{i}.mp3")), 45)
                except Exception:
                    if attempt == 2:
                        raise
                    await asyncio.sleep(1.5 * (attempt + 1))
    return await asyncio.gather(*[one(i, t) for i, t in enumerate(texts)])


def _to_wav(src, dst):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", dst], check=True)


def _wav_dur(p):
    with wave.open(p) as w:
        return w.getnframes() / w.getframerate()


def _trim(wav):
    """Cut leading/trailing silence edge-tts adds (keeps 40 ms) → returns the seconds cut at the start."""
    import numpy as np
    with wave.open(wav) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    loud = np.where(np.abs(a) > 500)[0]
    if not len(loud):
        return 0.0
    s, e_ = max(0, loud[0] - int(.04 * SR)), min(len(a), loud[-1] + int(.06 * SR))
    with wave.open(wav, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(a[s:e_].tobytes())
    return s / SR


def _spread(text, dur):
    """Word timings by length when the engine gives none."""
    ws = text.split()
    tot = sum(len(w) + 2 for w in ws) or 1
    t, out = 0.0, []
    for w in ws:
        d = dur * (len(w) + 2) / tot
        out.append({"w": w, "t0": t, "t1": t + d * .9})
        t += d
    return out


def _piper(text, lang, out_wav):
    os.makedirs(PIPER_DIR, exist_ok=True)
    binary = os.path.join(PIPER_DIR, "piper", "piper")
    if not os.path.exists(binary):
        tgz = os.path.join(PIPER_DIR, "piper.tgz")
        urllib.request.urlretrieve(PIPER_BIN, tgz)
        tarfile.open(tgz).extractall(PIPER_DIR)
    vdir = os.path.join(PIPER_DIR, f"voice_{lang}")
    if not os.path.isdir(vdir):
        if lang not in PIPER_VOICE:
            raise RuntimeError(f"no offline voice for {lang}")
        os.makedirs(vdir)
        tgz = os.path.join(PIPER_DIR, f"voice_{lang}.tgz")
        urllib.request.urlretrieve(PIPER_VOICE[lang], tgz)
        tarfile.open(tgz).extractall(vdir)
    model = next(os.path.join(vdir, f) for f in os.listdir(vdir) if f.endswith(".onnx"))
    raw = out_wav + ".raw.wav"
    subprocess.run([binary, "--model", model, "--output_file", raw], input=text.encode("utf-8"), check=True, capture_output=True)
    _to_wav(raw, out_wav)


def _kokoro(text, lang, out_wav):
    """Laptop: storysim's offline voice (Kokoro), if Newsdesk is next to this repo."""
    import sys
    here = os.path.dirname(os.path.abspath(__file__))       # repos/world_news/alerts/quick → Newsdesk/newsdesk/storysim
    root = os.environ.get("NEWSDESK_STORYSIM") or os.path.abspath(os.path.join(here, "..", "..", "..", "..", "newsdesk", "storysim"))
    if root not in sys.path:
        sys.path.insert(0, root)
    from storysim import offline_voice as OV
    OV.speak(text, lang, VOICES[lang], "+0%", out_wav, SR)


def speak(beats, lang, workdir, log=print):
    """beats: [{"say", "sec"}] in order. Writes workdir/voice.wav."""
    os.makedirs(workdir, exist_ok=True)
    texts = [clean_say(b["say"]) for b in beats]
    engine = "edge"
    try:
        words = asyncio.run(_edge_all(texts, VOICES[lang], RATE[lang], workdir))
        for i in range(len(texts)):
            _to_wav(os.path.join(workdir, f"b{i}.mp3"), os.path.join(workdir, f"b{i}.wav"))
    except Exception as ex:
        log(f"edge-tts failed ({type(ex).__name__}) — offline voice")
        words = []
        for i, t in enumerate(texts):
            out = os.path.join(workdir, f"b{i}.wav")
            try:
                _piper(t, lang, out)
                engine = "piper"
            except Exception:
                _kokoro(t, lang, out)
                engine = "kokoro"
            words.append(None)
    import numpy as np
    pieces, out_beats, t = [], [], 0.3
    pieces.append(np.zeros(int(.3 * SR), np.int16))
    for i, b in enumerate(beats):
        wav = os.path.join(workdir, f"b{i}.wav")
        cut = _trim(wav)
        d = _wav_dur(wav)
        ws = words[i] if words[i] else _spread(texts[i], d)
        ws = [{"w": x["w"], "t0": round(t + max(0, x["t0"] - cut), 3), "t1": round(t + max(0, x["t1"] - cut), 3)} for x in ws]
        out_beats.append({"t0": round(t, 3), "t1": round(t + d, 3), "words": ws})
        with wave.open(wav) as w:
            pieces.append(np.frombuffer(w.readframes(w.getnframes()), np.int16))
        t += d
        if i + 1 < len(beats):
            gap = GAP_SECTION if beats[i + 1].get("sec") != b.get("sec") else GAP_BEAT
            pieces.append(np.zeros(int(gap * SR), np.int16))
            t += gap
    allw = np.concatenate(pieces)
    out = os.path.join(workdir, "voice.wav")
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(allw.tobytes())
    res = {"wav": out, "dur": round(len(allw) / SR, 3), "beats": out_beats, "engine": engine}
    json.dump(res, open(os.path.join(workdir, "timing.json"), "w"), indent=0)
    return res


def clean_say(s):
    """What the voice reads: no markdown, no brackets."""
    s = re.sub(r"[*_#`\[\]]", "", str(s))
    return re.sub(r"\s+", " ", s).strip()
