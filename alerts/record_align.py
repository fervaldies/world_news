"""
record_align.py — 🎥 Record subtitles timed on the real audio (18 Dec 2026).

Fer reads a known script, so the words are known: only WHEN each word is said has to be found.

    clean = normalize(src, out)            one clean copy of the take: constant 30 fps, timestamps from 0, the sound
                                           resampled to the video's clock (gaps from ⏸ / ▶ filled with silence).
                                           Everything after (timing, layout, burning) uses this file.
    heard = transcribe(clean, lang)        faster-whisper, language set, NO script prompt (a prompt makes Whisper
                                           "hear" script lines that weren't said when the sound is unclear)
    words, info = timed_words(clean, lang, script, heard)
                                           what was really said = the script, except where the transcript clearly
                                           differs (a word added, skipped or changed → what was said); then forced
                                           alignment of that text to the sound (stable-ts align, word by word)
    report = check(video, words, lang)     transcribes the FINISHED video again and compares when each word is heard
                                           with when its subtitle shows; stretches off by more than 0.3 s are listed
Public-log rule: nothing here prints what was said.
"""
import difflib
import os
import re
import subprocess

import record_video as RV

FPS = 30
MAX_OFF = 0.3                     # seconds a subtitle may be early / late
_MODELS = {}


# ── 1. one clean copy of the take ────────────────────────────────────────────
def normalize(src, out, log=None):
    cmd = ["ffmpeg", "-y", "-v", "error", "-fflags", "+genpts+igndts", "-i", src, "-map", "0:v:0", "-map", "0:a:0?",
           "-vf", f"setpts=PTS-STARTPTS,fps={FPS}", "-af", "aresample=48000:async=1:first_pts=0,asetpts=PTS-STARTPTS",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", "-g", str(FPS),
           "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if log:
        with open(log, "a") as f:
            f.write(f"\n$ ffmpeg (normalise take) rc={r.returncode}\n{r.stderr[-1500:]}\n")
    if r.returncode != 0 or not os.path.exists(out):
        raise RuntimeError("couldn't normalise the take: " + r.stderr[-300:])
    return out


def av_info(src):
    """Start times and durations of the video and sound (to spot a take whose sound and picture don't line up)."""
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,start_time,duration,avg_frame_rate,"
                        "r_frame_rate", "-of", "json", src], capture_output=True, text=True)
    import json
    out = {}
    for s in (json.loads(r.stdout or "{}").get("streams") or []):
        k = s.get("codec_type")
        if k in ("video", "audio") and k not in out:
            out[k] = {x: s.get(x) for x in ("start_time", "duration", "avg_frame_rate", "r_frame_rate")}
    return out


# ── 2. what was heard ────────────────────────────────────────────────────────
def model(name=None):
    import stable_whisper
    name = name or os.environ.get("RECORD_WHISPER_MODEL") or "small"
    if name not in _MODELS:
        _MODELS[name] = stable_whisper.load_faster_whisper(name, device="cpu", compute_type="int8")
    return _MODELS[name]


def wav16(src, work):
    wav = os.path.join(work, "_rec_audio16.wav")
    RV.extract_audio(src, wav)
    return wav


def hotwords(script):
    """Only the script's names and numbers as a hint (never whole sentences: those get "heard" when unclear)."""
    return " ".join(sorted({t.strip(".,;:?!¿¡\"'()") for t in str(script).split()
                            if re.search(r"\d", t) or t[:1].isupper()}))[:300] or None


def transcribe(src, lang, work=".", script=""):
    """[{w, s, e, p}] heard, no script prompt (names and numbers as hot words). lang None → detected (returned too)."""
    wav = wav16(src, work)
    try:
        fw = model()
        segs, info = getattr(fw, "transcribe_original", fw.transcribe)(RV.wav_array(wav), language=lang, word_timestamps=True, vad_filter=True,
                                   beam_size=5, condition_on_previous_text=False, temperature=[0.0, 0.2, 0.4],
                                   hotwords=hotwords(script) if script else None)
        words = [{"w": w.word.strip(), "s": round(w.start, 3), "e": round(w.end, 3), "p": round(w.probability, 3)}
                 for sg in segs for w in (sg.words or []) if w.word.strip()]
        return words, (lang or info.language)
    finally:
        os.path.exists(wav) and os.remove(wav)


# ── 3. what was really said, then forced alignment ───────────────────────────
def _similar(a, b):
    return difflib.SequenceMatcher(None, " ".join(a), " ".join(b)).ratio()


def _keep_script(tok, prev=""):
    """Script words whose spelling always wins over what Whisper wrote: numbers, and names (a capital letter that
    doesn't just start a sentence)."""
    if re.search(r"\d", tok):
        return True
    return tok[:1].isupper() and len(RV.norm(tok)) > 2 and bool(prev) and not re.search(r"[.?!:¿¡]$", prev)


def _merge_replace(s_, h_, hp, prevs):
    """A stretch where script and transcript differ → (tokens, change or None). Each script word is matched in order
    to a heard word that sounds like it (or, for a number or a name, to the heard word in its place); matched words
    keep the script's spelling, heard words with no match are what was added or said instead."""
    sn, hn = [RV.norm(x) for x in s_], [RV.norm(x) for x in h_]
    if sum(hp or [1.0]) / max(1, len(hp)) < 0.6:                  # unsure hearing: the script stays
        return list(s_), None
    out, j0, matched = [], 0, 0
    for i, tok in enumerate(s_):
        best = None
        for j in range(j0, len(h_)):
            r = difflib.SequenceMatcher(None, sn[i], hn[j]).ratio()
            key = _keep_script(tok, prevs[i])
            if r >= 0.75 or (key and (r >= 0.3 or (re.search(r"\d", tok) and not re.search(r"\d", hn[j])))):
                best = j
                break
        if best is None:
            continue                                                 # this script word wasn't said
        out += h_[j0:best] + [tok]
        j0 = best + 1
        matched += 1
    out += h_[j0:]
    if matched == len(s_) == len(h_):
        return out, None
    return out, {"script": " ".join(s_), "said": " ".join(out)}


def said_text(script, heard):
    """The script's words, except where the transcript clearly differs. Returns (tokens, info)."""
    sc = RV.script_tokens(script)
    if not sc:
        return [w["w"] for w in heard], {"coverage": 0.0, "changes": [], "used": "transcript"}
    if not heard:
        return sc, {"coverage": 0.0, "changes": [], "used": "script (nothing heard)"}
    a, b = [RV.norm(x) for x in sc], [RV.norm(w["w"]) for w in heard]
    ops = difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
    same = sum(i2 - i1 for op, i1, i2, _, _ in ops if op == "equal")
    cov = same / max(1, len(sc))
    if cov < 0.5:                                  # the transcript is unreliable: trust the script
        return sc, {"coverage": round(cov, 2), "changes": [], "used": "script (transcript unreliable)"}
    out, changes = [], []
    for op, i1, i2, j1, j2 in ops:
        s_, h_ = sc[i1:i2], [w["w"] for w in heard[j1:j2]]
        hp = [w.get("p", 1.0) for w in heard[j1:j2]]
        if op == "equal":
            out += s_
        elif op == "replace":
            toks, ch = _merge_replace(s_, h_, hp, [sc[k - 1] if k else "" for k in range(i1, i2)])
            out += toks
            if ch:
                changes.append(ch)
        elif op == "insert":                                       # heard, not in the script (added)
            if min(hp) >= 0.5 and any(len(RV.norm(x)) > 1 for x in h_):
                out += h_
                changes.append({"script": "", "said": " ".join(h_)})
        elif op == "delete":                                       # in the script, not heard (skipped)
            if i2 - i1 <= 3 and not any(_keep_script(x, sc[k - 1] if k else "") for k, x in enumerate(s_, i1)):
                changes.append({"script": " ".join(s_), "said": ""})
            else:                                                  # a longer stretch not heard: keep it (unclear audio)
                out += s_
    starts = {t for k, t in enumerate(sc) if k == 0 or re.search(r"[.?!:]$", sc[k - 1])}
    names = {t for k, t in enumerate(sc) if _keep_script(t, sc[k - 1] if k else "")}
    lower = {RV.norm(w["w"]) for w in heard if w["w"][:1].islower()}       # Whisper wrote it small: not a name
    for k in range(1, len(out)):                   # "and Major retailers" → "and major retailers"
        t = out[k]
        if (t[:1].isupper() and t in starts and t not in names and not re.search(r"[.?!:]$", out[k - 1])
                and RV.norm(t) in lower):
            out[k] = t[:1].lower() + t[1:]
    return out, {"coverage": round(cov, 2), "changes": changes, "used": "script + transcript"}


def repair(words, heard):
    """Where the forced alignment squeezed words together (3+ words under 0.09 s each) or put a word > 0.6 s away from
    where the transcript heard the same word, the heard times are used; words in between are spread evenly."""
    a, b = [RV.norm(w["w"]) for w in words], [RV.norm(w["w"]) for w in heard]
    ref = {}
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            for k in range(i2 - i1):
                ref[i1 + k] = heard[j1 + k]
    bad = set()
    n = len(words)
    i = 0
    while i < n:                                                     # squeezed runs
        j = i
        while j < n and words[j]["e"] - words[j]["s"] < 0.09:
            j += 1
        if j - i >= 3:
            bad.update(range(i, j))
        i = max(j, i + 1)
    for i, h in ref.items():
        if abs(words[i]["s"] - h["s"]) > 0.6:
            bad.add(i)
    if not bad:
        return words, 0
    out = [dict(w) for w in words]
    for i in sorted(bad):
        if i in ref:
            out[i]["s"], out[i]["e"] = ref[i]["s"], ref[i]["e"]
    i = 0
    while i < n:                                                     # bad words with no heard time: spread them
        if i in bad and i not in ref:
            j = i
            while j < n and j in bad and j not in ref:
                j += 1
            t0 = out[i - 1]["e"] if i > 0 else 0.0
            t1 = out[j]["s"] if j < n else t0 + 0.3 * (j - i)
            step = max(0.05, (t1 - t0) / (j - i))
            for k in range(i, j):
                out[k]["s"], out[k]["e"] = round(t0 + step * (k - i), 3), round(t0 + step * (k - i + 1), 3)
            i = j
        else:
            i += 1
    for i in range(1, n):
        out[i]["s"] = max(out[i]["s"], out[i - 1]["s"] + 0.02)
        out[i - 1]["e"] = min(max(out[i - 1]["e"], out[i - 1]["s"] + 0.05), out[i]["s"])
    return out, len(bad)


def align_words(src, lang, tokens, work="."):
    """Forced alignment of the known words to the sound → [{w, s, e}] with the tokens' own spelling."""
    wav = wav16(src, work)
    try:
        res = model().align(wav, " ".join(tokens), language=lang, original_split=False, verbose=None)
    finally:
        os.path.exists(wav) and os.remove(wav)
    got = [w for w in res.all_words() if w.word.strip()]
    a, b = [RV.norm(t) for t in tokens], [RV.norm(w.word) for w in got]
    out = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            out += [{"w": tokens[i1 + k], "s": round(got[j1 + k].start, 3), "e": round(got[j1 + k].end, 3)}
                    for k in range(i2 - i1)]
        elif op == "replace" and j2 > j1:          # the aligner split / joined words differently: share the span
            s0, e0 = got[j1].start, got[j2 - 1].end
            lens = [max(1, len(x)) for x in a[i1:i2]]
            t = s0
            for k, ln in enumerate(lens):
                d = (e0 - s0) * ln / sum(lens)
                out.append({"w": tokens[i1 + k], "s": round(t, 3), "e": round(t + d, 3)})
                t += d
    out.sort(key=lambda w: w["s"])
    for i in range(1, len(out)):                   # never overlapping, never going back
        out[i]["s"] = max(out[i]["s"], out[i - 1]["s"] + 0.02)
        out[i - 1]["e"] = min(max(out[i - 1]["e"], out[i - 1]["s"] + 0.05), out[i]["s"])
    return out


def timed_words(src, lang, script, heard, work="."):
    tokens, info = said_text(script, heard)
    words = align_words(src, lang, tokens, work)
    words, info["repaired"] = repair(words, heard)
    info["words"] = len(words)
    return words, info


# ── 4. the automatic check on the finished video ─────────────────────────────
def check(video, words, lang, work=".", script=""):
    """Hears the finished video again and compares each subtitle word's start with when it's heard.
    → {"ok", "matched", "median", "p90", "off": [(t0, t1, mean_offset)], "first_issue"}. Offset > 0 = subtitle late."""
    heard, _ = transcribe(video, lang, work, script)
    a, b = [RV.norm(w["w"]) for w in words], [RV.norm(w["w"]) for w in heard]
    pairs = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            pairs += [(words[i1 + k], heard[j1 + k]) for k in range(i2 - i1) if len(a[i1 + k]) > 1]
    d = [round(w["s"] - h["s"], 3) for w, h in pairs]
    off, run = [], []
    for (w, h), x in zip(pairs, d):                # a stretch: 3+ words in a row off by > MAX_OFF the same way
        if abs(x) > MAX_OFF and (not run or (x > 0) == (run[-1][1] > 0)):
            run.append((w["s"], x))
        else:
            if len(run) >= 3:
                off.append((run[0][0], run[-1][0], round(sum(y for _, y in run) / len(run), 2)))
            run = [(w["s"], x)] if abs(x) > MAX_OFF else []
    if len(run) >= 3:
        off.append((run[0][0], run[-1][0], round(sum(y for _, y in run) / len(run), 2)))
    ad = sorted(abs(x) for x in d)
    cov = len(pairs) / max(1, len([x for x in a if len(x) > 1]))
    rep = {"matched": len(pairs), "coverage": round(cov, 2),
           "median": round(ad[len(ad) // 2], 3) if ad else None,
           "p90": round(ad[int(len(ad) * 0.9)], 3) if ad else None, "off": off}
    rep["heard_cov"] = round(len(pairs) / max(1, len([x for x in b if len(x) > 1])), 2)   # speech with no subtitle?
    rep["ok"] = bool(ad) and cov >= 0.6 and rep["heard_cov"] >= 0.6 and not off
    return rep


def check_text(rep):
    """One line for the preview message."""
    if rep is None:
        return "⚠️ Subtitle timing not checked"
    if rep["ok"]:
        return f"✅ Subtitle timing checked: {rep['matched']} words heard, typical gap {rep['median']:.2f} s"
    if rep.get("heard_cov", 1) < 0.6:
        return (f"⚠️ Subtitle check: only {int(rep['heard_cov'] * 100)} % of what you say has a subtitle — "
                "look at the subtitles before posting")
    if rep.get("coverage", 0) < 0.6:
        return (f"⚠️ Subtitle check: only {int(rep.get('coverage', 0) * 100)} % of the subtitle words could be heard "
                "again — look at the subtitles before posting")
    parts = [f"{int(t0 // 60)}:{t0 % 60:04.1f}–{int(t1 // 60)}:{t1 % 60:04.1f} "
             f"({abs(m):.1f} s {'late' if m > 0 else 'early'})" for t0, t1, m in rep["off"][:4]]
    return "⚠️ Subtitles off by more than 0.3 s at " + ", ".join(parts) + " — check before posting"


def fix_from_check(words, video, lang, work="."):
    """Moves subtitle words that the re-hearing places > MAX_OFF elsewhere, in stretches of 3+ (whisper's word
    times on the finished video). Returns (new_words, moved)."""
    heard, _ = transcribe(video, lang, work)
    a, b = [RV.norm(w["w"]) for w in words], [RV.norm(w["w"]) for w in heard]
    new = [dict(w) for w in words]
    moved = 0
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "equal" or i2 - i1 < 3:
            continue
        for k in range(i2 - i1):
            w, h = new[i1 + k], heard[j1 + k]
            if abs(w["s"] - h["s"]) > MAX_OFF:
                w["s"], w["e"] = h["s"], max(h["e"], h["s"] + 0.05)
                moved += 1
    new.sort(key=lambda w: w["s"])
    return new, moved
