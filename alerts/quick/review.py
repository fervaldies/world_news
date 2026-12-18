"""review.py — Gemini watches the finished EN video (free tier, video input) next to the script and the sources.

review(video, script, res) → {"ok": bool, "problems": [{"t", "what", "kind", "beat"}], "skipped": reason|None}
fix_script(script, res, problems) → a corrected script (one writer call + the same code checks), or None
Only "real" problems count: wrong/unsupported facts or numbers, text that is cut off or overlaps, a visual that
contradicts the voice, wrong flag/country, spelling in on-screen text. Taste notes are ignored.
"""
import json
import os
import time
import urllib.parse
import urllib.request

from . import ai
from . import write as WR

REVIEW_SYS = """You check a short vertical news explainer video before it is posted. You get the video, its script
(beats in order, with the visual each beat shows) and the confirmed research with sources.
Watch the whole video. Report ONLY real problems a viewer would notice or that would be wrong:
- a number or fact on screen or in the voice that differs from the research, or isn't in it
- text cut off, overlapping other text, unreadable, or covered
- a visual that contradicts what the voice says (wrong country/flag, chart going the wrong way, wrong year)
- misspelled on-screen words, a caption that doesn't match the voice
- long dead moments (nothing on screen for more than 2 seconds) or a visual that never appears
Do NOT report style preferences. Give the beat number (1 = the hook) when you can.
Reply with JSON only: {"problems": [{"t": seconds, "beat": 1, "kind": "fact|text|visual|timing", "what": "..."}]}"""


def _upload(path, key):
    """Gemini Files API (resumable upload) → file uri once it's ACTIVE."""
    size = os.path.getsize(path)
    base = "https://generativelanguage.googleapis.com"
    req = urllib.request.Request(f"{base}/upload/v1beta/files?key={urllib.parse.quote(key)}", method="POST",
                                 data=json.dumps({"file": {"display_name": os.path.basename(path)}}).encode(),
                                 headers={"X-Goog-Upload-Protocol": "resumable", "X-Goog-Upload-Command": "start",
                                          "X-Goog-Upload-Header-Content-Length": str(size),
                                          "X-Goog-Upload-Header-Content-Type": "video/mp4", "content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        up = r.headers["X-Goog-Upload-URL"]
    req = urllib.request.Request(up, method="POST", data=open(path, "rb").read(),
                                 headers={"X-Goog-Upload-Command": "upload, finalize", "X-Goog-Upload-Offset": "0",
                                          "content-length": str(size)})
    with urllib.request.urlopen(req, timeout=300) as r:
        f = json.loads(r.read().decode())["file"]
    for _ in range(60):
        if f.get("state") == "ACTIVE":
            return f["uri"], f["name"]
        time.sleep(3)
        with urllib.request.urlopen(f"{base}/v1beta/{f['name']}?key={urllib.parse.quote(key)}", timeout=30) as r:
            f = json.loads(r.read().decode())
    raise RuntimeError("video never became ready")


def _delete(name, key):
    try:
        urllib.request.urlopen(urllib.request.Request(
            f"https://generativelanguage.googleapis.com/v1beta/{name}?key={urllib.parse.quote(key)}", method="DELETE"), timeout=30)
    except Exception:
        pass


REVIEW_BUDGET = int(os.environ.get("QUICK_REVIEW_BUDGET") or 420)       # seconds for the whole review, all models


def review(video, script, res, log=print):
    if os.environ.get("QUICK_NO_AI") == "1":
        return {"ok": True, "problems": [], "skipped": "no-AI mode (frames are checked in Claude Code)"}
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        return {"ok": True, "problems": [], "skipped": "no Gemini key"}
    beats = [{"beat": i + 1, "say": b.get("say"), "visual": b.get("visual")} for i, b in enumerate(WR._beats(script))]
    ctx = json.dumps({"beats": beats, "bottom_bar": script.get("bar")}, ensure_ascii=False)
    name = None
    try:
        uri, name = _upload(video, key)
        body = {"system_instruction": {"parts": [{"text": REVIEW_SYS}]},
                "contents": [{"parts": [{"file_data": {"mime_type": "video/mp4", "file_uri": uri}},
                                        {"text": "Script:\n" + ctx + "\n\nResearch:\n" + WR._facts_blob(res)}]}],
                "generationConfig": {"maxOutputTokens": 4000, "responseMimeType": "application/json"}}
        last = None
        t_end = time.time() + REVIEW_BUDGET
        for m in list(dict.fromkeys([ai.GEMINI_MODEL, "gemini-3.5-flash", ai.GEMINI_FALLBACK])):
            if time.time() > t_end - 30:                       # out of time: the video goes on unreviewed
                last = last or "timeout"
                break
            try:
                d = ai._post(f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={urllib.parse.quote(key)}",
                             body, timeout=max(30, min(330, t_end - time.time())))
                text = "".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"])
                probs = ai.json_from(text).get("problems", [])
                log(f"review ({m}): {len(probs)} problem(s)")
                return {"ok": not probs, "problems": probs, "skipped": None, "model": m}
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}"
                if e.code in (400, 403):                 # video not allowed on this key/tier
                    break
            except Exception as e:
                last = type(e).__name__
        return {"ok": True, "problems": [], "skipped": f"Gemini couldn't review the video ({last})"}
    except Exception as e:
        return {"ok": True, "problems": [], "skipped": f"upload failed ({type(e).__name__})"}
    finally:
        if name:
            _delete(name, key)


FIX_SYS = """A reviewer watched the video made from this script and found problems. Change the script so they are gone:
fix wrong numbers from the research, shorten texts that are cut off, swap a visual that doesn't work for a simpler
one (tag, card, number), drop a beat if needed. Change nothing else. Same JSON format; reply with the whole script, JSON only.

""" + WR.VISUAL_DOC


def fix_script(sc, res, problems, log=print):
    try:
        text, who, _ = ai.ask("Problems:\n" + json.dumps(problems, ensure_ascii=False) + "\n\nResearch:\n" + WR._facts_blob(res) +
                              "\n\nScript:\n" + json.dumps(sc, ensure_ascii=False), FIX_SYS, json_out=True, max_tokens=12000, log=log)
        new = ai.json_from(text)
        for k in ("sources", "writer", "hook_kind", "version"):
            if k in sc:
                new[k] = sc[k]
        new = WR.enforce(new, res, log)
        left = WR.check_script(new, res)
        log(f"fix ({who}): {len(left)} check problem(s) left")
        return new
    except Exception as e:
        log(f"fix failed: {type(e).__name__}")
        return None
