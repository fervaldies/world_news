"""add_comment.py — one comment of ours on videos we already posted (a correction, for example). Started by hand: .github/workflows/add_comment.yml.
TEXT = the comment · POSTS = "youtube:<channel>:<video id> instagram:<channel>:<media id> facebook:<channel>:<video id>" · LANG = en|es.
A post that already has the same text is skipped, so a second run never comments twice. DRY=true only checks that each video can be read. No key is printed."""
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

GRAPH, YT = "https://graph.facebook.com/v25.0", "https://www.googleapis.com/youtube/v3"


def call(method, url, form=None, body=None, bearer=None):
    data = urllib.parse.urlencode(form).encode() if form else json.dumps(body).encode() if body else None
    h = {"Authorization": f"Bearer {bearer}"} if bearer else {}
    if body: h["Content-Type"] = "application/json"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=h, method=method), timeout=40) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        try: why = json.loads(e.read()).get("error", {})
        except Exception: why = {}
        raise RuntimeError(f"HTTP {e.code}: {re.sub(r'(EAA|ya29|1//)[^ ]+', '***', str(why.get('message') if isinstance(why, dict) else why))[:160]}") from None


def one(kind, ch, vid, text, lang, dry, env=os.environ, call=call):
    if kind == "youtube":
        ref = env[f"YT_{ch}_{lang}".upper()]
        tok = call("POST", "https://oauth2.googleapis.com/token", form={"client_id": env["YOUTUBE_CLIENT_ID"], "client_secret": env["YOUTUBE_CLIENT_SECRET"], "refresh_token": ref, "grant_type": "refresh_token"})["access_token"]
        got = call("GET", f"{YT}/commentThreads?" + urllib.parse.urlencode({"part": "snippet", "videoId": vid, "maxResults": 50, "textFormat": "plainText"}), bearer=tok).get("items", [])
        if any(q["snippet"]["topLevelComment"]["snippet"]["textDisplay"].strip() == text for q in got): return "already there"
        if dry: return "can be read"
        call("POST", f"{YT}/commentThreads?part=snippet", body={"snippet": {"videoId": vid, "topLevelComment": {"snippet": {"textOriginal": text}}}}, bearer=tok)
        return "done"
    tok = env["INSTAGRAM_TOKEN"]
    if kind == "facebook": tok = call("GET", f"{GRAPH}/{env[f'FB_{ch}_{lang}'.upper()]}?" + urllib.parse.urlencode({"fields": "access_token", "access_token": tok}))["access_token"]
    f = "text" if kind == "instagram" else "message"
    got = call("GET", f"{GRAPH}/{vid}/comments?" + urllib.parse.urlencode({"fields": f, "limit": 50, "access_token": tok})).get("data", [])
    if any((q.get(f) or "").strip() == text for q in got): return "already there"
    if dry: return "can be read"
    call("POST", f"{GRAPH}/{vid}/comments", form={"message": text, "access_token": tok})
    return "done"


def main(env=os.environ, call=call):
    text, lang, dry = " ".join(env.get("TEXT", "").split()), env.get("LANG_", "en"), env.get("DRY") != "false"
    P = [p.split(":") for p in env.get("POSTS", "").split()]
    if not 5 <= len(text) <= 400 or lang not in ("en", "es") or not P or len(P) > 9 or any(len(p) != 3 or p[0] not in ("youtube", "instagram", "facebook") or p[1] not in ("world", "australia", "europe") or not re.fullmatch(r"[\w-]{5,40}", p[2]) for p in P):
        print("❌ the text, the language or the list of videos is wrong: nothing done"); return 2
    bad = 0
    for kind, ch, vid in P:
        try: print(f"✅ {kind} {ch}: {one(kind, ch, vid, text, lang, dry, env, call)}")
        except Exception as e: bad += 1; print(f"❌ {kind} {ch}: {type(e).__name__} {e if isinstance(e, RuntimeError) else ''}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
