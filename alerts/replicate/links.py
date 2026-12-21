"""links.py — find reel links in a message and clean them (🔁 Replicate, 21 Dec 2026).

Kept: instagram.com/reel/<id>, /reels/<id>, /p/<id>; youtube.com/shorts/<id>, youtu.be/<id>; tiktok.com/@user/video/<id>
and the short vm./vt.tiktok.com links. 🎬 Long (21 Dec 2026): youtube.com/watch?v=<id>, /live/<id> and youtu.be/<id>
with long=True → ("youtube_long", https://www.youtube.com/watch?v=<id>, id). Tracking parameters (igsh=, si=, utm_*, …) and #fragments are removed.
"""
import re
import urllib.parse

_FIND = re.compile(r"https?://[^\s<>\"']+", re.I)
_IG = re.compile(r"^(?:www\.)?instagram\.com$", re.I)
_YT = re.compile(r"^(?:www\.|m\.)?youtube\.com$", re.I)


def clean(url, long=False):
    """(platform, clean_url, media_id) or None when it isn't a reel link. A youtube.com/watch link is always a long
    video; youtu.be/<id> is a Short unless long=True (sent with the 🎬 Long video button)."""
    url = url.strip().rstrip(").,;!?»”'\"")
    try:
        u = urllib.parse.urlparse(url)
    except ValueError:
        return None
    host, parts = u.netloc.lower().split(":")[0], [p for p in u.path.split("/") if p]
    if _IG.match(host):
        # /reel/ID · /reels/ID · /p/ID · /<user>/reel/ID (new share links)
        for i, p in enumerate(parts[:-1]):
            if p in ("reel", "reels", "p", "tv") and re.fullmatch(r"[A-Za-z0-9_-]{5,}", parts[i + 1]):
                kind = "p" if p == "p" else "reel"
                return "instagram", f"https://www.instagram.com/{kind}/{parts[i + 1]}/", parts[i + 1]
        return None
    if _YT.match(host) and len(parts) >= 2 and parts[0] == "shorts":
        return "youtube", f"https://www.youtube.com/shorts/{parts[1]}", parts[1]
    if _YT.match(host) and parts == ["watch"]:
        v = (urllib.parse.parse_qs(u.query).get("v") or [""])[0]
        if re.fullmatch(r"[A-Za-z0-9_-]{11}", v):
            return "youtube_long", f"https://www.youtube.com/watch?v={v}", v
        return None
    if _YT.match(host) and len(parts) >= 2 and parts[0] == "live" and re.fullmatch(r"[A-Za-z0-9_-]{11}", parts[1]):
        return "youtube_long", f"https://www.youtube.com/watch?v={parts[1]}", parts[1]
    if host == "youtu.be" and parts:
        if long:
            return "youtube_long", f"https://www.youtube.com/watch?v={parts[0]}", parts[0]
        return "youtube", f"https://www.youtube.com/shorts/{parts[0]}", parts[0]
    if host.endswith("tiktok.com"):
        if len(parts) >= 3 and parts[0].startswith("@") and parts[1] == "video" and parts[2].isdigit():
            return "tiktok", f"https://www.tiktok.com/{parts[0]}/video/{parts[2]}", parts[2]
        if host in ("vm.tiktok.com", "vt.tiktok.com") and parts:
            return "tiktok", f"https://{host}/{parts[0]}/", parts[0]
        if len(parts) >= 2 and parts[0] == "t":
            return "tiktok", f"https://www.tiktok.com/t/{parts[1]}/", parts[1]
    return None


def find(text, long=False):
    """The first reel link in a message → (platform, clean_url, media_id) or None."""
    for m in _FIND.finditer(text or ""):
        got = clean(m.group(0), long)
        if got:
            return got
    return None
