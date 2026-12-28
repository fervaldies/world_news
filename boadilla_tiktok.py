"""One Hola Boadilla video → TikTok through Buffer's free plan. Started by boadilla_poster.py in the folder that holds whatif-queue's buffer_api.py.
python boadilla_tiktok.py <job.json: video_path, caption>      One video a day on this account: on a full day it waits in Buffer for the next free day, 19:30 in Madrid.
Never tried again by itself: Buffer may already have it. Only the account "holaboadilla"; always with TikTok's "AI-generated" label."""
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

sys.path.insert(0, os.getcwd())
from buffer_api import Buffer, BufferError, parse  # noqa: E402

NAME, MAD, ROOM = "holaboadilla", ZoneInfo("Europe/Madrid"), 10


def words(caption):
    """TikTok through Buffer takes 5 hashtags"""
    n = [0]

    def f(m):
        n[0] += 1
        return m[0] if n[0] <= 5 else ""
    return re.sub(r"[ \t]+\n", "\n", re.sub(r"#\w+", f, caption)).strip()[:2150]


def free(busy, now):
    """None = now; else the next day without a video"""
    days = {d.astimezone(MAD).date() for d in busy}
    t = now.astimezone(MAD)
    if t.date() not in days:
        return None
    for n in range(1, 30):
        d = t.date() + timedelta(days=n)
        if d not in days:
            return datetime(d.year, d.month, d.day, 19, 30, tzinfo=MAD)


def main():
    with open(sys.argv[1], encoding="utf-8") as f:
        m = json.load(f)
    b = Buffer(os.environ["BUFFER_API_KEY"])
    c = [c for c in b.channels() if c["service"] == "tiktok" and c["name"].lstrip("@").lower() == NAME]
    if len(c) != 1 or c[0]["isDisconnected"] or c[0]["isLocked"]:
        sys.exit("RECONNECT")
    c, now = c[0], datetime.now(timezone.utc)
    wait = b.posts(c["org"], [c["id"]], ["scheduled", "sending"])
    sent = b.posts(c["org"], [c["id"]], ["sent"], since=now - timedelta(days=2))
    if len(wait) >= ROOM:
        sys.exit("FULL")
    due = free([parse(p.get("sentAt") or p.get("dueAt") or p["createdAt"]) for p in wait + sent], now)
    asset = b.upload(m["video_path"], c["org"], log=lambda *a: None)
    print("SENDING", flush=True)
    i = b.create(c["id"], words(m["caption"]), asset, due, 1500, True)
    print("TIKTOK ID", i, flush=True)
    if due:
        return print("WAITS", f"{due:%d/%m %H:%M}")
    for _ in range(20):
        time.sleep(12)
        try:
            p = b.post(i)
        except BufferError:
            continue
        if p["status"] == "sent":
            return print("LINK", p.get("externalLink") or "")
        if p["status"] == "error":
            return print("REFUSED", str((p.get("error") or {}).get("message"))[:200])


if __name__ == "__main__":
    main()
