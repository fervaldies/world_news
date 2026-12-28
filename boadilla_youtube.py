"""One Hola Boadilla video → YouTube Shorts. Started by boadilla_poster.py in the uploader's folder, for yt_limit.py (the daily limits, never a second copy).
python boadilla_youtube.py <job.json: video_path, title, caption, lang>      ends with 75 = a daily limit, nothing uploaded"""
import json
import os
import re
import sys

sys.path.insert(0, os.getcwd())
import yt_limit  # noqa: E402

yt_limit.NO_RECORDS = tuple(yt_limit.NO_RECORDS) + ("boadilla",)      # no post records in the news metrics: counted in the shared daily list instead


def client():
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    c = Credentials(token=None, refresh_token=os.environ["YOUTUBE_REFRESH_TOKEN"], client_id=os.environ["YOUTUBE_CLIENT_ID"],
                    client_secret=os.environ["YOUTUBE_CLIENT_SECRET"], token_uri="https://oauth2.googleapis.com/token")
    c.refresh(Request())
    return build("youtube", "v3", credentials=c, cache_discovery=False)


def body(m):
    clean = lambda s: s.replace("<", "").replace(">", "")             # YouTube refuses these two signs
    title = clean(m["title"]).strip()[:91].rstrip()
    return {"snippet": {"title": title + " #Shorts", "description": clean(m["caption"])[:4900], "categoryId": "25",
                        "tags": [t for t in dict.fromkeys(re.findall(r"#(\w+)", m["caption"]) + ["Boadilla del Monte", "Madrid"])][:12],
                        "defaultLanguage": m["lang"], "defaultAudioLanguage": m["lang"]},
            "status": {"privacyStatus": "public", "selfDeclaredMadeForKids": False}}


def main():
    with open(sys.argv[1], encoding="utf-8") as f:
        m = json.load(f)
    yt = client()
    ch = (yt.channels().list(part="id", mine=True).execute().get("items") or [{}])[0].get("id")
    if ch != os.environ["CHANNEL_ID"]:                                # never a Boadilla video on another of Fer's channels
        sys.exit("WRONG CHANNEL")
    b = body(m)
    old = yt_limit._find(yt, b["snippet"]["title"], yt_limit.datetime.now(yt_limit.timezone.utc) - yt_limit.timedelta(days=60))
    print("YOUTUBE ID", old or yt_limit.upload(yt, b, m["video_path"], "boadilla", m["lang"])["id"])


if __name__ == "__main__":
    main()
