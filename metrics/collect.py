"""Collects one channel's numbers here (public repo = free minutes) and saves them straight into the private news-metrics.
The collector itself stays in the private reels repo (reels/collect_metrics.py); this only starts it.

python metrics/collect.py <folder with collect_metrics.py>      WINDOW = auto | 7 days | 14 days | 30 days | 60 days | full history
auto = the last 30 days, and every post on the 1st of the month.
TEST = true: reads, saves nothing, and says how well it agrees with the day's saved file.
This repo's logs are public: nothing the collector prints is shown, only whether it worked. Its errors are in news-metrics, in the day's file."""
import contextlib
import io
import json
import os
import sys
import urllib.parse
import urllib.request

DAYS = 30


def youtube_login(C):
    """The collector asks YouTube with a key this repo doesn't have: the bot's own login reads the same public numbers.
    It is Hola Boadilla's login: with a channel's own one, YouTube would list that channel's private and scheduled videos too."""
    if os.environ.get("YOUTUBE_API_KEY") or not os.environ.get("YT_REFRESH_TOKEN"):
        return
    data = urllib.parse.urlencode({"client_id": os.environ["YT_CLIENT_ID"], "client_secret": os.environ["YT_CLIENT_SECRET"],
                                   "refresh_token": os.environ["YT_REFRESH_TOKEN"], "grant_type": "refresh_token"}).encode()
    with urllib.request.urlopen("https://oauth2.googleapis.com/token", data, timeout=30) as r:
        token = json.loads(r.read())["access_token"]
    real = C.http_json

    def ask(url, data=None, headers=None, **k):
        if url.startswith("https://www.googleapis.com/youtube/"):
            base, _, query = url.partition("?")
            url = base + "?" + urllib.parse.urlencode([q for q in urllib.parse.parse_qsl(query) if q[0] != "key"])
            headers = {**(headers or {}), "Authorization": f"Bearer {token}"}
        return real(url, data=data, headers=headers, **k)
    C.http_json = ask
    os.environ["YOUTUBE_API_KEY"] = "login"


def compare(new, old):
    """{platform: "97%"}: how many of the posts read now have the saved number of views, or up to 10 % (or 20 views) away from it"""
    out, old = {}, (old or {}).get("posts") or {}
    for name in ("instagram", "facebook", "youtube"):
        views = lambda d: next((v for k, v in (d or {}).items() if "view" in k or "play" in k), None)
        both = [(views(d), views(old[k])) for k, d in new["posts"].items() if k.startswith(name) and k in old]
        both = [(a, b) for a, b in both if a is not None and b is not None]
        if both:
            out[name] = f"{100 * sum(abs(a - b) <= max(20, .1 * b) for a, b in both) // len(both)}%"
    return out


def run(folder, window="auto"):
    sys.path.insert(0, os.path.abspath(folder))
    bad, same, test = [], {}, os.environ.get("TEST") == "true"
    sys.argv = ["collect_metrics.py", "--window", window or "auto"]
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        try:
            import collect_metrics as C
            C.DAILY_DAYS = DAYS                 # "auto" keeps the paused PT / ID accounts out; the private repos' own default is 7
            save = C.gh_put_file

            def put(path, obj, *a):             # the platform names of the day's errors, for the log; never their text
                for e in (obj.get("errors") or []) if isinstance(obj, dict) else []:
                    bad.append(next((p for p in ("instagram", "facebook", "youtube", "tiktok") if str(e).lower().startswith(p)), "other"))
                if not test:
                    return save(path, obj, *a)
                if path.startswith("metrics/channels/"):
                    same.update(compare(obj, C.gh_get_file(path)[0]))
            C.gh_put_file = put
            youtube_login(C)
            ok = C.main() is not False          # Australia and Europe return nothing and stop with exit 1
            C.collect_story_channels() if hasattr(C, "collect_story_channels") else None
            why = "" if ok else "every platform failed"
        except BaseException as e:              # the type only: a message could hold an address with a key in it
            ok, why = False, type(e).__name__
    print("collected" if ok else f"failed: {why}", "· problems:", {p: bad.count(p) for p in sorted(set(bad))} or "none")
    if test:
        print("test, nothing saved · posts read that agree with today's saved file:", same or "nothing to compare")
    return ok


if __name__ == "__main__":
    sys.exit(0 if run(sys.argv[1], os.environ.get("WINDOW")) else 1)
