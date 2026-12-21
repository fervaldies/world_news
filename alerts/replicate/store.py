"""store.py — the 🔁 Replicate inbox, settings and watchlist in the PRIVATE news-metrics repo, branch alerts-state.

  replicate/inbox/<YYYY-MM-DD>_<id>.json   one per reel I sent (status: new → choosing → github | laptop | rendering →
                                           preview → post_queued → posted | skipped | failed; waiting_claude)
  replicate/settings.json                  daily limits, digest hour, … (Fer can edit it)
  replicate/watchlist.json                 the 🔥 Viral accounts per group (Fer can edit it, or ➕ Watch @account)
  replicate/medians.json                   cached per-account medians for the digest (one Graph call per account a day)
Used by the bot (GitHub) and by the laptop listener (Newsdesk). The token is passed in, never logged; only ids and
statuses are ever printed.
"""
import base64
import json
import urllib.error
import urllib.request

REPO = "fervaldies/news-metrics"
BRANCH = "alerts-state"
DIR = "replicate"

DEFAULT_SETTINGS = {"news_per_day": 2, "whatif_per_day": 1, "digest_hour_sydney": 8, "digest": True,
                    "laptop_wait_ask_h": 12, "laptop_job_min": 90, "long_per_day": 1, "long_job_min": 240, "digest_news": 5, "digest_whatif": 3,
                    "min_lift": 2.0}
ACTIVE = ("new", "asking", "choosing", "github", "laptop", "rendering", "preview", "post_queued", "posting",
          "waiting_claude", "post_approved")


class Store:
    def __init__(self, token, repo=REPO, branch=BRANCH, opener=None):
        self.token, self.repo, self.branch = token, repo, branch
        self._open = opener or urllib.request.urlopen
        self.sha = {}

    def _call(self, method, path, body=None, accept="application/vnd.github+json"):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(f"https://api.github.com/repos/{self.repo}/contents/{path}"
                                     + (f"?ref={self.branch}" if method == "GET" else ""), data=data, method=method,
                                     headers={"Authorization": f"token {self.token}", "Accept": accept,
                                              "User-Agent": "newsdesk-replicate",
                                              **({"Content-Type": "application/json"} if data else {})})
        with self._open(req, timeout=60) as r:
            raw = r.read()
        return json.loads(raw) if raw and accept.endswith("json") else raw

    def get(self, path, default=None):
        try:
            d = self._call("GET", path)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return default
            raise
        if isinstance(d, list):                       # a folder
            return d
        self.sha[path] = d["sha"]
        raw = base64.b64decode(d.get("content") or "").decode("utf-8")
        if not raw.strip() and d.get("size"):
            raw = self._call("GET", path, accept="application/vnd.github.raw").decode("utf-8")
        return json.loads(raw)

    def put(self, path, obj, msg=None):
        body = {"message": msg or f"[skip ci] replicate {path.rsplit('/', 1)[-1]}", "branch": self.branch,
                "content": base64.b64encode(json.dumps(obj, ensure_ascii=False, indent=1).encode()).decode()}
        for attempt in range(3):
            if path in self.sha:
                body["sha"] = self.sha[path]
            try:
                self.sha[path] = self._call("PUT", path, body)["content"]["sha"]
                return True
            except urllib.error.HTTPError as e:
                if e.code in (409, 422) and attempt < 2:       # someone else wrote it: take their sha
                    try:
                        self.sha[path] = self._call("GET", path)["sha"]
                    except urllib.error.HTTPError:
                        self.sha.pop(path, None)
                    continue
                raise
        return False

    # ── inbox ──
    def inbox_list(self):
        """[(name, path)] of every inbox file (one API call)."""
        d = self.get(f"{DIR}/inbox", [])
        return sorted([(x["name"], x["path"]) for x in d if x.get("name", "").endswith(".json")]) if isinstance(d, list) else []

    def item(self, rid):
        """an inbox item by id (the file name ends in _<id>.json)."""
        for name, path in self.inbox_list():
            if name.endswith(f"_{rid}.json"):
                it = self.get(path)
                if it is not None:
                    it["_path"] = path
                return it
        return None

    def save(self, it):
        path = it.get("_path") or f"{DIR}/inbox/{it['created'][:10]}_{it['id']}.json"
        it["_path"] = path
        return self.put(path, {k: v for k, v in it.items() if not k.startswith("_")},
                        f"[skip ci] replicate {it['id']} {it.get('status', '')}")

    def settings(self):
        s = self.get(f"{DIR}/settings.json")
        if s is None:
            s = dict(DEFAULT_SETTINGS)
            self.put(f"{DIR}/settings.json", s, "[skip ci] replicate settings (defaults)")
        return {**DEFAULT_SETTINGS, **s}
