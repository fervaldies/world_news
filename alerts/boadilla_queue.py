"""Hola Boadilla's waiting list: one DRAFT release "bo-<id>" per video in the PRIVATE repo whatif-queue.
Body = manifest JSON, assets = the video (+ cover). The What If poster only reads "ig-…", so they don't mix.
status: new → shown (in Telegram) → approved → posting → posted | held | failed | change | skipped
The same file is used by the bot (alerts/), the poster and the laptop. Only ids and statuses are printed: the logs are public."""
import json
import os
import urllib.error
import urllib.request
from datetime import datetime, timezone

REPO = os.environ.get("BOADILLA_QUEUE_REPO", "fervaldies/whatif-queue")
API = "https://api.github.com"


def now():
    return datetime.now(timezone.utc)


def when(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


class Queue:
    def __init__(self, token):
        self.token = token

    def call(self, method, url, data=None, ctype="application/json", accept="application/vnd.github+json"):
        if isinstance(data, dict):
            data = json.dumps(data, ensure_ascii=False).encode()
        r = urllib.request.Request(url if url.startswith("http") else API + url, data=data, method=method)
        r.add_unredirected_header("Authorization", f"Bearer {self.token}")      # not sent on to the download redirect
        r.add_header("Accept", accept)
        if data is not None:
            r.add_header("Content-Type", ctype)
        with urllib.request.urlopen(r, timeout=300) as f:
            b = f.read()
        return b if accept.endswith("octet-stream") else (json.loads(b) if b else {})

    def items(self):
        out, page = [], 1
        while True:
            rels = self.call("GET", f"/repos/{REPO}/releases?per_page=100&page={page}")
            for r in rels:
                if r.get("draft") and str(r.get("name") or "").startswith("bo-"):
                    try:
                        out.append(self._item(r))
                    except (ValueError, KeyError):
                        print(f"⚠️ {r['name']}: unreadable, left alone")
            if len(rels) < 100:
                return sorted(out, key=lambda m: m["when"])
            page += 1

    @staticmethod
    def _item(r):
        m = json.loads(r["body"])
        when(m["when"])
        m.update(_rel=r["id"], _assets={a["name"]: a["id"] for a in r.get("assets") or []})
        return m

    def fresh(self, m):
        """the entry as it is now: another job may have changed it"""
        return self._item(self.call("GET", f"/repos/{REPO}/releases/{m['_rel']}"))

    def save(self, m, status=None, **extra):
        if status:
            m["status"] = status
            m.setdefault("history", []).append([now().strftime("%Y-%m-%dT%H:%M:%SZ"), status])
        m.update(extra)
        body = json.dumps({k: v for k, v in m.items() if not k.startswith("_")}, ensure_ascii=False)
        self.call("PATCH", f"/repos/{REPO}/releases/{m['_rel']}", {"body": body})
        print(f"Boadilla {m['id']}: {m['status']}")

    def download(self, m, name, folder):
        path = os.path.join(folder, os.path.basename(name))
        with open(path, "wb") as f:
            f.write(self.call("GET", f"/repos/{REPO}/releases/assets/{m['_assets'][name]}", accept="application/octet-stream"))
        return path

    def add(self, m, files):
        r = self.call("POST", f"/repos/{REPO}/releases", {"tag_name": f"bo-{m['id']}", "name": f"up-{m['id']}", "draft": True,
                                                          "body": json.dumps(m, ensure_ascii=False)})
        for f in files:
            up = r["upload_url"].split("{")[0] + "?name=" + os.path.basename(f)
            with open(f, "rb") as h:
                self.call("POST", up, h.read(), "application/octet-stream")
        self.call("PATCH", f"/repos/{REPO}/releases/{r['id']}", {"name": f"bo-{m['id']}"})     # visible only when complete
        return r["id"]
