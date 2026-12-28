#!/usr/bin/env python3
"""Read only: can our Meta key see the Hola Boadilla page and its Instagram account? Posts nothing, changes nothing in Meta.
The public log says only yes/no; the two account numbers go to the private repo whatif-queue (boadilla_accounts.json)."""
import base64
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request

GRAPH = "https://graph.facebook.com/v25.0/me/accounts?"
OUT = "https://api.github.com/repos/fervaldies/whatif-queue/contents/boadilla_accounts.json"


def get(url, method="GET", data=None, headers=None):
    r = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    with urllib.request.urlopen(r, timeout=60) as f:
        return json.loads(f.read())


def main():
    pages, after = [], None
    try:
        for _ in range(5):                               # never the default fields: they would include page keys
            q = {"fields": "id,name,username,tasks,instagram_business_account{id,username}", "limit": "100", "access_token": os.environ["INSTAGRAM_TOKEN"]}
            d = get(GRAPH + urllib.parse.urlencode({**q, **({"after": after} if after else {})}))
            pages += d.get("data") or []
            after = ((d.get("paging") or {}).get("cursors") or {}).get("after") if (d.get("paging") or {}).get("next") else None
            if not after:
                break
    except urllib.error.HTTPError as e:
        print(f"Meta answered {e.code}: nothing checked")
        raise SystemExit(1)
    norm = lambda s: re.sub(r"[^a-z]", "", (s or "").lower())
    ig = lambda p: p.get("instagram_business_account") or {}
    hit = [p for p in pages if "holaboadilla" in (norm(p.get("name")), norm(p.get("username")), norm(ig(p).get("username")))]
    p = hit[0] if len(hit) == 1 else {}
    print(f"Pages the key can see: {len(pages)}\nHola Boadilla page: {'yes' if p else 'no' if not hit else 'more than one'}")
    print(f"May post on it: {'yes' if 'CREATE_CONTENT' in (p.get('tasks') or []) else 'no'}")
    print(f"Instagram holaboadilla connected: {'yes' if norm(ig(p).get('username')) == 'holaboadilla' else 'no'}")
    if p:
        h = {"Authorization": f"Bearer {os.environ['GH_PAT']}", "Accept": "application/vnd.github+json"}
        body = {"message": "Hola Boadilla account numbers", "content": base64.b64encode(json.dumps({"page": p["id"], "instagram": ig(p).get("id")}).encode()).decode()}
        try:
            body["sha"] = get(OUT, headers=h)["sha"]
        except urllib.error.HTTPError:
            pass
        get(OUT, "PUT", json.dumps(body).encode(), h)
        print("Numbers saved in the private repo")


if __name__ == "__main__":
    main()
