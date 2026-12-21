"""vault.py — finished 🔁 Replicate videos wait here until Post / Post later / Cancel (21 Dec 2026).

A DRAFT release "rp-<id>" in the PRIVATE repo fervaldies/whatif-queue (the What If poster there only touches "ig-…"
releases). Body = the manifest (videos, titles, descriptions); assets = the videos. Both the GitHub render job and
the laptop listener put them here; the bot's post job takes them from here, posts, and deletes the release (so the
videos are really gone). No token or raw answer is ever logged.
"""
import json
import os
import urllib.error
import urllib.parse
import urllib.request

REPO = "fervaldies/whatif-queue"
API, UPLOADS = "https://api.github.com", "https://uploads.github.com"


def _call(token, method, url, data=None, ctype="application/json", accept="application/vnd.github+json", timeout=120):
    if isinstance(data, (dict, list)):
        data = json.dumps(data).encode()
    req = urllib.request.Request(url, data=data, method=method)
    req.add_unredirected_header("Authorization", f"Bearer {token}")   # not sent on to the storage redirect
    req.add_header("Accept", accept)
    req.add_header("User-Agent", "newsdesk-replicate")
    if data is not None:
        req.add_header("Content-Type", ctype)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read()
            return r.status, (json.loads(body) if body and accept.endswith("json") else body)
    except urllib.error.HTTPError as e:
        return e.code, {}


def tag(rid):
    return f"rp-{rid}"


def find(token, rid):
    st, rels = _call(token, "GET", f"{API}/repos/{REPO}/releases?per_page=100")
    if st != 200 or not isinstance(rels, list):
        return None
    return next((r for r in rels if r.get("draft") and r.get("name") == tag(rid)), None)


def put(token, rid, manifest, files, log=print):
    """(Re)place the release: manifest + files. Returns the release id. All or nothing."""
    old = find(token, rid)
    if old:
        delete(token, rid, old)
    st, rel = _call(token, "POST", f"{API}/repos/{REPO}/releases",
                    {"tag_name": tag(rid), "name": tag(rid), "draft": True,
                     "body": json.dumps(manifest, ensure_ascii=False)[:120000]})
    if st not in (200, 201):
        raise RuntimeError(f"GitHub didn't take the videos ({st})")
    try:
        for name, path in files.items():
            with open(path, "rb") as f:
                data = f.read()
            log(f"   ☁️ {name} ({len(data) / 1e6:.1f} MB)")
            s2, _ = _call(token, "POST", f"{UPLOADS}/repos/{REPO}/releases/{rel['id']}/assets?name={urllib.parse.quote(name)}",
                          data, ctype="application/octet-stream", timeout=900)
            if s2 not in (200, 201):
                raise RuntimeError(f"upload failed ({s2})")
    except Exception:
        _call(token, "DELETE", f"{API}/repos/{REPO}/releases/{rel['id']}")
        raise
    return rel["id"]


def manifest(token, rid):
    r = find(token, rid)
    return (json.loads(r.get("body") or "{}"), r) if r else (None, None)


def update_manifest(token, rid, m):
    r = find(token, rid)
    if r:
        _call(token, "PATCH", f"{API}/repos/{REPO}/releases/{r['id']}", {"body": json.dumps(m, ensure_ascii=False)[:120000]})


def download(token, rid, folder, only=None):
    """{name: local path}; only = names to fetch (default all)."""
    m, r = manifest(token, rid)
    if not r:
        raise RuntimeError("the videos are no longer stored (cancelled or already posted)")
    os.makedirs(folder, exist_ok=True)
    out = {}
    for a in r.get("assets") or []:
        if only is not None and a["name"] not in only:
            continue
        st, data = _call(token, "GET", f"{API}/repos/{REPO}/releases/assets/{a['id']}", accept="application/octet-stream",
                         timeout=600)
        if st != 200:
            raise RuntimeError(f"download failed ({st})")
        p = os.path.join(folder, a["name"])
        with open(p, "wb") as f:
            f.write(data)
        out[a["name"]] = p
    return out


def delete(token, rid, rel=None):
    r = rel or find(token, rid)
    if r:
        _call(token, "DELETE", f"{API}/repos/{REPO}/releases/{r['id']}")
        _call(token, "DELETE", f"{API}/repos/{REPO}/git/refs/tags/{tag(rid)}")
