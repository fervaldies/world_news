"""
record_drive.py — 🎥 Record: the Google Drive folder "Newsdesk Record", read by a service account.

Fer shares the folder with the service account (Editor). The bot lists new videos in it about every 10 minutes,
the post job downloads them, and processed files go to the "done" subfolder. Only google-auth is needed (JWT
signing); the HTTP calls use urllib. Secret: GDRIVE_SERVICE_ACCOUNT_JSON (the key file's JSON). Optional
variable: RECORD_DRIVE_FOLDER_ID (otherwise the folder is found by its name). Nothing here is printed.
"""
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://www.googleapis.com/drive/v3"
FOLDER_NAME = os.environ.get("RECORD_DRIVE_FOLDER_NAME") or "Newsdesk Record"
FOLDER_MIME = "application/vnd.google-apps.folder"
_TOK = {}


def configured():
    return bool(os.environ.get("GDRIVE_SERVICE_ACCOUNT_JSON", "").strip())


def token():
    if _TOK.get("exp", 0) > time.time() + 60:
        return _TOK["tok"]
    from google.auth import crypt, jwt
    info = json.loads(os.environ["GDRIVE_SERVICE_ACCOUNT_JSON"])
    now = int(time.time())
    assertion = jwt.encode(crypt.RSASigner.from_service_account_info(info), {
        "iss": info["client_email"], "scope": "https://www.googleapis.com/auth/drive",
        "aud": info.get("token_uri") or "https://oauth2.googleapis.com/token", "iat": now, "exp": now + 3600})
    body = urllib.parse.urlencode({"grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
                                   "assertion": assertion.decode() if isinstance(assertion, bytes) else assertion}).encode()
    req = urllib.request.Request(info.get("token_uri") or "https://oauth2.googleapis.com/token", data=body,
                                 headers={"Content-Type": "application/x-www-form-urlencoded"})
    with urllib.request.urlopen(req, timeout=30) as r:
        d = json.loads(r.read())
    _TOK.update(tok=d["access_token"], exp=time.time() + int(d.get("expires_in", 3600)))
    return _TOK["tok"]


def call(method, path, params=None, body=None):
    url = f"{API}/{path}" + ("?" + urllib.parse.urlencode(params) if params else "")
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={
        "Authorization": f"Bearer {token()}", **({"Content-Type": "application/json"} if data else {})})
    with urllib.request.urlopen(req, timeout=60) as r:
        raw = r.read()
    return json.loads(raw) if raw else {}


def _q(s):
    return s.replace("\\", "\\\\").replace("'", "\\'")


def folder_id():
    fid = os.environ.get("RECORD_DRIVE_FOLDER_ID", "").strip()
    if fid:
        return fid
    if _TOK.get("folder"):
        return _TOK["folder"]
    r = call("GET", "files", {"q": f"name='{_q(FOLDER_NAME)}' and mimeType='{FOLDER_MIME}' and trashed=false",
                              "fields": "files(id,name,createdTime)", "orderBy": "createdTime",
                              "supportsAllDrives": "true", "includeItemsFromAllDrives": "true"})
    files = r.get("files") or []
    if not files:
        raise LookupError(f"the folder “{FOLDER_NAME}” isn't shared with the service account")
    _TOK["folder"] = files[0]["id"]
    return _TOK["folder"]


def new_videos(seen=()):
    """Videos in the folder (not in done/), oldest first: [{id, name, size, mimeType, createdTime}]."""
    fid = folder_id()
    r = call("GET", "files", {"q": f"'{fid}' in parents and trashed=false and mimeType != '{FOLDER_MIME}'",
                              "fields": "files(id,name,size,mimeType,createdTime)", "orderBy": "createdTime",
                              "pageSize": "50", "supportsAllDrives": "true", "includeItemsFromAllDrives": "true"})
    out = []
    for f in r.get("files") or []:
        if f["id"] in seen:
            continue
        if (f.get("mimeType") or "").startswith("video/") or f["name"].lower().rsplit(".", 1)[-1] in (
                "mp4", "mov", "webm", "mkv", "m4v", "3gp"):
            out.append(f)
    return out


def done_folder():
    fid = folder_id()
    r = call("GET", "files", {"q": f"'{fid}' in parents and name='done' and mimeType='{FOLDER_MIME}' and trashed=false",
                              "fields": "files(id)", "supportsAllDrives": "true", "includeItemsFromAllDrives": "true"})
    if r.get("files"):
        return r["files"][0]["id"]
    return call("POST", "files", {"fields": "id", "supportsAllDrives": "true"},
                {"name": "done", "mimeType": FOLDER_MIME, "parents": [fid]})["id"]


def download(file_id, path):
    req = urllib.request.Request(f"{API}/files/{file_id}?alt=media&supportsAllDrives=true",
                                 headers={"Authorization": f"Bearer {token()}"})
    with urllib.request.urlopen(req, timeout=600) as r, open(path, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    return path


def move_to_done(file_id):
    """Moves a processed file into done/. Returns True, or False if Drive refused (it stays marked as seen)."""
    try:
        call("PATCH", f"files/{file_id}", {"addParents": done_folder(), "removeParents": folder_id(),
                                           "supportsAllDrives": "true", "fields": "id"}, {})
        return True
    except Exception:
        return False
