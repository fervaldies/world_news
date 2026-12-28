"""🏰 Boadilla: a finished Hola Boadilla video arrives here; nothing is posted without Fer's tap.
tick() (every bot run): new videos → the chat with buttons; approved and due → starts boadilla_poster.yml.
bo:p:<id> post at the planned time · bo:n now · bo:t new text · bo:v change the video · bo:x skip"""
import os
import tempfile
from datetime import timedelta
from zoneinfo import ZoneInfo

import boadilla_queue as BQ

A = D = None                                       # alerts / desk modules, set by the caller
MENU_TEXT = "🏰 Boadilla"
MAD = ZoneInfo("Europe/Madrid")
DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
OPEN = ("new", "shown", "held")                    # may still be approved


def q():
    return BQ.Queue(A.PAT)


def at(m):
    t = BQ.when(m["when"]).astimezone(MAD)
    return f"{DAYS[t.weekday()]} {t.day}/{t.month} {t:%H:%M} (Madrid)"


def past(m):
    return BQ.when(m["when"]) <= BQ.now()


def rows(m):
    i = m["id"]
    first = [("🚀 Post now", f"bo:n:{i}")]
    if not past(m):
        first.insert(0, (f"✅ Post {at(m).replace(' (Madrid)', '')}", f"bo:p:{i}"))
    return [first, [("✍️ New text", f"bo:t:{i}"), ("🔧 Change video", f"bo:v:{i}"), ("✖ Skip", f"bo:x:{i}")]]


def card(m):
    src = "\n".join(f"· {s}" for s in m.get("sources") or [])
    return (f"🏰 {m['title']}\n🕒 Planned: {at(m)}\n📲 Instagram (reel + story) and Facebook\n\n{m['caption']}"
            + (f"\n\n💬 First comment: {m['comment']}" if m.get("comment") else "") + (f"\n\nSources:\n{src}" if src else ""))


def show(m, queue):
    with tempfile.TemporaryDirectory() as td:
        v = queue.download(m, m["video"], td)
        ok = os.path.getsize(v) < 49e6 and A.tg_file("sendVideo", "video", v, chat_id=A.CHAT, supports_streaming="true",
                                                    caption=f"🏰 {m['title']}"[:1000])
    text = card(m)
    if not ok:
        text = "⚠️ Telegram didn't take the video: look at it on the laptop before you approve.\n\n" + text
    for i in range(0, len(text), 3900):
        A.say(text[i:i + 3900])
    return D.ask_buttons(f"Post «{m['title'][:80]}»?", rows(m))


def tick(st):
    queue = q()
    items = queue.items()
    for m in items:
        try:
            if m["status"] == "new" and show(m, queue):
                queue.save(m, "shown")
            elif m["status"] == "held" and not m.get("told") and D.ask_buttons(
                    f"✋ NOT posted: «{m['title']}»\n{m.get('why', '')}\nCheck the source. Post it anyway?",
                    [[("🚀 Post anyway", f"bo:n:{m['id']}"), ("✖ Skip", f"bo:x:{m['id']}")]]):
                queue.save(m, told=True)
        except Exception as e:
            A.log(f"Boadilla {m['id']}: {type(e).__name__}")
    if any(m["status"] in ("approved", "posting") and past(m) for m in items):
        start_poster(st)


def start_poster(st):
    k = st.get("boadilla_kick")
    if not k or A.now() - A.parse_iso(k) >= timedelta(minutes=9):
        A.gh("POST", f"/repos/{A.OWNER}/world_news/actions/workflows/boadilla_poster.yml/dispatches", {"ref": "main"})
        st["boadilla_kick"] = A.iso()


def begin(st):
    st.pop("desk", None)
    items = [m for m in q().items() if m["status"] in OPEN + ("approved", "change")]
    if not items:
        A.say("🏰 No Boadilla videos are waiting.")
    for m in items[:8]:
        if m["status"] in OPEN:
            D.ask_buttons(f"⏳ Waiting for you: «{m['title']}» · {at(m)}", rows(m))
        elif m["status"] == "approved":
            D.ask_buttons(f"✅ Goes out {at(m)}: «{m['title']}»", [[("✖ Don't post it", f"bo:x:{m['id']}")]])
        else:
            A.say(f"🔧 To change on the laptop: «{m['title']}»\n{m.get('note', '')}")
    return None


def tap(st, parts, msg):
    act, i = parts[1], parts[2]
    queue = q()
    m = next((x for x in queue.items() if x["id"] == i), None)
    if not m or m["status"] not in OPEN + (("approved",) if act == "x" else ()):
        A.drop_buttons(msg)
        A.say("That video was already handled.")
        return None
    if act == "p" and past(m):
        A.drop_buttons(msg)
        D.ask_buttons(f"The planned time has passed for «{m['title']}».", rows(m))
        return None
    if act in ("t", "v"):
        D.start_flow(st, "boadilla", step=act, id=i)
        D.ask_buttons("✍️ Send the whole new text for the post." if act == "t" else "🔧 What should change in the video?",
                      [[("✖ Cancel", "x:cancel")]])
        return None
    if act == "x":
        queue.save(m, "skipped")
        A.say(f"✖ Skipped, it won't be posted: «{m['title']}»")
    elif act == "p":
        queue.save(m, "approved")
        A.say(f"✅ It goes out {at(m)}: «{m['title']}»")
    elif act == "n":
        anyway = m["status"] == "held"
        queue.save(m, "approved", when=BQ.now().strftime("%Y-%m-%dT%H:%M:%SZ"), **({"checks": []} if anyway else {}))
        st.pop("boadilla_kick", None)
        try:
            start_poster(st)
            A.say(f"🚀 Posting now (about 5 min): «{m['title']}»")
        except Exception:
            A.say(f"🚀 Approved, it goes out in the next hour: «{m['title']}»")
    A.drop_buttons(msg)
    return None


def got_text(st, f, text):
    queue = q()
    m = next((x for x in queue.items() if x["id"] == f["id"]), None)
    st.pop("desk", None)
    if not m or m["status"] not in OPEN:
        A.say("That video was already handled.")
        return None
    if f["step"] == "v":
        queue.save(m, "change", note=text[:1500])
        A.say("🔧 Noted. The video waits, and the new one will come here for your OK.")
        return None
    if len(text) > 2200:
        A.say(f"That text has {len(text)} characters and Instagram takes 2,200. Nothing was changed; tap ✍️ New text again.")
        return None
    queue.save(m, caption=text)
    A.say(card(m)[:3900])
    D.ask_buttons("Post it with the new text?", rows(m))
    return None
