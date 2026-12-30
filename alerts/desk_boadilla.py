"""🏰 Boadilla: a finished Hola Boadilla video arrives here; nothing is posted without Fer's tap.
tick() (every bot run): new videos → the chat with buttons; approved and due → starts boadilla_poster.yml.
bo:p:<id> post at the planned time · bo:n now · bo:t new text · bo:v change the video · bo:x skip
Ideas (found by news-runner/boadilla_ideas.yml, started from here three times a day): bo:im:<id> make it · bo:iu make it auto · bo:ic change · bo:is skip · bo:ia:- my own idea.
"Make it" starts news-runner/boadilla_video.yml; the finished video comes back here for the OK. The laptop isn't needed.
"Make it auto" (Fer, 30 Dec 2026): the finished video is shown already approved, with "Don't post it". Never for urgent ideas."""
import hashlib
import os
import re
import tempfile
from datetime import timedelta
from zoneinfo import ZoneInfo

import boadilla_queue as BQ

A = D = None                                       # alerts / desk modules, set by the caller
MENU_TEXT = "🏰 Boadilla"
MAD = ZoneInfo("Europe/Madrid")
DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
OPEN = ("new", "shown", "held")                    # may still be approved
LOOK = (8, 13, 18)                                 # Madrid hours when the official pages are read
KIND = {"finde": "Este finde", "cambia": "Qué está cambiando", "aviso": "Aviso", "sabias": "¿Sabías que…?", "datos": "Boadilla en datos",
        "pregunta": "Pregunta de un vecino", "nuevo": "Nuevo en Boadilla", "week": "This week (English)"}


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


def stop_rows(m):
    return [[("✖ Don't post it", f"bo:x:{m['id']}")]]


def card(m):
    src = "\n".join(f"· {s}" for s in m.get("sources") or [])
    return (f"🏰 {m['title']}\n🕒 Planned: {at(m)}\n📲 Instagram (reel + story), Facebook, YouTube and TikTok\n\n{m['caption']}"
            + (f"\n\n💬 First comment: {m['comment']}" if m.get("comment") else "") + (f"\n\nSources:\n{src}" if src else ""))


def is_auto(m, queue):
    """Fer tapped "Make it auto" for this one, it isn't urgent, and there is at least an hour left to stop it"""
    x = next((x for x in queue.ideas()[0]["ideas"] if x["id"] == m.get("idea")), None) if m.get("idea") else None
    return bool(x and x.get("auto") and not x.get("urgent") and BQ.when(m["when"]) - BQ.now() >= timedelta(hours=1))


def show(m, queue):
    """→ the new status when Telegram took it, or None"""
    with tempfile.TemporaryDirectory() as td:
        v = queue.download(m, m["video"], td)
        ok = os.path.getsize(v) < 49e6 and A.tg_file("sendVideo", "video", v, chat_id=A.CHAT, supports_streaming="true",
                                                    caption=f"🏰 {m['title']}"[:1000])
    text = card(m)
    if not ok:
        text = "⚠️ Telegram didn't take the video: look at it on the laptop before you approve.\n\n" + text
    for i in range(0, len(text), 3900):
        A.say(text[i:i + 3900])
    if ok and is_auto(m, queue):                   # a video Telegram couldn't show always waits for the OK
        return D.ask_buttons(f"⚡ Auto: it goes out {at(m)}: «{m['title'][:80]}»", stop_rows(m)) and "approved"
    return D.ask_buttons(f"Post «{m['title'][:80]}»?", rows(m)) and "shown"


def run(wf, **inputs):
    A.gh("POST", f"/repos/{A.OWNER}/news-runner/actions/workflows/{wf}/dispatches", {"ref": "main", **({"inputs": inputs} if inputs else {})})


def idea_rows(x, again=False):
    i = x["id"]
    first = [("🔁 Try again" if again else "🎬 Make it", f"bo:im:{i}")]
    if not x.get("urgent"):                        # an emergency is never posted without Fer's OK
        first.append(("⚡ Try again, auto" if again else "⚡ Make it auto", f"bo:iu:{i}"))
    return [first, [("✍️ Change", f"bo:ic:{i}"), ("✖ Skip", f"bo:is:{i}")]]


def idea_card(x):
    return (("🚨 " if x.get("urgent") else "💡 ") + f"{KIND.get(x['format'], x['format'])}: {x['title']}\n" + "\n".join(u for u in x["urls"][:6] if u.startswith("http")))[:3900]


def tick_ideas(st, queue):
    t = BQ.now().astimezone(MAD)
    key = f"{t:%Y-%m-%d} {max([h for h in LOOK if h <= t.hour], default=0)}"
    if t.hour >= LOOK[0] and st.get("boadilla_look") != key:
        st["boadilla_look"] = key                  # once per slot, also if it fails: the next one comes in 5 hours
        run("boadilla_ideas.yml")
    told = {}
    for x in queue.ideas()[0]["ideas"]:
        if x["status"] == "new" and D.ask_buttons(idea_card(x), idea_rows(x)):
            told[x["id"]] = {"status": "shown"}
        elif x["status"] == "making" and BQ.now() - BQ.when(x["at"]) > timedelta(hours=5):
            x.update(status="failed", why="GitHub never finished it")
            told[x["id"]] = {"status": "failed", "why": x["why"]}
        if x["status"] == "failed" and not x.get("told") and D.ask_buttons(
                f"✋ This video couldn't be made: «{x['title']}»\n{x.get('why') or ''}"[:3900], idea_rows(x, True)):
            told.setdefault(x["id"], {}).update(told=True)
    if told:
        queue.change_ideas(lambda d: [x.update(told[x["id"]]) for x in d["ideas"] if x["id"] in told and x["status"] in ("new", "making", "failed")])


def make(queue, i, auto=False, **extra):
    x = queue.set_idea(i, "making", told=False, auto=auto, **extra)      # auto is written every time: a video made again asks again
    try:
        run("boadilla_video.yml", id=i)
    except Exception as e:
        queue.set_idea(i, "failed", why=f"GitHub didn't start it ({type(e).__name__})", told=True)
        D.ask_buttons("⚠️ GitHub didn't start the video.", idea_rows(x, True))
        return
    A.say(f"🎬 Making it on GitHub, about 45 minutes: «{x['title']}»\n"
          + ("⚡ Auto: it comes here already approved, with a button to stop it." if auto else "It comes here for your OK before anything is posted."))


def tap_idea(st, act, i, msg):
    queue = q()
    if act == "ia":
        D.start_flow(st, "boadilla", step="ia", id="-")
        D.ask_buttons("💡 Send the idea in one message, with the link of the official page.\nA neighbour's real question: start with «Pregunta:».", [[("✖ Cancel", "x:cancel")]])
        return None
    x = next((x for x in queue.ideas()[0]["ideas"] if x["id"] == i), None)
    if not x or x["status"] not in ("new", "shown", "failed"):
        A.drop_buttons(msg)
        A.say("That idea was already handled.")
        return None
    if act == "ic":
        D.start_flow(st, "boadilla", step="ic", id=i)
        D.ask_buttons("✍️ What should be different? The video is made with your note.", [[("✖ Cancel", "x:cancel")]])
        return None
    A.drop_buttons(msg)
    if act == "is":
        queue.set_idea(i, "skipped")
        A.say(f"✖ Skipped: «{x['title']}»")
    elif act in ("im", "iu"):
        make(queue, i, auto=act == "iu" and not x.get("urgent"), **({"note": "Last time it failed because: " + x["why"][:400]} if x["status"] == "failed" and x.get("why") else {}))
    return None


def own_idea(queue, text):
    urls = re.findall(r"https://[^\s<>\"]+", text)[:6]
    title = re.sub(r"\s+", " ", re.sub(r"https?://\S+", " ", text)).strip()
    if not urls or len(title) < 8:
        A.say("I need a few words and at least one https:// link of the official page, because every fact is checked there. Nothing was started.")
        return
    ask = title.lower().startswith("pregunta:")
    title = title.split(":", 1)[1].strip() if ask else title
    i = hashlib.md5(f"{title}{A.iso()}".encode()).hexdigest()[:8]
    x = {"id": i, "title": title[:300], "urls": urls, "format": "pregunta" if ask else "cambia", "lang": "es", "status": "shown", "t": A.iso(), "mine": True,
         **({"asked": "asked by a neighbour, sent by the owner"} if ask else {})}
    queue.change_ideas(lambda d: d["ideas"].append(x))
    make(queue, i)


def tick(st):
    queue = q()
    try:
        tick_ideas(st, queue)
    except Exception as e:
        A.log(f"Boadilla ideas: {type(e).__name__}")
    items = queue.items()
    for m in items:
        try:
            if m["status"] == "new":
                s = show(m, queue)
                if s:
                    queue.save(m, s)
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
    queue = q()
    items = [m for m in queue.items() if m["status"] in OPEN + ("approved", "change")]
    L = queue.ideas()[0]["ideas"]
    for x in [x for x in L if x["status"] == "shown"][-5:]:
        D.ask_buttons(idea_card(x), idea_rows(x))
    for x in [x for x in L if x["status"] == "making"]:
        A.say(f"🎬 Being made on GitHub: «{x['title']}»")
    D.ask_buttons("🏰 Your own idea or a neighbour's question?", [[("💡 My idea", "bo:ia:-")]])
    if not items:
        A.say("🏰 No Boadilla videos are waiting.")
    for m in items[:8]:
        if m["status"] in OPEN:
            D.ask_buttons(f"⏳ Waiting for you: «{m['title']}» · {at(m)}", rows(m))
        elif m["status"] == "approved":
            D.ask_buttons(f"✅ Goes out {at(m)}: «{m['title']}»", stop_rows(m))
        else:
            A.say(f"🔧 To change: «{m['title']}»\n{m.get('note', '')}")
    return None


def tap(st, parts, msg):
    act, i = parts[1], parts[2]
    if act in ("im", "iu", "ic", "is", "ia"):
        return tap_idea(st, act, i, msg)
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
    if f["step"] in ("ic", "ia"):
        st.pop("desk", None)
        if f["step"] == "ia":
            own_idea(queue, text)
        elif any(x["id"] == f["id"] and x["status"] in ("new", "shown", "failed") for x in queue.ideas()[0]["ideas"]):
            make(queue, f["id"], note=text[:1500])
        else:
            A.say("That idea was already handled.")
        return None
    m = next((x for x in queue.items() if x["id"] == f["id"]), None)
    st.pop("desk", None)
    if not m or m["status"] not in OPEN:
        A.say("That video was already handled.")
        return None
    if f["step"] == "v":
        queue.save(m, "change", note=text[:1500])
        if m.get("idea") and any(x["id"] == m["idea"] for x in queue.ideas()[0]["ideas"]):     # made on GitHub: made again there
            make(queue, m["idea"], note=text[:1500])
            return None
        A.say("🔧 Noted. The video waits, and the new one will come here for your OK.")
        return None
    if len(text) > 2200:
        A.say(f"That text has {len(text)} characters and Instagram takes 2,200. Nothing was changed; tap ✍️ New text again.")
        return None
    queue.save(m, caption=text)
    A.say(card(m)[:3900])
    D.ask_buttons("Post it with the new text?", rows(m))
    return None
