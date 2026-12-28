"""🎙️ Avatar video (28 Dec 2026): Fer types a topic or a news link → channels, languages, post by itself or show first → GitHub makes it with Fer's avatar and voice.
The order goes into the private news-metrics (branch alerts-state, avatar_orders/<id>.json) and starts news-runner/ask.yml with only its number: Claude Code writes on the Pro plan,
the usual avatar workflow draws it, and it comes back into this bot's list (🔁 Replicate code: posted at once, or a preview with buttons). The laptop isn't needed.
av:c:<channel> av:l:<language> toggles · av:go:now post by itself · av:go:ask show me first"""
import base64
import json
import re
import uuid

A = D = None                                       # alerts / desk modules, set by desk.py
MENU_TEXT = "🎙️ Avatar video"
CHS = (("world", "🌍 World"), ("australia", "🇦🇺 Australia"), ("europe", "🇪🇺 Europe"))
LANGS = (("en", "English"), ("es", "Spanish"))


def begin(st):
    D.start_flow(st, "avatar", step="topic")
    st["desk"]["step"] = "topic"
    D.ask_buttons("🎙️ What should the video be about?\nType the topic in your own words, or paste a news link (you can write something next to the link too).", [[("✖ Cancel", "x:cancel")]])
    return None


def rows(f):
    on = lambda k, L: "✅ " if k in L else "⬜ "
    return [[(on(k, f["channels"]) + n, f"av:c:{k}") for k, n in CHS], [(on(k, f["langs"]) + n, f"av:l:{k}") for k, n in LANGS],
            [("👀 Show me first", "av:go:ask"), ("🚀 Post by itself", "av:go:now")], [("✖ Cancel", "x:cancel")]]


def got_text(st, f, t):
    link = re.search(r"https?://\S+", t)
    topic = re.sub(r"\s+", " ", re.sub(r"https?://\S+", " ", t)).strip()
    if not link and len(topic) < 4:
        A.say("Please write a few words about the topic, or paste a news link.")
        return None
    f.update(step="options", topic=topic[:1200], link=link[0].replace("http://", "https://")[:600] if link else "", channels=["world"], langs=["en", "es"])
    D.ask_buttons(f"🎙️ {(topic or f['link'])[:300]}\n\nChoose the channels and languages, then how to post it.\nFor serious news, 👀 Show me first is safer: a program checks the numbers and names, but nobody looks at the photos.", rows(f))
    return None


def tap(st, parts, msg):
    f = D.flow(st)
    if not f or f.get("flow") != "avatar" or f.get("step") != "options":
        A.drop_buttons(msg)
        A.say("⌛ These buttons are old. Tap 🎙️ Avatar video to start again.")
        return None
    what, k = parts[1], parts[2]
    if what in ("c", "l"):
        names, key = (CHS, "channels") if what == "c" else (LANGS, "langs")
        if k in dict(names):
            f[key] = [q for q, _ in names if (q in f[key]) != (q == k)]
            D.edit_buttons(msg.get("message_id"), rows(f))
        return None
    if what != "go" or k not in ("now", "ask"):
        return None
    if not f["channels"] or not f["langs"]:
        A.say("Choose at least one channel and one language.")
        return None
    A.drop_buttons(msg)
    st.pop("desk", None)                                       # a second tap finds nothing: one order only
    i = uuid.uuid4().hex[:6]
    o = {"topic": f["topic"], "link": f["link"], "channels": f["channels"], "langs": f["langs"], "post": k, "t": A.iso()}
    try:
        A.gh("PUT", f"/repos/{A.STATE_REPO}/contents/avatar_orders/{i}.json", {"message": "[skip ci] avatar order", "branch": A.STATE_BRANCH, "content": base64.b64encode(json.dumps(o, ensure_ascii=False).encode()).decode()})
        A.gh("POST", f"/repos/{A.OWNER}/news-runner/actions/workflows/ask.yml/dispatches", {"ref": "main", "inputs": {"id": i}})
    except Exception as e:
        A.log(f"avatar video not started: {type(e).__name__}")
        A.say("⚠️ GitHub didn't start it, so nothing is being made. Please try again in a few minutes.")
        return None
    where = ", ".join(n for q, n in CHS if q in f["channels"]) + " · " + " + ".join(n for q, n in LANGS if q in f["langs"])
    A.say(f"🎙️ Started: {(f['topic'] or f['link'])[:200]}\n{where}\nClaude researches and writes it on GitHub, then it's drawn: about 1 to 1½ hours.\n"
          + ("🚀 It's posted by itself on YouTube, Instagram and Facebook when it's ready." if k == "now" else "👀 It comes here first. Nothing is posted until you tap Post."))
    return None
