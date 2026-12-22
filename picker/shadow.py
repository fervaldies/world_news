"""The new picker beside the old one. NOTHING IS POSTED and no news file is changed: one Telegram message + a small result file."""
import json, os, re, sys, urllib.parse, urllib.request
from datetime import datetime, timezone
import yaml
import choose, shortlist
NAME = {"world": ("🌍 World", "world_news"), "australia": ("🇦🇺 Australia", "aus_news"), "europe": ("🇪🇺 Europe", "europe_news")}


def old5(repo, now):
    u = f"https://raw.githubusercontent.com/fervaldies/{repo}/main/{now:%A}NewsEN.yml"
    try:
        d = yaml.safe_load(urllib.request.urlopen(u, timeout=20).read()) or {}
        return [n["title"] for n in d["news"]] if str(d.get("date"))[:10] == f"{now:%Y-%m-%d}" else ["(today's file isn't there yet)"]
    except Exception as e:
        return [f"(not read: {str(e)[:40]})"]


def telegram(text):
    bot, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not (bot and chat):
        print("--- Telegram message (no key here, so only printed) ---\n" + text)
        return
    try:
        urllib.request.urlopen(f"https://api.telegram.org/bot{bot}/sendMessage", timeout=20,
                               data=urllib.parse.urlencode({"chat_id": chat, "text": text[:4000], "disable_web_page_preview": "true"}).encode())
    except Exception as e:
        print(f"Telegram: {type(e).__name__}")                       # the address holds the key: never print it


def main(out, folder, model, end=None):
    now = end or datetime.now(timezone.utc)
    sl = os.path.join(out, "shortlist.json")
    os.makedirs(out, exist_ok=True)
    try:
        shortlist.main(now, folder, model, sl)
        d = json.load(open(sl))
        if d["stats"]["articles"] < 3000:
            raise ValueError(f"only {d['stats']['articles']} trusted articles today")
    except Exception as e:
        telegram(f"🧪 News picker test: the news sources didn't answer well today ({str(e)[:80]}). The normal news isn't affected.")
        return 1
    res, msg = {}, [f"🧪 News picker test {now:%d %b} (nothing posted)"]
    for ch, (name, repo) in NAME.items():
        res[ch], how = choose.channel(ch, d["lists"])
        old = old5(repo, now)
        msg.append(f"\n{name}\nOLD\n" + "\n".join(f"· {t[:85]}" for t in old) + f"\nNEW ({how})\n" +
                   "\n".join(f"· {re.sub(r'^.[^]]*. ', '', s['titles'][0])[:85]} ({s['outlets']} outlets)" for s in res[ch]["en"]))
        res[ch]["old"] = old
    if d["missing_files"]:
        msg.append(f"\n⚠️ {d['missing_files']} source files missing")
    json.dump({"date": f"{now:%Y-%m-%d}", "missing_files": d["missing_files"], "stats": d["stats"], "picks": res}, open(os.path.join(out, f"picks_{now:%Y%m%d}.json"), "w"), ensure_ascii=False, indent=1)
    telegram("\n".join(msg))
    return 0


if __name__ == "__main__":
    a = sys.argv
    sys.exit(main(a[1], a[2], a[3], datetime.strptime(a[4], "%Y%m%d%H%M").replace(tzinfo=timezone.utc) if len(a) > 4 else None))
