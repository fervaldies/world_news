"""Stage 36: post a Story Simulator video to Instagram with the caption EXACTLY as Newsdesk wrote it.

Run from the reels repo (cwd), like upload_instagram.py:
    python <newsdesk>/newsdesk/ig_story.py VIDEO CAPTION_FILE LANG [--trial]

It uses the repo's own upload_instagram.py for the upload (same cover, trial reels, records, story share) but skips its
news header, news hashtags and news comment, which are for the daily news reels. The repo script isn't changed.
"""
import os
import sys

COMMENT = {
    "en": "What would YOU do? Tell us below 👇",
    "es": "¿Y tú qué harías? Cuéntanoslo aquí abajo 👇",
    "pt": "E você, o que faria? Conta aqui embaixo 👇",
    "id": "Kalau kamu, apa yang akan kamu lakukan? Tulis di bawah 👇",
}
COMMENT_MOT = {
    "en": "Type 💪 if you needed this today.",
    "es": "Escribe 💪 si lo necesitabas hoy.",
    "pt": "Escreva 💪 se você precisava disso hoje.",
    "id": "Ketik 💪 kalau kamu butuh ini hari ini.",
}


COMMENT_QUOTE = {                                     # stage 42
    "en": "Who would you send this to? 💬",
    "es": "¿A quién se lo enviarías? 💬",
    "pt": "Para quem você mandaria isso? 💬",
    "id": "Kamu mau kirim ini ke siapa? 💬",
}


def main(argv):
    args = [a for a in argv if not a.startswith("--")]
    video, cap_path, lang = args[0], args[1], (args[2] if len(args) > 2 else "en")
    trial = "--trial" in argv
    sys.path.insert(0, os.getcwd())
    import upload_instagram as U
    caption = open(cap_path, encoding="utf-8").read().strip()[:2200]
    meta = U.load_video_meta(cap_path) or {}
    base = COMMENT_MOT if meta.get("story_kind") == "motivate" else COMMENT_QUOTE if meta.get("story_kind") == "quote" \
        else COMMENT
    comment = (meta.get("comment") or "").strip() or base.get(lang, base["en"])
    U.COMMENT_EN = U.COMMENT_ES = comment                 # the repo picks one of these by language
    for k in ("COMMENT_PT", "COMMENT_ID"):
        if hasattr(U, k):
            setattr(U, k, comment)
    U.upload_to_instagram(video, caption, lang, trial=trial, caption_path=cap_path)


if __name__ == "__main__":
    main(sys.argv[1:])
