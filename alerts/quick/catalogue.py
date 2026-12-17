"""catalogue.py — the ⚡ Quick explainer library as a Markdown section (added to claude_projects/ASSETS.md).

    python -m quick.catalogue            (from alerts/ — prints it)
storysim.catalogue appends this section when alerts/quick is on this computer, so ASSETS.md stays one file.
"""
import json
import os

from . import builder as B
from . import library as L
from . import objects as O


def markdown():
    lines = ["## ⚡ Quick explainer library (alerts/quick)", "",
             "Separate from the Story Simulator engine: code-drawn objects, visual types, flags, icons and maps used by",
             "the 9:16 Quick explainer reels (HyperFrames). A missing object: on GitHub the closest icon is used; on the",
             "laptop, draw it in quick/objects.py and regenerate this list.", ""]
    lines.append(f"**Objects** ({len(O.OBJECTS)}): " + ", ".join(f"`{k}`" for k in sorted(O.OBJECTS)))
    lines.append("")
    lines.append(f"**Object words that map to them** ({len(O.ALIASES)}): " +
                 ", ".join(f"{k}→{v}" for k, v in sorted(O.ALIASES.items())))
    lines.append("")
    lines.append(f"**Visual types** ({len(B.ELEMENTS) + 1}): " + ", ".join(f"`{k}`" for k in sorted(list(B.ELEMENTS) + ["map"])))
    lines.append("")
    try:
        flags = len(json.load(open(os.path.join(L.NM, "flag-icons", "country.json"))))
    except Exception:
        flags = 0
    try:
        icons = len(L.icon_index())
    except Exception:
        icons = 0
    lines.append(f"**Flags**: {flags} (flag-icons, MIT) · **Icons**: {icons} (Tabler, MIT — any plain word picks the closest) · "
                 f"**Map countries**: {len(L.maps()['countries'])} (Natural Earth, public domain) · **Cities for pins**: "
                 f"{len(L.cities())}")
    lines.append("")
    lines.append("**Moods** (beam colour): " + ", ".join(B.MOOD) + " · **Tones**: " + ", ".join(B.TONE))
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    print(markdown())
