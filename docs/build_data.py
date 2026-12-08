"""Generate web/vocabulary-data.js from data/embeddings/metadata.csv.

Run from anywhere:  python web/build_data.py
Produces a plain <script>-loadable file so index.html works over file://
without a server (fetch() of local JSON is blocked by CORS on file://).
"""

import csv
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
METADATA = BASE_DIR / "data" / "embeddings" / "metadata.csv"
OUT = Path(__file__).resolve().parent / "vocabulary-data.js"

LEVEL_ORDER = ["A1", "A2", "B1", "B2", "C1", "C2"]

words = []
with METADATA.open(encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):
        phrase = (row.get("phrase") or "").strip()
        level = (row.get("level") or "").strip()
        main = (row.get("main_category") or "").strip()
        sub = (row.get("sub_category") or "").strip()
        if phrase:
            words.append({"p": phrase, "l": level, "m": main, "s": sub})


def sort_key(w):
    return (w["m"], w["s"], LEVEL_ORDER.index(w["l"]) if w["l"] in LEVEL_ORDER else 99, w["p"].lower())


words.sort(key=sort_key)

main_categories = sorted({w["m"] for w in words if w["m"]})
sub_categories = {}
for w in words:
    if w["m"] and w["s"]:
        sub_categories.setdefault(w["m"], set()).add(w["s"])
sub_categories = {k: sorted(v) for k, v in sorted(sub_categories.items())}

payload = {
    "levels": LEVEL_ORDER,
    "mainCategories": main_categories,
    "subCategories": sub_categories,
    "words": words,
}

with OUT.open("w", encoding="utf-8") as f:
    f.write("window.VOCAB_DATA = ")
    json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    f.write(";\n")

print(f"Wrote {len(words)} words / {len(main_categories)} main categories -> {OUT}")
