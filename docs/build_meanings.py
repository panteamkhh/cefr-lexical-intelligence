"""Chunked, resumable build of Persian meanings from a reliable translator.

The dataset has ~15,000 phrases (~150,000 chars). Free MyMemory was low quality
and rate-limited, so this pipeline is chunk-based and uses a reputable MT API
(Google Cloud Translation v2 or Azure/Microsoft Translator). Results are cached
per 1,000-phrase chunk, so a run is resumable and you can inspect/verify chunk
by chunk before merging into the site.

Commands
--------
  python docs/build_meanings.py prepare
      Split all unique phrases into docs/meanings-chunks/chunk_0001.txt ...
      (1,000 phrases per file) + manifest.json. Idempotent.

  python docs/build_meanings.py translate --provider google
  python docs/build_meanings.py translate --provider azure
      Translate every chunk that has no .fa.json yet. Resumable.

  python docs/build_meanings.py merge
      Combine all chunk_XXXX.fa.json into docs/meanings-fa.js.

  python docs/build_meanings.py all --provider google
      prepare + translate + merge.

API keys (env vars, never written to disk / committed)
  Google : GOOGLE_TRANSLATE_API_KEY   (free tier 500,000 chars / month)
  Azure  : AZURE_TRANSLATOR_KEY  [, AZURE_TRANSLATOR_REGION]
           (free tier 2,000,000 chars / month)
"""

import argparse
import csv
import html
import json
import os
import sys
import time
import urllib.parse
import urllib.request
import concurrent.futures
from pathlib import Path

DOCS = Path(__file__).resolve().parent
REPO = DOCS.parent
METADATA = REPO / "data" / "embeddings" / "metadata.csv"
CHUNK_DIR = DOCS / "meanings-chunks"
MANIFEST = CHUNK_DIR / "manifest.json"
OUT_JS = DOCS / "meanings-fa.js"

CHUNK_SIZE = 1000
BATCH_SEGMENTS = 100
BATCH_CHARS = 20000


# ---------------------------------------------------------------- sources
def load_phrases():
    seen = {}
    with METADATA.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            p = (row.get("phrase") or "").strip()
            if p:
                seen.setdefault(p.lower(), p)
    return list(seen.values())


def prepare(rebuild=False):
    CHUNK_DIR.mkdir(exist_ok=True)
    phrases = load_phrases()
    chunks = [phrases[i:i + CHUNK_SIZE] for i in range(0, len(phrases), CHUNK_SIZE)]

    manifest = {"chunk_size": CHUNK_SIZE, "total_phrases": len(phrases),
                "total_chunks": len(chunks), "chunks": []}

    for idx, chunk in enumerate(chunks, start=1):
        name = f"chunk_{idx:04d}.txt"
        path = CHUNK_DIR / name
        if rebuild or not path.exists():
            path.write_text("\n".join(chunk) + "\n", encoding="utf-8")
        manifest["chunks"].append({"file": name, "count": len(chunk)})

    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Prepared {len(chunks)} chunks x {CHUNK_SIZE} -> {CHUNK_DIR}")
    print(f"Total unique phrases: {len(phrases)}")


# ---------------------------------------------------------------- translate
def _http_post_json(url, payload, headers=None):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    with urllib.request.urlopen(req, timeout=90) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _batches(items):
    cur, chars = [], 0
    for it in items:
        if cur and (len(cur) >= BATCH_SEGMENTS or chars + len(it) > BATCH_CHARS):
            yield cur
            cur, chars = [], 0
        cur.append(it)
        chars += len(it)
    if cur:
        yield cur


def translate_google(phrases):
    key = os.environ.get("GOOGLE_TRANSLATE_API_KEY")
    if not key:
        sys.exit("ERROR: set GOOGLE_TRANSLATE_API_KEY")
    url = "https://translation.googleapis.com/language/translate/v2?key=" + urllib.parse.quote(key)
    out = {}
    for batch in _batches(phrases):
        payload = {"q": batch, "source": "en", "target": "fa", "format": "text"}
        res = _http_post_json(url, payload)
        for src, tr in zip(batch, res["data"]["translations"]):
            out[src] = html.unescape(tr["translatedText"]).strip()
    return out


def translate_azure(phrases):
    key = os.environ.get("AZURE_TRANSLATOR_KEY")
    region = os.environ.get("AZURE_TRANSLATOR_REGION", "")
    if not key:
        sys.exit("ERROR: set AZURE_TRANSLATOR_KEY")
    url = "https://api.cognitive.microsofttranslator.com/translate?api-version=3.0&from=en&to=fa"
    headers = {"Ocp-Apim-Subscription-Key": key}
    if region:
        headers["Ocp-Apim-Subscription-Region"] = region
    out = {}
    for batch in _batches(phrases):
        payload = [{"Text": s} for s in batch]
        res = _http_post_json(url, payload, headers)
        for src, item in zip(batch, res):
            out[src] = item["translations"][0]["text"].strip()
    return out


def translate_gtx(phrases):
    """Free Google Translate web endpoint (no key). Google-quality en->fa."""
    base = "https://translate.googleapis.com/translate_a/single?client=gtx&sl=en&tl=fa&dt=t&q="

    def one(phrase):
        for attempt in range(4):
            try:
                req = urllib.request.Request(base + urllib.parse.quote(phrase))
                req.add_header("User-Agent", "Mozilla/5.0")
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                parts = data[0] if data and data[0] else []
                text = "".join(seg[0] for seg in parts if seg and seg[0])
                text = html.unescape(text).strip()
                if text:
                    return phrase, text
            except Exception:
                time.sleep(0.6 * (attempt + 1))
        return phrase, None

    out = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for i, (src, tr) in enumerate(ex.map(one, phrases), start=1):
            if tr:
                out[src] = tr
            if i % 100 == 0:
                print(f"  gtx: {i}/{len(phrases)}")
    return out


def translate(provider, only_chunk=None):
    prepare()  # ensure chunks exist
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    fn = {"google": translate_google, "azure": translate_azure, "gtx": translate_gtx}[provider]

    done = 0
    for meta in manifest["chunks"]:
        name = meta["file"]
        if only_chunk and name != only_chunk:
            continue
        src_path = CHUNK_DIR / name
        out_path = CHUNK_DIR / name.replace(".txt", ".fa.json")
        if out_path.exists():
            done += 1
            continue
        phrases = [ln for ln in src_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not phrases:
            continue
        print(f"[{name}] translating {len(phrases)} phrases via {provider} ...")
        result = {}
        for attempt in range(3):
            try:
                result = fn(phrases)
                break
            except Exception as e:
                print(f"  attempt {attempt + 1} failed: {e}")
                time.sleep(3)
        if not result:
            print(f"  ! {name} failed, leaving for next run")
            continue
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=0), encoding="utf-8")
        done += 1
        print(f"  saved {out_path.name} ({done}/{len(manifest['chunks'])})")
    print(f"Translated {done}/{len(manifest['chunks'])} chunks.")
    merge()


# ---------------------------------------------------------------- merge
def merge():
    CHUNK_DIR.mkdir(exist_ok=True)
    merged = {}
    for p in sorted(CHUNK_DIR.glob("chunk_*.fa.json")):
        try:
            merged.update(json.loads(p.read_text(encoding="utf-8")))
        except Exception as e:
            print(f"skip {p.name}: {e}")
    OUT_JS.write_text(
        "window.MEANINGS_FA = " + json.dumps(merged, ensure_ascii=False, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    print(f"Merged {len(merged)} meanings -> {OUT_JS}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["prepare", "translate", "merge", "all"], nargs="?", default="prepare")
    ap.add_argument("--provider", choices=["google", "azure", "gtx"], default="google")
    ap.add_argument("--chunk", default=None, help="only translate this chunk file, e.g. chunk_0001.txt")
    ap.add_argument("--rebuild", action="store_true", help="regenerate chunk files")
    args = ap.parse_args()

    if args.command == "prepare":
        prepare(rebuild=args.rebuild)
    elif args.command == "translate":
        translate(args.provider, only_chunk=args.chunk)
    elif args.command == "merge":
        merge()
    else:
        prepare(rebuild=args.rebuild)
        translate(args.provider)


if __name__ == "__main__":
    main()
