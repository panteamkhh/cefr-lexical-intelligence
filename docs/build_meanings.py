"""Pre-generate Persian meanings for every phrase and bundle them as a static file.

Why: the free MyMemory endpoint (used at runtime as a fallback) is rate-limited
to ~5,000 chars/day, which is far too small for this dataset (~150,000 chars).
Generating the translations once, at build time, removes the runtime limit and
keeps the site fully static for GitHub Pages.

The API key is read from an environment variable and is NEVER written to disk
or committed. Usage (choose ONE provider):

  # Google Cloud Translation v2 (free tier: 500,000 chars / month)
  $env:GOOGLE_TRANSLATE_API_KEY = "AIza..."
  python docs/build_meanings.py --provider google

  # Azure / Microsoft Translator (free tier: 2,000,000 chars / month)
  $env:AZURE_TRANSLATOR_KEY    = "..."
  $env:AZURE_TRANSLATOR_REGION = "westeurope"   # required for regional keys
  python docs/build_meanings.py --provider azure

  # MyMemory (no key, very low daily limit; use --limit to resume over days)
  $env:MYMEMORY_EMAIL = "you@example.com"        # optional, raises the limit
  python docs/build_meanings.py --provider mymemory --limit 400

Outputs:
  docs/meanings-cache.json   resumable cache (phrase -> Persian)
  docs/meanings-fa.js        window.MEANINGS_FA = { ... }  (loaded by the page)

Re-running is safe and resumable: already-cached phrases are skipped.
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
from pathlib import Path

DOCS = Path(__file__).resolve().parent
REPO = DOCS.parent
METADATA = REPO / "data" / "embeddings" / "metadata.csv"
CACHE = DOCS / "meanings-cache.json"
OUT_JS = DOCS / "meanings-fa.js"

BATCH_SEGMENTS = 100
BATCH_CHARS = 20000


def load_phrases():
    seen = {}
    with METADATA.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            p = (row.get("phrase") or "").strip()
            if p:
                seen.setdefault(p.lower(), p)
    return seen


def load_cache():
    if CACHE.exists():
        try:
            data = json.loads(CACHE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def save_cache(cache):
    CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=0), encoding="utf-8")


def write_js(cache):
    body = json.dumps(cache, ensure_ascii=False, separators=(",", ":"))
    OUT_JS.write_text("window.MEANINGS_FA = " + body + ";\n", encoding="utf-8")


def http_post_json(url, payload, headers=None):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def translate_google(phrases):
    key = os.environ.get("GOOGLE_TRANSLATE_API_KEY")
    if not key:
        sys.exit("ERROR: set GOOGLE_TRANSLATE_API_KEY")
    url = "https://translation.googleapis.com/language/translate/v2?key=" + urllib.parse.quote(key)
    out = {}
    for batch in batches(phrases):
        payload = {"q": batch, "source": "en", "target": "fa", "format": "text"}
        res = http_post_json(url, payload)
        trs = res["data"]["translations"]
        for src, tr in zip(batch, trs):
            out[src] = html.unescape(tr["translatedText"]).strip()
        print(f"  google: +{len(batch)} ({len(out)}/{len(phrases)})")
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
    for batch in batches(phrases):
        payload = [{"Text": s} for s in batch]
        res = http_post_json(url, payload, headers)
        for src, item in zip(batch, res):
            out[src] = item["translations"][0]["text"].strip()
        print(f"  azure: +{len(batch)} ({len(out)}/{len(phrases)})")
    return out


def translate_mymemory(phrases, limit):
    email = os.environ.get("MYMEMORY_EMAIL", "")
    out = {}
    for i, src in enumerate(phrases):
        if limit and len(out) >= limit:
            print(f"  mymemory: reached --limit {limit}; resume later.")
            break
        q = urllib.parse.urlencode({
            "q": src, "langpair": "en|fa", "de": email or "anonymous@example.com",
        })
        try:
            with urllib.request.urlopen(
                "https://api.mymemory.translated.net/get?" + q, timeout=30
            ) as resp:
                j = json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            print(f"  mymemory: error on '{src}': {e}; stopping.")
            break
        t = (j.get("responseData") or {}).get("translatedText", "")
        if t and "MYMEMORY WARNING" not in t.upper():
            out[src] = html.unescape(t).strip()
        else:
            print("  mymemory: daily limit reached; stopping. Resume tomorrow.")
            break
        if (i + 1) % 50 == 0:
            print(f"  mymemory: {i + 1} done")
        time.sleep(0.3)
    return out


def batches(phrases):
    cur, chars = [], 0
    for p in phrases:
        if cur and (len(cur) >= BATCH_SEGMENTS or chars + len(p) > BATCH_CHARS):
            yield cur
            cur, chars = [], 0
        cur.append(p)
        chars += len(p)
    if cur:
        yield cur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["google", "azure", "mymemory"], default="google")
    ap.add_argument("--limit", type=int, default=0, help="max phrases this run (mymemory)")
    args = ap.parse_args()

    phrases = load_phrases()
    cache = load_cache()
    pending = [p for p in phrases if p not in cache]

    print(f"unique phrases : {len(phrases)}")
    print(f"already cached : {len(cache)}")
    print(f"pending        : {len(pending)}")
    if not pending:
        write_js(cache)
        print("Nothing to do. Wrote", OUT_JS)
        return

    provider = args.provider
    print(f"provider       : {provider}")

    fresh = {}
    for attempt in range(3):
        try:
            if provider == "google":
                fresh = translate_google(pending)
            elif provider == "azure":
                fresh = translate_azure(pending)
            else:
                fresh = translate_mymemory(pending, args.limit)
            break
        except Exception as e:
            print(f"attempt {attempt + 1} failed: {e}")
            time.sleep(3)

    cache.update({k: v for k, v in fresh.items() if v})
    save_cache(cache)
    write_js(cache)
    print(f"\nDone. cached {len(cache)}/{len(phrases)} -> {OUT_JS}")


if __name__ == "__main__":
    main()
