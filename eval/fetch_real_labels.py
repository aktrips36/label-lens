"""Download a snapshot of real product ingredient lists for coverage evaluation.

    python eval/fetch_real_labels.py

Sources: Open Food Facts and Open Beauty Facts (ODbL). Products are taken in order of
popularity (scan count) and kept only if they have an English ingredient list.
Output: eval/real_labels.jsonl (committed, so results are reproducible).
"""

import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parent / "real_labels.jsonl"
UA = "LabelLens/0.1 (open-source student project)"
FIELDS = "code,product_name,ingredients_text_en"

QUERIES = [
    # (domain, country filter or None, how many to keep)
    ("food", "en:india", 60),
    ("food", "en:united-kingdom", 40),
    ("cosmetic", None, 100),
]


def _get(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.loads(r.read())


def fetch(domain: str, country: str | None, page: int) -> tuple[str, list[dict]]:
    if domain == "food":  # Open Food Facts search service (search-a-licious)
        q = {"q": f'countries:"{country}"', "fields": FIELDS, "page_size": 100, "page": page,
             "sort_by": "-unique_scans_n"}
        return "world.openfoodfacts.org", _get(f"https://search.openfoodfacts.org/search?{urllib.parse.urlencode(q)}").get("hits", [])
    q = {"fields": FIELDS, "page_size": 100, "page": page, "sort_by": "unique_scans_n"}
    host = "world.openbeautyfacts.org"
    return host, _get(f"https://{host}/api/v2/search?{urllib.parse.urlencode(q)}").get("products", [])


def usable(text: str) -> bool:
    if not text or len(text) < 15 or text.count(",") < 3:
        return False
    ascii_share = sum(c.isascii() for c in text) / len(text)
    return ascii_share > 0.97 and not re.search(r"\b(ingr[ée]dients?|zutaten)\b.*\b(zutaten|ingr[ée]dients)\b", text, re.I)


def main():
    rows, seen_text = [], set()
    for domain, country, want in QUERIES:
        kept, page = 0, 1
        while kept < want and page <= 6:
            host, products = fetch(domain, country, page)
            for p in products:
                text = (p.get("ingredients_text_en") or "").strip()
                key = text.lower()
                if not usable(text) or key in seen_text:
                    continue
                seen_text.add(key)
                rows.append({
                    "id": f"{domain[0]}-{p.get('code')}",
                    "domain": domain,
                    "product_name": p.get("product_name"),
                    "text": text,
                    "source": f"https://{host}/product/{p.get('code')}",
                })
                kept += 1
                if kept >= want:
                    break
            page += 1
            time.sleep(7)  # search API allows about 10 requests per minute
        print(f"{domain} {country or 'all countries'}: kept {kept}")
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} labels to {OUT}")


if __name__ == "__main__":
    main()
