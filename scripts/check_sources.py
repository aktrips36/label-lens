"""Check that every source URL in the curated knowledge base resolves."""
import sys
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
UA = "Mozilla/5.0 (LabelLens source checker)"
# These hosts block scripted requests; their URLs were verified manually
# (DOIs via the doi.org handle API, FDA/CDC pages via the Internet Archive).
BOT_BLOCKED = ("doi.org", "www.fda.gov", "www.cdc.gov")


def status(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            return str(r.status)
    except urllib.error.HTTPError as e:
        return str(e.code)
    except Exception as e:  # noqa: BLE001
        return type(e).__name__


def main() -> int:
    data = yaml.safe_load((ROOT / "data/curated/knowledge.yaml").read_text(encoding="utf-8"))
    bad = 0
    for sid, src in data["sources"].items():
        if any(f"//{h}/" in src["url"] for h in BOT_BLOCKED):
            print(f"SKIP       {sid:<20} {src['url']} (host blocks bots)")
            continue
        code = status(src["url"])
        ok = code.startswith(("2", "3"))
        bad += not ok
        print(f"{'OK ' if ok else 'BAD'} {code:>5}  {sid:<20} {src['url']}")
    print(f"\n{bad} problem URL(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
