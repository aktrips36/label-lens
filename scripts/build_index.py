"""Download Open Food Facts data (if missing), build the knowledge base and the embedding index."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from labellens.kb import load_kb  # noqa: E402
from labellens.retriever import HybridRetriever  # noqa: E402

t = time.perf_counter()
kb = load_kb()
counts = {}
for d in kb.docs:
    counts[d.type] = counts.get(d.type, 0) + 1
HybridRetriever(kb)
print(f"Knowledge base: {len(kb.docs)} entries {counts}; index ready in {time.perf_counter() - t:.1f}s")
