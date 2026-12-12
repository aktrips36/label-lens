"""End-to-end pipeline: label image or text -> parsed -> resolved -> explained."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import lru_cache

from .explainer import Explanation, explain
from .kb import CONCERN_RANK, load_kb
from .parser import parse_ingredients
from .resolver import Resolution, Resolver, detect_domain
from .retriever import HybridRetriever


@dataclass
class Report:
    product_name: str | None
    product_type: str
    ingredients_text: str
    resolutions: list[Resolution]
    explanation: Explanation
    timings: dict = field(default_factory=dict)

    @property
    def concern_counts(self) -> dict[str, int]:
        counts = {k: 0 for k in CONCERN_RANK}
        for c in self.explanation.cards:
            counts[c.concern] += 1
        return counts

    @property
    def match_rate(self) -> float:
        if not self.resolutions:
            return 0.0
        return sum(r.doc is not None for r in self.resolutions) / len(self.resolutions)


@lru_cache(maxsize=1)
def get_resolver() -> Resolver:
    kb = load_kb()
    return Resolver(kb, HybridRetriever(kb))


def analyze_text(text: str, product_type: str = "auto", use_llm: bool = True,
                 product_name: str | None = None) -> Report:
    resolver = get_resolver()  # loads KB and index once (first call builds embeddings)
    t0 = time.perf_counter()
    domain = detect_domain(text) if product_type in ("auto", "other", None) else product_type
    ingredients = parse_ingredients(text)
    t1 = time.perf_counter()
    resolutions = [resolver.resolve(i, domain) for i in ingredients]
    t2 = time.perf_counter()
    explanation = explain(resolutions, domain, use_llm=use_llm)
    t3 = time.perf_counter()
    return Report(product_name, domain, text, resolutions, explanation,
                  {"parse_ms": (t1 - t0) * 1000, "resolve_ms": (t2 - t1) * 1000, "explain_ms": (t3 - t2) * 1000})


def analyze_image(image_bytes: bytes, mime: str = "image/png", product_type: str = "auto",
                  use_llm: bool = True) -> Report:
    from .llm import extract_label

    t0 = time.perf_counter()
    data = extract_label(image_bytes, mime)
    ocr_ms = (time.perf_counter() - t0) * 1000
    text = data.get("ingredients_text") or ""
    if not text.strip():
        raise ValueError("No ingredient list was found in the image. Try a sharper, closer photo of the ingredients.")
    if product_type == "auto" and data.get("product_type") in ("food", "cosmetic"):
        product_type = data["product_type"]
    report = analyze_text(text, product_type, use_llm, data.get("product_name"))
    report.timings["ocr_ms"] = ocr_ms
    return report
