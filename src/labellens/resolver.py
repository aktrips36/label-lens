"""Map parsed ingredients to knowledge-base documents.

Order of preference, most to least reliable:
  1. E/INS/CI code   -> exact lookup (what the company disclosed)
  2. Alias match     -> curated names and synonyms ("parfum", "class ii preservative")
  3. Hybrid search   -> BM25 + embeddings, accepted only above a similarity threshold
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import config
from .kb import CONCERN_RANK, Doc, KnowledgeBase, normalize, singular
from .parser import Ingredient
from .retriever import Hit, HybridRetriever

_COSMETIC_MARKERS = re.compile(
    r"\b(aqua|parfum|fragrance|ci \d{5}|ci\d{5}|glycerin|sodium laureth|sodium lauryl|dimethicone|"
    r"cetearyl|cetyl alcohol|tocopheryl acetate|phenoxyethanol|paraben|carbomer|peg-\d+|"
    r"butylene glycol|niacinamide|sodium hyaluronate|zinc pyrithione|cyclopentasiloxane)\b",
    re.I,
)


def detect_domain(label_text: str) -> str:
    return "cosmetic" if len(set(m.lower() for m in _COSMETIC_MARKERS.findall(label_text))) >= 2 else "food"


@dataclass
class Resolution:
    ingredient: Ingredient
    doc: Doc | None  # what the label term itself refers to
    method: str  # code | alias | search | none
    related: list[Doc] = field(default_factory=list)  # extra docs for the same code (e.g. OFF + curated)
    disclosed: list["Resolution"] = field(default_factory=list)  # specifics named in brackets / codes
    similarity: float | None = None
    candidates: list[Hit] = field(default_factory=list)

    @property
    def is_vague(self) -> bool:
        return self.doc is not None and self.doc.type == "category"

    @property
    def concern(self) -> str:
        known = [d.concern for d in self._disclosed_docs() if d.concern != "unknown"]
        if known and (not self.is_vague or self._fully_disclosed()):
            return max(known, key=CONCERN_RANK.get)
        own = self.doc.concern if self.doc else "unknown"
        if known:
            return max(known + [own], key=CONCERN_RANK.get)
        return own

    def _disclosed_docs(self) -> list[Doc]:
        docs = []
        for r in self.disclosed:
            docs += [d for d in [r.doc, *r.related] if d]
        return docs

    def _fully_disclosed(self) -> bool:
        return bool(self.disclosed) and all(r.doc for r in self.disclosed)

    def all_docs(self) -> list[Doc]:
        docs = [d for d in [self.doc, *self.related] if d]
        for r in self.disclosed:
            docs += r.all_docs()
        seen, out = set(), []
        for d in docs:
            if d.id not in seen:
                seen.add(d.id)
                out.append(d)
        return out


class Resolver:
    def __init__(self, kb: KnowledgeBase, retriever: HybridRetriever):
        self.kb = kb
        self.retriever = retriever

    # ------------------------------------------------------------------ matching
    def _prefer(self, docs: list[Doc], domain: str) -> Doc:
        in_domain = [d for d in docs if d.domain in (domain, "any")]
        pool = in_domain or docs
        order = {"chemical": 0, "category": 1, "basic": 2, "additive": 3}
        return sorted(pool, key=lambda d: order.get(d.type, 9))[0]

    def match_alias(self, name: str, domain: str) -> Doc | None:
        n = singular(normalize(name))
        if not n:
            return None
        if n in self.kb.by_alias:
            return self._prefer(self.kb.by_alias[n], domain)
        # longest alias appearing as a whole phrase inside the name
        for alias in self.kb.aliases_longest_first:
            if len(alias) < 4:
                break
            if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", n):
                docs = self.kb.by_alias[alias]
                in_domain = [d for d in docs if d.domain in (domain, "any")]
                if in_domain:
                    return self._prefer(in_domain, domain)
        return None

    def match_imported(self, name: str, domain: str, partial: bool) -> Doc | None:
        """Tier-2 lookup in the imported ingredient lists.

        exact:   the whole name is a known ingredient ("Glycol Distearate"); other-domain match allowed.
        partial: the longest known ingredient phrase inside the name ("Freeze Dried Fruit" -> "dried fruit"),
                 same domain only.
        """
        index = self.kb.by_alias_extra
        n = singular(normalize(name))
        if not n or not index:
            return None

        def pick(docs, allow_other_domain):
            in_domain = [d for d in docs if d.domain in (domain, "any")]
            return (in_domain or (docs if allow_other_domain else [None]))[0]

        if not partial:
            return pick(index[n], True) if n in index else None
        # Partial matching is food-only: a manual review found it right for only 3 of 14 cosmetic
        # names (INCI names are compositional, so a part is usually a different substance), and
        # compound phrases ("Nuts & Seeds") match just one of their parts.
        if domain == "cosmetic" or " and " in f" {n} ":
            return None
        words = n.split()
        for size in range(min(len(words) - 1, self.kb.max_extra_words), 0, -1):
            for start in range(len(words) - size + 1):
                phrase = " ".join(words[start:start + size])
                if len(phrase) >= 4 and phrase in index:
                    doc = pick(index[phrase], False)
                    if doc:
                        return doc
        return None

    def _resolve_code(self, code: str) -> Resolution:
        docs = self.kb.lookup_code(code)
        label = code.upper() if code.startswith("ci") else f"INS/E {code}"
        ing = Ingredient(raw=label, name=label, codes=[code])
        if not docs:
            return Resolution(ing, None, "none")
        return Resolution(ing, docs[0], "code", related=docs[1:])

    # ------------------------------------------------------------------ public
    def resolve(self, ing: Ingredient, domain: str) -> Resolution:
        disclosed = [self._resolve_code(c) for c in ing.codes]
        disclosed += [self.resolve(s, domain) for s in ing.sub_ingredients]

        doc = self.match_alias(ing.name, domain)
        if doc:
            # "Refined Wheat Flour (Maida)": a synonym in brackets is not a disclosure
            disclosed = [r for r in disclosed if not (r.doc and r.doc.id == doc.id)]
            # A code on a specific chemical ("Sodium benzoate (211)") is the same thing, not a disclosure.
            if doc.type != "category" and len(disclosed) == 1 and disclosed[0].doc and ing.codes:
                code_res = disclosed[0]
                related = [d for d in [code_res.doc, *code_res.related] if d.id != doc.id]
                return Resolution(ing, doc, "alias", related=related)
            return Resolution(ing, doc, "alias", disclosed=disclosed)

        code_hits = [r for r in disclosed if r.method == "code"]
        if code_hits and (len(code_hits) == 1 and len(disclosed) == 1):
            # Name unknown but a single code identifies it ("Soy lecithin (322)", "CI 19140")
            r = code_hits[0]
            return Resolution(ing, r.doc, "code", related=r.related)

        if doc := self.match_imported(ing.name, domain, partial=False):
            return Resolution(ing, doc, "lookup", disclosed=disclosed)

        hits = self.retriever.search(ing.name, k=5, domain=domain) if ing.name else []
        if hits and hits[0].similarity >= config.SEARCH_MIN_SIMILARITY:
            return Resolution(ing, hits[0].doc, "search", disclosed=disclosed,
                              similarity=hits[0].similarity, candidates=hits)
        if doc := self.match_imported(ing.name, domain, partial=True):
            return Resolution(ing, doc, "partial", disclosed=disclosed,
                              similarity=hits[0].similarity if hits else None, candidates=hits)
        return Resolution(ing, None, "none", disclosed=disclosed, candidates=hits,
                          similarity=hits[0].similarity if hits else None)
