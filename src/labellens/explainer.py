"""Turn resolved ingredients into plain-language cards with verified citations.

The LLM only sees numbered evidence facts ([E1], [E2], ...) from the knowledge base.
Every claim it writes must cite evidence that belongs to the same ingredient; claims that
cite nothing valid are removed before anything reaches the user.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .kb import Doc
from .resolver import Resolution

FACT_LIMITS = {"description": 2, "common_chemicals": 1, "effect": 6, "regulation": 2, "efsa": 3}
MAX_DOCS_PER_INGREDIENT = 4


@dataclass
class Evidence:
    id: str
    ingredient: int
    doc_id: str
    doc_name: str
    kind: str
    text: str
    sources: list[dict]


@dataclass
class Claim:
    text: str
    cites: list[str]


@dataclass
class Card:
    index: int
    label_text: str
    plain_name: str
    what_it_is: str
    likely_chemicals: list[str]
    chemicals_basis: str  # disclosed | commonly_used | not_applicable
    effects: list[Claim]
    concern: str
    concern_reason: str
    match_method: str
    is_vague: bool
    evidence: list[Evidence] = field(default_factory=list)


@dataclass
class Explanation:
    summary: Claim | None
    cards: list[Card]
    stats: dict


# --------------------------------------------------------------------------- evidence

_GENERIC_WORDS = {"sodium", "potassium", "calcium", "acid", "acids", "fatty", "with", "from", "and", "oil", "refined"}


def _keywords(docs: list[Doc]) -> set[str]:
    """Distinctive words and codes that identify the disclosed chemicals."""
    words: set[str] = set()
    for d in docs:
        words.update(d.codes)
        for w in re.findall(r"[a-z]+", (d.name + " " + " ".join(d.aliases)).lower()):
            if len(w) >= 5 and w not in _GENERIC_WORDS:
                words.add(w[:7])  # crude stem: benzoate/benzoates, sulphite/sulphites
    return words


def _relevant_to(fact_text: str, keywords: set[str]) -> bool:
    t = fact_text.lower()
    return any(re.search(rf"(?<![a-z0-9]){re.escape(k)}", t) for k in keywords)


def build_evidence(resolutions: list[Resolution]) -> list[Evidence]:
    """Collect numbered facts per ingredient.

    When a vague category's specific chemical is disclosed (e.g. "Preservative (211)"), the
    category's health/regulation facts about *other* chemicals are dropped, so a sodium benzoate
    product is never shown nitrite or bromate warnings.
    """
    evidence: list[Evidence] = []
    n = 0
    for i, res in enumerate(resolutions):
        disclosed_docs = [d for r in res.disclosed for d in [r.doc, *r.related] if d]
        keywords = _keywords(disclosed_docs) if res.is_vague and disclosed_docs else None
        for doc in res.all_docs()[:MAX_DOCS_PER_INGREDIENT]:
            counts: dict[str, int] = {}
            for fact in doc.facts:
                if (keywords is not None and doc is res.doc and fact.kind in ("effect", "regulation")
                        and not _relevant_to(fact.text, keywords)):
                    continue
                counts[fact.kind] = counts.get(fact.kind, 0) + 1
                if counts[fact.kind] > FACT_LIMITS.get(fact.kind, 2):
                    continue
                n += 1
                evidence.append(Evidence(f"E{n}", i, doc.id, doc.name, fact.kind, fact.text, fact.sources))
    return evidence


def _concern_reason(res: Resolution) -> str:
    # Prefer the reason of a disclosed chemical ("211" -> benzoate) over the generic category reason.
    disclosed = [d for r in res.disclosed for d in r.all_docs()]
    docs = [d for d in disclosed + res.all_docs() if d.concern == res.concern and d.concern_reason]
    return docs[0].concern_reason if docs else "Not found in the knowledge base."


def _disclosed_names(res: Resolution) -> list[str]:
    return [r.doc.name if r.doc else r.ingredient.name for r in res.disclosed]


# --------------------------------------------------------------------------- deterministic cards

def _first(doc: Doc | None, kind: str) -> str:
    if not doc:
        return ""
    return next((f.text for f in doc.facts if f.kind == kind), "")


def deterministic_cards(resolutions: list[Resolution], evidence: list[Evidence]) -> list[Card]:
    cards = []
    for i, res in enumerate(resolutions):
        ev = [e for e in evidence if e.ingredient == i]
        disclosed = _disclosed_names(res)
        if disclosed:
            chems, basis = disclosed, "disclosed"
        elif res.is_vague:
            chems, basis = res.doc.common_chemicals[:6], "commonly_used"
        else:
            chems, basis = [], "not_applicable"
        effects = [Claim(e.text, [e.id]) for e in ev if e.kind in ("effect", "efsa", "regulation")][:5]
        cards.append(Card(
            index=i,
            label_text=res.ingredient.raw,
            plain_name=res.doc.name if res.doc else res.ingredient.name,
            what_it_is=_first(res.doc, "description") or "Not found in the knowledge base.",
            likely_chemicals=chems,
            chemicals_basis=basis,
            effects=effects,
            concern=res.concern,
            concern_reason=_concern_reason(res),
            match_method=res.method,
            is_vague=res.is_vague,
            evidence=ev,
        ))
    return cards


# --------------------------------------------------------------------------- LLM cards

SYSTEM = """You explain product ingredient labels to ordinary consumers.
You are given each ingredient and numbered evidence facts like [E12] from a vetted knowledge base.

Strict rules:
- Use ONLY the evidence given for that ingredient. Never add facts from your own memory.
- Every item in "effects" must cite one or more evidence ids from that same ingredient, e.g. ["E12"].
- If the label term is vague (a category) and no specific chemical is disclosed, list the chemicals the
  evidence says are commonly used and set "chemicals_basis" to "commonly_used". Never claim the product
  definitely contains them. If codes or names in brackets disclose the chemical, use "disclosed".
- Describe hazards accurately and calmly: a hazard classification or animal study is not proof of harm at
  normal intake. Keep the evidence's hedges ("possibly", "in mice", "at high doses").
- If an ingredient has no evidence, say it was not found and give no effects.
- Plain English, short sentences, no medical advice.

Return JSON:
{"summary": {"text": "2-3 sentence overview of the product's notable ingredients", "cites": ["E.."]},
 "ingredients": [
   {"index": 0,
    "plain_name": "short everyday name",
    "what_it_is": "one sentence",
    "likely_chemicals": ["..."],
    "chemicals_basis": "disclosed" | "commonly_used" | "not_applicable",
    "effects": [{"text": "one sentence about an effect on the body or a regulatory fact", "cites": ["E.."]}]
   }]}"""


def _prompt(resolutions: list[Resolution], evidence: list[Evidence], product_type: str) -> str:
    lines = [f"Product type: {product_type}", ""]
    for i, res in enumerate(resolutions):
        lines.append(f"## Ingredient {i}: {res.ingredient.raw}")
        if res.doc:
            kind = "VAGUE CATEGORY" if res.is_vague else res.doc.type
            lines.append(f"Matched: {res.doc.name} ({kind}, via {res.method})")
        else:
            lines.append("Matched: nothing in the knowledge base")
        if res.disclosed:
            lines.append("Disclosed on label: " + "; ".join(_disclosed_names(res)))
        for e in evidence:
            if e.ingredient == i:
                lines.append(f"[{e.id}] ({e.doc_name} | {e.kind}) {e.text}")
        lines.append("")
    return "\n".join(lines)


def _clean(text) -> str:
    """Normalise odd unicode spaces/hyphens the model likes to emit."""
    return re.sub(r"[\u202f\u00a0\u2009]", " ", str(text)).replace("\u2011", "-").strip()


def _valid_cites(cites, allowed: set[str]) -> list[str]:
    if not isinstance(cites, list):
        return []
    return [c for c in (str(x).strip("[] ") for x in cites) if c in allowed]


def _grounded_chemical(name: str, ev_text: str) -> bool:
    words = [w for w in re.findall(r"[a-z0-9]+", name.lower()) if len(w) >= 4]
    return not words or any(w in ev_text for w in words)


def llm_cards(resolutions, evidence, product_type, chat_fn) -> tuple[Claim | None, list[Card], dict]:
    base = deterministic_cards(resolutions, evidence)
    raw = chat_fn(SYSTEM, _prompt(resolutions, evidence, product_type))
    by_index = {}
    items = raw.get("ingredients", []) if isinstance(raw, dict) else []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        try:
            by_index[int(item.get("index"))] = item
        except (TypeError, ValueError):
            continue

    stats = {"claims_total": 0, "claims_kept": 0, "chemicals_total": 0, "chemicals_kept": 0}
    for card in base:
        item = by_index.get(card.index)
        if not item:
            continue
        allowed = {e.id for e in card.evidence}
        ev_text = " ".join(e.text.lower() for e in card.evidence)
        effects = []
        for eff in item.get("effects") or []:
            stats["claims_total"] += 1
            if not isinstance(eff, dict):  # an uncited plain string is dropped
                continue
            cites = _valid_cites(eff.get("cites"), allowed)
            if cites and eff.get("text"):
                stats["claims_kept"] += 1
                effects.append(Claim(_clean(eff["text"]), cites))
        chems = []
        for c in item.get("likely_chemicals") or []:
            stats["chemicals_total"] += 1
            if _grounded_chemical(str(c), ev_text):
                stats["chemicals_kept"] += 1
                chems.append(str(c))
        card.plain_name = _clean(item.get("plain_name") or card.plain_name)
        card.what_it_is = _clean(item.get("what_it_is") or card.what_it_is)
        if card.evidence:
            card.effects = effects
            card.likely_chemicals = chems or card.likely_chemicals
            if item.get("chemicals_basis") in ("disclosed", "commonly_used", "not_applicable"):
                # never let the model upgrade a guess to "disclosed"
                if not (item["chemicals_basis"] == "disclosed" and card.chemicals_basis != "disclosed"):
                    card.chemicals_basis = item["chemicals_basis"]
        else:
            card.effects = []

    summary = None
    s = raw.get("summary") if isinstance(raw, dict) else None
    if isinstance(s, str):
        s = {"text": s, "cites": []}
    if isinstance(s, dict) and s.get("text"):
        all_ids = {e.id for e in evidence}
        stats["claims_total"] += 1
        cites = _valid_cites(s.get("cites"), all_ids)
        if cites:
            stats["claims_kept"] += 1
        summary = Claim(_clean(s["text"]), cites)
    return summary, base, stats


def explain(resolutions: list[Resolution], product_type: str, use_llm: bool = True, chat_fn=None) -> Explanation:
    evidence = build_evidence(resolutions)
    if use_llm:
        if chat_fn is None:
            from .llm import chat_json as chat_fn
        try:
            summary, cards, stats = llm_cards(resolutions, evidence, product_type, chat_fn)
            stats["mode"] = "llm"
            return Explanation(summary, cards, stats)
        except Exception as exc:  # noqa: BLE001 - fall back to evidence-only cards
            cards = deterministic_cards(resolutions, evidence)
            return Explanation(None, cards, {"mode": "fallback", "error": f"{type(exc).__name__}: {exc}"})
    return Explanation(None, deterministic_cards(resolutions, evidence), {"mode": "evidence_only"})


def to_json(expl: Explanation) -> str:
    def card(c: Card):
        return {
            "label_text": c.label_text, "plain_name": c.plain_name, "what_it_is": c.what_it_is,
            "likely_chemicals": c.likely_chemicals, "chemicals_basis": c.chemicals_basis,
            "effects": [{"text": e.text, "cites": e.cites} for e in c.effects],
            "concern": c.concern, "match_method": c.match_method,
        }
    return json.dumps({
        "summary": expl.summary.text if expl.summary else None,
        "cards": [card(c) for c in expl.cards],
        "stats": expl.stats,
    }, indent=2)
