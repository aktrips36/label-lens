import pytest

from labellens.explainer import build_evidence, explain
from labellens.kb import code_candidates, load_kb, normalize_code
from labellens.parser import parse_ingredients
from labellens.pipeline import get_resolver
from labellens.resolver import detect_domain


@pytest.fixture(scope="module")
def resolver():
    return get_resolver()


def resolve(resolver, text, domain="food"):
    return [resolver.resolve(i, domain) for i in parse_ingredients(text)]


# ------------------------------------------------------------------ knowledge base
def test_code_normalisation():
    assert normalize_code("E 450(i)") == "450i"
    assert normalize_code("INS 211") == "211"
    assert code_candidates("503ii") == ["503ii", "503"]


def test_every_curated_claim_has_a_source():
    for doc in load_kb().docs:
        for fact in doc.facts:
            if fact.kind in ("effect", "regulation", "efsa"):
                assert fact.sources, f"{doc.id}: uncited claim {fact.text[:50]}"


def test_curated_beats_off_for_same_code():
    docs = load_kb().lookup_code("951")
    assert docs[0].id == "chem_aspartame"
    assert any(d.id == "off_e951" for d in docs)


# ------------------------------------------------------------------ resolver
def test_vague_category_with_disclosed_code(resolver):
    (res,) = resolve(resolver, "Class II Preservative (211)")
    assert res.doc.id == "cat_preservative_food" and res.is_vague
    assert res.disclosed[0].doc.id == "off_e211"
    assert res.concern == "moderate"  # EFSA overexposure risk for benzoates


def test_vague_category_without_disclosure(resolver):
    (res,) = resolve(resolver, "Parfum", "cosmetic")
    assert res.doc.id == "cat_fragrance" and not res.disclosed


def test_domain_changes_meaning(resolver):
    assert resolve(resolver, "Preservative", "cosmetic")[0].doc.id == "cat_cosmetic_preservative"
    assert resolve(resolver, "Preservative", "food")[0].doc.id == "cat_preservative_food"


def test_synonym_in_brackets_is_not_a_disclosure(resolver):
    (res,) = resolve(resolver, "Refined Wheat Flour (Maida)")
    assert res.doc.id == "basic_flour" and res.disclosed == []


def test_name_with_matching_code_is_one_thing(resolver):
    (res,) = resolve(resolver, "Sodium Benzoate (211)")
    assert res.doc.id == "off_e211" and res.disclosed == []


def test_banned_ingredients_are_high_concern(resolver):
    for text, domain in [("Titanium Dioxide (171)", "food"), ("Zinc Pyrithione", "cosmetic"),
                         ("Butylphenyl Methylpropional", "cosmetic")]:
        assert resolve(resolver, text, domain)[0].concern == "high", text


def test_detect_domain():
    assert detect_domain("Aqua, Glycerin, Parfum") == "cosmetic"
    assert detect_domain("Sugar, Salt, Wheat flour") == "food"


# ------------------------------------------------------------------ explainer
def test_disclosed_chemical_hides_unrelated_category_warnings(resolver):
    res = resolve(resolver, "Dough Conditioner (223)")
    ev = build_evidence(res)
    warnings = " ".join(e.text for e in ev if e.kind in ("effect", "regulation")).lower()
    texts = " ".join(e.text for e in ev).lower()
    assert "bromate" not in warnings
    assert "sulphite" in texts


def test_llm_claims_without_valid_citations_are_removed(resolver):
    res = resolve(resolver, "Preservative (211)")
    ev_ids = [e.id for e in build_evidence(res)]

    def fake_llm(system, user):
        return {
            "summary": {"text": "Contains a preservative.", "cites": [ev_ids[0]]},
            "ingredients": [{
                "index": 0, "plain_name": "Sodium benzoate", "what_it_is": "A preservative.",
                "likely_chemicals": ["Sodium benzoate", "Unobtainium"], "chemicals_basis": "disclosed",
                "effects": [
                    {"text": "Grounded claim.", "cites": [ev_ids[1]]},
                    {"text": "Made-up claim.", "cites": ["E999"]},
                    {"text": "Uncited claim.", "cites": []},
                    "plain string claim",
                ],
            }],
        }

    expl = explain(res, "food", chat_fn=fake_llm)
    card = expl.cards[0]
    assert [e.text for e in card.effects] == ["Grounded claim."]
    assert card.likely_chemicals == ["Sodium benzoate"]
    assert expl.stats["claims_kept"] == 2 and expl.stats["claims_total"] == 5


def test_model_cannot_upgrade_guess_to_disclosed(resolver):
    res = resolve(resolver, "Fragrance", "cosmetic")
    ev = build_evidence(res)

    def fake_llm(system, user):
        return {"ingredients": [{"index": 0, "likely_chemicals": ["Limonene"], "chemicals_basis": "disclosed",
                                 "effects": [{"text": "x", "cites": [ev[0].id]}]}]}

    assert explain(res, "cosmetic", chat_fn=fake_llm).cards[0].chemicals_basis == "commonly_used"


def test_llm_failure_falls_back_to_evidence(resolver):
    res = resolve(resolver, "Preservative (211)")

    def broken(system, user):
        raise RuntimeError("rate limited")

    expl = explain(res, "food", chat_fn=broken)
    assert expl.stats["mode"] == "fallback" and expl.cards[0].effects
