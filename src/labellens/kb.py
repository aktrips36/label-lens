"""Knowledge base: merges Open Food Facts additive data with the curated YAML file.

Every document carries a list of evidence facts. Each fact has its own source, so the
explainer can cite individual facts and the UI can link each claim to where it came from.
"""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass, field
from functools import lru_cache

import yaml

from . import config

CONCERN_RANK = {"unknown": 0, "low": 1, "moderate": 2, "high": 3}

OFF_SOURCE = {
    "title": "Open Food Facts additives taxonomy",
    "url": "https://world.openfoodfacts.org/facets/additives",
}


@dataclass
class Fact:
    kind: str  # description | common_chemicals | effect | regulation | efsa
    text: str
    sources: list[dict] = field(default_factory=list)


@dataclass
class Doc:
    id: str
    type: str  # category | chemical | basic | additive
    domain: str  # food | cosmetic | any
    name: str
    aliases: list[str]
    codes: list[str]
    concern: str
    concern_reason: str
    facts: list[Fact]
    common_chemicals: list[str] = field(default_factory=list)
    role: str = ""

    def search_text(self) -> str:
        """Text used for BM25 and embeddings."""
        parts = [self.name, self.role, " ".join(self.aliases)]
        parts += [f.text for f in self.facts if f.kind in ("description", "common_chemicals")]
        parts += self.common_chemicals
        return " . ".join(p for p in parts if p)


# --------------------------------------------------------------------------- helpers

def normalize(text: str) -> str:
    """Lowercase, unify spelling punctuation and squeeze whitespace."""
    text = text.lower().replace("&", " and ")
    text = re.sub(r"[^a-z0-9%\-\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_code(code: str) -> str:
    """'E 450(i)' / 'INS 450 i' / '450i' -> '450i'; '150D' -> '150d'."""
    c = re.sub(r"^(ins|e)\s*", "", code.lower().strip())
    return re.sub(r"[\s()\-.]", "", c)


def singular(text: str) -> str:
    """Crude plural folding per word: colours -> colour, oats -> oat (not 'glass', 'gas', 'plus')."""
    return " ".join(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")) else w
                    for w in text.split())


def code_candidates(code: str) -> list[str]:
    """A code plus its parent without sub-index ('450i' -> ['450i', '450'])."""
    c = normalize_code(code)
    m = re.match(r"^(\d{3,4})([a-z]*)$", c)
    if not m:
        return [c]
    base, suffix = m.groups()
    return [c, base] if suffix else [c]


def _download(url: str, dest) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "LabelLens/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        dest.write_bytes(r.read())


def _en(value):
    return value.get("en") if isinstance(value, dict) else value


# --------------------------------------------------------------------------- loaders

def load_curated() -> list[Doc]:
    data = yaml.safe_load(config.CURATED_FILE.read_text(encoding="utf-8"))
    sources = data["sources"]
    docs = []
    for e in data["entries"]:
        facts: list[Fact] = []
        if e.get("description"):
            facts.append(Fact("description", " ".join(e["description"].split())))
        if e.get("role"):
            facts.append(Fact("description", f"{e['name']}: {e['role']}."))
        chems = []
        for c in e.get("common_chemicals") or []:
            chems.append(c["name"] + (f" ({c['note']})" if c.get("note") else ""))
        if chems:
            facts.append(Fact("common_chemicals", "Commonly used: " + "; ".join(chems) + "."))
        for kind, key in (("effect", "body_effects"), ("regulation", "regulation")):
            for claim in e.get(key) or []:
                facts.append(Fact(kind, claim["text"], [{"id": s, **sources[s]} for s in claim["sources"]]))
        docs.append(
            Doc(
                id=e["id"],
                type=e["type"],
                domain=e.get("domain", "any"),
                name=e["name"],
                aliases=[normalize(a) for a in e.get("aliases", [])],
                codes=[normalize_code(c) for c in e.get("codes", [])],
                concern=e.get("concern", "unknown"),
                concern_reason=e.get("concern_reason", ""),
                facts=facts,
                common_chemicals=chems,
                role=e.get("role", ""),
            )
        )
    return docs


def load_off_additives() -> list[Doc]:
    if not config.OFF_ADDITIVES_FILE.exists():
        _download(config.OFF_ADDITIVES_URL, config.OFF_ADDITIVES_FILE)
    if not config.OFF_CLASSES_FILE.exists():
        _download(config.OFF_CLASSES_URL, config.OFF_CLASSES_FILE)
    additives = json.loads(config.OFF_ADDITIVES_FILE.read_text(encoding="utf-8"))
    classes = json.loads(config.OFF_CLASSES_FILE.read_text(encoding="utf-8"))

    def class_name(cid: str) -> str:
        return _en(classes.get(cid, {}).get("name", {})) or cid.split(":")[-1]

    docs = []
    for key, v in additives.items():
        m = re.match(r"^en:e(\d{3,4}[a-z]*)$", key)
        if not m:
            continue
        code = m.group(1)
        full_name = _en(v.get("name", {})) or key
        plain = re.sub(r"^E\s?\d+[a-z]*\s*-\s*", "", full_name, flags=re.I).strip()
        cls = [class_name(c.strip()) for c in (_en(v.get("additives_classes", {})) or "").split(",") if c.strip()]
        facts = []
        desc = _en(v.get("description", {}))
        role = f"E{code} / INS {code}" + (f", used as {', '.join(cls)}" if cls else "")
        facts.append(Fact("description", f"{plain} ({role}).", [OFF_SOURCE]))
        if desc:
            facts.append(Fact("description", desc[:400].strip(), [OFF_SOURCE]))

        concern, reason = "unknown", "No EFSA re-evaluation recorded in Open Food Facts."
        efsa_url = _en(v.get("efsa_evaluation_url", {}))
        if efsa_url:
            efsa_src = {
                "title": _en(v.get("efsa_evaluation", {})) or "EFSA scientific opinion",
                "url": efsa_url.replace("http://dx.doi.org/", "https://doi.org/"),
            }
            date = _en(v.get("efsa_evaluation_date", {})) or ""
            facts.append(Fact("efsa", f"Re-evaluated by EFSA ({date[:4]}).", [efsa_src]))
            adi = _en(v.get("efsa_evaluation_adi", {}))
            if adi:
                facts.append(Fact("efsa", f"EFSA acceptable daily intake (ADI): {adi} mg/kg body weight per day.", [efsa_src]))
            risk = _en(v.get("efsa_evaluation_overexposure_risk", {}))
            groups = _en(v.get("efsa_evaluation_exposure_95th_greater_than_adi", {}))
            if risk == "en:high":
                who = ", ".join(g.replace("en:", "") for g in (groups or "").split(",")) or "some groups"
                facts.append(
                    Fact("efsa", f"EFSA estimated that high consumers among {who} may exceed the ADI.", [efsa_src])
                )
                concern, reason = "moderate", "EFSA found a risk of exceeding the acceptable daily intake for some groups."
            else:
                concern, reason = "low", "Re-evaluated by EFSA without an overexposure warning."
        aliases = {normalize(plain)}
        ci = _en(v.get("colour_index", {}))
        if ci:
            aliases.add(normalize(ci))
        docs.append(
            Doc(
                id=f"off_e{code}",
                type="additive",
                domain="food",
                name=f"{plain} (E{code})",
                aliases=sorted(aliases),
                codes=[code] + ([normalize(ci).replace(" ", "")] if ci else []),
                concern=concern,
                concern_reason=reason,
                facts=facts,
                role=role,
            )
        )
    return docs


# --------------------------------------------------------------------------- imported (tier 2) sources

EU_COSMETICS_REG = {
    "title": "Regulation (EC) No 1223/2009 on cosmetic products",
    "url": "https://eur-lex.europa.eu/eli/reg/2009/1223/oj",
}
ANNEX_MEANING = {
    "II": "Annex II (substances prohibited in cosmetic products)",
    "III": "Annex III (substances allowed only with restrictions, such as concentration limits or warnings)",
    "IV": "Annex IV (approved colourants)",
    "V": "Annex V (approved preservatives, with conditions)",
    "VI": "Annex VI (approved UV filters, with conditions)",
}
_ANNEX_REF = re.compile(r"\b(VI|IV|V|III|II)/(\d+[a-z]?)\b")


def _display_name(name: str) -> str:
    """'GLYCOL DISTEARATE' -> 'Glycol Distearate'; keeps 'PEG-100', 'EDTA', 'CI 77891' upper-case."""
    if not name.isupper():
        return name
    return " ".join(w if (any(ch.isdigit() for ch in w) or len(w) <= 4 and w.isalpha() and w in
                          {"PEG", "PPG", "EDTA", "CI", "BHT", "BHA", "DEA", "MEA", "TEA", "PVP", "HDI"})
                    else w.capitalize() for w in name.split())


def load_obf_ingredients() -> list[Doc]:
    """Cosmetic ingredients from Open Beauty Facts, whose taxonomy is built from the EU CosIng inventory."""
    if not config.OBF_INGREDIENTS_FILE.exists():
        _download(config.OBF_INGREDIENTS_URL, config.OBF_INGREDIENTS_FILE)
    data = json.loads(config.OBF_INGREDIENTS_FILE.read_text(encoding="utf-8"))
    docs = []
    for key, v in data.items():
        raw_name = _en(v.get("name", {}))
        if not raw_name or not key.startswith("en:"):
            continue
        name = _display_name(raw_name.strip())
        ref = _en(v.get("cosing", {}))
        date = (_en(v.get("inci_update_date", {})) or "")[-4:]
        record = f"CosIng record {ref}" + (f", dated {date}" if date else "")
        cosing_src = {
            "title": f"EU CosIng: {name}" + (f" (record dated {date})" if date else ""),
            "url": f"https://ec.europa.eu/growth/tools-databases/cosing/details/{ref}" if ref
            else "https://ec.europa.eu/growth/tools-databases/cosing/",
        }
        obf_src = {"title": "Open Beauty Facts ingredients taxonomy (from CosIng)",
                   "url": f"https://world.openbeautyfacts.org/facets/ingredients/{key[3:]}"}
        functions = [f.strip().replace("en:", "").replace("-", " ")
                     for f in (_en(v.get("inci_functions", {})) or "").split(",") if f.strip()]
        facts = []
        role = f"Cosmetic ingredient used for {', '.join(functions)}" if functions else "Cosmetic ingredient"
        facts.append(Fact("description", f"{name}: {role.lower()}.", [cosing_src, obf_src]))
        desc = _en(v.get("inci_description", {}))
        if desc and desc.strip().lower() != raw_name.strip().lower():
            facts.append(Fact("description", f"Chemical description: {desc.strip()}.", [cosing_src]))

        restriction = (_en(v.get("inci_restriction", {})) or "").replace("‚", ",")
        annexes = _ANNEX_REF.findall(restriction)
        for annex, entry in annexes:
            facts.append(Fact(
                "regulation",
                f"Listed in {ANNEX_MEANING[annex]} of the EU Cosmetics Regulation, entry {entry} ({record}).",
                [cosing_src, EU_COSMETICS_REG],
            ))
        note = _ANNEX_REF.sub(" ", restriction).strip(" ,;")
        if note and annexes:
            facts.append(Fact("regulation", f"EU restriction details: {' '.join(note.split())} ({record}).",
                              [cosing_src]))

        found = {a for a, _ in annexes}
        if "II" in found:
            concern, reason = "high", f"Listed as prohibited (Annex II) in the EU Cosmetics Regulation ({record})."
        elif "III" in found:
            concern, reason = "moderate", f"Allowed only with restrictions (Annex III) in the EU ({record})."
        elif found & {"IV", "V", "VI"}:
            concern, reason = "low", f"On an EU approved list with conditions ({record})."
        else:
            concern, reason = "unknown", "No EU restriction recorded and no hazard data in the knowledge base."
        aliases = {normalize(raw_name)}
        if inn := _en(v.get("inn-name", {})):
            aliases.add(normalize(inn))
        docs.append(Doc(
            id=f"obf_{key[3:]}", type="cosmetic_ingredient", domain="cosmetic", name=name,
            aliases=sorted(a for a in aliases if a), codes=[], concern=concern, concern_reason=reason,
            facts=facts, role=role,
        ))
    return docs


def load_off_ingredients() -> list[Doc]:
    """Ordinary food ingredients (not additives) from the Open Food Facts ingredients taxonomy."""
    if not config.OFF_INGREDIENTS_FILE.exists():
        _download(config.OFF_INGREDIENTS_URL, config.OFF_INGREDIENTS_FILE)
    data = json.loads(config.OFF_INGREDIENTS_FILE.read_text(encoding="utf-8"))

    def readable(cid: str) -> str:
        entry = data.get(cid, {})
        return _en(entry.get("name", {})) or cid.split(":", 1)[-1].replace("-", " ")

    docs = []
    for key, v in data.items():
        name = _en(v.get("name", {}))
        if not name or not key.startswith("en:") or "e_number" in v or "additives_classes" in v:
            continue  # additives are already covered by the additives taxonomy
        src = {"title": "Open Food Facts ingredients taxonomy",
               "url": f"https://world.openfoodfacts.org/facets/ingredients/{key[3:]}"}
        parents = [readable(p) for p in v.get("parents", [])][:3]
        role = "Food ingredient" + (f" (a type of {', '.join(parents)})" if parents else "")
        facts = [Fact("description", f"{name.capitalize()}: {role.lower()}.", [src])]
        desc = _en(v.get("description", {}))
        if desc:
            facts.append(Fact("description", desc.strip()[:300], [src]))
        diet = [f"{k}: {_en(v[k])}" for k in ("vegan", "vegetarian") if _en(v.get(k, {}))]
        if diet:
            facts.append(Fact("description", "Diet suitability (Open Food Facts): " + "; ".join(diet) + ".", [src]))
        docs.append(Doc(
            id=f"offing_{key[3:]}", type="ingredient", domain="food", name=name.capitalize(),
            aliases=[normalize(name)], codes=[], concern="unknown",
            concern_reason="Ordinary food ingredient; the knowledge base has no additive or hazard data for it.",
            facts=facts, role=role,
        ))
    return docs


# --------------------------------------------------------------------------- KB object

class KnowledgeBase:
    """Tier 1 (curated + additives) is searched first and indexed for hybrid search.
    Tier 2 (imported ingredient lists) is used only for name lookups when tier 1 has no match."""

    def __init__(self, docs: list[Doc], extra_docs: list[Doc] | None = None):
        self.docs = docs
        self.extra_docs = extra_docs or []
        self.by_id = {d.id: d for d in self.extra_docs}
        self.by_id.update({d.id: d for d in docs})
        self.by_alias_extra: dict[str, list[Doc]] = {}
        for d in self.extra_docs:
            for a in {singular(a) for a in d.aliases}:
                self.by_alias_extra.setdefault(a, []).append(d)
        self.max_extra_words = max((len(a.split()) for a in self.by_alias_extra), default=0)
        # curated docs come first so they win lookups
        self.by_code: dict[str, list[Doc]] = {}
        self.by_alias: dict[str, list[Doc]] = {}
        for d in sorted(docs, key=lambda d: d.type == "additive"):
            for c in d.codes:
                self.by_code.setdefault(c, []).append(d)
            for a in {singular(a) for a in d.aliases}:
                self.by_alias.setdefault(a, []).append(d)
        self.aliases_longest_first = sorted(self.by_alias, key=len, reverse=True)

    def lookup_code(self, code: str) -> list[Doc]:
        for c in code_candidates(code):
            if c in self.by_code:
                return self.by_code[c]
        return []


@lru_cache(maxsize=2)
def load_kb(include_imports: bool = True) -> KnowledgeBase:
    extra = load_obf_ingredients() + load_off_ingredients() if include_imports else []
    return KnowledgeBase(load_curated() + load_off_additives(), extra)
