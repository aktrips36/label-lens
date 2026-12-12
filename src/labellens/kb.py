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
    """Crude plural folding per word: colours -> colour, pectins -> pectin (not 'glass', 'gas')."""
    return " ".join(w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us", "is")) else w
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


# --------------------------------------------------------------------------- KB object

class KnowledgeBase:
    def __init__(self, docs: list[Doc]):
        self.docs = docs
        self.by_id = {d.id: d for d in docs}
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


@lru_cache(maxsize=1)
def load_kb() -> KnowledgeBase:
    return KnowledgeBase(load_curated() + load_off_additives())
