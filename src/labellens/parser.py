"""Deterministic parser for ingredient lists.

Turns a label such as
    "Sugar, Emulsifiers (Soy Lecithin (322), 471), Preservative (211), Edible Vegetable Oil (Palmolein)"
into structured ingredients with names, E/INS codes, percentages and sub-ingredients.
No LLM is involved, so this step is fast, free and unit-testable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Text after these markers is not part of the ingredient list.
_STOP_MARKERS = re.compile(
    r"\b(allergen(?:s|ic)? (?:information|advice|declaration)|nutrition(?:al)? (?:information|facts)|"
    r"best before|use by|net (?:wt|weight|quantity|qty)|mfd|manufactured by|marketed by|storage|"
    r"store in|directions|how to use|batch no|mrp)\b",
    re.I,
)
_HEADER = re.compile(r"^\s*(ingredients?|ingr[ée]dients|composition)\s*[:\-]?\s*", re.I)
_CONTAINS = re.compile(r"^(?:it\s+)?contains?\s+(?:added\s+)?(?:permitted\s+)?", re.I)
# Label statements that are not ingredients.
_NOT_INGREDIENT = re.compile(
    r"^(?:contains?\s+)?(?:no\s|a source of phenylalanine|source of phenylalanine|may contain traces|"
    r"traces? of|added flavou?rs? only|nature identical flavou?ring substances? only$)",
    re.I,
)
# "Noodles: Wheat flour" - short section header before the first ingredient of a group.
_SECTION = re.compile(r"^\s*([A-Za-z][A-Za-z ]{0,30}?)\s*:\s*(?=\S)")
_PERCENT = re.compile(r"(\d+(?:[.,]\d+)?)\s*%")
# A code: optional E / INS prefix, 3-4 digits, optional letter or roman sub-index.
_CODE_BODY = r"(\d{3,4})\s*(?:\(\s*([ivx]{1,4})\s*\)|([a-d]|[ivx]{1,4})\b)?"
_PREFIXED_CODE = re.compile(r"\b(?:e|ins)\s*-?\s*" + _CODE_BODY, re.I)
_BARE_CODE = re.compile(r"^\s*" + _CODE_BODY + r"\s*$", re.I)
_CI_CODE = re.compile(r"\bci\s*(\d{5})\b", re.I)


@dataclass
class Ingredient:
    raw: str
    name: str
    codes: list[str] = field(default_factory=list)
    percent: float | None = None
    sub_ingredients: list["Ingredient"] = field(default_factory=list)

    def all_codes(self) -> list[str]:
        codes = list(self.codes)
        for s in self.sub_ingredients:
            codes += s.all_codes()
        return codes


def split_top_level(text: str, seps: str = ",;") -> list[str]:
    """Split on separators that are not inside brackets."""
    parts, depth, buf = [], 0, []
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        if ch in seps and depth == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return [p.strip(" .\n\t*") for p in parts if p.strip(" .\n\t*")]


def _outer_groups(text: str) -> tuple[str, list[str]]:
    """Return text outside brackets and the list of top-level bracket contents."""
    outside, groups, depth, buf = [], [], 0, []
    for ch in text:
        if ch in "([{":
            if depth == 0:
                buf = []
            else:
                buf.append(ch)
            depth += 1
        elif ch in ")]}" and depth > 0:
            depth -= 1
            if depth == 0:
                groups.append("".join(buf))
            else:
                buf.append(ch)
        elif depth > 0:
            buf.append(ch)
        else:
            outside.append(ch)
    if depth > 0:  # unclosed bracket (common in OCR output)
        groups.append("".join(buf))
    return "".join(outside), groups


def _fmt_code(m: re.Match) -> str:
    num, roman_paren, suffix = m.group(1), m.group(2), m.group(3)
    return num + (roman_paren or suffix or "").lower()


def _valid(code: str) -> bool:
    return 100 <= int(re.match(r"\d+", code).group()) <= 1599


def extract_codes(text: str) -> tuple[list[str], str]:
    """Pull E/INS/CI codes out of text; return (codes, text without codes)."""
    codes = []
    for m in _PREFIXED_CODE.finditer(text):
        if _valid(m.group(1)):
            codes.append(_fmt_code(m))
    text = _PREFIXED_CODE.sub(" ", text)
    for m in _CI_CODE.finditer(text):
        codes.append("ci" + m.group(1))
    text = _CI_CODE.sub(" ", text)
    return codes, text


def parse_item(raw: str) -> Ingredient:
    raw = raw.strip()
    if (m := _SECTION.match(raw)) and len(m.group(1).split()) <= 3:
        raw = raw[m.end():]
    text = _CONTAINS.sub("", raw)
    # "503(ii)" -> "503ii" so the sub-index is not mistaken for a bracketed sub-ingredient
    text = re.sub(r"(\d{3,4})\s*\(\s*([ivx]{1,4})\s*\)", r"\1\2", text, flags=re.I)
    percent = None
    if pm := _PERCENT.search(text):
        percent = float(pm.group(1).replace(",", "."))
        text = _PERCENT.sub(" ", text)

    outside, groups = _outer_groups(text)
    codes, outside = extract_codes(outside)
    subs: list[Ingredient] = []
    for g in groups:
        for part in split_top_level(g, ",;&") if not _looks_like_phrase(g) else [g]:
            part = part.strip()
            if not part or _PERCENT.fullmatch(part):
                continue
            if bm := _BARE_CODE.match(part):
                if _valid(bm.group(1)):
                    codes.append(_fmt_code(bm))
                continue
            part_codes, rest = extract_codes(part)
            if part_codes and not re.sub(r"[\s,()]", "", rest):  # "INS 503ii" / "E500ii" / "CI 77891"
                codes += part_codes
                continue
            sub = parse_item(part)
            if sub.name or sub.codes:
                # "Preservative (INS 211)": code-only groups attach to the parent
                if not sub.name and not sub.sub_ingredients:
                    codes += sub.codes
                else:
                    subs.append(sub)
    name = re.sub(r"\s+", " ", re.sub(r"[:*]", " ", outside)).strip(" -,.")
    if not name and codes and not subs:  # "CI 19140" or "(211)" on its own
        name = re.sub(r"\s+", " ", raw).strip(" ()")
    if not name and len(subs) == 1 and not codes:  # "(Palmolein)" alone -> promote it
        return Ingredient(raw=raw, name=subs[0].name, codes=subs[0].codes, percent=percent,
                          sub_ingredients=subs[0].sub_ingredients)
    return Ingredient(raw=raw, name=name, codes=codes, percent=percent, sub_ingredients=subs)


def _looks_like_phrase(group: str) -> bool:
    """'Natural & Nature Identical Flavouring Substances' is one phrase, not a list."""
    g = group.lower()
    return "," not in g and ";" not in g and "&" in g and ("flavour" in g or "flavor" in g or "colour" in g)


def clean_label_text(text: str) -> str:
    text = text.replace("\r", "\n")
    text = _HEADER.sub("", text)
    if m := _STOP_MARKERS.search(text):
        text = text[: m.start()]
    # line breaks inside a list are usually just wrapping
    return re.sub(r"\s*\n\s*", " ", text).strip()


def parse_ingredients(text: str) -> list[Ingredient]:
    """Parse a whole ingredient list into top-level ingredients."""
    text = clean_label_text(text)
    items: list[Ingredient] = []
    for raw in split_top_level(text, ",;"):
        # "... Flavouring Substances. Contains Permitted Natural Colour" -> split sentences
        for piece in re.split(r"\.\s+(?=[A-Z(])", raw):
            # "contains X and Y" statements list several additives
            if _CONTAINS.match(piece):
                body = _CONTAINS.sub("", piece)
                for p in split_top_level(re.sub(r"\s+and\s+(?![^(]*\))", ",", body, flags=re.I)):
                    items.append(parse_item(p))
            elif piece.strip():
                items.append(parse_item(piece))
    return [i for i in items if (i.name or i.codes or i.sub_ingredients) and not _NOT_INGREDIENT.match(i.raw)]
