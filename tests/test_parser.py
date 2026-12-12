from labellens.parser import extract_codes, parse_ingredients, split_top_level


def names(items):
    return [i.name for i in items]


def test_split_respects_brackets():
    assert split_top_level("A (b, c), D [e, f], G") == ["A (b, c)", "D [e, f]", "G"]


def test_codes_in_brackets_attach_to_category():
    (item,) = parse_ingredients("Preservative (211)")
    assert item.name == "Preservative"
    assert item.codes == ["211"]


def test_prefixed_and_roman_codes():
    (item,) = parse_ingredients("Raising Agents [INS 503(ii), E500ii]")
    assert item.codes == ["503ii", "500ii"]


def test_nested_sub_ingredients_with_codes():
    (item,) = parse_ingredients("Emulsifiers (Soy Lecithin (322), 471)")
    assert item.codes == ["471"]
    assert item.sub_ingredients[0].name == "Soy Lecithin"
    assert item.sub_ingredients[0].codes == ["322"]


def test_percent_is_not_a_code():
    (item,) = parse_ingredients("Milk Solids (1.5%)")
    assert item.percent == 1.5
    assert item.codes == []


def test_header_and_stop_markers():
    items = parse_ingredients("INGREDIENTS: Sugar, Salt. Allergen information: contains milk. Best before 6 months")
    assert names(items) == ["Sugar", "Salt"]


def test_contains_statement_split_on_and():
    items = parse_ingredients("Sugar. Contains Permitted Synthetic Food Colour (102) and Added Flavours")
    assert names(items) == ["Sugar", "Synthetic Food Colour", "Added Flavours"]
    assert items[1].codes == ["102"]


def test_flavour_phrase_with_ampersand_is_one_item():
    (item,) = parse_ingredients("Added Flavours (Natural & Nature Identical Flavouring Substances)")
    assert len(item.sub_ingredients) == 1


def test_label_statements_are_dropped():
    items = parse_ingredients("Water, Sweetener (951). Contains a source of phenylalanine. Contains no fruit")
    assert names(items) == ["Water", "Sweetener"]


def test_section_headers_are_stripped():
    items = parse_ingredients("Noodles: Wheat Flour, Salt; Tastemaker: Mixed Spices")
    assert names(items) == ["Wheat Flour", "Salt", "Mixed Spices"]


def test_ci_codes_for_cosmetics():
    items = parse_ingredients("Aqua, CI 77891, CI 19140")
    assert items[1].codes == ["ci77891"] and items[1].name == "CI 77891"


def test_out_of_range_numbers_are_not_codes():
    codes, _ = extract_codes("E 2500 or E 050")
    assert codes == []
