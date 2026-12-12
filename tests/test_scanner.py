"""Barcode scanner tests. All offline: network calls are replaced with fixtures."""

import io
from pathlib import Path

import pytest

from labellens import scanner

COLA = {  # trimmed copy of the Open Food Facts record for 5449000000996
    "code": "5449000000996", "product_name": "Coca-Cola Original", "brands": "Coca-Cola", "quantity": "330 ml",
    "product_quantity": 330, "product_quantity_unit": "ml", "serving_size": "1 portion (330 ml)",
    "nutriscore_grade": "e", "nova_group": 4, "categories_tags_en": ["Beverages", "Sodas", "Colas", "pt:bebidas"],
    "countries_tags_en": ["India", "France"], "ingredients_text_en": "Carbonated water, sugar, colour (caramel E150d)",
    "nutriments": {"energy-kcal_100g": 44, "energy-kcal_serving": 145, "energy-kj_100g": 185,
                   "energy-kj_serving": 610, "sugars_100g": 10.9, "sugars_serving": 36, "fat_100g": 0,
                   "sugars_unit": "g", "fat_unit": "g"},
}


def _price(price, currency, cc, country, date, ref, state=None, online=False):
    return scanner.Price(price=price, currency=currency, date=date, discounted=False, price_per=None,
                         store="Shop", city="City", country=country, country_code=cc, lat=None, lon=None,
                         online=online, proof="RECEIPT", osm_ref=ref, state=state)


# --------------------------------------------------------------------------- barcodes

@pytest.mark.parametrize("code,ok", [
    ("5449000000996", True), ("5449000000997", False),   # EAN-13, wrong check digit
    ("036000291452", True), ("96385074", True),          # UPC-A, EAN-8
    ("12345", False), ("54490000009a6", False),
])
def test_gtin_check_digit(code, ok):
    assert scanner.gtin_valid(code) is ok


def test_decode_barcode_from_photo():
    import zxingcpp
    from PIL import Image, ImageFilter

    bc = zxingcpp.create_barcode("8901058024425", zxingcpp.BarcodeFormat.EAN13)
    import numpy as np

    label = Image.fromarray(np.asarray(bc.to_image(scale=3))).convert("L")
    canvas = Image.new("L", (900, 600), 230)
    canvas.paste(label, (150, 200))
    photo = canvas.rotate(10, fillcolor=230).filter(ImageFilter.GaussianBlur(1))
    buf = io.BytesIO()
    photo.save(buf, format="JPEG", quality=70)
    assert scanner.decode_barcodes(buf.getvalue()) == ["8901058024425"]


def test_no_barcode_in_photo():
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (400, 300), "white").save(buf, format="PNG")
    assert scanner.decode_barcodes(buf.getvalue()) == []


def test_upc_and_ean_variants():
    assert scanner.code_variants("036000291452") == ["036000291452", "0036000291452"]
    assert scanner.code_variants("0036000291452") == ["0036000291452", "036000291452"]


# --------------------------------------------------------------------------- product and nutrition

def test_product_and_calories(monkeypatch):
    calls = []

    def fake_get(url, timeout=30):
        calls.append(url)
        return {"status": 1, "product": COLA} if "openfoodfacts" in url else None

    monkeypatch.setattr(scanner, "_get_json", fake_get)
    p = scanner.fetch_product("5449000000996")
    assert p.name == "Coca-Cola Original" and p.product_type == "food" and p.source == "Open Food Facts"
    assert p.categories == ["Beverages", "Sodas", "Colas"]          # language-prefixed tags dropped
    n = p.nutrition
    assert n.basis == "100 ml"                                     # drink: per 100 ml
    assert (n.kcal_100, n.kcal_serving, n.kcal_pack) == (44, 145, 145)
    assert not n.kcal_derived_from_kj
    assert p.nutriscore == "e" and p.nova_group == 4
    assert len(calls) == 1


def test_kcal_calculated_from_kj_when_missing():
    rec = {"product_quantity": 95, "product_quantity_unit": "g", "quantity": "95g",
           "nutriments": {"energy-kj_100g": 1544}}
    n = scanner.parse_nutrition(rec)
    assert n.kcal_100 == 369 and n.kcal_derived_from_kj         # 1544 / 4.184 = 369.0
    assert n.kcal_pack == round(369 * 95 / 100)


def test_no_whole_pack_energy_for_multipacks():
    rec = {"product_quantity": 1980, "product_quantity_unit": "ml", "quantity": "6 x 330 ml",
           "nutriments": {"energy-kcal_100g": 44}}
    assert scanner.parse_nutrition(rec).kcal_pack is None


def test_missing_nutrition_is_not_invented():
    assert scanner.parse_nutrition({"nutriments": {}}) is None
    assert scanner.parse_nutrition({"no_nutrition_data": "on", "nutriments": {"energy-kcal_100g": 1}}) is None


def test_cosmetic_has_no_nutrition(monkeypatch):
    rec = {"code": "3600523", "product_name": "Shampoo", "nutriments": {"energy-kcal_100g": 5}}
    monkeypatch.setattr(scanner, "_get_json",
                        lambda url, timeout=30: {"status": 1, "product": rec} if "openbeautyfacts" in url else None)
    p = scanner.fetch_product("3600523000004")
    assert p.product_type == "cosmetic" and p.nutrition is None


def test_unknown_barcode_returns_none(monkeypatch):
    monkeypatch.setattr(scanner, "_get_json", lambda url, timeout=30: None)
    assert scanner.fetch_product("5449000000996") is None


# --------------------------------------------------------------------------- prices

def test_fetch_prices_parses_and_filters(monkeypatch):
    items = [
        {"price": 0.99, "currency": "EUR", "date": "2024-11-15", "price_is_discounted": False,
         "location": {"type": "OSM", "osm_type": "NODE", "osm_id": 428060860, "osm_name": "Franprix",
                      "osm_address_city": "Paris", "osm_address_country": "France métropolitaine",
                      "osm_address_country_code": "FR", "osm_lat": 48.84, "osm_lon": -2.37},
         "proof": {"type": "RECEIPT"}},
        {"price": 1.1, "currency": None, "date": None, "location": {}},           # no currency: dropped
        {"price": 1.1, "currency": "EUR", "date": "2026-01-01", "duplicate_of": 5, "location": {}},  # duplicate
    ]
    monkeypatch.setattr(scanner, "_get_json", lambda url, timeout=30: {"items": items, "pages": 1})
    prices = scanner.fetch_prices("5449000000996")
    assert len(prices) == 1
    p = prices[0]
    assert p.country == "France"                         # English name from the ISO code
    assert p.lon == -2.37                                # negative coordinates are kept
    assert p.osm_ref == "N428060860" and p.proof == "RECEIPT"


def test_states_from_openstreetmap(monkeypatch, tmp_path):
    monkeypatch.setattr(scanner, "GEOCODE_CACHE", tmp_path / "geo.json")
    prices = [_price(1, "EUR", "FR", "France", "2026-01-01", "N1"), _price(2, "EUR", "FR", "France", "2026-01-02", "N2")]
    monkeypatch.setattr(scanner, "_get_json", lambda url, timeout=60: [
        {"osm_type": "node", "osm_id": 1, "address": {"state": "Ile-de-France"}},
        {"osm_type": "node", "osm_id": 2, "address": {}},          # OSM has no state: not guessed
    ])
    assert scanner.add_states(prices) == 0
    assert prices[0].state == "Ile-de-France" and prices[1].state is None
    # second call uses the cache, no network
    monkeypatch.setattr(scanner, "_get_json", lambda *a, **k: pytest.fail("network used"))
    fresh = [_price(1, "EUR", "FR", "France", "2026-01-01", "N1")]
    scanner.add_states(fresh)
    assert fresh[0].state == "Ile-de-France"


def test_summary_by_country_and_state_with_conversion():
    rates = {"EUR": 1.0, "INR": 100.0}
    prices = [
        _price(3.0, "EUR", "FR", "France", "2026-05-01", "N1", "Ile-de-France"),
        _price(4.0, "EUR", "FR", "France", "2026-06-01", "N2", "Ile-de-France"),
        _price(5.0, "EUR", "FR", "France", "2024-01-01", "N3", None),
        _price(20.0, "INR", "IN", "India", "2026-12-01", "N4", "Karnataka"),
        _price(9.0, "XYZ", "ZZ", "Elsewhere", "2026-12-01", "N5", None),
    ]
    by_country = {g.region: g for g in scanner.summarize(prices, "country", "INR", rates)}
    fr = by_country["France"]
    assert (fr.n, fr.median, fr.low, fr.high, fr.latest) == (3, 4.0, 3.0, 5.0, "2026-06-01")
    assert fr.median_converted == 400.0
    assert by_country["India"].median_converted == 20.0
    assert by_country["Elsewhere"].median_converted is None      # no ECB rate: not converted

    by_state = {g.region for g in scanner.summarize(prices, "state")}
    assert {"Ile-de-France, France", "France (state not recorded)", "Karnataka, India"} <= by_state

    recent = scanner.summarize(prices, "country", since="2025-01-01")
    assert {g.region: g.n for g in recent}["France"] == 2


def test_convert():
    rates = {"EUR": 1.0, "INR": 100.0, "USD": 1.08}
    assert scanner.convert(10, "INR", "INR", rates) == 10
    assert scanner.convert(108, "USD", "INR", rates) == pytest.approx(10000)
    assert scanner.convert(1, "XYZ", "INR", rates) is None


# --------------------------------------------------------------------------- UI

def test_scan_tab_shows_product_calories_and_prices(monkeypatch):
    from streamlit.testing.v1 import AppTest

    product = scanner._product_from(COLA, "5449000000996", "Open Food Facts", "world.openfoodfacts.org")
    prices = [_price(0.99, "EUR", "FR", "France", "2024-11-15", "N1", "Ile-de-France"),
              _price(40.0, "INR", "IN", "India", "2026-12-01", "N2", "Maharashtra")]
    monkeypatch.setattr(scanner, "fetch_product", lambda code: product)
    monkeypatch.setattr(scanner, "fetch_prices", lambda code: list(prices))
    monkeypatch.setattr(scanner, "add_states", lambda ps: 0)
    monkeypatch.setattr(scanner, "fx_rates", lambda: ("2026-12-11", {"EUR": 1.0, "INR": 100.0}))

    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=180).run()
    at.text_input(key="barcode_typed").set_value("5449000000997").run()        # bad check digit
    next(b for b in at.button if b.label == "Look up product").click().run()
    assert any("not a valid" in e.value for e in at.error)

    at.text_input(key="barcode_typed").set_value("5449000000996").run()
    next(b for b in at.button if b.label == "Look up product").click().run()
    assert not at.exception
    assert any(s.value == "Coca-Cola Original" for s in at.subheader)
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["kcal per 100 ml"] == "44"
    assert metrics["kcal per serving (1 portion (330 ml))"] == "145"
    tables = [df.value for df in at.dataframe]
    summary = next(t for t in tables if "Region" in t.columns)
    assert set(summary["Region"]) == {"France", "India"}
    rows = {r["Region"]: r for r in summary.to_dict("records")}
    assert rows["France"]["Median"] == "0.99 EUR" and rows["India"]["Median"] == "40.00 INR"
    # both currencies have one report; the first (EUR) is the default comparison currency
    assert rows["France"]["Median in EUR"] == "0.99 EUR" and rows["India"]["Median in EUR"] == "0.40 EUR"

    # the database ingredient list can be decoded with the existing pipeline (evidence-only mode)
    at.toggle(key="use_llm").set_value(False).run()
    next(b for b in at.button if b.label == "Decode these ingredients").click().run()
    assert not at.exception
    assert any(m.label == "Ingredients" and m.value == "3" for m in at.metric)
