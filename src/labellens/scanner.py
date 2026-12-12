"""Barcode scanner: product details, nutrition and crowd-sourced prices.

Sources (all open data, no API keys):
- Barcode decoding: zxing-cpp, locally (the photo never leaves the machine for this step).
- Product details and nutrition: Open Food Facts, then Open Beauty Facts (ODbL).
- Prices: Open Prices (prices.openfoodfacts.org), prices submitted by shoppers with a receipt or
  price-tag photo as proof. Coverage depends on the product and country.
- State/region of a store: OpenStreetMap Nominatim reverse geocoding of the store's coordinates,
  cached on disk and limited to 1 request per second (Nominatim usage policy).
- Currency comparison: ECB reference rates via the Frankfurter API.

Nothing here invents a number: a value the source does not have is returned as None and shown
as missing. The only derived values are labelled as such (kcal from kJ, whole-pack energy,
currency conversion).
"""

from __future__ import annotations

import io
import json
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import lru_cache

from . import config

UA = "LabelLens/0.1 (open-source student project)"
KJ_PER_KCAL = 4.184
GEOCODE_CACHE = config.PROCESSED_DIR / "geocode_cache.json"
MAX_GEOCODE_REQUESTS = 6  # per scan (up to 300 stores), to respect Nominatim's free service


# --------------------------------------------------------------------------- HTTP

def _get_json(url: str, timeout: int = 30) -> dict | None:
    """GET a JSON document. Returns None on 404; raises on other errors."""
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


# --------------------------------------------------------------------------- barcodes

def gtin_valid(code: str) -> bool:
    """Check digit test for EAN-8, UPC-A (12), EAN-13 and GTIN-14."""
    if not code.isdigit() or len(code) not in (8, 12, 13, 14):
        return False
    digits = [int(c) for c in code]
    body, check = digits[:-1], digits[-1]
    total = sum(d * (3 if i % 2 == 0 else 1) for i, d in enumerate(reversed(body)))
    return (10 - total % 10) % 10 == check


def clean_barcode(text: str) -> str:
    return "".join(ch for ch in text if ch.isdigit())


def decode_barcodes(image_bytes: bytes) -> list[str]:
    """Decode retail barcodes (EAN/UPC) in a photo. Returns valid GTINs, most likely first."""
    import zxingcpp
    from PIL import Image, ImageOps

    img = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("L")
    attempts = [img]
    if max(img.size) > 1600:  # very large phone photos decode faster and often better when smaller
        small = img.copy()
        small.thumbnail((1600, 1600))
        attempts.append(small)
    attempts.append(ImageOps.autocontrast(img))
    found: list[str] = []
    for candidate in attempts:
        for r in zxingcpp.read_barcodes(candidate, formats=zxingcpp.BarcodeFormat.AllRetail):
            code = clean_barcode(r.text)
            if gtin_valid(code) and code not in found:
                found.append(code)
        if found:
            break
    return found


# --------------------------------------------------------------------------- product

NUTRIENTS = [  # (Open Food Facts key, label)
    ("energy-kcal", "Energy (kcal)"),
    ("energy-kj", "Energy (kJ)"),
    ("fat", "Fat"),
    ("saturated-fat", "of which saturated"),
    ("trans-fat", "Trans fat"),
    ("carbohydrates", "Carbohydrates"),
    ("sugars", "of which sugars"),
    ("added-sugars", "Added sugars"),
    ("fiber", "Fibre"),
    ("proteins", "Protein"),
    ("salt", "Salt"),
    ("sodium", "Sodium"),
]


@dataclass
class Nutrition:
    basis: str                       # "100 g", "100 ml" or "100 g / 100 ml"
    serving_size: str | None
    rows: list[dict]                 # {"nutrient", "per_100", "per_serving", "unit"}
    kcal_100: float | None
    kcal_serving: float | None
    kcal_pack: float | None          # derived: kcal_100 x pack size / 100
    pack_size: str | None
    kcal_derived_from_kj: bool = False


@dataclass
class Product:
    code: str
    name: str | None
    brands: str | None
    quantity: str | None
    product_type: str                # "food" or "cosmetic"
    source: str                      # "Open Food Facts" / "Open Beauty Facts"
    url: str
    image_url: str | None
    categories: list[str]
    countries: list[str]
    ingredients_text: str | None
    nutrition: Nutrition | None
    nutriscore: str | None
    nova_group: int | None
    last_modified: str | None = None


PRODUCT_FIELDS = ",".join([
    "code", "product_name", "product_name_en", "brands", "quantity", "product_quantity", "product_quantity_unit",
    "image_front_url", "categories_tags_en", "countries_tags_en", "ingredients_text", "ingredients_text_en",
    "nutriments", "nutrition_data_per", "serving_size", "nutriscore_grade", "nova_group", "product_type",
    "last_modified_t", "no_nutrition_data",
])

SOURCES = [
    ("Open Food Facts", "world.openfoodfacts.org"),
    ("Open Beauty Facts", "world.openbeautyfacts.org"),
]


def _num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f >= 0 else None


def parse_nutrition(p: dict) -> Nutrition | None:
    n = p.get("nutriments") or {}
    if p.get("no_nutrition_data") in ("on", True) or not n:
        return None
    unit = (p.get("product_quantity_unit") or "").lower()
    # Open Food Facts stores "_100g" values per 100 ml for drinks (the key name stays "100g")
    basis = "100 ml" if unit in ("ml", "cl", "l") else "100 g" if unit in ("g", "kg") else "100 g / 100 ml"
    rows = []
    for key, label in NUTRIENTS:
        per100, serving = _num(n.get(f"{key}_100g")), _num(n.get(f"{key}_serving"))
        if per100 is None and serving is None:
            continue
        rows.append({"nutrient": label, "per_100": per100, "per_serving": serving,
                     "unit": n.get(f"{key}_unit") or ("kcal" if key == "energy-kcal" else "kJ" if key == "energy-kj" else "g")})
    if not rows:
        return None
    kcal_100, kcal_serv = _num(n.get("energy-kcal_100g")), _num(n.get("energy-kcal_serving"))
    derived = False
    if kcal_100 is None and (kj := _num(n.get("energy-kj_100g"))) is not None:
        kcal_100, derived = round(kj / KJ_PER_KCAL), True
        if (kj_s := _num(n.get("energy-kj_serving"))) is not None:
            kcal_serv = round(kj_s / KJ_PER_KCAL)
    pack_qty = _num(p.get("product_quantity"))
    quantity = p.get("quantity") or ""
    kcal_pack = pack_size = None
    # whole-pack energy only for a single pack in g/ml ("6 x 330 ml" multipacks are skipped)
    if kcal_100 is not None and pack_qty and unit in ("g", "ml") and "x" not in quantity.lower():
        kcal_pack, pack_size = round(kcal_100 * pack_qty / 100), f"{pack_qty:g} {unit}"
    return Nutrition(basis=basis, serving_size=p.get("serving_size"), rows=rows, kcal_100=kcal_100,
                     kcal_serving=kcal_serv, kcal_pack=kcal_pack, pack_size=pack_size,
                     kcal_derived_from_kj=derived)


def _product_from(p: dict, code: str, source: str, host: str) -> Product:
    is_beauty = source == "Open Beauty Facts" or p.get("product_type") == "beauty"
    grade = (p.get("nutriscore_grade") or "").lower()
    nova = p.get("nova_group")
    updated = p.get("last_modified_t")
    return Product(
        code=p.get("code") or code,
        name=p.get("product_name_en") or p.get("product_name") or None,
        brands=p.get("brands") or None,
        quantity=p.get("quantity") or None,
        product_type="cosmetic" if is_beauty else "food",
        source=source,
        url=f"https://{host}/product/{p.get('code') or code}",
        image_url=p.get("image_front_url") or None,
        categories=[c for c in p.get("categories_tags_en") or [] if ":" not in c][-4:],
        countries=[c for c in p.get("countries_tags_en") or [] if ":" not in c],
        ingredients_text=(p.get("ingredients_text_en") or p.get("ingredients_text") or "").strip() or None,
        nutrition=None if is_beauty else parse_nutrition(p),
        nutriscore=grade if grade in ("a", "b", "c", "d", "e") else None,
        nova_group=int(nova) if str(nova) in ("1", "2", "3", "4") else None,
        last_modified=date.fromtimestamp(updated).isoformat() if isinstance(updated, (int, float)) else None,
    )


def code_variants(code: str) -> list[str]:
    """UPC-A (12 digits) is stored as EAN-13 with a leading zero on Open Food Facts, and vice versa."""
    out = [code]
    if len(code) == 12:
        out.append("0" + code)
    elif len(code) == 13 and code.startswith("0"):
        out.append(code[1:])
    return out


def fetch_product(code: str) -> Product | None:
    for source, host in SOURCES:
        for variant in code_variants(code):
            data = _get_json(f"https://{host}/api/v2/product/{variant}.json?fields={PRODUCT_FIELDS}")
            if data and data.get("status") == 1 and data.get("product"):
                return _product_from(data["product"], variant, source, host)
    return None


# --------------------------------------------------------------------------- prices

@dataclass
class Price:
    price: float
    currency: str
    date: str | None
    discounted: bool
    price_per: str | None
    store: str | None
    city: str | None
    country: str | None
    country_code: str | None
    lat: float | None
    lon: float | None
    online: bool
    proof: str | None                 # RECEIPT / PRICE_TAG
    osm_ref: str | None = None        # "N428060860": OpenStreetMap node/way/relation of the store
    state: str | None = None


def country_name(code: str | None, fallback: str | None = None) -> str | None:
    """English country name from an ISO code (OpenStreetMap stores local names such as 'España')."""
    import pycountry

    c = pycountry.countries.get(alpha_2=code) if code and len(code) == 2 else None
    return getattr(c, "common_name", None) or (c.name if c else fallback)


def _location_country(loc: dict) -> tuple[str | None, str | None]:
    cc = (loc.get("osm_address_country_code") or "").upper() or None
    return country_name(cc, loc.get("osm_address_country")), cc


def fetch_prices(code: str, max_pages: int = 3) -> list[Price]:
    """All prices recorded for a barcode on Open Prices, newest first (up to 300)."""
    prices: list[Price] = []
    for variant in code_variants(code):
        page = 1
        while page <= max_pages:
            q = urllib.parse.urlencode({"product_code": variant, "size": 100, "page": page, "order_by": "-date"})
            data = _get_json(f"https://prices.openfoodfacts.org/api/v1/prices?{q}") or {}
            for it in data.get("items", []):
                price, currency = _num(it.get("price")), it.get("currency")
                if not price or not currency or it.get("duplicate_of"):
                    continue  # unusable without a positive price and a currency
                loc = it.get("location") or {}
                country, cc = _location_country(loc)
                online = loc.get("type") == "ONLINE"
                prices.append(Price(
                    price=price, currency=currency.upper(), date=it.get("date"),
                    discounted=bool(it.get("price_is_discounted")), price_per=it.get("price_per"),
                    store=loc.get("osm_name") or loc.get("osm_brand") or loc.get("website_url"),
                    city=loc.get("osm_address_city"), country=country if not online else "Online",
                    country_code=cc, lat=_coord(loc.get("osm_lat")), lon=_coord(loc.get("osm_lon")),
                    online=online, proof=(it.get("proof") or {}).get("type"),
                    osm_ref=_osm_ref(loc),
                ))
            if page >= (data.get("pages") or 1):
                break
            page += 1
        if prices:
            break
    return prices


def _osm_ref(loc: dict) -> str | None:
    kind, oid = (loc.get("osm_type") or "").upper(), loc.get("osm_id")
    return f"{kind[0]}{oid}" if kind in ("NODE", "WAY", "RELATION") and oid else None


def _coord(v) -> float | None:
    """Latitude/longitude can be negative, so they are not passed through _num()."""
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


# --------------------------------------------------------------------------- states (reverse geocoding)

def _load_geocache() -> dict:
    if GEOCODE_CACHE.exists():
        try:
            return json.loads(GEOCODE_CACHE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def add_states(prices: list[Price], max_requests: int = MAX_GEOCODE_REQUESTS) -> int:
    """Fill Price.state from the store's OpenStreetMap record (Nominatim /lookup, 50 stores per request).

    Returns the number of prices whose store could not be looked up in this call (left as None).
    A state is never guessed: if OpenStreetMap has none, it stays None.
    """
    cache = _load_geocache()
    todo = list(dict.fromkeys(p.osm_ref for p in prices if p.osm_ref and p.osm_ref not in cache))
    requests_made = 0
    for i in range(0, len(todo), 50):
        if requests_made >= max_requests:
            break
        batch = todo[i:i + 50]
        if requests_made:
            time.sleep(1.1)  # Nominatim usage policy: at most 1 request per second
        q = urllib.parse.urlencode({"osm_ids": ",".join(batch), "format": "jsonv2", "addressdetails": 1,
                                    "accept-language": "en"})
        try:
            results = _get_json(f"https://nominatim.openstreetmap.org/lookup?{q}", timeout=60) or []
        except Exception:  # noqa: BLE001 - lookups that fail are retried on a later scan
            results = None
        requests_made += 1
        if results is None:
            continue
        found = {}
        for r in results:
            ref = f"{(r.get('osm_type') or ' ')[0].upper()}{r.get('osm_id')}"
            addr = r.get("address", {})
            found[ref] = addr.get("state") or addr.get("region") or addr.get("province")
        for ref in batch:
            cache[ref] = found.get(ref)  # None = OpenStreetMap has no state for this store
    if requests_made:
        GEOCODE_CACHE.parent.mkdir(parents=True, exist_ok=True)
        GEOCODE_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=0), encoding="utf-8")
    missing = 0
    for p in prices:
        if p.osm_ref and p.osm_ref in cache:
            p.state = cache[p.osm_ref]
        elif not p.online:
            missing += 1
    return missing


# --------------------------------------------------------------------------- currency and summaries

@lru_cache(maxsize=4)
def _rates_for_day(day: str) -> tuple[str, dict]:
    data = _get_json("https://api.frankfurter.dev/v1/latest?base=EUR") or {}
    rates = dict(data.get("rates", {}))
    rates["EUR"] = 1.0
    return data.get("date", day), rates


def fx_rates() -> tuple[str, dict]:
    """(rate date, {currency: units per 1 EUR}) from ECB reference rates, cached per day."""
    return _rates_for_day(date.today().isoformat())


def convert(amount: float, frm: str, to: str, rates: dict) -> float | None:
    if frm == to:
        return amount
    if frm not in rates or to not in rates:
        return None
    return amount / rates[frm] * rates[to]


@dataclass
class PriceGroup:
    region: str
    currency: str
    n: int
    median: float
    low: float
    high: float
    latest: str | None
    median_converted: float | None = None
    stores: set = field(default_factory=set)


def summarize(prices: list[Price], by: str = "country", target: str | None = None,
              rates: dict | None = None, since: str | None = None) -> list[PriceGroup]:
    """Group prices by country or state (and currency), with median and range in the local currency."""
    groups: dict[tuple[str, str], list[Price]] = {}
    for p in prices:
        if since and (not p.date or p.date < since):
            continue
        if by == "state":
            region = ("Online" if p.online else
                      f"{p.state}, {p.country or 'Unknown country'}" if p.state else
                      f"{p.country or 'Unknown country'} (state not recorded)")
        else:
            region = p.country or "Unknown"
        groups.setdefault((region, p.currency), []).append(p)
    out = []
    for (region, cur), ps in groups.items():
        vals = [p.price for p in ps]
        g = PriceGroup(region=region, currency=cur, n=len(ps), median=statistics.median(vals), low=min(vals),
                       high=max(vals), latest=max((p.date for p in ps if p.date), default=None),
                       stores={p.store for p in ps if p.store})
        if target and rates:
            g.median_converted = convert(g.median, cur, target, rates)
        out.append(g)
    return sorted(out, key=lambda g: (-g.n, g.region))


def one_year_ago() -> str:
    return (date.today() - timedelta(days=365)).isoformat()
