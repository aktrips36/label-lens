"""LabelLens - Streamlit UI.  Run:  streamlit run app.py"""

import html
import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from labellens.kb import CONCERN_RANK  # noqa: E402
from labellens.pipeline import analyze_image, analyze_text, get_resolver  # noqa: E402
from labellens.samples import SAMPLES  # noqa: E402
from labellens import scanner  # noqa: E402

st.set_page_config(page_title="LabelLens - ingredient label decoder", page_icon="🔍", layout="wide")


def _groq_key_available() -> bool:
    """Key from the environment / .env, or from Streamlit secrets (Community Cloud)."""
    if os.getenv("GROQ_API_KEY"):
        return True
    try:
        key = st.secrets.get("GROQ_API_KEY")
    except Exception:  # noqa: BLE001 - no secrets file configured
        key = None
    if key:
        os.environ["GROQ_API_KEY"] = str(key)
        return True
    return False


HAS_KEY = _groq_key_available()

CONCERN_STYLE = {
    "high": ("#b42318", "#fef3f2", "High concern"),
    "moderate": ("#b54708", "#fffaeb", "Some concern"),
    "low": ("#067647", "#ecfdf3", "Low concern"),
    "unknown": ("#475467", "#f2f4f7", "Not in knowledge base"),
}
NO_DATA_LABEL = "No concern data"  # found in an imported list, but no hazard or regulatory data
BASIS_LABEL = {
    "disclosed": "Disclosed on the label",
    "commonly_used": "Commonly used for this term - not confirmed for this product",
    "not_applicable": "",
}

st.markdown(
    """
<style>
.badge {display:inline-block;padding:2px 10px;border-radius:999px;font-size:0.78rem;font-weight:600;margin-right:6px}
/* Cards inherit the theme's text colour and use a translucent background, so they stay
   readable in both light and dark mode (contrast checked against WCAG AA in both). */
.card {border:1px solid rgba(128,128,128,0.25);border-left-width:6px;border-radius:10px;padding:14px 18px;
       margin-bottom:12px;background:rgba(128,128,128,0.06);color:inherit}
.card h4 {margin:0 0 4px 0;font-size:1.05rem;color:inherit}
.card p, .card li, .card b, .card i {color:inherit}
.muted {color:inherit;opacity:0.78;font-size:0.85rem}
.chem {display:inline-block;background:rgba(128,128,128,0.16);color:inherit;border-radius:6px;padding:1px 8px;
       margin:2px 4px 2px 0;font-size:0.85rem}
sup a {text-decoration:none}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading knowledge base and search index...")
def warm_up():
    return get_resolver()


def badge(concern: str, found: bool = True) -> str:
    fg, bg, label = CONCERN_STYLE[concern]
    if concern == "unknown" and found:
        label = NO_DATA_LABEL
    return f'<span class="badge" style="color:{fg};background:{bg}">{label}</span>'


def cite_links(cites, ev_by_id) -> str:
    out = []
    for c in cites:
        ev = ev_by_id.get(c)
        if ev and ev.sources:
            src = ev.sources[0]
            out.append(f'<sup><a href="{html.escape(src["url"])}" target="_blank" '
                       f'title="{html.escape(src["title"])}">[{c}]</a></sup>')
        else:
            out.append(f"<sup>[{c}]</sup>")
    return "".join(out)


def render_card(card):
    fg, _, _ = CONCERN_STYLE[card.concern]
    ev_by_id = {e.id: e for e in card.evidence}
    parts = [f'<div class="card" style="border-left-color:{fg}">']
    parts.append(f"<h4>{html.escape(card.plain_name)}</h4>")
    parts.append(badge(card.concern, found=card.match_method != "none"))
    if card.match_method == "partial":
        parts.append('<span class="badge" style="color:#475467;background:#f2f4f7" '
                     'title="Matched on part of the name, e.g. low-fat cocoa powder -> cocoa powder">'
                     'Approximate match</span>')
    if card.is_vague:
        parts.append('<span class="badge" style="color:#5925dc;background:#f4f3ff">Vague label term</span>')
    parts.append(f'<div class="muted">On label: <i>{html.escape(card.label_text)}</i></div>')
    parts.append(f"<p style='margin:8px 0'>{html.escape(card.what_it_is)}</p>")
    if card.likely_chemicals:
        basis = BASIS_LABEL.get(card.chemicals_basis, "")
        parts.append(f"<div class='muted'><b>Chemicals</b>{' · ' + basis if basis else ''}</div><div>")
        parts += [f'<span class="chem">{html.escape(c)}</span>' for c in card.likely_chemicals]
        parts.append("</div>")
    if card.effects:
        parts.append("<div class='muted' style='margin-top:8px'><b>Effects on the body and regulation</b></div><ul style='margin:4px 0'>")
        for eff in card.effects:
            parts.append(f"<li>{html.escape(eff.text)} {cite_links(eff.cites, ev_by_id)}</li>")
        parts.append("</ul>")
    elif card.concern != "unknown":
        parts.append("<div class='muted'>No specific health effects recorded in the knowledge base.</div>")
    parts.append(f"<div class='muted'>Why this level: {html.escape(card.concern_reason)}</div>")
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)

    cited = {c for eff in card.effects for c in eff.cites}
    if card.evidence:
        with st.expander(f"Evidence and sources ({len(card.evidence)} facts, match: {card.match_method})"):
            for e in card.evidence:
                mark = "✅ " if e.id in cited else ""
                links = ", ".join(f"[{s['title']}]({s['url']})" for s in e.sources) or "curated description"
                st.markdown(f"{mark}**{e.id}** · *{e.doc_name}* · {e.text}  \n<small>Source: {links}</small>",
                            unsafe_allow_html=True)


def render_report(report):
    expl = report.explanation
    title = report.product_name or "Your product"
    st.subheader(f"{title} · {report.product_type}")
    counts = report.concern_counts
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ingredients", len(expl.cards))
    c2.metric("High concern", counts["high"])
    c3.metric("Some concern", counts["moderate"])
    c4.metric("Vague terms decoded", sum(c.is_vague for c in expl.cards))

    if expl.summary:
        all_ev = {e.id: e for c in expl.cards for e in c.evidence}
        st.markdown(
            f"<div class='card' style='border-left-color:#1570ef'><b>Summary.</b> {html.escape(expl.summary.text)} "
            f"{cite_links(expl.summary.cites, all_ev)}</div>",
            unsafe_allow_html=True,
        )
    if expl.stats.get("mode") == "fallback":
        st.warning("The AI explanation step failed, so the evidence is shown directly. "
                   f"({expl.stats.get('error', '')[:160]})")

    order = st.radio("Order", ["Highest concern first", "Label order"], horizontal=True, label_visibility="collapsed")
    cards = expl.cards
    if order == "Highest concern first":
        cards = sorted(cards, key=lambda c: (-CONCERN_RANK[c.concern], c.index))
    for card in cards:
        render_card(card)

    with st.expander("Pipeline details"):
        st.write({k: f"{v:.0f} ms" for k, v in report.timings.items()})
        st.write(expl.stats)
        st.text(report.ingredients_text)


# ----------------------------------------------------------------------------- barcode scanner
NOVA_MEANING = {1: "unprocessed or minimally processed", 2: "processed culinary ingredient",
                3: "processed food", 4: "ultra-processed"}


@st.cache_data(ttl=3600, show_spinner=False)
def lookup_product(code: str):
    return scanner.fetch_product(code)


@st.cache_data(ttl=3600, show_spinner=False)
def lookup_prices(code: str):
    prices = scanner.fetch_prices(code)
    missing = scanner.add_states(prices) if prices else 0
    return prices, missing


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def lookup_rates():
    return scanner.fx_rates()


def _fmt(v, digits=1):
    """Nutrition values: up to `digits` decimals without trailing zeros (10.9, 0, 539)."""
    if v is None:
        return ""
    return f"{v:,.{digits}f}".rstrip("0").rstrip(".") if digits else f"{v:,.0f}"


def _table_height(rows: int, max_rows: int = 20) -> int:
    """Height that shows every row (up to max_rows) without an inner scrollbar."""
    return 38 + 35 * min(rows, max_rows)


def _money(v):
    return f"{v:,.2f}"


def render_nutrition(product):
    n = product.nutrition
    if product.product_type != "food":
        st.caption("Calories apply to food only; this product is listed as a cosmetic.")
        return
    if n is None:
        st.info("Open Food Facts has no nutrition data for this product yet.")
        return
    st.markdown("##### Calories and nutrition")
    m1, m2, m3 = st.columns(3)
    derived = " (calculated from kJ)" if n.kcal_derived_from_kj else ""
    m1.metric(f"kcal per {n.basis}", _fmt(n.kcal_100, 0) or "not given", help="As recorded on Open Food Facts" + derived)
    m2.metric(f"kcal per serving{f' ({n.serving_size})' if n.serving_size else ''}",
              _fmt(n.kcal_serving, 0) or "not given")
    m3.metric(f"kcal whole pack{f' ({n.pack_size})' if n.pack_size else ''}", _fmt(n.kcal_pack, 0) or "n/a",
              help="Calculated: kcal per 100 × pack size ÷ 100. Not shown for multipacks.")
    st.dataframe(
        [{"Nutrient": r["nutrient"], f"Per {n.basis}": f"{_fmt(r['per_100'], 2)} {r['unit']}" if r["per_100"] is not None else "",
          "Per serving": f"{_fmt(r['per_serving'], 2)} {r['unit']}" if r["per_serving"] is not None else ""}
         for r in n.rows],
        hide_index=True, height=_table_height(len(n.rows)),
    )
    notes = []
    if product.nutriscore:
        notes.append(f"Nutri-Score **{product.nutriscore.upper()}** (A best, E worst)")
    if product.nova_group:
        notes.append(f"NOVA group **{product.nova_group}**: {NOVA_MEANING[product.nova_group]}")
    if notes:
        st.markdown(" · ".join(notes))


def render_prices(code: str):
    st.markdown("##### Prices reported by shoppers")
    with st.spinner("Fetching prices and store locations..."):
        try:
            prices, missing = lookup_prices(code)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not reach Open Prices: {exc}")
            return
    if not prices:
        st.info("No prices have been recorded for this barcode on Open Prices yet. "
                "Anyone can add one at [prices.openfoodfacts.org](https://prices.openfoodfacts.org).")
        return
    currencies = sorted({p.currency for p in prices})
    try:
        rate_date, rates = lookup_rates()
    except Exception:  # noqa: BLE001
        rate_date, rates = None, {}
    c1, c2, c3 = st.columns([1.2, 1, 1])
    by = c1.radio("Group by", ["Country", "State / region"], horizontal=True)
    options = sorted(set(currencies) | set(rates)) if rates else currencies
    common = max(currencies, key=lambda c: sum(p.currency == c for p in prices))
    target = c2.selectbox("Compare in", options, index=options.index(common))
    recent = c3.checkbox("Last 12 months only", value=False)
    since = scanner.one_year_ago() if recent else None
    groups = scanner.summarize(prices, "state" if by != "Country" else "country", target, rates, since)
    if not groups:
        st.info("No prices in the last 12 months.")
        return
    st.dataframe(
        [{"Region": g.region, "Prices": g.n, "Median": f"{_money(g.median)} {g.currency}",
          "Lowest": f"{_money(g.low)} {g.currency}", "Highest": f"{_money(g.high)} {g.currency}",
          "Latest report": g.latest or "", f"Median in {target}":
              (f"{_money(g.median_converted)} {target}" if g.median_converted is not None else "no ECB rate")}
         for g in groups],
        hide_index=True, height=_table_height(len(groups), max_rows=15),
        column_config={"Region": st.column_config.TextColumn(width="medium"),
                       "Prices": st.column_config.NumberColumn(width="small")},
    )
    shown = [p for p in prices if not since or (p.date and p.date >= since)]
    with st.expander(f"All {len(shown)} price reports"):
        st.dataframe(
            [{"Date": p.date or "", "Price": _money(p.price), "Currency": p.currency,
              "Per": (p.price_per or "item").lower(), "Discounted": "yes" if p.discounted else "",
              "Store": p.store or "", "City": p.city or "", "State / region": p.state or "",
              "Country": p.country or "", "Proof": (p.proof or "").replace("_", " ").lower()}
             for p in shown],
            hide_index=True,
        )
    caveats = ["Prices are submitted by shoppers to [Open Prices](https://prices.openfoodfacts.org) with a receipt "
               "or price-tag photo; single reports can be wrong or out of date, so check the date and count."]
    if rate_date:
        caveats.append(f"Conversion uses ECB reference rates of {rate_date} and is approximate.")
    if missing:
        caveats.append(f"{missing} reports have no state yet (looked up from OpenStreetMap on the next scan).")
    caveats.append("States come from the store's OpenStreetMap record.")
    st.caption(" ".join(caveats))


def scan_tab(ptype: str, use_llm: bool):
    st.markdown("Scan a product barcode for its details, **calories** (food) and **prices** reported in "
                "different countries and states.")
    c1, c2 = st.columns(2)
    with c1:
        photo = st.file_uploader("Photo of the barcode", type=["png", "jpg", "jpeg", "webp"], key="barcode_photo")
        if st.toggle("Use camera", key="barcode_cam_on"):
            photo = st.camera_input("Point the camera at the barcode", key="barcode_cam") or photo
    with c2:
        typed = st.text_input("Or type the barcode number", placeholder="e.g. 8901058024425", key="barcode_typed",
                              help="The digits under the barcode. If you also give a photo, the typed number is used.")
    if st.button("Look up product", type="primary", disabled=not (photo or typed.strip())):
        code = None
        if typed.strip():
            code = scanner.clean_barcode(typed)
            if not scanner.gtin_valid(code):
                st.error(f"{code or typed!r} is not a valid EAN/UPC barcode (wrong length or check digit). "
                         "Please check the number.")
                code = None
        else:
            found = scanner.decode_barcodes(photo.getvalue())
            if not found:
                st.error("No barcode found in the photo. Try a sharper, closer photo with the whole barcode "
                         "visible, or type the number printed under it.")
            else:
                code = found[0]
                if len(found) > 1:
                    st.info(f"Several barcodes found ({', '.join(found)}); using {code}.")
        if code:
            with st.spinner(f"Looking up {code}..."):
                try:
                    st.session_state["scan"] = {"code": code, "product": lookup_product(code)}
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Could not reach Open Food Facts: {exc}")
                    st.session_state.pop("scan", None)

    scan = st.session_state.get("scan")
    if not scan:
        return None
    code, product = scan["code"], scan["product"]
    st.divider()
    if product is None:
        st.warning(f"Barcode **{code}** is not in Open Food Facts or Open Beauty Facts. "
                   "You can still see any prices recorded for it below.")
        render_prices(code)
        return None
    if product.image_url:
        left, right = st.columns([1, 3])
        with left:
            st.image(product.image_url, width="stretch")
    else:
        right = st.container()
    with right:
        st.subheader(product.name or "Unnamed product")
        facts = [f"**Brand:** {product.brands}" if product.brands else None,
                 f"**Quantity:** {product.quantity}" if product.quantity else None,
                 f"**Barcode:** {product.code}",
                 f"**Type:** {product.product_type}"]
        st.markdown(" · ".join(f for f in facts if f))
        if product.categories:
            st.markdown("**Category:** " + " › ".join(product.categories))
        if product.countries:
            st.markdown("**Sold in:** " + ", ".join(product.countries[:12])
                        + (f" and {len(product.countries) - 12} more" if len(product.countries) > 12 else ""))
        st.caption(f"Source: [{product.source}]({product.url})"
                   + (f", last edited {product.last_modified}" if product.last_modified else "")
                   + ". Product data is crowd-sourced; check it against the pack.")
    render_nutrition(product)
    render_prices(product.code)

    st.markdown("##### Ingredients")
    if not product.ingredients_text:
        st.info("No ingredient list recorded for this product. Use the photo tab to read it from the label.")
        return None
    text = st.text_area("Ingredient list from the database (edit it if it differs from your pack)",
                        value=product.ingredients_text, height=110, key=f"scan_ing_{product.code}")
    if st.button("Decode these ingredients", key="scan_decode", disabled=not text.strip()):
        with st.spinner("Checking each ingredient..."):
            return analyze_text(text, product.product_type if ptype == "auto" else ptype, use_llm,
                                product_name=product.name)
    return None


# ----------------------------------------------------------------------------- layout
st.title("🔍 LabelLens")
st.caption("Decode ingredient labels: what vague terms like *fragrance*, *flavouring* or *preservative (211)* "
           "really mean, and what the evidence says about their effects on the body.")

with st.sidebar:
    st.header("Settings")
    ptype = st.radio("Product type", ["auto", "food", "cosmetic"], format_func=str.capitalize)
    use_llm = st.toggle("Plain-language AI explanations", value=HAS_KEY, key="use_llm", disabled=not HAS_KEY,
                        help="Off = show knowledge-base evidence only, no LLM call.")
    if not HAS_KEY:
        st.caption("AI features are off: no GROQ_API_KEY is configured. Evidence, barcode scanning "
                   "and prices still work.")
    st.divider()
    st.markdown(
        "**How it works**\n"
        "1. A vision model reads the ingredient list from your photo\n"
        "2. A rule-based parser splits ingredients, E/INS codes and brackets\n"
        "3. Each ingredient is matched by code, name or hybrid search (BM25 + embeddings)\n"
        "4. An LLM explains it using only cited evidence; uncited claims are removed\n\n"
        "Concern levels come from curated rules, not from the AI."
    )
    st.divider()
    st.caption("For information only, not medical advice. Hazard classifications describe strength of "
               "evidence, not the risk from normal use.")

warm_up()
tab_photo, tab_text, tab_sample, tab_scan = st.tabs(
    ["📷 Photo of label", "✍️ Paste ingredients", "🧪 Try an example", "📦 Scan barcode"])

report = None
with tab_scan:
    report = scan_tab(ptype, use_llm)
with tab_photo:
    if not HAS_KEY:
        st.info("Reading a label photo needs the vision model, which needs a GROQ_API_KEY. "
                "Paste the ingredients instead, or scan the barcode.")
    up = st.file_uploader("Upload a clear photo of the ingredient list", type=["png", "jpg", "jpeg", "webp"])
    if up and st.button("Analyze photo", type="primary", disabled=not HAS_KEY):
        st.image(up, width=360)
        with st.spinner("Reading the label and checking each ingredient..."):
            try:
                report = analyze_image(up.getvalue(), up.type or "image/png", ptype, use_llm)
            except Exception as exc:  # noqa: BLE001
                st.error(str(exc))
with tab_text:
    txt = st.text_area("Ingredient list", height=140,
                       placeholder="e.g. Sugar, Edible Vegetable Oil (Palmolein), Emulsifier (471), Preservative (211)...")
    if st.button("Analyze text", type="primary", disabled=not txt.strip()):
        with st.spinner("Checking each ingredient..."):
            report = analyze_text(txt, ptype, use_llm)
with tab_sample:
    name = st.selectbox("Example label", list(SAMPLES))
    stype, stext = SAMPLES[name]
    st.code(stext, language=None, wrap_lines=True)
    if st.button("Analyze example", type="primary"):
        with st.spinner("Checking each ingredient..."):
            report = analyze_text(stext, stype if ptype == "auto" else ptype, use_llm)

if report is not None:
    st.session_state["report"] = report
if "report" in st.session_state:
    st.divider()
    render_report(st.session_state["report"])
