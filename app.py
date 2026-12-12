"""LabelLens - Streamlit UI.  Run:  streamlit run app.py"""

import html
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from labellens.kb import CONCERN_RANK  # noqa: E402
from labellens.pipeline import analyze_image, analyze_text, get_resolver  # noqa: E402
from labellens.samples import SAMPLES  # noqa: E402

st.set_page_config(page_title="LabelLens - ingredient label decoder", page_icon="🔍", layout="wide")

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


# ----------------------------------------------------------------------------- layout
st.title("🔍 LabelLens")
st.caption("Decode ingredient labels: what vague terms like *fragrance*, *flavouring* or *preservative (211)* "
           "really mean, and what the evidence says about their effects on the body.")

with st.sidebar:
    st.header("Settings")
    ptype = st.radio("Product type", ["auto", "food", "cosmetic"], format_func=str.capitalize)
    use_llm = st.toggle("Plain-language AI explanations", value=True,
                        help="Off = show knowledge-base evidence only, no LLM call.")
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
tab_photo, tab_text, tab_sample = st.tabs(["📷 Photo of label", "✍️ Paste ingredients", "🧪 Try an example"])

report = None
with tab_photo:
    up = st.file_uploader("Upload a clear photo of the ingredient list", type=["png", "jpg", "jpeg", "webp"])
    if up and st.button("Analyze photo", type="primary"):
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
