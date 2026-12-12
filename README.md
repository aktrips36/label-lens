# 🔍 LabelLens: decode what's really in your product

**Live demo: [label-lens-main.streamlit.app](https://label-lens-main.streamlit.app/)** (free hosting, so the first visit after a quiet period can take a minute to wake up)

Photograph an ingredient label and LabelLens tells you what each ingredient is. Vague terms such as
**"fragrance"**, **"permitted emulsifiers"**, **"Class II preservative (211)"** or **"added flavours"** are
expanded into the chemicals companies usually use. For each one you get its effects on the body and its
regulatory status, and **every claim is linked to an EFSA, WHO, IARC, FDA or EU source**.

It works for food (E/INS codes, Indian FSSAI-style labels) and cosmetics (INCI names, CI colour codes).

**Barcode scanner.** Scan or type a barcode to get the product's details, its **calories and nutrition**
(food), and **prices reported by shoppers, grouped by country or by state**, with an optional currency
conversion. The ingredient list from the database can then be decoded by the same pipeline.

<table>
<tr>
<td width="50%"><b>Food:</b> "Class II Preservative (211)" is decoded to sodium benzoate, and "Dough Conditioner (223)" to sulphites, each with cited effects</td>
<td width="50%"><b>Cosmetics:</b> ingredients banned in the EU, such as zinc pyrithione, and formaldehyde releasers are flagged as high concern</td>
</tr>
<tr>
<td><img src="docs/screenshot-food.png" alt="LabelLens analysing a biscuit label"></td>
<td><img src="docs/screenshot-cosmetic.png" alt="LabelLens analysing a shampoo label"></td>
</tr>
</table>

<p align="center"><img src="docs/screenshot-scanner.png" width="620" alt="Barcode scanner showing Nutella's calories and prices by French region"></p>

> For information only, not medical advice. A hazard classification (for example IARC Group 2B)
> describes how strong the evidence is, not the risk from normal use. The app explains this to the reader.

## Why it is more than "chat with a PDF"

| Problem | How LabelLens handles it |
|---|---|
| Labels hide chemicals behind category words | 23 curated **vague-category** entries map terms like *parfum*, *class II preservative* or *vanaspati* to the chemicals commonly used, clearly marked *"commonly used, not confirmed for this product"* |
| LLMs make up health claims | The LLM sees only numbered evidence facts. **Each claim must cite a fact belonging to the same ingredient**; anything uncited or wrongly cited is removed before display |
| Who decides if something is "bad"? | Concern levels come from **fixed rules** (EU bans, IARC groups, EFSA intake warnings), never from the LLM |
| Category facts can mislead | When the label discloses the exact chemical, as in "Dough conditioner **(223)**", warnings about *other* chemicals in that category (such as potassium bromate) are left out |
| Search can match the wrong thing | Matching runs in order of reliability: exact code → curated synonym → hybrid search above a similarity threshold |
| The LLM can fail | The app falls back to showing the evidence directly, with no LLM text |

## Architecture

```
 photo ──► vision LLM (Qwen, Groq) ──► ingredient text
                                            │
                                            ▼
                          rule-based parser (brackets, E/INS/CI codes, %,
                          "Contains ..." statements, section headers)
                                            │
                                            ▼
     ┌──────────────── resolver ───────────────────────────────────────────┐
     │ 1. code lookup     E211 / INS 503(ii) / CI 77891 → exact entry      │
     │ 2. alias match     "parfum", "class II preservative", plurals       │
     │ 3. imported lookup exact name in 27.5k CosIng / food ingredients    │
     │ 4. hybrid search   BM25 + bge-small embeddings, fused with RRF,     │
     │                    accepted only above a cosine-similarity cutoff   │
     │ 5. partial lookup  food only: "low fat cocoa powder" → cocoa powder │
     └─────────────────────────────────────────────────────────────────────┘
                                            │
     tier 1 (searched, 799) ────────────────┤ 724 Open Food Facts additives (EFSA ADI, overexposure)
                                            │ 75 curated entries, 35 cited sources
     tier 2 (name lookup, 27,527) ──────────┤ 21.6k cosmetic ingredients from EU CosIng (via Open
                                            │ Beauty Facts): functions, EU Annex II–VI status
                                            │ 5.9k food ingredients from Open Food Facts
                                            ▼
                       numbered evidence [E1..En] per ingredient
                                            │
                                            ▼
             LLM (gpt-oss-120b, Groq, JSON mode) ──► citation validator ──► Streamlit UI
```

### Barcode scanner

```
 photo / camera ──► zxing-cpp (local) ──► EAN/UPC, check digit verified
                                              │
          ┌───────────────────────────────────┼─────────────────────────────────┐
          ▼                                   ▼                                 ▼
 Open Food Facts / Open Beauty Facts    Open Prices (shopper reports      ingredient list ──► decoder
 name, brand, nutrition per 100 g/ml    with receipt or price-tag photo)
 and per serving, Nutri-Score, NOVA          │
                                              ├─► state: store's OpenStreetMap record (Nominatim, cached)
                                              └─► comparison: ECB reference rates (Frankfurter)
```

No number is invented. If a source has no value, the app says so ("not given", "no ECB rate", "state not
recorded"). The only calculated values are labelled: kcal from kJ (÷ 4.184) when kcal is missing,
whole-pack energy (not shown for multipacks) and currency conversion.

## Results

All numbers come from `python eval/run_eval.py all` (details in [eval/RESULTS.md](eval/RESULTS.md)).

**Hybrid retrieval beats either method alone** (50 paraphrased queries such as *"makes shampoo foam"* or *"curing salt in ham"*):

| Method | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| BM25 | 0.62 | 0.76 | 0.82 | 0.71 |
| Dense (bge-small) | 0.72 | 0.84 | 0.92 | 0.79 |
| **Hybrid (RRF)** | **0.76** | **0.88** | **0.92** | **0.82** |

**End to end** (36 test labels, 166 hand-annotated ingredients):

| Metric | Result |
|---|---|
| Ingredient resolution accuracy | 100% (98.8% on the first run; a plural-matching bug it exposed was fixed) |
| False matches on ingredients *not* in the knowledge base | 0 of 9 |
| Disclosed E/INS codes resolved | 38 / 38 |
| Label reading from photos (vision model, 36 rendered labels with blur and rotation) | 100% ingredient F1, 100% code F1 |
| LLM claims with a valid citation (154 claims, 12 labels) | 100% |
| Chemical names the LLM added from its own memory, caught and removed | 11.2% |
| LLM failures | 0 |
| Parse + resolve time | ~150 ms per label |
| Vision call latency | ~1.3 s (batch runs slow down because of free-tier rate limits) |

The label photos in the reading test are *rendered* from text with noise added, not real phone photos.

**Coverage on real products.** The ingredient lists of the 200 most-scanned products on Open Food Facts
(India and UK) and Open Beauty Facts contain 2,925 ingredients. The share that resolves to a
knowledge-base entry:

| Knowledge base | All | Food | Cosmetic |
|---|---|---|---|
| Curated + additives (799 entries) | 61.7% | 69.1% | 58.5% |
| **+ imported ingredient lists (28k entries)** | **90.2%** | **90.4%** | **90.1%** |

Coverage is not accuracy, so 80 randomly sampled imported matches were checked by hand. All 80 named the
right ingredient or an accurate parent, such as *low-fat cocoa powder* → *cocoa powder*
([eval/import_review.json](eval/import_review.json)). An earlier review found that partial matching on
cosmetic INCI names was mostly wrong, because a fragment of a chemical name is usually a different
substance. Partial matching is therefore food-only. Adding the imports did not change any result on the
36 test labels.

## Quick start

```bash
# 1. install
uv venv && uv pip install -e ".[dev]"          # or: python -m venv .venv && pip install -e ".[dev]"

# 2. add a free Groq key (https://console.groq.com)
cp .env.example .env                             # then put your key in .env

# 3. download data and build the index (about 1 minute the first time)
python scripts/build_index.py

# 4. run
streamlit run app.py
```

Docker: `docker build -t labellens . && docker run -p 8501:8501 --env-file .env labellens`

### Deploy on Streamlit Community Cloud (free)

1. At [share.streamlit.io](https://share.streamlit.io), sign in with GitHub and choose **Create app → Deploy a public app from GitHub**.
2. Repository `<your-user>/label-lens`, branch `main`, main file `app.py`.
3. Under **Advanced settings**, pick Python **3.12** and paste this into **Secrets**:
   ```toml
   GROQ_API_KEY = "your-key"
   ```
   The quotes are required: without them the secrets file is invalid TOML and the key is ignored.
4. Deploy. The data snapshot and search index are in the repo, so nothing is downloaded or built at startup
   apart from the small embedding model. Dependencies come from `requirements.txt`, and peak memory is
   about 330 MB (about 560 MB if the index ever has to be rebuilt).

Without a key the app still runs: the evidence view, barcode scanner and prices work, and the AI explanations
and label-photo reading are switched off.

Tests and evaluation:

```bash
pytest                                    # 53 tests, offline (network calls are mocked), including a headless UI test (no API calls)
python eval/run_eval.py retrieval         # offline
python eval/run_eval.py resolution        # offline, with and without the imports
python eval/run_eval.py coverage          # offline, on eval/real_labels.jsonl
python eval/fetch_real_labels.py          # re-download the real-label snapshot
python eval/run_eval.py ocr --limit 36    # uses Groq
python eval/run_eval.py grounding --limit 12
python scripts/check_sources.py           # checks that every cited source URL still works
```

## Project layout

```
app.py                     Streamlit UI
src/labellens/
  parser.py                ingredient-list parser (no LLM)
  kb.py                    knowledge base: curated YAML, OFF additives, CosIng and food ingredient imports
  retriever.py             BM25 + dense hybrid retrieval (RRF)
  resolver.py              code → alias → search resolution, food/cosmetic detection
  explainer.py             evidence building, LLM prompting, citation validation
  llm.py                   Groq vision and JSON chat calls
  pipeline.py              end-to-end analyze_text / analyze_image
  scanner.py               barcode decoding, product + nutrition, prices by country/state
data/curated/knowledge.yaml  75 hand-written entries, each claim citing a source
eval/                      test sets, evaluation runner, results
tests/                     unit, integration and UI tests
```

## Data sources

- [Open Food Facts additives taxonomy](https://world.openfoodfacts.org/) (ODbL): E-numbers, classes, EFSA evaluation links, ADI and overexposure flags
- [Open Beauty Facts ingredients taxonomy](https://world.openbeautyfacts.org/) (ODbL), built from the EU [CosIng](https://ec.europa.eu/growth/tools-databases/cosing/) inventory: INCI names, functions and EU Cosmetics Regulation annex entries. Each fact links to the ingredient's CosIng page and states the record date, because some records are out of date (for example, the zinc pyrithione record predates the 2022 EU ban). Curated entries always take priority.
- [Open Food Facts ingredients taxonomy](https://world.openfoodfacts.org/) (ODbL): ordinary food ingredients and their parent categories
- Barcode scanner: [Open Food Facts](https://world.openfoodfacts.org/) / [Open Beauty Facts](https://world.openbeautyfacts.org/) product API (ODbL), [Open Prices](https://prices.openfoodfacts.org/) (ODbL), [OpenStreetMap Nominatim](https://nominatim.org/) (store states, at most 1 request per second, cached), [Frankfurter](https://frankfurter.dev/) (ECB reference rates). Barcodes are decoded locally with [zxing-cpp](https://github.com/zxing-cpp/zxing-cpp).
- `data/raw/` is a snapshot of the Open Food Facts / Open Beauty Facts taxonomies above (ODbL), committed with the prebuilt index `data/processed/embeddings.npz` so that the app starts quickly and results are reproducible. Delete `data/raw/` and run `python scripts/build_index.py` to refresh them.
- `eval/real_labels.jsonl`: ingredient lists from Open Food Facts / Open Beauty Facts products (ODbL), with a link to each product
- Curated entries cite primary sources: EFSA scientific opinions, WHO fact sheets and guidelines, the IARC classification list, US FDA pages, EU regulations (1333/2008, 1334/2008, 1169/2011, 1223/2009 and later amendments), peer-reviewed studies (McCann 2007, Chassaing 2015, Matta 2020)

## Limitations and next steps

- Health effects come only from the 799 curated and additive entries. The imported ingredients add identification, function and EU regulatory status, but most have no hazard data, so the app shows *No concern data* rather than implying they are safe. Ingredients that are still unmatched (9.8% on real products) are shown as *not found* rather than guessed.
- The resolution test labels were written for this project. Real products are used for the coverage test, but their ingredient text comes from the database, not from photos taken for this project.
- Price coverage depends on shoppers. Products popular in France have hundreds of reports, but many Indian products have none or only a few. The app shows the number of reports and their dates instead of an estimate.
- Product and nutrition data are crowd-sourced, so occasional errors in the database (a typo in a name, a broken line in an ingredient list) appear as they are. The ingredient list can be edited before decoding.
- Concern levels reflect regulatory and hazard data, not the amount in a specific product, because labels don't state it.

## License

The code is released under the [MIT License](LICENSE). The data in `data/raw/`, `data/processed/` and `eval/real_labels.jsonl` comes from Open Food Facts and Open Beauty Facts and remains under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/); see [Data sources](#data-sources).
