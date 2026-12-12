<div align="center">

# 🔍 LabelLens

### Decode what's really in your product

Photograph an ingredient label and find out what each ingredient is, what it does to the body,<br>
and how it is regulated, with **every claim linked to an EFSA, WHO, IARC, FDA or EU source**.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://label-lens-main.streamlit.app/)

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Groq](https://img.shields.io/badge/LLM-Groq-F55036)
![Tests](https://img.shields.io/badge/tests-53%20passing-2ea44f)
![Citations](https://img.shields.io/badge/cited%20claims-100%25-2ea44f)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

[**Live demo**](https://label-lens-main.streamlit.app/) ·
[Features](#features) ·
[How it works](#how-it-works) ·
[Results](#results) ·
[Quick start](#quick-start)

</div>

> [!NOTE]
> The demo runs on free hosting, so the first visit after a quiet period can take a minute to wake up.

---

<a id="features"></a>

## ✨ Features

<table>
<tr>
<td width="33%" valign="top">

### 🧪 Vague terms, expanded
**"fragrance"**, **"permitted emulsifiers"**, **"Class II preservative (211)"** or **"added flavours"** are expanded into the chemicals companies usually use.

</td>
<td width="33%" valign="top">

### 📚 Every claim cited
Effects on the body and regulatory status, each backed by a numbered source. Uncited or wrongly cited claims are removed before display.

</td>
<td width="33%" valign="top">

### 📦 Barcode scanner
Product details, **calories and nutrition**, and **shopper-reported prices by country or state**, with optional currency conversion.

</td>
</tr>
</table>

Works for **food** (E/INS codes, Indian FSSAI-style labels) and **cosmetics** (INCI names, CI colour codes).

## 📸 Screenshots

<table>
<tr>
<td width="50%"><b>🍪 Food:</b> "Class II Preservative (211)" is decoded to sodium benzoate, and "Dough Conditioner (223)" to sulphites, each with cited effects</td>
<td width="50%"><b>🧴 Cosmetics:</b> ingredients banned in the EU, such as zinc pyrithione, and formaldehyde releasers are flagged as high concern</td>
</tr>
<tr>
<td><img src="docs/screenshot-food.png" alt="LabelLens analysing a biscuit label"></td>
<td><img src="docs/screenshot-cosmetic.png" alt="LabelLens analysing a shampoo label"></td>
</tr>
</table>

<p align="center">
  <b>📦 Barcode scanner:</b> calories and prices by French region<br><br>
  <img src="docs/screenshot-scanner.png" width="620" alt="Barcode scanner showing Nutella's calories and prices by French region">
</p>

> [!IMPORTANT]
> For information only, not medical advice. A hazard classification (for example IARC Group 2B)
> describes how strong the evidence is, not the risk from normal use. The app explains this to the reader.

## 💡 Why it is more than "chat with a PDF"

| Problem | How LabelLens handles it |
|---|---|
| 🙈 Labels hide chemicals behind category words | 23 curated **vague-category** entries map terms like *parfum*, *class II preservative* or *vanaspati* to the chemicals commonly used, clearly marked *"commonly used, not confirmed for this product"* |
| 🤥 LLMs make up health claims | The LLM sees only numbered evidence facts. **Each claim must cite a fact belonging to the same ingredient**; anything uncited or wrongly cited is removed before display |
| ⚖️ Who decides if something is "bad"? | Concern levels come from **fixed rules** (EU bans, IARC groups, EFSA intake warnings), never from the LLM |
| 🎯 Category facts can mislead | When the label discloses the exact chemical, as in "Dough conditioner **(223)**", warnings about *other* chemicals in that category (such as potassium bromate) are left out |
| 🔎 Search can match the wrong thing | Matching runs in order of reliability: exact code → curated synonym → hybrid search above a similarity threshold |
| 🛟 The LLM can fail | The app falls back to showing the evidence directly, with no LLM text |

<a id="how-it-works"></a>

## ⚙️ How it works

```mermaid
flowchart TD
    A["📷 Label photo"] --> B["Vision LLM<br/>Qwen on Groq"]
    B --> C["Ingredient text"]
    C --> D["Rule-based parser<br/>brackets · E/INS/CI codes · % · 'Contains…' · headers"]
    D --> R

    subgraph R ["Resolver, in order of reliability"]
        direction TB
        R1["1 · Code lookup<br/>E211 / INS 503ii / CI 77891"]
        R2["2 · Alias match<br/>parfum · class II preservative · plurals"]
        R3["3 · Imported lookup<br/>exact name in 27.5k ingredients"]
        R4["4 · Hybrid search<br/>BM25 + bge-small, RRF, cosine cutoff"]
        R5["5 · Partial lookup<br/>food only: low fat cocoa powder → cocoa powder"]
        R1 --> R2 --> R3 --> R4 --> R5
    end

    KB1[("Tier 1 · 799 searched entries<br/>724 OFF additives + 75 curated")] -.-> R
    KB2[("Tier 2 · 27,527 name lookups<br/>21.6k CosIng + 5.9k OFF food")] -.-> R

    R --> E["Numbered evidence E1…En<br/>per ingredient"]
    E --> L["LLM gpt-oss-120b<br/>Groq, JSON mode"]
    L --> V["Citation validator"]
    V --> UI["🖥️ Streamlit UI"]
```

<details>
<summary><b>Knowledge base tiers</b></summary>

| Tier | Size | Contents |
|---|---|---|
| **1 · searched** | 799 | 724 Open Food Facts additives (EFSA ADI, overexposure flags) and 75 curated entries citing 35 sources |
| **2 · name lookup** | 27,527 | 21.6k cosmetic ingredients from EU CosIng (via Open Beauty Facts): functions, EU Annex II–VI status; 5.9k food ingredients from Open Food Facts |

</details>

### 📦 Barcode scanner

```mermaid
flowchart LR
    P["📷 Photo / camera"] --> Z["zxing-cpp, local<br/>EAN/UPC, check digit verified"]
    Z --> OFF["Open Food Facts /<br/>Open Beauty Facts"]
    Z --> OP["Open Prices<br/>shopper reports with<br/>receipt or price-tag photo"]
    Z --> ING["Ingredient list"]
    OFF --> N["Name · brand · nutrition per 100 g/ml<br/>and per serving · Nutri-Score · NOVA"]
    OP --> S["State: store's OpenStreetMap record<br/>Nominatim, cached"]
    OP --> FX["Comparison: ECB reference rates<br/>Frankfurter"]
    ING --> DEC["Ingredient decoder"]
```

**No number is invented.** If a source has no value, the app says so ("not given", "no ECB rate", "state not
recorded"). The only calculated values are labelled: kcal from kJ (÷ 4.184) when kcal is missing,
whole-pack energy (not shown for multipacks) and currency conversion.

<a id="results"></a>

## 📊 Results

All numbers come from `python eval/run_eval.py all` (details in [eval/RESULTS.md](eval/RESULTS.md)).

<table>
<tr>
<td align="center"><h3>100%</h3>ingredient resolution<br><sub>166 annotated ingredients</sub></td>
<td align="center"><h3>100%</h3>LLM claims validly cited<br><sub>154 claims, 12 labels</sub></td>
<td align="center"><h3>90.2%</h3>real-product coverage<br><sub>2,925 ingredients</sub></td>
<td align="center"><h3>~150 ms</h3>parse + resolve<br><sub>per label</sub></td>
</tr>
</table>

#### Hybrid retrieval beats either method alone
<sub>50 paraphrased queries such as <i>"makes shampoo foam"</i> or <i>"curing salt in ham"</i></sub>

| Method | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|:---:|:---:|:---:|:---:|
| BM25 | 0.62 | 0.76 | 0.82 | 0.71 |
| Dense (bge-small) | 0.72 | 0.84 | 0.92 | 0.79 |
| **Hybrid (RRF)** | **0.76** | **0.88** | **0.92** | **0.82** |

#### End to end
<sub>36 test labels, 166 hand-annotated ingredients</sub>

| Metric | Result |
|---|---|
| Ingredient resolution accuracy | ✅ 100% (98.8% on the first run; a plural-matching bug it exposed was fixed) |
| False matches on ingredients *not* in the knowledge base | ✅ 0 of 9 |
| Disclosed E/INS codes resolved | ✅ 38 / 38 |
| Label reading from photos (vision model, 36 rendered labels with blur and rotation) | ✅ 100% ingredient F1, 100% code F1 |
| LLM claims with a valid citation (154 claims, 12 labels) | ✅ 100% |
| Chemical names the LLM added from its own memory, caught and removed | 🧹 11.2% |
| LLM failures | ✅ 0 |
| Parse + resolve time | ⚡ ~150 ms per label |
| Vision call latency | ⚡ ~1.3 s (batch runs slow down because of free-tier rate limits) |

The label photos in the reading test are *rendered* from text with noise added, not real phone photos.

#### Coverage on real products
<sub>The ingredient lists of the 200 most-scanned products on Open Food Facts (India and UK) and Open Beauty Facts: 2,925 ingredients</sub>

| Knowledge base | All | Food | Cosmetic |
|---|:---:|:---:|:---:|
| Curated + additives (799 entries) | 61.7% | 69.1% | 58.5% |
| **+ imported ingredient lists (28k entries)** | **90.2%** | **90.4%** | **90.1%** |

Coverage is not accuracy, so 80 randomly sampled imported matches were checked by hand. All 80 named the
right ingredient or an accurate parent, such as *low-fat cocoa powder* → *cocoa powder*
([eval/import_review.json](eval/import_review.json)). An earlier review found that partial matching on
cosmetic INCI names was mostly wrong, because a fragment of a chemical name is usually a different
substance. Partial matching is therefore food-only. Adding the imports did not change any result on the
36 test labels.

<a id="quick-start"></a>

## 🚀 Quick start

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

🐳 **Docker:** `docker build -t labellens . && docker run -p 8501:8501 --env-file .env labellens`

> [!TIP]
> Without a key the app still runs: the evidence view, barcode scanner and prices work, and the AI explanations
> and label-photo reading are switched off.

<details>
<summary><b>☁️ Deploy on Streamlit Community Cloud (free)</b></summary>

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

</details>

<details>
<summary><b>🧪 Tests and evaluation</b></summary>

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

</details>

<details>
<summary><b>🗂️ Project layout</b></summary>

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

</details>

<a id="data-sources"></a>

## 📚 Data sources

- [Open Food Facts additives taxonomy](https://world.openfoodfacts.org/) (ODbL): E-numbers, classes, EFSA evaluation links, ADI and overexposure flags
- [Open Beauty Facts ingredients taxonomy](https://world.openbeautyfacts.org/) (ODbL), built from the EU [CosIng](https://ec.europa.eu/growth/tools-databases/cosing/) inventory: INCI names, functions and EU Cosmetics Regulation annex entries. Each fact links to the ingredient's CosIng page and states the record date, because some records are out of date (for example, the zinc pyrithione record predates the 2022 EU ban). Curated entries always take priority.
- [Open Food Facts ingredients taxonomy](https://world.openfoodfacts.org/) (ODbL): ordinary food ingredients and their parent categories
- Barcode scanner: [Open Food Facts](https://world.openfoodfacts.org/) / [Open Beauty Facts](https://world.openbeautyfacts.org/) product API (ODbL), [Open Prices](https://prices.openfoodfacts.org/) (ODbL), [OpenStreetMap Nominatim](https://nominatim.org/) (store states, at most 1 request per second, cached), [Frankfurter](https://frankfurter.dev/) (ECB reference rates). Barcodes are decoded locally with [zxing-cpp](https://github.com/zxing-cpp/zxing-cpp).
- `data/raw/` is a snapshot of the Open Food Facts / Open Beauty Facts taxonomies above (ODbL), committed with the prebuilt index `data/processed/embeddings.npz` so that the app starts quickly and results are reproducible. Delete `data/raw/` and run `python scripts/build_index.py` to refresh them.
- `eval/real_labels.jsonl`: ingredient lists from Open Food Facts / Open Beauty Facts products (ODbL), with a link to each product
- Curated entries cite primary sources: EFSA scientific opinions, WHO fact sheets and guidelines, the IARC classification list, US FDA pages, EU regulations (1333/2008, 1334/2008, 1169/2011, 1223/2009 and later amendments), peer-reviewed studies (McCann 2007, Chassaing 2015, Matta 2020)

## 🚧 Limitations and next steps

- Health effects come only from the 799 curated and additive entries. The imported ingredients add identification, function and EU regulatory status, but most have no hazard data, so the app shows *No concern data* rather than implying they are safe. Ingredients that are still unmatched (9.8% on real products) are shown as *not found* rather than guessed.
- The resolution test labels were written for this project. Real products are used for the coverage test, but their ingredient text comes from the database, not from photos taken for this project.
- Price coverage depends on shoppers. Products popular in France have hundreds of reports, but many Indian products have none or only a few. The app shows the number of reports and their dates instead of an estimate.
- Product and nutrition data are crowd-sourced, so occasional errors in the database (a typo in a name, a broken line in an ingredient list) appear as they are. The ingredient list can be edited before decoding.
- Concern levels reflect regulatory and hazard data, not the amount in a specific product, because labels don't state it.

## 📄 License

The code is released under the [MIT License](LICENSE). The data in `data/raw/`, `data/processed/` and `eval/real_labels.jsonl` comes from Open Food Facts and Open Beauty Facts and remains under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/); see [Data sources](#data-sources).

<div align="center">
<br>
<sub>Built with Streamlit, Groq, fastembed and open data from Open Food Facts 💚</sub>
</div>
