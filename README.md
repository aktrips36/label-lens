# 🔍 LabelLens: decode what's really in your product

Photograph an ingredient label and LabelLens tells you what each ingredient is. Vague terms such as
**"fragrance"**, **"permitted emulsifiers"**, **"Class II preservative (211)"** or **"added flavours"** are
expanded into the chemicals companies usually use. For each one you get its effects on the body and its
regulatory status, and **every claim is linked to an EFSA, WHO, IARC, FDA or EU source**.

It works for food (E/INS codes, Indian FSSAI-style labels) and cosmetics (INCI names, CI colour codes).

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
     │ 3. hybrid search   BM25 + bge-small embeddings, fused with RRF,     │
     │                    accepted only above a cosine-similarity cutoff   │
     └─────────────────────────────────────────────────────────────────────┘
                                            │
              knowledge base: 799 entries ──┤ 724 Open Food Facts additives (EFSA ADI, overexposure)
                                            │ 75 curated entries, 35 cited sources
                                            ▼
                       numbered evidence [E1..En] per ingredient
                                            │
                                            ▼
             LLM (gpt-oss-120b, Groq, JSON mode) ──► citation validator ──► Streamlit UI
```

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

Tests and evaluation:

```bash
pytest                                    # 27 tests, including a headless UI test (no API calls)
python eval/run_eval.py retrieval         # offline
python eval/run_eval.py resolution        # offline
python eval/run_eval.py ocr --limit 36    # uses Groq
python eval/run_eval.py grounding --limit 12
python scripts/check_sources.py           # checks that every cited source URL still works
```

## Project layout

```
app.py                     Streamlit UI
src/labellens/
  parser.py                ingredient-list parser (no LLM)
  kb.py                    knowledge base: Open Food Facts + curated YAML
  retriever.py             BM25 + dense hybrid retrieval (RRF)
  resolver.py              code → alias → search resolution, food/cosmetic detection
  explainer.py             evidence building, LLM prompting, citation validation
  llm.py                   Groq vision and JSON chat calls
  pipeline.py              end-to-end analyze_text / analyze_image
data/curated/knowledge.yaml  75 hand-written entries, each claim citing a source
eval/                      test sets, evaluation runner, results
tests/                     unit, integration and UI tests
```

## Data sources

- [Open Food Facts additives taxonomy](https://world.openfoodfacts.org/) (ODbL): E-numbers, classes, EFSA evaluation links, ADI and overexposure flags
- Curated entries cite primary sources: EFSA scientific opinions, WHO fact sheets and guidelines, the IARC classification list, US FDA pages, EU regulations (1333/2008, 1334/2008, 1169/2011, 1223/2009 and later amendments), peer-reviewed studies (McCann 2007, Chassaing 2015, Matta 2020)

## Limitations and next steps

- The knowledge base is curated by hand. Ingredients it doesn't contain are shown as *not found* rather than guessed (0% false matches in the evaluation), but coverage of rarer cosmetic ingredients is limited.
- The test labels were written for this project, not collected from real packaging. The next step is evaluating on real photographed labels (Open Food Facts product images are a good source).
- Concern levels reflect regulatory and hazard data, not the amount in a specific product, because labels don't state it.
