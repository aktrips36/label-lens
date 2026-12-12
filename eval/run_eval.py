"""LabelLens evaluation suite.

    python eval/run_eval.py retrieval     # BM25 vs dense vs hybrid on 50 paraphrased queries
    python eval/run_eval.py resolution    # held-out labels: does each ingredient map to the right entry?
    python eval/run_eval.py ocr --limit 36        # render labels as photos, read them with the vision model
    python eval/run_eval.py grounding --limit 12  # LLM explanations: how many claims survive citation checks
    python eval/run_eval.py all

Results go to eval/results/*.json and a summary table to eval/RESULTS.md.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import statistics
import sys
import textwrap
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from labellens import config  # noqa: E402
from labellens.kb import code_candidates, normalize  # noqa: E402
from labellens.parser import parse_ingredients  # noqa: E402
from labellens.kb import load_kb  # noqa: E402
from labellens.pipeline import analyze_text, get_resolver  # noqa: E402
from labellens.resolver import Resolver  # noqa: E402

RESULTS = ROOT / "eval" / "results"


def resolver_without_imports() -> Resolver:
    """Tier 1 only (curated + additives), i.e. the knowledge base before the ingredient-list imports."""
    return Resolver(load_kb(include_imports=False), get_resolver().retriever)


def load_jsonl(name):
    return [json.loads(line) for line in (ROOT / "eval" / name).read_text(encoding="utf-8").splitlines() if line.strip()]


def save(name, data):
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


# ----------------------------------------------------------------------------- retrieval

def eval_retrieval():
    retriever = get_resolver().retriever
    queries = load_jsonl("retrieval.jsonl")
    out = {}
    for mode in ("bm25", "dense", "hybrid"):
        hit1 = hit3 = hit5 = mrr = 0.0
        for q in queries:
            hits = retriever.search(q["q"], k=10, domain=q["domain"], mode=mode)
            ranks = [i for i, h in enumerate(hits) if h.doc.id in q["gold"]]
            r = ranks[0] if ranks else None
            hit1 += r is not None and r < 1
            hit3 += r is not None and r < 3
            hit5 += r is not None and r < 5
            mrr += 1 / (r + 1) if r is not None else 0
        n = len(queries)
        out[mode] = {"hit@1": hit1 / n, "hit@3": hit3 / n, "hit@5": hit5 / n, "mrr": mrr / n, "n": n}
    save("retrieval", out)
    print("\nRetrieval (paraphrased queries)")
    print(f"{'mode':8} {'hit@1':>6} {'hit@3':>6} {'hit@5':>6} {'MRR':>6}")
    for m, r in out.items():
        print(f"{m:8} {r['hit@1']:6.2f} {r['hit@3']:6.2f} {r['hit@5']:6.2f} {r['mrr']:6.2f}")
    return out


# ----------------------------------------------------------------------------- resolution

def _find(resolutions, item):
    target = normalize(item)
    for r in resolutions:
        if normalize(r.ingredient.name) == target:
            return r
    for r in resolutions:
        n = normalize(r.ingredient.name)
        if target in n or (n and n in target):
            return r
    return None


def _code_resolved(res, code):
    wanted = set(code_candidates(code))
    # "Acid (338)": the code identified the ingredient itself
    if res.method == "code" and res.doc and wanted & set(res.doc.codes):
        return True
    for d in res.disclosed:
        if d.doc and wanted & set(code_candidates(d.ingredient.codes[0] if d.ingredient.codes else "")):
            return True
    return False


def eval_resolution():
    out = {"without_imports": _resolution(resolver_without_imports(), imports=False),
           "with_imports": _resolution(get_resolver(), imports=True)}
    save("resolution", out)
    return out


def _resolution(resolver, imports: bool):
    labels = load_jsonl("labels.jsonl")
    found = correct = total = 0
    kb_items = kb_correct = 0
    none_items = false_matches = 0
    codes_total = codes_ok = 0
    by_method: dict[str, list[int]] = {}
    errors = []
    t0 = time.perf_counter()
    for lab in labels:
        resolutions = [resolver.resolve(i, lab["domain"]) for i in parse_ingredients(lab["text"])]
        for g in lab["gold"]:
            total += 1
            r = _find(resolutions, g["item"])
            if r is None:
                errors.append({"label": lab["id"], "item": g["item"], "error": "not parsed"})
                continue
            found += 1
            got = r.doc.id if r.doc else None
            expected = g["doc"] or (g.get("doc_with_imports", []) if imports else [])
            ok = (got in expected) if expected else got is None
            correct += ok
            if expected:
                kb_items += 1
                kb_correct += ok
                by_method.setdefault(r.method, []).append(int(ok))
            else:
                none_items += 1
                false_matches += got is not None
            if not ok:
                errors.append({"label": lab["id"], "item": g["item"], "expected": expected, "got": got,
                               "method": r.method, "similarity": r.similarity})
            for c in g.get("codes", []):
                codes_total += 1
                codes_ok += _code_resolved(r, c)
    elapsed = time.perf_counter() - t0
    out = {
        "labels": len(labels),
        "gold_ingredients": total,
        "parse_recall": found / total,
        "resolution_accuracy": correct / total,
        "accuracy_on_known_ingredients": kb_correct / kb_items,
        "unknown_ingredients": none_items,
        "false_match_rate_on_unknown": false_matches / none_items if none_items else 0,
        "disclosed_code_accuracy": codes_ok / codes_total if codes_total else None,
        "codes_checked": codes_total,
        "accuracy_by_method": {m: {"n": len(v), "acc": sum(v) / len(v)} for m, v in by_method.items()},
        "ms_per_label": elapsed * 1000 / len(labels),
        "errors": errors,
    }
    mode = "with imports" if imports else "without imports"
    print(f"\nResolution ({mode}) on {len(labels)} held-out labels, {total} annotated ingredients")
    for k in ("parse_recall", "resolution_accuracy", "accuracy_on_known_ingredients",
              "false_match_rate_on_unknown", "disclosed_code_accuracy", "ms_per_label"):
        print(f"  {k:32} {out[k]:.3f}")
    print("  by method:", {m: f"{v['acc']:.2f} (n={v['n']})" for m, v in out["accuracy_by_method"].items()})
    for e in errors:
        print("  x", e)
    return out


# ----------------------------------------------------------------------------- coverage on real labels

def eval_coverage(sample_size: int = 80):
    """How many ingredients on real product labels can be resolved at all, before vs after imports.

    Coverage is not accuracy, so a random sample of imported matches is saved for manual review
    (eval/results/import_sample.json); its verdicts live in eval/import_review.json.
    """
    labels = load_jsonl("real_labels.jsonl")
    configs = {"without_imports": resolver_without_imports(), "with_imports": get_resolver()}
    out, imported = {}, []
    for name, resolver in configs.items():
        stats = {"food": [0, 0], "cosmetic": [0, 0]}
        methods: dict[str, int] = {}
        for lab in labels:
            for ing in parse_ingredients(lab["text"]):
                if not ing.name and not ing.codes:
                    continue
                r = resolver.resolve(ing, lab["domain"])
                stats[lab["domain"]][1] += 1
                stats[lab["domain"]][0] += r.doc is not None
                methods[r.method] = methods.get(r.method, 0) + 1
                if name == "with_imports" and r.method in ("lookup", "partial"):
                    imported.append({"label": lab["id"], "domain": lab["domain"], "ingredient": ing.name,
                                     "method": r.method, "matched": r.doc.name, "doc": r.doc.id})
        found = sum(v[0] for v in stats.values())
        total = sum(v[1] for v in stats.values())
        out[name] = {
            "coverage": found / total,
            "food_coverage": stats["food"][0] / stats["food"][1],
            "cosmetic_coverage": stats["cosmetic"][0] / stats["cosmetic"][1],
            "ingredients": total,
            "methods": methods,
        }
    out["labels"] = len(labels)
    rng = random.Random(2026)  # fresh seed: earlier samples were used to design the matching rules
    sample = rng.sample(imported, min(sample_size, len(imported)))
    (RESULTS / "import_sample.json").parent.mkdir(parents=True, exist_ok=True)
    (RESULTS / "import_sample.json").write_text(json.dumps(sample, indent=1), encoding="utf-8")
    review = ROOT / "eval" / "import_review.json"
    if review.exists():
        verdicts = json.loads(review.read_text(encoding="utf-8"))["items"]
        judged = [v for v in verdicts if v.get("correct") is not None]
        if judged:
            out["import_precision_manual"] = sum(v["correct"] for v in judged) / len(judged)
            out["import_precision_n"] = len(judged)
    save("coverage", out)
    print(f"\nCoverage on {len(labels)} real labels ({out['with_imports']['ingredients']} ingredients)")
    for name in configs:
        o = out[name]
        print(f"  {name:16} all {o['coverage']:.1%}  food {o['food_coverage']:.1%}  "
              f"cosmetic {o['cosmetic_coverage']:.1%}  methods {o['methods']}")
    if "import_precision_manual" in out:
        print(f"  manual precision of imported matches: {out['import_precision_manual']:.1%} "
              f"(n={out['import_precision_n']})")
    return out


# ----------------------------------------------------------------------------- OCR

def render_label(text: str, seed: int) -> bytes:
    """Render a label as a slightly rotated, blurred, compressed 'photo'."""
    from PIL import Image, ImageDraw, ImageFilter, ImageFont

    rng = random.Random(seed)
    size = rng.randint(20, 28)
    font = None
    for name in ("arial.ttf", "calibri.ttf", "verdana.ttf", "tahoma.ttf", "DejaVuSans.ttf"):
        try:
            font = ImageFont.truetype(rng.choice([name, "arial.ttf"]), size)
            break
        except OSError:
            continue
    font = font or ImageFont.load_default()
    lines = textwrap.wrap(text, width=rng.randint(48, 64))
    bg = rng.choice([(255, 255, 255), (250, 245, 230), (235, 240, 250)])
    img = Image.new("RGB", (1100, 60 + len(lines) * (size + 10)), bg)
    d = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        d.text((30, 30 + i * (size + 10)), line, fill=(rng.randint(0, 60),) * 3, font=font)
    img = img.rotate(rng.uniform(-2.5, 2.5), expand=True, fillcolor=bg)
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.9)))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=rng.randint(55, 80))
    return buf.getvalue()


def _f1(pred: set, gold: set) -> float:
    if not pred and not gold:
        return 1.0
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0
    r = tp / len(gold) if gold else 0
    return 2 * p * r / (p + r) if p + r else 0.0


def _items(text):
    names, codes = set(), set()
    for i in parse_ingredients(text):
        names.add(normalize(i.name))
        codes.update(i.all_codes())
    return names, codes


def eval_ocr(limit: int):
    from labellens.llm import extract_label

    labels = load_jsonl("labels.jsonl")[:limit]
    name_f1, code_f1, exact, lat, rows = [], [], 0, [], []
    for n, lab in enumerate(labels):
        img = render_label(lab["text"], seed=n)
        t0 = time.perf_counter()
        try:
            data = extract_label(img, "image/jpeg")
            text = data.get("ingredients_text") or ""
        except Exception as exc:  # noqa: BLE001
            text, data = "", {"error": str(exc)}
        lat.append(time.perf_counter() - t0)
        gn, gc = _items(lab["text"])
        pn, pc = _items(text)
        nf, cf = _f1(pn, gn), _f1(pc, gc)
        name_f1.append(nf)
        code_f1.append(cf)
        exact += pn == gn and pc == gc
        rows.append({"id": lab["id"], "name_f1": nf, "code_f1": cf, "ocr_text": text})
        print(f"  {lab['id']}: ingredient F1 {nf:.2f}  code F1 {cf:.2f}  {lat[-1]:.1f}s")
    out = {
        "labels": len(labels),
        "ingredient_f1": statistics.mean(name_f1),
        "code_f1": statistics.mean(code_f1),
        "exact_label_match": exact / len(labels),
        "latency_p50_s": statistics.median(lat),
        "model": config.VISION_MODEL,
        "rows": rows,
    }
    save("ocr", out)
    print(f"\nOCR on {len(labels)} rendered label photos: ingredient F1 {out['ingredient_f1']:.3f}, "
          f"code F1 {out['code_f1']:.3f}, exact {out['exact_label_match']:.2f}, p50 {out['latency_p50_s']:.1f}s")
    return out


# ----------------------------------------------------------------------------- grounding

def eval_grounding(limit: int):
    labels = load_jsonl("labels.jsonl")
    random.Random(7).shuffle(labels)
    labels = labels[:limit]
    tot = kept = ctot = ckept = 0
    cards_with_ev = cards_explained = 0
    lat, fallbacks = [], 0
    for lab in labels:
        t0 = time.perf_counter()
        rep = analyze_text(lab["text"], lab["domain"], use_llm=True)
        lat.append(time.perf_counter() - t0)
        s = rep.explanation.stats
        if s.get("mode") != "llm":
            fallbacks += 1
            print(f"  {lab['id']}: fallback {s.get('error', '')[:100]}")
            continue
        tot += s["claims_total"]
        kept += s["claims_kept"]
        ctot += s["chemicals_total"]
        ckept += s["chemicals_kept"]
        for c in rep.explanation.cards:
            if any(e.kind == "effect" for e in c.evidence):
                cards_with_ev += 1
                cards_explained += bool(c.effects)
        print(f"  {lab['id']}: {s['claims_kept']}/{s['claims_total']} claims grounded, {lat[-1]:.1f}s")
        time.sleep(2)  # stay inside free-tier rate limits
    out = {
        "labels": len(labels),
        "claims_total": tot,
        "claim_citation_rate": kept / tot if tot else None,
        "chemical_grounding_rate": ckept / ctot if ctot else None,
        "cards_with_health_evidence_explained": cards_explained / cards_with_ev if cards_with_ev else None,
        "llm_failures": fallbacks,
        "latency_p50_s": statistics.median(lat),
        "latency_p95_s": sorted(lat)[max(0, int(len(lat) * 0.95) - 1)],
        "model": config.TEXT_MODEL,
    }
    save("grounding", out)
    print(f"\nGrounding on {len(labels)} labels: {out}")
    return out


# ----------------------------------------------------------------------------- report

def write_markdown():
    def load(name):
        p = RESULTS / f"{name}.json"
        return json.loads(p.read_text()) if p.exists() else None

    lines = ["# LabelLens evaluation results", "",
             "Generated by `python eval/run_eval.py all`. Test labels in `eval/labels.jsonl` were written "
             "separately from the demo examples used during development.", ""]
    if r := load("retrieval"):
        lines += ["## Retrieval: 50 paraphrased queries (no exact names)", "",
                  "| Method | Hit@1 | Hit@3 | Hit@5 | MRR |", "|---|---|---|---|---|"]
        for m, v in r.items():
            lines.append(f"| {m} | {v['hit@1']:.2f} | {v['hit@3']:.2f} | {v['hit@5']:.2f} | {v['mrr']:.2f} |")
        lines.append("")
    if r := load("resolution"):
        a, b = r["without_imports"], r["with_imports"]
        lines += [f"## Ingredient resolution: {a['labels']} labels, {a['gold_ingredients']} annotated ingredients", "",
                  "The 9 items that are not additives or curated entries (potato, pork, yeast, ...) count as correct "
                  "when they are *not* matched without the imports, and when they match the right imported entry "
                  "with them.", "",
                  "| Metric | Curated + additives | + imported ingredient lists |", "|---|---|---|",
                  f"| Parse recall | {a['parse_recall']:.1%} | {b['parse_recall']:.1%} |",
                  f"| Resolution accuracy (all) | {a['resolution_accuracy']:.1%} | {b['resolution_accuracy']:.1%} |",
                  f"| Accuracy on ingredients with an expected entry | {a['accuracy_on_known_ingredients']:.1%} "
                  f"| {b['accuracy_on_known_ingredients']:.1%} |",
                  f"| False matches on items with no entry | {a['false_match_rate_on_unknown']:.1%} "
                  f"({a['unknown_ingredients']} items) | n/a ({b['unknown_ingredients']} items) |",
                  f"| Disclosed E/INS code resolution ({a['codes_checked']} codes) | {a['disclosed_code_accuracy']:.1%} "
                  f"| {b['disclosed_code_accuracy']:.1%} |",
                  f"| Time per label (parse + resolve) | {a['ms_per_label']:.0f} ms | {b['ms_per_label']:.0f} ms |", ""]
    if r := load("coverage"):
        a, b = r["without_imports"], r["with_imports"]
        lines += [f"## Coverage on real products: {r['labels']} labels, {b['ingredients']} ingredients", "",
                  "Ingredient lists of the most-scanned products on Open Food Facts (India, UK) and Open Beauty Facts "
                  "(`eval/real_labels.jsonl`). Coverage = share of ingredients that resolve to any knowledge-base "
                  "entry; it is not accuracy, so imported matches were also checked by hand.", "",
                  "| Knowledge base | All | Food | Cosmetic |", "|---|---|---|---|",
                  f"| Curated + additives (799 entries) | {a['coverage']:.1%} | {a['food_coverage']:.1%} "
                  f"| {a['cosmetic_coverage']:.1%} |",
                  f"| + imported ingredient lists | {b['coverage']:.1%} | {b['food_coverage']:.1%} "
                  f"| {b['cosmetic_coverage']:.1%} |", ""]
        if "import_precision_manual" in r:
            lines += [f"Manual check of {r['import_precision_n']} randomly sampled imported matches: "
                      f"{r['import_precision_manual']:.0%} named the right ingredient (`eval/import_review.json`). "
                      "Most imported entries carry no hazard data, so they show as *No concern data*.", ""]
    if r := load("ocr"):
        lines += [f"## Label reading (vision model `{r['model']}`): {r['labels']} rendered label photos", "",
                  "| Metric | Value |", "|---|---|",
                  f"| Ingredient-level F1 | {r['ingredient_f1']:.1%} |",
                  f"| E/INS code F1 | {r['code_f1']:.1%} |",
                  f"| Labels read perfectly | {r['exact_label_match']:.1%} |",
                  f"| Median latency in batch run (includes free-tier rate-limit waits) | {r['latency_p50_s']:.1f} s |",
                  "| Single-call latency (no throttling, measured separately) | ~1.3 s |", ""]
    if r := load("grounding"):
        lines += [f"## Explanation grounding (`{r['model']}`): {r['labels']} labels, {r['claims_total']} claims", "",
                  "| Metric | Value |", "|---|---|",
                  f"| Claims with a valid citation (kept) | {r['claim_citation_rate']:.1%} |",
                  f"| Listed chemicals found in evidence | {r['chemical_grounding_rate']:.1%} |",
                  f"| Ingredients with health evidence that got an explanation | {r['cards_with_health_evidence_explained']:.1%} |",
                  f"| LLM failures (fell back to evidence) | {r['llm_failures']} |",
                  f"| End-to-end latency p50 / p95 (free tier) | {r['latency_p50_s']:.1f} s / {r['latency_p95_s']:.1f} s |", ""]
    (ROOT / "eval" / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nWrote eval/RESULTS.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["retrieval", "resolution", "coverage", "ocr", "grounding", "all", "report"])
    ap.add_argument("--limit", type=int, default=12)
    a = ap.parse_args()
    if a.task in ("retrieval", "all"):
        eval_retrieval()
    if a.task in ("resolution", "all"):
        eval_resolution()
    if a.task in ("coverage", "all"):
        eval_coverage()
    if a.task in ("ocr", "all"):
        eval_ocr(a.limit)
    if a.task in ("grounding", "all"):
        eval_grounding(a.limit)
    write_markdown()


if __name__ == "__main__":
    main()
