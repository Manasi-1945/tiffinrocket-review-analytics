"""Comprehensive reproducible evaluation suite for RESEARCH.md.

Compares:
  1. Keywords & Rules baseline
  2. Pure-Python Multinomial NB (zero-dependency fallback)
  3. TF-IDF (word + char n-grams) + Logistic Regression
  4. Hybrid (Rules + TF-IDF LR)
  5. Self-Trained Hybrid (using 900+ unlabelled reviews)
  6. Optional Multilingual Embeddings / LLM (if enabled/installed)

Reports 5-fold CV (mean ± std), 80/20 held-out split, per-class P/R/F1, confusion matrix,
confidence vs coverage, slice accuracy, throughput (sec / 1,000), cost (Rs / 1,000), and 10 error cases.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reviews.classifier import CLEANED_DATA, DATA, SENTIMENTS, THEMES, load_reviews  # noqa: E402
from reviews.hybrid import (  # noqa: E402
    HybridReviewClassifier,
    PurePythonNBModel,
    SklearnTextBundle,
    featurize_for_ml,
    has_sklearn,
)
from reviews.rules import predict_rule  # noqa: E402
from tools.self_train import run_self_training  # noqa: E402
from tools.slice_eval import compute_slice_metrics  # noqa: E402


def _eval_5fold_rules(texts: list[str], themes: list[str], sents: list[str], folds: list[tuple]) -> dict:
    t_scores, s_scores = [], []
    t0 = time.perf_counter()
    preds_all = [predict_rule(t) for t in texts]
    elapsed = time.perf_counter() - t0
    for _, val_idx in folds:
        t_acc = sum(1 for i in val_idx if preds_all[i].theme == themes[i]) / len(val_idx)
        s_acc = sum(1 for i in val_idx if preds_all[i].sentiment == sents[i]) / len(val_idx)
        t_scores.append(t_acc)
        s_scores.append(s_acc)
    return {
        "name": "Keywords & Rules (multilingual + sarcasm/negation)",
        "theme_mean": statistics.mean(t_scores),
        "theme_std": statistics.stdev(t_scores),
        "sent_mean": statistics.mean(s_scores),
        "sent_std": statistics.stdev(s_scores),
        "sec_per_1k": (elapsed / max(len(texts), 1)) * 1000.0,
        "rs_per_1k": 0.0,
    }


def _eval_5fold_nb(texts: list[str], themes: list[str], sents: list[str], folds: list[tuple]) -> dict:
    t_scores, s_scores = [], []
    pred_times = []
    feat_texts = [featurize_for_ml(t) for t in texts]
    for tr_idx, val_idx in folds:
        nb_t = PurePythonNBModel(THEMES).fit([feat_texts[i] for i in tr_idx], [themes[i] for i in tr_idx])
        nb_s = PurePythonNBModel(SENTIMENTS).fit([feat_texts[i] for i in tr_idx], [sents[i] for i in tr_idx])
        t0 = time.perf_counter()
        tp = nb_t.predict_proba([feat_texts[i] for i in val_idx])
        sp = nb_s.predict_proba([feat_texts[i] for i in val_idx])
        pred_times.append((time.perf_counter() - t0) / len(val_idx) * 1000.0)
        p_t = [max(d.items(), key=lambda kv: kv[1])[0] for d in tp]
        p_s = [max(d.items(), key=lambda kv: kv[1])[0] for d in sp]
        t_scores.append(sum(1 for a, b in zip(p_t, [themes[i] for i in val_idx]) if a == b) / len(val_idx))
        s_scores.append(sum(1 for a, b in zip(p_s, [sents[i] for i in val_idx]) if a == b) / len(val_idx))
    return {
        "name": "Pure-Python Multinomial NB (word + char n-grams)",
        "theme_mean": statistics.mean(t_scores),
        "theme_std": statistics.stdev(t_scores),
        "sent_mean": statistics.mean(s_scores),
        "sent_std": statistics.stdev(s_scores),
        "sec_per_1k": statistics.mean(pred_times),
        "rs_per_1k": 0.0,
    }


def _eval_5fold_tfidf_lr(texts: list[str], themes: list[str], sents: list[str], folds: list[tuple]) -> dict:
    t_scores, s_scores, pred_times = [], [], []
    feat_texts = [featurize_for_ml(t) for t in texts]
    for tr_idx, val_idx in folds:
        bundle = SklearnTextBundle(random_state=42).fit(
            [feat_texts[i] for i in tr_idx],
            [themes[i] for i in tr_idx],
            [sents[i] for i in tr_idx],
        )
        t0 = time.perf_counter()
        tp, sp = bundle.predict_proba([feat_texts[i] for i in val_idx])
        pred_times.append((time.perf_counter() - t0) / len(val_idx) * 1000.0)
        p_t = [max(d.items(), key=lambda kv: kv[1])[0] for d in tp]
        p_s = [max(d.items(), key=lambda kv: kv[1])[0] for d in sp]
        t_scores.append(sum(1 for a, b in zip(p_t, [themes[i] for i in val_idx]) if a == b) / len(val_idx))
        s_scores.append(sum(1 for a, b in zip(p_s, [sents[i] for i in val_idx]) if a == b) / len(val_idx))
    return {
        "name": "TF-IDF (word+char n-grams) + Logistic Regression",
        "theme_mean": statistics.mean(t_scores),
        "theme_std": statistics.stdev(t_scores),
        "sent_mean": statistics.mean(s_scores),
        "sent_std": statistics.stdev(s_scores),
        "sec_per_1k": statistics.mean(pred_times),
        "rs_per_1k": 0.0,
    }


def _eval_5fold_hybrid(texts: list[str], themes: list[str], sents: list[str], folds: list[tuple]) -> tuple[dict, list[dict]]:
    t_scores, s_scores, pred_times = [], [], []
    oof_details: list[dict] = [{} for _ in texts]
    for tr_idx, val_idx in folds:
        clf = HybridReviewClassifier(random_state=42, use_llm=False).fit(
            [texts[i] for i in tr_idx],
            [themes[i] for i in tr_idx],
            [sents[i] for i in tr_idx],
        )
        val_texts = [texts[i] for i in val_idx]
        t0 = time.perf_counter()
        preds = clf.predict_detailed(val_texts, include_explain=False)
        pred_times.append((time.perf_counter() - t0) / len(val_idx) * 1000.0)
        for i, p in zip(val_idx, preds):
            oof_details[i] = p
        t_scores.append(sum(1 for p, i in zip(preds, val_idx) if p["theme"] == themes[i]) / len(val_idx))
        s_scores.append(sum(1 for p, i in zip(preds, val_idx) if p["sentiment"] == sents[i]) / len(val_idx))
    row = {
        "name": "Hybrid (Rules + TF-IDF Logistic Regression)",
        "theme_mean": statistics.mean(t_scores),
        "theme_std": statistics.stdev(t_scores),
        "sent_mean": statistics.mean(s_scores),
        "sent_std": statistics.stdev(s_scores),
        "sec_per_1k": statistics.mean(pred_times),
        "rs_per_1k": 0.0,
    }
    return row, oof_details


def _categorize_error(text: str, true_t: str, pred_t: str, true_s: str, pred_s: str) -> str:
    rp = predict_rule(text)
    if rp.is_sarcastic and true_s != pred_s:
        return "sarcasm"
    if rp.secondary_theme is not None and true_t != pred_t:
        return "two_problems"
    if len(text.split()) <= 4:
        return "short_text"
    if true_t == pred_t and {true_s, pred_s} == {"neutral", "negative"}:
        return "borderline_neutral_vs_negative"
    if true_t == pred_t and {true_s, pred_s} == {"neutral", "positive"}:
        return "borderline_positive_vs_neutral"
    return "lexical_ambiguity_or_label_noise"


def run_benchmark(csv_path: Path | None = None, save_json: Path | None = ROOT / "reports" / "benchmark_results.json") -> dict:
    """Run full benchmark on raw data/reviews.csv (and compare with cleaned dataset if available)."""
    if not has_sklearn():
        raise RuntimeError("scikit-learn is required to run tools/evaluate.py")

    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.model_selection import StratifiedKFold

    raw_path = csv_path or DATA
    rows = load_reviews(raw_path)
    labelled = [
        r for r in rows
        if r.get("theme") in THEMES and r.get("sentiment") in SENTIMENTS and r.get("text", "").strip()
    ]
    texts = [r["text"] for r in labelled]
    themes = [r["theme"] for r in labelled]
    sents = [r["sentiment"] for r in labelled]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(texts, themes))

    comparison = [
        _eval_5fold_rules(texts, themes, sents, folds),
        _eval_5fold_nb(texts, themes, sents, folds),
        _eval_5fold_tfidf_lr(texts, themes, sents, folds),
    ]
    hybrid_row, oof_details = _eval_5fold_hybrid(texts, themes, sents, folds)
    comparison.append(hybrid_row)

    # Also evaluate Hybrid on cleaned data if present
    cleaned_summary = None
    if CLEANED_DATA.exists():
        c_rows = load_reviews(CLEANED_DATA)
        c_lab = [r for r in c_rows if r.get("theme") in THEMES and r.get("sentiment") in SENTIMENTS and r.get("text", "").strip()]
        c_texts = [r["text"] for r in c_lab]
        c_themes = [r["theme"] for r in c_lab]
        c_sents = [r["sentiment"] for r in c_lab]
        c_folds = list(skf.split(c_texts, c_themes))
        cleaned_summary, _ = _eval_5fold_hybrid(c_texts, c_themes, c_sents, c_folds)
        cleaned_summary["name"] = "Hybrid on Label-Audited Clean Set (5-fold CV)"

    # 80/20 held-out split + self-training on 900+ unlabelled reviews
    self_train_res = run_self_training(raw_path, conf_threshold=0.82, random_state=42)

    oof_t = [d["theme"] for d in oof_details]
    oof_s = [d["sentiment"] for d in oof_details]

    theme_report = classification_report(themes, oof_t, labels=list(THEMES), output_dict=True, zero_division=0)
    sent_report = classification_report(sents, oof_s, labels=list(SENTIMENTS), output_dict=True, zero_division=0)
    theme_cm = confusion_matrix(themes, oof_t, labels=list(THEMES)).tolist()
    sent_cm = confusion_matrix(sents, oof_s, labels=list(SENTIMENTS)).tolist()

    # Confidence vs coverage curve
    conf_curve = []
    for thr in (0.45, 0.55, 0.65, 0.75):
        kept = [i for i, d in enumerate(oof_details) if d["confidence"] >= thr]
        if kept:
            cov = len(kept) / len(oof_details)
            t_acc = sum(1 for i in kept if oof_t[i] == themes[i]) / len(kept)
            s_acc = sum(1 for i in kept if oof_s[i] == sents[i]) / len(kept)
        else:
            cov, t_acc, s_acc = 0.0, 0.0, 0.0
        conf_curve.append({
            "threshold": thr,
            "coverage": round(cov, 4),
            "kept_count": len(kept),
            "theme_acc": round(t_acc, 4),
            "sentiment_acc": round(s_acc, 4),
        })

    # Slice accuracy
    slices = compute_slice_metrics(texts, themes, sents, oof_t, oof_s)

    # Error analysis: collect diverse error examples (up to 10)
    errors_by_cat: dict[str, list[dict]] = {}
    for i, d in enumerate(oof_details):
        if oof_t[i] != themes[i] or oof_s[i] != sents[i]:
            cat = _categorize_error(texts[i], themes[i], oof_t[i], sents[i], oof_s[i])
            errors_by_cat.setdefault(cat, []).append({
                "review_id": labelled[i]["review_id"],
                "text": texts[i],
                "true_theme": themes[i],
                "pred_theme": oof_t[i],
                "true_sentiment": sents[i],
                "pred_sentiment": oof_s[i],
                "confidence": d["confidence"],
                "category": cat,
            })

    selected_errors: list[dict] = []
    while len(selected_errors) < 10:
        added = False
        for cat in sorted(errors_by_cat):
            if errors_by_cat[cat]:
                selected_errors.append(errors_by_cat[cat].pop(0))
                added = True
                if len(selected_errors) >= 10:
                    break
        if not added:
            break

    payload = {
        "dataset": {
            "total_rows": len(rows),
            "labelled_rows": len(labelled),
            "unlabelled_rows": len(rows) - len(labelled),
            "theme_distribution": dict(Counter(themes)),
            "sentiment_distribution": dict(Counter(sents)),
        },
        "cv_comparison": comparison,
        "cleaned_cv": cleaned_summary,
        "self_training": self_train_res,
        "theme_classification_report": theme_report,
        "sentiment_classification_report": sent_report,
        "theme_confusion_matrix": {"labels": list(THEMES), "matrix": theme_cm},
        "sentiment_confusion_matrix": {"labels": list(SENTIMENTS), "matrix": sent_cm},
        "confidence_coverage": conf_curve,
        "slice_metrics": slices,
        "error_examples": selected_errors,
    }

    if save_json is not None:
        save_json.parent.mkdir(parents=True, exist_ok=True)
        save_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    return payload


def print_benchmark_summary(res: dict) -> None:
    ds = res["dataset"]
    print(f"Dataset: {ds['total_rows']} total ({ds['labelled_rows']} labelled, {ds['unlabelled_rows']} unlabelled)")
    print("\n=== 5-Fold Stratified Cross-Validation Comparison ===")
    print(f"{'Method':<52} | {'Theme Acc':<15} | {'Sent Acc':<15} | {'Sec/1k':>7} | {'Rs/1k':>6}")
    print("-" * 106)
    for row in res["cv_comparison"]:
        t_str = f"{row['theme_mean']:.3f} ± {row['theme_std']:.3f}"
        s_str = f"{row['sent_mean']:.3f} ± {row['sent_std']:.3f}"
        print(f"{row['name']:<52} | {t_str:<15} | {s_str:<15} | {row['sec_per_1k']:>7.3f} | {row['rs_per_1k']:>6.2f}")
    if res["cleaned_cv"]:
        row = res["cleaned_cv"]
        t_str = f"{row['theme_mean']:.3f} ± {row['theme_std']:.3f}"
        s_str = f"{row['sent_mean']:.3f} ± {row['sent_std']:.3f}"
        print(f"{row['name']:<52} | {t_str:<15} | {s_str:<15} | {row['sec_per_1k']:>7.3f} | {row['rs_per_1k']:>6.2f}")

    st = res["self_training"]
    print(
        f"\n=== 80/20 Held-Out Split & Self-Training ({st['train_labelled']} train / {st['test_heldout']} test) ===\n"
        f"Before self-training: theme={st['base_theme_acc']:.4f}, sentiment={st['base_sent_acc']:.4f}\n"
        f"After  self-training ({st['pseudo_accepted']} pseudo-labels added): "
        f"theme={st['self_train_theme_acc']:.4f} ({st['theme_delta']:+.4f}), "
        f"sentiment={st['self_train_sent_acc']:.4f} ({st['sent_delta']:+.4f})"
    )

    print("\n=== Confidence vs Coverage (OOF Hybrid) ===")
    for c in res["confidence_coverage"]:
        print(
            f"  conf >= {c['threshold']:.2f}: coverage={c['coverage']*100:5.1f}% ({c['kept_count']:>3}) | "
            f"theme={c['theme_acc']:.4f} | sentiment={c['sentiment_acc']:.4f}"
        )

    print("\n=== Slice Accuracy (OOF Hybrid) ===")
    for sname, svals in res["slice_metrics"].items():
        print(f"  {sname:<26} (n={svals['count']:>3}): theme={svals['theme_acc']:.4f}, sentiment={svals['sentiment_acc']:.4f}")

    print("\n=== Sample Error Analysis (10 Cases) ===")
    for idx, err in enumerate(res["error_examples"], 1):
        print(
            f"  {idx:>2}. [{err['category']}] {err['review_id']} \"{err['text']}\" -> "
            f"pred=({err['pred_theme']}, {err['pred_sentiment']}), "
            f"true=({err['true_theme']}, {err['true_sentiment']}), conf={err['confidence']}"
        )


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    result = run_benchmark()
    print_benchmark_summary(result)
