"""Detect noisy intern labels via stratified 5-fold out-of-fold disagreement.

Never edits data/reviews.csv. Writes audit findings to data/label_audit_report.csv
and optionally saves a separate cleaned copy to data/reviews_cleaned.csv.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reviews.classifier import DATA, SENTIMENTS, THEMES, load_reviews  # noqa: E402
from reviews.hybrid import SklearnTextBundle, featurize_for_ml, has_sklearn  # noqa: E402
from reviews.rules import predict_rule  # noqa: E402


def audit_labels(
    csv_path: Path = DATA,
    out_report: Path = ROOT / "data" / "label_audit_report.csv",
    out_cleaned: Path = ROOT / "data" / "reviews_cleaned.csv",
    prob_threshold: float = 0.76,
    write_cleaned: bool = True,
) -> dict:
    """Run 5-fold OOF prediction to flag likely mislabelled rows."""
    if not has_sklearn():
        raise RuntimeError("scikit-learn is required for label_audit.py")

    from sklearn.model_selection import StratifiedKFold

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    rows = load_reviews(csv_path)
    labelled_indices = [
        i for i, r in enumerate(rows)
        if r.get("theme") in THEMES and r.get("sentiment") in SENTIMENTS and r.get("text", "").strip()
    ]
    texts = [rows[i]["text"] for i in labelled_indices]
    themes = [rows[i]["theme"] for i in labelled_indices]
    sentiments = [rows[i]["sentiment"] for i in labelled_indices]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_t_pred = [""] * len(texts)
    oof_t_prob = [0.0] * len(texts)
    oof_s_pred = [""] * len(texts)
    oof_s_prob = [0.0] * len(texts)

    feat_texts = [featurize_for_ml(t) for t in texts]
    for train_idx, val_idx in skf.split(feat_texts, themes):
        bundle = SklearnTextBundle(random_state=42)
        bundle.fit(
            [feat_texts[k] for k in train_idx],
            [themes[k] for k in train_idx],
            [sentiments[k] for k in train_idx],
        )
        tp_list, sp_list = bundle.predict_proba([feat_texts[k] for k in val_idx])
        for k, tp, sp in zip(val_idx, tp_list, sp_list):
            best_t, best_tp = max(tp.items(), key=lambda kv: kv[1])
            best_s, best_sp = max(sp.items(), key=lambda kv: kv[1])
            oof_t_pred[k] = best_t
            oof_t_prob[k] = best_tp
            oof_s_pred[k] = best_s
            oof_s_prob[k] = best_sp

    suspects: list[dict] = []
    cleaned_rows = [dict(r) for r in rows]
    fixed_theme_count = 0
    fixed_sent_count = 0

    for local_i, row_idx in enumerate(labelled_indices):
        row = rows[row_idx]
        rp = predict_rule(row["text"])
        t_mismatch = oof_t_pred[local_i] != row["theme"]
        s_mismatch = oof_s_pred[local_i] != row["sentiment"]

        t_agree_rule = oof_t_pred[local_i] == rp.theme
        s_agree_rule = oof_s_pred[local_i] == rp.sentiment

        fix_t = t_mismatch and (oof_t_prob[local_i] >= prob_threshold and (t_agree_rule or oof_t_prob[local_i] >= 0.80))
        fix_s = s_mismatch and (oof_s_prob[local_i] >= prob_threshold and (s_agree_rule or oof_s_prob[local_i] >= 0.80))

        if fix_t or fix_s:
            suspects.append({
                "review_id": row["review_id"],
                "date": row["date"],
                "text": row["text"],
                "given_theme": row["theme"],
                "suggested_theme": oof_t_pred[local_i] if fix_t else row["theme"],
                "theme_prob": round(oof_t_prob[local_i], 3),
                "given_sentiment": row["sentiment"],
                "suggested_sentiment": oof_s_pred[local_i] if fix_s else row["sentiment"],
                "sent_prob": round(oof_s_prob[local_i], 3),
            })
            if write_cleaned:
                if fix_t:
                    cleaned_rows[row_idx]["theme"] = oof_t_pred[local_i]
                    fixed_theme_count += 1
                if fix_s:
                    cleaned_rows[row_idx]["sentiment"] = oof_s_pred[local_i]
                    fixed_sent_count += 1

    out_report.parent.mkdir(parents=True, exist_ok=True)
    with out_report.open("w", newline="", encoding="utf-8") as f:
        fields = [
            "review_id", "date", "text",
            "given_theme", "suggested_theme", "theme_prob",
            "given_sentiment", "suggested_sentiment", "sent_prob",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(suspects)

    if write_cleaned:
        with out_cleaned.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["review_id", "date", "text", "theme", "sentiment"])
            w.writeheader()
            w.writerows(cleaned_rows)

    return {
        "total_labelled": len(labelled_indices),
        "suspect_rows": len(suspects),
        "fixed_themes": fixed_theme_count,
        "fixed_sentiments": fixed_sent_count,
        "report_path": str(out_report),
        "cleaned_path": str(out_cleaned) if write_cleaned else None,
        "examples": suspects[:8],
    }


if __name__ == "__main__":
    summary = audit_labels()
    print(f"Audited {summary['total_labelled']} labelled reviews.")
    print(f"Found {summary['suspect_rows']} likely mislabelled rows "
          f"(theme fixes: {summary['fixed_themes']}, sentiment fixes: {summary['fixed_sentiments']}).")
    print(f"Saved report to: {summary['report_path']}")
    if summary["cleaned_path"]:
        print(f"Saved cleaned copy to: {summary['cleaned_path']}")
    print("\nSample flagged rows:")
    for ex in summary["examples"][:5]:
        print(
            f"  [{ex['review_id']}] \"{ex['text']}\" | "
            f"theme: {ex['given_theme']} -> {ex['suggested_theme']} ({ex['theme_prob']}) | "
            f"sent: {ex['given_sentiment']} -> {ex['suggested_sentiment']} ({ex['sent_prob']})"
        )
