"""Semi-supervised self-training experiment using the ~900+ unlabelled reviews."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reviews.classifier import DATA, SENTIMENTS, THEMES, load_reviews  # noqa: E402
from reviews.hybrid import HybridReviewClassifier, SklearnTextBundle, featurize_for_ml, has_sklearn  # noqa: E402


def run_self_training(
    csv_path: Path = DATA,
    conf_threshold: float = 0.82,
    random_state: int = 42,
) -> dict:
    """Compare held-out 20% accuracy before and after confidence-thresholded self-training."""
    if not has_sklearn():
        raise RuntimeError("scikit-learn is required for self_train.py")

    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split

    rows = load_reviews(csv_path)
    labelled = [
        r for r in rows
        if r.get("theme") in THEMES and r.get("sentiment") in SENTIMENTS and r.get("text", "").strip()
    ]
    unlabelled = [
        r["text"] for r in rows
        if not (r.get("theme") and r.get("sentiment")) and r.get("text", "").strip()
    ]

    texts = [r["text"] for r in labelled]
    themes = [r["theme"] for r in labelled]
    sentiments = [r["sentiment"] for r in labelled]

    tr_idx, te_idx = train_test_split(
        list(range(len(texts))),
        test_size=0.20,
        random_state=random_state,
        stratify=themes,
    )

    tr_texts = [texts[i] for i in tr_idx]
    tr_themes = [themes[i] for i in tr_idx]
    tr_sents = [sentiments[i] for i in tr_idx]

    te_texts = [texts[i] for i in te_idx]
    te_themes = [themes[i] for i in te_idx]
    te_sents = [sentiments[i] for i in te_idx]

    # 1. Baseline supervised (480 train -> 120 test)
    base_clf = HybridReviewClassifier(random_state=random_state).fit(tr_texts, tr_themes, tr_sents)
    base_preds = base_clf.predict(te_texts)
    base_t_acc = accuracy_score(te_themes, [p["theme"] for p in base_preds])
    base_s_acc = accuracy_score(te_sents, [p["sentiment"] for p in base_preds])

    # 2. Pseudo-label unlabelled pool using base ML + Hybrid confidence
    base_ml = SklearnTextBundle(random_state=random_state).fit(
        [featurize_for_ml(t) for t in tr_texts], tr_themes, tr_sents
    )
    unlab_feats = [featurize_for_ml(t) for t in unlabelled]
    tp_list, sp_list = base_ml.predict_proba(unlab_feats)

    pseudo_texts: list[str] = []
    pseudo_themes: list[str] = []
    pseudo_sents: list[str] = []

    for raw_t, tp, sp in zip(unlabelled, tp_list, sp_list):
        best_t, best_tp = max(tp.items(), key=lambda kv: kv[1])
        best_s, best_sp = max(sp.items(), key=lambda kv: kv[1])
        if best_tp >= conf_threshold and best_sp >= conf_threshold:
            pseudo_texts.append(raw_t)
            pseudo_themes.append(best_t)
            pseudo_sents.append(best_s)

    # 3. Retrain on labelled + high-confidence pseudo-labels
    st_clf = HybridReviewClassifier(random_state=random_state).fit(
        tr_texts + pseudo_texts,
        tr_themes + pseudo_themes,
        tr_sents + pseudo_sents,
    )
    st_preds = st_clf.predict(te_texts)
    st_t_acc = accuracy_score(te_themes, [p["theme"] for p in st_preds])
    st_s_acc = accuracy_score(te_sents, [p["sentiment"] for p in st_preds])

    return {
        "train_labelled": len(tr_texts),
        "test_heldout": len(te_texts),
        "unlabelled_total": len(unlabelled),
        "pseudo_accepted": len(pseudo_texts),
        "conf_threshold": conf_threshold,
        "base_theme_acc": round(float(base_t_acc), 4),
        "base_sent_acc": round(float(base_s_acc), 4),
        "self_train_theme_acc": round(float(st_t_acc), 4),
        "self_train_sent_acc": round(float(st_s_acc), 4),
        "theme_delta": round(float(st_t_acc - base_t_acc), 4),
        "sent_delta": round(float(st_s_acc - base_s_acc), 4),
    }


if __name__ == "__main__":
    res = run_self_training()
    print("=== Semi-Supervised Self-Training Experiment ===")
    print(f"Train/Test split: {res['train_labelled']} / {res['test_heldout']}")
    print(f"Unlabelled pool: {res['unlabelled_total']} | Accepted (>= {res['conf_threshold']}): {res['pseudo_accepted']}")
    print(f"Before self-training : theme={res['base_theme_acc']:.4f}, sentiment={res['base_sent_acc']:.4f}")
    print(f"After  self-training : theme={res['self_train_theme_acc']:.4f}, sentiment={res['self_train_sent_acc']:.4f}")
    print(f"Delta                : theme={res['theme_delta']:+.4f}, sentiment={res['sent_delta']:+.4f}")
