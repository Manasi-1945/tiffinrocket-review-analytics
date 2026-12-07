"""Hybrid review classifier: Rules + TF-IDF ML (with pure-Python NB fallback) + optional cached LLM."""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter, defaultdict

from .emoji_map import emojis_to_feature_tokens, extract_emoji_signals
from .explain import build_explanation, top_linear_features
from .lang import detect_script, normalize_multilingual_text
from .llm import ask as llm_ask
from .rules import RulePrediction, predict_rule
from .severity import score_severity
from .text_utils import extract_text_signals, mask_pii, safe_str

THEMES = ("late_delivery", "cold_food", "wrong_item", "rude_staff", "price", "app_issue", "other")
SENTIMENTS = ("positive", "negative", "neutral")

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion

    _HAS_SKLEARN = True
except ImportError:  # pragma: no cover - fallback tested independently
    TfidfVectorizer = None
    LogisticRegression = None
    FeatureUnion = None
    _HAS_SKLEARN = False


def has_sklearn() -> bool:
    """Return True if scikit-learn is available."""
    return _HAS_SKLEARN


def featurize_for_ml(text: object, rule_pred: RulePrediction | None = None) -> str:
    """Create a rich, normalized text representation with emoji and structural tokens."""
    raw = safe_str(text)
    if not raw.strip():
        return "__empty__"
    norm = normalize_multilingual_text(raw)
    rp = rule_pred if rule_pred is not None else predict_rule(raw)
    sig = extract_text_signals(raw)
    extra = [emojis_to_feature_tokens(raw), f"__script_{rp.script}__"]
    if rp.is_sarcastic:
        extra.append("__sarcasm__")
    if rp.negations_triggered:
        extra.extend(f"__neg_{n}__" for n in rp.negations_triggered)
    if sig["is_shouting"]:
        extra.append("__shouting__")
    if sig["exclamations"] >= 2:
        extra.append("__multi_excl__")
    if " but " in f" {norm} ":
        extra.append("__has_but__")
    return f"{norm} {' '.join(t for t in extra if t)}".strip()


class PurePythonNBModel:
    """Zero-dependency Multinomial Naive Bayes on word + char n-grams as fallback."""

    def __init__(self, classes: tuple[str, ...], alpha: float = 0.5):
        self.classes = list(classes)
        self.alpha = alpha
        self.class_log_prior: dict[str, float] = {}
        self.token_counts: dict[str, Counter] = {c: Counter() for c in self.classes}
        self.class_totals: dict[str, int] = {c: 0 for c in self.classes}
        self.vocab: set[str] = set()

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        words = re.findall(r"[a-zA-Z0-9_\u0900-\u097F]+", text.lower())
        tokens = list(words)
        for i in range(len(words) - 1):
            tokens.append(f"{words[i]}_{words[i+1]}")
        for w in words:
            if not w.startswith("__") and len(w) >= 4:
                for n in (3, 4):
                    for k in range(len(w) - n + 1):
                        tokens.append(f"c{n}:{w[k:k+n]}")
        return tokens

    def fit(self, texts: list[str], labels: list[str]) -> "PurePythonNBModel":
        n_docs = max(len(texts), 1)
        doc_counts = Counter(labels)
        for c in self.classes:
            self.class_log_prior[c] = math.log((doc_counts.get(c, 0) + 1e-3) / n_docs)
            self.token_counts[c] = Counter()
            self.class_totals[c] = 0
        self.vocab = set()
        for t, y in zip(texts, labels):
            if y not in self.token_counts:
                continue
            toks = self._tokenize(t)
            self.token_counts[y].update(toks)
            self.class_totals[y] += len(toks)
            self.vocab.update(toks)
        return self

    def predict_proba(self, texts: list[str]) -> list[dict[str, float]]:
        v_size = max(len(self.vocab), 1)
        out: list[dict[str, float]] = []
        for t in texts:
            toks = self._tokenize(t)
            log_scores: dict[str, float] = {}
            for c in self.classes:
                denom = self.class_totals[c] + self.alpha * v_size
                sc = self.class_log_prior[c]
                cnts = self.token_counts[c]
                for tok in toks:
                    if tok in self.vocab:
                        sc += math.log((cnts.get(tok, 0) + self.alpha) / denom)
                log_scores[c] = sc
            max_lp = max(log_scores.values())
            exps = {c: math.exp(lp - max_lp) for c, lp in log_scores.items()}
            z = sum(exps.values()) or 1.0
            out.append({c: exps[c] / z for c in self.classes})
        return out


class SklearnTextBundle:
    """Word + character n-gram TF-IDF with Logistic Regression."""

    def __init__(self, random_state: int = 42, c_theme: float = 3.0, c_sent: float = 2.5):
        self.random_state = random_state
        self.theme_vec = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
        ])
        self.sent_vec = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True)),
        ])
        self.theme_clf = LogisticRegression(C=c_theme, max_iter=1000, random_state=random_state)
        self.sent_clf = LogisticRegression(C=c_sent, max_iter=1000, random_state=random_state)

    def fit(self, feat_texts: list[str], themes: list[str], sentiments: list[str]) -> "SklearnTextBundle":
        X_t = self.theme_vec.fit_transform(feat_texts)
        self.theme_clf.fit(X_t, themes)
        X_s = self.sent_vec.fit_transform(feat_texts)
        self.sent_clf.fit(X_s, sentiments)
        return self

    def predict_proba(self, feat_texts: list[str]) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
        X_t = self.theme_vec.transform(feat_texts)
        X_s = self.sent_vec.transform(feat_texts)
        t_probs_arr = self.theme_clf.predict_proba(X_t)
        s_probs_arr = self.sent_clf.predict_proba(X_s)
        t_classes = list(self.theme_clf.classes_)
        s_classes = list(self.sent_clf.classes_)

        theme_out = [
            {c: float(row[idx]) for idx, c in enumerate(t_classes)}
            for row in t_probs_arr
        ]
        sent_out = [
            {c: float(row[idx]) for idx, c in enumerate(s_classes)}
            for row in s_probs_arr
        ]
        return theme_out, sent_out


def _rule_to_probs(rp: RulePrediction) -> tuple[dict[str, float], dict[str, float]]:
    """Convert a RulePrediction into smooth probability distributions."""
    t_probs = {t: 0.02 for t in THEMES}
    if rp.theme_scores:
        total = sum(rp.theme_scores.values()) + 1.5
        for t, sc in rp.theme_scores.items():
            t_probs[t] = max(t_probs[t], sc / total)
    # Give primary theme the bulk of mass aligned with rule confidence
    rem = max(0.05, 1.0 - rp.theme_confidence)
    for t in THEMES:
        t_probs[t] = (rem / max(len(THEMES) - 1, 1)) if t != rp.theme else rp.theme_confidence

    s_probs = {s: max(0.01, (1.0 - rp.sentiment_confidence) / 2.0) for s in SENTIMENTS}
    s_probs[rp.sentiment] = rp.sentiment_confidence
    return t_probs, s_probs


class HybridReviewClassifier:
    """Combines rules, TF-IDF ML (or NB fallback), confidence flagging, and optional LLM fallback."""

    def __init__(
        self,
        random_state: int = 42,
        review_threshold: float = 0.55,
        use_llm: bool | None = None,
        prefer_sklearn: bool = True,
    ):
        self.random_state = random_state
        self.review_threshold = review_threshold
        if use_llm is None:
            use_llm = os.environ.get("ENABLE_LLM_FALLBACK", "").strip() in {"1", "true", "yes"}
        self.use_llm = use_llm
        self.prefer_sklearn = prefer_sklearn and _HAS_SKLEARN
        self._ml_sklearn: SklearnTextBundle | None = None
        self._ml_nb_theme: PurePythonNBModel | None = None
        self._ml_nb_sent: PurePythonNBModel | None = None
        self._llm_cache: dict[str, dict] = {}
        self.is_fitted = False

    def fit(self, texts: list[str], themes: list[str], sentiments: list[str]) -> "HybridReviewClassifier":
        """Fit underlying ML models on labelled training reviews."""
        if not texts:
            self.is_fitted = False
            return self
        feat_texts = [featurize_for_ml(t) for t in texts]
        if self.prefer_sklearn:
            bundle = SklearnTextBundle(random_state=self.random_state)
            bundle.fit(feat_texts, themes, sentiments)
            self._ml_sklearn = bundle
        else:
            self._ml_nb_theme = PurePythonNBModel(THEMES).fit(feat_texts, themes)
            self._ml_nb_sent = PurePythonNBModel(SENTIMENTS).fit(feat_texts, sentiments)
        self.is_fitted = True
        return self

    def _ml_predict_proba(self, feat_texts: list[str]) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
        if self._ml_sklearn is not None:
            return self._ml_sklearn.predict_proba(feat_texts)
        if self._ml_nb_theme is not None and self._ml_nb_sent is not None:
            return self._ml_nb_theme.predict_proba(feat_texts), self._ml_nb_sent.predict_proba(feat_texts)
        # Unfitted uniform fallback
        t_u = [{t: 1.0 / len(THEMES) for t in THEMES} for _ in feat_texts]
        s_u = [{s: 1.0 / len(SENTIMENTS) for s in SENTIMENTS} for _ in feat_texts]
        return t_u, s_u

    def _ask_llm_fallback(self, raw_text: str) -> dict | None:
        """Query the configured LLM endpoint on PII-masked text with local caching."""
        masked = mask_pii(raw_text)
        cache_key = masked.strip().lower()
        if cache_key in self._llm_cache:
            return self._llm_cache[cache_key]

        prompt = (
            "Classify this TiffinRocket food-delivery customer review into JSON with keys "
            '"theme" and "sentiment".\n'
            f"Valid themes: {', '.join(THEMES)}.\n"
            f"Valid sentiments: {', '.join(SENTIMENTS)}.\n"
            "Sarcasm counts as negative. If two problems exist, pick the first/main one.\n"
            f"Review: {masked!r}\n"
            "Reply with JSON only."
        )
        try:
            reply = llm_ask(prompt, system="You are a concise NLP classifier returning valid JSON only.", timeout=15)
            m = re.search(r"\{.*\}", reply, re.DOTALL)
            if not m:
                return None
            parsed = json.loads(m.group(0))
            t = str(parsed.get("theme", "")).strip()
            s = str(parsed.get("sentiment", "")).strip()
            if t in THEMES and s in SENTIMENTS:
                res = {"theme": t, "sentiment": s}
                self._llm_cache[cache_key] = res
                return res
        except Exception:
            return None
        return None

    def predict_detailed(self, texts: list[str], include_explain: bool = True) -> list[dict]:
        """Predict theme, secondary_theme, sentiment, confidence, severity, and explanation."""
        if not texts:
            return []

        raw_texts = [safe_str(t) for t in texts]
        rule_preds = [predict_rule(t) for t in raw_texts]
        feat_texts = [featurize_for_ml(t, rp) for t, rp in zip(raw_texts, rule_preds)]

        if self.is_fitted:
            ml_t_probs, ml_s_probs = self._ml_predict_proba(feat_texts)
        else:
            ml_t_probs, ml_s_probs = _rule_to_probs(rule_preds[0]) if False else (
                [{t: 1.0 / len(THEMES) for t in THEMES} for _ in raw_texts],
                [{s: 1.0 / len(SENTIMENTS) for s in SENTIMENTS} for _ in raw_texts],
            )

        results: list[dict] = []
        for idx, (raw, rp, feat_t) in enumerate(zip(raw_texts, rule_preds, feat_texts)):
            emoji_sig = extract_emoji_signals(raw)
            rt_probs, rs_probs = _rule_to_probs(rp)
            mt_probs = ml_t_probs[idx]
            ms_probs = ml_s_probs[idx]

            # Dynamic weighting: rules dominate on empty, emoji-only, Devanagari, sarcasm, or explicit negation
            if not raw.strip() or emoji_sig.is_emoji_only or rp.script in ("devanagari", "mixed") or not self.is_fitted:
                w_theme_rule = 0.92
                w_sent_rule = 0.92
                source = "rules"
            else:
                w_theme_rule = 0.35 if not rp.negations_triggered else 0.72
                w_sent_rule = 0.78 if rp.is_sarcastic else (0.72 if rp.negations_triggered else 0.25)
                source = "hybrid_ml"

            blended_t = {
                t: (1.0 - w_theme_rule) * mt_probs.get(t, 0.0) + w_theme_rule * rt_probs.get(t, 0.0)
                for t in THEMES
            }
            blended_s = {
                s: (1.0 - w_sent_rule) * ms_probs.get(s, 0.0) + w_sent_rule * rs_probs.get(s, 0.0)
                for s in SENTIMENTS
            }

            theme = max(blended_t.items(), key=lambda kv: (kv[1], kv[0]))[0]
            sentiment = max(blended_s.items(), key=lambda kv: (kv[1], kv[0]))[0]
            t_conf = float(blended_t[theme])
            s_conf = float(blended_s[sentiment])
            overall_conf = round(min(t_conf, s_conf), 3)

            # Optional LLM fallback for low-confidence reviews
            if self.use_llm and overall_conf < self.review_threshold and raw.strip():
                llm_res = self._ask_llm_fallback(raw)
                if llm_res is not None:
                    theme = llm_res["theme"]
                    sentiment = llm_res["sentiment"]
                    source = "llm_fallback"
                    overall_conf = max(overall_conf, 0.65)

            needs_review = overall_conf < self.review_threshold
            sev = score_severity(raw, theme=theme, sentiment=sentiment)

            ml_t_feats: list[str] = []
            ml_s_feats: list[str] = []
            if include_explain and self._ml_sklearn is not None and source != "rules":
                ml_t_feats = top_linear_features(self._ml_sklearn.theme_vec, self._ml_sklearn.theme_clf, feat_t, theme)
                ml_s_feats = top_linear_features(self._ml_sklearn.sent_vec, self._ml_sklearn.sent_clf, feat_t, sentiment)

            item = {
                "theme": theme,
                "secondary_theme": rp.secondary_theme if rp.secondary_theme != theme else None,
                "sentiment": sentiment,
                "confidence": overall_conf,
                "theme_confidence": round(t_conf, 3),
                "sentiment_confidence": round(s_conf, 3),
                "needs_human_review": needs_review,
                "severity": sev["severity"],
                "severity_level": sev["level"],
                "severity_reasons": sev["reasons"],
                "source": source,
            }
            if include_explain:
                item["explanation"] = build_explanation(
                    rp,
                    raw,
                    source=source,
                    ml_theme_features=ml_t_feats,
                    ml_sentiment_features=ml_s_feats,
                )
            results.append(item)

        return results

    def predict(self, texts: list[str]) -> list[dict[str, str]]:
        """Return [{"theme": ..., "sentiment": ...}, ...] in the same order."""
        detailed = self.predict_detailed(texts, include_explain=False)
        return [{"theme": d["theme"], "sentiment": d["sentiment"]} for d in detailed]
