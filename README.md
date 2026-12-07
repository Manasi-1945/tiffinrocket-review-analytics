# Customer Review Classification & Weekly Issue Analytics

An end-to-end NLP system that automatically tags noisy food-delivery customer reviews by **complaint theme** and **sentiment**, handles Hinglish, Devanagari, emojis, typos, negation, and sarcasm, and generates weekly top-issue reports and an interactive analytics dashboard.

---

## What This Project Does

- **Theme & Sentiment Classification (`reviews/classifier.py`):** Tags every review into one of 7 themes (`late_delivery`, `cold_food`, `wrong_item`, `rude_staff`, `price`, `app_issue`, `other`) and 3 sentiments (`positive`, `negative`, `neutral`), resolving sarcasm to its intended negative meaning and prioritizing the primary complaint when multiple issues appear.
- **Hybrid NLP Pipeline (`reviews/hybrid.py`, `reviews/rules.py`):** Combines multilingual keyword, negation, and sarcasm rules with a Word (1–2) + Character (3–5) TF-IDF Logistic Regression model, plus a zero-dependency pure-Python Naive Bayes fallback and an optional cached LLM fallback (`reviews/llm.py`) for low-confidence reviews.
- **Multilingual & Noisy Text Handling (`reviews/lang.py`, `reviews/emoji_map.py`, `reviews/text_utils.py`):** Supports English, Hinglish spelling variants, and Devanagari script (`U+0900–U+097F`), maps emoji cues, normalizes typos via `difflib` fuzzy matching, and masks PII (phone numbers, emails, order IDs).
- **Confidence, Severity & Explainability (`reviews/severity.py`, `reviews/explain.py`):** Flags low-confidence predictions (`< 0.55`) for human review, assigns a `1–5` urgency score for critical escalations, and explains matched keywords, emojis, and top model features.
- **Weekly Reporting & Dashboard (`reviews/report.py`, `app.py`):** Computes the top 3 negative complaint themes per week with week-over-week trends, exports PNG/SVG charts, provides a CLI (`python -m reviews`), and includes a clean Streamlit dashboard (`app.py`).
- **Data Quality & Benchmarking (`tools/`):** Includes 5-fold stratified cross-validation, slice accuracy evaluation, out-of-fold noisy-label auditing (`tools/label_audit.py`), and semi-supervised self-training experiments (`tools/self_train.py`).

---

## Results Summary

Evaluated with 5-fold stratified cross-validation on 600 labelled reviews (with fixed `random_state=42`):

| Approach | Theme Accuracy | Sentiment Accuracy | Speed (per 1,000) | Cost (per 1,000) |
| --- | --- | --- | --- | --- |
| Keywords & Rules | 0.895 ± 0.025 | 0.902 ± 0.014 | 1.73 s | Rs 0.00 |
| Pure-Python Multinomial NB | 0.807 ± 0.030 | 0.893 ± 0.031 | 0.54 s | Rs 0.00 |
| TF-IDF (word + char) + Logistic Regression | 0.885 ± 0.043 | 0.900 ± 0.020 | 0.57 s | Rs 0.00 |
| **Hybrid (Rules + TF-IDF LR)** | **0.905 ± 0.016** | **0.908 ± 0.024** | **2.44 s** | **Rs 0.00** |
| Hybrid (after label-noise audit) | 0.930 ± 0.011 | 0.962 ± 0.030 | 2.59 s | Rs 0.00 |

See [`RESEARCH.md`](RESEARCH.md) for per-class precision/recall/F1, confidence-vs-coverage analysis, slice metrics, and error analysis, and [`OPS_SUMMARY.md`](OPS_SUMMARY.md) for the operations summary.

---

## Project Structure

```text
├── reviews/
│   ├── classifier.py     # Public API: classify, weekly_report, load_reviews
│   ├── hybrid.py         # Hybrid Rules + TF-IDF LR + Pure-Python NB fallback
│   ├── rules.py          # Negation, contrast, sarcasm, and multi-problem rules
│   ├── lang.py           # English/Hinglish/Devanagari detection & fuzzy typo fix
│   ├── emoji_map.py      # Emoji-to-theme, sentiment, and sarcasm signals
│   ├── text_utils.py     # Cleaning, slang expansion, and PII masking
│   ├── explain.py        # Prediction cue and linear feature attribution
│   ├── severity.py       # 1–5 urgency scoring for critical issues
│   ├── report.py         # Weekly trend reports, CLI, and PNG/SVG chart export
│   ├── embed.py          # Optional sentence-transformers classifier
│   └── llm.py            # Optional OpenAI-compatible / Ollama LLM helper
├── tools/
│   ├── evaluate.py       # 5-fold CV, slice metrics, confusion matrices, errors
│   ├── label_audit.py    # Out-of-fold noisy label detector
│   ├── self_train.py     # Semi-supervised self-training on unlabelled reviews
│   ├── slice_eval.py     # Accuracy breakdown by script, emoji, length, sarcasm
│   ├── run_weekly_reports.py
│   └── refresh_all.py    # One-command dataset + benchmark + test runner
├── tests/
│   ├── test_sample.py    # Core API and weekly report tests
│   └── test_extra.py     # Multilingual, emoji, sarcasm, negation, PII, CLI tests
├── app.py                # Streamlit interactive analytics dashboard
├── cli.py                # CLI wrapper
└── requirements.txt
```

---

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate the review dataset (replace with your email)
python data/generate.py --me your.email@example.com

# 3. Run all 16 unit and edge-case tests
python -m pytest -v

# 4. Print weekly reports and generate charts
python tools/run_weekly_reports.py
python -m reviews report --week 3
python -m reviews classify "great, only 90 minutes late 👏"

# 5. Launch the interactive Streamlit dashboard
python -m streamlit run app.py
```

Or run the entire pipeline (generate data, audit labels, benchmark, build reports/charts, run `pytest`) in one step:

```bash
python tools/refresh_all.py --me your.email@example.com
```

---

## Challenges & Future Improvements

- **Sarcasm vs. genuine praise:** Standalone positive phrases like `"super fast delivery"` or `"go-to app"` caused false sarcasm triggers until restricted to praise paired with negative facts or sarcasm emojis (raising sarcasm slice accuracy to `91.1%`).
- **Typos & Hinglish variants:** Combining a Hinglish spelling map and cached `difflib` fuzzy normalization with character n-gram (`3–5`) TF-IDF handled spelling noise cleanly without slowing inference.
- **Future work:** Dedicated clause-level ranking for reviews containing two equal complaints, and active-learning retraining from the low-confidence human review queue.

---

## AI Tools Note

Built with assistance from **Antigravity + Gemini** for structuring modules, expanding multilingual/edge-case test coverage, and building evaluation/reporting scripts. All benchmarks, label audits, charts, and tests were executed and verified locally.
