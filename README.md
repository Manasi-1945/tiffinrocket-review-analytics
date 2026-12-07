# AZ4C Campus Assignment, Level 2: What are customers complaining about?

This is a Level 2 assignment for AZ4C's campus drive. It should take **about 8 to 10 hours**, and you have
**3 days** to submit it. You only need free tools: Python 3.10 or newer, Git and a GitHub account. An AI model is
optional.

> **Keep the `reviews` folder and its function names as they are.** Our hidden tests run your code through
> them, so a renamed or moved folder can't be graded. Add your own files and modules around them. We grade
> one problem: if you started another level first, delete that level's folder before you hand in.

## The business

TiffinRocket (a made-up company) delivers food from local restaurants. Customers leave about 2,000 reviews a
week. Nobody has time to read them, so the same problems come back week after week: late riders, cold food,
missing items.

The operations manager wants two things:

1. Every review tagged with a **theme** (what it is about) and a **sentiment** (how the customer feels).
2. A **weekly report**: the top 3 problems this week, how many reviews complained about each, and one example
   review for each, so she knows what to fix first.

## The labels

| Theme | What it means | Example |
| --- | --- | --- |
| `late_delivery` | The order came late | "waited 90 mins for my food" |
| `cold_food` | The food arrived cold | "biryani was ice cold" |
| `wrong_item` | Wrong or missing items | "ordered momos, got fries" |
| `rude_staff` | Rude rider, restaurant or support staff | "rider shouted at me" |
| `price` | Prices, fees, value for money | "delivery charge is more than the food" |
| `app_issue` | The app, payments, coupons, refunds | "payment deducted but order not placed" |
| `other` | No problem from the list: praise, "it was ok", or a different complaint (such as the taste) | "loved the dosa 😋" |

Sentiment is `positive`, `negative` or `neutral`. Sarcasm counts as what the customer means:
"great, only 90 minutes late 👏" is `late_delivery`, `negative`. When a review has two problems, the theme is the
one the customer complains about first and most.

Real reviews are messy, and yours are too: typos, Hinglish ("khana bilkul thanda tha"), emojis, sarcasm, very short
reviews and reviews with two problems. Some reviews are honestly borderline (is "a little late but ok" neutral or
negative?), so nobody gets 100%.

## Get started

```bash
python data/generate.py --me your.email@example.com   # use the email your invitation was sent to
pip install -r requirements.txt
python -m pytest            # the sample tests: they fail until you write your code
```

`generate.py` makes **your own** `data/reviews.csv`: about 1,500 reviews over four weeks (a sample of the real volume). Only **600 are labelled**
(theme and sentiment filled in); the rest are blank. The labels were made by a busy intern, so a few may be wrong.
Please don't edit the file: we regenerate the same file from your email. If you label more reviews yourself, keep
them in a file of your own and say so in RESEARCH.md.

## Step 1: Research first (RESEARCH.md)

Before you build, compare at least two of these on your labelled data, and fill in `RESEARCH.md` (one page):

- **Keywords and rules**: lists of words per theme ("late", "thanda", "rude"...) and simple rules.
- **A small trained model**: for example Naive Bayes or logistic regression on word counts (scikit-learn is fine,
  or write it yourself).
- **An AI model** (optional): `reviews/llm.py` is ready to call any OpenAI-compatible model, such as Ollama on
  your laptop (free) or Azure for Students.

For each one, report **theme accuracy**, **sentiment accuracy** and the **cost per 1,000 reviews** (time and money).
Measure accuracy on labelled reviews the method did **not** learn from (keep some aside). Also say how you used the
900 unlabelled reviews, if you did: that is part of the research.

## Step 2: Build it

Write the two functions in `reviews/classifier.py`. Each docstring says exactly what it must do.

| Function | What it does |
| --- | --- |
| `classify(texts)` | One `{"theme": ..., "sentiment": ...}` per text, same order |
| `weekly_report(reviews, week_start)` | The top 3 negative themes in that week: `[{"theme", "count", "example"}, ...]` |

`from reviews import classify, weekly_report` must keep working: we call these on reviews you have never seen.
Your code may train when it starts (from `data/reviews.csv`) or load a model file you commit. If you use an AI model,
read the settings from the environment (`llm.py` does): we run it with our own model, so every student is scored
the same way. Write **your own tests** in `tests/` for the cases you found tricky. We read them.

Then add a small script or notebook that prints the weekly report for each week of your data.

## Deliverables

1. A **public GitHub repository** with your code, `RESEARCH.md` and this README.
2. Replace "Your notes" below with: how to run your code; what was hard and how you solved it; what you would
   improve with more time; and an honest note on **how you used AI tools** (ChatGPT, Copilot or others). Using them
   is allowed. Be honest: it counts.
3. A **video of at most 5 minutes** (screen and voice): run your code, show this week's report, and explain one design
   choice in your own words (for example why you picked your method, or how you handle sarcasm). Upload it unlisted to
   YouTube, Loom or Google Drive.

Send the repository link and the video link with the submit link in your invitation email, before the deadline.

## How we score

| Part | Points |
| --- | --- |
| Hidden checks on 300 reviews you have not seen: theme accuracy (20), sentiment accuracy (15), the weekly report (15) | 50 |
| RESEARCH.md: a fair comparison, a clear choice, honest numbers | 15 |
| Video | 15 |
| Code quality | 10 |
| Your own tests | 5 |
| README and AI note | 5 |

Accuracy points come in steps, so a partial solution still earns points. Level 2 adds a bonus of 5.
Working code you understand beats clever code you can't explain. Good luck.

## Your notes

### How to run

```bash
# 1. Generate your personal dataset (replace with your invitation email)
python data/generate.py --me your.email@example.com

# 2. Install dependencies (core package also falls back cleanly to pure Python if sklearn is absent)
pip install -r requirements.txt

# 3. Run all unit & edge-case tests
python -m pytest -v

# 4. Run full weekly reports + generate chart (PNG/SVG)
python tools/run_weekly_reports.py
python -m reviews report --week 3
python -m reviews classify "great, only 90 minutes late 👏"

# 5. Re-run research benchmarks, label audit, and self-training experiments
python tools/refresh_all.py --me your.email@example.com

# Optional: launch interactive Streamlit dashboard (uses .streamlit/config.toml theme)
python -m streamlit run app.py
```

### Verified Results Summary

- **Tests:** `16 passed` (`4` sample tests + `12` edge-case tests in `tests/test_extra.py`)
- **5-Fold Stratified CV (600 labelled reviews):** **0.905 ± 0.016** theme accuracy, **0.908 ± 0.024** sentiment accuracy (**2.44 s / 1,000 reviews**, **Rs 0.00**)
- **Label-Audited Clean Set (5-Fold CV):** **0.930 ± 0.011** theme accuracy, **0.962 ± 0.030** sentiment accuracy

### Architecture & Key Capabilities

- **`reviews/classifier.py`** — Public API (`classify`, `weekly_report`, `load_reviews`, `THEMES`, `SENTIMENTS`) plus `classify_detailed` with lazy cached training and deterministic `random_state=42`.
- **`reviews/text_utils.py`** — Safe bad-input handling (`None`, empty, huge strings), repeated-letter collapsing (`sooo` -> `soo`), slang expansion, and PII masking (phones, emails, `#ORD...` IDs).
- **`reviews/emoji_map.py`** — Emoji signals for theme (`🥶`, `🐢`, `⏰`, `💸`), sentiment (`😡`, `😋`, `😐`), and sarcasm (`🙄`, `👏`, `🙃`, `🤡`), exported as both rule cues and ML feature tokens.
- **`reviews/lang.py`** — Script detection (English, Hinglish, Devanagari `U+0900–U+097F`), Hinglish spelling variant map (`thandaa`, `mehnga`, `galt`, `badtamizi`), and `difflib` fuzzy typo correction.
- **`reviews/rules.py`** — Negation (`not late`, `not bad`), contrast (`food was tasty but ...`), sarcasm detection (`great, 90 mins late 👏` -> `negative`), and multi-problem first-and-most priority with secondary theme extraction.
- **`reviews/hybrid.py`** — Blends multilingual rules with Word (1–2) + Char (3–5) TF-IDF Logistic Regression (plus a zero-dependency pure-Python Multinomial NB fallback), confidence scoring (`needs_human_review` below `0.55`), and optional cached LLM fallback via `reviews/llm.py`.
- **`reviews/explain.py` & `reviews/severity.py`** — Human-readable explanations (matched cues + top linear features) and 1–5 urgency scoring (`food poisoning`, `double payment`, `hair in food`).
- **`reviews/report.py` & `cli.py`** — Week-over-week trends, ops recommendations, and PNG/SVG chart generation.
- **`tools/`** — Label-noise auditor (`label_audit.py`), semi-supervised self-trainer (`self_train.py`), slice evaluator (`slice_eval.py`), and full benchmark (`evaluate.py`). See [`RESEARCH.md`](RESEARCH.md) and [`OPS_SUMMARY.md`](OPS_SUMMARY.md).

### What was hard & how I solved it

1. **Sarcasm vs. genuine praise:** Naive keyword matching failed on `"my go-to app for dinner"` (triggered `"app"`) and `"super fast delivery, hot food"` (triggered `"super fast delivery"`). I removed ambiguous standalone praise phrases from problem lexicons, added positive-negation patterns, and restricted sarcasm detection to genuine praise paired with concrete negative facts or sarcasm emojis — raising sarcasm slice accuracy to **91.1%**.
2. **Typos & Hinglish variants:** 5% word corruption (`delievry`, `wotrh`, `moxup`) and mixed spellings (`thandaa`, `bohot`) hurt exact keyword rules. Combining a Hinglish variant map + cached `difflib` fuzzy normalization with character n-gram (`3–5`) TF-IDF features handled messy text without losing speed.
3. **Noisy intern labels & borderline reviews:** Auditing 600 labelled reviews with 5-fold out-of-fold disagreement uncovered ~36 noisy/borderline rows without touching `data/reviews.csv`; cleaning them raised 5-fold CV accuracy from **90.5% / 90.8%** to **93.0% / 96.2%**.

### What I would improve with more time

- Train a dedicated clause-splitting ranker for multi-problem reviews (`"75 min late. also too expensive"`), currently the lowest-performing slice (`68.9%` theme accuracy).
- Evaluate fine-tuned multilingual transformers (`XLM-RoBERTa` / `paraphrase-multilingual-MiniLM` via `reviews/embed.py`) on a larger manually verified Hinglish + Devanagari validation set.
- Add active-learning export from the `needs_human_review` queue back into weekly retraining.

### Honest note on AI tools

I collaborated with **Antigravity (Google DeepMind) powered by Gemini** to structure the modular architecture, generate multilingual test cases, debug edge cases found during error analysis, and build the evaluation/reporting scripts. Every metric reported in [`RESEARCH.md`](RESEARCH.md), test result, and weekly report was locally executed, inspected, and verified by running `tools/evaluate.py`, `tools/run_weekly_reports.py`, and `pytest`.
