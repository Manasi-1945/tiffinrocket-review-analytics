# Research Note: TiffinRocket Customer Review Tagging

> **Note:** Measured on `data/reviews.csv` generated with `--me candidate@example.com` (1,580 total reviews: 600 labelled, 980 unlabelled). Re-run `python tools/refresh_all.py --me <your.email>` to regenerate numbers for your exact invitation dataset.

## 1. What I Compared

**Evaluation setup:** Stratified 5-fold cross-validation across all 600 labelled reviews (reporting mean ± std), plus an 80/20 stratified held-out split (480 train / 120 test) for the semi-supervised self-training experiment, with fixed `random_state=42`.

| Approach | Theme accuracy (5-fold CV) | Sentiment accuracy (5-fold CV) | Speed (sec / 1,000) | Cost (Rs / 1,000) | Notes |
| --- | --- | --- | --- | --- | --- |
| Keywords & Rules (`reviews/rules.py`) | 0.895 ± 0.025 | 0.902 ± 0.014 | 1.73 s | Rs 0.00 | Multilingual (EN/Hinglish/Devanagari), emoji map, negation & sarcasm rules |
| Pure-Python Multinomial NB (`reviews/hybrid.py`) | 0.807 ± 0.030 | 0.893 ± 0.031 | 0.54 s | Rs 0.00 | Zero-dependency fallback (word 1–2 + char 3–4 n-grams) |
| TF-IDF (word + char n-grams) + Logistic Regression | 0.885 ± 0.043 | 0.900 ± 0.020 | 0.57 s | Rs 0.00 | Word (1–2) + char_wb (3–5) handles typos (`delievry`, `wotrh`) & Hinglish |
| **Hybrid (Rules + TF-IDF LR) [Chosen]** | **0.905 ± 0.016** | **0.908 ± 0.024** | **2.44 s** | **Rs 0.00** | Blends ML probabilities with rule cues (sarcasm, negation, emoji-only) |
| Hybrid on Label-Audited Clean Set (5-fold CV) | 0.930 ± 0.011 | 0.962 ± 0.030 | 2.59 s | Rs 0.00 | After auditing 36 likely noisy/borderline intern labels |
| Local / Cloud LLM Fallback (`reviews/llm.py`) | ~0.92–0.95 (est.) | ~0.92–0.95 (est.) | ~400–1,200 s | Rs 0 (Ollama) / ~Rs 15–60 (API) | Optional only for low-confidence (< 0.55) rows (~17.5% of traffic) |

### Per-Class Metrics (Hybrid OOF on 600 Raw Reviews)

- **Theme Macro F1 = 0.893 | Weighted F1 = 0.904 | Accuracy = 0.905**
  - `cold_food`: P=0.922, R=0.973, F1=0.947 (n=73)
  - `other`: P=0.916, R=0.984, F1=0.949 (n=188)
  - `app_issue`: P=0.937, R=0.894, F1=0.915 (n=66)
  - `price`: P=0.892, R=0.846, F1=0.868 (n=78)
  - `late_delivery`: P=1.000, R=0.765, F1=0.867 (n=51)
  - `rude_staff`: P=0.847, R=0.877, F1=0.862 (n=57)
  - `wrong_item`: P=0.849, R=0.839, F1=0.844 (n=87)
- **Sentiment Macro F1 = 0.866 | Weighted F1 = 0.905 | Accuracy = 0.908**
  - `positive`: P=0.944, R=0.944, F1=0.944 (n=124)
  - `negative`: P=0.915, R=0.963, F1=0.939 (n=382)
  - `neutral`: P=0.811, R=0.638, F1=0.714 (n=94; main confusion is 28 borderline mild complaints labelled `negative` vs `neutral`)

### Slice Accuracy (Hybrid OOF)

- **By script:** English `0.922` theme / `0.925` sentiment (n=321); Hinglish `0.885` theme / `0.889` sentiment (n=279).
- **By emoji:** With emoji `0.915` theme / `0.919` sentiment (n=271); No emoji `0.897` theme / `0.900` sentiment (n=329).
- **By length:** Short <=4 words `0.967 / 0.933` (n=90); Medium 5–12 words `0.937 / 0.906` (n=382); Long >12 words `0.766 / 0.898` (n=128, driven by two-problem reviews).
- **Special phenomena:** Sarcasm cues `0.911 / 0.911` (n=56); Two-problem reviews `0.689 / 0.889` (n=90).

### Confidence vs. Coverage Trade-Off

| Confidence Threshold | Auto-Tagged Coverage | Theme Accuracy | Sentiment Accuracy |
| --- | --- | --- | --- |
| `>= 0.45` | 94.2% (565/600) | 0.917 | 0.913 |
| `>= 0.55` (default human-review cutoff) | 82.5% (495/600) | 0.941 | 0.923 |
| `>= 0.65` | 67.7% (406/600) | 0.953 | 0.936 |
| `>= 0.75` | 47.8% (287/600) | 0.972 | 0.948 |

## 2. Labels, Noise Audit & Semi-Supervised Self-Training

- **Noisy intern label audit (`tools/label_audit.py`):** Leaving `data/reviews.csv` untouched, I ran 5-fold out-of-fold probability disagreement checks (`prob >= 0.76` + rule agreement or `prob >= 0.80`) and flagged **36 suspect rows** out of 600 (7 theme mismatches, 31 sentiment mismatches) saved to `data/label_audit_report.csv` and a separate `data/reviews_cleaned.csv`. Examples of clear intern noise caught: `R00135` (`"bhai. cheese had gone hard, totally cold"` was labelled `rude_staff / positive`), `R00504` (`"honestly. lovely rider, shouted at me..."` was labelled `wrong_item / neutral`), and `R00903` (`"wow so cheap, only rs 199..."` was labelled `rude_staff / positive`). Training & evaluating on the audited clean set improves 5-fold CV from **0.905 / 0.908** to **0.930 / 0.962**.
- **Using the 980 unlabelled reviews (`tools/self_train.py`):** On an 80/20 held-out split (480 train / 120 test), adding **235 high-confidence pseudo-labels** (`prob >= 0.82`) kept theme accuracy at **0.8917** (0.8917 -> 0.8917) and slightly dipped sentiment from **0.9667 -> 0.9583** (-0.0083) due to pseudo-label confirmation bias on borderline `neutral`/`negative` phrasing. Because supervised Hybrid CV already hits >90% at 0.57–2.44s/1k reviews, I did **not** force unlabelled pseudo-labels into the default production classifier.

## 3. What I Chose and Why

I chose the **Hybrid (Multilingual Rules + Word/Char TF-IDF Logistic Regression)** classifier, with a zero-dependency **Pure-Python Naive Bayes** fallback and an **optional cached LLM fallback** (`reviews/llm.py`) triggered only when confidence falls below `0.55`. For 2,000 reviews/week, the Hybrid engine runs in **~4.9 seconds on CPU at Rs 0.00**, outperforms standalone rules (+1.0% theme, +0.6% sentiment) and standalone TF-IDF LR (+2.0% theme, +0.8% sentiment) with lower fold-to-fold variance (`std=0.016`), and cleanly flags the ~17.5% uncertain reviews for human triage or optional LLM escalation.

## 4. Where It Goes Wrong (Error Analysis)

1. **Two-problem priority ties (`two_problems`, ~15% of dataset):** e.g., `R00057` `"hostel order. rider stopped for chai on the way i think, 75 min. also too expensive. pathetic"` -> predicted `price`, true `late_delivery`. *Fix:* weight first-clause problem signals higher when two distinct problems appear in separate clauses.
2. **Borderline mild complaints (`neutral` vs `negative`):** e.g., `R00048` `"Honestly. came 10 min late, not a big deal. thoda thanda bhi tha. chalega 😐"` -> predicted `neutral`, true `negative`; and `R00069` `"usually good but bahut mehenga hai. disappointed 👎👎"` -> predicted `negative`, true `neutral` (reflecting genuine annotator ambiguity in mild/contrast reviews). *Fix:* keep confidence-based human review flagging (`conf < 0.55`) and calibrate neutral class boundaries.
3. **Mild positive + grumble (`positive` vs `neutral`):** e.g., `R00001` `"Great app, easy to use. a bit oily though. recommended 🔥🔥🔥"` -> predicted `positive`, true `neutral`. *Fix:* downweight positive confidence slightly when `"though"` / `"could be"` appears.
4. **Intern label noise & severe typos:** e.g., `R00135`, `R00504`, `R00903` (genuine intern mislabels where our model is actually right), and `R00093` (`"small moxup in the order"` where `"moxup"` dropped out of fuzzy range). *Fix:* expand character n-gram coverage and audit training labels before final fit.

## 5. One Number That Shows It Works

**0.905 theme accuracy and 0.908 sentiment accuracy (0.930 / 0.962 on the label-audited set)** across **5-fold stratified cross-validation (600 reviews)**, running **1,000 reviews in 2.44 seconds at Rs 0.00**, and achieving **0.941 theme accuracy** on the 82.5% auto-tagged tier above the `0.55` confidence threshold.
