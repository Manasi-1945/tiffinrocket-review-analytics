# TiffinRocket Operations Manager Summary

**Prepared for:** Operations Manager, TiffinRocket  
**Period Covered:** 4 Weeks (`2026-09-14` to `2026-10-11`, 1,580 reviews; 395 reviews/week)  
**System Cost & Latency:** Rs 0.00/week (runs locally in < 5 seconds for 2,000 reviews)

---

## Executive Snapshot: What Is Breaking & How It Evolved

Across the four-week window, **~59% of all reviews (228–235/week)** express a negative operational complaint across the six core problem areas. Rather than one static issue, **customer pain shifts sharply week-over-week**, requiring dynamic triage:

| Week | #1 Top Problem (Count) | #2 Problem (Count) | #3 Problem (Count) | Fastest Rising Spike |
| --- | --- | --- | --- | --- |
| **W1** (`2026-09-14`) | `cold_food` (59) | `wrong_item` (44) | `price` (40) | Baseline week |
| **W2** (`2026-09-21`) | `wrong_item` (64) | `cold_food` (46) | `late_delivery` (38) | `wrong_item` (+20), `late_delivery` (+11) |
| **W3** (`2026-09-28`) | `app_issue` (69) | `wrong_item` (50) | `price` (38) | **`app_issue` (+41 spike!)** |
| **W4** (`2026-10-05`) | `price` (58) | `rude_staff` (55) | `wrong_item` (46) | **`rude_staff` (+27), `price` (+20)** |

![Weekly Negative Customer Complaints](reports/weekly_problems.png)

---

## Priority Action Plan (Current Week — W4)

1. **Fix Checkout & Pricing Transparency First (`price` — 58 complaints, +20 WoW)**
   - **Customer voice:** *"Delivery charge is more than the food. uninstalling"*
   - **Action:** Cap surge fees on short-distance (< 3 km) orders, show itemized fee breakdowns before checkout, and surface available combo/coupon discounts prominently.
   - **Expected impact:** Addresses #1 churn driver (`"uninstalling"`) and reduces checkout abandonment.

2. **Urgent Rider & Support Coaching (`rude_staff` — 55 complaints, +27 WoW)**
   - **Customer voice:** *"staff ka attitude bahut kharab hai... 1 star"* / *"rider shouted at me"*
   - **Action:** Flag delivery partners and support tickets linked to Severity 4–5 escalations (`"shouted"`, `"hung up"`, `"threw bag"`) for immediate QA coaching and customer apology credits.
   - **Expected impact:** Cuts repeat 1-star escalations and protects brand trust.

3. **Standardize Kitchen Handoff Checklist (`wrong_item` — 46 complaints, consistently Top 3 every week)**
   - **Customer voice:** *"Item missing"*, *"masala dosa missing from my order"*
   - **Action:** Enforce a 2-step bag-item verification scan (mains + accompaniments like raita/chutney/dips) before rider dispatch.
   - **Expected impact:** `wrong_item` is the only issue in the Top 3 all four weeks (204 total complaints); fixing handoffs yields the highest sustained complaint drop.

4. **Monitor Food Safety & Double-Payment Alerts (`Severity = 5` Queue)**
   - Reviews mentioning `"double payment"`, `"food poisoning"`, `"hair in my food"`, or `"undercooked"` are automatically scored **Severity 5 (Critical)** with PII masked and routed for same-day refund/support outreach.

---

## Governance & Human-in-the-Loop Quality Control

- **82.5% Auto-Processed (94.1% accuracy):** Reviews with confidence >= 0.55 are tagged automatically.
- **~14–15% Weekly Human Review Queue:** Borderline/mixed reviews (e.g., `"a little late but ok"`) are flagged with `needs_human_review=True` and matched keyword/emoji explanations so ops analysts only inspect genuinely ambiguous feedback.
