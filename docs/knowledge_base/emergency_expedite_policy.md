# Single-Source & Stockout Escalation Policy
- SKUs with only one supplier (is_single_source = true) carry elevated supply risk.
- If days_of_cover drops below avg_lead_days for a single-source SKU, mark severity HIGH and escalate for manager review.