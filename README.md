# Customer RFM Segmentation & Churn Risk

Which customers drive revenue, which are drifting away, and can we spot churn
before it happens? Built on the UCI Online Retail dataset (a UK gift retailer,
Dec 2010 - Dec 2011).

![Dashboard](reports/figures/dashboard.png)

## Results
- 397,884 clean transactions (from 541,909 raw rows), 4,338 customers,
  GBP 8.91M gross revenue (cancellations/returns excluded, see Limitations).
- RFM segments: 1,121 Champions, 614 Loyal, 376 At risk, 1,074 Lost/hibernating.
- Churn model (features Dec 2010-Aug 2011, predicting no purchase in
  Sep-Nov 2011, churn rate 43.6% of 3,317 modelled customers):
  Logistic Regression ROC-AUC **0.738**, accuracy 0.676;
  Random Forest ROC-AUC 0.720, accuracy 0.669. The simpler model wins - recency carries most
  of the signal, which is itself a useful business finding.

## Approach
1. Clean: drop missing CustomerID, cancellations, non-positive quantity/price.
2. RFM: recency/frequency/monetary quintile scores, rule-based segments.
3. Churn: time-based split to avoid leakage; two models compared honestly.
4. Power BI-ready tables in `data/processed/` (customers_rfm.csv,
   segment_summary.csv, monthly_sales.csv) - import and build visuals directly.

## Run
```bash
pip install -r requirements.txt
python src/main.py
python -m pytest tests/ -q
```
Data downloads automatically from UCI on first run.

## Limitations
One retailer, one year, mostly UK wholesale customers; churn is a proxy
(no purchase in 3 months), not a subscription cancellation. Revenue is
gross: cancellations and non-positive quantity/price rows are dropped
rather than netted, so totals overstate net revenue. RFM quintiles use
rank-based scoring, so customers tied on frequency can land in adjacent
score bands.
