# Does H&M club membership raise spending?

An observational causal study (course project, NTU): what would **non-members** have spent
if they had joined the club? Estimated with propensity-score weighting, doubly robust
estimators and an E-value sensitivity analysis.

> Class project on a public Kaggle dataset. Prices in the data are standardized, so effects are
> in standardized spending units. This is not an official H&M analysis.

## Problem

Members spend more than non-members, but they were already different before joining
(more active, more recent, younger). The naive gap mixes the membership effect with that
selection. Question: after adjusting for pre-period behavior, how large is the remaining
effect on spending in the following year, and how robust is it to unmeasured confounding?

- **Outcome:** spending (and purchase probability) in the 12 months after `T0 = 2019-09-20`
- **Treatment:** club member status (`ACTIVE` vs `PRE-CREATE`)
- **Covariates (before `T0`):** spend, items, active days, recency, age
- **Main estimand:** **ATC**, the effect on non-members. It is the best supported by overlap:
  some members have no comparable non-members, so ATE and ATT rely on extrapolation.

## Data

Not included. Download *H&M Personalized Fashion Recommendations* from Kaggle
(check the dataset's terms of use) and put `customers.parquet` and `transactions_train.parquet`
in `data/raw/`, or point `HM_DATA_DIR` to the folder. The analysis uses a 2% random sample of customers.

## Method

1. Restrict to online-only customers (a structural positivity problem in how membership is
   recorded) and drop customers with missing age.
2. Logistic propensity score on log-transformed pre-period covariates; trim members above the
   non-members' maximum score.
3. Estimate ATE / ATT / **ATC** / ATO with Hajek weighting, plus AIPW. For ATC also use regression
   imputation, 5-NN matching and AIPW, each with linear and gradient-boosting outcome models.
4. Diagnostics: SMD (< 0.1), effective sample size, pre-trends, trimming sensitivity, subgroups.
5. Percentile bootstrap CIs, re-estimating the propensity score in every resample.
6. E-value for unmeasured confounding (continuous outcome converted to an approximate RR,
   VanderWeele & Ding 2017).

![Estimates](figures/fig_estimates_ci.png)

## Results

Spending in the 12 months after `T0`, standardized units (95% bootstrap CI):

| Estimator | Effect |
|---|---|
| Naive difference | 0.177 [0.161, 0.191] |
| ATE (IPW) | 0.135 [0.106, 0.159] |
| ATT | 0.142 [0.110, 0.169] |
| **ATC** | **0.095 [0.082, 0.108]** |
| ATO | 0.101 [0.087, 0.114] |
| ATE (AIPW) | 0.131 [0.103, 0.156] |

- Adjustment removes about half of the naive gap. The six ATC estimators agree (0.089 to 0.096).
- ATC relative lift: **+158%** on spending [115%, 209%]. Purchase probability rises by 0.209
  (baseline 25.1%).
- All covariates reach |SMD| ≤ 0.013 after ATC weighting (before: 0.29 to 0.41).
- E-value for the ATC: 1.89 (1.79 for the CI bound). An unmeasured confounder would need a
  risk-ratio association of at least 1.9 (1.8 for the CI bound) with both membership and
  spending to explain the effect away.

## Limitations

- **Membership is an end-of-period snapshot** with no sign-up date. Customers who
  became more engaged may have joined because of it (reverse causality), so the estimates are
  probably an upper bound.
- The effect is large, so unmeasured engagement is plausible. An E-value of about 1.8 is moderate.
  Agreement across estimators does not validate ignorability.
- Results are for online-only shoppers. Members with very high propensity scores have no
  comparable non-members and are trimmed (see `results/trimming.csv`).
- A single time window and a 2% sample.

Reading: a large positive association remains after adjustment. It is causal under
ignorability, and likely an upper bound.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/run_all.py            # full run, writes results/ and figures/
python scripts/run_all.py --quick    # fast smoke test (outputs go to _quick/)
```

Bootstrap sizes are in `config.py`. Environment variables: `HM_DATA_DIR`, `HM_SAMPLE_FRAC`.

```
config.py          paths, sample, covariates, bootstrap sizes
src/               data, estimators, inference, diagnostics, heterogeneity, plots
scripts/           01 build sample → 02 estimate → 03 robustness → 04 subgroups → 05 figures
results/           csv tables
figures/           png figures
```
