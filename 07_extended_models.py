"""STEP 7 (final-stage, tests H2): do valuation + text features improve on demand-only models?
Needs: data/valuation.csv (you fill it) and/or data/processed/text_scores.csv (from step 6).
Only IPOs that have the extra data are used, so check the counts printed below."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import config
from common import load_dataset, make_models, company_key, bootstrap_auc_ci

d = load_dataset(); d = d[d.year >= 2021].copy()
extra = []
if config.VALUATION_FILE.exists():
    v = pd.read_csv(config.VALUATION_FILE)
    v["company_key"] = v.company.map(company_key)
    for c in ["price_to_sales", "loss_making", "ofs_share_pct"]:
        v[c] = pd.to_numeric(v[c], errors="coerce")
    v["ln_price_to_sales"] = np.log(v.price_to_sales.clip(lower=0.01))
    d = d.merge(v[["company_key", "ln_price_to_sales", "loss_making", "ofs_share_pct"]].drop_duplicates("company_key"),
                on="company_key", how="left")
    extra += ["ln_price_to_sales", "loss_making", "ofs_share_pct"]
if config.TEXT_SCORES_FILE.exists():
    t = pd.read_csv(config.TEXT_SCORES_FILE).drop_duplicates("company_key")
    cols = [c for c in t.columns if c.endswith("_per_1000")]
    d = d.merge(t[["company_key"] + cols], on="company_key", how="left"); extra += cols
if not extra:
    raise SystemExit("No extra features found. Fill data/valuation.csv and/or run step 6 first.")
have = d.dropna(subset=extra, how="all")
have = have.dropna(subset=extra, thresh=max(1, len(extra) // 2)).reset_index(drop=True)
extra = [c for c in extra if have[c].notna().sum() >= 20]   # drop columns that are almost empty
print(f"{len(have)} IPOs have extra features. Extra columns: {extra}")
if len(have) < 40:
    print("WARNING: fewer than 40 IPOs -> results will be very uncertain. Fill in more rows if you can.")
a, b = config.TRAIN_YEARS
train, test = have[(have.year >= a) & (have.year <= b)], have[have.year == config.TEST_YEAR]
if len(test) < 10 or test.listed_below_issue.nunique() < 2:   # too few 2026 rows: use cross-validation instead
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    print("Too few 2026 rows with extra features -> using 5-fold cross-validation on all rows instead.")
    res = []
    y = have.listed_below_issue.values
    for label, feats in [("Demand only", config.BASE_FEATURES), ("Demand + valuation/text", config.BASE_FEATURES + extra)]:
        for name, m in make_models((y == 0).sum() / max(y.sum(), 1)).items():
            p = cross_val_predict(m, have[feats], y, cv=StratifiedKFold(5, shuffle=True, random_state=1), method="predict_proba")[:, 1]
            lo, hi = bootstrap_auc_ci(y, p); res.append({"features": label, "model": name, "auc": round(roc_auc_score(y, p), 3), "auc_low": round(lo, 3), "auc_high": round(hi, 3)})
else:
    res = []; ytr, yte = train.listed_below_issue.values, test.listed_below_issue.values
    for label, feats in [("Demand only", config.BASE_FEATURES), ("Demand + valuation/text", config.BASE_FEATURES + extra)]:
        for name, m in make_models((ytr == 0).sum() / max(ytr.sum(), 1)).items():
            m.fit(train[feats], ytr); p = m.predict_proba(test[feats])[:, 1]
            lo, hi = bootstrap_auc_ci(yte, p); res.append({"features": label, "model": name, "auc": round(roc_auc_score(yte, p), 3), "auc_low": round(lo, 3), "auc_high": round(hi, 3)})
out = pd.DataFrame(res); out.to_csv(config.TABLES / "table_H2_extended_models.csv", index=False)
print(out.to_string(index=False))
print("\nH2 is supported only if 'Demand + valuation/text' is clearly higher than 'Demand only'. If not, say so honestly.")
