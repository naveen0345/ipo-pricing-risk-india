"""STEP 4: would the model have flagged Paytm? Train ONLY on IPOs listed before Paytm, then score Paytm."""
import numpy as np
import pandas as pd
import config
from common import load_dataset, make_models

d = load_dataset(); F = config.BASE_FEATURES
p = d[d.company.str.contains("One97|Paytm", case=False, na=False)]
if p.empty:
    raise SystemExit("Paytm (One97 Communications) not found in the dataset. Check the company name in data/processed/ipo_dataset.csv")
paytm = p.iloc[0]; cutoff = paytm.listing_date
past = d[(d.listing_date < cutoff) & (d.year >= 2010)].copy()
print(f"Training only on {len(past)} IPOs listed before {cutoff.date()} (Paytm's listing date)")
if len(past) < 150:
    print(f"WARNING: only {len(past)} earlier IPOs -> back-test is unreliable. Add the Kaggle file (data/kaggle) "
          "so that 2010-2020 IPOs are included, then run 01_prepare_data.py again.")
y = past.listed_below_issue.values
models = make_models((y == 0).sum() / max(y.sum(), 1))
same_year = past[past.year == paytm.year]
rows = []
for name, m in models.items():
    m.fit(past[F], y)
    prob = m.predict_proba(paytm[F].to_frame().T.astype(float))[0, 1]
    peers = m.predict_proba(same_year[F])[:, 1]
    rows.append({"model": name, "paytm_probability_of_loss": round(prob, 3),
                 "riskier_than_pct_of_same_year_ipos": round((peers < prob).mean() * 100, 1)})
out = pd.DataFrame(rows); out.to_csv(config.TABLES / "table_paytm_backtest.csv", index=False)
print(out.to_string(index=False))
print("\nPaytm's demand: total %.2fx, QIB %.2fx, NII %.2fx, retail %.2fx" % (paytm.total_x, paytm.qib_x, paytm.nii_x, paytm.retail_x))
