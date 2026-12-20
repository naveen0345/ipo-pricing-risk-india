"""STEP 5: 'what if' replay on 2026 IPOs. Equal money in each IPO we apply to, sell at the listing price."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config
from common import load_dataset, split, make_models

d = load_dataset(); train, test = split(d); F = config.BASE_FEATURES
y = train.listed_below_issue.values
ret = test.listing_return_pct.values

def summarise(name, skip):
    keep = ~skip
    return {"approach": name, "ipos_applied": int(keep.sum()), "loss_rate_pct": round(float((ret[keep] < 0).mean() * 100), 1),
            "avg_listing_return_pct": round(float(ret[keep].mean()), 1),
            "losers_avoided": int((skip & (ret < 0)).sum()), "gainers_missed": int((skip & (ret >= 0)).sum())}

rows = [summarise("Traditional: apply to every IPO", np.zeros(len(test), bool)),
        summarise(f"Rule of thumb: skip if total subscription < {config.RULE_THRESHOLD_X}x", (test.total_x < config.RULE_THRESHOLD_X).values)]
for name, m in make_models((y == 0).sum() / max(y.sum(), 1)).items():
    m.fit(train[F], y); p = m.predict_proba(test[F])[:, 1]
    rows.append(summarise(f"AI-supported: {name}", p >= 0.5))
res = pd.DataFrame(rows); res.to_csv(config.TABLES / "table_simulation.csv", index=False)
print(res.to_string(index=False))

fig, axs = plt.subplots(1, 2, figsize=(7, 3.3)); short = ["All", "Rule", "Logistic", "Forest", "XGBoost"]
for a, col, ttl in [(axs[0], "loss_rate_pct", "Loss rate of IPOs applied to (%)"), (axs[1], "avg_listing_return_pct", "Average listing return (%)")]:
    a.bar(short, res[col], color=["#8a8a8a", "#8a8a8a"] + ["#1f3a5f"] * 3); a.set_title(ttl, fontsize=9.5)
    for i, v in enumerate(res[col]): a.text(i, v + .3, f"{v}", ha="center", fontsize=8)
    for s in ["top", "right"]: a.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(config.FIGURES / "fig6_simulation.png", dpi=200); plt.close()
print("\nNote: this ignores allotment lottery, brokerage and tax. It is a replay, not a forecast.")
