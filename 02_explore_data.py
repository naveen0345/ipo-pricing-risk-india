"""STEP 2: describe the data -> tables and charts for the 'Data Summary' chapter."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config
from common import load_dataset

plt.rcParams.update({"font.family": "serif", "font.size": 10})
BLUE, RED = "#1f3a5f", "#b23a48"
d = load_dataset(); d = d[d.year >= 2021]

# Table: IPOs and loss rate per year
t1 = d.groupby("year").agg(ipos=("company", "size"), below_issue=("listed_below_issue", "sum"),
                           loss_rate_pct=("listed_below_issue", lambda s: round(s.mean() * 100, 1)),
                           median_return_pct=("listing_return_pct", lambda s: round(s.median(), 1)))
t1.to_csv(config.TABLES / "table_year_summary.csv")

# Table: loss rate by total-subscription band
d["total_band"] = pd.cut(d.total_x, [0, 3, 10, 50, 1e6], labels=["<3x", "3-10x", "10-50x", ">50x"])
t2 = d.groupby("total_band", observed=True).agg(ipos=("company", "size"), below_issue=("listed_below_issue", "sum"),
                                                 loss_rate_pct=("listed_below_issue", lambda s: round(s.mean() * 100, 1)),
                                                 median_return_pct=("listing_return_pct", lambda s: round(s.median(), 1)))
t2.to_csv(config.TABLES / "table_subscription_band.csv")

d["nii_band"] = pd.cut(d.nii_x, [0, 1, 3, 10, 1e6], labels=["<1x", "1-3x", "3-10x", ">10x"])
t3 = d.groupby("nii_band", observed=True).agg(ipos=("company", "size"), below_issue=("listed_below_issue", "sum"),
                                               loss_rate_pct=("listed_below_issue", lambda s: round(s.mean() * 100, 1)))
t3.to_csv(config.TABLES / "table_nii_band.csv")
d[["issue_size", "issue_price", "total_x", "qib_x", "nii_x", "retail_x", "listing_return_pct"]].describe().round(2)\
    .to_csv(config.TABLES / "table_descriptive_stats.csv")
print(t1, "\n", t2, "\n", t3, sep="\n")

# Figure 1: loss rate by year
fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.bar(t1.index.astype(str), t1.loss_rate_pct, color=BLUE)
for i, (r, n) in enumerate(zip(t1.loss_rate_pct, t1.ipos)):
    ax.text(i, r + 0.8, f"n={n}", ha="center", fontsize=8)
ax.set_ylabel("IPOs listed below issue price (%)"); ax.set_xlabel("Listing year")
for s in ["top", "right"]: ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(config.FIGURES / "fig1_loss_rate_by_year.png", dpi=200); plt.close()

# Figure 2: loss rate by subscription band
fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.2))
for a, t, ttl in [(axs[0], t2, "By total subscription"), (axs[1], t3, "By non-institutional (NII)")]:
    a.bar(t.index.astype(str), t.loss_rate_pct, color=[RED if v > 40 else BLUE for v in t.loss_rate_pct])
    for i, (v, n) in enumerate(zip(t.loss_rate_pct, t.ipos)): a.text(i, v + 1, f"n={n}", ha="center", fontsize=8)
    a.set_title(ttl, fontsize=10)
    for s in ["top", "right"]: a.spines[s].set_visible(False)
axs[0].set_ylabel("IPOs listed below issue (%)")
plt.tight_layout(); plt.savefig(config.FIGURES / "fig2_loss_rate_by_subscription.png", dpi=200); plt.close()

# Figure 3: scatter
fig, ax = plt.subplots(figsize=(6.4, 3.6))
neg = d.listing_return_pct < 0
ax.scatter(d.total_x[~neg], d.listing_return_pct[~neg], s=14, color=BLUE, label="At or above issue price")
ax.scatter(d.total_x[neg], d.listing_return_pct[neg], s=14, color=RED, label="Below issue price")
p = d[d.company.str.contains("One97|Paytm", case=False, na=False)]
if len(p):
    ax.scatter(p.total_x, p.listing_return_pct, marker="*", s=200, color="#e0a100", edgecolor="k", zorder=5, label="Paytm")
ax.axvline(config.RULE_THRESHOLD_X, color="grey", ls="--", lw=1)
ax.set_xscale("log"); ax.axhline(0, color="k", lw=.8)
ax.set_xlabel("Total subscription (times, log scale)"); ax.set_ylabel("Listing return vs issue price (%)")
ax.legend(frameon=False, fontsize=8)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(config.FIGURES / "fig3_subscription_vs_return.png", dpi=200); plt.close()
print("\nSaved tables to outputs/tables and figures to outputs/figures")
