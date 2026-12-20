"""STEP 3: train three models on 2021-2025 IPOs, test on 2026 IPOs, compare with the simple rule."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.metrics import roc_auc_score, roc_curve, recall_score, precision_score, f1_score
import config
from common import load_dataset, split, make_models, bootstrap_auc_ci

plt.rcParams.update({"font.family": "serif", "font.size": 10})
d = load_dataset(); train, test = split(d)
F = config.BASE_FEATURES
Xtr, ytr, Xte, yte = train[F], train.listed_below_issue.values, test[F], test.listed_below_issue.values
print(f"Train: {len(train)} IPOs ({config.TRAIN_YEARS[0]}-{config.TRAIN_YEARS[1]}), losses: {ytr.sum()}")
print(f"Test : {len(test)} IPOs ({config.TEST_YEAR}), losses: {yte.sum()}")

models = make_models((ytr == 0).sum() / max(ytr.sum(), 1))
rows, preds, fitted = [], {}, {}
# the simple rule: higher subscription -> lower risk; score = -ln(total subscription)
rule_score = -test.ln_total_x.values
lo, hi = bootstrap_auc_ci(yte, rule_score)
rows.append({"model": f"Simple rule (total subscription < {config.RULE_THRESHOLD_X}x)", "auc": roc_auc_score(yte, rule_score),
             "auc_low": lo, "auc_high": hi,
             "precision": precision_score(yte, (test.total_x < config.RULE_THRESHOLD_X).astype(int)),
             "recall": recall_score(yte, (test.total_x < config.RULE_THRESHOLD_X).astype(int)),
             "f1": f1_score(yte, (test.total_x < config.RULE_THRESHOLD_X).astype(int))})
preds["Simple rule"] = rule_score
for name, m in models.items():
    m.fit(Xtr, ytr); fitted[name] = m
    p = m.predict_proba(Xte)[:, 1]; preds[name] = p
    flag = (p >= 0.5).astype(int); lo, hi = bootstrap_auc_ci(yte, p)
    rows.append({"model": name, "auc": roc_auc_score(yte, p), "auc_low": lo, "auc_high": hi,
                 "precision": precision_score(yte, flag, zero_division=0), "recall": recall_score(yte, flag),
                 "f1": f1_score(yte, flag, zero_division=0)})
res = pd.DataFrame(rows).round(3)
res.to_csv(config.TABLES / "table_model_comparison.csv", index=False)
print("\n", res.to_string(index=False))

pd.DataFrame({"company": test.company, "listing_return_pct": test.listing_return_pct,
              "listed_below_issue": yte, **{k: v for k, v in preds.items()}}).to_csv(config.TABLES / "test_predictions.csv", index=False)

# ROC curves
fig, ax = plt.subplots(figsize=(5.2, 4.2))
for k, p in preds.items():
    fpr, tpr, _ = roc_curve(yte, p); ax.plot(fpr, tpr, label=f"{k} (AUC {roc_auc_score(yte, p):.2f})")
ax.plot([0, 1], [0, 1], "k--", lw=.8); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.legend(frameon=False, fontsize=8)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(config.FIGURES / "fig4_roc_curves.png", dpi=200); plt.close()

# SHAP for the random forest (explains WHICH variables drive the risk score)
rf = fitted["Random forest"]; imp = rf[0].transform(Xte)
rf_core = rf[-1]; sv = shap.TreeExplainer(rf_core).shap_values(imp)
sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if getattr(sv, "ndim", 2) == 3 else sv)
shap_imp = pd.Series(np.abs(sv).mean(0), index=F).sort_values()
labels = {"ln_issue_size": "Issue size", "ln_issue_price": "Issue price", "ln_total_x": "Total subscription",
          "ln_qib_x": "QIB subscription", "ln_nii_x": "NII subscription", "ln_retail_x": "Retail subscription"}
fig, ax = plt.subplots(figsize=(6.2, 3))
ax.barh([labels.get(i, i) for i in shap_imp.index], shap_imp.values, color="#1f3a5f")
ax.set_xlabel("Mean |SHAP value| (random forest)")
for s in ["top", "right"]: ax.spines[s].set_visible(False)
plt.tight_layout(); plt.savefig(config.FIGURES / "fig5_shap_importance.png", dpi=200); plt.close()
shap_imp[::-1].round(4).to_csv(config.TABLES / "table_shap_importance.csv", header=["mean_abs_shap"])
print("\nSaved model table, ROC curves and SHAP chart.")
