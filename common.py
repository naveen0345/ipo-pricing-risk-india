import re
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier
import config


def company_key(name):
    s = str(name).lower()
    s = re.sub(r"\b(ltd|limited|india|pvt|private|the|and)\b", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


def load_dataset():
    if not config.PROCESSED.exists():
        raise SystemExit("Dataset not found. Run 01_prepare_data.py first.")
    d = pd.read_csv(config.PROCESSED, parse_dates=["listing_date"])
    return d


def split(d):
    a, b = config.TRAIN_YEARS
    train = d[(d.year >= a) & (d.year <= b)].copy()
    test = d[d.year == config.TEST_YEAR].copy()
    return train.reset_index(drop=True), test.reset_index(drop=True)


def make_models(pos_weight=1.0):
    """Three models, same ones as in the interim report."""
    return {
        "Logistic regression": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000)),
        "Random forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=400, min_samples_leaf=3, class_weight="balanced",
                                   random_state=config.RANDOM_STATE)),
        "XGBoost": make_pipeline(
            SimpleImputer(strategy="median"),
            XGBClassifier(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, scale_pos_weight=pos_weight,
                          random_state=config.RANDOM_STATE, verbosity=0)),
    }


def bootstrap_auc_ci(y, p, n=2000, seed=1):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    y = np.asarray(y); p = np.asarray(p); out = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            out.append(roc_auc_score(y[i], p[i]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))
