"""IPO Pricing-Risk web app (custom front end + small Python server).
Run:   python server.py      then open http://localhost:8000
Uses the same data, config and models as scripts 01-07. No extra installs (only what the project already uses)."""
import json
import math
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve, precision_score, recall_score, f1_score
import config
from common import load_dataset, split, make_models, bootstrap_auc_ci, company_key

ROOT = Path(__file__).parent
WEB = ROOT / "webapp"
F = config.BASE_FEATURES
NAMES = {"ln_issue_size": "Issue size", "ln_issue_price": "Issue price", "ln_total_x": "Total subscription",
         "ln_qib_x": "QIB subscription", "ln_nii_x": "NII subscription", "ln_retail_x": "Retail subscription"}
MODEL_NAMES = ["Logistic regression", "Random forest", "XGBoost"]

# ------------------------------------------------------------------ load and fit once
print("Loading data and training models (about 20 seconds)...")
d = load_dataset()
train, test = split(d)
dd = d[d.year >= 2021].copy()
ytr = train.listed_below_issue.values
models = make_models((ytr == 0).sum() / max(ytr.sum(), 1))
for m in models.values():
    m.fit(train[F], ytr)
yt = test.listed_below_issue.values
ret = test.listing_return_pct.values
probs = {n: m.predict_proba(test[F])[:, 1] for n, m in models.items()}
rule_score = -np.log(test.total_x.fillna(test.total_x.median()))
MED = d[["issue_price", "issue_size", "total_x", "qib_x", "nii_x", "retail_x"]].median().to_dict()


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if (math.isnan(o) or math.isinf(o)) else round(float(o), 4)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o.date())
    return o


def recs(df, cols):
    return clean(df[cols].to_dict("records"))


def band(x):
    return "<3x" if x < 3 else "3-10x" if x < 10 else "10-50x" if x < 50 else ">50x"


def band_table(col, bins, labels):
    t = dd.assign(b=pd.cut(dd[col], bins, labels=labels)).groupby("b", observed=True).listed_below_issue.agg(n="size", r="mean").reset_index()
    return [{"band": str(r.b), "n": int(r.n), "rate": round(float(r.r) * 100, 1)} for r in t.itertuples()]


# ------------------------------------------------------------------ cached summaries
def model_table():
    rows = []
    for n in MODEL_NAMES + ["Simple rule"]:
        s = rule_score if n == "Simple rule" else probs[n]
        lo, hi = bootstrap_auc_ci(yt, s, n=1000)
        pred = (test.total_x < config.RULE_THRESHOLD_X).astype(int) if n == "Simple rule" else (probs[n] >= .5).astype(int)
        rows.append({"model": n if n != "Simple rule" else f"Simple rule (total < {config.RULE_THRESHOLD_X}x)",
                     "auc": roc_auc_score(yt, s), "lo": lo, "hi": hi,
                     "precision": precision_score(yt, pred, zero_division=0), "recall": recall_score(yt, pred), "f1": f1_score(yt, pred)})
    return rows


MODEL_TABLE = model_table()
ROC = {}
for n in MODEL_NAMES + ["Simple rule"]:
    s = rule_score if n == "Simple rule" else probs[n]
    f_, t_, _ = roc_curve(yt, s)
    ROC[n] = {"fpr": f_.tolist(), "tpr": t_.tolist()}
IMPORT = {"forest": dict(zip([NAMES[f] for f in F], models["Random forest"][-1].feature_importances_.tolist())),
          "logistic": dict(zip([NAMES[f] for f in F], np.abs(models["Logistic regression"][-1].coef_[0]).tolist()))}


def backtest():
    p = d[d.company.str.contains("One97|Paytm", case=False, na=False)]
    if p.empty:
        return None
    cutoff = p.iloc[0].listing_date
    past = d[(d.listing_date < cutoff) & (d.year >= 2010)].copy()
    y = past.listed_below_issue.values
    ms = make_models((y == 0).sum() / max(y.sum(), 1))
    for m in ms.values():
        m.fit(past[F], y)
    same = past[past.year == p.iloc[0].year]
    keys = {"Paytm": "One97", "Zomato": "Eternal|Zomato", "Nykaa": "FSN E-Commerce|Nykaa|FSN E Commerce", "PB Fintech": "PB Fintech"}
    out = []
    for label, pat in keys.items():
        r = d[d.company.str.contains(pat, case=False, na=False, regex=True) & (d.year == 2021)]
        if r.empty:
            continue
        r = r.iloc[0]
        row = {"company": label, "actual": r.listing_return_pct, "issue_size": r.issue_size, "issue_price": r.issue_price,
               "total": r.total_x, "qib": r.qib_x, "nii": r.nii_x, "retail": r.retail_x, "probs": {}, "rank": {}}
        for n, m in ms.items():
            pr = float(m.predict_proba(r[F].to_frame().T.astype(float))[0, 1])
            row["probs"][n] = pr
            if label == "Paytm":
                row["rank"][n] = float((m.predict_proba(same[F])[:, 1] < pr).mean() * 100)
        out.append(row)
    return {"n_past": len(past), "cutoff": str(cutoff.date()), "rows": out}


BACKTEST = backtest()


def read_opt(path):
    return pd.read_csv(path) if Path(path).exists() else None


VAL = read_opt(config.VALUATION_FILE)
TXT = read_opt(config.TEXT_SCORES_FILE)


def h2_block():
    if VAL is None or TXT is None:
        return None
    m = VAL.assign(company_key=VAL.company.map(company_key)).merge(TXT.drop(columns=["file"], errors="ignore"), on="company_key", how="inner")
    dk = d.assign(company_key=d.company.map(company_key))[["company_key", "listing_return_pct", "listed_below_issue", "total_x", "year"]]
    m = m.merge(dk, on="company_key", how="left").drop_duplicates("company_key")
    cols = ["company", "year", "price_to_sales", "loss_making", "ofs_share_pct", "negative_per_1000", "uncertainty_per_1000",
            "going_loss_per_1000", "regulatory_per_1000", "total_x", "listing_return_pct", "listed_below_issue"]
    return recs(m, cols)


H2 = h2_block()


def paytm_val():
    if VAL is None:
        return []
    v = VAL.assign(k=VAL.company.map(company_key))
    v = v[v.k.str.contains("one97|eternal|fsn|pb fintech")]
    return recs(v, ["company", "price_to_sales", "loss_making", "ofs_share_pct"])


# ------------------------------------------------------------------ scoring
def score_frame(rows):
    """rows: list of dicts with price,size,total,qib,nii,retail (None allowed). Returns probabilities per row."""
    X = pd.DataFrame([{
        "ln_issue_size": np.log(r["size"]) if r.get("size") and r["size"] > 0 else np.nan,
        "ln_issue_price": np.log(r["price"]) if r.get("price") and r["price"] > 0 else np.nan,
        "ln_total_x": np.log(r["total"]) if r.get("total") and r["total"] > 0 else np.nan,
        "ln_qib_x": np.log(r["qib"]) if r.get("qib") and r["qib"] > 0 else np.nan,
        "ln_nii_x": np.log(r["nii"]) if r.get("nii") and r["nii"] > 0 else np.nan,
        "ln_retail_x": np.log(r["retail"]) if r.get("retail") and r["retail"] > 0 else np.nan} for r in rows])[F]
    return X, {n: m.predict_proba(X)[:, 1] for n, m in models.items()}


def level(p):
    return "HIGH" if p >= .75 else "MEDIUM" if p >= .5 else "LOWER"


def score_one(r):
    X, P = score_frame([r])
    pr = {n: float(P[n][0]) for n in MODEL_NAMES}
    avg = float(np.mean(list(pr.values())))
    lr = models["Logistic regression"]
    contrib = lr[-1].coef_[0] * lr[1].transform(lr[0].transform(X[F]))[0]
    tot, qib, nii, size = r["total"], r["qib"], r["nii"], r["size"]
    flags = []
    for lab, on, mask, hint in [
            ("Total subscription under 3x", tot < 3, dd.total_x < 3, "Overall demand was weak."),
            ("NII / HNI subscription under 1x", nii < 1, dd.nii_x < 1, "Wealthy individual investors stayed away."),
            ("QIB subscription under 3x", qib < 3, dd.qib_x < 3, "Big institutions showed little interest."),
            ("Very large issue (₹10,000 crore or more)", size >= 10000, dd.issue_size >= 10000, "Large issues need a lot of demand to clear.")]:
        sub = dd[mask.fillna(False)]
        flags.append({"label": lab, "on": bool(on), "rate": round(float(sub.listed_below_issue.mean()) * 100, 1), "n": int(len(sub)), "hint": hint})
    sub = dd[dd.total_x.map(lambda v: band(v) if pd.notna(v) else None) == band(tot)]
    dist = ((np.log(dd[["total_x", "qib_x", "nii_x"]].replace(0, np.nan)) - np.log([tot, qib, nii])) ** 2).sum(axis=1)
    near = dd.assign(distance=dist).dropna(subset=["distance"])
    near = near[near.distance > 1e-9].nsmallest(5, "distance")
    # plain-language explanation
    lines = [f"Total subscription of {tot:g}x puts this IPO in the {band(tot)} band, where {sub.listed_below_issue.mean():.0%} of the {len(sub)} IPOs since 2021 listed below their issue price."]
    if nii < 1:
        s2 = dd[dd.nii_x < 1]
        lines.append(f"Non-institutional (HNI) demand of {nii:g}x is under 1x. {s2.listed_below_issue.mean():.0%} of such IPOs listed below issue price.")
    elif nii > 10:
        lines.append(f"Strong HNI demand ({nii:g}x) is a good sign: only {dd[dd.nii_x > 10].listed_below_issue.mean():.0%} of IPOs with HNI demand above 10x listed below issue price.")
    if qib < 3:
        lines.append(f"Institutional (QIB) demand is only {qib:g}x, a warning sign.")
    elif qib > 30:
        lines.append(f"Institutions bid heavily ({qib:g}x QIB), which usually supports the listing price.")
    lines.append(f"The three models give {min(pr.values()):.0%} to {max(pr.values()):.0%} (average {avg:.0%}). These are risk scores for ranking IPOs, not exact probabilities.")
    lines.append("The simple rule (skip if total subscription is under 5x) says " + ("SKIP." if tot < config.RULE_THRESHOLD_X else "the IPO passes."))
    return {"probs": pr, "avg": avg, "level": level(avg), "rule_skip": bool(tot < config.RULE_THRESHOLD_X),
            "contrib": [{"name": NAMES[f], "value": float(v)} for f, v in zip(F, contrib)], "flags": flags,
            "band": band(tot), "band_rate": round(float(sub.listed_below_issue.mean()) * 100, 1), "band_n": int(len(sub)),
            "similar": recs(near.rename(columns={"listing_return_pct": "ret"}), ["company", "year", "total_x", "qib_x", "nii_x", "ret"]),
            "explain": lines}


def api(path, body):
    if path == "/api/overview":
        ms = {n: roc_auc_score(yt, p) for n, p in probs.items()}
        yr = dd.groupby("year").agg(n=("company", "size"), below=("listed_below_issue", "sum"), rate=("listed_below_issue", "mean"),
                                    avg=("listing_return_pct", "mean"), med=("total_x", "median")).reset_index()
        yr["rate"] = yr.rate * 100
        return {"n_total": len(train) + len(test), "n_train": len(train), "n_test": len(test), "test_losses": int(yt.sum()), "test_rate": float(yt.mean()) * 100,
                "loss_lo": float(dd[dd.total_x < 3].listed_below_issue.mean()) * 100, "loss_hi": float(dd[dd.total_x > 50].listed_below_issue.mean()) * 100,
                "auc": ms, "auc_rule": roc_auc_score(yt, rule_score),
                "years": recs(yr, ["year", "n", "below", "rate", "avg", "med"]),
                "bands_total": band_table("total_x", [0, 3, 10, 50, 1e9], ["<3x", "3-10x", "10-50x", ">50x"]),
                "bands_nii": band_table("nii_x", [0, 1, 3, 10, 1e9], ["<1x", "1-3x", "3-10x", ">10x"]),
                "bands_qib": band_table("qib_x", [0, 3, 10, 50, 1e9], ["<3x", "3-10x", "10-50x", ">50x"]),
                "rule": config.RULE_THRESHOLD_X, "year_span": [int(d.year.min()), int(d.year.max())]}
    if path == "/api/scatter":
        s = dd.dropna(subset=["total_x", "listing_return_pct"])
        return {"points": [{"c": r.company, "x": r.total_x, "y": r.listing_return_pct, "l": int(r.listed_below_issue), "p": bool("One97" in r.company)} for r in s.itertuples()]}
    if path == "/api/ipos":
        s = d.dropna(subset=["total_x"]).sort_values("company")
        out = []
        for r in s.itertuples():
            out.append({"c": r.company, "year": int(r.year), "price": r.issue_price, "size": r.issue_size, "total": r.total_x,
                        "qib": r.qib_x if pd.notna(r.qib_x) else MED["qib_x"], "nii": r.nii_x if pd.notna(r.nii_x) else MED["nii_x"],
                        "retail": r.retail_x if pd.notna(r.retail_x) else MED["retail_x"], "ret": r.listing_return_pct, "below": int(r.listed_below_issue)})
        return clean(out)
    if path == "/api/score":
        return clean(score_one(body))
    if path == "/api/batch":
        rows = body["rows"]
        X, P = score_frame(rows)
        out = []
        for i, r in enumerate(rows):
            pr = {n: float(P[n][i]) for n in MODEL_NAMES}
            avg = float(np.mean(list(pr.values())))
            out.append({"company": r.get("company") or f"IPO {i+1}", "total": r.get("total"), "nii": r.get("nii"), "qib": r.get("qib"),
                        "lr": pr["Logistic regression"], "rf": pr["Random forest"], "xgb": pr["XGBoost"], "avg": avg, "level": level(avg),
                        "rule": "SKIP" if (r.get("total") and r["total"] < config.RULE_THRESHOLD_X) else "pass"})
        return clean(out)
    if path == "/api/models":
        t = test[["company", "listing_date", "issue_price", "total_x", "listing_return_pct", "listed_below_issue"]].copy()
        t["lr"], t["rf"], t["xgb"] = probs["Logistic regression"], probs["Random forest"], probs["XGBoost"]
        return {"table": clean(MODEL_TABLE), "roc": ROC, "importance": clean(IMPORT), "n_test": len(test), "n_loss": int(yt.sum()),
                "n_train": len(train), "test": recs(t.sort_values("lr", ascending=False), ["company", "listing_date", "issue_price", "total_x", "listing_return_pct", "listed_below_issue", "lr", "rf", "xgb"])}
    if path == "/api/paytm":
        return {"backtest": clean(BACKTEST), "valuation": paytm_val()}
    if path == "/api/sim":
        return {"rows": [{"c": c, "ret": float(r), "total": float(t) if pd.notna(t) else None, "lr": float(a), "rf": float(b), "xgb": float(x)}
                         for c, r, t, a, b, x in zip(test.company, ret, test.total_x, probs["Logistic regression"], probs["Random forest"], probs["XGBoost"])],
                "rule": config.RULE_THRESHOLD_X, "n_loss": int(yt.sum())}
    if path == "/api/h2":
        return {"rows": H2}
    return None


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        p = self.path.split("?")[0]
        if p in ("/", "/index.html"):
            return self.send(200, (WEB / "index.html").read_bytes(), "text/html")
        if p == "/favicon.ico":
            return self.send(204, b"", "image/x-icon")
        if p == "/static/chart.umd.js":
            return self.send(200, (WEB / "chart.umd.js").read_bytes(), "application/javascript")
        if p.startswith("/api/"):
            try:
                r = api(p, None)
            except Exception as e:  # show the error in the browser instead of crashing
                return self.send(500, json.dumps({"error": str(e)}))
            return self.send(200 if r is not None else 404, json.dumps(clean(r)))
        self.send(404, "not found", "text/plain")

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
            r = api(self.path, body)
        except Exception as e:
            return self.send(500, json.dumps({"error": str(e)}))
        self.send(200 if r is not None else 404, json.dumps(clean(r)))


if __name__ == "__main__":
    import os
    cloud = "PORT" in os.environ                      # set automatically by hosting services
    port = int(os.environ.get("PORT", 8000))
    srv = ThreadingHTTPServer(("0.0.0.0" if cloud else "127.0.0.1", port), H)
    print(f"\nReady.  Open http://localhost:{port}   (stop with Ctrl+C)", flush=True)
    if not cloud:
        threading.Timer(1.0, lambda: webbrowser.open(f"http://localhost:{port}")).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")
