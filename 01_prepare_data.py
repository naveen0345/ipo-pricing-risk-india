"""STEP 1: read the Kaggle file (2010-2025) and the Chittorgarh file (2026), clean them,
and save ONE tidy table: data/processed/ipo_dataset.csv"""
import glob
import numpy as np
import pandas as pd
import config
from common import company_key

# words used to recognise columns in the Kaggle file (first match wins)
CANDIDATES = {
    "company":       ["company", "issuer", "ipo name", "name"],
    "listing_date":  ["listing date", "listing_date", "listed on", "date of listing", "date"],
    "issue_size":    ["issue size", "issue amount", "issue_size", "size"],
    "issue_price":   ["offer price", "issue price", "ipo price", "price band", "issue_price"],
    "qib_x":         ["qib"],
    "nii_x":         ["hni", "nii", "non-inst", "non inst"],
    "retail_x":      ["rii", "retail"],
    "total_x":       ["total sub", "total (x)", "total_x", "overall", "total"],
    "listing_price": ["listing price", "listing_price", "open price", "opening price", "list price"],
}
AVOID = {"total_x": ["size", "amount", "issue"], "issue_size": ["price"], "issue_price": ["size"]}


def find_header(raw):
    for i in range(min(15, len(raw))):
        row = raw.iloc[i].astype(str).str.lower()
        if row.str.contains("compan|name|issuer").any() and row.notna().sum() >= 5:
            return i
    return 0


def read_kaggle():
    files = [f for f in glob.glob(str(config.KAGGLE_DIR / "*")) if f.lower().endswith((".xlsx", ".xls", ".csv"))]
    if not files:
        raise SystemExit("No Kaggle file found in data/kaggle/. See README step 4.")
    pref = [f for f in files if "updated" in f.lower()]
    f = (pref or files)[0]
    print("Reading Kaggle file:", f)
    raw = pd.read_csv(f, header=None) if f.lower().endswith(".csv") else pd.read_excel(f, header=None)
    h = find_header(raw)
    df = raw.iloc[h + 1:].copy()
    df.columns = [str(c).strip() for c in raw.iloc[h]]
    df = df.dropna(how="all")
    return df


def detect_columns(df):
    mapping, used = dict(config.MANUAL_MAP), set(config.MANUAL_MAP.values())
    for field, words in CANDIDATES.items():
        if field in mapping:
            continue
        for w in words:
            hit = [c for c in df.columns if w in c.lower() and c not in used
                   and not any(a in c.lower() for a in AVOID.get(field, []) if a not in w)]
            if hit:
                mapping[field] = hit[0]; used.add(hit[0]); break
    print("\nColumn mapping used (check this!):")
    for k in CANDIDATES:
        print(f"  {k:14s} <- {mapping.get(k, '*** NOT FOUND ***')}")
    missing = [k for k in CANDIDATES if k not in mapping]
    if missing:
        raise SystemExit(f"\nCould not find columns for {missing}. Put the right names in config.MANUAL_MAP "
                         "and run again. The Kaggle columns are:\n" + "\n".join(df.columns))
    return mapping


def num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.replace("x", "").str.strip(), errors="coerce")


def tidy_kaggle():
    df = read_kaggle(); m = detect_columns(df)
    out = pd.DataFrame({k: df[v] for k, v in m.items()})
    out["listing_date"] = pd.to_datetime(out["listing_date"], errors="coerce", dayfirst=True)
    for c in ["issue_size", "issue_price", "qib_x", "nii_x", "retail_x", "total_x", "listing_price"]:
        out[c] = num(out[c])
    out["source"] = "Kaggle"
    return out


def tidy_chittorgarh():
    d = pd.read_csv(config.CHITTORGARH_FILE, skiprows=2, encoding="utf-8-sig")
    d.columns = [c.replace("\n", " ").strip() for c in d.columns]
    d = d[d["Issue Category"] == "Mainboard"]
    out = pd.DataFrame({
        "company": d["Company"], "listing_date": pd.to_datetime(d["Listing Date"], format="%d-%b-%Y", errors="coerce"),
        "issue_size": num(d["Issue Amount  (Rs.cr.)"]), "issue_price": num(d["Issue Price (Rs.)"]),
        "qib_x": num(d["QIB (x)"]), "nii_x": num(d["NII (x)"]), "retail_x": num(d["Retail (x)"]),
        "total_x": num(d["Total (x)"]), "listing_price": num(d["Open Price on Listing (Rs.)"])})
    out["source"] = "Chittorgarh"
    return out


def tidy_ready():
    """Use a ready-made table (e.g. the ipo_dataset_2021_2026.csv from the interim) instead of Kaggle."""
    f = sorted(glob.glob(str(config.READY_DIR / "*.csv")))[0]
    print("Reading ready-made dataset:", f)
    r = pd.read_csv(f)
    out = pd.DataFrame({
        "company": r["company"], "listing_date": pd.to_datetime(r["Date"], errors="coerce"),
        "issue_size": r["issue_size"], "issue_price": r["issue_price"], "qib_x": r["qib_x"], "nii_x": r["nii_x"],
        "retail_x": r["retail_x"], "total_x": r["total_x"], "listing_price": r["list_price"], "source": r["source"]})
    return out


def main():
    if glob.glob(str(config.READY_DIR / "*.csv")):
        d = tidy_ready()
        # if the Kaggle file is ALSO present, add its pre-2021 IPOs as history (used by the Paytm back-test)
        if glob.glob(str(config.KAGGLE_DIR / "*.xls*")) or glob.glob(str(config.KAGGLE_DIR / "*.csv")):
            k = tidy_kaggle(); k = k[k.listing_date.dt.year < 2021]
            print("Added", len(k), "pre-2021 IPOs from Kaggle as history")
            d = pd.concat([k, d], ignore_index=True)
        else:
            print("NOTE: no Kaggle file -> no pre-2021 history; the Paytm back-test will use few IPOs (see step 4).")
    else:
        k = tidy_kaggle(); c = tidy_chittorgarh()
        k = k[k.listing_date.dt.year < config.TEST_YEAR]          # 2026 comes from Chittorgarh
        d = pd.concat([k, c], ignore_index=True)
    if config.EXCLUDE_TRUSTS:
        bad = d.company.astype(str).str.contains(r"\bTrust\b|InvIT|REIT|Investment Trust|conglomerate", case=False, regex=True)
        print("Dropping", int(bad.sum()), "trust / non-company rows:", d.company[bad].tolist())
        d = d[~bad]
    d = d.dropna(subset=["company", "listing_date", "issue_price", "listing_price"])
    d = d[(d.issue_price > 0) & (d.listing_price > 0)]
    d["year"] = d.listing_date.dt.year
    # zeros in subscription are almost always missing data -> make them NaN
    for c_ in ["qib_x", "nii_x", "retail_x", "total_x"]:
        d.loc[d[c_] <= 0, c_] = np.nan
    d = d.dropna(subset=["total_x"])                         # need at least total subscription
    d["company_key"] = d.company.map(company_key)
    d = d.drop_duplicates(subset=["company_key", "listing_date"])
    d["listing_return_pct"] = (d.listing_price - d.issue_price) / d.issue_price * 100
    d["listed_below_issue"] = (d.listing_return_pct < 0).astype(int)
    for c_, name in [("issue_size", "ln_issue_size"), ("issue_price", "ln_issue_price"), ("total_x", "ln_total_x"),
                     ("qib_x", "ln_qib_x"), ("nii_x", "ln_nii_x"), ("retail_x", "ln_retail_x")]:
        d[name] = np.log(d[c_].clip(lower=0.01))
    d = d.sort_values("listing_date").reset_index(drop=True)
    d.to_csv(config.PROCESSED, index=False)
    print("\nSaved", config.PROCESSED, "->", len(d), "IPOs")
    print(d.groupby("year").agg(n=("company", "size"), loss_rate=("listed_below_issue", "mean")).round(3).to_string())
    # template for step 9 (valuation): biggest IPOs 2021-2026 first
    big = d[d.year >= 2021].sort_values("issue_size", ascending=False)[["company", "year", "issue_size"]].head(120)
    for col in ["price_to_sales", "loss_making", "ofs_share_pct", "source_note"]:
        big[col] = ""
    big.to_csv(config.ROOT / "data" / "valuation_TEMPLATE.csv", index=False)
    print("Wrote data/valuation_TEMPLATE.csv (fill it later, README step 9)")


if __name__ == "__main__":
    main()
