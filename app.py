"""IPO Pricing-Risk Dashboard - capstone app.   Run:  streamlit run app.py
Uses the same data, config and models as scripts 01-07 (common.py, config.py)."""
import math
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from sklearn.metrics import roc_auc_score, roc_curve, precision_score, recall_score, f1_score
import config
from common import load_dataset, split, make_models, bootstrap_auc_ci, company_key

F = config.BASE_FEATURES
NAMES = {"ln_issue_size": "Issue size", "ln_issue_price": "Issue price", "ln_total_x": "Total subscription",
         "ln_qib_x": "QIB subscription", "ln_nii_x": "NII subscription", "ln_retail_x": "Retail subscription"}
BLUE, RED, GREY, GREEN, AMBER, NAVY = "#5b9bff", "#ff6b5e", "#8a94a6", "#3ecf8e", "#f0b429", "#c9d8f5"
st.set_page_config(page_title="IPO Pricing-Risk Dashboard", page_icon="📉", layout="wide", initial_sidebar_state="collapsed")


# ------------------------------------------------------------------ data and models
@st.cache_data
def get_data():
    d = load_dataset()
    train, test = split(d)
    return d, train, test


@st.cache_resource
def fit_main():
    d, train, test = get_data()
    y = train.listed_below_issue.values
    models = make_models((y == 0).sum() / max(y.sum(), 1))
    for m in models.values():
        m.fit(train[F], y)
    probs = {n: m.predict_proba(test[F])[:, 1] for n, m in models.items()}
    return models, probs


@st.cache_data
def backtest():
    d, _, _ = get_data()
    p = d[d.company.str.contains("One97|Paytm", case=False, na=False)]
    if p.empty:
        return None
    cutoff = p.iloc[0].listing_date
    past = d[(d.listing_date < cutoff) & (d.year >= 2010)].copy()
    y = past.listed_below_issue.values
    models = make_models((y == 0).sum() / max(y.sum(), 1))
    for m in models.values():
        m.fit(past[F], y)
    keys = {"Paytm": "One97", "Zomato": "Eternal|Zomato", "Nykaa": "FSN E-Commerce|Nykaa|FSN E Commerce", "PB Fintech": "PB Fintech"}
    rows = []
    same_year = past[past.year == p.iloc[0].year]
    for label, pat in keys.items():
        r = d[d.company.str.contains(pat, case=False, na=False, regex=True) & (d.year == 2021)]
        if r.empty:
            continue
        r = r.iloc[0]
        row = {"Company": label, "Actual listing return (%)": round(r.listing_return_pct, 1),
               "Total (x)": r.total_x, "QIB (x)": r.qib_x, "NII (x)": r.nii_x, "Retail (x)": r.retail_x}
        for n, m in models.items():
            pr = m.predict_proba(r[F].to_frame().T.astype(float))[0, 1]
            row[n] = round(float(pr), 3)
            if label == "Paytm":
                row[n + " rank"] = round(float((m.predict_proba(same_year[F])[:, 1] < pr).mean() * 100), 1)
        rows.append(row)
    return len(past), cutoff, pd.DataFrame(rows)


def load_optional(path):
    return pd.read_csv(path) if path.exists() else None


d, train, test = get_data()
models, probs = fit_main()
y_test = test.listed_below_issue.values
ret = test.listing_return_pct.values
rule_score = -np.log(test.total_x.fillna(test.total_x.median()))


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family:'Inter',sans-serif;}
.stApp {background:#0e1420; color:#e8edf6;}
section[data-testid="stSidebar"], div[data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"] {display:none !important;}
header[data-testid="stHeader"] {background:transparent;}
.block-container {padding-top:3.2rem; max-width:1250px;}
h1, h2, h3, h4, h5 {color:#f1f5fc !important;}
.hero {background:linear-gradient(120deg,#12213f 0%,#1d4380 100%); color:#fff; padding:26px 30px; border-radius:16px; margin:6px 0 18px; border:1px solid #2a3f6b;}
.hero h1 {margin:0; font-size:30px; font-weight:800; color:#fff !important;}
.hero p {margin:6px 0 0; color:#c4d4f2; font-size:15px;}
.hero .kick {text-transform:uppercase; letter-spacing:.12em; font-size:12px; color:#8fb0ea; font-weight:600;}
.card {background:#172033; border:1px solid #26324a; border-radius:14px; padding:16px 18px; color:#e8edf6;}
.card h4 {margin:0 0 4px; font-size:12px; color:#93a1bb !important; text-transform:uppercase; letter-spacing:.06em; font-weight:600;}
.kpi {font-size:30px; font-weight:800; color:#e8f0ff; line-height:1.15;}
.sub {font-size:13px; color:#93a1bb; margin-top:2px;}
.badge {display:inline-block; padding:5px 14px; border-radius:20px; font-weight:700; font-size:13px; color:#0e1420;}
.verdict {border-radius:16px; padding:18px 22px; color:#0e1420;}
.verdict .big {font-size:34px; font-weight:800;}
.flag {padding:9px 12px; border-radius:10px; margin:6px 0; font-size:14px; color:#e8edf6;}
.flag.on {background:#3a1d22; border-left:5px solid #ff6b5e;}
.flag.off {background:#15302a; border-left:5px solid #3ecf8e;}
.story {border-left:4px solid #5b9bff; background:#131c2e; padding:10px 16px; margin:10px 0; color:#dbe4f5; border-radius:0 10px 10px 0;}
div[data-testid="stMetric"] {background:#172033; border:1px solid #26324a; border-radius:12px; padding:10px 14px;}
/* top navigation pills */
div[data-testid="stRadio"] > div[role="radiogroup"] {gap:6px; flex-wrap:wrap;}
div[data-testid="stRadio"] > div[role="radiogroup"] > label {background:#172033; border:1px solid #26324a; border-radius:999px; padding:6px 16px; cursor:pointer;}
div[data-testid="stRadio"] > div[role="radiogroup"] > label:hover {border-color:#5b9bff;}
div[data-testid="stRadio"] > div[role="radiogroup"] > label > div:first-child {display:none;}
div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) {background:#1d4380; border-color:#5b9bff;}
div[data-testid="stRadio"] > div[role="radiogroup"] > label:has(input:checked) p {color:#fff; font-weight:700;}
</style>
""", unsafe_allow_html=True)


def hero(kicker, title, sub=""):
    st.markdown(f'<div class="hero"><div class="kick">{kicker}</div><h1>{title}</h1><p>{sub}</p></div>', unsafe_allow_html=True)


def card(title, value, sub="", color=None):
    c = f' style="color:{color}"' if color else ""
    st.markdown(f'<div class="card"><h4>{title}</h4><div class="kpi"{c}>{value}</div><div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def gauge(p):
    def pt(a, r): return 130 + r * math.cos(a), 125 - r * math.sin(a)
    def arc(p0, p1, col):
        a0, a1 = math.pi * (1 - p0), math.pi * (1 - p1)
        x0, y0 = pt(a0, 100); x1, y1 = pt(a1, 100)
        return f'<path d="M{x0:.1f},{y0:.1f} A100,100 0 0,1 {x1:.1f},{y1:.1f}" stroke="{col}" stroke-width="22" fill="none"/>'
    nx, ny = pt(math.pi * (1 - p), 78)
    col = RED if p >= .6 else AMBER if p >= .4 else GREEN
    svg = (f'<svg viewBox="0 0 260 150" width="100%" style="max-width:340px">{arc(0, .4, GREEN)}{arc(.4, .6, AMBER)}{arc(.6, 1, RED)}'
           f'<line x1="130" y1="125" x2="{nx:.1f}" y2="{ny:.1f}" stroke="#e8edf6" stroke-width="5" stroke-linecap="round"/>'
           f'<circle cx="130" cy="125" r="9" fill="#e8edf6"/><text x="130" y="148" text-anchor="middle" font-size="20" font-weight="800" fill="{col}">{p:.0%}</text></svg>')
    st.markdown(svg, unsafe_allow_html=True)


def style_chart(ch, h=300):
    return ch.properties(height=h).configure_axis(labelFontSize=12, titleFontSize=12, gridColor="#26324a").configure_view(strokeWidth=0).configure(background="transparent")

# ------------------------------------------------------------------ top navigation
st.markdown("##### 📉 IPO Pricing-Risk Dashboard")
PAGES = ["Overview", "Data findings", "Risk screener", "Model results", "Paytm case",
         "AI-screen simulation", "Valuation & text (H2)", "About & limits"]
page = st.pills("Navigate", PAGES, selection_mode="single", default="Overview", label_visibility="collapsed", key="page") or "Overview"
dd = d[d.year >= 2021]

# ================================================================== OVERVIEW
if page == "Overview":
    hero("Capstone project", "Why do some IPOs fail on listing?",
         "An AI-based analysis of IPO pricing risk in India, with Paytm (One97 Communications) as the anchor case")
    loss_lo = dd[dd.total_x < 3].listed_below_issue.mean()
    loss_hi = dd[dd.total_x > 50].listed_below_issue.mean()
    ms = {n: roc_auc_score(y_test, p) for n, p in probs.items()}
    ra = roc_auc_score(y_test, rule_score)
    c = st.columns(4)
    with c[0]: card("IPOs analysed", f"{len(train) + len(test)}", f"{len(train)} train (2021-25) · {len(test)} test (2026)")
    with c[1]: card("Below issue price (2026)", f"{y_test.mean():.1%}", f"{int(y_test.sum())} of {len(test)} IPOs listed below issue", RED)
    with c[2]: card("Loss rate by demand", f"{loss_lo:.0%} → {loss_hi:.0%}", "IPOs under 3x vs over 50x subscribed", BLUE)
    with c[3]: card("Best out-of-time AUC", f"{max(max(ms.values()), ra):.2f}", "simple 5x rule ≈ logistic regression")
    st.write("")
    a, b = st.columns([1.15, 1])
    with a:
        st.markdown("### The question")
        st.markdown("""<div class="story">Paytm listed about <b>9% below</b> its ₹2,150 issue price in November 2021 and closed
about <b>27% lower</b> on day one, while Zomato and Nykaa listed at large gains. Were the warning signs visible
<b>when bidding closed</b>, and can AI turn them into a usable screen?</div>""", unsafe_allow_html=True)
        st.markdown("**Research questions**")
        st.markdown("1. What separated Paytm from IPOs that gained on listing?\n2. Which variables best predict a listing below the issue price?\n"
                    "3. Do valuation and prospectus text add information beyond demand?")
        st.markdown("**Find your way around:** *Data findings* (patterns) → *Risk screener* (score any IPO) → *Model results* → "
                    "*Paytm case* (back-test) → *AI-screen simulation* → *Valuation & text (H2)*.")
    with b:
        st.markdown("### Hypotheses")
        for hname, ev, status, col in [
            ("H1  Subscription is the strongest predictor", f"Loss rate falls {loss_lo:.0%} → {loss_hi:.0%}; 5x rule AUC {ra:.2f}", "SUPPORTED", GREEN),
            ("H2  Valuation + risk text add value", "29 IPOs: extra features did not raise AUC", "NOT SUPPORTED (small n)", AMBER),
            ("H3  Tree models beat logistic", f"Logistic {ms['Logistic regression']:.2f} · forest {ms['Random forest']:.2f} · XGBoost {ms['XGBoost']:.2f}", "NOT SUPPORTED", RED)]:
            st.markdown(f'<div class="card" style="margin-bottom:10px"><b>{hname}</b><div class="sub">{ev}</div>'
                        f'<span class="badge" style="background:{col};margin-top:8px">{status}</span></div>', unsafe_allow_html=True)

# ================================================================== DATA FINDINGS
elif page == "Data findings":
    hero("Descriptive analysis", "What the data shows", "Demand at the close of bidding separates winners from losers.")
    t1, t2, t3 = st.tabs(["By year", "By demand", "Every IPO"])
    with t1:
        yr = dd.groupby("year").agg(IPOs=("company", "size"), below=("listed_below_issue", "sum"),
                                    loss=("listed_below_issue", "mean"), avg=("listing_return_pct", "mean"),
                                    med=("total_x", "median")).reset_index()
        yr["loss"] = (yr.loss * 100).round(1)
        ch = alt.Chart(yr).mark_bar(color=BLUE, cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
            x=alt.X("year:O", title="Listing year", axis=alt.Axis(labelAngle=0)), y=alt.Y("loss:Q", title="% listed below issue price"),
            tooltip=["year", "IPOs", "loss"])
        txt = ch.mark_text(dy=-8, fontWeight="bold", color="#e8edf6").encode(text=alt.Text("loss:Q", format=".1f"))
        st.altair_chart(style_chart(ch + txt), width="stretch")
        st.dataframe(yr.rename(columns={"below": "Below issue", "loss": "Loss rate (%)", "avg": "Avg listing return (%)", "med": "Median total subscription (x)"}).round(1),
                     hide_index=True, width="stretch")
    with t2:
        c1, c2 = st.columns(2)
        for col, key, bins, labs, ttl in [(c1, "total_x", [0, 3, 10, 50, 1e9], ["<3x", "3-10x", "10-50x", ">50x"], "Total subscription"),
                                          (c2, "nii_x", [0, 1, 3, 10, 1e9], ["<1x", "1-3x", "3-10x", ">10x"], "NII (HNI) subscription")]:
            t = dd.assign(b=pd.cut(dd[key], bins, labels=labs)).groupby("b", observed=True).listed_below_issue.agg(n="size", r="mean").reset_index()
            t["r"] = (t.r * 100).round(1)
            col.markdown(f"**{ttl}**")
            ch = alt.Chart(t).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
                x=alt.X("b:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("r:Q", title="% below issue price"),
                color=alt.Color("r:Q", scale=alt.Scale(range=["#3a5f9e", RED]), legend=None), tooltip=["b", "n", "r"])
            col.altair_chart(style_chart(ch + ch.mark_text(dy=-8, fontWeight="bold", color="#e8edf6").encode(text=alt.Text("r:Q", format=".1f")), 280), width="stretch")
        st.markdown('<div class="story">The weaker the demand, the more likely the listing is below the issue price. '
                    'Paytm sat in the worst band on both measures.</div>', unsafe_allow_html=True)
    with t3:
        sc = dd.dropna(subset=["total_x", "listing_return_pct"]).copy()
        sc["Outcome"] = np.where(sc.listed_below_issue == 1, "Below issue", "At/above issue")
        base = alt.Chart(sc).mark_circle(size=45, opacity=.65).encode(
            x=alt.X("total_x:Q", scale=alt.Scale(type="log"), title="Total subscription (x, log scale)"),
            y=alt.Y("listing_return_pct:Q", title="Listing return (%)"),
            color=alt.Color("Outcome:N", scale=alt.Scale(domain=["Below issue", "At/above issue"], range=[RED, BLUE])),
            tooltip=["company", "total_x", "listing_return_pct"])
        pay = sc[sc.company.str.contains("One97", case=False)]
        pm = alt.Chart(pay).mark_point(size=320, shape="diamond", color="black", filled=True).encode(x="total_x:Q", y="listing_return_pct:Q")
        pl = alt.Chart(pay).mark_text(dx=14, dy=-12, fontWeight="bold", align="left").encode(x="total_x:Q", y="listing_return_pct:Q", text=alt.value("Paytm"))
        rl = alt.Chart(pd.DataFrame({"x": [config.RULE_THRESHOLD_X]})).mark_rule(strokeDash=[5, 4], color=GREY).encode(x="x:Q")
        st.altair_chart(style_chart(base + pm + pl + rl, 430), width="stretch")
        st.caption(f"Each dot is one IPO since 2021. Dashed line = {config.RULE_THRESHOLD_X}x. Target = listing (opening) price vs issue price.")

# ================================================================== RISK SCREENER
elif page == "Risk screener":
    hero("Decision aid", "IPO risk screener", "Score an IPO when bidding closes: subscription is known, listing price is not.")
    presets = {"Paytm (Nov 2021)": (2150, 18300, 1.89, 2.79, 0.24, 1.66),
               "Strong-demand example": (300, 2000, 85.0, 150.0, 120.0, 25.0),
               "Weak-demand example": (120, 900, 1.4, 2.1, 0.6, 1.1)}
    names = sorted(d.dropna(subset=["total_x"]).company.unique())
    left, right = st.columns([1, 1.5], gap="large")
    cols_ = ["issue_price", "issue_size", "total_x", "qib_x", "nii_x", "retail_x"]
    med = d[cols_].median()
    with left:
        choice = st.selectbox("Start from", ["(enter my own)"] + list(presets) + ["── real IPOs from the dataset ──"] + names)
        actual = None
        if choice in presets:
            v = presets[choice]
        elif choice in names:
            r = d[d.company == choice].iloc[-1]
            v = tuple(float(r[k]) if pd.notna(r[k]) else float(med[k]) for k in cols_)
            actual = r
        else:
            v = (500, 5000, 10.0, 20.0, 10.0, 5.0)
        k = str(choice)
        price = st.number_input("Issue price (₹)", 1.0, 1e6, float(v[0]), key="p" + k)
        size = st.number_input("Issue size (₹ crore)", 1.0, 1e7, float(v[1]), key="s" + k)
        tot = st.number_input("Total subscription (x)", 0.01, 5000.0, float(v[2]), key="t" + k)
        qib = st.number_input("QIB subscription (x)", 0.01, 5000.0, float(v[3]), key="q" + k)
        nii = st.number_input("NII / HNI subscription (x)", 0.01, 5000.0, float(v[4]), key="n" + k)
        ret_x = st.number_input("Retail subscription (x)", 0.01, 5000.0, float(v[5]), key="r" + k)
    x = pd.DataFrame([dict(zip(F, np.log([size, price, tot, qib, nii, ret_x])))])
    pr = {n: float(m.predict_proba(x[F])[0, 1]) for n, m in models.items()}
    avg = float(np.mean(list(pr.values())))
    col = RED if avg >= .6 else AMBER if avg >= .4 else GREEN
    level = "HIGH RISK" if avg >= .6 else "MEDIUM RISK" if avg >= .4 else "LOWER RISK"
    with right:
        g1, g2 = st.columns([1, 1.1])
        with g1:
            gauge(avg)
        with g2:
            st.markdown(f'<div class="verdict" style="background:{col}"><div style="opacity:.9;font-size:13px">VERDICT</div>'
                        f'<div class="big">{level}</div><div style="font-size:14px">of listing below the issue price</div></div>', unsafe_allow_html=True)
            st.markdown(f"<div class='sub' style='margin-top:8px'>Simple rule (skip if total &lt; {config.RULE_THRESHOLD_X}x): "
                        f"<b>{'SKIP' if tot < config.RULE_THRESHOLD_X else 'passes'}</b></div>", unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        for cc, (n, p) in zip([m1, m2, m3], pr.items()):
            with cc: card(n, f"{p:.0%}")
        if actual is not None:
            ok = actual.listed_below_issue == 1
            st.markdown(f'<div class="flag {"on" if ok else "off"}" style="margin-top:12px"><b>Actual outcome of {choice}:</b> listing return '
                        f'{actual.listing_return_pct:+.1f}% ({"below" if ok else "at/above"} issue price)'
                        + (" · note: this IPO was in the training period, so the score is not out-of-sample." if 2021 <= actual.year <= 2025 else "") + "</div>",
                        unsafe_allow_html=True)
        st.write("")
        st.markdown("#### Red-flag checklist (from this study's findings)")
        flags = [("Total subscription under 3x", tot < 3, dd.total_x < 3),
                 ("NII / HNI subscription under 1x", nii < 1, dd.nii_x < 1),
                 ("QIB subscription under 3x", qib < 3, dd.qib_x < 3),
                 ("Very large issue (₹10,000 crore or more)", size >= 10000, dd.issue_size >= 10000)]
        for lab, on, mask in flags:
            sub = dd[mask.fillna(False)]
            st.markdown(f'<div class="flag {"on" if on else "off"}"><b>{"⚑ " if on else "✓ "}{lab}</b> — historically {sub.listed_below_issue.mean():.0%} '
                        f'of such IPOs ({len(sub)}) listed below issue price</div>', unsafe_allow_html=True)
    st.markdown("#### What drove the score, and similar past IPOs")
    e1, e2 = st.columns([1, 1.2], gap="large")
    lr = models["Logistic regression"]
    contrib = lr[-1].coef_[0] * lr[1].transform(lr[0].transform(x[F]))[0]
    cdf = pd.DataFrame({"Factor": [NAMES[f] for f in F], "Effect": contrib})
    ch = alt.Chart(cdf).mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
        y=alt.Y("Factor:N", sort="-x", title=None), x=alt.X("Effect:Q", title="Effect on logistic score (right = more risk)"),
        color=alt.condition(alt.datum.Effect > 0, alt.value(RED), alt.value(BLUE)))
    e1.altair_chart(style_chart(ch, 260), width="stretch")
    dist = ((np.log(dd[["total_x", "qib_x", "nii_x"]].replace(0, np.nan)) - np.log([tot, qib, nii])) ** 2).sum(axis=1)
    near = dd.assign(distance=dist).dropna(subset=["distance"]).nsmallest(5, "distance")
    e2.dataframe(near[["company", "year", "total_x", "qib_x", "nii_x", "listing_return_pct"]].rename(columns={
        "company": "Most similar IPOs (by demand)", "total_x": "Total x", "qib_x": "QIB x", "nii_x": "NII x", "listing_return_pct": "Listing return %"}),
        hide_index=True, width="stretch")
    st.caption("Scores come from models with balanced class weights, so levels overstate the real chance of a loss (about 20-25%): use them to rank IPOs.")

# ================================================================== MODEL RESULTS
elif page == "Model results":
    hero("Out-of-time test", "How well do the models predict?", f"Trained on 2021-2025 ({len(train)} IPOs), tested on 2026 ({len(test)} IPOs, {int(y_test.sum())} below issue price).")

    @st.cache_data
    def table():
        rows = []
        for n, p in list(probs.items()) + [("Simple rule (total < %dx)" % config.RULE_THRESHOLD_X, None)]:
            s = rule_score if p is None else p
            lo, hi = bootstrap_auc_ci(y_test, s, n=1000)
            pred = (test.total_x < config.RULE_THRESHOLD_X).astype(int) if p is None else (p >= .5).astype(int)
            rows.append({"Model": n, "ROC-AUC": round(roc_auc_score(y_test, s), 3), "CI low": round(lo, 3), "CI high": round(hi, 3),
                         "Precision": round(precision_score(y_test, pred, zero_division=0), 3), "Recall": round(recall_score(y_test, pred), 3),
                         "F1": round(f1_score(y_test, pred), 3)})
        return pd.DataFrame(rows)
    tb = table()
    c = st.columns(4)
    for cc, (_, r) in zip(c, tb.iterrows()):
        with cc: card(r.Model, f"{r['ROC-AUC']:.2f}", f"95% CI {r['CI low']:.2f}-{r['CI high']:.2f}")
    st.markdown('<div class="story">The confidence ranges overlap heavily: the models and the simple rule perform similarly. '
                'The AI adds a probability scale, not a large gain in accuracy.</div>', unsafe_allow_html=True)
    a, b = st.columns([1.1, 1], gap="large")
    curves = []
    for n, s in list(probs.items()) + [("Simple rule", rule_score)]:
        fpr, tpr, _ = roc_curve(y_test, s)
        curves.append(pd.DataFrame({"False positive rate": fpr, "True positive rate": tpr, "Model": n}))
    diag = alt.Chart(pd.DataFrame({"False positive rate": [0, 1], "True positive rate": [0, 1]})).mark_line(color=GREY, strokeDash=[4, 4]).encode(x="False positive rate:Q", y="True positive rate:Q")
    a.markdown("**ROC curves**")
    a.altair_chart(style_chart(alt.Chart(pd.concat(curves)).mark_line(strokeWidth=2.5).encode(
        x="False positive rate:Q", y="True positive rate:Q", color="Model:N") + diag, 340), width="stretch")
    b.markdown("**What the models rely on**")
    imp = pd.DataFrame({"Feature": [NAMES[f] for f in F],
                        "Random forest importance": models["Random forest"][-1].feature_importances_,
                        "Logistic |coefficient|": np.abs(models["Logistic regression"][-1].coef_[0])})
    imp = imp.melt("Feature", var_name="Model", value_name="v")
    imp["v"] = imp.groupby("Model").v.transform(lambda s: s / s.sum())
    b.altair_chart(style_chart(alt.Chart(imp).mark_bar().encode(y=alt.Y("Feature:N", sort="-x", title=None), x=alt.X("v:Q", title="Share of total weight"),
                   color="Model:N", yOffset="Model:N"), 340), width="stretch")
    st.markdown("**Full metrics (threshold 0.5)**")
    st.dataframe(tb, hide_index=True, width="stretch")
    st.markdown("**Every 2026 IPO with its score**")
    t = test[["company", "listing_date", "issue_price", "total_x", "listing_return_pct", "listed_below_issue"]].copy()
    t["Logistic"] = probs["Logistic regression"]; t["Forest"] = probs["Random forest"]; t["XGBoost"] = probs["XGBoost"]
    st.dataframe(t.sort_values("Logistic", ascending=False), hide_index=True, width="stretch", column_config={
        "Logistic": st.column_config.ProgressColumn("Logistic", min_value=0, max_value=1, format="%.2f"),
        "Forest": st.column_config.ProgressColumn("Forest", min_value=0, max_value=1, format="%.2f"),
        "XGBoost": st.column_config.ProgressColumn("XGBoost", min_value=0, max_value=1, format="%.2f"),
        "listed_below_issue": st.column_config.CheckboxColumn("Below issue?")})

# ================================================================== PAYTM CASE
elif page == "Paytm case":
    hero("Anchor case", "Paytm (One97 Communications)", "Listed 18 November 2021 at ₹1,955 against a ₹2,150 issue price.")
    c = st.columns(4)
    with c[0]: card("Issue size", "₹18,300 cr", "largest of the four new-age IPOs", NAVY)
    with c[1]: card("Total subscription", "1.89x", "QIB 2.79x · retail 1.66x", RED)
    with c[2]: card("NII subscription", "0.24x", "lower than ~98% of IPOs", RED)
    with c[3]: card("Price-to-sales", "≈ 49.7", "loss-making · 54.6% offer for sale", RED)
    st.write("")
    bt = backtest()
    if bt is None:
        st.error("Paytm not found in dataset.")
    else:
        n_past, cutoff, tab = bt
        st.markdown(f"### Would the models have flagged it?")
        st.markdown(f'<div class="story">Models retrained <b>only on the {n_past} IPOs listed before {cutoff.date()}</b>, then applied to Paytm and three other '
                    f'new-age IPOs. No look-ahead.</div>', unsafe_allow_html=True)
        if n_past < 150:
            st.warning("Fewer than 150 earlier IPOs: add the Kaggle history file for a reliable back-test.")
        p = tab[tab.Company == "Paytm"].iloc[0]
        cc = st.columns(3)
        for col_, n in zip(cc, ["Logistic regression", "Random forest", "XGBoost"]):
            with col_: card(f"Paytm · {n}", f"{p[n]:.0%}", f"riskier than {p[n + ' rank']:.0f}% of earlier 2021 IPOs", RED)
        long = tab.melt(id_vars="Company", value_vars=["Logistic regression", "Random forest", "XGBoost"], var_name="Model", value_name="P(loss)")
        ch = alt.Chart(long).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X("Company:N", sort=["Paytm", "PB Fintech", "Zomato", "Nykaa"], title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("P(loss):Q", scale=alt.Scale(domain=[0, 1]), title="Predicted probability of loss"),
            color=alt.Color("Model:N", scale=alt.Scale(range=["#c9d8f5", BLUE, "#2a5db0"])), xOffset="Model:N", tooltip=["Company", "Model", "P(loss)"])
        st.altair_chart(style_chart(ch, 320), width="stretch")
        show = tab[[c for c in tab.columns if not c.endswith("rank")]]
        st.dataframe(show, hide_index=True, width="stretch")
    st.markdown("### What separated Paytm from the winners")
    val = load_optional(config.VALUATION_FILE)
    if val is not None:
        val = val.assign(key=val.company.map(company_key))
        keep = val[val.key.str.contains("one97|eternal|fsn|pb fintech")][["company", "price_to_sales", "loss_making", "ofs_share_pct"]]
        st.dataframe(keep.rename(columns={"company": "Company", "price_to_sales": "Price-to-sales", "loss_making": "Loss-making (1=yes)", "ofs_share_pct": "Offer for sale (%)"}),
                     hide_index=True, width="stretch")
    st.markdown("""
- **Weak demand in every category**, especially NII at 0.24x.
- **The biggest issue of the group**: ₹18,300 crore vs ₹9,375 cr (Zomato), ₹5,710 cr (PB Fintech), ₹5,350 cr (Nykaa).
- **Expensive and loss-making**: price-to-sales near 49.7 at the offer price and a restated FY2021 loss of ₹1,701 crore, with over half the offer sold by existing holders.
""")
    st.caption("Price-to-sales = market cap at offer price ÷ last full-year revenue from operations (own calculation from prospectuses).")

# ================================================================== SIMULATION
elif page == "AI-screen simulation":
    hero("What-if replay", "What if an AI screen had been used on the 2026 IPOs?",
         "Equal money in each IPO applied to, sold at the listing price. Ignores allotment, brokerage and tax: a replay, not a forecast.")
    mdl = st.radio("Screen using", list(probs), horizontal=True, index=0)
    thr = st.slider("Skip an IPO if predicted risk is at least", 0.1, 0.9, 0.5, 0.05)

    def summ(name, skip):
        keep = ~skip
        return {"Approach": name, "IPOs applied": int(keep.sum()), "Loss rate (%)": round(float((ret[keep] < 0).mean() * 100), 1) if keep.any() else 0.0,
                "Avg listing return (%)": round(float(ret[keep].mean()), 1) if keep.any() else 0.0,
                "Losers avoided": int((skip & (ret < 0)).sum()), "Gainers missed": int((skip & (ret >= 0)).sum())}
    rows = [summ("Apply to every IPO", np.zeros(len(test), bool)),
            summ(f"Rule: skip if total < {config.RULE_THRESHOLD_X}x", (test.total_x < config.RULE_THRESHOLD_X).values)]
    for n, p in probs.items():
        rows.append(summ(f"AI screen: {n}", p >= thr))
    res = pd.DataFrame(rows)
    base, me = res.iloc[0], res[res.Approach == f"AI screen: {mdl}"].iloc[0]
    c = st.columns(4)
    with c[0]: card("Loss rate", f"{base['Loss rate (%)']}% → {me['Loss rate (%)']}%", "all IPOs → AI screen", GREEN if me["Loss rate (%)"] < base["Loss rate (%)"] else RED)
    with c[1]: card("Avg listing return", f"{base['Avg listing return (%)']}% → {me['Avg listing return (%)']}%", "per application")
    with c[2]: card("Losing IPOs avoided", f"{me['Losers avoided']} of {int(y_test.sum())}", f"screen applies to {me['IPOs applied']} of {len(test)}")
    with c[3]: card("Winning IPOs skipped", f"{me['Gainers missed']}", "the price of being careful", AMBER)
    st.write("")
    a, b = st.columns(2)
    order = list(res.Approach)
    a.markdown("**Loss rate among applications (%)**")
    ch = alt.Chart(res).mark_bar(color=RED, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(x=alt.X("Approach:N", sort=order, title=None, axis=alt.Axis(labelAngle=-30)), y="Loss rate (%):Q")
    a.altair_chart(style_chart(ch + ch.mark_text(dy=-8, fontWeight="bold", color="#e8edf6").encode(text="Loss rate (%):Q"), 320), width="stretch")
    b.markdown("**Average listing return (%)**")
    ch = alt.Chart(res).mark_bar(color=BLUE, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(x=alt.X("Approach:N", sort=order, title=None, axis=alt.Axis(labelAngle=-30)), y="Avg listing return (%):Q")
    b.altair_chart(style_chart(ch + ch.mark_text(dy=-8, fontWeight="bold", color="#e8edf6").encode(text="Avg listing return (%):Q"), 320), width="stretch")
    st.dataframe(res, hide_index=True, width="stretch")
    sens = []
    for n, p in probs.items():
        for t in np.arange(0.2, 0.85, 0.05):
            k = ~(p >= t)
            if k.any():
                sens.append({"Model": n, "Threshold": round(float(t), 2), "Loss rate (%)": float((ret[k] < 0).mean() * 100), "IPOs applied": int(k.sum())})
    st.markdown("**Threshold sensitivity**")
    st.altair_chart(style_chart(alt.Chart(pd.DataFrame(sens)).mark_line(point=True, strokeWidth=2.5).encode(
        x="Threshold:Q", y="Loss rate (%):Q", color="Model:N", tooltip=["Model", "Threshold", "Loss rate (%)", "IPOs applied"]), 300), width="stretch")
    st.markdown('<div class="story">A stricter screen lowers the loss rate but skips more profitable IPOs: the threshold expresses risk appetite, '
                'not a statistical optimum. XGBoost\'s probabilities sit on a different scale, so it needs a lower threshold.</div>', unsafe_allow_html=True)

# ================================================================== H2
elif page == "Valuation & text (H2)":
    hero("Hypothesis H2", "Do valuation and prospectus text add information?", "Price-to-sales, loss-making flag, offer-for-sale share and risk-factor text scores from 29 prospectuses.")
    c = st.columns(3)
    with c[0]: card("IPOs with prospectus data", "29", "valuation and text features")
    with c[1]: card("Best demand-only AUC", "0.875", "logistic, 5-fold CV")
    with c[2]: card("Best with extras", "0.851", "no improvement", AMBER)
    st.write("")
    st.dataframe(pd.DataFrame([["Logistic regression", 0.875, 0.851], ["Random forest", 0.851, 0.798], ["XGBoost", 0.851, 0.822]],
                              columns=["Model", "AUC: demand only", "AUC: demand + valuation/text"]), hide_index=True, width="stretch")
    st.markdown('<div class="story"><b>Reading:</b> the extra features did not improve the models and the confidence ranges overlap heavily. '
                'With only 29 IPOs this neither proves nor rules out a contribution, so H2 is <b>not supported in this sample</b>.</div>', unsafe_allow_html=True)
    val = load_optional(config.VALUATION_FILE)
    txt = load_optional(config.TEXT_SCORES_FILE)
    if val is not None and txt is not None:
        m = val.assign(company_key=val.company.map(company_key)).merge(txt.drop(columns=["file"], errors="ignore"), on="company_key", how="inner")
        dk = d.assign(company_key=d.company.map(company_key))[["company_key", "listing_return_pct", "listed_below_issue", "total_x", "year"]]
        m = m.merge(dk, on="company_key", how="left").drop_duplicates("company_key")
        mm = m.dropna(subset=["price_to_sales", "listing_return_pct"])
        if len(mm):
            st.markdown("**Price-to-sales at the offer price vs listing return**")
            mm = mm.assign(Outcome=np.where(mm.listed_below_issue == 1, "Below issue", "At/above issue"))
            ch = alt.Chart(mm).mark_circle(size=110, opacity=.8).encode(
                x=alt.X("price_to_sales:Q", scale=alt.Scale(type="log"), title="Price-to-sales (log scale)"), y=alt.Y("listing_return_pct:Q", title="Listing return (%)"),
                color=alt.Color("Outcome:N", scale=alt.Scale(domain=["Below issue", "At/above issue"], range=[RED, BLUE])),
                tooltip=["company", "price_to_sales", "listing_return_pct"])
            lab = alt.Chart(mm[mm.company.str.contains("One97|Nykaa|Swiggy|Eternal|Ola", case=False)]).mark_text(dx=8, align="left", fontSize=11).encode(
                x="price_to_sales:Q", y="listing_return_pct:Q", text="company:N")
            st.altair_chart(style_chart(ch + lab, 380), width="stretch")
        st.markdown("**The 29 IPOs**")
        st.dataframe(m[["company", "year", "price_to_sales", "loss_making", "ofs_share_pct", "negative_per_1000", "uncertainty_per_1000",
                        "going_loss_per_1000", "regulatory_per_1000", "total_x", "listing_return_pct", "listed_below_issue"]].round(2),
                     hide_index=True, width="stretch")
    st.caption("Text scores use the author's own word lists on the Risk Factors section (per 1,000 words), not an official dictionary. Price-to-sales is less meaningful for banks, insurers and finance companies.")

# ================================================================== ABOUT
else:
    hero("Method and limits", "About this study", "What was done, with what data, and what it cannot tell you.")
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown(f"""
### Data
- **Training:** Kaggle *IPO Data India 2010-2025* (karanammithul): {len(train)} mainboard IPOs from 2021-2025. Older IPOs are used only for the Paytm back-test.
- **Test:** {len(test)} mainboard IPOs of 2026 (IPOMatrix/Chittorgarh export, 3 December 2026).
- **Prospectus features:** 29 offer documents filed with SEBI.
- REITs, InvITs and trusts are excluded.

### Target
1 if the **listing (opening) price is below the issue price**. The synopsis proposed the first-day close, but the Kaggle file has no closing prices.

### Models
Logistic regression (baseline), random forest and XGBoost, trained on 2021-2025 and tested on 2026. Benchmark: "skip if total subscription < {config.RULE_THRESHOLD_X}x".
""")
    with b:
        st.markdown(f"""
### Limits
- Only **{int(y_test.sum())} losing IPOs** in the test set, so model differences are within sampling error.
- The two data sources are not reconciled company by company; some rows should be checked against NSE/BSE.
- The simulation ignores allotment, brokerage and tax, and covers one year and one threshold.
- Scores are not calibrated probabilities (class weighting): use them for ranking.
- H2 was tested on only 29 IPOs with simple word lists.

### AI assistance
An AI assistant (Claude, Anthropic) supported coding and drafting. The author reviewed the outputs and is responsible for all conclusions.

*Academic demonstration only; not investment advice.*
""")

st.markdown("---")
st.caption("Academic demonstration only. Not investment advice.")
