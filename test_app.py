"""Automatic test for the IPO Pricing-Risk Lab.
Run in a SECOND terminal while `python server.py` is running:   python test_app.py
Every line should say PASS. Take a screenshot of the final summary."""
import json, sys, urllib.request
B = "http://localhost:8000"
def get(p):
    with urllib.request.urlopen(B + p, timeout=60) as r: return r.status, r.read()
def post(p, d):
    q = urllib.request.Request(B + p, json.dumps(d).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(q, timeout=60) as r: return r.status, json.loads(r.read())
res = []
def check(name, ok, info=""):
    res.append(ok); print(("PASS  " if ok else "FAIL  ") + name + ("  -> " + str(info) if info else ""))
try:
    s, b = get("/"); check("Home page loads", s == 200 and b"IPO Pricing-Risk Lab" in b)
    s, b = get("/static/chart.umd.js"); check("Charts library served", s == 200 and len(b) > 100000, f"{len(b)//1024} KB")
    for ep in ["overview", "scatter", "ipos", "models", "paytm", "sim", "h2"]:
        s, b = get("/api/" + ep); j = json.loads(b); check(f"API /api/{ep}", s == 200 and bool(j))
    s, j = post("/api/score", {"price": 2150, "size": 18300, "total": 1.89, "qib": 2.79, "nii": 0.24, "retail": 1.66})
    check("Score Paytm (expect HIGH risk, average > 70%)", s == 200 and j.get("avg", 0) > 0.7, f"average {j.get('avg')}")
    s, j = post("/api/score", {"price": 300, "size": 2000, "total": 85, "qib": 150, "nii": 120, "retail": 25})
    check("Score strong-demand IPO (expect LOW risk, average < 30%)", s == 200 and j.get("avg", 1) < 0.3, f"average {j.get('avg')}")
    rows = [{"company": "Weak IPO", "price": 500, "size": 1000, "total": 1.5, "qib": 2, "nii": 0.3, "retail": 1.2},
            {"company": "Strong IPO", "price": 500, "size": 1000, "total": 90, "qib": 120, "nii": 150, "retail": 30}]
    s, j = post("/api/batch", {"rows": rows}); check("Batch scoring of 2 IPOs (weak scores higher than strong)", s == 200 and j[0]["avg"] != j[1]["avg"] and max(j, key=lambda r: r["avg"])["company"] == "Weak IPO")
    s, b = get("/api/models"); m = json.loads(b); check("Model results available", bool(m), json.dumps(m)[:120] + " ...")
except Exception as e:
    check("Server reachable (is `python server.py` running and showing Ready?)", False, e)
print(f"\nSUMMARY: {sum(res)} of {len(res)} checks passed")
sys.exit(0 if all(res) else 1)
