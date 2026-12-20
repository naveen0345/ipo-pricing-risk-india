"""STEP 6 (final-stage feature): turn each prospectus (RHP) into simple 'risk-language' scores.
Put one file per IPO in data/rhp/ named like the company, e.g.  paytm.pdf , zomato.txt
Output: data/processed/text_scores.csv  (one row per file)
The word lists are our own short lists (not an official dictionary) - say so in the report."""
import re
import pandas as pd
import config
from common import company_key

LEX = {
    "negative":    ["loss", "losses", "adverse", "decline", "default", "penalty", "fraud", "failure", "impair", "deficit", "negative", "litigation", "dispute"],
    "uncertainty": ["may", "might", "could", "uncertain", "uncertainty", "depend", "dependent", "unpredictable", "volatile", "fluctuate", "risk", "risks"],
    "going_loss":  ["net loss", "history of losses", "incurred losses", "negative cash flow", "not been profitable", "never been profitable"],
    "regulatory":  ["rbi", "sebi", "license", "licence", "regulatory", "regulation", "compliance", "penalties", "investigation", "show cause"],
}

def read_text(path):
    if path.suffix.lower() == ".txt":
        return path.read_text(errors="ignore")
    from pypdf import PdfReader
    r = PdfReader(str(path))
    return "\n".join((p.extract_text() or "") for p in r.pages)

def risk_section(text):
    """Cut out the 'RISK FACTORS' part if we can find it; otherwise use the whole text."""
    hits = [m.start() for m in re.finditer(r"SECTION\s+II\s*[-–:]?\s*RISK FACTORS|\nRISK FACTORS\n", text)]
    if hits:
        start = hits[-1] if len(hits) > 1 else hits[0]
        end = text.find("SECTION III", start)
        return text[start: end if end > start else start + 400000]
    return text

rows = []
files = [f for f in config.RHP_DIR.iterdir() if f.suffix.lower() in (".pdf", ".txt")]
if not files:
    raise SystemExit("No files in data/rhp/. Put prospectus PDFs or .txt files there (README step 8).")
for f in files:
    t = risk_section(read_text(f)).lower()
    words = re.findall(r"[a-z']+", t); n = max(len(words), 1)
    row = {"file": f.name, "company_key": company_key(f.stem), "risk_words": n}
    for name, terms in LEX.items():
        c = sum(len(re.findall(r"\b" + re.escape(w) + r"\b", t)) for w in terms)
        row[f"{name}_per_1000"] = round(c / n * 1000, 2)
    rows.append(row)
out = pd.DataFrame(rows); out.to_csv(config.TEXT_SCORES_FILE, index=False)
print(out.to_string(index=False)); print("\nSaved", config.TEXT_SCORES_FILE)
