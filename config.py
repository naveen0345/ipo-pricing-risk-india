"""One place for all settings. Change things here, not inside the scripts."""
from pathlib import Path

ROOT = Path(__file__).parent
KAGGLE_DIR = ROOT / "data" / "kaggle"            # put the Kaggle .xlsx / .csv here
CHITTORGARH_FILE = ROOT / "data" / "chittorgarh" / "ipo_2026_chittorgarh.csv"
READY_DIR = ROOT / "data" / "ready"            # OR put a ready-made ipo_dataset_2021_2026.csv here (skips Kaggle)
EXCLUDE_TRUSTS = True                           # drop REITs / InvITs (not operating companies)
PROCESSED = ROOT / "data" / "processed" / "ipo_dataset.csv"
VALUATION_FILE = ROOT / "data" / "valuation.csv"  # you fill this (see README step 9)
TEXT_SCORES_FILE = ROOT / "data" / "processed" / "text_scores.csv"
RHP_DIR = ROOT / "data" / "rhp"                   # prospectus PDFs / txt files
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"

TRAIN_YEARS = (2021, 2025)    # models learn from IPOs listed in these years
TEST_YEAR = 2026              # models are tested on this year (never seen in training)
RULE_THRESHOLD_X = 5          # simple rule: skip an IPO if total subscription < this many times
RANDOM_STATE = 42

# If the Kaggle column names are not detected correctly, write the right names here.
# Example: MANUAL_MAP = {"company": "IPO Name", "total_x": "Total Subscription"}
MANUAL_MAP = {}

BASE_FEATURES = ["ln_issue_size", "ln_issue_price", "ln_total_x", "ln_qib_x", "ln_nii_x", "ln_retail_x"]
