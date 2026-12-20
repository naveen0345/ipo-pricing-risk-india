# Why Do Some IPOs Fail on Listing? An AI-Based Analysis of IPO Pricing Risk in India

Capstone project, Online MBA (Elective: Artificial Intelligence), with **Paytm (One97 Communications)** as the anchor case.

## What this project does
Most Indian IPOs list above their issue price, but some list below it. This project asks whether the warning signs were visible when bidding closed, and whether simple AI models can turn them into a usable screen.

- **Target:** the IPO lists *below* its issue price (listing/opening price < issue price).
- **Data:** 456 mainboard IPOs listed 2021–2026. Models are trained on 2021–2025 (345 IPOs) and tested out of time on 2026 (111 IPOs, 26 losses).
- **Models:** logistic regression, random forest, XGBoost, compared with a simple rule (skip if total subscription is under 5x). SHAP is used for explanation.
- **Paytm back-test:** models trained only on IPOs listed before 18 Nov 2021 are applied to Paytm.
- **Extra test (H2):** valuation (price-to-sales, loss-making, offer-for-sale share) and prospectus risk-text features for 29 IPOs.
- **Simulation:** replay of 2026 IPOs with and without the AI screen.
- **Web app:** the *IPO Pricing-Risk Lab*, a local app to score IPOs.

## Main findings
| Result | Value |
|---|---|
| Loss rate when total subscription < 3x / > 50x | 50% / 2% |
| ROC-AUC on 2026 test: logistic / random forest / XGBoost / 5x rule | 0.81 / 0.76 / 0.75 / 0.82 |
| Paytm back-test loss probability (LR / RF / XGB) | 0.93 / 0.87 / 0.89 |
| Valuation and text features add value (H2) | Not supported on 29 IPOs (small sample) |
| Simulated loss rate among applications, 2026 | 23.4% (apply to all) vs 5.5% (logistic screen) |

The AI models perform about as well as the simple 5x rule, not better. Simulation results are replays of past outcomes, ignore allotment, and are not investment advice.

## Project structure
```
01_prepare_data.py ... 07_extended_models.py   analysis steps, run in order
run_all.py                                      runs the steps in sequence
config.py, common.py                            settings and shared code
data/                                           input data (processed, valuation, text scores)
outputs/                                        figures and tables produced by the scripts
server.py, webapp/                              the web app (Python server + single-page front end)
test_app.py                                     automatic test for the web app (13 checks)
```

## How to run (Windows, Python 3.11)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python run_all.py          # reproduces tables and figures
python server.py           # starts the web app, wait for "Ready."
```
Open http://localhost:8000. In a second terminal (with the environment activated) run `python test_app.py`; it should report 13 of 13 checks passed.

## Data sources
- Kaggle: *IPO Data India 2010–2026 (Updated)* by karanammithul (training data).
- IPOMatrix.com / Chittorgarh.com: 2026 IPO subscription and listing details (downloaded 3 Dec 2026).
- Offer documents (red herring prospectuses) filed with SEBI, for the 29-IPO valuation and text features.

Data belong to their original owners; please check the source terms before reuse.

## Limitations
- Only 26 loss-making IPOs in the test year, so model differences are within sampling error.
- The two data sources were not reconciled company by company.
- The target uses the listing price, not the first-day close (the training data has no closing prices).
- The 29-IPO prospectus sample is small, not random, and uses simple word lists.
- XGBoost results can differ slightly between software versions.
- Scores are for ranking and are not calibrated probabilities.

## AI assistance
An AI assistant (Claude, by Anthropic) supported data preparation, coding, analysis and drafting. The author reviewed the outputs and is responsible for the conclusions.

## Author
Naveen Kumar N, Online MBA, JAIN (Deemed-to-be University). December 2026.

*Academic project. Not investment advice.*
