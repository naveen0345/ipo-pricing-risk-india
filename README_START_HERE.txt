==========================================================================
 IPO PRICING RISK PROJECT - A TO Z GUIDE (for Windows, no experience needed)
==========================================================================
What this does: it reads IPO data, trains 3 AI models (logistic regression,
random forest, XGBoost) on IPOs of 2021-2025, tests them on 2026 IPOs, checks
whether they would have flagged Paytm, and replays a "what if we had screened
IPOs" simulation. It saves all tables and charts for your final report.

Folder map
  config.py              settings (years, threshold). Rarely needs changing.
  01_prepare_data.py     cleans the data -> one table
  02_explore_data.py     tables + charts for the "Data Summary" chapter
  03_train_models.py     trains/tests the models, ROC curves, SHAP chart
  04_paytm_backtest.py   "would the model have flagged Paytm?"
  05_simulation.py       traditional vs AI-supported replay
  06_text_scores.py      (final stage) prospectus risk-language scores
  07_extended_models.py  (final stage) tests H2: do valuation/text help?
  run_all.py             runs steps 1-5 with ONE command
  data/                  your input files go here
  outputs/tables         result tables (CSV - open in Excel)
  outputs/figures        charts (PNG - paste into Word)

--------------------------------------------------------------------------
PART A - SET UP (one time, about 20 minutes)
--------------------------------------------------------------------------
STEP 1. Install Python
  - Go to https://www.python.org/downloads/ and download the latest Python 3.
  - Run the installer. IMPORTANT: tick the box "Add python.exe to PATH" at
    the bottom of the first screen, then click Install Now.

STEP 2. Put the project in a folder
  - Unzip ipo_project.zip, for example to  C:\ipo_project
  - Inside that folder you should see config.py, 01_prepare_data.py etc.

STEP 3. Open a terminal INSIDE that folder
  - Open the folder in File Explorer.
  - Click the address bar at the top, type  cmd  and press Enter.
    A black window opens. All commands below are typed there, then Enter.

STEP 4. Install the libraries (needs internet, takes a few minutes)
      pip install -r requirements.txt
  If it says 'pip is not recognized', Python was installed without PATH:
  reinstall it and tick the PATH box (Step 1).

STEP 5. Download the Kaggle dataset
  - Open  https://www.kaggle.com/datasets/karanammithul/ipo-data-india-2010-2025
  - Sign in (free), click Download. You get a ZIP. Unzip it.
  - You will see two Excel files. Copy ONLY the one with "Updated" in its
    name into  data\kaggle\   (inside the project folder).
  - The 2026 file (from Chittorgarh) is already in data\chittorgarh\ .
  - Write down for the references: dataset title, author's real name, year
    (shown on the Kaggle page) and the URL.

--------------------------------------------------------------------------
SHORTCUT: you already have ipo_dataset_2021_2026.csv (from the interim)?
--------------------------------------------------------------------------
  Put that CSV in  data\ready\  (no need to rename it). The program then uses
  it for 2021-2026 and skips the Kaggle column-matching problem.
  - It automatically drops 6 non-company rows (REITs/InvITs/"conglomerate"),
    so your counts will be ~456 IPOs (345 train, 111 test) - slightly
    different from the interim's 351. Mention this in the final report.
  - For a reliable Paytm back-test you ALSO need the Kaggle file in
    data\kaggle\ : the program then adds the 2010-2020 IPOs as history.
    (With only the ready file, step 4 prints a warning - only 47 earlier IPOs.)
  - Some company names in that CSV are cut off ("Gujarat Kidney & S...").
    That does not affect the models, but when filling valuation.csv or naming
    prospectus files, look up the full name (match by date and issue price).

--------------------------------------------------------------------------
PART B - GET THE RESULTS (5 minutes)
--------------------------------------------------------------------------
STEP 6. Run everything
      python run_all.py
  Wait until you see ALL DONE. The screen prints the main numbers as it goes.

  IF YOU SEE "Could not find columns for [...]":
    The program printed the real Kaggle column names. Open config.py in
    Notepad, find  MANUAL_MAP = {}  and type the right names, for example
      MANUAL_MAP = {"company": "IPO Name", "total_x": "Total Subscription"}
    Save, and run  python run_all.py  again.
  IF 01_prepare_data PRINTS THE "Column mapping used" LIST: read it. Each
    line must point to the sensible column (e.g. qib_x <- QIB). If one looks
    wrong, fix it in MANUAL_MAP the same way.

STEP 7. Check the data (VERY important, 10 minutes)
  Open data\processed\ipo_dataset.csv in Excel. Look up Paytm, Zomato
  (Eternal), Nykaa and PB Fintech. Compare issue price, listing price and
  subscription with NSE/BSE or Chittorgarh. Fix the source file if wrong.
  Also check the year table printed by step 1: ~60-110 IPOs per year, 2026
  should show 111 IPOs with 26 below issue price (23.4%).

--------------------------------------------------------------------------
PART C - WHAT EACH OUTPUT MEANS (use these in the report)
--------------------------------------------------------------------------
outputs/tables
  table_year_summary.csv        IPOs and loss rate per year
  table_subscription_band.csv   loss rate by total subscription (<3x ... >50x)
  table_nii_band.csv            same for non-institutional subscription
  table_descriptive_stats.csv   median/mean/min/max of each variable
  table_model_comparison.csv    AUC (higher = better, 0.5 = coin toss, 1 = perfect),
                                95% interval, precision, recall, F1 on 2026 IPOs
  table_shap_importance.csv     which variables drive the risk score
  table_paytm_backtest.csv      model's probability that Paytm lists below issue
  table_simulation.csv          traditional vs rule vs AI replay (teacher's
                                "VV important" comparison table)
  test_predictions.csv          each 2026 IPO with its predicted risk
outputs/figures
  fig1 loss rate by year | fig2 loss rate by subscription band
  fig3 subscription vs return (Paytm = star) | fig4 ROC curves
  fig5 SHAP importance | fig6 simulation
  (If your guide wants Tableau, load data\processed\ipo_dataset.csv into
   Tableau and rebuild fig1-3 and 6 there - same steps as for the interim.)

How to read results honestly
  - "Listed below issue" = listing (opening) price < issue price. This is
    the Kaggle data's measure. Your synopsis said first-day CLOSE; say in
    the report that the opening price is used because closing prices are not
    in the Kaggle file.
  - If the simple 5x rule scores about the same as the models, WRITE THAT.
    It is a finding, not a failure. Examiners trust honest reports.
  - The simulation is a replay of 2026 outcomes: it ignores allotment
    lottery, brokerage and tax. State this under the table.

--------------------------------------------------------------------------
PART D - FINAL-STAGE EXTRAS (this is what makes the final report stronger)
--------------------------------------------------------------------------
STEP 8. Valuation data (tests H2)
  - After step 6, open data\valuation_TEMPLATE.csv (120 biggest IPOs 2021-26).
  - For each company fill:
      price_to_sales = (issue price x shares after the IPO) / last full-year
                       revenue, both in Rs crore. Shares and revenue are in
                       the prospectus (RHP): "Capital Structure" and
                       "Summary of Financial Information". Screener.in
                       also shows revenue.
      loss_making    = 1 if the last full-year profit after tax was negative, else 0
      ofs_share_pct  = offer-for-sale amount / total issue size x 100
      source_note    = where you got it (e.g. "RHP p.52")
  - Do at least 40-60 rows. Start with loss-making and large IPOs.
  - Save as  data\valuation.csv  (File > Save As, name it exactly that, CSV).

STEP 9. Prospectus text (tests H2)
  - Download the RHP PDF of each IPO from https://www.sebi.gov.in
    (Filings > Public Issues) or the company's/merchant banker's site.
  - Put the PDFs in data\rhp\ and name each file after the company
    (paytm.pdf, zomato.pdf ...). Use the same names as in the dataset.
  - Run:   python 06_text_scores.py
  - Note: the word lists are our own simple lists - say so in the report.

STEP 10. Test H2
      python 07_extended_models.py
  It compares "demand only" against "demand + valuation/text" and writes
  outputs\tables\table_H2_extended_models.csv. If the second is not clearly
  better, report H2 as not supported on this sample.

--------------------------------------------------------------------------
PART E - WRITING THE FINAL REPORT (map)
--------------------------------------------------------------------------
  Executive summary      key numbers from table_model_comparison, paytm, simulation
  Introduction           Paytm story, business problem, objectives, RQs, H1-H3
  Literature review      the 11 papers (reuse from the interim)
  Data and methodology   Kaggle 2021-25 train, Chittorgarh 2026 test, features,
                         3 models, AUC, SHAP, time-based split, rule baseline
  Results                tables/figures from outputs/
  Paytm case study       table_paytm_backtest + demand profile + valuation story
  AI screen simulation   table_simulation + fig6
  Conclusions, recommendations (investors, bankers, regulators), limitations,
  future work, references, appendix (code listing, data dictionary)

Ask Claude to build the Word/PDF report once you have the outputs: send the
outputs folder (or the tables) and your final-report guidelines.

--------------------------------------------------------------------------
TROUBLESHOOTING
--------------------------------------------------------------------------
  'python' is not recognized      -> reinstall Python, tick "Add to PATH".
  ModuleNotFoundError: xxx        -> run  pip install xxx
  Paytm not found                 -> in ipo_dataset.csv search "One97"; if the
                                     name differs, edit the name in 04 (line 7).
  Models take long / XGBoost error-> run  pip install --upgrade xgboost
  Any other error                 -> copy the LAST 15 lines of the red text and
                                     send them to Claude.
