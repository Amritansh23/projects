WRITER'S CRAMP — INTEGRATED RESEARCH WEBSITE
============================================

PROJECT CONTENTS
----------------
index.html                         Browser dashboard and interactive forms
server.py                          Local Python HTTP server and API
writers_cramp_FINAL_ML_MODEL.py    Original full analysis pipeline
writers cramp project.xlsx         Original questionnaire workbook (11 records)
writers_cramp_project_outputs/     Generated final workbook and all 9 PNG charts
Writers_Cramp_Final_Project_Report.pdf
research_reference/                Earlier reference workbook
analysis_run_log.txt               Original analysis run log
requirements.txt                   Python dependencies

RUN ON WINDOWS (POWERSHELL)
----------------------------
1. Extract the ZIP into a normal folder.
2. Open that folder in VS Code (or open PowerShell in that folder).
3. Install dependencies:

   python -m pip install -r requirements.txt

4. Start the local website and backend:

   python server.py

5. Open this URL in Chrome or Edge:

   http://127.0.0.1:8000

6. Stop the server with Ctrl+C in the terminal.

You do not need Node.js or npm.

OPTIONAL: REGENERATE THE ANALYSIS
---------------------------------
The generated analysis workbook and nine chart PNGs are already included.
If you change the original questionnaire workbook, run:

   python writers_cramp_FINAL_ML_MODEL.py

Then restart the website server.

WHAT IS CONNECTED
-----------------
- Dashboard summary and A/B/C group counts are read from the generated Excel workbook.
- Model comparison, cross-validation, regression, PCA, observed patterns and limitations
  are read from their corresponding workbook sheets.
- The chart gallery loads all nine PNG files through the backend.
- The A/B/C form calls /api/group and applies the exploratory grouping rules.
- The Logistic Regression demo calls /api/ml-estimate.
- /api/health reports whether the backend and demo model are ready.

IMPORTANT MODEL CLARIFICATION
-----------------------------
The A/B/C categories are rule-based exploratory research hypotheses:
A = onset below 25 + reported family history
B = onset below 25 + no reported family history + reported stress + prolonged/intensive writing
C = onset age 40 or above + no reported family history

The interactive Logistic Regression demo estimates the questionnaire's
self-reported family-history label (Yes/No). It does NOT diagnose Writer's Cramp
and does NOT classify patients into A/B/C. It is fitted on all available labelled
records (9 records) for a technical, in-sample demonstration. Its probabilities
are not validated clinical predictions.

RESEARCH LIMITATIONS AND RESPONSIBLE USE
----------------------------------------
- The dataset contains only 11 patient records, with missing questionnaire values.
- All records are cases; there is no healthy control group.
- Only 9 records have a known family-history label for the interactive demo.
- Family history and stress are self-reported; family history is not genetic testing.
- The A/B/C groups are hypotheses, not medically established subtypes.
- This observational sample cannot establish causation or population-level generalization.
- Very high model scores from this tiny dataset are unstable and must not be interpreted
  as clinical performance.
- This is a research/educational prototype, not a diagnostic or treatment tool.

PRIVACY
-------
The original workbook contains patient-level questionnaire information. The website
runs locally on 127.0.0.1 and does not intentionally upload the data. Keep the raw
workbook private. Do not publish the raw data, patient-level records, or this complete
project bundle without appropriate consent and privacy review.
