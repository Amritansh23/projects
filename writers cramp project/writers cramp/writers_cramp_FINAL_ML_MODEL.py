# ============================================================
# WRITER'S CRAMP - COMPLETE ML RESEARCH ANALYSIS
# ============================================================
# Research focus:
#   Explore patterns associated with the development/onset,
#   progression, affected regions and reported relief in
#   Writer's Cramp using Machine Learning and data analysis.
#
# IMPORTANT:
#   This project does NOT diagnose Writer's Cramp.
#   The A/B/C groups are exploratory research hypotheses.
#   Stress, writing exposure and family history are NOT treated
#   as medically proven causes.
#
# Current hypothesis framework:
#   A = Young (<25) + reported family history
#   B = Young (<25) + no reported family history
#       + stress + prolonged + intensive writing before onset
#   C = Older (>=40) + no reported family history
#
# Input:
#   writers cramp project.xlsx
#   Sheet1
#
# Output:
#   writers_cramp_project_outputs/
#       writers_cramp_FINAL_complete_ML_analysis.xlsx
#       charts/*.png
#
# Required packages:
#   pandas numpy matplotlib openpyxl scikit-learn
#
# Install if needed:
#   python -m pip install pandas numpy matplotlib openpyxl scikit-learn
# ============================================================

from pathlib import Path
import re
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.chart import BarChart, Reference
from openpyxl.utils import get_column_letter

from sklearn.model_selection import (
    train_test_split, LeaveOneOut, cross_val_score,
    StratifiedKFold, KFold
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, mean_absolute_error,
    mean_squared_error, r2_score
)

# ============================================================
# 1. FILE SETTINGS
# ============================================================

INPUT_FILE = Path("writers cramp project.xlsx")
RAW_SHEET = "Sheet1"
OUTPUT_DIR = Path("writers_cramp_project_outputs")
CHART_DIR = OUTPUT_DIR / "charts"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_XLSX = OUTPUT_DIR / "writers_cramp_FINAL_complete_ML_analysis.xlsx"

# ============================================================
# 2. HELPERS
# ============================================================

def clean_col_name(x):
    x = str(x).strip()
    x = re.sub(r"\s+", " ", x)
    return x

def unique_columns(columns):
    """Make column names unique so sklearn/pandas never receives
    duplicate names such as age_of_onset_numeric twice."""
    seen = {}
    result = []
    for col in columns:
        col = clean_col_name(col)
        if col not in seen:
            seen[col] = 0
            result.append(col)
        else:
            seen[col] += 1
            result.append(f"{col}__duplicate_{seen[col]}")
    return result

def norm_text(x):
    if pd.isna(x):
        return ""
    return str(x).strip().lower()

def yes_no_unknown(x):
    s = norm_text(x)
    if not s:
        return np.nan
    if any(k in s for k in ["yes", "y", "true"]):
        return 1
    if any(k in s for k in ["no", "n", "false"]):
        return 0
    return np.nan

def stress_binary(x):
    s = norm_text(x)
    if not s:
        return np.nan
    if "stress" in s:
        return 1
    if s in ["normal", "no", "none"]:
        return 0
    return np.nan

def family_binary(x):
    s = norm_text(x)
    if not s:
        return np.nan
    if any(k in s for k in ["yes", "from father", "from mother", "family"]):
        return 1
    if any(k in s for k in ["no", "don't", "dont"]):
        return 0
    return np.nan

def parse_age(x):
    if pd.isna(x):
        return np.nan
    m = re.search(r"\d+(?:\.\d+)?", str(x))
    return float(m.group()) if m else np.nan

def parse_hours(text):
    s = norm_text(text)
    if not s:
        return np.nan
    # e.g. "4 hour", "~10 hours", "3hr"
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:hour|hours|hr|hrs)", s)
    if m:
        return float(m.group(1))
    return np.nan

def writing_exposure_binary(x):
    """Reported substantial/prolonged/intensive writing before first
    difficulty. This is derived from the questionnaire wording,
    not from a medical diagnosis."""
    s = norm_text(x)
    if not s:
        return np.nan
    if any(k in s for k in ["yes", "3hr", "3 hr", "4 hour", "10 hour",
                            "sample paper", "exam"]):
        return 1
    if any(k in s for k in ["no", "no data", "don't know", "dont know"]):
        return 0
    return np.nan

def symptom_binary(series, keywords):
    values = []
    for x in series:
        s = norm_text(x)
        if not s:
            values.append(np.nan)
        else:
            values.append(int(any(k in s for k in keywords)))
    return pd.Series(values, index=series.index)

def safe_pct(n, d):
    return round(100.0 * n / d, 1) if d else np.nan

def fmt_pct(x):
    return "N/A" if pd.isna(x) else f"{x:.1f}%"

def metric_row(name, y_true, y_pred, y_prob=None, note=""):
    row = {
        "Model": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC_AUC": np.nan,
        "Test_N": len(y_true),
        "Note": note
    }
    if y_prob is not None and len(np.unique(y_true)) == 2:
        try:
            row["ROC_AUC"] = roc_auc_score(y_true, y_prob)
        except Exception:
            pass
    return row

# ============================================================
# 3. READ RAW DATA
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_FILE.resolve()}\n"
        f"Put 'writers cramp project.xlsx' in the same folder as this script."
    )

raw_df = pd.read_excel(INPUT_FILE, sheet_name=RAW_SHEET)

# Prevent duplicate column-label errors.
raw_df.columns = unique_columns(raw_df.columns)

print("\n" + "=" * 78)
print("WRITER'S CRAMP - COMPLETE MACHINE LEARNING RESEARCH ANALYSIS")
print("=" * 78)

print(f"\n1. DATASET")
print(f"   Input file : {INPUT_FILE}")
print(f"   Sheet      : {RAW_SHEET}")
print(f"   Patients   : {len(raw_df)}")
print(f"   Columns    : {len(raw_df.columns)}")

# Rename only known raw columns.
rename_map = {}
for c in raw_df.columns:
    n = norm_text(c)
    if n.startswith("patien"):
        rename_map[c] = "patient_id"
    elif "age of onset" in n:
        rename_map[c] = "age_of_onset"
    elif n == "current age":
        rename_map[c] = "current_age"
    elif n == "genetic":
        rename_map[c] = "family_history"
    elif "mental condition" in n:
        rename_map[c] = "mental_condition"
    elif "write a lot" in n:
        rename_map[c] = "writing_before_onset"
    elif "lost wrighting skills" in n:
        rename_map[c] = "writing_skill_loss"
    elif "spread to other parts" in n:
        rename_map[c] = "spread_other_parts"
    elif "problem in other activities" in n:
        rename_map[c] = "other_activity_problem"
    elif "taken botox" in n:
        rename_map[c] = "botox_taken"
    elif "releif after taking botox" in n:
        rename_map[c] = "botox_relief"
    elif "parts which get affected" in n:
        rename_map[c] = "affected_parts"
    elif "how they feel while writing" in n:
        rename_map[c] = "writing_feeling"
    elif "switching writing posture" in n:
        rename_map[c] = "posture_grip_help"
    elif "wright now condition" in n:
        rename_map[c] = "current_condition"
    elif "condition when first time" in n:
        rename_map[c] = "initial_condition"
    elif "situation before" in n:
        rename_map[c] = "situation_before"
    elif n == "duration":
        rename_map[c] = "duration"
    elif n == "break":
        rename_map[c] = "break"
    elif "situation after" in n:
        rename_map[c] = "situation_after"
    elif n == "profession":
        rename_map[c] = "profession"
    elif n == "gender":
        rename_map[c] = "gender"

df = raw_df.rename(columns=rename_map).copy()

# If duplicate canonical names somehow remain, keep first.
df = df.loc[:, ~df.columns.duplicated()].copy()

# Ensure patient ID exists.
if "patient_id" not in df.columns:
    df.insert(0, "patient_id", [f"P{i+1}" for i in range(len(df))])

# ============================================================
# 4. DERIVED FEATURES
# ============================================================

df["age_of_onset_numeric"] = df["age_of_onset"].apply(parse_age)
df["current_age_numeric"] = df["current_age"].apply(parse_age)

df["reported_family_history_binary"] = df["family_history"].apply(family_binary)
df["stress_reported_binary"] = df["mental_condition"].apply(stress_binary)
df["prolonged_intensive_writing_binary"] = (
    df["writing_before_onset"].apply(writing_exposure_binary)
)

# Use BOTH explicit duration and questionnaire wording where available.
duration_hours = df["duration"].apply(parse_hours) if "duration" in df.columns else pd.Series(np.nan, index=df.index)
situation_hours = df["situation_before"].apply(parse_hours) if "situation_before" in df.columns else pd.Series(np.nan, index=df.index)

df["reported_writing_hours_before_onset"] = duration_hours.combine_first(situation_hours)

# If the questionnaire explicitly says "yes" to writing a lot, preserve it.
# This is reported substantial writing exposure; it is not a measured
# physiological intensity variable.
df["stress_and_prolonged_intensive_writing"] = np.where(
    (df["stress_reported_binary"] == 1) &
    (df["prolonged_intensive_writing_binary"] == 1),
    1,
    np.where(
        df["stress_reported_binary"].isna() |
        df["prolonged_intensive_writing_binary"].isna(),
        np.nan,
        0
    )
)

df["duration_since_onset_years"] = (
    df["current_age_numeric"] - df["age_of_onset_numeric"]
)

df["writing_skill_loss_instant_binary"] = df["writing_skill_loss"].apply(
    lambda x: 1 if "instant" in norm_text(x) else (
        0 if "slow" in norm_text(x) else np.nan
    )
)

df["spread_binary"] = df["spread_other_parts"].apply(yes_no_unknown)
df["other_activity_binary"] = df["other_activity_problem"].apply(yes_no_unknown)
df["botox_taken_binary"] = df["botox_taken"].apply(yes_no_unknown)
df["posture_grip_help_binary"] = df["posture_grip_help"].apply(
    lambda x: 1 if "yes" in norm_text(x) or "help" in norm_text(x)
    else (0 if "no" in norm_text(x) else np.nan)
)

# Symptom features.
df["pain_binary"] = symptom_binary(
    df["writing_feeling"] if "writing_feeling" in df else pd.Series("", index=df.index),
    ["pain", "strong pain", "brutal pain"]
)

# Combine all useful free-text symptom sources.
symptom_text = (
    df.get("writing_feeling", pd.Series("", index=df.index)).fillna("").astype(str)
    + " "
    + df.get("affected_parts", pd.Series("", index=df.index)).fillna("").astype(str)
    + " "
    + df.get("initial_condition", pd.Series("", index=df.index)).fillna("").astype(str)
    + " "
    + df.get("current_condition", pd.Series("", index=df.index)).fillna("").astype(str)
)

df["pain_binary"] = symptom_binary(symptom_text, ["pain", "painful", "strong pain", "brutal pain"])
df["tightness_binary"] = symptom_binary(
    symptom_text, ["tight", "tightness", "tightening", "tensed", "tense"]
)
df["tremor_shivering_binary"] = symptom_binary(
    symptom_text, ["shiver", "shivering", "shiverred", "tremor", "trembling"]
)
df["twisting_bending_tilting_binary"] = symptom_binary(
    symptom_text, ["twist", "twisted", "bent", "bend", "tilt", "tilt"]
)
df["typing_problem_binary"] = symptom_binary(
    symptom_text, ["typing", "type"]
)

# ============================================================
# 5. A/B/C HYPOTHESIS GROUPING
# ============================================================

def assign_abc(row):
    age = row["age_of_onset_numeric"]
    family = row["reported_family_history_binary"]
    stress = row["stress_reported_binary"]
    writing = row["prolonged_intensive_writing_binary"]

    # A: younger + reported family history
    if pd.notna(age) and age < 25 and family == 1:
        return "A: Young + Family History"

    # B: ALL conditions are required.
    # This is deliberately AND, not OR.
    if (
        pd.notna(age) and age < 25 and
        family == 0 and
        stress == 1 and
        writing == 1
    ):
        return (
            "B: Young + No Family History + "
            "Stress + Prolonged + Intensive Writing"
        )

    # C: older + no reported family history.
    # Onset characteristics are analyzed afterward.
    if pd.notna(age) and age >= 40 and family == 0:
        return "C: Older + No Family History"

    return "Other / Unknown"

df["hypothesis_group"] = df.apply(assign_abc, axis=1)

ABC_ORDER = [
    "A: Young + Family History",
    "B: Young + No Family History + Stress + Prolonged + Intensive Writing",
    "C: Older + No Family History",
    "Other / Unknown"
]

# ============================================================
# 6. DATA CLEANING / DERIVED DATA
# ============================================================

cleaned_cols = [
    "patient_id",
    "age_of_onset_numeric",
    "current_age_numeric",
    "duration_since_onset_years",
    "reported_family_history_binary",
    "stress_reported_binary",
    "prolonged_intensive_writing_binary",
    "reported_writing_hours_before_onset",
    "stress_and_prolonged_intensive_writing",
    "writing_skill_loss_instant_binary",
    "spread_binary",
    "other_activity_binary",
    "botox_taken_binary",
    "posture_grip_help_binary",
    "pain_binary",
    "tightness_binary",
    "tremor_shivering_binary",
    "twisting_bending_tilting_binary",
    "typing_problem_binary",
    "hypothesis_group"
]
cleaned_cols = [c for c in cleaned_cols if c in df.columns]

cleaned_df = df[cleaned_cols].copy()

# ============================================================
# 7. A/B/C SUMMARY
# ============================================================

abc_rows = []
for group in ABC_ORDER:
    g = df[df["hypothesis_group"] == group]
    ages = g["age_of_onset_numeric"].dropna()

    abc_rows.append({
        "Group": group,
        "N": len(g),
        "Mean_Age_of_Onset": ages.mean() if len(ages) else np.nan,
        "Median_Age_of_Onset": ages.median() if len(ages) else np.nan,
        "Stress_N": int((g["stress_reported_binary"] == 1).sum()),
        "Stress_%": safe_pct(
            int((g["stress_reported_binary"] == 1).sum()),
            int(g["stress_reported_binary"].notna().sum())
        ),
        "Prolonged_Intensive_Writing_N": int(
            (g["prolonged_intensive_writing_binary"] == 1).sum()
        ),
        "Prolonged_Intensive_Writing_%": safe_pct(
            int((g["prolonged_intensive_writing_binary"] == 1).sum()),
            int(g["prolonged_intensive_writing_binary"].notna().sum())
        ),
        "Pain_%": safe_pct(
            int((g["pain_binary"] == 1).sum()),
            int(g["pain_binary"].notna().sum())
        ),
        "Tightness_%": safe_pct(
            int((g["tightness_binary"] == 1).sum()),
            int(g["tightness_binary"].notna().sum())
        ),
        "Tremor_Shivering_%": safe_pct(
            int((g["tremor_shivering_binary"] == 1).sum()),
            int(g["tremor_shivering_binary"].notna().sum())
        ),
        "Twisting_Bending_Tilting_%": safe_pct(
            int((g["twisting_bending_tilting_binary"] == 1).sum()),
            int(g["twisting_bending_tilting_binary"].notna().sum())
        ),
        "Spread_%": safe_pct(
            int((g["spread_binary"] == 1).sum()),
            int(g["spread_binary"].notna().sum())
        ),
        "Posture_Grip_Help_%": safe_pct(
            int((g["posture_grip_help_binary"] == 1).sum()),
            int(g["posture_grip_help_binary"].notna().sum())
        )
    })

abc_summary = pd.DataFrame(abc_rows)

# ============================================================
# 8. PATIENT MEMBERSHIP
# ============================================================

abc_membership = (
    df[["patient_id", "age_of_onset_numeric",
        "reported_family_history_binary",
        "stress_reported_binary",
        "prolonged_intensive_writing_binary",
        "hypothesis_group"]]
    .copy()
)

# ============================================================
# 9. DETAILED GROUP COMPARISON
# ============================================================

comparison_features = {
    "Stress": "stress_reported_binary",
    "Prolonged + intensive writing": "prolonged_intensive_writing_binary",
    "Stress + prolonged + intensive writing": "stress_and_prolonged_intensive_writing",
    "Pain": "pain_binary",
    "Muscle tightness": "tightness_binary",
    "Tremor / shivering": "tremor_shivering_binary",
    "Twisting / bending / tilting": "twisting_bending_tilting_binary",
    "Spread to other parts": "spread_binary",
    "Other activity problem": "other_activity_binary",
    "Posture / grip helps": "posture_grip_help_binary"
}

comparison_rows = []
for label, col in comparison_features.items():
    for group in ABC_ORDER:
        g = df[df["hypothesis_group"] == group]
        available = int(g[col].notna().sum())
        positive = int((g[col] == 1).sum())
        comparison_rows.append({
            "Feature": label,
            "Group": group,
            "Positive_N": positive,
            "Available_N": available,
            "Positive_%": safe_pct(positive, available)
        })

group_comparison = pd.DataFrame(comparison_rows)

# ============================================================
# 10. KEY OBSERVED DATA PATTERNS
# ============================================================

young_nf = df[
    (df["age_of_onset_numeric"] < 25) &
    (df["reported_family_history_binary"] == 0)
]

young_nf_n = len(young_nf)
young_stress_n = int((young_nf["stress_reported_binary"] == 1).sum())
young_write_n = int((young_nf["prolonged_intensive_writing_binary"] == 1).sum())
young_both_n = int((young_nf["stress_and_prolonged_intensive_writing"] == 1).sum())

group_b = df[df["hypothesis_group"] == ABC_ORDER[1]]
group_c = df[df["hypothesis_group"] == ABC_ORDER[2]]

key_pattern_rows = [
    {
        "Observation": "Young + no reported family history: stress",
        "N": young_stress_n,
        "Denominator": int(young_nf["stress_reported_binary"].notna().sum()),
        "Percentage": safe_pct(
            young_stress_n,
            int(young_nf["stress_reported_binary"].notna().sum())
        ),
        "Interpretation": "Descriptive observation only."
    },
    {
        "Observation": "Young + no reported family history: prolonged + intensive writing",
        "N": young_write_n,
        "Denominator": int(young_nf["prolonged_intensive_writing_binary"].notna().sum()),
        "Percentage": safe_pct(
            young_write_n,
            int(young_nf["prolonged_intensive_writing_binary"].notna().sum())
        ),
        "Interpretation": "Descriptive observation only."
    },
    {
        "Observation": "Young + no family history: stress AND prolonged + intensive writing",
        "N": young_both_n,
        "Denominator": young_nf_n,
        "Percentage": safe_pct(young_both_n, young_nf_n),
        "Interpretation": "Exploratory association; not proof of causation."
    }
]

# Compare Group B and C symptoms.
for label, col in {
    "Pain": "pain_binary",
    "Muscle tightness": "tightness_binary",
    "Tremor / shivering": "tremor_shivering_binary",
    "Twisting / bending / tilting": "twisting_bending_tilting_binary",
    "Spread": "spread_binary"
}.items():
    b_avail = int(group_b[col].notna().sum())
    c_avail = int(group_c[col].notna().sum())
    b_pct = safe_pct(int((group_b[col] == 1).sum()), b_avail)
    c_pct = safe_pct(int((group_c[col] == 1).sum()), c_avail)
    key_pattern_rows.append({
        "Observation": f"Group B vs Group C: {label}",
        "N": np.nan,
        "Denominator": np.nan,
        "Percentage": np.nan,
        "Interpretation": f"B={fmt_pct(b_pct)} vs C={fmt_pct(c_pct)}; descriptive comparison only."
    })

key_patterns = pd.DataFrame(key_pattern_rows)

# ============================================================
# 11. CHARTS FROM ACTUAL EXCEL DATA
# ============================================================

chart_files = []

def save_bar(labels, values, title, ylabel, filename):
    plt.figure(figsize=(10, 6))
    plt.bar(labels, values)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    path = CHART_DIR / filename
    plt.savefig(path, dpi=160)
    plt.close()
    chart_files.append(path)
    return path

# A/B/C distribution
counts = df["hypothesis_group"].value_counts().reindex(ABC_ORDER, fill_value=0)
save_bar(
    ["A", "B", "C", "Other"],
    counts.tolist(),
    "A/B/C Hypothesis Group Distribution",
    "Number of patients",
    "01_ABC_group_distribution.png"
)

# A/B/C age
mean_age = abc_summary["Mean_Age_of_Onset"].fillna(0).tolist()
save_bar(
    ["A", "B", "C", "Other"],
    mean_age,
    "Mean Age of Onset by A/B/C Group",
    "Mean age",
    "02_ABC_mean_age.png"
)

# Group B defining factors
save_bar(
    ["Stress", "Prolonged + intensive writing", "Both"],
    [young_stress_n, young_write_n, young_both_n],
    "Young No-Family-History Pattern Before Onset",
    "Number of patients",
    "03_young_stress_writing_pattern.png"
)

# Symptoms by B and C
symptom_labels = ["Pain", "Tightness", "Tremor/Shivering", "Twisting/Bending"]
b_vals = [
    safe_pct(int((group_b["pain_binary"] == 1).sum()), int(group_b["pain_binary"].notna().sum())),
    safe_pct(int((group_b["tightness_binary"] == 1).sum()), int(group_b["tightness_binary"].notna().sum())),
    safe_pct(int((group_b["tremor_shivering_binary"] == 1).sum()), int(group_b["tremor_shivering_binary"].notna().sum())),
    safe_pct(int((group_b["twisting_bending_tilting_binary"] == 1).sum()), int(group_b["twisting_bending_tilting_binary"].notna().sum()))
]
c_vals = [
    safe_pct(int((group_c["pain_binary"] == 1).sum()), int(group_c["pain_binary"].notna().sum())),
    safe_pct(int((group_c["tightness_binary"] == 1).sum()), int(group_c["tightness_binary"].notna().sum())),
    safe_pct(int((group_c["tremor_shivering_binary"] == 1).sum()), int(group_c["tremor_shivering_binary"].notna().sum())),
    safe_pct(int((group_c["twisting_bending_tilting_binary"] == 1).sum()), int(group_c["twisting_bending_tilting_binary"].notna().sum()))
]

x = np.arange(len(symptom_labels))
width = 0.35
plt.figure(figsize=(11, 6))
plt.bar(x - width/2, b_vals, width, label="Group B")
plt.bar(x + width/2, c_vals, width, label="Group C")
plt.xticks(x, symptom_labels, rotation=20, ha="right")
plt.ylabel("Percentage (%)")
plt.title("Exploratory Symptom Comparison: Group B vs Group C")
plt.legend()
plt.tight_layout()
path = CHART_DIR / "04_B_vs_C_symptoms.png"
plt.savefig(path, dpi=160)
plt.close()
chart_files.append(path)

# Stress by group
stress_vals = abc_summary["Stress_%"].fillna(0).tolist()
save_bar(
    ["A", "B", "C", "Other"],
    stress_vals,
    "Reported Stress by A/B/C Group",
    "Percentage (%)",
    "05_ABC_stress.png"
)

# Writing by group
writing_vals = abc_summary["Prolonged_Intensive_Writing_%"].fillna(0).tolist()
save_bar(
    ["A", "B", "C", "Other"],
    writing_vals,
    "Reported Prolonged + Intensive Writing by A/B/C Group",
    "Percentage (%)",
    "06_ABC_writing.png"
)

# Spread
spread_vals = abc_summary["Spread_%"].fillna(0).tolist()
save_bar(
    ["A", "B", "C", "Other"],
    spread_vals,
    "Reported Spread to Other Parts by A/B/C Group",
    "Percentage (%)",
    "07_ABC_spread.png"
)

# Posture/grip
posture_vals = abc_summary["Posture_Grip_Help_%"].fillna(0).tolist()
save_bar(
    ["A", "B", "C", "Other"],
    posture_vals,
    "Reported Help from Changing Posture / Pen Grip",
    "Percentage (%)",
    "08_ABC_posture_grip.png"
)

# ============================================================
# 12. MACHINE LEARNING DATASET
# ============================================================

# The ML classification demonstration predicts reported family history.
# This is NOT a Writer's Cramp diagnosis.
#
# Features are chosen from questionnaire-derived variables.
feature_cols = [
    "age_of_onset_numeric",
    "current_age_numeric",
    "duration_since_onset_years",
    "stress_reported_binary",
    "prolonged_intensive_writing_binary",
    "stress_and_prolonged_intensive_writing",
    "writing_skill_loss_instant_binary",
    "spread_binary",
    "other_activity_binary",
    "botox_taken_binary",
    "posture_grip_help_binary",
    "pain_binary",
    "tightness_binary",
    "tremor_shivering_binary",
    "twisting_bending_tilting_binary",
    "typing_problem_binary"
]
feature_cols = [c for c in feature_cols if c in df.columns]

ml_df = df[feature_cols + ["reported_family_history_binary", "patient_id"]].copy()
ml_df = ml_df.dropna(subset=["reported_family_history_binary"])

X = ml_df[feature_cols].copy()
y = ml_df["reported_family_history_binary"].astype(int).copy()

# Remove columns that are entirely missing.
X = X.dropna(axis=1, how="all")
feature_cols = list(X.columns)

# Need both classes.
classification_results = []
classification_predictions = []
classification_coefficients = []

if len(y) >= 6 and y.nunique() == 2:
    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X, y, ml_df["patient_id"],
        test_size=0.30,
        random_state=42,
        stratify=y
    )

    models = {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=5000))
        ]),
        "Logistic Regression + L1": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                penalty="l1", solver="liblinear", max_iter=5000
            ))
        ]),
        "Logistic Regression + L2": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                penalty="l2", solver="liblinear", max_iter=5000
            ))
        ]),
        "SVM Linear": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="linear", probability=True, random_state=42))
        ]),
        "SVM RBF Kernel": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="rbf", probability=True, random_state=42))
        ]),
        "Naive Bayes": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", GaussianNB())
        ]),
        "Decision Tree": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DecisionTreeClassifier(
                max_depth=3, random_state=42
            ))
        ]),
        "Polynomial Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("model", LogisticRegression(max_iter=5000))
        ]),
        "Neural Network (MLP)": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", MLPClassifier(
                hidden_layer_sizes=(8, 4),
                activation="relu",
                solver="lbfgs",
                max_iter=3000,
                random_state=42
            ))
        ])
    }

    for name, model in models.items():
        try:
            model.fit(X_train, y_train)
            pred = model.predict(X_test)

            prob = None
            if hasattr(model, "predict_proba"):
                prob = model.predict_proba(X_test)[:, 1]
            elif hasattr(model, "decision_function"):
                prob = model.decision_function(X_test)

            row = metric_row(name, y_test, pred, prob)
            classification_results.append(row)

            for pid, actual, prediction in zip(id_test, y_test, pred):
                classification_predictions.append({
                    "Model": name,
                    "Patient": pid,
                    "Actual_Family_History": actual,
                    "Predicted_Family_History": prediction,
                    "Correct": int(actual == prediction)
                })

            # Extract coefficients where meaningful.
            estimator = model.named_steps["model"]
            if hasattr(estimator, "coef_"):
                coefs = estimator.coef_.ravel()
                for i, value in enumerate(coefs[:len(feature_cols)]):
                    classification_coefficients.append({
                        "Model": name,
                        "Feature_Index": i,
                        "Coefficient": value
                    })

        except Exception as e:
            classification_results.append({
                "Model": name,
                "Accuracy": np.nan,
                "Precision": np.nan,
                "Recall": np.nan,
                "F1": np.nan,
                "ROC_AUC": np.nan,
                "Test_N": len(y_test),
                "Note": f"Skipped: {e}"
            })

else:
    classification_results.append({
        "Model": "All classification models",
        "Accuracy": np.nan,
        "Precision": np.nan,
        "Recall": np.nan,
        "F1": np.nan,
        "ROC_AUC": np.nan,
        "Test_N": len(y),
        "Note": "Insufficient complete two-class data for a technical train/test demonstration."
    })

classification_results_df = pd.DataFrame(classification_results)
classification_predictions_df = pd.DataFrame(classification_predictions)
classification_coefficients_df = pd.DataFrame(classification_coefficients)

# ============================================================
# 13. CROSS-VALIDATION / GENERALIZATION
# ============================================================

cv_rows = []

if len(y) >= 4 and y.nunique() == 2:
    min_class = int(y.value_counts().min())

    # StratifiedKFold needs at least 2 examples per class.
    if min_class >= 2:
        n_splits = min(5, min_class)
        cv = StratifiedKFold(
            n_splits=n_splits, shuffle=True, random_state=42
        )

        cv_model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=5000))
        ])

        for scoring in ["accuracy", "precision", "recall", "f1"]:
            try:
                scores = cross_val_score(
                    cv_model, X, y, cv=cv, scoring=scoring
                )
                for fold_no, score in enumerate(scores, 1):
                    cv_rows.append({
                        "Model": "Logistic Regression",
                        "Metric": scoring,
                        "Fold": fold_no,
                        "Score": score
                    })
            except Exception as e:
                cv_rows.append({
                    "Model": "Logistic Regression",
                    "Metric": scoring,
                    "Fold": np.nan,
                    "Score": np.nan,
                    "Note": str(e)
                })

cv_results_df = pd.DataFrame(cv_rows)

# ============================================================
# 14. BIAS-VARIANCE ANALYSIS
# ============================================================

bias_variance_rows = []

if len(y) >= 6 and y.nunique() == 2:
    # Technical resampling demonstration.
    rng = np.random.RandomState(42)
    n_runs = min(30, max(10, len(y) * 2))
    train_scores = []
    test_scores = []

    for seed in range(n_runs):
        try:
            Xt, Xv, yt, yv = train_test_split(
                X, y,
                test_size=0.30,
                random_state=seed,
                stratify=y
            )
            m = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=5000))
            ])
            m.fit(Xt, yt)
            train_scores.append(m.score(Xt, yt))
            test_scores.append(m.score(Xv, yv))
        except Exception:
            pass

    if train_scores:
        bias_variance_rows = [{
            "Model": "Logistic Regression",
            "Runs": len(train_scores),
            "Mean_Train_Accuracy": np.mean(train_scores),
            "Train_Accuracy_SD": np.std(train_scores),
            "Mean_Test_Accuracy": np.mean(test_scores),
            "Test_Accuracy_SD": np.std(test_scores),
            "Train_Test_Gap": np.mean(train_scores) - np.mean(test_scores),
            "Interpretation":
                "Large instability is expected because n is very small."
        }]
else:
    bias_variance_rows = [{
        "Model": "Logistic Regression",
        "Runs": 0,
        "Mean_Train_Accuracy": np.nan,
        "Train_Accuracy_SD": np.nan,
        "Mean_Test_Accuracy": np.nan,
        "Test_Accuracy_SD": np.nan,
        "Train_Test_Gap": np.nan,
        "Interpretation": "Insufficient two-class data."
    }]

bias_variance_df = pd.DataFrame(bias_variance_rows)

# ============================================================
# 15. LINEAR / RIDGE / LASSO REGRESSION
# ============================================================

# Predict age of onset from available questionnaire-derived variables.
reg_target = "age_of_onset_numeric"

reg_features = [
    "current_age_numeric",
    "duration_since_onset_years",
    "stress_reported_binary",
    "prolonged_intensive_writing_binary",
    "stress_and_prolonged_intensive_writing",
    "writing_skill_loss_instant_binary",
    "spread_binary",
    "other_activity_binary",
    "botox_taken_binary",
    "posture_grip_help_binary",
    "pain_binary",
    "tightness_binary",
    "tremor_shivering_binary",
    "twisting_bending_tilting_binary"
]
reg_features = [c for c in reg_features if c in df.columns]

reg_df = df[reg_features + [reg_target, "patient_id"]].copy()
reg_df = reg_df.dropna(subset=[reg_target])

# Remove all-missing and duplicate columns.
reg_X = reg_df[reg_features].copy()
reg_X = reg_X.loc[:, ~reg_X.columns.duplicated()]
reg_X = reg_X.dropna(axis=1, how="all")
reg_features = list(reg_X.columns)
reg_y = reg_df[reg_target].astype(float)

regression_results = []
regression_predictions = []
regression_coefficients = []

if len(reg_y) >= 6:
    Xtr, Xte, ytr, yte, rid_train, rid_test = train_test_split(
        reg_X, reg_y, reg_df["patient_id"],
        test_size=0.30,
        random_state=42
    )

    regression_models = {
        "Linear Regression": LinearRegression(),
        "Ridge (L2)": Ridge(alpha=1.0),
        "Lasso (L1)": Lasso(alpha=0.1, max_iter=10000)
    }

    for name, estimator in regression_models.items():
        model = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator)
        ])

        try:
            model.fit(Xtr, ytr)
            pred = model.predict(Xte)

            mae = mean_absolute_error(yte, pred)
            rmse = np.sqrt(mean_squared_error(yte, pred))
            r2 = r2_score(yte, pred)

            regression_results.append({
                "Model": name,
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2,
                "Test_N": len(yte),
                "Note": "Exploratory regression; n is very small."
            })

            for pid, actual, prediction in zip(rid_test, yte, pred):
                regression_predictions.append({
                    "Model": name,
                    "Patient": pid,
                    "Actual_Age_of_Onset": actual,
                    "Predicted_Age_of_Onset": prediction,
                    "Absolute_Error": abs(actual - prediction)
                })

            estimator_fitted = model.named_steps["model"]
            if hasattr(estimator_fitted, "coef_"):
                for feature, coef in zip(reg_features, estimator_fitted.coef_):
                    regression_coefficients.append({
                        "Model": name,
                        "Feature": feature,
                        "Coefficient": coef
                    })

        except Exception as e:
            regression_results.append({
                "Model": name,
                "MAE": np.nan,
                "RMSE": np.nan,
                "R2": np.nan,
                "Test_N": len(yte),
                "Note": f"Skipped: {e}"
            })
else:
    regression_results.append({
        "Model": "Linear/Ridge/Lasso",
        "MAE": np.nan,
        "RMSE": np.nan,
        "R2": np.nan,
        "Test_N": len(reg_y),
        "Note": "Insufficient data."
    })

regression_results_df = pd.DataFrame(regression_results)
regression_predictions_df = pd.DataFrame(regression_predictions)
regression_coefficients_df = pd.DataFrame(regression_coefficients)

# ============================================================
# 16. FEATURE MAPPING / POLYNOMIAL FEATURES
# ============================================================

feature_mapping = pd.DataFrame({
    "Concept": [
        "Input feature",
        "Input feature",
        "Input feature",
        "Feature scaling",
        "Logistic Regression",
        "L1 regularization",
        "L2 regularization",
        "SVM linear",
        "SVM RBF kernel",
        "Naive Bayes",
        "Decision Tree",
        "Polynomial feature mapping",
        "Neural Network",
        "Cross-validation",
        "Bias-variance",
        "PCA",
        "Error analysis",
        "Generalization"
    ],
    "Project use": [
        "Age of onset",
        "Reported family history",
        "Stress + prolonged + intensive writing",
        "StandardScaler in ML pipelines",
        "Binary family-history technical target",
        "Feature-selection / shrinkage demonstration",
        "Coefficient shrinkage demonstration",
        "Linear decision boundary demonstration",
        "Non-linear kernel demonstration",
        "Probabilistic classifier demonstration",
        "Tree-based non-linear demonstration",
        "Degree-2 interaction/non-linear mapping",
        "MLP / deep-learning-style technical demonstration",
        "Stratified K-fold where possible",
        "Repeated train/test resampling",
        "Dimensionality reduction",
        "Patient-level prediction/error tables",
        "Assess whether performance is stable outside training data"
    ],
    "Interpretation": [
        "Observed questionnaire variable",
        "Self-reported, not genetic testing",
        "Exploratory exposure variable, not proven cause",
        "Prevents scale dominance",
        "Technical ML demonstration only",
        "Controls complexity",
        "Controls complexity",
        "Kernel-free linear SVM",
        "Non-linear decision boundary",
        "Conditional-probability approach",
        "Tree-based classifier",
        "Maps original features into higher-order terms",
        "Non-linear representation learning",
        "Attempts to estimate stability",
        "Looks for train/test instability",
        "Summarizes variance in feature space",
        "Examines wrong/correct predictions",
        "Cannot be established reliably with n=11"
    ]
})

# ============================================================
# 17. PCA
# ============================================================

pca_features = [
    c for c in [
        "age_of_onset_numeric",
        "current_age_numeric",
        "duration_since_onset_years",
        "stress_reported_binary",
        "prolonged_intensive_writing_binary",
        "stress_and_prolonged_intensive_writing",
        "spread_binary",
        "pain_binary",
        "tightness_binary",
        "tremor_shivering_binary",
        "twisting_bending_tilting_binary",
        "posture_grip_help_binary"
    ] if c in df.columns
]

pca_source = df[pca_features].copy()

if len(pca_source) >= 3 and len(pca_features) >= 2:
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    Z = scaler.fit_transform(imputer.fit_transform(pca_source))

    n_components = min(2, Z.shape[0], Z.shape[1])
    pca = PCA(n_components=n_components)
    pcs = pca.fit_transform(Z)

    pca_df = pd.DataFrame(
        pcs,
        columns=[f"PC{i+1}" for i in range(n_components)]
    )
    pca_df.insert(0, "Patient", df["patient_id"].values)
    pca_df["Hypothesis_Group"] = df["hypothesis_group"].values

    explained = pd.DataFrame({
        "Component": [f"PC{i+1}" for i in range(n_components)],
        "Explained_Variance_Ratio": pca.explained_variance_ratio_,
        "Explained_Variance_%": pca.explained_variance_ratio_ * 100
    })

    if n_components >= 2:
        plt.figure(figsize=(10, 7))
        for group in ABC_ORDER:
            mask = pca_df["Hypothesis_Group"] == group
            if mask.any():
                plt.scatter(
                    pca_df.loc[mask, "PC1"],
                    pca_df.loc[mask, "PC2"],
                    label=group
                )
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.title("PCA of Questionnaire-Derived Features")
        plt.legend(fontsize=7)
        plt.tight_layout()
        pca_chart = CHART_DIR / "09_PCA_groups.png"
        plt.savefig(pca_chart, dpi=160)
        plt.close()
        chart_files.append(pca_chart)
else:
    pca_df = pd.DataFrame()
    explained = pd.DataFrame()

# ============================================================
# 18. ERROR ANALYSIS
# ============================================================

if not classification_predictions_df.empty:
    error_analysis = classification_predictions_df.copy()
    error_analysis["Error_Type"] = np.where(
        error_analysis["Correct"] == 1,
        "Correct",
        "Misclassified"
    )
else:
    error_analysis = pd.DataFrame({
        "Message": [
            "No classification prediction table available."
        ]
    })

# ============================================================
# 19. DYNAMIC RESEARCH INTERPRETATION
# ============================================================

group_counts_text = ", ".join(
    f"{g.split(':')[0]}={int(counts[g])}"
    for g in ABC_ORDER[:3]
)

b_stress = safe_pct(
    int((group_b["stress_reported_binary"] == 1).sum()),
    int(group_b["stress_reported_binary"].notna().sum())
)
b_writing = safe_pct(
    int((group_b["prolonged_intensive_writing_binary"] == 1).sum()),
    int(group_b["prolonged_intensive_writing_binary"].notna().sum())
)

interpretation_rows = [
    {
        "Section": "Research objective",
        "Finding": (
            "The project explores patterns associated with Writer's Cramp "
            "development/onset, progression, affected regions and reported "
            "relief using data analysis and ML. It is not a diagnostic model."
        ),
        "Evidence": f"Dataset contains {len(df)} patient records."
    },
    {
        "Section": "Group A",
        "Finding": (
            "Younger-onset patients with reported family history were grouped "
            "as Group A for exploratory analysis."
        ),
        "Evidence": f"{int(counts[ABC_ORDER[0]])} patient(s)."
    },
    {
        "Section": "Group B",
        "Finding": (
            "The Group B rule requires ALL four conditions: age <25, no reported "
            "family history, stress, AND reported prolonged + intensive writing "
            "before onset."
        ),
        "Evidence": (
            f"{int(counts[ABC_ORDER[1]])} patient(s); "
            f"stress={fmt_pct(b_stress)}, "
            f"prolonged + intensive writing={fmt_pct(b_writing)}."
        )
    },
    {
        "Section": "Group C",
        "Finding": (
            "Older-onset patients with no reported family history were grouped "
            "as Group C; their onset characteristics are compared afterward."
        ),
        "Evidence": f"{int(counts[ABC_ORDER[2]])} patient(s)."
    },
    {
        "Section": "Observed younger pattern",
        "Finding": (
            "In the current sample, the younger no-family-history subgroup "
            "contains reported stress and/or prolonged + intensive writing "
            "exposure. This is an observed questionnaire pattern."
        ),
        "Evidence": (
            f"Stress: {young_stress_n}/{int(young_nf['stress_reported_binary'].notna().sum())}; "
            f"writing: {young_write_n}/{int(young_nf['prolonged_intensive_writing_binary'].notna().sum())}; "
            f"both: {young_both_n}/{young_nf_n}."
        )
    },
    {
        "Section": "B vs C symptoms",
        "Finding": (
            "The project compares symptoms such as pain, muscle tightness and "
            "tremor/shivering between younger non-familial and older non-familial groups."
        ),
        "Evidence": "See Group_Symptom_Comparison and chart 04."
    },
    {
        "Section": "ML",
        "Finding": (
            "Multiple Andrew Ng / CS229-relevant ML concepts are demonstrated: "
            "logistic regression, regularization, SVM kernels, Naive Bayes, "
            "feature mapping, neural network, cross-validation, bias-variance, "
            "PCA, regression and error analysis."
        ),
        "Evidence": "See the individual ML result sheets."
    },
    {
        "Section": "Causality",
        "Finding": (
            "The observed associations cannot establish that genetics, stress, "
            "or prolonged + intensive writing causes Writer's Cramp."
        ),
        "Evidence": "Observational questionnaire data; very small sample."
    }
]

final_interpretation = pd.DataFrame(interpretation_rows)

# ============================================================
# 20. FINAL MODEL SUMMARY
# ============================================================

model_summary_rows = []

if not classification_results_df.empty:
    for _, r in classification_results_df.iterrows():
        model_summary_rows.append({
            "Model": r["Model"],
            "Type": "Classification",
            "Main_Metric": "F1",
            "Value": r.get("F1", np.nan),
            "Technical_Interpretation":
                "Performance is unstable with n=11; not clinical performance."
        })

if not regression_results_df.empty:
    for _, r in regression_results_df.iterrows():
        model_summary_rows.append({
            "Model": r["Model"],
            "Type": "Regression",
            "Main_Metric": "R2",
            "Value": r.get("R2", np.nan),
            "Technical_Interpretation":
                "Exploratory age-of-onset regression only."
        })

model_summary = pd.DataFrame(model_summary_rows)

# ============================================================
# 21. LIMITATIONS
# ============================================================

limitations = pd.DataFrame({
    "Limitation": [
        "Very small sample (n=11).",
        "All participants in the current dataset are Writer's Cramp cases.",
        "No healthy control group is available.",
        "Several questionnaire fields contain missing values.",
        "Some variables are free-text and require rule-based extraction.",
        "Family history is self-reported and is not equivalent to genetic testing.",
        "Stress is self-reported and may be affected by recall/reporting bias.",
        "Prolonged + intensive writing exposure is based on reported questionnaire information, not a laboratory measurement.",
        "The A/B/C groups are exploratory hypotheses, not medically established subtypes.",
        "No causal inference is possible from this observational dataset.",
        "ML metrics can change substantially with different train/test splits because n is very small.",
        "There is no independent external validation dataset.",
        "The project does not diagnose Writer's Cramp.",
        "Current ML results are primarily a demonstration of ML/data-analysis techniques on a real-world medical research problem."
    ]
})

# ============================================================
# 22. GENERALIZATION NOTES
# ============================================================

generalization = pd.DataFrame({
    "Concept": [
        "Training set",
        "Validation set",
        "Test set",
        "Cross-validation",
        "External validation",
        "Generalization"
    ],
    "How this project handles it": [
        "A small train/test split is used only as a technical demonstration.",
        "No reliable independent validation set exists because n=11 is too small.",
        "Held-out test observations are used where the split is possible.",
        "Stratified K-fold is used where each class has enough observations.",
        "No independent external dataset is available.",
        "Reliable population-level generalization cannot be established from the current dataset."
    ]
})

# ============================================================
# 23. PROJECT NOTES
# ============================================================

project_notes = pd.DataFrame({
    "Topic": [
        "Main objective",
        "Diagnostic purpose",
        "Group B definition",
        "Family history meaning",
        "ML purpose",
        "AI transparency",
        "Final limitation"
    ],
    "Note": [
        "Explore possible patterns associated with development/onset, progression, affected regions and relief.",
        "No diagnosis of Writer's Cramp is performed.",
        "Age <25 + no reported family history + stress + prolonged + intensive writing before onset.",
        "Reported questionnaire family history; not genetic confirmation.",
        "Demonstrate relevant ML concepts and explore potentially meaningful patterns.",
        "The project uses AI assistance for coding/analysis support; outputs should be reviewed by the researcher.",
        "The patterns and predictions generated in this project should not be considered medically proven conclusions. The number of patients available for analysis is very small, and the dataset does not provide sufficient evidence to establish causation or generalize the findings to the wider population. The purpose of this project is primarily to demonstrate the application of Machine Learning and data-analysis techniques to a real-world medical research problem and to explore potentially meaningful patterns that could be investigated further using a larger dataset."
    ]
})

# ============================================================
# 24. CHART INDEX
# ============================================================

chart_index = pd.DataFrame({
    "Chart_File": [p.name for p in chart_files],
    "Purpose": [
        "Generated from the current Excel patient data."
        for _ in chart_files
    ]
})

# ============================================================
# 25. FINAL RESEARCH OUTPUT - FIRST SHEET
# ============================================================

# Calculate concise final values.
abc_text = (
    f"A={int(counts[ABC_ORDER[0]])}, "
    f"B={int(counts[ABC_ORDER[1]])}, "
    f"C={int(counts[ABC_ORDER[2]])}, "
    f"Other/Unknown={int(counts[ABC_ORDER[3]])}"
)

final_research_output = pd.DataFrame({
    "FINAL RESEARCH OUTPUT": [
        "Writer's Cramp - Exploratory Machine Learning Research",
        "",
        "Research Question",
        "Are there different patterns associated with the development of Writer's Cramp in younger and older patients, and can Machine Learning help identify those patterns?",
        "",
        "Main Objective",
        "Explore patterns associated with development/onset, progression, affected regions and reported relief using questionnaire data and Machine Learning. The project does not diagnose Writer's Cramp.",
        "",
        "A/B/C Framework",
        abc_text,
        "",
        "Group A",
        "Young (<25) + reported family history.",
        f"Observed in current data: {int(counts[ABC_ORDER[0]])} patient(s).",
        "",
        "Group B",
        "Young (<25) + no reported family history + STRESS + PROLONGED + INTENSIVE WRITING before onset.",
        f"Observed in current data: {int(counts[ABC_ORDER[1]])} patient(s).",
        "",
        "Group C",
        "Older (>=40) + no reported family history. Onset characteristics are compared afterward rather than used to define a cause.",
        f"Observed in current data: {int(counts[ABC_ORDER[2]])} patient(s).",
        "",
        "Key Observed Pattern",
        f"In the young no-family-history subgroup, stress was reported by {young_stress_n}/{int(young_nf['stress_reported_binary'].notna().sum())} and prolonged + intensive writing by {young_write_n}/{int(young_nf['prolonged_intensive_writing_binary'].notna().sum())}. Both were reported by {young_both_n}/{young_nf_n}.",
        "",
        "ML Concepts Implemented",
        "Logistic Regression, L1/L2 Regularization, SVM Linear, SVM RBF Kernel, Naive Bayes, Decision Tree, Polynomial Feature Mapping, Neural Network, Cross-Validation, Bias-Variance, PCA, Linear/Ridge/Lasso Regression, Error Analysis and Generalization.",
        "",
        "Important Interpretation",
        "These are exploratory observations and technical ML demonstrations. They do not prove that genetics, stress, or prolonged + intensive writing causes Writer's Cramp.",
        "",
        "Major Limitation",
        "n=11, no healthy controls, missing/free-text questionnaire fields, self-reported variables, no genetic testing, no independent external validation, and no causal inference.",
        "",
        "Final Research Statement",
        "The patterns and predictions generated in this project should not be considered medically proven conclusions. The number of patients available for analysis is very small, and the dataset does not provide sufficient evidence to establish causation or generalize the findings to the wider population. The purpose of this project is primarily to demonstrate the application of Machine Learning and data-analysis techniques to a real-world medical research problem and to explore potentially meaningful patterns that could be investigated further using a larger dataset."
    ]
})

# ============================================================
# 26. SAVE COMPLETE EXCEL WORKBOOK
# ============================================================

sheets = {
    "FINAL_RESEARCH_OUTPUT": final_research_output,
    "Raw_Data": raw_df,
    "Cleaned_Derived_Data": cleaned_df,
    "ABC_Group_Summary": abc_summary,
    "ABC_Patient_Membership": abc_membership,
    "Group_Symptom_Comparison": group_comparison,
    "Key_Observed_Patterns": key_patterns,
    "ML_Classification": classification_results_df,
    "ML_Predictions": classification_predictions_df,
    "ML_Coefficients": classification_coefficients_df,
    "Cross_Validation": cv_results_df,
    "Bias_Variance": bias_variance_df,
    "Regression_Results": regression_results_df,
    "Regression_Predictions": regression_predictions_df,
    "Regression_Coefficients": regression_coefficients_df,
    "PCA_Scores": pca_df,
    "PCA_Explained_Variance": explained,
    "Error_Analysis": error_analysis,
    "Model_Summary": model_summary,
    "Final_Interpretation": final_interpretation,
    "Feature_Mapping": feature_mapping,
    "Generalization": generalization,
    "Limitations": limitations,
    "Project_Notes": project_notes,
    "Chart_Index": chart_index
}

with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as writer:
    for sheet_name, table in sheets.items():
        if table is None:
            continue
        if isinstance(table, pd.DataFrame):
            table.to_excel(writer, sheet_name=sheet_name[:31], index=False)

# ============================================================
# 27. EXCEL FORMATTING + CHART SHEET
# ============================================================

wb = load_workbook(OUTPUT_XLSX)

# Create chart data sheet.
if "Excel_Charts" in wb.sheetnames:
    del wb["Excel_Charts"]

ws_chart = wb.create_sheet("Excel_Charts")

ws_chart["A1"] = "A/B/C Group Distribution"
ws_chart["A1"].font = Font(bold=True, size=14)

ws_chart.append(["Group", "Patients"])
for short, group in zip(["A", "B", "C", "Other"], ABC_ORDER):
    ws_chart.append([short, int(counts[group])])

chart = BarChart()
chart.title = "A/B/C Hypothesis Group Distribution"
chart.y_axis.title = "Patients"
chart.x_axis.title = "Group"
data = Reference(ws_chart, min_col=2, min_row=2, max_row=6)
cats = Reference(ws_chart, min_col=1, min_row=3, max_row=6)
chart.add_data(data, titles_from_data=True)
chart.set_categories(cats)
ws_chart.add_chart(chart, "D2")

# Styling all sheets.
thin = Side(style="thin")
border = Border(left=thin, right=thin, top=thin, bottom=thin)

for ws in wb.worksheets:
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = border

    for row in ws.iter_rows():
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)

    for col_cells in ws.columns:
        max_len = 0
        col_letter = get_column_letter(col_cells[0].column)
        for cell in col_cells[:100]:
            if cell.value is not None:
                max_len = max(max_len, len(str(cell.value)))
        ws.column_dimensions[col_letter].width = min(max(max_len + 2, 12), 45)

# Make final output visually readable.
ws = wb["FINAL_RESEARCH_OUTPUT"]
ws.column_dimensions["A"].width = 28
ws.column_dimensions["B"].width = 115

for row in range(1, ws.max_row + 1):
    ws[f"A{row}"].font = Font(bold=True)
    ws[f"A{row}"].alignment = Alignment(vertical="top", wrap_text=True)
    ws[f"B{row}"].alignment = Alignment(vertical="top", wrap_text=True)

# Put final research output first.
wb._sheets.insert(0, wb._sheets.pop(wb.sheetnames.index("FINAL_RESEARCH_OUTPUT")))

wb.save(OUTPUT_XLSX)

# ============================================================
# 28. TERMINAL FINAL REPORT
# ============================================================

print("\n2. A/B/C HYPOTHESIS ANALYSIS")
print("   Definitions:")
print("   A = Young (<25) + reported family history")
print("   B = Young (<25) + no reported family history +")
print("       stress + prolonged + intensive writing before onset")
print("   C = Older (>=40) + no reported family history")
print(f"   Group counts: {abc_text}")

for group in ABC_ORDER[:3]:
    members = df.loc[
        df["hypothesis_group"] == group, "patient_id"
    ].astype(str).tolist()
    print(f"   {group.split(':')[0]} -> {', '.join(members) if members else 'None'}")

print("\n3. KEY OBSERVED DATA PATTERNS")
print(
    f"   Young + no family history: N={young_nf_n}; "
    f"stress={young_stress_n}; "
    f"prolonged + intensive writing={young_write_n}; "
    f"both={young_both_n}."
)
print(
    "   Interpretation: this is an exploratory questionnaire pattern, "
    "not proof of causation."
)

print("\n4. LOGISTIC REGRESSION / REGULARIZATION")
if not classification_results_df.empty:
    for _, r in classification_results_df[
        classification_results_df["Model"].str.contains("Logistic", na=False)
    ].iterrows():
        print(
            f"   {r['Model']}: "
            f"Accuracy={r['Accuracy']:.3f} "
            f"Precision={r['Precision']:.3f} "
            f"Recall={r['Recall']:.3f} "
            f"F1={r['F1']:.3f} "
            f"ROC-AUC={r['ROC_AUC'] if pd.notna(r['ROC_AUC']) else 'N/A'}"
        )
else:
    print("   No classification result available.")

print("\n5. SVM / KERNEL METHODS")
if not classification_results_df.empty:
    for _, r in classification_results_df[
        classification_results_df["Model"].str.contains("SVM", na=False)
    ].iterrows():
        print(
            f"   {r['Model']}: Accuracy={r['Accuracy']:.3f}, "
            f"F1={r['F1']:.3f}"
        )

print("\n6. NAIVE BAYES")
nb = classification_results_df[
    classification_results_df["Model"] == "Naive Bayes"
]
if not nb.empty:
    r = nb.iloc[0]
    print(f"   Accuracy={r['Accuracy']:.3f}, F1={r['F1']:.3f}")
else:
    print("   No result.")

print("\n7. DECISION TREE")
dt = classification_results_df[
    classification_results_df["Model"] == "Decision Tree"
]
if not dt.empty:
    r = dt.iloc[0]
    print(f"   Accuracy={r['Accuracy']:.3f}, F1={r['F1']:.3f}")
else:
    print("   No result.")

print("\n8. POLYNOMIAL FEATURE MAPPING")
poly = classification_results_df[
    classification_results_df["Model"] == "Polynomial Logistic Regression"
]
if not poly.empty:
    r = poly.iloc[0]
    print(f"   Degree-2 mapping + logistic regression: Accuracy={r['Accuracy']:.3f}, F1={r['F1']:.3f}")
else:
    print("   No result.")

print("\n9. NEURAL NETWORK")
nn = classification_results_df[
    classification_results_df["Model"] == "Neural Network (MLP)"
]
if not nn.empty:
    r = nn.iloc[0]
    print(f"   MLP: Accuracy={r['Accuracy']:.3f}, F1={r['F1']:.3f}")
else:
    print("   No result.")

print("\n10. REGRESSION")
for _, r in regression_results_df.iterrows():
    print(
        f"   {r['Model']}: "
        f"MAE={r['MAE'] if pd.notna(r['MAE']) else 'N/A'}, "
        f"RMSE={r['RMSE'] if pd.notna(r['RMSE']) else 'N/A'}, "
        f"R2={r['R2'] if pd.notna(r['R2']) else 'N/A'}"
    )

print("\n11. CROSS-VALIDATION & GENERALIZATION")
if not cv_results_df.empty:
    for metric in ["accuracy", "precision", "recall", "f1"]:
        vals = cv_results_df.loc[
            cv_results_df["Metric"] == metric, "Score"
        ].dropna()
        if len(vals):
            print(
                f"   {metric}: mean={vals.mean():.3f}, "
                f"SD={vals.std(ddof=0):.3f}"
            )
else:
    print("   Cross-validation not available.")

print("   External generalization: cannot be established from n=11.")

print("\n12. BIAS-VARIANCE")
if not bias_variance_df.empty:
    r = bias_variance_df.iloc[0]
    print(
        f"   Mean train accuracy={r['Mean_Train_Accuracy'] if pd.notna(r['Mean_Train_Accuracy']) else 'N/A'}; "
        f"Mean test accuracy={r['Mean_Test_Accuracy'] if pd.notna(r['Mean_Test_Accuracy']) else 'N/A'}; "
        f"gap={r['Train_Test_Gap'] if pd.notna(r['Train_Test_Gap']) else 'N/A'}"
    )
print("   Interpretation: results can be unstable because the sample is very small.")

print("\n13. PCA")
if not explained.empty:
    for _, r in explained.iterrows():
        print(
            f"   {r['Component']}: "
            f"{r['Explained_Variance_%']:.2f}% explained variance"
        )
else:
    print("   PCA unavailable.")

print("\n14. ERROR ANALYSIS")
if not classification_predictions_df.empty:
    errors = int((classification_predictions_df["Correct"] == 0).sum())
    total = len(classification_predictions_df)
    print(f"   Classification prediction records: {total}")
    print(f"   Misclassified records: {errors}")
    print("   Detailed patient/model errors are stored in ML_Predictions and Error_Analysis.")
else:
    print("   No prediction records available.")

print("\n15. FINAL RESEARCH INTERPRETATION")
print(
    "   The current data shows an exploratory younger non-familial pattern "
    "in which stress and prolonged + intensive writing exposure are reported "
    "before onset in some patients. The data also allows comparison of "
    "younger and older onset characteristics."
)
print(
    "   These observations are NOT evidence that stress, writing or genetics "
    "causes Writer's Cramp."
)

print("\n16. FINAL MODEL SUMMARY")
print(
    "   ML is being used primarily to demonstrate CS229/Andrew Ng concepts "
    "and to explore patterns. The present n=11 dataset is not sufficient "
    "for clinically reliable prediction or population-level generalization."
)

print("\n17. OUTPUT FILES")
print(f"   Excel:  {OUTPUT_XLSX.resolve()}")
print(f"   Charts: {CHART_DIR.resolve()}")
print(f"   Number of charts: {len(chart_files)}")

print("\n" + "=" * 78)
print("ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 78)
