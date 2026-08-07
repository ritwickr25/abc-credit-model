"""
Central configuration for the ABC Credit loan-approval model.

Single source of truth for column roles, paths, seeds and business constants.
Keeping this here (rather than sprinkling literals through the code) makes the
pipeline reproducible and easy to audit -- a hard requirement for a credit model.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
REPORT_DIR = PROJECT_ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
LOG_DIR = PROJECT_ROOT / "logs"

TRAINING_CSV = DATA_DIR / "training_data.csv"

for _d in (ARTIFACT_DIR, REPORT_DIR, FIG_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
RANDOM_SEED = 42

# --------------------------------------------------------------------------- #
# Column roles (from the data dictionary in the project brief)
# --------------------------------------------------------------------------- #
TARGET = "Decision"
ID_COL = "ID"

# The positive class is DECLINED: the brief says "pay particular attention to
# recall on the DECLINED class, since that measures how many risky applicants
# you actually catch." Framing DECLINED as positive makes recall/precision read
# directly as "risky applicants caught / flagged".
POSITIVE_LABEL = "DECLINED"
NEGATIVE_LABEL = "APPROVED"

# Raw numeric predictors
NUMERIC_COLS = ["Age", "Loan_Amount", "LTV", "Net_salary"]

# Low/medium-cardinality categoricals -> one-hot (unseen-safe: handle_unknown="ignore")
# Cardinalities observed in training: Qualifications 6, Employment_Type 8, Gender 2,
# Product_Code 4, Resident_Type 3, Make_Code 12, Model_Variant 21, Final_Tier 7 ->
# all OHE-friendly. Final_Tier is one-hot (a plain region flag) rather than ordinal
# by design -- we deliberately don't assert an ordered risk gradient across tiers.
CATEGORICAL_COLS = [
    "Qualifications",
    "Employment_Type",
    "Gender",
    "Product_Code",
    "Resident_Type",
    "Make_Code",
    "Model_Variant",
    "Final_Tier",
]

# No ordinal-encoded columns (Final_Tier moved to CATEGORICAL_COLS/one-hot above).
ORDINAL_COLS: list[str] = []
# Kept for reference/EDA ordering only -- no longer consulted by the encoding pipeline.
FINAL_TIER_ORDER = [
    "01 Megapolis (A)",
    "02 Megapolis (B)",
    "03 Large Metro",
    "04 Metro",
    "05 Urban",
    "06 Semi-Urban",
    "07 Rural",
]

# Binary flag
BINARY_COLS = ["PAST_LOANS_ACTIVE"]

# High-cardinality categorical -> target encoding via sklearn TargetEncoder, which
# cross-fits internally (leakage-safe). Model_Description has 87 levels (kept as
# high-card rather than OHE to stay compact and lean on smoothed target stats).
# Pincode is deliberately NOT a model input (13,999 raw levels, and Final_Tier
# already carries the region signal we want) -- it's collected in the chat flow
# only to derive Final_Tier via a lookup table, never passed to the model.
HIGH_CARD_COLS = ["Model_Description"]

# Free-text (kept as a high-cardinality feature; no longer parsed for engineered
# sub-features such as engine displacement -- see reports/REPORT.md for why).
TEXT_COLS = ["Model_Description"]

# Business policy constants (from brief: "Policy applies to ages 18 to 60")
AGE_MIN, AGE_MAX = 18, 60
LTV_MIN, LTV_MAX = 0.0, 100.0  # a loan-to-value ratio above 100% is implausible

# CV / split configuration
N_SPLITS = 5
TEST_SIZE = 0.15
VAL_SIZE = 0.15  # of the remaining after test is carved out
