"""
Step 6 : Feature engineering.

Implemented as a stateless sklearn transformer so it slots into the Pipeline and
runs identically at train and inference time. It consults only the applicant's
own fields (never the target, never population statistics that would leak), which
keeps it safe inside cross-validation and safe for a single-row prediction.

Every engineered feature carries a one-line business justification.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

import config as C

# Column groups this transformer produces (referenced by the ColumnTransformer)
ENGINEERED_NUMERIC = [
    "vehicle_value_est",   # reconstructed asset value = Loan_Amount / (LTV/100)
    "down_payment_est",    # skin in the game = vehicle value - loan
    "estimated_emi",       # approximate monthly installment (see assumptions below)
    "emi_to_salary_ratio", # repayment burden: EMI / monthly income -- the real
                           # affordability signal (loan_to_income ignores tenure/
                           # interest entirely; this replaces it, not adds to it)
]
ENGINEERED_CAT = ["age_band", "ltv_band", "salary_band"]
ENGINEERED_BINARY = [
    "is_non_earner",       # Net_salary == 0 (student / non-earning member)
    "age_outside_policy",  # age beyond the stated 18-60 lending band
    "high_ltv",            # LTV >= 85%, the risk-heavy tail
    "past_loan_active",    # PAST_LOANS_ACTIVE mapped to 0/1
]

# Fixed, data-independent bin edges (justified by the quantiles seen in profiling).
# Hard-coded edges keep the transform stateless and reproducible on unseen data.
_AGE_BINS = [0, 25, 35, 45, 60, 200]
_AGE_LABELS = ["<25", "25-35", "35-45", "45-60", "60+"]
_LTV_BINS = [-1, 60, 75, 85, 95, 1000]
_LTV_LABELS = ["<=60", "60-75", "75-85", "85-95", "95+"]
_SAL_BINS = [-1, 0, 20000, 30000, 45000, 75000, 1e12]
_SAL_LABELS = ["none", "<=20k", "20-30k", "30-45k", "45-75k", "75k+"]

# EMI assumptions: the dataset carries neither an interest rate nor a tenure per
# applicant, so we apply one fixed, documented business assumption uniformly
# (keeps the transform stateless/leakage-free -- no per-row info beyond what's
# already in the row). 20% p.a. reducing-balance and a 36-month tenure are
# standard for the Indian two-wheeler NBFC segment this portfolio serves.
_EMI_ANNUAL_RATE = 0.20
_EMI_TENURE_MONTHS = 36
_EMI_MONTHLY_RATE = _EMI_ANNUAL_RATE / 12.0


def _calc_emi(principal: pd.Series) -> pd.Series:
    """Standard reducing-balance EMI: P*r*(1+r)^n / ((1+r)^n - 1)."""
    r, n = _EMI_MONTHLY_RATE, _EMI_TENURE_MONTHS
    factor = (1 + r) ** n
    return principal * r * factor / (factor - 1)


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Add engineered columns; leave originals in place for the ColumnTransformer."""

    def fit(self, X, y=None):
        return self  # stateless

    def _num(self, df, name):
        """Numeric Series for a column, or all-NaN if the column is absent
        (keeps the transform robust to dropped/skipped fields)."""
        if name in df.columns:
            return pd.to_numeric(df[name], errors="coerce")
        return pd.Series(np.nan, index=df.index, dtype="float64")

    def _raw(self, df, name):
        if name in df.columns:
            return df[name]
        return pd.Series(pd.NA, index=df.index, dtype="object")

    def transform(self, X):
        df = X.copy()

        salary = self._num(df, "Net_salary")
        loan = self._num(df, "Loan_Amount")
        ltv = self._num(df, "LTV")
        age = self._num(df, "Age")

        # --- reconstructed vehicle economics ------------------------------- #
        # LTV = loan / vehicle_value * 100  =>  value = loan / (LTV/100).
        # A bigger down-payment (skin in the game) usually means lower risk.
        value = (loan / (ltv / 100.0)).replace([np.inf, -np.inf], np.nan)
        df["vehicle_value_est"] = value
        df["down_payment_est"] = value - loan

        # --- repayment burden (EMI-based, see assumptions above) ----------- #
        # +1 guards against divide-by-zero for non-earners; inf -> NaN (imputed).
        emi = _calc_emi(loan)
        df["estimated_emi"] = emi
        df["emi_to_salary_ratio"] = (emi / (salary + 1)).replace([np.inf, -np.inf], np.nan)

        # --- binary risk flags --------------------------------------------- #
        df["is_non_earner"] = (salary.fillna(-1) == 0).astype(int)
        df["age_outside_policy"] = (
            ((age < C.AGE_MIN) | (age > C.AGE_MAX)).fillna(False).astype(int)
        )
        df["high_ltv"] = (ltv >= 85).fillna(False).astype(int)
        pla = self._raw(df, "PAST_LOANS_ACTIVE")
        df["past_loan_active"] = (
            pla.astype("string").str.upper().eq("PAST_LOANS_ACTIVE").fillna(False).astype(int)
        )

        # --- interpretable bands (help linear models; requested in brief) --- #
        df["age_band"] = pd.cut(age, bins=_AGE_BINS, labels=_AGE_LABELS).astype("string")
        df["ltv_band"] = pd.cut(ltv, bins=_LTV_BINS, labels=_LTV_LABELS).astype("string")
        df["salary_band"] = pd.cut(salary, bins=_SAL_BINS, labels=_SAL_LABELS).astype("string")

        # fill NaN band labels so the OHE sees an explicit "missing" category
        for col in ENGINEERED_CAT:
            df[col] = df[col].fillna("missing")

        # sklearn's SimpleImputer/encoders can't reason about pandas' StringDtype
        # sentinel pd.NA ("boolean value of NA is ambiguous"). Cast every text
        # column to plain numpy object with np.nan so imputers behave.
        str_cols = df.select_dtypes(include=["string", "object"]).columns
        for col in str_cols:
            df[col] = df[col].astype(object).where(df[col].notna(), np.nan)

        return df


# Explicit interaction terms (mostly help linear models; GBMs already learn
# interactions via tree splits -- kept behind a subclass so the experiment can
# quantify whether they add anything).
INTERACTION_NUMERIC = ["ltv_x_loan", "ltv_sq", "ltv_x_nonearner", "burden_x_highltv"]


class InteractionEngineer(FeatureEngineer):
    """FeatureEngineer + a handful of interaction terms."""

    def transform(self, X):
        df = super().transform(X)
        ltv = self._num(df, "LTV")
        loan = self._num(df, "Loan_Amount")
        df["ltv_x_loan"] = (ltv * loan) / 1e6
        df["ltv_sq"] = ltv ** 2
        df["ltv_x_nonearner"] = ltv * df["is_non_earner"]
        df["burden_x_highltv"] = pd.to_numeric(df["emi_to_salary_ratio"], errors="coerce") * df["high_ltv"]
        return df
