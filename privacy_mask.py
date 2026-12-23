"""Local privacy masking for Insurance Rating Dislocation Copilot.

The original dataframe is never returned by the AI-payload helper. This module
contains no network or AI code; all transformations happen locally.
"""
from __future__ import annotations

import re
from typing import Dict, Tuple, Any

import pandas as pd

# Sensitive column-name fragments. Matching is case-insensitive after
# normalizing the column name to lowercase alphanumeric characters.
SENSITIVE_COLUMN_TERMS = {
    "customer_name": "CUSTOMER",
    "insured_name": "CUSTOMER",
    "policyholder_name": "CUSTOMER",
    "first_name": "PERSON",
    "last_name": "PERSON",
    "full_name": "PERSON",
    "email": "EMAIL",
    "phone": "PHONE",
    "mobile": "PHONE",
    "telephone": "PHONE",
    "address": "ADDRESS",
    "street": "ADDRESS",
    "date_of_birth": "DOB",
    "dob": "DOB",
    "birth_date": "DOB",
    "ssn": "ID",
    "social_security": "ID",
    "tax_id": "ID",
    "national_id": "ID",
    "bank_account": "FINANCIAL",
    "account_number": "FINANCIAL",
    "credit_card": "FINANCIAL",
    "payment": "FINANCIAL",
    "vin": "VIN",
    "chassis": "VIN",
    "vehicle_registration": "VEHICLE",
    "registration_number": "VEHICLE",
    "license_plate": "VEHICLE",
    "passport": "ID",
}

# These patterns are applied only to free-text/object values, not to numeric
# actuarial fields. Policy IDs are handled separately.
PATTERNS = [
    (re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"), "[EMAIL_MASKED]"),
    (re.compile(r"(?<!\d)(?:\+?\d[\d .()\-]{7,}\d)(?!\d)"), "[PHONE_MASKED]"),
    (re.compile(r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)"), "[ID_MASKED]"),
    (re.compile(r"(?i)\bVIN\s*[:#-]?\s*[A-HJ-NPR-Z0-9]{17}\b"), "[VIN_MASKED]"),
]


def _normalized_name(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def _sensitive_kind(column_name: Any) -> str | None:
    name = _normalized_name(column_name)
    # Exact/common aliases first, then substring matching for decorated names.
    for term, kind in SENSITIVE_COLUMN_TERMS.items():
        if name == term or term in name:
            return kind
    return None


def _tokenize_series(series: pd.Series, prefix: str) -> pd.Series:
    mapping: Dict[str, str] = {}
    counter = 0

    def replace(value: Any) -> Any:
        nonlocal counter
        if pd.isna(value) or str(value).strip() == "":
            return value
        key = str(value)
        if key not in mapping:
            counter += 1
            mapping[key] = f"{prefix}_{counter:04d}"
        return mapping[key]

    return series.map(replace)


def mask_sensitive_dataframe(original_df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Return a masked copy and a non-sensitive masking summary.

    The input dataframe is not modified. The policy_id field is pseudonymized
    to stable, unique POLICY_0001-style values within this dataset.
    """
    if not isinstance(original_df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    masked = original_df.copy(deep=True)
    report = {"policy_ids_masked": 0, "sensitive_columns_masked": [],
              "free_text_patterns_masked": 0}

    if "policy_id" in masked.columns:
        before = masked["policy_id"].notna().sum()
        masked["policy_id"] = _tokenize_series(masked["policy_id"], "POLICY")
        report["policy_ids_masked"] = int(before)

    for column in masked.columns:
        if column == "policy_id":
            continue
        kind = _sensitive_kind(column)
        if kind:
            masked[column] = _tokenize_series(masked[column], kind)
            report["sensitive_columns_masked"].append(str(column))
            continue

        # Scan only text/object columns. Numeric actuarial values are untouched.
        if pd.api.types.is_object_dtype(masked[column]) or pd.api.types.is_string_dtype(masked[column]):
            def scrub(value: Any) -> Any:
                if pd.isna(value):
                    return value
                text = str(value)
                for pattern, replacement in PATTERNS:
                    text, count = pattern.subn(replacement, text)
                    report["free_text_patterns_masked"] += count
                return text
            masked[column] = masked[column].map(scrub)

    return masked, report


def build_masked_ai_payload(masked_df: pd.DataFrame, allowed_columns: list[str]) -> pd.DataFrame:
    """Create an allowlisted AI input from an already-masked dataframe only.

    This helper deliberately accepts no original dataframe argument. It
    selects only approved analytical columns and rejects missing columns.
    It does not make an AI/network call.
    """
    if not isinstance(masked_df, pd.DataFrame):
        raise TypeError("AI input must be a masked pandas DataFrame.")
    missing = [column for column in allowed_columns if column not in masked_df.columns]
    if missing:
        raise ValueError("Masked AI payload is missing approved columns: " + ", ".join(missing))
    payload = masked_df.loc[:, allowed_columns].copy(deep=True)
    if "policy_id" in payload.columns:
        if not payload["policy_id"].astype(str).str.startswith("POLICY_").all():
            raise ValueError("Blocked AI payload: policy_id values are not masked.")
    return payload
