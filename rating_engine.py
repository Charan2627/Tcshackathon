
import math
from itertools import combinations

import numpy as np
import pandas as pd


# ============================================================
# REQUIRED INPUT COLUMNS
# ============================================================

REQUIRED_COLUMNS = [
    "policy_id",
    "territory",
    "vehicle_type",
    "risk_tier",
    "coverage_level",
    "base_rate",
    "old_territory_factor",
    "new_territory_factor",
    "old_vehicle_factor",
    "new_vehicle_factor",
    "old_risk_factor",
    "new_risk_factor",
    "old_coverage_factor",
    "new_coverage_factor",
    "old_deductible_factor",
    "new_deductible_factor",
    "old_discount_factor",
    "new_discount_factor",
    "old_exposure",
    "new_exposure",
    "old_premium",
    "new_premium",
    "old_version",
    "new_version",
    "coverage_changed",
    "exposure_changed",
]


# ============================================================
# FACTOR DEFINITIONS
# ============================================================

FACTOR_PAIRS = [
    ("Territory", "old_territory_factor", "new_territory_factor"),
    ("Vehicle", "old_vehicle_factor", "new_vehicle_factor"),
    ("Risk Tier", "old_risk_factor", "new_risk_factor"),
    ("Coverage", "old_coverage_factor", "new_coverage_factor"),
    ("Deductible", "old_deductible_factor", "new_deductible_factor"),
    ("Discount", "old_discount_factor", "new_discount_factor"),
    ("Exposure", "old_exposure", "new_exposure"),
]

FACTOR_NAMES = [item[0] for item in FACTOR_PAIRS]

FLAG_COLUMNS = [
    "coverage_changed",
    "exposure_changed",
]

FACTOR_COLUMNS = [
    column
    for _, old_column, new_column in FACTOR_PAIRS
    for column in (old_column, new_column)
]

NUMERIC_COLUMNS = [
    "base_rate",
    *FACTOR_COLUMNS,
    "old_premium",
    "new_premium",
]


# ============================================================
# GENERAL HELPERS
# ============================================================

def _numeric_series(df, column):
    return pd.to_numeric(df[column], errors="coerce")


def _flag_series(series):
    """Normalize Y/N and common boolean representations."""

    true_values = {"Y", "YES", "TRUE", "1"}
    false_values = {"N", "NO", "FALSE", "0"}

    def convert(value):
        if pd.isna(value):
            return None

        if isinstance(value, (bool, np.bool_)):
            return "Y" if value else "N"

        value = str(value).strip().upper()

        if value in true_values:
            return "Y"

        if value in false_values:
            return "N"

        return None

    return series.apply(convert)


def _validate_numeric_values(df):
    """Return numeric validation errors."""

    errors = []

    for column in NUMERIC_COLUMNS:

        values = _numeric_series(df, column)

        if values.isna().any():
            errors.append(
                f"{column} contains missing or non-numeric values."
            )
            continue

        if not np.isfinite(values.to_numpy()).all():
            errors.append(
                f"{column} contains infinite values."
            )

    return errors


def _prepare_numeric_copy(df):
    """Create a numeric working copy without modifying source data."""

    result = df.copy(deep=True)

    for column in NUMERIC_COLUMNS:
        result[column] = pd.to_numeric(
            result[column],
            errors="raise",
        ).astype(float)

    for column in FLAG_COLUMNS:
        result[column] = _flag_series(result[column])

    return result


def _get_change_flag(row, column):
    value = row.get(column, "N")

    if pd.isna(value):
        return False

    return str(value).strip().upper() in {
        "Y", "YES", "TRUE", "1"
    }


# ============================================================
# DATA VALIDATION
# ============================================================

def validate_data(df):
    """
    Validate the uploaded policy portfolio.

    Returns:
        errors: List of blocking validation errors.
        warnings: List of non-blocking warnings.
    """

    errors = []
    warnings = []

    if df is None:
        return ["No dataset was supplied."], warnings

    if not isinstance(df, pd.DataFrame):
        return ["Input must be a pandas DataFrame."], warnings

    if df.empty:
        return ["The uploaded dataset contains no records."], warnings

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        errors.append(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )
        return errors, warnings

    # Policy IDs
    if df["policy_id"].isna().any():
        errors.append("policy_id contains missing values.")

    if df["policy_id"].astype(str).str.strip().eq("").any():
        errors.append("policy_id contains blank values.")

    if df["policy_id"].duplicated().any():
        errors.append("Duplicate policy_id values were found.")

    # Required categorical fields
    categorical_columns = [
        "territory",
        "vehicle_type",
        "risk_tier",
        "coverage_level",
        "old_version",
        "new_version",
    ]

    for column in categorical_columns:

        values = df[column].astype("string").str.strip()

        if (
            values.isna().any()
            or values.eq("").fillna(True).any()
        ):
            errors.append(
                f"{column} contains missing or blank values."
            )

    # Numeric fields
    errors.extend(_validate_numeric_values(df))

    if errors:
        return errors, warnings

    numeric = {
        column: _numeric_series(df, column)
        for column in NUMERIC_COLUMNS
    }

    # Non-negative values
    for column in NUMERIC_COLUMNS:

        if (numeric[column] < 0).any():
            errors.append(
                f"{column} must not contain negative values."
            )

    # Multiplicative factors must be positive
    for column in FACTOR_COLUMNS:

        if (numeric[column] <= 0).any():
            errors.append(
                f"{column} must contain values greater than zero."
            )

    # Exposure must be positive
    for column in ["old_exposure", "new_exposure"]:

        if (numeric[column] <= 0).any():
            errors.append(
                f"{column} must contain values greater than zero."
            )

    # Old premium must be positive for percentage calculations
    if (numeric["old_premium"] <= 0).any():
        errors.append(
            "old_premium must be greater than zero."
        )

    # Validate flags
    normalized_flags = {}

    for column in FLAG_COLUMNS:

        normalized = _flag_series(df[column])
        normalized_flags[column] = normalized

        if normalized.isna().any():
            errors.append(
                f"{column} must contain only Y/N or valid boolean values."
            )

    if errors:
        return errors, warnings

    coverage_flags = normalized_flags["coverage_changed"]
    exposure_flags = normalized_flags["exposure_changed"]

    coverage_count = int((coverage_flags == "Y").sum())
    exposure_count = int((exposure_flags == "Y").sum())

    if coverage_count:
        warnings.append(
            f"{coverage_count} policies have coverage changes. "
            "Review their like-for-like rating impact separately."
        )

    if exposure_count:
        warnings.append(
            f"{exposure_count} policies have exposure changes. "
            "Review their like-for-like rating impact separately."
        )

    # Check flag consistency with exposure values.
    actual_exposure_change = ~np.isclose(
        numeric["old_exposure"].to_numpy(),
        numeric["new_exposure"].to_numpy(),
        atol=0.000001,
    )

    flagged_exposure_change = (
        exposure_flags.to_numpy() == "Y"
    )

    if not np.array_equal(
        actual_exposure_change,
        flagged_exposure_change,
    ):
        warnings.append(
            "Exposure change flags do not fully match the old/new "
            "exposure values. Review the source data."
        )

    # Premium reconciliation
    working = _prepare_numeric_copy(df)

    old_calculated = calculate_premium(
        working,
        version="old",
    )

    new_calculated = calculate_premium(
        working,
        version="new",
    )

    old_difference = (
        working["old_premium"] - old_calculated
    ).abs()

    new_difference = (
        working["new_premium"] - new_calculated
    ).abs()

    old_mismatch = old_difference > 0.01
    new_mismatch = new_difference > 0.01

    if old_mismatch.any():
        warnings.append(
            f"{int(old_mismatch.sum())} policies have old premium "
            "reconciliation differences above $0.01."
        )

    if new_mismatch.any():
        warnings.append(
            f"{int(new_mismatch.sum())} policies have new premium "
            "reconciliation differences above $0.01."
        )

    return errors, warnings


# ============================================================
# PREMIUM CALCULATION
# ============================================================

def calculate_premium(df, version="old"):
    """
    Multiplicative premium formula:

    Premium =
        Base Rate
        * Territory Factor
        * Vehicle Factor
        * Risk Factor
        * Coverage Factor
        * Deductible Factor
        * Discount Factor
        * Exposure
    """

    if version not in {"old", "new"}:
        raise ValueError(
            "version must be either 'old' or 'new'."
        )

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Premium calculation requires a pandas DataFrame."
        )

    suffix = version

    factor_columns = [
        f"{suffix}_territory_factor",
        f"{suffix}_vehicle_factor",
        f"{suffix}_risk_factor",
        f"{suffix}_coverage_factor",
        f"{suffix}_deductible_factor",
        f"{suffix}_discount_factor",
        f"{suffix}_exposure",
    ]

    required = ["base_rate"] + factor_columns

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            "Missing columns for premium calculation: "
            + ", ".join(missing)
        )

    result = pd.to_numeric(
        df["base_rate"],
        errors="raise",
    ).astype(float).copy()

    for column in factor_columns:

        values = pd.to_numeric(
            df[column],
            errors="raise",
        ).astype(float)

        result = result * values

    return result.round(2)


# ============================================================
# LIKE-FOR-LIKE RATING DATA
# ============================================================

def build_like_for_like_row(row):
    """
    Construct a row for rating-only analysis.

    If coverage_changed = Y:
        Hold the old coverage factor.

    If exposure_changed = Y:
        Hold the old exposure.

    If a flag is N:
        Allow the corresponding new rating factor/value to change.

    This distinguishes actual coverage/exposure changes from
    rating-factor updates.
    """

    result = dict(row)

    if _get_change_flag(row, "coverage_changed"):
        result["new_coverage_factor"] = (
            result["old_coverage_factor"]
        )

    if _get_change_flag(row, "exposure_changed"):
        result["new_exposure"] = (
            result["old_exposure"]
        )

    return result


def calculate_like_for_like_premium(row):
    """Calculate new premium with changed coverage/exposure held constant."""

    like_for_like_row = build_like_for_like_row(row)

    frame = pd.DataFrame([like_for_like_row])

    return float(
        calculate_premium(
            frame,
            version="new",
        ).iloc[0]
    )


# ============================================================
# SHAPLEY COALITION CALCULATION
# ============================================================

def _calculate_row_premium(row, selected_states):
    """
    Calculate a premium for one old/new factor coalition.

    True  = new factor.
    False = old factor.
    """

    premium = float(row["base_rate"])

    for index, (_, old_column, new_column) in enumerate(
        FACTOR_PAIRS
    ):

        use_new = selected_states.get(index, False)

        selected_column = (
            new_column if use_new else old_column
        )

        premium *= float(row[selected_column])

    return premium


def _calculate_shapley_values(row):
    """Calculate unrounded exact Shapley contributions."""

    n = len(FACTOR_PAIRS)
    factor_indices = list(range(n))

    coalition_values = {}

    for coalition_size in range(n + 1):

        for coalition_tuple in combinations(
            factor_indices,
            coalition_size,
        ):

            coalition = frozenset(coalition_tuple)

            states = {
                index: index in coalition
                for index in factor_indices
            }

            coalition_values[coalition] = (
                _calculate_row_premium(
                    row,
                    states,
                )
            )

    contributions = []

    factorial_n = math.factorial(n)

    for factor_index in factor_indices:

        contribution = 0.0

        other_indices = [
            index
            for index in factor_indices
            if index != factor_index
        ]

        for subset_size in range(n):

            weight = (
                math.factorial(subset_size)
                * math.factorial(n - subset_size - 1)
                / factorial_n
            )

            for subset_tuple in combinations(
                other_indices,
                subset_size,
            ):

                subset = frozenset(subset_tuple)

                expanded = subset | {factor_index}

                marginal = (
                    coalition_values[expanded]
                    - coalition_values[subset]
                )

                contribution += weight * marginal

        contributions.append(contribution)

    old_premium = coalition_values[frozenset()]
    new_premium = coalition_values[frozenset(factor_indices)]

    return contributions, old_premium, new_premium


# ============================================================
# SHAPLEY FACTOR ATTRIBUTION
# ============================================================

def factor_attribution(row, scope="total"):
    """
    Exact Shapley attribution across seven multiplicative factors.

    scope="total":
        Explains total calculated premium movement, including
        exposure and coverage changes.

    scope="rating_only":
        Holds coverage/exposure changes constant where the
        corresponding change flag is Y.

    Returns:
        DataFrame containing Factor, Impact, Method and
        Contribution Type.
    """

    if isinstance(row, pd.Series):
        row = row.to_dict()

    if not isinstance(row, dict):
        raise TypeError(
            "factor_attribution expects a pandas Series "
            "or dictionary representing one policy."
        )

    if scope not in {"total", "rating_only"}:
        raise ValueError(
            "scope must be 'total' or 'rating_only'."
        )

    required = (
        ["base_rate"]
        + FACTOR_COLUMNS
    )

    missing = [
        column
        for column in required
        if column not in row
    ]

    if missing:
        raise ValueError(
            "Missing columns for factor attribution: "
            + ", ".join(missing)
        )

    working_row = dict(row)

    if scope == "rating_only":
        working_row = build_like_for_like_row(
            working_row
        )

    contributions, old_premium, new_premium = (
        _calculate_shapley_values(working_row)
    )

    total_change = round(
        new_premium - old_premium,
        2,
    )

    rounded_contributions = [
        round(value, 2)
        for value in contributions
    ]

    # Allocate cent-level rounding residual.
    residual = round(
        total_change - sum(rounded_contributions),
        2,
    )

    rounded_contributions[-1] = round(
        rounded_contributions[-1] + residual,
        2,
    )

    result = pd.DataFrame({
        "Factor": FACTOR_NAMES,
        "Impact": rounded_contributions,
    })

    result["Method"] = "Exact Shapley Value Attribution"
    result["Scope"] = scope

    result["Contribution Type"] = result["Impact"].apply(
        lambda value:
            "Increase" if value > 0
            else "Decrease" if value < 0
            else "No change"
    )

    result.attrs["calculated_old_premium"] = round(
        old_premium,
        2,
    )

    result.attrs["calculated_new_premium"] = round(
        new_premium,
        2,
    )

    result.attrs["total_premium_change"] = total_change

    result.attrs["attribution_method"] = (
        "Exact Shapley Value Attribution"
    )

    result.attrs["scope"] = scope

    return result


# ============================================================
# PORTFOLIO RECONCILIATION
# ============================================================

def reconcile(df):
    """
    Recalculate premiums and produce a complete reconciliation.

    Key outputs:
        calculated_old
        calculated_new
        old_recon_diff
        new_recon_diff
        delta_dollars
        delta_pct
        rating_only_new
        rating_only_delta
        non_rating_effect
        reconciliation_status
    """

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(
            "A valid pandas DataFrame is required."
        )

    if df.empty:
        raise ValueError(
            "Cannot reconcile an empty dataset."
        )

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            "Cannot reconcile because required columns are missing: "
            + ", ".join(missing)
        )

    out = _prepare_numeric_copy(df)

    # --------------------------------------------------------
    # Recalculate old and new premiums
    # --------------------------------------------------------

    out["calculated_old"] = calculate_premium(
        out,
        version="old",
    )

    out["calculated_new"] = calculate_premium(
        out,
        version="new",
    )

    # --------------------------------------------------------
    # Reconciliation differences
    # --------------------------------------------------------

    out["old_recon_diff"] = (
        out["old_premium"] - out["calculated_old"]
    ).round(2)

    out["new_recon_diff"] = (
        out["new_premium"] - out["calculated_new"]
    ).round(2)

    out["reconciliation_status"] = np.where(
        (
            out["old_recon_diff"].abs() <= 0.01
        )
        & (
            out["new_recon_diff"].abs() <= 0.01
        ),
        "PASS",
        "FAIL",
    )

    # --------------------------------------------------------
    # Observed supplied premium movement
    # --------------------------------------------------------

    out["delta_dollars"] = (
        out["new_premium"] - out["old_premium"]
    ).round(2)

    out["delta_pct"] = (
        out["delta_dollars"]
        / out["old_premium"]
        * 100
    ).round(2)

    # --------------------------------------------------------
    # Calculated movement
    # --------------------------------------------------------

    out["calculated_premium_change"] = (
        out["calculated_new"] - out["calculated_old"]
    ).round(2)

    # --------------------------------------------------------
    # Like-for-like rating-only premium
    # --------------------------------------------------------

    rating_only_values = []

    for _, row in out.iterrows():

        rating_only_values.append(
            calculate_like_for_like_premium(
                row.to_dict()
            )
        )

    out["rating_only_new"] = pd.Series(
        rating_only_values,
        index=out.index,
    ).round(2)

    out["rating_only_delta"] = (
        out["rating_only_new"] - out["calculated_old"]
    ).round(2)

    # --------------------------------------------------------
    # Non-rating effect
    #
    # This is the residual effect of changed coverage/exposure
    # values that were held constant in the like-for-like run.
    # --------------------------------------------------------

    out["non_rating_effect"] = (
        out["calculated_new"] - out["rating_only_new"]
    ).round(2)

    # --------------------------------------------------------
    # Decomposition reconciliation
    # --------------------------------------------------------

    out["impact_decomposition_difference"] = (
        out["calculated_premium_change"]
        - out["rating_only_delta"]
        - out["non_rating_effect"]
    ).round(2)

    out["impact_decomposition_status"] = np.where(
        out["impact_decomposition_difference"].abs() <= 0.01,
        "PASS",
        "FAIL",
    )

    # --------------------------------------------------------
    # Change classification
    # --------------------------------------------------------

    out["coverage_exposure_changed"] = (
        (
            out["coverage_changed"] == "Y"
        )
        |
        (
            out["exposure_changed"] == "Y"
        )
    )

    out["change_cause_flag"] = np.where(
        out["coverage_exposure_changed"],
        "Coverage/exposure changed",
        "No coverage/exposure change flagged",
    )

    return out


# ============================================================
# POLICY-LEVEL FACTOR ATTRIBUTION SUMMARY
# ============================================================

def factor_attribution_summary(row, scope="total"):
    """Return a readable factor contribution summary."""

    bridge = factor_attribution(
        row,
        scope=scope,
    )

    return "; ".join(
        f"{item.Factor}: {item.Impact:+.2f}"
        for item in bridge.itertuples()
    )


# ============================================================
# PORTFOLIO ATTRIBUTION RECONCILIATION
# ============================================================

def validate_attribution(
    bridge,
    expected_change,
    tolerance=0.01,
):
    """
    Validate whether Shapley contributions reconcile
    with the expected calculated premium movement.
    """

    if bridge is None or bridge.empty:
        return False

    if "Impact" not in bridge.columns:
        return False

    actual_change = pd.to_numeric(
        bridge["Impact"],
        errors="coerce",
    ).sum()

    if pd.isna(actual_change):
        return False

    try:
        expected_change = float(expected_change)
        tolerance = float(tolerance)
    except (TypeError, ValueError):
        return False

    if not np.isfinite(expected_change):
        return False

    return abs(
        round(float(actual_change), 2)
        - round(expected_change, 2)
    ) <= tolerance


# ============================================================
# PORTFOLIO VALIDATION SUMMARY
# ============================================================

def reconciliation_summary(df):
    """
    Return portfolio-level reconciliation evidence.
    """

    if df is None or df.empty:
        return {
            "policies": 0,
            "old_reconciliation_failures": 0,
            "new_reconciliation_failures": 0,
            "decomposition_failures": 0,
            "overall_status": "NO DATA",
        }

    old_failures = int(
        (df["old_recon_diff"].abs() > 0.01).sum()
    )

    new_failures = int(
        (df["new_recon_diff"].abs() > 0.01).sum()
    )

    decomposition_failures = int(
        (
            df["impact_decomposition_difference"].abs()
            > 0.01
        ).sum()
    )

    overall_status = (
        "PASS"
        if (
            old_failures == 0
            and new_failures == 0
            and decomposition_failures == 0
        )
        else "FAIL"
    )

    return {
        "policies": int(len(df)),
        "old_reconciliation_failures": old_failures,
        "new_reconciliation_failures": new_failures,
        "decomposition_failures": decomposition_failures,
        "overall_status": overall_status,
    }
