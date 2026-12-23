
import pandas as pd

from rating_engine import (
    reconcile,
    validate_data,
    factor_attribution,
)


# ============================================================
# INTERNAL HELPERS
# ============================================================

def _numeric(series, default=0.0):
    """Convert a pandas Series to numeric values safely."""
    return pd.to_numeric(series, errors="coerce").fillna(default)


def _normalise_flag(value):
    """Normalize common Y/N and boolean flag representations."""
    if pd.isna(value):
        return "N"

    value = str(value).strip().upper()

    if value in {"Y", "YES", "TRUE", "1"}:
        return "Y"

    return "N"


def _direction(value, tolerance=0.01):
    """Classify premium movement."""
    if value > tolerance:
        return "Increase"
    if value < -tolerance:
        return "Decrease"
    return "Unchanged"


def _safe_percentage(numerator, denominator):
    """Calculate a percentage without division-by-zero errors."""
    if denominator == 0:
        return 0.0

    return round((numerator / denominator) * 100, 2)


# ============================================================
# POLICY-LEVEL ANALYSIS
# ============================================================

def analyze_dataframe(
    df,
    dollar_threshold=100.0,
    pct_threshold=15.0,
    materiality_logic="OR",
):
    """
    Analyze policy-level premium changes.

    Materiality logic:
        OR:
            Material when dollar OR percentage threshold is reached.

        AND:
            Material when both dollar AND percentage thresholds are reached.

    Returns a DataFrame containing:
        - Old/new premium reconciliation
        - Dollar and percentage changes
        - Materiality classification
        - Premium movement direction
        - Factor-level attribution
        - Rating and non-rating effects
        - Coverage/exposure change indicators
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("The uploaded portfolio contains no policy records.")

    try:
        dollar_threshold = float(dollar_threshold)
        pct_threshold = float(pct_threshold)
    except (TypeError, ValueError):
        raise ValueError("Materiality thresholds must be numeric.")

    if dollar_threshold < 0 or pct_threshold < 0:
        raise ValueError("Materiality thresholds cannot be negative.")

    materiality_logic = str(materiality_logic).strip().upper()

    if materiality_logic not in {"OR", "AND"}:
        raise ValueError(
            "Invalid materiality logic. Select either OR or AND."
        )

    # --------------------------------------------------------
    # DATA VALIDATION
    # --------------------------------------------------------

    errors, _ = validate_data(df)

    if errors:
        raise ValueError("\n".join(errors))

    # --------------------------------------------------------
    # PREMIUM RECONCILIATION
    # --------------------------------------------------------

    result = reconcile(df).copy()

    if result.empty:
        raise ValueError("No policy results were produced by reconciliation.")

    required_result_columns = [
        "delta_dollars",
        "delta_pct",
        "rating_only_delta",
        "non_rating_effect",
    ]

    missing = [
        col for col in required_result_columns
        if col not in result.columns
    ]

    if missing:
        raise ValueError(
            "The rating engine did not return required analysis columns: "
            + ", ".join(missing)
        )

    # --------------------------------------------------------
    # NUMERIC NORMALIZATION
    # --------------------------------------------------------

    result["delta_dollars"] = _numeric(result["delta_dollars"])
    result["delta_pct"] = _numeric(result["delta_pct"])

    result["rating_only_delta"] = _numeric(
        result["rating_only_delta"]
    )

    result["non_rating_effect"] = _numeric(
        result["non_rating_effect"]
    )

    # --------------------------------------------------------
    # PREMIUM MOVEMENT DIRECTION
    # --------------------------------------------------------

    result["direction"] = result["delta_dollars"].apply(_direction)

    # --------------------------------------------------------
    # MATERIALITY ANALYSIS
    # --------------------------------------------------------

    dollar_test = (
        result["delta_dollars"].abs() >= dollar_threshold
    )

    pct_test = (
        result["delta_pct"].abs() >= pct_threshold
    )

    if materiality_logic == "AND":
        result["material"] = dollar_test & pct_test
    else:
        result["material"] = dollar_test | pct_test

    result["materiality_logic"] = materiality_logic

    result["dollar_threshold"] = dollar_threshold
    result["pct_threshold"] = pct_threshold

    result["dollar_threshold_met"] = dollar_test
    result["percentage_threshold_met"] = pct_test

    # --------------------------------------------------------
    # FACTOR-LEVEL ATTRIBUTION
    # --------------------------------------------------------

    def get_factor_drivers(row):
        try:
            bridge = factor_attribution(row, scope="total")

            if bridge is None or bridge.empty:
                return "No factor attribution available"

            if not {"Factor", "Impact"}.issubset(bridge.columns):
                return "Factor attribution returned an unexpected format"

            bridge = bridge.copy()
            bridge["Impact"] = pd.to_numeric(
                bridge["Impact"],
                errors="coerce"
            ).fillna(0.0)

            bridge = bridge.sort_values(
                "Impact",
                key=lambda values: values.abs(),
                ascending=False,
            )

            return "; ".join(
                f'{item["Factor"]}: {item["Impact"]:+,.2f}'
                for item in bridge.to_dict("records")
            )

        except Exception as exc:
            return f"Attribution unavailable: {str(exc)}"

    result["drivers"] = result.apply(get_factor_drivers, axis=1)

    # --------------------------------------------------------
    # RATING VS NON-RATING EFFECTS
    # --------------------------------------------------------

    result["rating_model_effect"] = result["rating_only_delta"]

    # The non-rating effect is the combined residual associated
    # with flagged coverage/exposure changes and interactions.
    result["non_rating_effect"] = result["non_rating_effect"]

    # --------------------------------------------------------
    # COVERAGE AND EXPOSURE CHANGE CLASSIFICATION
    # --------------------------------------------------------

    if "coverage_changed" not in result.columns:
        result["coverage_changed"] = "N"

    if "exposure_changed" not in result.columns:
        result["exposure_changed"] = "N"

    result["coverage_changed"] = (
        result["coverage_changed"].apply(_normalise_flag)
    )

    result["exposure_changed"] = (
        result["exposure_changed"].apply(_normalise_flag)
    )

    result["change_cause_flag"] = result.apply(
        lambda row: (
            "Coverage/exposure changed"
            if (
                row["coverage_changed"] == "Y"
                or row["exposure_changed"] == "Y"
            )
            else "No coverage/exposure change flagged"
        ),
        axis=1,
    )

    # --------------------------------------------------------
    # RECONCILIATION STATUS
    # --------------------------------------------------------

    if "reconciliation_status" not in result.columns:
        result["reconciliation_status"] = "NOT AVAILABLE"

    result["reconciliation_status"] = (
        result["reconciliation_status"]
        .fillna("NOT AVAILABLE")
        .astype(str)
        .str.upper()
    )

    # --------------------------------------------------------
    # FINAL RESULT
    # --------------------------------------------------------

    return result


# ============================================================
# SEGMENT-LEVEL ANALYSIS
# ============================================================

def segment_summary(df, group_columns=None):
    """
    Summarize premium dislocation by segment.

    Default segments:
        - Territory
        - Risk tier

    Supports alternative grouping columns such as:
        vehicle_type
        coverage_level
        deductible_level
        discount_level
    """

    if df is None or df.empty:
        return pd.DataFrame()

    group_columns = group_columns or [
        "territory",
        "risk_tier",
    ]

    if isinstance(group_columns, str):
        group_columns = [group_columns]

    missing_groups = [
        col for col in group_columns
        if col not in df.columns
    ]

    if missing_groups:
        raise ValueError(
            "Missing segment columns: " + ", ".join(missing_groups)
        )

    required_columns = [
        "policy_id",
        "old_premium",
        "new_premium",
        "delta_dollars",
        "delta_pct",
        "material",
        "direction",
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            "Missing columns for segment analysis: "
            + ", ".join(missing)
        )

    work = df.copy()

    work["old_premium"] = _numeric(work["old_premium"])
    work["new_premium"] = _numeric(work["new_premium"])
    work["delta_dollars"] = _numeric(work["delta_dollars"])
    work["delta_pct"] = _numeric(work["delta_pct"])

    work["material"] = (
        work["material"].fillna(False).astype(bool)
    )

    work["direction"] = (
        work["direction"].fillna("Unchanged")
    )

    if "change_cause_flag" not in work.columns:
        work["change_cause_flag"] = (
            "No coverage/exposure change flagged"
        )

    # --------------------------------------------------------
    # GROUPED SEGMENT AGGREGATION
    # --------------------------------------------------------

    result = (
        work.groupby(
            group_columns,
            dropna=False,
            as_index=False,
        )
        .agg(
            policies=("policy_id", "count"),
            old_premium=("old_premium", "sum"),
            new_premium=("new_premium", "sum"),
            dollar_change=("delta_dollars", "sum"),
            average_pct_change=("delta_pct", "mean"),
            material_count=("material", "sum"),

            increases=(
                "direction",
                lambda values: (values == "Increase").sum(),
            ),

            decreases=(
                "direction",
                lambda values: (values == "Decrease").sum(),
            ),

            unchanged=(
                "direction",
                lambda values: (values == "Unchanged").sum(),
            ),

            coverage_exposure_changed=(
                "change_cause_flag",
                lambda values: (
                    values == "Coverage/exposure changed"
                ).sum(),
            ),
        )
    )

    # --------------------------------------------------------
    # SEGMENT METRICS
    # --------------------------------------------------------

    result["portfolio_change_pct"] = result.apply(
        lambda row: _safe_percentage(
            row["dollar_change"],
            row["old_premium"],
        ),
        axis=1,
    )

    result["material_policy_pct"] = result.apply(
        lambda row: _safe_percentage(
            row["material_count"],
            row["policies"],
        ),
        axis=1,
    )

    result["increase_policy_pct"] = result.apply(
        lambda row: _safe_percentage(
            row["increases"],
            row["policies"],
        ),
        axis=1,
    )

    result["decrease_policy_pct"] = result.apply(
        lambda row: _safe_percentage(
            row["decreases"],
            row["policies"],
        ),
        axis=1,
    )

    result["unchanged_policy_pct"] = result.apply(
        lambda row: _safe_percentage(
            row["unchanged"],
            row["policies"],
        ),
        axis=1,
    )

    # Identify segments with the largest absolute premium movement.
    result["absolute_dollar_change"] = (
        result["dollar_change"].abs()
    )

    result = result.sort_values(
        "absolute_dollar_change",
        ascending=False,
    ).drop(columns=["absolute_dollar_change"])

    return result.round(2)


# ============================================================
# PORTFOLIO-LEVEL SUMMARY
# ============================================================

def portfolio_summary(df):
    """
    Calculate portfolio-level premium and policyholder metrics.
    """

    if df is None or df.empty:
        return {
            "policies": 0,
            "old_total": 0.0,
            "new_total": 0.0,
            "delta": 0.0,
            "portfolio_change_pct": 0.0,
            "material_count": 0,
            "increases": 0,
            "decreases": 0,
            "unchanged": 0,
            "coverage_changed": 0,
            "exposure_changed": 0,
            "rating_model_effect": 0.0,
            "non_rating_effect": 0.0,
            "reconciliation_failures": 0,
        }

    required_columns = [
        "old_premium",
        "new_premium",
        "delta_dollars",
        "material",
        "coverage_changed",
        "exposure_changed",
        "reconciliation_status",
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            "Missing columns for portfolio summary: "
            + ", ".join(missing)
        )

    old_total = float(_numeric(df["old_premium"]).sum())
    new_total = float(_numeric(df["new_premium"]).sum())

    delta = new_total - old_total

    material_count = int(
        df["material"].fillna(False).astype(bool).sum()
    )

    increases = int(
        (_numeric(df["delta_dollars"]) > 0.01).sum()
    )

    decreases = int(
        (_numeric(df["delta_dollars"]) < -0.01).sum()
    )

    unchanged = int(
        (_numeric(df["delta_dollars"]).abs() <= 0.01).sum()
    )

    coverage_changed = int(
        df["coverage_changed"]
        .apply(_normalise_flag)
        .eq("Y")
        .sum()
    )

    exposure_changed = int(
        df["exposure_changed"]
        .apply(_normalise_flag)
        .eq("Y")
        .sum()
    )

    reconciliation_failures = int(
        df["reconciliation_status"]
        .fillna("NOT AVAILABLE")
        .astype(str)
        .str.upper()
        .ne("PASS")
        .sum()
    )

    if "rating_model_effect" in df.columns:
        rating_model_effect = float(
            _numeric(df["rating_model_effect"]).sum()
        )
    else:
        rating_model_effect = 0.0

    if "non_rating_effect" in df.columns:
        non_rating_effect = float(
            _numeric(df["non_rating_effect"]).sum()
        )
    else:
        non_rating_effect = 0.0

    return {
        "policies": int(len(df)),

        "old_total": round(old_total, 2),

        "new_total": round(new_total, 2),

        "delta": round(delta, 2),

        "portfolio_change_pct": _safe_percentage(
            delta,
            old_total,
        ),

        "material_count": material_count,

        "material_policy_pct": _safe_percentage(
            material_count,
            len(df),
        ),

        "increases": increases,

        "decreases": decreases,

        "unchanged": unchanged,

        "coverage_changed": coverage_changed,

        "exposure_changed": exposure_changed,

        "rating_model_effect": round(
            rating_model_effect,
            2,
        ),

        "non_rating_effect": round(
            non_rating_effect,
            2,
        ),

        "reconciliation_failures": reconciliation_failures,
    }


# ============================================================
# SCENARIO COMPARISON SUMMARY
# ============================================================

def scenario_summary(
    scenario_df,
    baseline_column="new_premium",
):
    """
    Summarize a hypothetical pricing scenario.

    Required columns:
        - baseline_column (default: new_premium)
        - scenario_premium

    This function evaluates scenario outcomes only.
    It does not approve or implement pricing changes.
    """

    if scenario_df is None or scenario_df.empty:
        return {
            "policies": 0,
            "baseline_premium": 0.0,
            "scenario_premium": 0.0,
            "portfolio_change": 0.0,
            "portfolio_change_pct": 0.0,
            "increases": 0,
            "decreases": 0,
            "unchanged": 0,
            "largest_increase": 0.0,
            "largest_decrease": 0.0,
        }

    required_columns = [
        baseline_column,
        "scenario_premium",
    ]

    missing = [
        col for col in required_columns
        if col not in scenario_df.columns
    ]

    if missing:
        raise ValueError(
            "Missing scenario columns: " + ", ".join(missing)
        )

    base = pd.to_numeric(
        scenario_df[baseline_column],
        errors="coerce",
    )

    scenario = pd.to_numeric(
        scenario_df["scenario_premium"],
        errors="coerce",
    )

    if base.isna().any() or scenario.isna().any():
        raise ValueError(
            "Scenario premiums contain missing or non-numeric values."
        )

    if (base < 0).any() or (scenario < 0).any():
        raise ValueError(
            "Scenario and baseline premiums cannot be negative."
        )

    changes = scenario - base

    old_total = float(base.sum())
    new_total = float(scenario.sum())

    portfolio_change = new_total - old_total

    return {
        "policies": int(len(scenario_df)),

        "baseline_premium": round(old_total, 2),

        "scenario_premium": round(new_total, 2),

        "portfolio_change": round(portfolio_change, 2),

        "portfolio_change_pct": _safe_percentage(
            portfolio_change,
            old_total,
        ),

        "increases": int((changes > 0.01).sum()),

        "decreases": int((changes < -0.01).sum()),

        "unchanged": int((changes.abs() <= 0.01).sum()),

        "largest_increase": round(
            max(float(changes.max()), 0.0),
            2,
        ),

        "largest_decrease": round(
            min(float(changes.min()), 0.0),
            2,
        ),
    }
