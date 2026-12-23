import io
import json
import re
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from xml.sax.saxutils import escape

from analysis import (
    analyze_dataframe,
    segment_summary,
    portfolio_summary,
)

from rating_engine import (
    factor_attribution,
    validate_data,
    REQUIRED_COLUMNS,
)

from local_file_loader import (
    load_uploaded_file,
    clean_dataframe,
)

from privacy_mask import (
    mask_sensitive_dataframe,
)

from ai_analysis import (
    generate_ai_analysis,
    get_ai_client,
    test_ai_connection,
)

from langchain_core.messages import SystemMessage, HumanMessage

from floating_chatbot import (
    render_floating_chatbot,
)


# =========================================================
# PAGE CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Insurance Rating Dislocation Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>
    :root {
        --navy: #102a56;
        --blue: #2563eb;
        --blue-soft: #eaf2ff;
        --ink: #172b4d;
        --muted: #64748b;
        --line: #dbe6f5;
        --surface: #ffffff;
    }

    .stApp {
        background: #f4f7fc;
    }

    [data-testid="stHeader"] {
        background: rgba(244,247,252,.92);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #102a56 0%, #173b70 100%);
        border-right: 1px solid #244a7e;
    }

    [data-testid="stSidebar"] * {
        color: #f8fbff !important;
    }

    [data-testid="stSidebar"] input,
    [data-testid="stSidebar"] textarea,
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        color: #17365d !important;
        background: #ffffff !important;
    }

    [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
        background: rgba(255,255,255,.10);
        border: 1px dashed #9db9e5;
    }

    .main-header {
        color: #102a56;
        font-size: 31px;
        font-weight: 800;
        letter-spacing: -.7px;
        margin: 2px 0 3px 0;
    }

    .sub-header {
        color: #64748b;
        font-size: 14px;
        margin-bottom: 14px;
    }

    .section-header {
        color: #17365d;
        font-size: 21px;
        font-weight: 750;
        margin-top: 12px;
        margin-bottom: 10px;
    }

    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #dbe6f5;
        border-radius: 14px;
        padding: 15px 16px;
        box-shadow: 0 3px 12px rgba(25, 55, 100, .045);
        min-height: 112px;
    }

    div[data-testid="stMetricLabel"] {
        color: #64748b;
        font-weight: 600;
    }

    div[data-testid="stMetricValue"] {
        color: #102a56;
        font-weight: 800;
    }

    div[data-testid="stMetricDelta"] {
        font-weight: 650;
    }

    div[data-testid="stExpander"],
    div[data-testid="stDataFrame"],
    div[data-testid="stPlotlyChart"] {
        border-radius: 13px;
    }

    .dashboard-panel {
        background: #ffffff;
        border: 1px solid #dbe6f5;
        border-radius: 14px;
        padding: 15px 17px;
        box-shadow: 0 3px 12px rgba(25,55,100,.04);
    }

    .dashboard-kicker {
        color: #2563eb;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 1px;
        text-transform: uppercase;
    }

    .dashboard-insight {
        background: #eaf2ff;
        border: 1px solid #cfe0ff;
        border-radius: 13px;
        padding: 14px 16px;
        color: #17365d;
    }

    .info-text {
        color: #64748b;
        font-size: 12px;
    }

    button[kind="primary"] {
        background: #2563eb;
        border-color: #2563eb;
    }

    @media (max-width: 800px) {
        .main-header {
            font-size: 25px;
        }

        div[data-testid="stMetric"] {
            min-height: 96px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# CONSTANTS
# =========================================================

DEFAULT_DATA_PATH = (
    BASE_DIR / "data" / "synthetic_policy_portfolio_30.csv"
)

SUPPORTED_FORMATS = [
    "csv",
    "xlsx",
    "xls",
    "json",
    "txt",
    "pdf",
    "docx",
    "pptx",
]


# =========================================================
# GENERAL HELPERS
# =========================================================

def safe_float(value, default=0.0):

    try:
        if pd.isna(value):
            return default

        return float(value)

    except (TypeError, ValueError):
        return default


def money(value, currency="$"):

    value = safe_float(value)

    return f"{currency}{value:,.2f}"


def percentage(value):

    value = safe_float(value)

    return f"{value:,.2f}%"


def normalize_name(value):

    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(value).strip().lower(),
    ).strip("_")


def first_existing_column(df, candidates):

    if df is None or df.empty:
        return None

    normalized = {
        normalize_name(column): column
        for column in df.columns
    }

    for candidate in candidates:

        key = normalize_name(candidate)

        if key in normalized:
            return normalized[key]

    return None


def unique_values(df, column):

    if (
        df is None
        or df.empty
        or column not in df.columns
    ):
        return []

    return sorted(
        df[column]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )


def dataframe_download(df, filename):

    if df is None:
        return

    if not isinstance(df, pd.DataFrame):
        return

    csv_data = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download CSV",
        data=csv_data,
        file_name=filename,
        mime="text/csv",
        use_container_width=True,
    )


def show_dataframe(df, height=350):

    if df is None:
        st.info("No data available.")
        return

    if isinstance(df, pd.DataFrame):

        if df.empty:
            st.info("No records available.")
            return

        st.dataframe(
            df,
            use_container_width=True,
            height=height,
            hide_index=True,
        )

    else:
        st.write(df)


def get_value_from_summary(summary, candidates, default=0):

    if isinstance(summary, dict):

        normalized = {
            normalize_name(key): value
            for key, value in summary.items()
        }

        for candidate in candidates:

            key = normalize_name(candidate)

            if key in normalized:
                return normalized[key]

    elif isinstance(summary, pd.Series):

        normalized = {
            normalize_name(key): value
            for key, value in summary.items()
        }

        for candidate in candidates:

            key = normalize_name(candidate)

            if key in normalized:
                return normalized[key]

    return default


def to_boolean(value):

    if isinstance(value, bool):
        return value

    if pd.isna(value):
        return False

    return str(value).strip().lower() in {
        "true",
        "yes",
        "y",
        "1",
    }


def safe_percentage_change(old_value, new_value):

    old_value = safe_float(old_value)
    new_value = safe_float(new_value)

    if old_value == 0:
        return 0.0

    return (
        (new_value - old_value)
        / abs(old_value)
    ) * 100


# =========================================================
# QUALITY-CHECK HELPERS
# =========================================================

def numeric_series(df, column):
    return pd.to_numeric(df[column], errors="coerce")


def find_premium_columns(df):
    return (
        first_existing_column(
            df,
            ["old_premium", "old_total_premium", "previous_premium"],
        ),
        first_existing_column(
            df,
            ["new_premium", "new_total_premium", "renewal_premium"],
        ),
    )


def calculate_like_for_like_table(df):
    """Estimate rating-only movement while holding changed coverage/exposure inputs at old values."""

    result = df.copy(deep=True)

    old_col, new_col = find_premium_columns(result)

    if not old_col or not new_col:
        return pd.DataFrame(), "Old and new premium columns are required."

    old_p = numeric_series(result, old_col)
    new_p = numeric_series(result, new_col)

    lfl_new = new_p.copy()
    applied = []

    coverage_flag = first_existing_column(
        result,
        ["coverage_changed", "coverage_change_flag"],
    )

    exposure_flag = first_existing_column(
        result,
        ["exposure_changed", "exposure_change_flag"],
    )

    old_cov = first_existing_column(
        result,
        ["old_coverage_factor", "old_coverage_level_factor"],
    )

    new_cov = first_existing_column(
        result,
        ["new_coverage_factor", "new_coverage_level_factor"],
    )

    old_exp = first_existing_column(
        result,
        ["old_exposure", "previous_exposure", "old_exposure_units"],
    )

    new_exp = first_existing_column(
        result,
        ["new_exposure", "current_exposure", "new_exposure_units", "exposure"],
    )

    if coverage_flag and old_cov and new_cov:

        flag = result[coverage_flag].apply(to_boolean)

        old_values = numeric_series(result, old_cov)

        new_values = numeric_series(result, new_cov).replace(
            0,
            pd.NA,
        )

        ratio = (
            old_values / new_values
        ).replace(
            [float("inf"), -float("inf")],
            pd.NA,
        ).fillna(1.0)

        lfl_new = lfl_new * ratio.where(flag, 1.0)

        applied.append(
            "coverage factor held at old value for flagged policies"
        )

    if exposure_flag and old_exp and new_exp:

        flag = result[exposure_flag].apply(to_boolean)

        old_values = numeric_series(result, old_exp)

        new_values = numeric_series(result, new_exp).replace(
            0,
            pd.NA,
        )

        ratio = (
            old_values / new_values
        ).replace(
            [float("inf"), -float("inf")],
            pd.NA,
        ).fillna(1.0)

        lfl_new = lfl_new * ratio.where(flag, 1.0)

        applied.append(
            "exposure held at old value for flagged policies"
        )

    if not applied:

        return pd.DataFrame(), (
            "Like-for-like impact cannot be quantified: the dataset needs "
            "change flags and matching old/new coverage or exposure values."
        )

    result["observed_old_premium"] = old_p
    result["observed_new_premium"] = new_p
    result["like_for_like_new_premium"] = lfl_new

    result["observed_total_change"] = new_p - old_p

    result["rating_only_like_for_like_change"] = (
        lfl_new - old_p
    )

    result["estimated_non_rating_change"] = (
        (new_p - old_p)
        - (lfl_new - old_p)
    )

    result["like_for_like_change_pct"] = result.apply(
        lambda r: safe_percentage_change(
            r["observed_old_premium"],
            r["like_for_like_new_premium"],
        ),
        axis=1,
    )

    return result, (
        "Like-for-like estimate uses "
        + " and ".join(applied)
        + "."
    )


def build_reconciliation_table(df, factor_df=None):
    """Compare supplied premium movement with factor attribution."""

    old_col, new_col = find_premium_columns(df)

    if not old_col or not new_col:

        return pd.DataFrame([
            {
                "Check": "Old/new premium availability",
                "Result": "NOT TESTABLE",
                "Details": "Required old and new premium columns were not found.",
            }
        ])

    old_total = numeric_series(df, old_col).sum(min_count=1)
    new_total = numeric_series(df, new_col).sum(min_count=1)

    observed = new_total - old_total

    rows = [
        {
            "Check": "Observed old portfolio premium",
            "Result": "AVAILABLE",
            "Details": money(old_total),
        },
        {
            "Check": "Observed new portfolio premium",
            "Result": "AVAILABLE",
            "Details": money(new_total),
        },
        {
            "Check": "Observed premium movement",
            "Result": "AVAILABLE",
            "Details": money(observed),
        },
    ]

    if factor_df is not None and not factor_df.empty:

        impact_col = first_existing_column(
            factor_df,
            ["impact", "premium_impact", "contribution", "amount"],
        )

        if impact_col:

            factor_total = pd.to_numeric(
                factor_df[impact_col],
                errors="coerce",
            ).sum()

            gap = observed - factor_total

            status = (
                "PASS"
                if abs(gap) <= max(0.01, abs(observed) * 0.000001)
                else "REVIEW"
            )

            rows.append({
                "Check": "Factor attribution vs observed movement",
                "Result": status,
                "Details": (
                    f"Factor total {money(factor_total)}; "
                    f"unexplained difference {money(gap)}"
                ),
            })

        else:

            rows.append({
                "Check": "Factor attribution reconciliation",
                "Result": "NOT TESTABLE",
                "Details": "Attribution output has no recognized impact column.",
            })

    else:

        rows.append({
            "Check": "Factor attribution reconciliation",
            "Result": "NOT TESTABLE",
            "Details": "No factor attribution rows were available.",
        })

    base = first_existing_column(
        df,
        ["base_rate", "base_premium", "base_premium_amount"],
    )

    old_factors = [
        first_existing_column(df, [f"old_{x}_factor"])
        for x in ["territory", "vehicle", "risk", "coverage"]
    ]

    new_factors = [
        first_existing_column(df, [f"new_{x}_factor"])
        for x in ["territory", "vehicle", "risk", "coverage"]
    ]

    old_exp = first_existing_column(
        df,
        ["old_exposure", "old_exposure_units"],
    )

    new_exp = first_existing_column(
        df,
        ["new_exposure", "new_exposure_units", "exposure"],
    )

    if base and all(old_factors) and all(new_factors):

        old_calc = numeric_series(df, base)
        new_calc = numeric_series(df, base)

        for col in old_factors:
            old_calc = old_calc * numeric_series(df, col)

        for col in new_factors:
            new_calc = new_calc * numeric_series(df, col)

        if old_exp:
            old_calc = old_calc * numeric_series(df, old_exp)

        if new_exp:
            new_calc = new_calc * numeric_series(df, new_exp)

        old_gap = (
            old_calc - numeric_series(df, old_col)
        ).abs().max()

        new_gap = (
            new_calc - numeric_series(df, new_col)
        ).abs().max()

        tol = 0.01

        status = (
            "PASS"
            if max(
                safe_float(old_gap, float("inf")),
                safe_float(new_gap, float("inf")),
            ) <= tol
            else "REVIEW"
        )

        rows.append({
            "Check": "Reproduced old/new premiums",
            "Result": status,
            "Details": (
                f"Maximum old premium difference {money(old_gap)}; "
                f"maximum new premium difference {money(new_gap)}. "
                "Assumes base rate × listed factors × exposure."
            ),
        })

    else:

        rows.append({
            "Check": "Reproduced old/new premiums",
            "Result": "NOT TESTABLE",
            "Details": (
                "Need base_rate, old/new territory, vehicle, risk and "
                "coverage factors; exposure columns are used when supplied."
            ),
        })

    return pd.DataFrame(rows)


def build_scenario_results(df, scenario_a_pct, scenario_b_pct):

    old_col, new_col = find_premium_columns(df)

    if not new_col:
        return pd.DataFrame(), (
            "A new premium column is required to run scenarios."
        )

    baseline = numeric_series(df, new_col).fillna(0)

    rows = []

    for label, pct in [
        ("Scenario A", scenario_a_pct),
        ("Scenario B", scenario_b_pct),
    ]:

        simulated = baseline * (1 + pct / 100.0)
        change = simulated - baseline

        rows.append({
            "Scenario": label,
            "Illustrative adjustment (%)": pct,
            "Policies": len(df),
            "Policies with increase": int((change > 0.005).sum()),
            "Policies with decrease": int((change < -0.005).sum()),
            "Policies unchanged": int((change.abs() <= 0.005).sum()),
            "Baseline portfolio premium": baseline.sum(),
            "Illustrative portfolio premium": simulated.sum(),
            "Portfolio premium change": change.sum(),
            "Portfolio change (%)": safe_percentage_change(
                baseline.sum(),
                simulated.sum(),
            ),
        })

    return pd.DataFrame(rows), (
        "Scenarios apply a uniform illustrative percentage to each current "
        "new premium. They are not approved, filed, or recommended rates."
    )


# =========================================================
# MODEL METADATA
# =========================================================

def display_model_metadata(raw_df):

    metadata_fields = [
        ("Portfolio Name", ["portfolio_name"]),
        ("Old Model", ["old_model_name", "old_model"]),
        ("Old Model Version", ["old_model_version"]),
        ("New Model", ["new_model_name", "new_model"]),
        ("New Model Version", ["new_model_version"]),
        ("Old Effective Date", ["old_effective_date"]),
        ("New Effective Date", ["new_effective_date"]),
        ("Old Rating Plan", ["old_rating_plan"]),
        ("New Rating Plan", ["new_rating_plan"]),
        ("Comparison Period", ["comparison_period"]),
        ("Currency", ["currency"]),
    ]

    metadata = {}

    if isinstance(raw_df, pd.DataFrame) and not raw_df.empty:

        for label, candidates in metadata_fields:

            column = first_existing_column(
                raw_df,
                candidates,
            )

            if column:

                values = raw_df[column].dropna()

                if not values.empty:
                    metadata[label] = str(values.iloc[0])

    if not metadata:

        st.info(
            "Model metadata was not supplied in the uploaded dataset. "
            "Add model names, versions, effective dates, rating plans, "
            "and currency columns to display them."
        )

        return

    items = list(metadata.items())

    for start in range(0, len(items), 3):

        columns = st.columns(3)

        for index, (label, value) in enumerate(
            items[start:start + 3]
        ):

            with columns[index]:

                st.metric(
                    label=label,
                    value=value,
                )


# =========================================================
# DATA VALIDATION
# =========================================================

def run_validation(df):

    try:

        result = validate_data(df)

        errors = []
        warnings = []

        if isinstance(result, dict):

            errors = (
                result.get("errors", [])
                or result.get("issues", [])
            )

            warnings = result.get("warnings", [])

        elif isinstance(result, tuple):

            if len(result) >= 1:
                errors = result[0] or []

            if len(result) >= 2:
                warnings = result[1] or []

        elif isinstance(result, list):

            warnings = result

        return errors, warnings

    except Exception as exc:

        return (
            [f"Validation could not be completed: {exc}"],
            [],
        )


# =========================================================
# PRIVACY MASKING
# =========================================================

def create_masked_dataframe(raw_df):

    if raw_df is None:
        return None

    try:

        masked_df = mask_sensitive_dataframe(
            raw_df.copy(deep=True)
        )

        if isinstance(masked_df, pd.DataFrame):
            return masked_df

        return raw_df.copy(deep=True)

    except Exception as exc:

        st.warning(
            f"Privacy masking could not be completed: {exc}"
        )

        return raw_df.copy(deep=True)


# =========================================================
# PORTFOLIO ANALYSIS
# =========================================================

def run_portfolio_analysis(
    masked_df,
    dollar_threshold,
    pct_threshold,
    materiality_logic,
):

    results = analyze_dataframe(
        masked_df.copy(deep=True),
        dollar_threshold=dollar_threshold,
        pct_threshold=pct_threshold,
        materiality_logic=materiality_logic,
    )

    if not isinstance(results, pd.DataFrame):

        raise ValueError(
            "The analysis module did not return a DataFrame."
        )

    results = results.copy()

    old_premium_col = first_existing_column(
        results,
        ["old_premium", "old_total_premium"],
    )

    new_premium_col = first_existing_column(
        results,
        ["new_premium", "new_total_premium"],
    )

    delta_col = first_existing_column(
        results,
        [
            "premium_change",
            "premium_delta",
            "change_amount",
            "premium_difference",
        ],
    )

    pct_col = first_existing_column(
        results,
        [
            "premium_change_pct",
            "change_pct",
            "percentage_change",
        ],
    )

    if old_premium_col and new_premium_col:

        if not delta_col:

            results["premium_change"] = (
                pd.to_numeric(
                    results[new_premium_col],
                    errors="coerce",
                )
                -
                pd.to_numeric(
                    results[old_premium_col],
                    errors="coerce",
                )
            )

            delta_col = "premium_change"

        if not pct_col:

            results["premium_change_pct"] = results.apply(
                lambda row: safe_percentage_change(
                    row[old_premium_col],
                    row[new_premium_col],
                ),
                axis=1,
            )

            pct_col = "premium_change_pct"

    if delta_col:

        results["premium_direction"] = results[
            delta_col
        ].apply(
            lambda value:
                "Increase" if safe_float(value) > 0
                else "Decrease" if safe_float(value) < 0
                else "Unchanged"
        )

        results["absolute_premium_change"] = (
            results[delta_col].abs()
        )

    if "material" in results.columns:

        results["material_flag"] = (
            results["material"].apply(to_boolean)
        )

    elif "is_material" in results.columns:

        results["material_flag"] = (
            results["is_material"].apply(to_boolean)
        )

    else:

        results["material_flag"] = False

    return results


# =========================================================
# CHART HELPERS
# =========================================================

def show_premium_distribution(df):

    old_col = first_existing_column(
        df,
        ["old_premium", "old_total_premium"],
    )

    new_col = first_existing_column(
        df,
        ["new_premium", "new_total_premium"],
    )

    if not old_col or not new_col:
        st.info("Premium columns are not available.")
        return

    chart_df = pd.DataFrame({
        "Old Premium": pd.to_numeric(
            df[old_col],
            errors="coerce",
        ),
        "New Premium": pd.to_numeric(
            df[new_col],
            errors="coerce",
        ),
    })

    chart_df = chart_df.melt(
        var_name="Model",
        value_name="Premium",
    ).dropna()

    fig = px.histogram(
        chart_df,
        x="Premium",
        color="Model",
        barmode="overlay",
        opacity=0.65,
        title="Old vs New Premium Distribution",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


def show_direction_chart(df):

    if "premium_direction" not in df.columns:
        st.info("Premium direction is not available.")
        return

    counts = (
        df["premium_direction"]
        .value_counts()
        .rename_axis("Direction")
        .reset_index(name="Policies")
    )

    fig = px.bar(
        counts,
        x="Direction",
        y="Policies",
        color="Direction",
        title="Policy Premium Movement",
        text="Policies",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


# =========================================================
# PORTFOLIO SUMMARY
# =========================================================

def calculate_portfolio_metrics(df):

    old_col = first_existing_column(
        df,
        ["old_premium", "old_total_premium"],
    )

    new_col = first_existing_column(
        df,
        ["new_premium", "new_total_premium"],
    )

    delta_col = first_existing_column(
        df,
        [
            "premium_change",
            "premium_delta",
            "change_amount",
        ],
    )

    if old_col:

        old_total = pd.to_numeric(
            df[old_col],
            errors="coerce",
        ).fillna(0).sum()

    else:
        old_total = 0

    if new_col:

        new_total = pd.to_numeric(
            df[new_col],
            errors="coerce",
        ).fillna(0).sum()

    else:
        new_total = 0

    if delta_col:

        total_change = pd.to_numeric(
            df[delta_col],
            errors="coerce",
        ).fillna(0).sum()

    else:

        total_change = new_total - old_total

    change_pct = safe_percentage_change(
        old_total,
        new_total,
    )

    increases = 0
    decreases = 0
    unchanged = 0

    if "premium_direction" in df.columns:

        increases = int(
            (df["premium_direction"] == "Increase").sum()
        )

        decreases = int(
            (df["premium_direction"] == "Decrease").sum()
        )

        unchanged = int(
            (df["premium_direction"] == "Unchanged").sum()
        )

    material_count = 0

    if "material_flag" in df.columns:

        material_count = int(
            df["material_flag"].sum()
        )

    return {
        "policy_count": len(df),
        "old_total": old_total,
        "new_total": new_total,
        "total_change": total_change,
        "change_pct": change_pct,
        "increases": increases,
        "decreases": decreases,
        "unchanged": unchanged,
        "material_count": material_count,
    }


# =========================================================
# SEGMENT ANALYSIS
# =========================================================

def create_segment_analysis(df):

    try:

        result = segment_summary(
            df.copy(deep=True)
        )

        if isinstance(result, pd.DataFrame):
            return result

        return pd.DataFrame()

    except Exception as exc:

        st.error(
            f"Segment analysis could not be completed: {exc}"
        )

        return pd.DataFrame()


# =========================================================
# FACTOR ATTRIBUTION
# =========================================================

def create_factor_analysis(df):

    attribution_rows = []

    if df is None or df.empty:
        return pd.DataFrame()

    sample_df = df.head(500)

    for _, row in sample_df.iterrows():

        try:

            result = factor_attribution(
                row,
                scope="total",
            )

            if isinstance(result, pd.DataFrame):

                for _, factor_row in result.iterrows():

                    attribution_rows.append(
                        factor_row.to_dict()
                    )

            elif isinstance(result, dict):

                for factor_name, impact in result.items():

                    attribution_rows.append({
                        "factor": factor_name,
                        "impact": impact,
                    })

        except Exception:
            continue

    if not attribution_rows:
        return pd.DataFrame()

    attribution_df = pd.DataFrame(
        attribution_rows
    )

    factor_col = first_existing_column(
        attribution_df,
        ["factor", "factor_name", "name"],
    )

    impact_col = first_existing_column(
        attribution_df,
        [
            "impact",
            "premium_impact",
            "contribution",
            "amount",
        ],
    )

    if factor_col and impact_col:

        attribution_df[impact_col] = pd.to_numeric(
            attribution_df[impact_col],
            errors="coerce",
        ).fillna(0)

        summary = (
            attribution_df.groupby(factor_col)[impact_col]
            .sum()
            .reset_index()
            .sort_values(
                impact_col,
                ascending=False,
            )
        )

        return summary

    return attribution_df


# =========================================================
# AI ANALYSIS
# =========================================================

def generate_ai_report(analysis_df):

    if analysis_df is None or analysis_df.empty:

        return (
            "No analysis data is available. "
            "Upload a dataset and run the analysis first."
        )

    return generate_ai_analysis(
        analysis_df.copy(deep=True)
    )


# =========================================================
# REPORT AND DOWNLOAD HELPERS
# =========================================================

def dataframe_to_excel_bytes(sheets):

    output = io.BytesIO()

    with pd.ExcelWriter(
        output,
        engine="openpyxl",
    ) as writer:

        for sheet_name, dataframe in sheets.items():

            if isinstance(dataframe, pd.DataFrame):
                export_df = dataframe.copy()
            else:
                export_df = pd.DataFrame(dataframe)

            safe_sheet_name = re.sub(
                r"[\[\]:*?/\\]",
                "_",
                str(sheet_name),
            )[:31]

            if export_df.empty:

                export_df = pd.DataFrame({
                    "Information": ["No records available"]
                })

            export_df.to_excel(
                writer,
                sheet_name=safe_sheet_name,
                index=False,
            )

            worksheet = writer.sheets[safe_sheet_name]

            worksheet.freeze_panes = "A2"
            worksheet.auto_filter.ref = worksheet.dimensions

            for column_cells in worksheet.columns:

                values = [
                    len(str(cell.value or ""))
                    for cell in column_cells
                ]

                width = min(
                    max(max(values, default=10) + 2, 12),
                    48,
                )

                worksheet.column_dimensions[
                    column_cells[0].column_letter
                ].width = width

    output.seek(0)

    return output.getvalue()


def get_report_segment_tables(df):

    dimensions = [
        column
        for column in [
            "territory",
            "vehicle_type",
            "risk_tier",
            "coverage_level",
        ]
        if column in df.columns
    ]

    tables = {}

    for dimension in dimensions:

        try:

            result = segment_summary(
                df.copy(deep=True),
                group_columns=[dimension],
            )

            if isinstance(result, pd.DataFrame):
                tables[f"Segment_{dimension}"] = result

        except Exception as exc:

            tables[f"Segment_{dimension}"] = pd.DataFrame({
                "Segment analysis error": [str(exc)]
            })

    return tables


def get_validation_export(df, errors, warnings):

    rows = []

    for item in errors:

        rows.append({
            "Severity": "Error",
            "Validation Result": str(item),
        })

    for item in warnings:

        rows.append({
            "Severity": "Warning",
            "Validation Result": str(item),
        })

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    for column in missing:

        rows.append({
            "Severity": "Error",
            "Validation Result": f"Missing required column: {column}",
        })

    if not rows:

        rows.append({
            "Severity": "Info",
            "Validation Result": (
                "No validation errors or warnings were returned."
            ),
        })

    return pd.DataFrame(rows)


def build_customer_explanation(metrics, factor_df, analysis_df):

    old_total = metrics["old_total"]
    new_total = metrics["new_total"]
    change = metrics["total_change"]
    pct = metrics["change_pct"]

    if change > 0:

        opening = (
            f"The total premium in this dataset increased from "
            f"{money(old_total)} to {money(new_total)}, a change of "
            f"{money(change)} ({percentage(pct)})."
        )

    elif change < 0:

        opening = (
            f"The total premium in this dataset decreased from "
            f"{money(old_total)} to {money(new_total)}, a change of "
            f"{money(abs(change))} ({percentage(abs(pct))})."
        )

    else:

        opening = (
            f"The total premium in this dataset remained unchanged at "
            f"{money(new_total)}."
        )

    paragraphs = [
        "CUSTOMER-FRIENDLY PREMIUM EXPLANATION",
        opening,
        (
            f"Across {metrics['policy_count']:,} policies, "
            f"{metrics['increases']:,} premiums increased, "
            f"{metrics['decreases']:,} decreased, and "
            f"{metrics['unchanged']:,} remained unchanged."
        ),
    ]

    if factor_df is not None and not factor_df.empty:

        factor_col = first_existing_column(
            factor_df,
            ["factor", "factor_name", "name"],
        )

        impact_col = first_existing_column(
            factor_df,
            ["impact", "premium_impact", "contribution", "amount"],
        )

        if factor_col and impact_col:

            factor_view = factor_df[
                [factor_col, impact_col]
            ].copy()

            factor_view[impact_col] = pd.to_numeric(
                factor_view[impact_col],
                errors="coerce",
            )

            factor_view = factor_view.dropna(
                subset=[impact_col]
            )

            factor_view = factor_view.sort_values(
                impact_col,
                ascending=False,
            )

            positive = factor_view[
                factor_view[impact_col] > 0
            ].head(3)

            negative = factor_view[
                factor_view[impact_col] < 0
            ].sort_values(
                impact_col
            ).head(3)

            if not positive.empty:

                details = "; ".join(
                    f"{row[factor_col]} contributed an estimated "
                    f"{money(row[impact_col])}"
                    for _, row in positive.iterrows()
                )

                paragraphs.append(
                    "The largest positive factor contributions in the "
                    f"calculated factor bridge were: {details}."
                )

            if not negative.empty:

                details = "; ".join(
                    f"{row[factor_col]} reduced the premium by an estimated "
                    f"{money(abs(row[impact_col]))}"
                    for _, row in negative.iterrows()
                )

                paragraphs.append(
                    "Some factors offset the increase: "
                    + details
                    + "."
                )

        else:

            paragraphs.append(
                "A factor bridge was calculated, but its columns could not "
                "be identified for a plain-language factor explanation."
            )

    else:

        paragraphs.append(
            "A factor-level explanation was not available from the supplied "
            "data, so this report does not attribute the change to a specific factor."
        )

    coverage_col = first_existing_column(
        analysis_df,
        ["coverage_changed"],
    )

    exposure_col = first_existing_column(
        analysis_df,
        ["exposure_changed"],
    )

    coverage_count = (
        int(analysis_df[coverage_col].apply(to_boolean).sum())
        if coverage_col else None
    )

    exposure_count = (
        int(analysis_df[exposure_col].apply(to_boolean).sum())
        if exposure_col else None
    )

    if coverage_count is not None or exposure_count is not None:

        changes = []

        if coverage_count is not None:
            changes.append(
                f"{coverage_count:,} policies flagged for coverage changes"
            )

        if exposure_count is not None:
            changes.append(
                f"{exposure_count:,} policies flagged for exposure changes"
            )

        paragraphs.append(
            "The supplied records also identify "
            + " and ".join(changes)
            + ". These changes can affect premiums independently of rating-factor "
            "updates and should be reviewed separately."
        )

    paragraphs.extend([
        (
            "What this means: the factor bridge estimates how the supplied "
            "rating inputs contributed to the premium movement. It is not, by "
            "itself, proof that every customer's increase was caused only by "
            "a rate change."
        ),
        (
            "Before communicating an individual renewal price, the insurer "
            "should confirm the policy's own old and new inputs, applicable "
            "rating plan and effective dates, discounts, coverage, exposure, "
            "and any filed-rate requirements."
        ),
    ])

    return "\n\n".join(paragraphs)


def create_customer_report_pdf(
    metrics,
    explanation,
    ai_text,
    factor_df,
    segment_tables,
    validation_df,
    model_metadata,
):

    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import (
        getSampleStyleSheet,
        ParagraphStyle,
    )
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer,
        Table,
        TableStyle,
    )

    output = io.BytesIO()

    doc = SimpleDocTemplate(
        output,
        pagesize=A4,
        rightMargin=16 * mm,
        leftMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title="Insurance Rating Analysis Report",
    )

    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="SmallBody",
        parent=styles["BodyText"],
        fontSize=8,
        leading=11,
        spaceAfter=5,
    ))

    styles.add(ParagraphStyle(
        name="ReportTitle",
        parent=styles["Title"],
        fontSize=19,
        leading=23,
        alignment=TA_LEFT,
        textColor=colors.HexColor("#17365D"),
    ))

    story = [
        Paragraph(
            "Insurance Rating Analysis Report",
            styles["ReportTitle"],
        ),
        Paragraph(
            "Customer-friendly explanation and supporting actuarial analysis",
            styles["SmallBody"],
        ),
        Spacer(1, 8),
    ]

    summary_data = [
        ["Measure", "Result"],
        ["Policies analyzed", f"{metrics['policy_count']:,}"],
        ["Previous portfolio premium", money(metrics["old_total"])],
        ["New portfolio premium", money(metrics["new_total"])],
        ["Total premium movement", money(metrics["total_change"])],
        ["Percentage movement", percentage(metrics["change_pct"])],
        ["Premium increases", f"{metrics['increases']:,}"],
        ["Premium decreases", f"{metrics['decreases']:,}"],
        ["Unchanged premiums", f"{metrics['unchanged']:,}"],
        ["Material policies", f"{metrics['material_count']:,}"],
    ]

    table = Table(
        summary_data,
        colWidths=[78 * mm, 82 * mm],
        repeatRows=1,
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D5DCE5")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))

    story += [
        Paragraph("1. Portfolio summary", styles["Heading2"]),
        table,
        Spacer(1, 10),
        Paragraph("2. Why did the premium change?", styles["Heading2"]),
    ]

    for paragraph in explanation.split("\n\n"):

        story.append(
            Paragraph(
                escape(paragraph).replace("\n", "<br/>"),
                styles["SmallBody"],
            )
        )

    if model_metadata:

        story += [
            Paragraph(
                "3. Model and comparison information",
                styles["Heading2"],
            ),
        ]

        meta_data = [
            ["Field", "Supplied value"]
        ]

        meta_data.extend([
            [escape(str(k)), escape(str(v))]
            for k, v in model_metadata.items()
        ])

        meta_table = Table(
            meta_data,
            colWidths=[65 * mm, 95 * mm],
            repeatRows=1,
        )

        meta_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D5DCE5")),
            ("PADDING", (0, 0), (-1, -1), 5),
        ]))

        story.append(meta_table)

    story.append(
        Paragraph("4. Factor bridge", styles["Heading2"])
    )

    if factor_df is not None and not factor_df.empty:

        factor_display = factor_df.copy().head(30)

        data = [
            [escape(str(c)) for c in factor_display.columns]
        ]

        for _, row in factor_display.iterrows():

            data.append([
                escape(str(v))[:100]
                for v in row.tolist()
            ])

        factor_table = Table(
            data,
            repeatRows=1,
            hAlign="LEFT",
        )

        factor_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#D5DCE5")),
            ("FONTSIZE", (0, 0), (-1, -1), 7),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]))

        story.append(factor_table)

    else:

        story.append(
            Paragraph(
                "Factor attribution was not available for this dataset.",
                styles["SmallBody"],
            )
        )

    story.append(
        Paragraph("5. Segment analysis", styles["Heading2"])
    )

    if segment_tables:

        for name, segment_df in segment_tables.items():

            story.append(
                Paragraph(
                    escape(name),
                    styles["Heading3"],
                )
            )

            if segment_df is not None and not segment_df.empty:

                view = segment_df.head(20)

                data = [
                    [escape(str(c)) for c in view.columns]
                ]

                for _, row in view.iterrows():

                    data.append([
                        escape(str(v))[:80]
                        for v in row.tolist()
                    ])

                seg_table = Table(
                    data,
                    repeatRows=1,
                    hAlign="LEFT",
                )

                seg_table.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE6F1")),
                    ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#B8C5D1")),
                    ("FONTSIZE", (0, 0), (-1, -1), 6.5),
                    ("PADDING", (0, 0), (-1, -1), 3),
                ]))

                story.append(seg_table)

    else:

        story.append(
            Paragraph(
                "No supported segment dimensions were available.",
                styles["SmallBody"],
            )
        )

    story.append(
        Paragraph("6. Validation results", styles["Heading2"])
    )

    if validation_df is not None and not validation_df.empty:

        data = [
            ["Severity", "Validation result"]
        ]

        for _, row in validation_df.iterrows():

            data.append([
                escape(str(row.get("Severity", ""))),
                escape(str(row.get("Validation Result", "")))[:350],
            ])

        val_table = Table(
            data,
            colWidths=[25 * mm, 135 * mm],
            repeatRows=1,
        )

        val_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#D5DCE5")),
            ("FONTSIZE", (0, 0), (-1, -1), 7),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]))

        story.append(val_table)

    if ai_text:

        story.append(
            Paragraph("7. AI analysis", styles["Heading2"])
        )

        for paragraph in str(ai_text).splitlines():

            if paragraph.strip():

                story.append(
                    Paragraph(
                        escape(paragraph),
                        styles["SmallBody"],
                    )
                )

    story += [
        Spacer(1, 10),
        Paragraph(
            "Important customer and governance notice",
            styles["Heading2"],
        ),
        Paragraph(
            "This report is based on the data supplied to the application. "
            "Factor attribution is an analytical estimate and may depend on "
            "the supplied model structure and assumptions. It does not establish "
            "that a premium change is fair, legally compliant, or caused solely "
            "by a filed-rate change. Missing metadata, validation findings, "
            "coverage changes, exposure changes, discounts, and policy-specific "
            "circumstances must be reviewed. AI-generated text is explanatory "
            "decision support, not a rate approval or a substitute for an "
            "individual policy review by the insurer and qualified actuarial staff.",
            styles["SmallBody"],
        ),
    ]

    doc.build(story)

    output.seek(0)

    return output.getvalue()


def build_model_metadata_dict(raw_df):

    fields = [
        ("Portfolio Name", ["portfolio_name"]),
        ("Old Model", ["old_model_name", "old_model"]),
        ("Old Model Version", ["old_model_version"]),
        ("New Model", ["new_model_name", "new_model"]),
        ("New Model Version", ["new_model_version"]),
        ("Old Effective Date", ["old_effective_date"]),
        ("New Effective Date", ["new_effective_date"]),
        ("Old Rating Plan", ["old_rating_plan"]),
        ("New Rating Plan", ["new_rating_plan"]),
        ("Comparison Period", ["comparison_period"]),
        ("Currency", ["currency"]),
    ]

    result = {}

    if isinstance(raw_df, pd.DataFrame) and not raw_df.empty:

        for label, candidates in fields:

            col = first_existing_column(
                raw_df,
                candidates,
            )

            if col:

                values = raw_df[col].dropna()

                if not values.empty:
                    result[label] = str(values.iloc[0])

    return result


def render_report_downloads(
    analysis_df,
    raw_df,
    factor_df,
    validation_errors,
    validation_warnings,
    ai_text,
):

    metrics = calculate_portfolio_metrics(
        analysis_df
    )

    segment_tables = get_report_segment_tables(
        analysis_df
    )

    validation_df = get_validation_export(
        analysis_df,
        validation_errors,
        validation_warnings,
    )

    explanation = build_customer_explanation(
        metrics,
        factor_df,
        analysis_df,
    )

    metadata = build_model_metadata_dict(
        raw_df
    )

    st.markdown("### Download complete analysis report")

    st.write(
        "The downloads combine policy analysis, segment analysis, factor "
        "attribution, validation results and the available AI explanation."
    )

    workbook_sheets = {
        "Portfolio_Summary": pd.DataFrame(
            [
                {"Metric": key, "Value": value}
                for key, value in metrics.items()
            ]
        ),
        "Policy_Analysis": analysis_df,
        "Factor_Bridge": (
            factor_df
            if isinstance(factor_df, pd.DataFrame)
            else pd.DataFrame()
        ),
        "Validation_Results": validation_df,
        "Customer_Explanation": pd.DataFrame({
            "Customer-friendly explanation": explanation.split("\n\n")
        }),
        "AI_Analysis": pd.DataFrame({
            "AI analysis": str(
                ai_text or "AI analysis has not been generated."
            ).splitlines()
        }),
    }

    workbook_sheets.update(segment_tables)

    col1, col2, col3 = st.columns(3)

    with col1:

        try:

            pdf_bytes = create_customer_report_pdf(
                metrics,
                explanation,
                ai_text,
                factor_df,
                segment_tables,
                validation_df,
                metadata,
            )

            st.download_button(
                "Download customer report (PDF)",
                data=pdf_bytes,
                file_name="insurance_rating_customer_report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

        except ImportError:

            st.error(
                "PDF export requires ReportLab. "
                "Install it with: pip install reportlab"
            )

        except Exception as exc:

            st.error(
                f"PDF report could not be created: {exc}"
            )

    with col2:

        try:

            excel_bytes = dataframe_to_excel_bytes(
                workbook_sheets
            )

            st.download_button(
                "Download complete workbook (Excel)",
                data=excel_bytes,
                file_name="insurance_rating_complete_analysis.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )

        except ImportError:

            st.error(
                "Excel export requires openpyxl. "
                "Install it with: pip install openpyxl"
            )

        except Exception as exc:

            st.error(
                f"Excel workbook could not be created: {exc}"
            )

    with col3:

        text_report = (
            "INSURANCE RATING ANALYSIS REPORT\n\n"
            + explanation
            + "\n\nAI ANALYSIS\n"
            + str(ai_text or "AI analysis has not been generated.")
            + "\n\nVALIDATION RESULTS\n"
            + validation_df.to_string(index=False)
        )

        st.download_button(
            "Download explanation (TXT)",
            data=text_report.encode("utf-8"),
            file_name="insurance_rating_customer_explanation.txt",
            mime="text/plain",
            use_container_width=True,
        )

    with st.expander(
        "Preview customer-friendly explanation",
        expanded=False,
    ):

        st.markdown(explanation)


# =========================================================
# DATA LOADING
# =========================================================

def load_default_data():

    if not DEFAULT_DATA_PATH.exists():
        return None

    try:

        raw_df = pd.read_csv(
            DEFAULT_DATA_PATH
        )

        return clean_dataframe(raw_df)

    except Exception as exc:

        st.error(
            f"Default dataset could not be loaded: {exc}"
        )

        return None


def load_uploaded_data(uploaded_file):

    try:

        raw_df = load_uploaded_file(
            uploaded_file
        )

        cleaned_df = clean_dataframe(
            raw_df
        )

        if not isinstance(cleaned_df, pd.DataFrame):

            raise ValueError(
                "The uploaded file did not produce a valid DataFrame."
            )

        return cleaned_df

    except Exception as exc:

        st.error(
            f"File loading failed: {exc}"
        )

        return None


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title(
    "Insurance Rating Analyzer"
)

st.sidebar.caption(
    "AI-powered rating dislocation analysis"
)


# =========================================================
# LEFT SIDEBAR NAVIGATION
# =========================================================

st.sidebar.divider()

st.sidebar.subheader(
    "Dashboard Navigation"
)

NAV_SECTIONS = [
    "Overview",
    "Policy Analysis",
    "Segment Analysis",
    "Factor Bridge",
    "AI Analyzer",
]

selected_section = st.sidebar.radio(
    "Select a section",
    options=NAV_SECTIONS,
    index=0,
    key="dashboard_navigation",
    label_visibility="collapsed",
)


st.sidebar.divider()

st.sidebar.subheader(
    "Data Source"
)

uploaded_file = st.sidebar.file_uploader(
    "Upload policy portfolio",
    type=SUPPORTED_FORMATS,
    help=(
        "Supported formats: CSV, Excel, JSON, TXT, "
        "PDF, DOCX, and PPTX."
    ),
)

use_default_data = st.sidebar.checkbox(
    "Use default sample dataset",
    value=uploaded_file is None,
)

st.sidebar.divider()

st.sidebar.subheader(
    "Materiality Settings"
)

dollar_threshold = st.sidebar.number_input(
    "Dollar change threshold",
    min_value=0.0,
    value=100.0,
    step=50.0,
)

pct_threshold = st.sidebar.number_input(
    "Percentage change threshold",
    min_value=0.0,
    value=15.0,
    step=1.0,
)

materiality_logic = st.sidebar.selectbox(
    "Materiality condition",
    options=["OR", "AND"],
    index=0,
    help=(
        "OR: material if either threshold is met. "
        "AND: material only if both thresholds are met."
    ),
)

st.sidebar.divider()

st.sidebar.caption(
    "All pricing decisions require human actuarial review."
)


# =========================================================
# LOAD SOURCE DATA
# =========================================================

raw_df = None

if uploaded_file is not None:

    raw_df = load_uploaded_data(
        uploaded_file
    )

elif use_default_data:

    raw_df = load_default_data()


if raw_df is None or raw_df.empty:

    st.markdown(
        '<div class="main-header">'
        'Insurance Rating Dislocation Analyzer'
        '</div>',
        unsafe_allow_html=True,
    )

    st.info(
        "Upload a policy dataset or select the default "
        "sample dataset from the sidebar to begin."
    )

    st.stop()


# Keep original source separately in session state.
st.session_state["original_uploaded_data"] = (
    raw_df.copy(deep=True)
)


# =========================================================
# PRIVACY MASKING AND VALIDATION
# =========================================================

masked_df = create_masked_dataframe(
    raw_df
)

st.session_state["analysis_dataframe"] = (
    masked_df.copy(deep=True)
)

validation_errors, validation_warnings = run_validation(
    masked_df
)


# =========================================================
# RUN ANALYSIS
# =========================================================

try:

    analysis_df = run_portfolio_analysis(
        masked_df=masked_df,
        dollar_threshold=dollar_threshold,
        pct_threshold=pct_threshold,
        materiality_logic=materiality_logic,
    )

    st.session_state["analysis_results"] = (
        analysis_df.copy(deep=True)
    )

except Exception as exc:

    st.error(
        f"Portfolio analysis failed: {exc}"
    )

    st.stop()


# =========================================================
# HEADER
# =========================================================

st.markdown(
    '<div class="main-header">'
    'Insurance Rating Dislocation Analyzer'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="sub-header">'
    'Analyze premium changes, rating factors, '
    'policyholder impact, and pricing scenarios.'
    '</div>',
    unsafe_allow_html=True,
)


# =========================================================
# PORTFOLIO METRICS
# =========================================================

metrics = calculate_portfolio_metrics(
    analysis_df
)


# =========================================================
# SECTION 1: OVERVIEW
# =========================================================

if selected_section == "Overview":

    st.markdown(
        '<div class="section-header">Executive Portfolio Overview</div>',
        unsafe_allow_html=True,
    )

    st.caption(
        "A consolidated view of premium movement, "
        "policyholder impact and data quality."
    )

    # Executive KPI row
    k1, k2, k3, k4 = st.columns(4)

    with k1:
        st.metric(
            "Total Policies",
            f"{metrics['policy_count']:,}",
        )

    with k2:
        st.metric(
            "Previous Portfolio Premium",
            money(metrics["old_total"]),
        )

    with k3:
        st.metric(
            "Current Portfolio Premium",
            money(metrics["new_total"]),
        )

    with k4:
        st.metric(
            "Total Premium Movement",
            money(metrics["total_change"]),
            delta=percentage(metrics["change_pct"]),
        )

    k5, k6, k7, k8 = st.columns(4)

    with k5:
        st.metric(
            "Premium Increases",
            f"{metrics['increases']:,}",
        )

    with k6:
        st.metric(
            "Premium Decreases",
            f"{metrics['decreases']:,}",
        )

    with k7:
        st.metric(
            "Unchanged Policies",
            f"{metrics['unchanged']:,}",
        )

    with k8:
        st.metric(
            "Material Policies",
            f"{metrics['material_count']:,}",
        )

    st.markdown(
        '<div class="section-header">Portfolio Performance</div>',
        unsafe_allow_html=True,
    )

    chart_col1, chart_col2 = st.columns(
        [1.15, 0.85],
        gap="large",
    )

    with chart_col1:
        show_premium_distribution(analysis_df)

    with chart_col2:
        show_direction_chart(analysis_df)

    movement = (
        "increased"
        if metrics["total_change"] > 0
        else "decreased"
        if metrics["total_change"] < 0
        else "remained unchanged"
    )

    insight_text = (
        f"Across {metrics['policy_count']:,} policies, total premium "
        f"{movement} by {money(abs(metrics['total_change']))} "
        f"({percentage(abs(metrics['change_pct']))}). "
        f"{metrics['material_count']:,} policies meet the configured "
        "materiality rule. Review the factor bridge and like-for-like "
        "analysis before attributing the movement to rating changes."
    )

    st.markdown(
        f'<div class="dashboard-insight">'
        f'<div class="dashboard-kicker">Executive insight</div>'
        f'<div>{escape(insight_text)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    lower_left = st.container()

    with lower_left:

        st.markdown(
            '<div class="section-header">Portfolio Summary</div>',
            unsafe_allow_html=True,
        )

        try:

            summary = portfolio_summary(
                analysis_df.copy(deep=True)
            )

            if isinstance(summary, dict):

                show_dataframe(
                    pd.DataFrame(
                        summary.items(),
                        columns=["Metric", "Value"],
                    )
                )

            elif isinstance(summary, pd.DataFrame):

                show_dataframe(summary)

            else:

                st.write(summary)

        except Exception as exc:

            st.warning(
                f"Portfolio summary could not be generated: {exc}"
            )


# =========================================================
# SECTION 2: POLICY ANALYSIS
# =========================================================

if selected_section == "Policy Analysis":

    st.markdown(
        '<div class="section-header">'
        'Policy-Level Analysis'
        '</div>',
        unsafe_allow_html=True,
    )

    search_text = st.text_input(
        "Search policy records",
        placeholder="Search by policy ID or visible field...",
    )

    filtered_df = analysis_df.copy()

    if search_text.strip():

        search_columns = [
            column
            for column in filtered_df.columns
            if (
                "policy" in normalize_name(column)
                or "id" == normalize_name(column)
            )
        ]

        if search_columns:

            mask = pd.Series(
                False,
                index=filtered_df.index,
            )

            for column in search_columns:

                mask |= (
                    filtered_df[column]
                    .astype(str)
                    .str.contains(
                        search_text,
                        case=False,
                        na=False,
                    )
                )

            filtered_df = filtered_df[mask]

    direction_filter = st.multiselect(
        "Filter premium movement",
        options=[
            "Increase",
            "Decrease",
            "Unchanged",
        ],
        default=[
            "Increase",
            "Decrease",
            "Unchanged",
        ],
    )

    if (
        direction_filter
        and "premium_direction" in filtered_df.columns
    ):

        filtered_df = filtered_df[
            filtered_df["premium_direction"].isin(
                direction_filter
            )
        ]

    material_filter = st.selectbox(
        "Materiality filter",
        options=[
            "All policies",
            "Material only",
            "Non-material only",
        ],
    )

    if "material_flag" in filtered_df.columns:

        if material_filter == "Material only":

            filtered_df = filtered_df[
                filtered_df["material_flag"]
            ]

        elif material_filter == "Non-material only":

            filtered_df = filtered_df[
                ~filtered_df["material_flag"]
            ]

    st.caption(
        f"Showing {len(filtered_df):,} policies."
    )

    show_dataframe(
        filtered_df,
        height=450,
    )

    dataframe_download(
        filtered_df,
        "policy_analysis.csv",
    )

    # -----------------------------------------------------
    # LIKE-FOR-LIKE POLICY IMPACT QUALITY CHECK
    # -----------------------------------------------------

    st.divider()

    st.markdown(
        "**Like-for-Like Policy Impact Quality Check**"
    )

    lfl_df, lfl_note = calculate_like_for_like_table(
        analysis_df
    )

    st.caption(lfl_note)

    if not lfl_df.empty:

        policy_key_col = first_existing_column(
            lfl_df,
            [
                "policy_id",
                "policy_number",
                "policy_no",
                "policy_reference",
                "id",
            ],
        )

        lfl_cols = [
            c
            for c in [
                policy_key_col,
                "observed_old_premium",
                "observed_new_premium",
                "observed_total_change",
                "like_for_like_new_premium",
                "rating_only_like_for_like_change",
                "estimated_non_rating_change",
                "like_for_like_change_pct",
            ]
            if c and c in lfl_df.columns
        ]

        show_dataframe(
            lfl_df[lfl_cols],
            height=300,
        )

        st.caption(
            "Rating-only impact is estimated by holding changed "
            "coverage/exposure inputs at their old values. The remaining "
            "difference is grouped as estimated non-rating impact; it is "
            "not split into causal components unless the data supports that split."
        )

    # -----------------------------------------------------
    # WARNINGS - POLICY ANALYSIS ONLY
    # -----------------------------------------------------

    st.divider()

    st.markdown(
        '<div class="section-header">Warnings</div>',
        unsafe_allow_html=True,
    )

    if validation_errors:

        for error in validation_errors:
            st.error(str(error))

    if validation_warnings:

        for warning in validation_warnings:
            st.warning(str(warning))

    if not validation_errors and not validation_warnings:

        st.success(
            "No data validation warnings or errors were found."
        )

    # -----------------------------------------------------
    # MODEL INFORMATION - POLICY ANALYSIS ONLY
    # -----------------------------------------------------

    st.divider()

    with st.expander(
        "Model Information",
        expanded=False,
    ):

        display_model_metadata(raw_df)


# =========================================================
# SECTION 3: SEGMENT ANALYSIS
# =========================================================

if selected_section == "Segment Analysis":

    st.markdown(
        '<div class="section-header">'
        'Segment-Level Analysis'
        '</div>',
        unsafe_allow_html=True,
    )

    available_dimensions = [
        column
        for column in [
            "territory",
            "vehicle_type",
            "risk_tier",
            "coverage_level",
        ]
        if column in analysis_df.columns
    ]

    if not available_dimensions:

        st.info(
            "No standard segment columns were found. "
            "Expected columns include territory, vehicle_type, "
            "risk_tier, and coverage_level."
        )

    else:

        selected_dimension = st.selectbox(
            "Select segment dimension",
            options=available_dimensions,
        )

        try:

            segment_df = segment_summary(
                analysis_df.copy(deep=True),
                group_columns=[selected_dimension],
            )

            show_dataframe(
                segment_df,
                height=400,
            )

            if isinstance(segment_df, pd.DataFrame):

                dataframe_download(
                    segment_df,
                    "segment_analysis.csv",
                )

                segment_column = first_existing_column(
                    segment_df,
                    [selected_dimension],
                )

                change_column = first_existing_column(
                    segment_df,
                    [
                        "premium_change",
                        "total_premium_change",
                        "premium_delta",
                        "change_amount",
                    ],
                )

                if segment_column and change_column:

                    fig = px.bar(
                        segment_df,
                        x=segment_column,
                        y=change_column,
                        title=(
                            f"Premium Change by {selected_dimension}"
                        ),
                        color=change_column,
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True,
                    )

        except Exception as exc:

            st.error(
                f"Segment analysis failed: {exc}"
            )


# =========================================================
# SECTION 4: FACTOR BRIDGE
# =========================================================

if selected_section == "Factor Bridge":

    st.markdown(
        '<div class="section-header">'
        'Rating Factor Attribution'
        '</div>',
        unsafe_allow_html=True,
    )

    st.caption(
        "Factor attribution estimates how rating factors contribute "
        "to premium movement. Review reconciliation and like-for-like "
        "effects separately."
    )

    with st.spinner(
        "Calculating factor attribution..."
    ):

        factor_df = create_factor_analysis(
            analysis_df
        )

    if factor_df.empty:

        st.info(
            "Factor attribution is not available for this dataset."
        )

    else:

        show_dataframe(
            factor_df,
            height=400,
        )

        factor_col = first_existing_column(
            factor_df,
            ["factor", "factor_name", "name"],
        )

        impact_col = first_existing_column(
            factor_df,
            [
                "impact",
                "premium_impact",
                "contribution",
                "amount",
            ],
        )

        if factor_col and impact_col:

            fig = px.bar(
                factor_df,
                x=factor_col,
                y=impact_col,
                title="Premium Impact by Rating Factor",
                color=impact_col,
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        dataframe_download(
            factor_df,
            "factor_attribution.csv",
        )

    st.divider()

    st.markdown(
        "**Interpretation**"
    )

    st.write(
        "Positive factor contributions increase premium. "
        "Negative contributions reduce premium. The attribution "
        "should be interpreted alongside model reconciliation, "
        "coverage changes, and exposure changes."
    )


# =========================================================
# POLICY-LEVEL AI ANALYSIS HELPERS
# =========================================================

def build_selected_policy_analysis(
    policy_row,
    policy_id,
    policy_df,
):
    """Create a plain-language explanation for one selected policy."""

    old_col = first_existing_column(
        policy_df,
        ["old_premium", "old_total_premium"],
    )

    new_col = first_existing_column(
        policy_df,
        ["new_premium", "new_total_premium"],
    )

    delta_col = first_existing_column(
        policy_df,
        [
            "premium_change",
            "premium_delta",
            "change_amount",
            "premium_difference",
        ],
    )

    pct_col = first_existing_column(
        policy_df,
        [
            "premium_change_pct",
            "change_pct",
            "percentage_change",
        ],
    )

    old_value = (
        safe_float(policy_row.get(old_col, 0))
        if old_col else 0.0
    )

    new_value = (
        safe_float(policy_row.get(new_col, 0))
        if new_col else 0.0
    )

    delta = (
        safe_float(
            policy_row.get(
                delta_col,
                new_value - old_value,
            )
        )
        if delta_col
        else new_value - old_value
    )

    pct = (
        safe_float(
            policy_row.get(
                pct_col,
                safe_percentage_change(old_value, new_value),
            )
        )
        if pct_col
        else safe_percentage_change(old_value, new_value)
    )

    lines = [
        f"CUSTOMER PREMIUM EXPLANATION — POLICY {policy_id}",
        "",
        f"Your previous premium was {money(old_value)}.",
        f"Your new premium is {money(new_value)}.",
    ]

    if delta > 0:

        lines.append(
            f"This means your premium increased by "
            f"{money(delta)} ({percentage(pct)})."
        )

    elif delta < 0:

        lines.append(
            f"This means your premium decreased by "
            f"{money(abs(delta))} ({percentage(abs(pct))})."
        )

    else:

        lines.append(
            "Your premium has not changed."
        )

    factor_lines = []

    try:

        attribution = factor_attribution(
            policy_row,
            scope="total",
        )

        if isinstance(attribution, pd.DataFrame) and not attribution.empty:

            fcol = first_existing_column(
                attribution,
                ["factor", "factor_name", "name"],
            )

            icol = first_existing_column(
                attribution,
                [
                    "impact",
                    "premium_impact",
                    "contribution",
                    "amount",
                ],
            )

            if fcol and icol:

                for _, factor_row in attribution.iterrows():

                    impact = safe_float(
                        factor_row.get(icol, 0)
                    )

                    if abs(impact) > 0.005:

                        factor_lines.append(
                            (
                                str(factor_row.get(fcol)),
                                impact,
                            )
                        )

        elif isinstance(attribution, dict):

            factor_lines = [
                (str(name), safe_float(value))
                for name, value in attribution.items()
                if abs(safe_float(value)) > 0.005
            ]

    except Exception:

        factor_lines = []

    if factor_lines:

        positive = sorted(
            [x for x in factor_lines if x[1] > 0],
            key=lambda x: x[1],
            reverse=True,
        )

        negative = sorted(
            [x for x in factor_lines if x[1] < 0],
            key=lambda x: x[1],
        )

        lines += [
            "",
            "What contributed to the change:",
        ]

        for name, impact in positive[:5]:

            lines.append(
                f"• {name}: increased the calculated premium "
                f"by about {money(impact)}."
            )

        for name, impact in negative[:5]:

            lines.append(
                f"• {name}: reduced the calculated premium "
                f"by about {money(abs(impact))}."
            )

    else:

        lines += [
            "",
            "A policy-level factor breakdown was not available from "
            "the supplied rating inputs. The premium difference is "
            "shown, but this report does not guess which factor caused it.",
        ]

    coverage_col = first_existing_column(
        policy_df,
        ["coverage_changed"],
    )

    exposure_col = first_existing_column(
        policy_df,
        ["exposure_changed"],
    )

    if coverage_col and to_boolean(
        policy_row.get(coverage_col)
    ):

        lines.append(
            "The supplied record flags a coverage change. Part of the "
            "premium movement may therefore relate to changed coverage, "
            "not only a rate update."
        )

    if exposure_col and to_boolean(
        policy_row.get(exposure_col)
    ):

        lines.append(
            "The supplied record flags an exposure change. Part of the "
            "premium movement may therefore relate to changed exposure, "
            "not only a rate update."
        )

    lines += [
        "",
        "In simple terms: the new premium is the result of the rating "
        "inputs and policy details provided in the comparison file. "
        "The factor amounts above are calculated contributions, not "
        "proof that a single factor alone caused the change.",
        "",
        "Please ask your insurer or broker to confirm the applicable "
        "rating plan, effective date, discounts, coverage, exposure, "
        "and policy details if you need a formal explanation of your "
        "renewal premium.",
    ]

    return "\n".join(lines)


def generate_selected_policy_customer_ai(
    policy_row,
    policy_id,
    policy_df,
):
    """
    Generate a customer-friendly explanation for exactly one selected policy.

    Only policy-level pricing inputs and calculated factor contributions
    are sent to the configured AI service. The policy identifier is not sent.
    """

    old_col = first_existing_column(
        policy_df,
        ["old_premium", "old_total_premium"],
    )

    new_col = first_existing_column(
        policy_df,
        ["new_premium", "new_total_premium"],
    )

    old_premium = (
        safe_float(policy_row.get(old_col, 0))
        if old_col else 0.0
    )

    new_premium = (
        safe_float(policy_row.get(new_col, 0))
        if new_col else 0.0
    )

    premium_change = new_premium - old_premium

    change_pct = safe_percentage_change(
        old_premium,
        new_premium,
    )

    factors = []

    try:

        attribution = factor_attribution(
            policy_row,
            scope="total",
        )

        if isinstance(attribution, pd.DataFrame) and not attribution.empty:

            factor_name_col = first_existing_column(
                attribution,
                ["factor", "factor_name", "name"],
            )

            impact_col = first_existing_column(
                attribution,
                [
                    "impact",
                    "premium_impact",
                    "contribution",
                    "amount",
                ],
            )

            if factor_name_col and impact_col:

                for _, item in attribution.iterrows():

                    factors.append({
                        "factor": str(
                            item.get(factor_name_col)
                        ),
                        "estimated_premium_impact": round(
                            safe_float(item.get(impact_col)),
                            2,
                        ),
                    })

        elif isinstance(attribution, dict):

            factors = [
                {
                    "factor": str(name),
                    "estimated_premium_impact": round(
                        safe_float(value),
                        2,
                    ),
                }
                for name, value in attribution.items()
            ]

    except Exception:

        factors = []

    coverage_col = first_existing_column(
        policy_df,
        ["coverage_changed"],
    )

    exposure_col = first_existing_column(
        policy_df,
        ["exposure_changed"],
    )

    context = {
        "previous_premium": round(old_premium, 2),
        "new_premium": round(new_premium, 2),
        "premium_change_amount": round(premium_change, 2),
        "premium_change_percent": round(change_pct, 2),
        "premium_direction": (
            "increase" if premium_change > 0
            else "decrease" if premium_change < 0
            else "unchanged"
        ),
        "factor_contributions": factors,
        "coverage_change_flag": (
            to_boolean(policy_row.get(coverage_col))
            if coverage_col else None
        ),
        "exposure_change_flag": (
            to_boolean(policy_row.get(exposure_col))
            if exposure_col else None
        ),
    }

    client = get_ai_client()

    messages = [
        SystemMessage(content=(
            "You are an insurance customer communication specialist "
            "supporting an insurer's actuarial team. Explain the supplied "
            "premium comparison in simple, calm, respectful, customer-friendly "
            "language. Be clear and helpful, not promotional or defensive. "
            "Use only facts in the supplied data. Never invent a reason, "
            "rating rule, discount, coverage detail, effective date, "
            "regulatory conclusion, or customer circumstance. Explain the "
            "premium movement and the largest positive/negative factor "
            "contributions if provided. State that factor amounts are "
            "estimates. If coverage/exposure flags are true, explain that "
            "these may also affect the premium. Do not claim the increase "
            "was caused only by a rate change unless the supplied data proves "
            "that. Avoid actuarial jargon; briefly explain any necessary term. "
            "Do not mention AI, JSON, internal tools, or policy identifiers. "
            "Use these headings: 'Your premium at a glance', 'What this means', "
            "'What may have affected the premium', and 'What you can do next'. "
            "Keep it concise, around 180–250 words. Do not advise the customer "
            "that the premium is fair or legally compliant."
        )),
        HumanMessage(content=(
            "Write a customer-ready explanation for this one policy using "
            "only the following calculated information:\n"
            + json.dumps(
                context,
                ensure_ascii=False,
                indent=2,
            )
        )),
    ]

    response = client.invoke(messages)

    content = getattr(
        response,
        "content",
        response,
    )

    if isinstance(content, list):

        content = "\n".join(
            str(part.get("text", ""))
            if isinstance(part, dict)
            else str(part)
            for part in content
        )

    result = str(content).strip()

    if not result:

        raise ValueError(
            "The AI service returned an empty explanation."
        )

    return result


def create_selected_policy_pdf(view_label, ai_text):
    """Export exactly the AI analysis displayed in the AI Analyzer."""

    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import (
        getSampleStyleSheet,
        ParagraphStyle,
    )
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer,
    )

    if not str(ai_text).strip():

        raise ValueError(
            "Generate the AI analysis before downloading the PDF."
        )

    output = io.BytesIO()

    doc = SimpleDocTemplate(
        output,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title=f"AI Analyzer - {view_label}",
    )

    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="AIAnalysisBody",
        parent=styles["BodyText"],
        fontSize=10.5,
        leading=16,
        spaceAfter=8,
    ))

    styles.add(ParagraphStyle(
        name="AIAnalysisTitle",
        parent=styles["Title"],
        fontSize=18,
        leading=23,
        alignment=TA_LEFT,
        textColor=colors.HexColor("#17365D"),
        spaceAfter=8,
    ))

    story = [
        Paragraph(
            "AI Analyzer",
            styles["AIAnalysisTitle"],
        ),
        Paragraph(
            f"Selected view: {escape(str(view_label))}",
            styles["BodyText"],
        ),
        Spacer(1, 10),
    ]

    for raw_line in str(ai_text).splitlines():

        line = raw_line.strip()

        if not line:

            story.append(
                Spacer(1, 5)
            )

            continue

        if line.startswith("### "):

            story.append(
                Paragraph(
                    escape(line[4:]),
                    styles["Heading3"],
                )
            )

        elif line.startswith("## "):

            story.append(
                Paragraph(
                    escape(line[3:]),
                    styles["Heading2"],
                )
            )

        elif line.startswith("# "):

            story.append(
                Paragraph(
                    escape(line[2:]),
                    styles["Heading2"],
                )
            )

        elif line.startswith(("- ", "* ", "• ")):

            story.append(
                Paragraph(
                    "&bull; " + escape(line[2:]),
                    styles["AIAnalysisBody"],
                )
            )

        else:

            story.append(
                Paragraph(
                    escape(line),
                    styles["AIAnalysisBody"],
                )
            )

    doc.build(story)

    output.seek(0)

    return output.getvalue()


# =========================================================
# SECTION 5: AI ANALYZER
# =========================================================

if selected_section == "AI Analyzer":

    st.markdown(
        '<div class="section-header">AI Analyzer</div>',
        unsafe_allow_html=True,
    )

    st.write(
        "Select an individual policy or the full portfolio to generate "
        "an AI analysis and download the same analysis as a PDF."
    )

    policy_id_col = first_existing_column(
        analysis_df,
        [
            "policy_id",
            "policy_number",
            "policy_no",
            "policy_reference",
            "id",
        ],
    )

    if not policy_id_col:

        st.error(
            "A policy identifier column was not found. "
            "Please include a column such as policy_id in the uploaded file."
        )

    else:

        policy_ids = sorted(
            analysis_df[policy_id_col]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        summary_choice = "Policy Summary (All Policies)"

        selected_filter = st.selectbox(
            "Select Policy / Summary",
            options=[summary_choice] + policy_ids,
            key="selected_customer_policy_or_summary",
            help=(
                "Choose Policy Summary for all policies, "
                "or select one policy ID."
            ),
        )

        selected_rows = pd.DataFrame()
        selected_policy = None

        if selected_filter == summary_choice:

            ai_scope_df = analysis_df.copy(deep=True)

            pdf_label = "Policy_Summary"

            generation_kind = "portfolio"

        else:

            selected_rows = analysis_df[
                analysis_df[policy_id_col].astype(str)
                == str(selected_filter)
            ].copy()

            if selected_rows.empty:

                st.info(
                    "The selected policy could not be found."
                )

                ai_scope_df = pd.DataFrame()
                pdf_label = "Policy_Not_Found"
                generation_kind = "invalid"

            else:

                selected_policy = selected_rows.iloc[0]

                # Keep the selected policy ID out of the AI request.
                ai_scope_df = selected_rows.drop(
                    columns=[policy_id_col],
                    errors="ignore",
                )

                pdf_label = (
                    f"Policy_{re.sub(r'[^A-Za-z0-9_-]+', '_', str(selected_filter))}"
                )

                generation_kind = "policy"

        # -------------------------------------------------
        # AI GENERATION
        # -------------------------------------------------

        stored_ai_key = "customer_friendly_ai_text"

        stored_id_key = "customer_friendly_ai_marker"

        if generation_kind != "invalid":

            if st.button(
                "Generate AI Analysis",
                type="primary",
                use_container_width=True,
                key="generate_customer_policy_ai",
            ):

                with st.spinner(
                    "Generating an explanation..."
                ):

                    try:

                        if generation_kind == "portfolio":

                            ai_result = generate_ai_analysis(
                                ai_scope_df.copy(deep=True)
                            )

                        else:

                            ai_result = generate_selected_policy_customer_ai(
                                selected_policy,
                                selected_filter,
                                selected_rows,
                            )

                        st.session_state[stored_ai_key] = (
                            str(ai_result).strip()
                        )

                        st.session_state[stored_id_key] = (
                            str(selected_filter)
                        )

                    except Exception as exc:

                        st.session_state[stored_ai_key] = ""
                        st.session_state[stored_id_key] = ""

                        st.error(
                            f"AI analysis could not be generated: {exc}"
                        )

        stored_ai_text = st.session_state.get(
            stored_ai_key,
            "",
        )

        stored_ai_marker = st.session_state.get(
            stored_id_key,
            "",
        )

        analysis_is_current = (
            bool(stored_ai_text.strip())
            and stored_ai_marker == str(selected_filter)
        )

        if analysis_is_current:

            st.markdown(
                "### AI-generated explanation"
            )

            st.markdown(stored_ai_text)

            try:

                pdf_data = create_selected_policy_pdf(
                    selected_filter,
                    stored_ai_text,
                )

                st.download_button(
                    "Download AI Analysis (PDF)",
                    data=pdf_data,
                    file_name=f"{pdf_label}_AI_Analysis.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                    key="download_customer_ai_analysis_pdf",
                )

            except ImportError:

                st.error(
                    "PDF export requires ReportLab. "
                    "Install it with: python -m pip install reportlab"
                )

            except Exception as exc:

                st.error(
                    f"AI analysis PDF could not be created: {exc}"
                )

        else:

            st.info(
                "Click **Generate AI Analysis** to display the explanation. "
                "The PDF download will appear after the analysis is generated."
            )


# =========================================================
# FLOATING CHATBOT
# Keep this call ONCE and at the bottom.
# =========================================================

render_floating_chatbot(
    st.session_state.get("analysis_results")
)