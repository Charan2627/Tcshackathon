
import os
import json
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from rating_engine import factor_attribution


# =========================================================
# ENVIRONMENT CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

API_KEY = os.getenv("TCS_API_KEY", "").strip()
BASE_URL = os.getenv(
    "TCS_BASE_URL",
    "https://genailab.tcs.in",
).strip()
MODEL_NAME = os.getenv("TCS_MODEL", "").strip()

MINIMUM_SEGMENT_SIZE = 5

RECONCILIATION_TOLERANCE = 0.01


# =========================================================
# AI CLIENT
# =========================================================

def get_ai_client():
    """Create the configured TCS OpenAI-compatible client."""

    if not API_KEY:
        raise ValueError(
            "TCS_API_KEY is missing. Configure it in your .env file."
        )

    if not BASE_URL:
        raise ValueError(
            "TCS_BASE_URL is missing. Configure the API base URL."
        )

    if not MODEL_NAME:
        raise ValueError(
            "TCS_MODEL is missing. Set it to a model authorized "
            "for your API key."
        )

    return ChatOpenAI(
        model=MODEL_NAME,
        api_key=API_KEY,
        base_url=BASE_URL,
        temperature=0.2,
        max_retries=2,
        timeout=90,
    )


# =========================================================
# DATA CONVERSION HELPERS
# =========================================================

def _to_number(series, default=0.0):
    return pd.to_numeric(
        series,
        errors="coerce",
    ).fillna(default)


def _to_boolean(series):
    true_values = {
        "true", "1", "yes", "y", "material"
    }

    false_values = {
        "false", "0", "no", "n", "non-material", ""
    }

    def convert(value):
        if pd.isna(value):
            return False

        if isinstance(value, bool):
            return value

        if isinstance(value, (int, float)):
            return value != 0

        value = str(value).strip().lower()

        if value in true_values:
            return True

        if value in false_values:
            return False

        return False

    return series.apply(convert)


def _first_available_column(df, candidates):
    for column in candidates:
        if column in df.columns:
            return column

    return None


def _safe_percentage(numerator, denominator):
    if denominator == 0:
        return 0.0

    return round(
        (numerator / denominator) * 100,
        2,
    )


def _safe_float(value, default=0.0):
    try:
        result = float(value)

        if not pd.notna(result):
            return default

        return result

    except (TypeError, ValueError):
        return default


# =========================================================
# RECONCILIATION STATUS NORMALIZATION
# =========================================================

def _normalize_reconciliation_status(value):
    if pd.isna(value):
        return "Not Available"

    value = str(value).strip().upper()

    if value in {
        "PASS",
        "PASSED",
        "RECONCILED",
        "OK",
        "SUCCESS",
    }:
        return "Reconciled"

    if value in {
        "FAIL",
        "FAILED",
        "DIFFERENCE",
        "DIFFERENCE DETECTED",
        "MISMATCH",
    }:
        return "Difference Detected"

    return "Not Available"


# =========================================================
# PREPARE ANALYSIS DATA
# =========================================================

def prepare_analysis_dataframe(df):
    """
    Normalize analyzed portfolio data for AI processing.

    Invalid premium values are not silently converted to zero.
    The function raises an error when required premium data
    cannot be interpreted numerically.
    """

    if df is None or not isinstance(df, pd.DataFrame):
        raise ValueError(
            "AI analysis requires a valid pandas DataFrame."
        )

    if df.empty:
        raise ValueError(
            "There is no analyzed portfolio data for AI analysis."
        )

    data = df.copy(deep=True)

    # -----------------------------------------------------
    # OLD PREMIUM
    # -----------------------------------------------------

    old_column = _first_available_column(
        data,
        [
            "old_premium",
            "old_premium_usd",
            "calculated_old",
        ],
    )

    if old_column is None:
        raise ValueError(
            "AI analysis cannot find the old premium column."
        )

    # -----------------------------------------------------
    # NEW PREMIUM
    # -----------------------------------------------------

    new_column = _first_available_column(
        data,
        [
            "new_premium",
            "new_premium_usd",
            "calculated_new",
        ],
    )

    if new_column is None:
        raise ValueError(
            "AI analysis cannot find the new premium column."
        )

    # -----------------------------------------------------
    # VALIDATE PREMIUM VALUES
    # -----------------------------------------------------

    data["old_premium"] = pd.to_numeric(
        data[old_column],
        errors="coerce",
    )

    data["new_premium"] = pd.to_numeric(
        data[new_column],
        errors="coerce",
    )

    invalid_premiums = (
        data["old_premium"].isna()
        | data["new_premium"].isna()
    )

    if invalid_premiums.any():
        raise ValueError(
            f"{int(invalid_premiums.sum())} records contain "
            "missing or non-numeric premium values. "
            "Correct the data before AI analysis."
        )

    if (
        not data["old_premium"].map(
            lambda value: pd.notna(value) and abs(value) != float("inf")
        ).all()
        or not data["new_premium"].map(
            lambda value: pd.notna(value) and abs(value) != float("inf")
        ).all()
    ):
        raise ValueError(
            "Premium data contains infinite or invalid values."
        )

    # -----------------------------------------------------
    # DOLLAR CHANGE
    # -----------------------------------------------------

    if "delta_dollars" in data.columns:
        data["delta_dollars"] = pd.to_numeric(
            data["delta_dollars"],
            errors="coerce",
        )

        invalid_change = data["delta_dollars"].isna()

        if invalid_change.any():
            raise ValueError(
                "Dollar change contains missing or non-numeric values."
            )

    else:
        data["delta_dollars"] = (
            data["new_premium"] - data["old_premium"]
        )

    # -----------------------------------------------------
    # PERCENTAGE CHANGE
    # -----------------------------------------------------

    if "delta_pct" in data.columns:
        data["delta_pct"] = pd.to_numeric(
            data["delta_pct"],
            errors="coerce",
        )

        invalid_pct = data["delta_pct"].isna()

        if invalid_pct.any():
            raise ValueError(
                "Percentage change contains invalid values."
            )

    else:
        data["delta_pct"] = (
            data["delta_dollars"]
            .div(data["old_premium"].replace(0, pd.NA))
            .mul(100)
            .fillna(0)
        )

    # -----------------------------------------------------
    # DIRECTION
    # -----------------------------------------------------

    data["direction"] = "No Change"

    data.loc[
        data["delta_dollars"] > 0.01,
        "direction",
    ] = "Increase"

    data.loc[
        data["delta_dollars"] < -0.01,
        "direction",
    ] = "Decrease"

    # -----------------------------------------------------
    # MATERIALITY
    # -----------------------------------------------------

    if "material" in data.columns:
        data["material"] = _to_boolean(
            data["material"]
        )

    else:
        dollar_threshold = 100.0
        percentage_threshold = 15.0

        data["material"] = (
            (
                data["delta_dollars"].abs()
                >= dollar_threshold
            )
            |
            (
                data["delta_pct"].abs()
                >= percentage_threshold
            )
        )

    # -----------------------------------------------------
    # RECONCILIATION STATUS
    # -----------------------------------------------------

    status_column = _first_available_column(
        data,
        [
            "reconciliation_status",
            "reconciliation_result",
            "recon_status",
        ],
    )

    if status_column is not None:
        data["reconciliation_status"] = (
            data[status_column]
            .apply(_normalize_reconciliation_status)
        )

    else:
        old_diff_column = _first_available_column(
            data,
            [
                "old_recon_diff",
                "old_reconciliation_difference",
            ],
        )

        new_diff_column = _first_available_column(
            data,
            [
                "new_recon_diff",
                "new_reconciliation_difference",
            ],
        )

        if old_diff_column and new_diff_column:
            old_diff = pd.to_numeric(
                data[old_diff_column],
                errors="coerce",
            ).abs()

            new_diff = pd.to_numeric(
                data[new_diff_column],
                errors="coerce",
            ).abs()

            reconciled = (
                old_diff.notna()
                & new_diff.notna()
                & (old_diff <= RECONCILIATION_TOLERANCE)
                & (new_diff <= RECONCILIATION_TOLERANCE)
            )

            data["reconciliation_status"] = (
                "Difference Detected"
            )

            data.loc[
                reconciled,
                "reconciliation_status",
            ] = "Reconciled"

        else:
            data["reconciliation_status"] = "Not Available"

    return data


# =========================================================
# BUILD AGGREGATED FACTOR SUMMARY
# =========================================================

def _build_factor_summary(data):
    """
    Calculate aggregate factor contributions using the
    rating engine's Shapley attribution.

    No policy-level attribution records are sent to the AI.
    """

    factor_totals = {}
    factor_policy_counts = {}
    limitations = []

    for _, row in data.iterrows():
        try:
            bridge = factor_attribution(
                row,
                scope="total",
            )

            if bridge is None or bridge.empty:
                continue

            if not {"Factor", "Impact"}.issubset(bridge.columns):
                continue

            for _, factor_row in bridge.iterrows():
                factor_name = str(
                    factor_row["Factor"]
                ).strip()

                impact = _safe_float(
                    factor_row["Impact"]
                )

                if not factor_name:
                    continue

                factor_totals[factor_name] = (
                    factor_totals.get(factor_name, 0.0)
                    + impact
                )

                factor_policy_counts[factor_name] = (
                    factor_policy_counts.get(factor_name, 0)
                    + 1
                )

        except Exception:
            limitations.append(
                "Some policy-level factor attribution calculations "
                "could not be completed."
            )

    summary = []

    for factor_name, total_impact in factor_totals.items():
        count = factor_policy_counts[factor_name]

        summary.append({
            "factor": factor_name,
            "aggregate_impact": round(total_impact, 2),
            "average_impact": round(
                total_impact / count if count else 0,
                2,
            ),
            "policy_count": count,
        })

    summary.sort(
        key=lambda item: abs(item["aggregate_impact"]),
        reverse=True,
    )

    if not summary:
        limitations.append(
            "Factor-level attribution was unavailable. "
            "The AI must not invent factor contributions."
        )

    return summary, list(set(limitations))


# =========================================================
# BUILD AGGREGATED AI PAYLOAD
# =========================================================

def prepare_ai_payload(df):
    """
    Aggregate-only AI payload.

    Individual policy identifiers and policy-level records
    are never included in the returned payload.

    Small segment groups are suppressed.
    """

    data = prepare_analysis_dataframe(df)

    policy_count = int(len(data))

    old_total = float(data["old_premium"].sum())
    new_total = float(data["new_premium"].sum())
    total_change = float(data["delta_dollars"].sum())

    portfolio_change_pct = _safe_percentage(
        total_change,
        old_total,
    )

    direction_counts = (
        data["direction"].value_counts().to_dict()
    )

    reconciliation_counts = (
        data["reconciliation_status"]
        .value_counts().to_dict()
    )

    material_count = int(data["material"].sum())

    payload = {
        "portfolio_summary": {
            "policy_count": policy_count,

            "old_total_premium": round(
                old_total,
                2,
            ),

            "new_total_premium": round(
                new_total,
                2,
            ),

            "total_premium_change": round(
                total_change,
                2,
            ),

            "portfolio_change_percentage": portfolio_change_pct,

            "average_policy_change_percentage": round(
                float(data["delta_pct"].mean()),
                2,
            ),

            "material_policy_count": material_count,

            "material_policy_percentage": _safe_percentage(
                material_count,
                policy_count,
            ),

            "increase_count": int(
                direction_counts.get("Increase", 0)
            ),

            "decrease_count": int(
                direction_counts.get("Decrease", 0)
            ),

            "no_change_count": int(
                direction_counts.get("No Change", 0)
            ),

            "reconciled_policy_count": int(
                reconciliation_counts.get("Reconciled", 0)
            ),

            "reconciliation_difference_count": int(
                reconciliation_counts.get(
                    "Difference Detected",
                    0,
                )
            ),

            "reconciliation_unavailable_count": int(
                reconciliation_counts.get(
                    "Not Available",
                    0,
                )
            ),
        },

        "segment_summary": [],

        "factor_summary": [],

        "data_limitations": [],
    }

    # -----------------------------------------------------
    # SEGMENT AGGREGATES
    # -----------------------------------------------------

    segment_columns = [
        column
        for column in [
            "territory",
            "risk_tier",
            "vehicle_type",
            "coverage_level",
        ]
        if column in data.columns
    ]

    for segment_column in segment_columns:
        grouped = (
            data.groupby(
                segment_column,
                dropna=False,
            )
            .agg(
                policy_count=("delta_dollars", "size"),
                old_premium=("old_premium", "sum"),
                new_premium=("new_premium", "sum"),
                dollar_change=("delta_dollars", "sum"),
                average_change_pct=("delta_pct", "mean"),
                material_count=("material", "sum"),
            )
            .reset_index()
        )

        for _, row in grouped.iterrows():
            group_size = int(row["policy_count"])

            if group_size < MINIMUM_SEGMENT_SIZE:
                continue

            segment_value = row[segment_column]

            if pd.isna(segment_value):
                segment_value = "Unspecified"

            payload["segment_summary"].append({
                "segment_dimension": segment_column,

                "segment": str(segment_value)[:100],

                "policy_count": group_size,

                "old_premium": round(
                    float(row["old_premium"]),
                    2,
                ),

                "new_premium": round(
                    float(row["new_premium"]),
                    2,
                ),

                "dollar_change": round(
                    float(row["dollar_change"]),
                    2,
                ),

                "average_change_pct": round(
                    float(row["average_change_pct"]),
                    2,
                ),

                "material_count": int(
                    row["material_count"]
                ),

                "material_policy_pct": _safe_percentage(
                    int(row["material_count"]),
                    group_size,
                ),
            })

    if not payload["segment_summary"]:
        payload["data_limitations"].append(
            "No segment groups met the minimum group size of "
            f"{MINIMUM_SEGMENT_SIZE}. Segment-level findings "
            "are therefore suppressed."
        )

    # -----------------------------------------------------
    # FACTOR AGGREGATES
    # -----------------------------------------------------

    factor_summary, factor_limitations = (
        _build_factor_summary(data)
    )

    payload["factor_summary"] = factor_summary

    payload["data_limitations"].extend(
        factor_limitations
    )

    # -----------------------------------------------------
    # RECONCILIATION LIMITATIONS
    # -----------------------------------------------------

    if (
        payload["portfolio_summary"][
            "reconciliation_unavailable_count"
        ] == policy_count
    ):
        payload["data_limitations"].append(
            "Reconciliation status was unavailable for all records. "
            "The AI must not claim that premiums are reconciled."
        )

    if (
        payload["portfolio_summary"][
            "reconciliation_difference_count"
        ] > 0
    ):
        payload["data_limitations"].append(
            "One or more records have reconciliation differences. "
            "Investigate these differences before relying on "
            "the affected premium results."
        )

    if "rating_model_effect" in data.columns:
        payload["portfolio_summary"][
            "aggregate_rating_model_effect"
        ] = round(
            float(_to_number(
                data["rating_model_effect"]
            ).sum()),
            2,
        )

    if "non_rating_effect" in data.columns:
        payload["portfolio_summary"][
            "aggregate_non_rating_effect"
        ] = round(
            float(_to_number(
                data["non_rating_effect"]
            ).sum()),
            2,
        )

    payload["data_limitations"] = list(
        dict.fromkeys(payload["data_limitations"])
    )

    return payload


# =========================================================
# GENERATE AI ANALYSIS
# =========================================================

def generate_ai_analysis(df):
    """
    Generate actuarial analysis and a persuasive,
    customer-friendly premium explanation using
    aggregated portfolio data only.
    """

    payload = prepare_ai_payload(df)

    client = get_ai_client()

    system_prompt = """
You are an experienced insurance actuarial analyst and
professional customer communication specialist.

Your task is to explain insurance premium changes in a way
that is clear, convincing, transparent, empathetic, and easy
for customers to understand.

Prepare TWO sections:

PART A: ACTUARIAL AND BUSINESS ANALYSIS

Write a professional analysis for actuaries, pricing teams,
risk managers, and business stakeholders.

PART B: CUSTOMER-FRIENDLY PREMIUM EXPLANATION

Explain the premium movement in simple everyday language.
Help customers understand what changed, why it may have changed,
what the available data tells us, and what they can do next.

CUSTOMER COMMUNICATION STYLE:

- Use warm, respectful, professional language.
- Write as if explaining the premium directly to a customer.
- Make the explanation convincing through actual figures
  and clear reasoning, not exaggerated claims.
- Explain difficult insurance terms in simple language.
- Acknowledge that premium increases can be concerning.
- Explain both positive and negative results honestly.
- Avoid blaming customers for premium increases.
- Avoid defensive or overly technical language.
- Use short paragraphs and meaningful headings.
- Focus on clarity, transparency, and customer understanding.
- Do not make an increase sound automatically fair,
  reasonable, or unavoidable.
- Never hide an increase or a negative finding.

STRICT DATA AND ACCURACY RULES:

- Use only the supplied data.
- Do not invent numerical values, rating factors, or findings.
- Do not treat missing information as zero.
- Do not claim that unavailable reconciliation results passed.
- Do not invent factor contributions.
- Do not present portfolio averages as an individual customer's
  actual premium or premium change.
- Clearly distinguish portfolio-level findings from
  individual policy-level conclusions.
- Do not claim a particular customer's premium changed
  because of a specific factor without individual evidence.
- Do not claim that a premium increase is fair, approved,
  justified, or unavoidable without supporting evidence.
- Do not promise discounts, savings, or future premium reductions.
- Do not claim that hypothetical pricing scenarios were implemented.
- Do not treat correlation as proof of causation.
- Explain that factor attribution represents calculated
  contribution, not necessarily proof of causal impact.
- Clearly identify limitations and areas requiring review.
- Recommendations are advisory and require human actuarial review.

REQUIRED RESPONSE STRUCTURE:

PART A: ACTUARIAL AND BUSINESS ANALYSIS

1. Executive Summary
2. Portfolio Premium Movement
3. Material Pricing Dislocations
4. Segment-Level Findings
5. Factor-Level Findings
6. Rating Model vs Non-Rating Effects
7. Reconciliation and Data Quality
8. Policyholder Impact
9. Actuarial and Business Risks
10. Recommended Human Review Actions
11. Limitations and Assumptions

PART B: CUSTOMER-FRIENDLY PREMIUM EXPLANATION

12. Your Premium at a Glance

Explain the previous and new portfolio premium totals.
Include the total dollar change and percentage change.
Explain the number of policies with increases, decreases,
and no change.

Make it clear that these are portfolio-level figures,
not an individual customer's premium.

13. Why Your Premium May Have Changed

Explain the available rating factors in simple language.
Include actual factor contributions where available.
Explain how the available information helps us understand
the premium movement.

If factor attribution is unavailable, clearly say that
the exact contributing factors cannot be established
from the available information.

14. What This Means for You

Use empathetic language to explain the possible impact
of premium changes on policyholders.

Explain that each policy's premium can differ depending
on its own details, coverage, and applicable rating factors.

Do not suggest that every customer experienced the
same premium change.

15. Understanding Your Premium Calculation

Explain how the available rating information is used
to understand premium movement.

Discuss reconciliation and data quality results honestly.
Do not claim that calculations are fully validated
when the supplied data does not establish this.

16. What You Can Do Next

Provide practical suggestions:

- Review your premium breakdown.
- Check that your policy details are accurate.
- Understand the coverage and options selected.
- Ask your insurer for an explanation of the factors
  affecting your premium.
- Discuss available coverage options with your insurer.
- Request an individual policy review if the explanation
  does not address your specific premium change.

17. A Clear and Reassuring Closing Message

End with a short, positive, professional message.

Emphasize transparency, understandable explanations,
and the importance of reviewing individual policy details.

CUSTOMER CONVINCING REQUIREMENTS:

- Explain the numbers before giving opinions.
- Connect each explanation to available evidence.
- Explain why reviewing rating factors is important.
- Highlight decreases and positive findings where supported.
- Acknowledge increases openly and respectfully.
- Help customers understand that they can ask questions
  and request clarification.
- Do not use marketing language or unsupported promises.
- Do not make the explanation sound like an excuse
  for a premium increase.
- Keep the tone confident, helpful, and trustworthy.

The customer should finish reading with a clear understanding
of what the available information shows and what they can
do to understand their individual premium.
"""

    human_prompt = f"""
Analyze the following insurance rating portfolio.

The supplied information contains aggregated portfolio
and segment data. It does not contain individual customer
or policy records.

PORTFOLIO DATA:

{json.dumps(payload, indent=2, allow_nan=False, default=str)}

Prepare the complete response using the exact structure
specified in your system instructions.

IMPORTANT:

1. Include actual supplied figures wherever available.
2. Explain premium movements in simple language.
3. Make the customer explanation convincing through
   facts, transparency, and clear reasoning.
4. Explain both increases and decreases honestly.
5. Do not invent rating factors or financial figures.
6. Do not present portfolio-level results as an
   individual customer's premium.
7. Explain any unavailable factor attribution.
8. Explain reconciliation differences and data limitations.
9. Give practical next steps for customers.
10. Do not make unsupported promises or guarantees.
11. Clearly state when an individual policy review
    is needed to explain a customer's exact premium.
12. Keep the actuarial section technically accurate.
13. Keep the customer section empathetic, reassuring,
    professional, and easy to understand.

Write a complete explanation suitable for displaying
in the AI Analyzer and including in a downloadable PDF.
"""

    response = client.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ])

    content = getattr(response, "content", None)

    if content is None:
        return str(response)

    if isinstance(content, str):
        return content

    return str(content)


# =========================================================
# TEST AI CONNECTION
# =========================================================

def test_ai_connection():
    """
    Test the configured API credentials, endpoint, and model.

    Returns:
        (True, response) when successful.
        (False, error_message) when unsuccessful.
    """

    try:
        client = get_ai_client()

        response = client.invoke([
            SystemMessage(
                content="You are a connection test assistant."
            ),
            HumanMessage(
                content=(
                    "Reply with exactly: AI connection successful."
                ),
            ),
        ])

        content = getattr(response, "content", None)

        if content is None:
            content = str(response)

        return True, str(content)

    except Exception as exc:
        error_message = (
            f"{type(exc).__name__}: {str(exc)}"
        )

        if "403" in error_message or "PermissionDenied" in error_message:
            error_message += (
                "\n\nThe API key may not be authorized to access "
                "the configured model. Check the model permissions "
                "and TCS_MODEL value in your .env file."
            )

        elif "401" in error_message or "Authentication" in error_message:
            error_message += (
                "\n\nCheck that TCS_API_KEY is valid and has not expired."
            )

        elif "404" in error_message:
            error_message += (
                "\n\nCheck the TCS_BASE_URL and TCS_MODEL configuration."
            )

        elif "timeout" in error_message.lower():
            error_message += (
                "\n\nThe API request timed out. Check network access "
                "and endpoint availability."
            )

        return False, error_message
