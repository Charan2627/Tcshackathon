
import io
import json
import re
from pathlib import Path

import pandas as pd
import pdfplumber
from docx import Document
from pptx import Presentation

from rating_engine import REQUIRED_COLUMNS


# =========================================================
# COLUMN ALIASES
# =========================================================

ALIASES = {
    # Policy identifiers
    "policy_number": "policy_id",
    "policy_no": "policy_id",
    "policyid": "policy_id",
    "policy": "policy_id",
    "policy_reference": "policy_id",
    "contract_number": "policy_id",

    # Territory
    "territory_name": "territory",
    "location": "territory",
    "region": "territory",
    "geographic_territory": "territory",

    # Vehicle
    "vehicle": "vehicle_type",
    "vehicle_category": "vehicle_type",
    "vehicle_class": "vehicle_type",
    "vehicle_group": "vehicle_type",

    # Risk
    "risk": "risk_tier",
    "risk_level": "risk_tier",
    "risk_category": "risk_tier",
    "risk_class": "risk_tier",

    # Coverage
    "coverage": "coverage_level",
    "coverage_type": "coverage_level",
    "coverage_category": "coverage_level",

    # Base rate
    "rate": "base_rate",
    "baserate": "base_rate",
    "base_premium_rate": "base_rate",

    # Premiums
    "previous_premium": "old_premium",
    "prior_premium": "old_premium",
    "current_premium": "new_premium",
    "updated_premium": "new_premium",
    "revised_premium": "new_premium",

    # Model versions
    "old_model_version": "old_version",
    "previous_version": "old_version",
    "prior_version": "old_version",
    "new_model_version": "new_version",
    "current_version": "new_version",
    "updated_version": "new_version",
    "revised_version": "new_version",

    # Effective dates
    "effective_date_old": "old_effective_date",
    "previous_effective_date": "old_effective_date",
    "effective_date_new": "new_effective_date",
    "current_effective_date": "new_effective_date",

    # Change indicators
    "coverage_change": "coverage_changed",
    "is_coverage_changed": "coverage_changed",
    "coverage_change_flag": "coverage_changed",
    "exposure_change": "exposure_changed",
    "is_exposure_changed": "exposure_changed",
    "exposure_change_flag": "exposure_changed",

    # Exposure
    "old_exposure_value": "old_exposure",
    "previous_exposure": "old_exposure",
    "new_exposure_value": "new_exposure",
    "current_exposure": "new_exposure",

    # Deductible
    "old_deductible": "old_deductible_factor",
    "new_deductible": "new_deductible_factor",

    # Discounts
    "old_discount": "old_discount_factor",
    "new_discount": "new_discount_factor",
}


# =========================================================
# NUMERIC COLUMNS
# =========================================================

NUMERIC_COLUMNS = [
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

    "delta_dollars",
    "delta_pct",

    "old_recon_diff",
    "new_recon_diff",
]


# =========================================================
# COLUMN NORMALIZATION
# =========================================================

def normalize_name(name):
    """
    Convert column names to a consistent snake_case format.
    """

    name = str(name).strip().lower()

    name = re.sub(
        r"[\r\n\t]+",
        "",
        name,
    )

    name = re.sub(
        r"[^a-z0-9]+",
        "_",
        name,
    )

    name = re.sub(
        r"_+",
        "_",
        name,
    ).strip("_")

    return ALIASES.get(name, name)


def map_columns(df):
    """
    Normalize column names and merge duplicate columns.

    When multiple source columns map to the same destination,
    the first non-null value is retained for each row.
    """

    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()

    out.columns = [
        normalize_name(column)
        for column in out.columns
    ]

    if out.columns.duplicated().any():
        merged = pd.DataFrame(index=out.index)

        for name in dict.fromkeys(out.columns):
            matching = out.loc[
                :,
                out.columns == name,
            ]

            merged[name] = matching.bfill(axis=1).iloc[:, 0]

        out = merged

    return out


# =========================================================
# NUMERIC VALUE CLEANING
# =========================================================

def clean_numeric_value(value):
    """
    Clean common currency and numeric formats.

    Examples:
        "$1,250.50" -> 1250.50
        "₹1,250"    -> 1250.0
        "(250.00)"  -> -250.0
        "15%"       -> 15.0

    Invalid values are returned unchanged so that the
    subsequent numeric conversion can identify them as NaN.
    """

    if pd.isna(value):
        return None

    if isinstance(value, (int, float)):
        return value

    text = str(value).strip()

    if not text:
        return None

    negative = (
        text.startswith("(")
        and text.endswith(")")
    )

    if negative:
        text = text[1:-1].strip()

    text = (
        text.replace(",", "")
        .replace("$", "")
        .replace("₹", "")
        .replace("€", "")
        .replace("£", "")
        .replace("%", "")
        .replace(" ", "")
    )

    try:
        number = float(text)

        if negative:
            number = -abs(number)

        return number

    except (ValueError, TypeError):
        return value


# =========================================================
# FLAG NORMALIZATION
# =========================================================

def normalize_change_flag(value):
    """
    Normalize common change flag values to Y/N.
    """

    if pd.isna(value):
        return value

    value = str(value).strip().upper()

    if value in {
        "Y",
        "YES",
        "TRUE",
        "1",
        "CHANGED",
    }:
        return "Y"

    if value in {
        "N",
        "NO",
        "FALSE",
        "0",
        "UNCHANGED",
        "",
    }:
        return "N"

    return value


# =========================================================
# CLEAN DATAFRAME
# =========================================================

def clean_dataframe(df):
    """
    Standardize uploaded data without dropping additional columns.

    Important:
        All additional metadata and analysis fields are preserved.
    """

    if df is None or df.empty:
        raise ValueError(
            "The uploaded file contains no policy records."
        )

    out = map_columns(df)

    out = (
        out.dropna(how="all")
        .dropna(axis=1, how="all")
    )

    if out.empty:
        raise ValueError(
            "The uploaded file contains no usable records."
        )

    # -----------------------------------------------------
    # TRIM TEXT VALUES
    # -----------------------------------------------------

    for col in out.columns:
        if (
            pd.api.types.is_object_dtype(out[col])
            or pd.api.types.is_string_dtype(out[col])
        ):
            out[col] = out[col].apply(
                lambda value: (
                    value.strip()
                    if isinstance(value, str)
                    else value
                )
            )

    # -----------------------------------------------------
    # NUMERIC CONVERSION
    # -----------------------------------------------------

    for col in NUMERIC_COLUMNS:
        if col in out.columns:
            cleaned = out[col].apply(clean_numeric_value)

            out[col] = pd.to_numeric(
                cleaned,
                errors="coerce",
            )

    # -----------------------------------------------------
    # CHANGE FLAG NORMALIZATION
    # -----------------------------------------------------

    for col in [
        "coverage_changed",
        "exposure_changed",
    ]:
        if col in out.columns:
            out[col] = out[col].apply(
                normalize_change_flag
            )

    # -----------------------------------------------------
    # POLICY ID PRESERVATION
    # -----------------------------------------------------

    if "policy_id" in out.columns:
        out["policy_id"] = (
            out["policy_id"]
            .astype("string")
            .str.strip()
        )

    # -----------------------------------------------------
    # MODEL VERSION CLEANING
    # -----------------------------------------------------

    for col in [
        "old_version",
        "new_version",
        "old_effective_date",
        "new_effective_date",
    ]:
        if col in out.columns:
            out[col] = (
                out[col]
                .astype("string")
                .str.strip()
            )

    return out.reset_index(drop=True)


# =========================================================
# REQUIRED COLUMN VALIDATION
# =========================================================

def check_required_columns(df):
    if df is None:
        return list(REQUIRED_COLUMNS)

    return [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]


def validate_extracted_dataframe(
    df,
    source_name="uploaded file",
):
    """
    Validate mandatory rating fields while preserving
    all optional metadata and additional columns.
    """

    out = clean_dataframe(df)

    missing = check_required_columns(out)

    if missing:
        raise ValueError(
            f"{source_name} is missing required columns: "
            + ", ".join(missing)
        )

    # Do not reduce the DataFrame to REQUIRED_COLUMNS.
    # Preserve metadata, model versions, effective dates,
    # scenario fields, and other additional columns.

    return out.reset_index(drop=True)


# =========================================================
# CSV EXTRACTION
# =========================================================

def extract_csv(uploaded_file):
    """
    Read CSV files while preserving policy identifiers
    such as values with leading zeros.
    """

    uploaded_file.seek(0)

    try:
        return pd.read_csv(
            uploaded_file,
            sep=None,
            engine="python",
            encoding="utf-8-sig",
            dtype=object,
        )

    except UnicodeDecodeError:
        uploaded_file.seek(0)

        return pd.read_csv(
            uploaded_file,
            sep=None,
            engine="python",
            encoding="latin-1",
            dtype=object,
        )


# =========================================================
# EXCEL EXTRACTION
# =========================================================

def extract_excel(uploaded_file):
    """
    Extract all Excel sheets containing the required columns.

    Additional columns are preserved.
    """

    uploaded_file.seek(0)

    workbook = pd.ExcelFile(uploaded_file)

    valid_frames = []

    for sheet in workbook.sheet_names:
        df = pd.read_excel(
            workbook,
            sheet_name=sheet,
            dtype=object,
        )

        if df.empty:
            continue

        df = map_columns(df)

        if not check_required_columns(df):
            valid_frames.append(df)

    if not valid_frames:
        raise ValueError(
            "No Excel sheet contains all required rating columns."
        )

    return pd.concat(
        valid_frames,
        ignore_index=True,
        sort=False,
    )


# =========================================================
# JSON EXTRACTION
# =========================================================

def extract_json(uploaded_file):
    uploaded_file.seek(0)

    content = uploaded_file.read()

    if isinstance(content, bytes):
        content = content.decode("utf-8-sig")

    data = json.loads(content)

    if isinstance(data, dict):
        for key in [
            "data",
            "records",
            "policies",
            "results",
        ]:
            if isinstance(data.get(key), list):
                data = data[key]
                break

    if isinstance(data, list):
        return pd.json_normalize(data)

    if isinstance(data, dict):
        return pd.json_normalize(data)

    raise ValueError(
        "JSON must contain an object or list of policy records."
    )


# =========================================================
# TEXT EXTRACTION
# =========================================================

def extract_txt(uploaded_file):
    uploaded_file.seek(0)

    try:
        return pd.read_csv(
            uploaded_file,
            sep=None,
            engine="python",
            encoding="utf-8-sig",
            dtype=object,
        )

    except UnicodeDecodeError:
        uploaded_file.seek(0)

        return pd.read_csv(
            uploaded_file,
            sep=None,
            engine="python",
            encoding="latin-1",
            dtype=object,
        )


# =========================================================
# WORD EXTRACTION
# =========================================================

def extract_docx(uploaded_file):
    uploaded_file.seek(0)

    document = Document(uploaded_file)

    frames = []

    for table in document.tables:
        rows = [
            [
                cell.text.strip()
                for cell in row.cells
            ]
            for row in table.rows
        ]

        if len(rows) < 2:
            continue

        df = pd.DataFrame(
            rows[1:],
            columns=rows[0],
        )

        df = map_columns(df)

        if not check_required_columns(df):
            frames.append(df)

    if not frames:
        raise ValueError(
            "No Word table with all required rating columns found."
        )

    return pd.concat(
        frames,
        ignore_index=True,
        sort=False,
    )


# =========================================================
# POWERPOINT EXTRACTION
# =========================================================

def extract_pptx(uploaded_file):
    uploaded_file.seek(0)

    presentation = Presentation(uploaded_file)

    frames = []

    for slide in presentation.slides:
        for shape in slide.shapes:
            if not shape.has_table:
                continue

            rows = [
                [
                    cell.text.strip()
                    for cell in row.cells
                ]
                for row in shape.table.rows
            ]

            if len(rows) < 2:
                continue

            df = pd.DataFrame(
                rows[1:],
                columns=rows[0],
            )

            df = map_columns(df)

            if not check_required_columns(df):
                frames.append(df)

    if not frames:
        raise ValueError(
            "No PowerPoint table with all required rating columns found."
        )

    return pd.concat(
        frames,
        ignore_index=True,
        sort=False,
    )


# =========================================================
# PDF EXTRACTION
# =========================================================

def extract_pdf(uploaded_file):
    """
    Extract structured tables from text-based PDFs.

    Scanned PDFs require OCR and are not supported by this
    table extraction implementation.
    """

    uploaded_file.seek(0)

    pdf_bytes = uploaded_file.read()

    frames = []

    with pdfplumber.open(
        io.BytesIO(pdf_bytes)
    ) as pdf:

        for page in pdf.pages:
            tables = page.extract_tables() or []

            for table in tables:
                if not table or len(table) < 2:
                    continue

                header = [
                    normalize_name(
                        re.sub(
                            r"[\r\n]+",
                            "",
                            str(value or ""),
                        )
                    )
                    for value in table[0]
                ]

                # Avoid tables without meaningful headers.
                if not any(header):
                    continue

                df = pd.DataFrame(
                    table[1:],
                    columns=header,
                )

                df = map_columns(df)

                if not check_required_columns(df):
                    frames.append(df)

    if not frames:
        raise ValueError(
            "No supported rating table found in PDF. "
            "Scanned PDFs require OCR; try CSV or Excel instead."
        )

    return pd.concat(
        frames,
        ignore_index=True,
        sort=False,
    )


# =========================================================
# MAIN FILE LOADER
# =========================================================

def load_uploaded_file(uploaded_file):
    """
    Load, normalize, and validate supported file formats.
    """

    if uploaded_file is None:
        raise ValueError("No file was uploaded.")

    filename = getattr(
        uploaded_file,
        "name",
        "uploaded_file",
    )

    extension = Path(filename).suffix.lower()

    extractors = {
        ".csv": extract_csv,
        ".xlsx": extract_excel,
        ".xls": extract_excel,
        ".json": extract_json,
        ".txt": extract_txt,
        ".tsv": extract_txt,
        ".pdf": extract_pdf,
        ".docx": extract_docx,
        ".pptx": extract_pptx,
    }

    if extension not in extractors:
        raise ValueError(
            f"Unsupported file format: {extension}"
        )

    try:
        extractor = extractors[extension]

        df = extractor(uploaded_file)

        return validate_extracted_dataframe(
            df,
            source_name=filename,
        )

    except Exception as exc:
        raise ValueError(
            f"File processing failed for {filename}: {exc}"
        ) from exc
