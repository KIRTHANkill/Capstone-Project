"""Strict raw and clean subscriber schema validation helpers for Part A."""

import csv
import math
from collections import Counter
from pathlib import Path

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING_VALUES = {"", "NA", "null", "None"}


def is_missing(value):
    """Return True when value is empty after trimming or a known placeholder."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return str(value).strip() in MISSING_VALUES


def safe_int(value):
    """Parse an integer without coercing floats or booleans; return None on failure."""
    if isinstance(value, (bool, float)):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def safe_float(value):
    """Parse a finite float without coercing booleans; return None on failure."""
    if isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return num


def validate_record(record, schema=SCHEMA):
    """Validate one record against schema without normalization and return (field, rule) pairs."""
    violations = []
    for field, rules in schema.items():
        raw_value = record.get(field)

        if is_missing(raw_value):
            if rules.get("required", False):
                violations.append((field, "required"))
            continue

        expected_type = rules.get("type")
        if expected_type == "int":
            value = safe_int(raw_value)
            if value is None:
                violations.append((field, "type"))
                continue
        elif expected_type == "float":
            value = safe_float(raw_value)
            if value is None:
                violations.append((field, "type"))
                continue
        elif expected_type == "str":
            if not isinstance(raw_value, str):
                violations.append((field, "type"))
                continue
            value = raw_value  # Keep original casing and whitespace intact.
        else:
            value = raw_value

        if "min" in rules and value < rules["min"]:
            violations.append((field, "min"))
        if "max" in rules and value > rules["max"]:
            violations.append((field, "max"))
        if "allowed" in rules and value not in rules["allowed"]:
            violations.append((field, "allowed"))

    return violations


def _to_records(records):
    """Normalize a DataFrame or iterable of mapping records into a record iterable."""
    if hasattr(records, "to_dict"):
        return records.to_dict(orient="records")
    return records


def read_csv_as_records(path):
    """Read a CSV file as raw string dicts without implicit NA coercion."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summarize_validation(records, stage, schema=SCHEMA):
    """Aggregate field-rule violation counts and total violating rows for a stage."""
    counts = Counter()
    rows_with_any_violation = 0

    for record in _to_records(records):
        rec_violations = validate_record(record, schema)
        if rec_violations:
            rows_with_any_violation += 1
            counts.update(rec_violations)

    rows = [
        {"stage": stage, "field": field, "rule": rule, "violations": count}
        for (field, rule), count in sorted(counts.items())
    ]
    rows.append(
        {
            "stage": stage,
            "field": "ALL",
            "rule": "rows_with_any_violation",
            "violations": rows_with_any_violation,
        }
    )
    return rows


def build_validation_report(raw_records, clean_records, schema=SCHEMA):
    """Combine raw and clean validation summary rows for outputs/validation_report.csv."""
    return summarize_validation(raw_records, "raw", schema) + summarize_validation(
        clean_records, "clean", schema
    )


def write_validation_report(
    raw_records,
    clean_records,
    output_path="outputs/validation_report.csv",
    schema=SCHEMA,
):
    """Write outputs/validation_report.csv from raw and clean subscriber records."""
    rows = build_validation_report(raw_records, clean_records, schema=schema)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["stage", "field", "rule", "violations"])
        writer.writeheader()
        writer.writerows(rows)
    return rows
