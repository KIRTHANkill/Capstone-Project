"""Extraction schema contract, prompt builder, strict JSON parser, and validator."""

from __future__ import annotations

import json
import math
from typing import Any

from guards import clean_for_prompt

__all__ = [
    "CONTRACT",
    "clean_for_prompt",
    "build_prompt",
    "parse",
    "check",
]

CONTRACT: dict[str, dict[str, Any]] = {
    "reasoning": {
        "type": "string",
        "nullable": False,
        "description": "One concise sentence explaining the classification.",
    },
    "customer_name": {
        "type": "string",
        "nullable": True,
    },
    "product": {
        "type": "string",
        "nullable": True,
    },
    "issue_type": {
        "type": "string",
        "nullable": False,
        "allowed": ["billing", "technical", "cancellation", "other"],
    },
    "urgency": {
        "type": "string",
        "nullable": False,
        "allowed": ["urgent", "normal", "low"],
    },
    "refund_requested": {
        "type": "boolean",
        "nullable": False,
    },
    "amount_inr": {
        "type": "number",
        "nullable": True,
    },
}

_TYPE_VALIDATORS = {
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "number": lambda v: (
        isinstance(v, (int, float))
        and not isinstance(v, bool)
        and math.isfinite(v)
    ),
}


def build_prompt(text: str, feedback: str = "") -> str:
    """Build an extraction prompt from the contract, optional retry feedback, and customer text."""
    parts = [
        "Write only valid JSON following this contract:",
        json.dumps(CONTRACT),
    ]
    if feedback:
        parts.append(feedback)
    parts.append(f"MESSAGE: {text}")
    return "\n".join(parts)


def parse(raw: str) -> dict[str, Any]:
    """Strictly parse raw model output into a JSON object without repairing malformed text."""
    if not isinstance(raw, str):
        raise ValueError("Model output must be a string.")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Response is not valid JSON: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected a JSON object, got {type(parsed).__name__}.")
    return parsed


def check(result: Any) -> list[str]:
    """Validate a parsed JSON object against CONTRACT and return any violation descriptions."""
    if not isinstance(result, dict):
        return [f"Expected a JSON object, got {type(result).__name__}."]

    problems: list[str] = []
    for key in CONTRACT:
        if key not in result:
            problems.append(f"Missing required key '{key}'.")
    for key in result:
        if key not in CONTRACT:
            problems.append(f"Unexpected key '{key}'.")

    for key, spec in CONTRACT.items():
        if key not in result:
            continue
        value = result[key]
        if value is None:
            if not spec["nullable"]:
                problems.append(f"Key '{key}' cannot be null.")
            continue

        expected_type = spec["type"]
        validator = _TYPE_VALIDATORS[expected_type]
        if not validator(value):
            problems.append(
                f"Key '{key}' must be {expected_type}, got {type(value).__name__}."
            )
            continue

        allowed = spec.get("allowed")
        if allowed is not None and value not in allowed:
            problems.append(
                f"Key '{key}' must be one of {allowed}, got {value!r}."
            )

    return problems
