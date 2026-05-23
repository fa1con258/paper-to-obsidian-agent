from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# This file lives in scripts/, so the project root is one level above that folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_FIELDS = [
    "title",
    "year",
    "venue",
    "paper_type",
    "research_problem",
    "one_sentence_summary",
    "tasks",
    "medical_targets",
    "modalities",
    "methods",
    "datasets",
    "metrics",
    "main_contributions",
    "experimental_findings",
    "limitations",
    "future_work",
    "obsidian_links",
    "reading_priority",
]

STRING_OR_NULL_FIELDS = [
    "title",
    "year",
    "venue",
    "paper_type",
    "research_problem",
    "one_sentence_summary",
]

LIST_FIELDS = [
    "tasks",
    "medical_targets",
    "modalities",
    "methods",
    "datasets",
    "metrics",
    "main_contributions",
    "experimental_findings",
    "limitations",
    "future_work",
    "obsidian_links",
]

ALLOWED_READING_PRIORITIES = {"high", "medium", "low"}

WARN_EMPTY_FIELDS = [
    "title",
    "research_problem",
    "one_sentence_summary",
    "tasks",
    "methods",
    "main_contributions",
    "obsidian_links",
    "datasets",
    "metrics",
    "modalities",
    "medical_targets",
]

GENERIC_OBSIDIAN_LINKS = {
    "Deep Learning",
    "Machine Learning",
    "Artificial Intelligence",
    "CNN",
    "Convolutional Neural Network",
    "Transformer",
    "Attention",
    "Self-Attention",
    "Python",
    "PyTorch",
    "TensorFlow",
    "Experiment",
    "Dataset",
    "Model",
    "Method",
    "Framework",
    "Image",
    "Medical Image",
    "Segmentation",
    "Classification",
    "Detection",
    "Training",
    "Testing",
    "Validation",
    "Performance",
    "Accuracy",
    "Loss Function",
    "Optimizer",
}


def configure_console_encoding() -> None:
    """Prefer UTF-8 console output when supported."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except ValueError:
                pass


configure_console_encoding()


def parse_args() -> argparse.Namespace:
    """Read command line arguments."""
    parser = argparse.ArgumentParser(
        description="Validate one metadata JSON file generated in stage two."
    )
    parser.add_argument(
        "--json",
        required=True,
        help="Input metadata JSON file path, for example temp/llm_json/paper.json.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Treat WARN findings as a non-zero exit condition.",
    )
    return parser.parse_args()


def resolve_path(raw_path: str) -> Path:
    """Resolve a path relative to the project root when it is not absolute."""
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def load_json(path: Path) -> tuple[dict[str, Any] | None, list[str], list[str]]:
    """Load the target JSON file and return data plus findings."""
    errors: list[str] = []
    warnings: list[str] = []

    if not path.exists():
        errors.append(f"JSON file not found: {path}")
        return None, errors, warnings

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        errors.append(f"JSON parse failed: {exc}")
        return None, errors, warnings

    if not isinstance(data, dict):
        errors.append("Top-level JSON value must be an object.")
        return None, errors, warnings

    return data, errors, warnings


def validate_required_fields(data: dict[str, Any]) -> list[str]:
    """Check whether all required fields exist."""
    errors: list[str] = []
    for field in REQUIRED_FIELDS:
        if field not in data:
            errors.append(f"Missing required field: {field}")
    return errors


def validate_types(data: dict[str, Any]) -> list[str]:
    """Check whether fields use the expected basic types."""
    errors: list[str] = []

    for field in STRING_OR_NULL_FIELDS:
        if field in data and data[field] is not None and not isinstance(data[field], str):
            errors.append(f"{field} must be a string or null.")

    for field in LIST_FIELDS:
        if field in data and not isinstance(data[field], list):
            errors.append(f"{field} must be a list.")

    return errors


def validate_reading_priority(data: dict[str, Any]) -> list[str]:
    """Validate the allowed reading priority values."""
    errors: list[str] = []
    value = data.get("reading_priority")
    if value not in ALLOWED_READING_PRIORITIES:
        errors.append("reading_priority must be one of: high, medium, low.")
    return errors


def check_empty_fields(data: dict[str, Any]) -> list[str]:
    """Warn when important fields are present but empty."""
    warnings: list[str] = []

    for field in WARN_EMPTY_FIELDS:
        value = data.get(field)
        if isinstance(value, str):
            if not value.strip():
                warnings.append(f"{field} is empty.")
        elif isinstance(value, list):
            if not value:
                warnings.append(f"{field} is empty.")
        elif value is None:
            warnings.append(f"{field} is empty.")

    return warnings


def check_generic_links(data: dict[str, Any]) -> list[str]:
    """Warn when obsidian links contain overly generic concepts."""
    warnings: list[str] = []
    links = data.get("obsidian_links")
    if not isinstance(links, list):
        return warnings

    generic_matches: list[str] = []
    seen: set[str] = set()

    for item in links:
        if not isinstance(item, str):
            continue
        normalized = item.strip()
        if normalized in GENERIC_OBSIDIAN_LINKS and normalized not in seen:
            seen.add(normalized)
            generic_matches.append(normalized)

    if generic_matches:
        warnings.append(
            "Generic obsidian links detected: " + ", ".join(generic_matches) + "."
        )

    return warnings


def main() -> int:
    """Run validation and return a process exit code."""
    args = parse_args()
    json_path = resolve_path(args.json)

    data, errors, warnings = load_json(json_path)
    if data is None:
        for error in errors:
            print(f"[ERROR] {error}")
        print("[RESULT] FAILED.")
        return 1

    print("[OK] JSON syntax is valid.")

    errors.extend(validate_required_fields(data))
    if errors:
        for error in errors:
            print(f"[ERROR] {error}")
        print("[RESULT] FAILED.")
        return 1

    print("[OK] Required fields exist.")

    errors.extend(validate_types(data))
    errors.extend(validate_reading_priority(data))
    warnings.extend(check_empty_fields(data))
    warnings.extend(check_generic_links(data))

    for error in errors:
        print(f"[ERROR] {error}")

    for warning in warnings:
        print(f"[WARN] {warning}")

    if errors:
        print("[RESULT] FAILED.")
        return 1

    if warnings:
        print("[RESULT] PASS with warnings.")
        return 1 if args.strict else 0

    print("[RESULT] PASS.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
