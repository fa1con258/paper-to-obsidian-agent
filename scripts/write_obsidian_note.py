from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

# This file lives in scripts/, so the project root is one level above that folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
INVALID_FILENAME_CHARS = r'[<>:"/\\|?*]'
MAX_FILENAME_LENGTH = 120
OUTPUT_SUBDIR = "10_Papers"
BACKUP_SUBDIR = Path("backups") / "obsidian_notes"
DEFAULT_VAULT = r"D:\read_learn\ResearchVault"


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
        description="Write an Obsidian Markdown note from one metadata JSON file."
    )
    parser.add_argument("--json", required=True, help="Input metadata JSON file path.")
    parser.add_argument(
        "--vault",
        default=DEFAULT_VAULT,
        help=f"Obsidian Vault root directory. Default: {DEFAULT_VAULT}.",
    )
    parser.add_argument("--domain", default="MedAI", help="Domain label.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview output path and Markdown content without writing the file.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite the target note if it already exists.",
    )
    return parser.parse_args()


def resolve_path(raw_path: str) -> Path:
    """Resolve a path relative to the project root when it is not absolute."""
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def load_json(path: Path) -> dict[str, Any]:
    """Load and validate the input JSON file."""
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON format: {path}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Top-level JSON value must be an object: {path}")

    return data


def normalize_text(value: Any, fallback: str = "Not specified.") -> str:
    """Return a safe string value for note rendering."""
    if value is None:
        return fallback

    text = str(value).strip()
    return text or fallback


def safe_filename(title: Any, year: Any) -> str:
    """Build a Windows-safe note filename from year and title."""
    safe_title = normalize_text(title, fallback="Untitled Paper")
    safe_year = normalize_text(year, fallback="")

    stem = f"{safe_year}_{safe_title}" if safe_year else safe_title
    stem = re.sub(INVALID_FILENAME_CHARS, " ", stem)
    stem = re.sub(r"\s+", "_", stem.strip())
    stem = re.sub(r"_+", "_", stem).strip("._")

    if not stem:
        stem = "Untitled_Paper"

    max_stem_length = MAX_FILENAME_LENGTH - len(".md")
    if len(stem) > max_stem_length:
        stem = stem[:max_stem_length].rstrip("._")

    return f"{stem}.md"


def yaml_escape(value: Any) -> str:
    """Serialize a scalar safely for YAML frontmatter."""
    text = "" if value is None else str(value)
    return json.dumps(text, ensure_ascii=False)


def ensure_list(value: Any) -> list[str]:
    """Normalize list-like values into a clean string list."""
    if value is None:
        return []

    items = value if isinstance(value, list) else [value]
    normalized: list[str] = []

    for item in items:
        if item is None:
            continue
        text = str(item).strip()
        if text:
            normalized.append(text)

    return normalized


def format_bullets(items: list[str]) -> str:
    """Render a Markdown bullet list."""
    if not items:
        return "- Not specified."

    return "\n".join(f"- {item}" for item in items)


def format_numbered(items: list[str]) -> str:
    """Render a Markdown numbered list."""
    if not items:
        return "1. Not specified."

    return "\n".join(f"{index}. {item}" for index, item in enumerate(items, start=1))


def format_obsidian_links(items: list[str]) -> str:
    """Normalize Obsidian links, remove blanks, and deduplicate in order."""
    normalized_links: list[str] = []
    seen: set[str] = set()

    for item in items:
        text = item.strip()
        if not text:
            continue

        if not (text.startswith("[[") and text.endswith("]]")):
            text = f"[[{text}]]"

        if text in seen:
            continue

        normalized_links.append(text)
        seen.add(text)

    return format_bullets(normalized_links)


def build_markdown(data: dict[str, Any], json_path: Path, domain: str) -> str:
    """Build the final Obsidian Markdown note."""
    title = normalize_text(data.get("title"))
    year = normalize_text(data.get("year"))
    venue = normalize_text(data.get("venue"))
    paper_type = normalize_text(data.get("paper_type"))
    reading_priority = normalize_text(data.get("reading_priority"))
    one_sentence_summary = normalize_text(data.get("one_sentence_summary"))
    research_problem = normalize_text(data.get("research_problem"))

    tasks = ensure_list(data.get("tasks"))
    medical_targets = ensure_list(data.get("medical_targets"))
    modalities = ensure_list(data.get("modalities"))
    methods = ensure_list(data.get("methods"))
    datasets = ensure_list(data.get("datasets"))
    metrics = ensure_list(data.get("metrics"))
    contributions = ensure_list(data.get("main_contributions"))
    findings = ensure_list(data.get("experimental_findings"))
    limitations = ensure_list(data.get("limitations"))
    future_work = ensure_list(data.get("future_work"))
    obsidian_links = ensure_list(data.get("obsidian_links"))

    frontmatter = "\n".join(
        [
            "---",
            f"title: {yaml_escape(title)}",
            f"year: {yaml_escape(year)}",
            f"venue: {yaml_escape(venue)}",
            f"paper_type: {yaml_escape(paper_type)}",
            f"reading_priority: {yaml_escape(reading_priority)}",
            f"domain: {yaml_escape(domain)}",
            "---",
        ]
    )

    sections = [
        frontmatter,
        f"# {title}",
        "## One-sentence Summary",
        one_sentence_summary,
        "## Basic Info",
        "\n".join(
            [
                f"- Year: {year}",
                f"- Venue: {venue}",
                f"- Paper Type: {paper_type}",
                f"- Reading Priority: {reading_priority}",
            ]
        ),
        "## Research Problem",
        research_problem,
        "## Tasks",
        format_bullets(tasks),
        "## Medical Targets",
        format_bullets(medical_targets),
        "## Modalities",
        format_bullets(modalities),
        "## Methods",
        format_bullets(methods),
        "## Datasets",
        format_bullets(datasets),
        "## Metrics",
        format_bullets(metrics),
        "## Main Contributions",
        format_numbered(contributions),
        "## Experimental Findings",
        format_numbered(findings),
        "## Limitations",
        format_numbered(limitations),
        "## Future Work",
        format_numbered(future_work),
        "## Links",
        format_obsidian_links(obsidian_links),
        "## Source JSON",
        f"`{json_path}`",
    ]

    return "\n\n".join(sections) + "\n"


def get_backup_path(note_path: Path) -> Path:
    """Build a timestamped backup path under the project backup directory."""
    backup_dir = PROJECT_ROOT / BACKUP_SUBDIR
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    backup_name = f"{timestamp}_{note_path.name}"
    backup_path = backup_dir / backup_name

    if not backup_path.exists():
        return backup_path

    suffix = 1
    while True:
        candidate = backup_dir / f"{timestamp}_{note_path.stem}_{suffix}{note_path.suffix}"
        if not candidate.exists():
            return candidate
        suffix += 1


def backup_existing_note(note_path: Path) -> Path:
    """Copy an existing note into the project backup directory."""
    backup_dir = PROJECT_ROOT / BACKUP_SUBDIR
    backup_dir.mkdir(parents=True, exist_ok=True)

    backup_path = get_backup_path(note_path)
    shutil.copy2(note_path, backup_path)
    return backup_path


def main() -> None:
    try:
        args = parse_args()

        json_path = resolve_path(args.json)
        vault_root = resolve_path(args.vault)
        output_dir = vault_root / OUTPUT_SUBDIR

        data = load_json(json_path)
        output_path = output_dir / safe_filename(data.get("title"), data.get("year"))
        markdown = build_markdown(data, json_path, args.domain)

        if args.dry_run:
            print(f"Input JSON: {json_path}")
            print(f"Output Markdown: {output_path}")
            if output_path.exists() and args.overwrite:
                backup_path = get_backup_path(output_path)
                print(f"[DRY RUN] Existing note would be backed up to: {backup_path}")
            print("[DRY RUN] No file was written.")
            return

        output_dir.mkdir(parents=True, exist_ok=True)

        if output_path.exists() and not args.overwrite:
            raise FileExistsError(
                f"Target note already exists: {output_path}\n"
                "Use --overwrite to replace it."
            )

        if output_path.exists() and args.overwrite:
            backup_path = backup_existing_note(output_path)
            print(f"[BACKUP] Existing note backed up to: {backup_path}")

        output_path.write_text(markdown, encoding="utf-8")
        print(f"[OK] Obsidian note written to: {output_path}")
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
