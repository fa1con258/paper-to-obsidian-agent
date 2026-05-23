from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Literal

# This file lives in scripts/, so the project root is one level above that folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOMAIN = "MedAI"
MODEL_NAME = "gpt-4o-mini"
max_chars = 60000  # Later this can be upgraded to chunked extraction for long papers.
FRONT_MATTER_SUFFIX = ".front_matter.md"
UNKNOWN_VENUE_TYPES = {"", "unknown", "uncertain", "n/a", "none", "null"}


def configure_console_encoding() -> None:
    """Prefer UTF-8 logs when the current Python build supports reconfigure()."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except ValueError:
                pass


def bootstrap_local_venv() -> None:
    """
    Add this repo's .venv site-packages to sys.path when available.

    This keeps the script beginner-friendly to run as:
    `python scripts/extract_metadata.py ...`
    """
    venv_site_packages = PROJECT_ROOT / ".venv" / "Lib" / "site-packages"
    if venv_site_packages.exists():
        sys.path.insert(0, str(venv_site_packages))


configure_console_encoding()
bootstrap_local_venv()

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field


class PaperMetadata(BaseModel):
    """Structured output schema for one medical imaging AI paper."""

    title: str | None = None
    year: str | None = None
    venue: str | None = None
    venue_name: str | None = None
    venue_type: str | None = None
    venue_evidence: str | None = None
    year_evidence: str | None = None
    paper_type: str | None = None
    research_problem: str | None = None
    one_sentence_summary: str | None = None
    tasks: list[str] = Field(default_factory=list)
    medical_targets: list[str] = Field(default_factory=list)
    modalities: list[str] = Field(default_factory=list)
    methods: list[str] = Field(default_factory=list)
    datasets: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)
    main_contributions: list[str] = Field(default_factory=list)
    experimental_findings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    future_work: list[str] = Field(default_factory=list)
    obsidian_links: list[str] = Field(default_factory=list)
    reading_priority: Literal["high", "medium", "low"]


def log(message: str) -> None:
    """Print a clear step log."""
    print(message)


def parse_args() -> argparse.Namespace:
    """Read command line arguments."""
    parser = argparse.ArgumentParser(
        description="Extract structured metadata from one paper Markdown file."
    )
    parser.add_argument(
        "--md",
        required=True,
        help="Input Markdown file path, for example temp/parsed_md/paper.md.",
    )
    parser.add_argument(
        "--domain",
        default=DEFAULT_DOMAIN,
        help=f"Research domain label. Default: {DEFAULT_DOMAIN}.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only validate configuration. Do not call the OpenAI API.",
    )
    return parser.parse_args()


def generate_filename_candidates(file_name: str) -> list[str]:
    """
    Build possible filename variants.

    This helps when Windows shell encoding causes a non-ASCII filename to be
    decoded incorrectly before Python receives it.
    """
    candidates: list[str] = []

    def add_candidate(value: str) -> None:
        if value and value not in candidates:
            candidates.append(value)

    add_candidate(file_name)

    for source_encoding in ("latin-1", "cp1252"):
        for target_encoding in ("gbk", "utf-8"):
            try:
                repaired = file_name.encode(source_encoding).decode(target_encoding)
            except (UnicodeEncodeError, UnicodeDecodeError):
                continue
            add_candidate(repaired)

    return candidates


def resolve_input_path(raw_path: str) -> Path:
    """
    Resolve a user path relative to the project root when needed.

    If the direct path does not exist, try a few filename repairs in the same
    folder. This mirrors the robustness used in the stage-1 parser.
    """
    input_path = Path(raw_path).expanduser()
    if not input_path.is_absolute():
        input_path = PROJECT_ROOT / input_path

    if input_path.exists():
        return input_path.resolve()

    parent_dir = input_path.parent
    if parent_dir.exists():
        for candidate_name in generate_filename_candidates(input_path.name):
            candidate_path = parent_dir / candidate_name
            if candidate_path.exists():
                return candidate_path.resolve()

    return input_path.resolve()


def read_text_file(file_path: Path, description: str) -> str:
    """Read a UTF-8 text file and raise a clear error when it is missing or empty."""
    if not file_path.exists():
        raise FileNotFoundError(f"{description} not found: {file_path}")

    text = file_path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"{description} is empty: {file_path}")

    return text


def load_environment() -> str:
    """Load .env from the project root and return OPENAI_API_KEY."""
    load_dotenv(PROJECT_ROOT / ".env")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "Missing OPENAI_API_KEY in .env. Please add it before running this script."
        )

    return api_key


def load_stoplist(stoplist_path: Path) -> set[str]:
    """Load stop words and normalize them for stable matching."""
    stop_words: set[str] = set()

    for line in stoplist_path.read_text(encoding="utf-8").splitlines():
        raw_value = line.strip()
        if not raw_value:
            continue
        stop_words.add(normalize_link_text(raw_value))

    return stop_words


def normalize_link_text(text: str) -> str:
    """
    Normalize link text for stoplist comparison.

    Example:
    - [[Metric/Dice]] -> dice
    - [[MedAI/Segmentation]] -> segmentation
    - [[Dataset/BraTS|BraTS dataset]] -> brats
    """
    cleaned = text.strip()

    if cleaned.startswith("[[") and cleaned.endswith("]]"):
        cleaned = cleaned[2:-2].strip()

    if "|" in cleaned:
        cleaned = cleaned.split("|", 1)[0].strip()

    if "/" in cleaned:
        cleaned = cleaned.split("/")[-1].strip()

    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"[_-]+", " ", cleaned)
    cleaned = re.sub(r"[^\w\s]", "", cleaned, flags=re.UNICODE)
    return cleaned.casefold().strip()


def filter_obsidian_links(links: list[str], stoplist: set[str]) -> list[str]:
    """
    Remove overly generic Obsidian links, keep order, and deduplicate.

    The stoplist check only removes links whose core text exactly matches a
    generic concept such as `Segmentation` or `CNN`.
    """
    filtered_links: list[str] = []
    seen_links: set[str] = set()

    for link in links:
        if not isinstance(link, str):
            continue

        cleaned_link = link.strip()
        if not cleaned_link:
            continue

        core_text = normalize_link_text(cleaned_link)
        if core_text in stoplist:
            continue

        if cleaned_link in seen_links:
            continue

        filtered_links.append(cleaned_link)
        seen_links.add(cleaned_link)

    return filtered_links


def build_schema() -> type[PaperMetadata]:
    """
    Return the Pydantic schema class used for Structured Outputs.

    The OpenAI SDK converts this model into a strict JSON Schema automatically.
    """
    return PaperMetadata


def build_front_matter_path(md_path: Path) -> Path:
    """Map one Markdown file to its optional front-matter evidence sidecar."""
    return md_path.with_name(f"{md_path.stem}{FRONT_MATTER_SUFFIX}")


def load_optional_text_file(file_path: Path) -> str:
    """Read a UTF-8 text file when present, otherwise return an empty string."""
    if not file_path.exists():
        return ""
    return file_path.read_text(encoding="utf-8").strip()


def clean_optional_text(value: object) -> str | None:
    """Normalize optional string-like values from the model."""
    if value is None:
        return None

    text = str(value).strip()
    return text or None


def normalize_venue_type(value: object) -> str | None:
    """Map free-form venue type text into a small stable label set."""
    text = clean_optional_text(value)
    if text is None:
        return None

    normalized = text.casefold()
    if normalized in UNKNOWN_VENUE_TYPES:
        return None
    if "preprint" in normalized or "arxiv" in normalized:
        return "preprint"
    if "journal" in normalized:
        return "journal"
    if "workshop" in normalized:
        return "workshop"
    if "conference" in normalized or "symposium" in normalized:
        return "conference"
    return text


def clean_venue_name(value: object) -> str | None:
    """Trim obvious noise from a venue name while preserving the core title."""
    venue_text = clean_optional_text(value)
    if venue_text is None:
        return None

    venue_text = re.sub(r"\s+", " ", venue_text)
    venue_text = re.sub(r"\b(accepted at|published in|appears in)\b[:\s-]*", "", venue_text, flags=re.IGNORECASE)
    venue_text = re.sub(r"\((?:19|20)\d{2}\)$", "", venue_text).strip(" ,;:-")
    venue_text = re.sub(r",\s*(?:19|20)\d{2}$", "", venue_text).strip(" ,;:-")
    venue_text = re.sub(r"\s+(?:19|20)\d{2}$", "", venue_text).strip(" ,;:-")
    return venue_text or None


def extract_year_from_text(text: object) -> str | None:
    """Return the first plausible four-digit year from evidence text."""
    evidence_text = clean_optional_text(text)
    if evidence_text is None:
        return None

    for match in re.finditer(r"(?<!\d)(19\d{2}|20\d{2})(?!\d)", evidence_text):
        return match.group(1)
    return None


def normalize_venue_and_year(metadata: dict) -> dict:
    """
    Normalize venue metadata after the LLM step.

    Year is only accepted when it appears in explicit evidence text or a venue
    instance string. We do not preserve free-form year guesses from the model.
    """
    venue_name = clean_venue_name(metadata.get("venue_name"))
    venue = clean_venue_name(metadata.get("venue"))
    venue_evidence = clean_optional_text(metadata.get("venue_evidence"))
    year_evidence = clean_optional_text(metadata.get("year_evidence"))
    venue_type = normalize_venue_type(metadata.get("venue_type"))

    final_venue = venue_name or venue
    year_candidates = [
        extract_year_from_text(year_evidence),
        extract_year_from_text(venue_evidence),
        extract_year_from_text(venue_name),
        extract_year_from_text(venue),
    ]
    final_year = next((candidate for candidate in year_candidates if candidate), None)

    if venue_type == "preprint" and year_evidence is None and venue_evidence is None:
        final_year = None

    metadata["venue_name"] = venue_name
    metadata["venue_type"] = venue_type
    metadata["venue_evidence"] = venue_evidence
    metadata["year_evidence"] = year_evidence
    metadata["venue"] = final_venue
    metadata["year"] = final_year
    return metadata


def call_openai_for_metadata(
    *,
    api_key: str,
    model_name: str,
    system_prompt: str,
    domain: str,
    front_matter_text: str,
    markdown_text: str,
) -> dict:
    """Call the OpenAI Responses API and return parsed metadata as a dict."""
    schema_model = build_schema()
    client = OpenAI(api_key=api_key)

    user_prompt = (
        f"Domain: {domain}\n"
        f"Front-matter evidence length sent to model: {len(front_matter_text)} characters\n"
        f"Markdown length sent to model: {len(markdown_text)} characters\n\n"
        "Front-matter evidence is the highest-priority source for venue and publication metadata.\n\n"
        "Front-matter evidence:\n"
        f"{front_matter_text or '(empty)'}\n\n"
        "Extract metadata from the following paper Markdown.\n\n"
        "Paper Markdown:\n"
        f"{markdown_text}"
    )

    response = client.responses.parse(
        model=model_name,
        instructions=system_prompt,
        input=user_prompt,
        text_format=schema_model,
        temperature=0,
    )

    parsed_output = response.output_parsed
    if parsed_output is None:
        raise RuntimeError(
            "OpenAI returned a response, but no structured JSON payload was parsed."
        )

    return parsed_output.model_dump()


def ensure_output_dir() -> Path:
    """Create the JSON output directory if needed."""
    output_dir = PROJECT_ROOT / "temp" / "llm_json"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def build_output_path(md_path: Path) -> Path:
    """Map one Markdown input file to one JSON output file."""
    output_dir = ensure_output_dir()
    return output_dir / f"{md_path.stem}.json"


def save_json_output(data: dict, output_path: Path) -> None:
    """Save the final JSON using readable formatting."""
    output_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    log("[1/7] Loading command line arguments")
    args = parse_args()

    md_path = resolve_input_path(args.md)
    prompt_path = PROJECT_ROOT / "prompts" / "med_ai_system_prompt.md"
    stoplist_path = PROJECT_ROOT / "prompts" / "stoplist_med_ai.txt"
    output_path = build_output_path(md_path)
    front_matter_path = build_front_matter_path(md_path)

    log("[2/7] Loading environment variables")
    api_key = load_environment()

    log("[3/7] Reading Markdown file")
    markdown_text = read_text_file(md_path, "Markdown file")
    markdown_excerpt = markdown_text[:max_chars]

    log("[4/7] Reading prompt and stoplist")
    system_prompt = read_text_file(prompt_path, "System prompt")
    read_text_file(stoplist_path, "Stoplist file")
    stoplist = load_stoplist(stoplist_path)
    front_matter_text = load_optional_text_file(front_matter_path)

    if args.dry_run:
        print(f"[DRY RUN] Markdown file: {md_path}")
        print(f"[DRY RUN] Output JSON: {output_path}")
        print(f"[DRY RUN] Front-matter evidence: {front_matter_path}")
        print(f"[DRY RUN] Model: {MODEL_NAME}")
        print(f"[DRY RUN] Domain: {args.domain}")
        print("[DRY RUN] Configuration looks good.")
        print("[DRY RUN] No OpenAI API call was made.")
        return

    log("[5/7] Calling OpenAI")
    metadata = call_openai_for_metadata(
        api_key=api_key,
        model_name=MODEL_NAME,
        system_prompt=system_prompt,
        domain=args.domain,
        front_matter_text=front_matter_text,
        markdown_text=markdown_excerpt,
    )

    log("[6/7] Filtering Obsidian links")
    metadata["obsidian_links"] = filter_obsidian_links(
        metadata.get("obsidian_links", []),
        stoplist,
    )
    metadata = normalize_venue_and_year(metadata)

    log("[7/7] Saving JSON output")
    save_json_output(metadata, output_path)
    print(f"Saved JSON to: {output_path}")


if __name__ == "__main__":
    main()
