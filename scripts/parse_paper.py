from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# This file lives in scripts/, so the project root is one level above that folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONT_MATTER_PAGE_COUNT = 2


def configure_console_encoding() -> None:
    """Prefer UTF-8 logs when the current Python build supports reconfigure()."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8")
            except ValueError:
                # Some environments do not allow reconfiguring the active stream.
                pass


def bootstrap_local_venv() -> None:
    """
    Add this repo's .venv site-packages to sys.path when available.

    This lets `python scripts/parse_paper.py ...` work even if the user's
    global Python does not have the required packages installed.
    """
    venv_site_packages = PROJECT_ROOT / ".venv" / "Lib" / "site-packages"
    if venv_site_packages.exists():
        sys.path.insert(0, str(venv_site_packages))


configure_console_encoding()
bootstrap_local_venv()

from dotenv import load_dotenv


def log(message: str) -> None:
    """Print a simple log line so each step is visible."""
    print(f"[parse_paper] {message}")


def generate_filename_candidates(file_name: str) -> list[str]:
    """
    Build possible filename variants.

    This helps with two common command-line issues on Windows:
    1. the user omits the .pdf suffix
    2. non-ASCII characters are decoded incorrectly by the shell/Python setup
    """
    candidates: list[str] = []

    def add_candidate(value: str) -> None:
        if value and value not in candidates:
            candidates.append(value)

    add_candidate(file_name)

    if not Path(file_name).suffix:
        add_candidate(f"{file_name}.pdf")

    for source_encoding in ("latin-1", "cp1252"):
        for target_encoding in ("gbk", "utf-8"):
            try:
                repaired = file_name.encode(source_encoding).decode(target_encoding)
            except (UnicodeEncodeError, UnicodeDecodeError):
                continue

            add_candidate(repaired)
            if not Path(repaired).suffix:
                add_candidate(f"{repaired}.pdf")

    return candidates


def resolve_pdf_path(raw_pdf_path: str) -> Path:
    """
    Resolve the user-provided PDF path as safely as possible.

    We first try the exact path. If that fails, we try a few filename repairs
    in the same folder without changing the user's intended location.
    """
    original_path = Path(raw_pdf_path).expanduser()

    if original_path.exists():
        return original_path.resolve()

    parent_dir = original_path.parent
    if not parent_dir.exists():
        return original_path.resolve()

    for candidate_name in generate_filename_candidates(original_path.name):
        candidate_path = parent_dir / candidate_name
        if candidate_path.exists():
            log(f"Resolved PDF path to existing file: {candidate_path}")
            return candidate_path.resolve()

    return original_path.resolve()


def parse_args() -> argparse.Namespace:
    """Read command line arguments."""
    parser = argparse.ArgumentParser(
        description="Parse a PDF into Markdown with LlamaParse."
    )
    parser.add_argument("--pdf", required=True, help="Path to the PDF file.")
    parser.add_argument(
        "--domain",
        required=True,
        help="Paper domain, for example: biology / finance / cs. Currently only logged.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only print what would happen. Do not call LlamaParse.",
    )
    return parser.parse_args()


def load_environment() -> str:
    """
    Load environment variables from .env and return the LlamaParse API key.

    LlamaParse commonly uses LLAMA_CLOUD_API_KEY.
    """
    log("Loading environment variables from .env")
    load_dotenv(PROJECT_ROOT / ".env")

    api_key = os.getenv("LLAMA_CLOUD_API_KEY")
    if not api_key:
        raise ValueError(
            "Missing LLAMA_CLOUD_API_KEY in .env. Please add it before running."
        )

    log("Environment loaded successfully")
    return api_key


def ensure_output_dir() -> Path:
    """Create the Markdown output directory if it does not exist."""
    output_dir = PROJECT_ROOT / "temp" / "parsed_md"
    output_dir.mkdir(parents=True, exist_ok=True)
    log(f"Output directory ready: {output_dir}")
    return output_dir


def build_front_matter_markdown(documents: list) -> str:
    """
    Build a small sidecar Markdown file from the first few parsed pages.

    Venue and publication evidence usually appears on the first page, sometimes
    the second, so we preserve that region separately for stage two.
    """
    sections: list[str] = []

    fallback_sections: list[str] = []

    for index, document in enumerate(documents, start=1):
        page_number = document.metadata.get("page_number")
        page_text = document.text.strip()
        if not page_text:
            continue

        if isinstance(page_number, int) and page_number <= FRONT_MATTER_PAGE_COUNT:
            sections.append(f"## Page {page_number}\n\n{page_text}")

        if index <= FRONT_MATTER_PAGE_COUNT:
            fallback_sections.append(f"## Chunk {index}\n\n{page_text}")

    if sections:
        return "\n\n".join(sections).strip()

    return "\n\n".join(fallback_sections).strip()


def parse_pdf_to_markdown(pdf_path: Path, api_key: str) -> tuple[str, str]:
    """
    Use LlamaParse to convert a PDF file into Markdown text.

    The result can contain multiple document chunks, so we join them together.
    """
    # Import here so --dry-run does not load the parser package unnecessarily.
    from llama_parse import LlamaParse

    log("Creating LlamaParse parser")
    parser = LlamaParse(
        api_key=api_key,
        result_type="markdown",
    )

    log("Sending PDF to LlamaParse")
    documents = parser.load_data(str(pdf_path))

    if not documents:
        raise RuntimeError(
            "LlamaParse finished but returned no document chunks. "
            "Please check the API response or the source PDF."
        )

    log(f"LlamaParse returned {len(documents)} document chunk(s)")
    markdown_text = "\n\n".join(doc.text for doc in documents)
    front_matter_text = build_front_matter_markdown(documents)
    return markdown_text, front_matter_text


def save_markdown(markdown_text: str, pdf_path: Path, output_dir: Path) -> Path:
    """Save parsed Markdown using the original PDF filename."""
    output_path = output_dir / f"{pdf_path.stem}.md"
    output_path.write_text(markdown_text, encoding="utf-8")
    log(f"Markdown saved to: {output_path}")
    return output_path


def save_front_matter_markdown(
    front_matter_text: str,
    pdf_path: Path,
    output_dir: Path,
) -> Path | None:
    """Save the first-page evidence sidecar when it contains useful text."""
    if not front_matter_text.strip():
        log("No front-matter evidence text was produced")
        return None

    output_path = output_dir / f"{pdf_path.stem}.front_matter.md"
    output_path.write_text(front_matter_text, encoding="utf-8")
    log(f"Front-matter evidence saved to: {output_path}")
    return output_path


def main() -> None:
    log("Starting PDF parsing script")
    args = parse_args()

    pdf_path = resolve_pdf_path(args.pdf)
    log(f"Received PDF path: {pdf_path}")
    log(f"Received domain: {args.domain}")
    log(f"Dry run mode: {args.dry_run}")

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    output_dir = ensure_output_dir()

    if args.dry_run:
        log("Dry run enabled, skipping .env loading and LlamaParse call")
        log(f"Would parse: {pdf_path}")
        log(f"Would save Markdown to: {output_dir / f'{pdf_path.stem}.md'}")
        log("Dry run finished")
        return

    api_key = load_environment()
    markdown_text, front_matter_text = parse_pdf_to_markdown(pdf_path, api_key)
    save_markdown(markdown_text, pdf_path, output_dir)
    save_front_matter_markdown(front_matter_text, pdf_path, output_dir)
    log("All steps finished successfully")


if __name__ == "__main__":
    main()
