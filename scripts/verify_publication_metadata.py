from __future__ import annotations

import argparse
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

# This file lives in scripts/, so the project root is one level above that folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OPENALEX_WORKS_URL = "https://api.openalex.org/works"
CROSSREF_WORKS_URL = "https://api.crossref.org/works"
HTTP_TIMEOUT_SECONDS = 30
MAX_MARKDOWN_CHARS = 8000
PREPRINT_LABELS = ("arxiv", "bioarxiv", "medrxiv", "chemrxiv", "ssrn", "preprint")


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


def log(message: str) -> None:
    """Print a clear step log."""
    print(message)


def parse_args() -> argparse.Namespace:
    """Read command line arguments."""
    parser = argparse.ArgumentParser(
        description="Verify and refine publication metadata using web bibliographic sources."
    )
    parser.add_argument(
        "--json",
        required=True,
        help="Input metadata JSON file path, for example temp/llm_json/paper.json.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview the verification inputs without performing web requests.",
    )
    return parser.parse_args()


def resolve_path(raw_path: str) -> Path:
    """Resolve a path relative to the project root when it is not absolute."""
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def load_json(path: Path) -> dict[str, Any]:
    """Load the input JSON file."""
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Top-level JSON value must be an object: {path}")
    return data


def save_json(path: Path, data: dict[str, Any]) -> None:
    """Write the verified JSON back to disk."""
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def clean_text(value: Any) -> str:
    """Normalize a scalar value into a stripped string."""
    if value is None:
        return ""
    return str(value).strip()


def normalize_text(text: str) -> str:
    """Normalize text for fuzzy comparison."""
    lowered = text.casefold()
    lowered = re.sub(r"[^a-z0-9]+", " ", lowered)
    lowered = re.sub(r"\s+", " ", lowered).strip()
    return lowered


def build_search_titles(title: str) -> list[str]:
    """Generate a few stable title variants for external search."""
    candidates: list[str] = []

    def add_candidate(value: str) -> None:
        cleaned = re.sub(r"\s+", " ", value).strip()
        if cleaned and cleaned not in candidates:
            candidates.append(cleaned)

    add_candidate(title)

    ascii_like = re.sub(r"[^A-Za-z0-9:,\-() ]+", " ", title)
    add_candidate(ascii_like)

    tokens = ascii_like.split()
    if len(tokens) > 6:
        add_candidate(" ".join(tokens[1:]))

    if ":" in ascii_like:
        add_candidate(ascii_like.split(":", 1)[-1].strip())

    return candidates


def similarity(left: str, right: str) -> float:
    """Compute a fuzzy title similarity score in [0, 1]."""
    left_normalized = normalize_text(left)
    right_normalized = normalize_text(right)
    if not left_normalized or not right_normalized:
        return 0.0
    if left_normalized == right_normalized:
        return 1.0
    return SequenceMatcher(None, left_normalized, right_normalized).ratio()


def build_markdown_paths(json_path: Path) -> list[Path]:
    """Return likely markdown evidence files for the given JSON path."""
    stem = json_path.stem
    parsed_dir = PROJECT_ROOT / "temp" / "parsed_md"
    return [
        parsed_dir / f"{stem}.front_matter.md",
        parsed_dir / f"{stem}.md",
    ]


def load_markdown_evidence(json_path: Path) -> str:
    """Read a small amount of local Markdown evidence for DOI extraction."""
    chunks: list[str] = []
    for path in build_markdown_paths(json_path):
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if text:
            chunks.append(text[:MAX_MARKDOWN_CHARS])
    return "\n\n".join(chunks)


def extract_doi(text: str) -> str | None:
    """Extract the first DOI-like identifier from text."""
    if not text:
        return None

    match = re.search(r"\b(10\.\d{4,9}/[-._;()/:A-Z0-9]+)\b", text, flags=re.IGNORECASE)
    if not match:
        return None

    doi = match.group(1).rstrip(").,;]")
    return doi


def should_verify(data: dict[str, Any]) -> bool:
    """Decide whether network verification is needed."""
    year = clean_text(data.get("year"))
    venue = clean_text(data.get("venue"))
    venue_type = clean_text(data.get("venue_type")).casefold()
    venue_evidence = clean_text(data.get("venue_evidence"))

    if not year or not venue:
        return True
    if venue_type == "preprint":
        return True
    if not venue_evidence:
        return True
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9&\-\s]{1,20}", venue) and not re.search(r"\d{4}", venue_evidence):
        return True
    return False


def get_json(url: str, *, headers: dict[str, str] | None = None) -> dict[str, Any]:
    """Fetch one JSON document over HTTP."""
    request = Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "ResearchGraphAgent/1.0",
            **(headers or {}),
        },
    )
    with urlopen(request, timeout=HTTP_TIMEOUT_SECONDS) as response:
        return json.loads(response.read().decode("utf-8"))


def query_crossref_by_doi(doi: str) -> dict[str, Any] | None:
    """Load a Crossref work record by DOI."""
    doi_path = quote(doi, safe="")
    url = f"{CROSSREF_WORKS_URL}/{doi_path}"

    try:
        payload = get_json(url)
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError):
        return None

    message = payload.get("message")
    return message if isinstance(message, dict) else None


def query_openalex_by_title(title: str) -> list[dict[str, Any]]:
    """Search OpenAlex for likely matching works by title."""
    params = urlencode(
        {
            "filter": f"title.search:{title}",
            "per-page": 8,
        }
    )
    url = f"{OPENALEX_WORKS_URL}?{params}"

    try:
        payload = get_json(url)
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError):
        return []

    results = payload.get("results")
    return results if isinstance(results, list) else []


def query_crossref_by_title(title: str) -> list[dict[str, Any]]:
    """Search Crossref for likely matching works by title."""
    params = urlencode(
        {
            "query.title": title,
            "rows": 5,
        }
    )
    url = f"{CROSSREF_WORKS_URL}?{params}"

    try:
        payload = get_json(url)
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError):
        return []

    message = payload.get("message")
    if not isinstance(message, dict):
        return []

    items = message.get("items")
    return items if isinstance(items, list) else []


def classify_venue_type_from_source(source_type: str, source_name: str) -> str | None:
    """Map source labels into the JSON venue_type vocabulary."""
    combined = f"{source_type} {source_name}".casefold()
    if any(label in combined for label in PREPRINT_LABELS):
        return "preprint"
    if "conference" in combined or "proceeding" in combined:
        return "conference"
    if "journal" in combined:
        return "journal"
    if "workshop" in combined:
        return "workshop"
    return None


def is_preprint_source(source_name: str, venue_type: str | None) -> bool:
    """Check whether a source should be treated as a preprint venue."""
    if venue_type == "preprint":
        return True
    return any(label in source_name.casefold() for label in PREPRINT_LABELS)


def pick_crossref_year(message: dict[str, Any]) -> str | None:
    """Extract a publication year from Crossref date parts."""
    date_keys = ("published-print", "published-online", "issued", "created")
    for key in date_keys:
        node = message.get(key)
        if not isinstance(node, dict):
            continue
        date_parts = node.get("date-parts")
        if (
            isinstance(date_parts, list)
            and date_parts
            and isinstance(date_parts[0], list)
            and date_parts[0]
        ):
            year = date_parts[0][0]
            if isinstance(year, int):
                return str(year)
    return None


def crossref_to_candidate(
    message: dict[str, Any],
    *,
    source_label: str,
) -> dict[str, Any] | None:
    """Convert a Crossref work record into an internal candidate."""
    title_values = message.get("title")
    title = title_values[0].strip() if isinstance(title_values, list) and title_values else ""
    if not title:
        return None

    container = message.get("container-title")
    venue_name = container[0].strip() if isinstance(container, list) and container else ""
    work_type = clean_text(message.get("type"))
    venue_type = None
    if work_type == "posted-content":
        venue_type = "preprint"
    elif "proceedings" in work_type or "conference" in work_type:
        venue_type = "conference"
    elif "journal" in work_type or work_type == "journal-article":
        venue_type = "journal"

    return {
        "title": title,
        "venue": venue_name or clean_text(message.get("publisher")),
        "venue_type": venue_type,
        "year": pick_crossref_year(message),
        "source": source_label,
        "evidence": f"Crossref DOI record for {clean_text(message.get('DOI'))}",
        "is_official": venue_type is not None and venue_type != "preprint",
    }


def openalex_to_candidate(work: dict[str, Any]) -> dict[str, Any] | None:
    """Convert one OpenAlex work into an internal candidate."""
    title = clean_text(work.get("display_name") or work.get("title"))
    if not title:
        return None

    primary_location = work.get("primary_location")
    source: dict[str, Any] = {}
    if isinstance(primary_location, dict):
        raw_source = primary_location.get("source")
        if isinstance(raw_source, dict):
            source = raw_source

    source_name = clean_text(source.get("display_name"))
    source_type = clean_text(source.get("type"))
    venue_type = classify_venue_type_from_source(source_type, source_name)
    if venue_type is None and clean_text(work.get("type_crossref")) == "posted-content":
        venue_type = "preprint"

    publication_year = work.get("publication_year")
    year = str(publication_year) if isinstance(publication_year, int) else None
    is_official = not is_preprint_source(source_name, venue_type)
    landing_page_url = ""
    if isinstance(primary_location, dict):
        landing_page_url = clean_text(primary_location.get("landing_page_url"))

    evidence_bits = [bit for bit in [source_name, landing_page_url] if bit]
    evidence = " | ".join(evidence_bits) or clean_text(work.get("id"))

    return {
        "title": title,
        "venue": source_name,
        "venue_type": venue_type,
        "year": year,
        "source": "OpenAlex title search",
        "evidence": evidence,
        "is_official": is_official and bool(source_name),
    }


def score_candidate(
    candidate: dict[str, Any],
    *,
    title: str,
    venue_hint: str,
    venue_type_hint: str,
) -> float:
    """Score one candidate using title match and source agreement."""
    score = similarity(title, clean_text(candidate.get("title")))

    venue_name = clean_text(candidate.get("venue"))
    if venue_hint and venue_name:
        score += 0.15 * similarity(venue_hint, venue_name)

    candidate_venue_type = clean_text(candidate.get("venue_type")).casefold()
    if venue_type_hint and candidate_venue_type and venue_type_hint == candidate_venue_type:
        score += 0.08

    if candidate.get("is_official"):
        score += 0.04
    elif venue_type_hint != "preprint":
        score -= 0.08

    if not candidate.get("year"):
        score -= 0.05

    return score


def choose_best_candidate(candidates: list[dict[str, Any]], *, title: str, venue_hint: str, venue_type_hint: str) -> dict[str, Any] | None:
    """Pick the strongest candidate, preferring official publication records."""
    if not candidates:
        return None

    scored: list[tuple[float, dict[str, Any]]] = []
    for candidate in candidates:
        score = score_candidate(
            candidate,
            title=title,
            venue_hint=venue_hint,
            venue_type_hint=venue_type_hint,
        )
        scored.append((score, candidate))

    scored.sort(key=lambda item: item[0], reverse=True)
    top_score, top_candidate = scored[0]
    if top_score < 0.82:
        return None

    official_candidates = [item for item in scored if item[1].get("is_official")]
    if official_candidates:
        official_score, official_candidate = official_candidates[0]
        if official_score >= top_score - 0.03:
            return official_candidate

    return top_candidate


def apply_candidate(data: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Merge the verified publication record into the existing JSON payload."""
    verified_venue = clean_text(candidate.get("venue"))
    verified_venue_type = clean_text(candidate.get("venue_type"))
    verified_year = clean_text(candidate.get("year"))
    source_name = clean_text(candidate.get("source"))
    evidence = clean_text(candidate.get("evidence"))

    if verified_venue:
        data["venue"] = verified_venue
        data["venue_name"] = verified_venue
    if verified_venue_type:
        data["venue_type"] = verified_venue_type
    if verified_year:
        data["year"] = verified_year

    if verified_venue:
        data["venue_evidence"] = f"{source_name}: {evidence}" if source_name else evidence
    if verified_year:
        data["year_evidence"] = f"{source_name}: publication year {verified_year}" if source_name else verified_year

    return data


def verify_metadata(data: dict[str, Any], *, json_path: Path) -> dict[str, Any]:
    """Run web verification and update the metadata in place when confident."""
    if not should_verify(data):
        log("[verify_publication_metadata] Existing metadata already looks sufficient; skipping web verification.")
        return data

    title = clean_text(data.get("title"))
    if not title:
        log("[verify_publication_metadata] Missing title; cannot verify publication metadata.")
        return data

    venue_hint = clean_text(data.get("venue") or data.get("venue_name"))
    venue_type_hint = clean_text(data.get("venue_type")).casefold()
    markdown_evidence = load_markdown_evidence(json_path)
    doi = extract_doi(markdown_evidence)

    candidates: list[dict[str, Any]] = []
    title_queries = build_search_titles(title)

    if doi:
        log(f"[verify_publication_metadata] Found DOI candidate in local evidence: {doi}")
        crossref_message = query_crossref_by_doi(doi)
        crossref_candidate = (
            crossref_to_candidate(
                crossref_message,
                source_label="Crossref DOI",
            )
            if crossref_message is not None
            else None
        )
        if crossref_candidate is not None:
            candidates.append(crossref_candidate)

    seen_candidate_keys: set[tuple[str, str, str]] = set()

    for query_title in title_queries:
        log(f"[verify_publication_metadata] Querying OpenAlex by title variant: {query_title}")
        for work in query_openalex_by_title(query_title):
            candidate = openalex_to_candidate(work)
            if candidate is None:
                continue
            dedupe_key = (
                clean_text(candidate.get("title")),
                clean_text(candidate.get("venue")),
                clean_text(candidate.get("year")),
            )
            if dedupe_key in seen_candidate_keys:
                continue
            seen_candidate_keys.add(dedupe_key)
            candidates.append(candidate)

        log(f"[verify_publication_metadata] Querying Crossref by title variant: {query_title}")
        for item in query_crossref_by_title(query_title):
            candidate = crossref_to_candidate(
                item,
                source_label="Crossref title search",
            )
            if candidate is None:
                continue
            dedupe_key = (
                clean_text(candidate.get("title")),
                clean_text(candidate.get("venue")),
                clean_text(candidate.get("year")),
            )
            if dedupe_key in seen_candidate_keys:
                continue
            seen_candidate_keys.add(dedupe_key)
            candidates.append(candidate)

    best_candidate = choose_best_candidate(
        candidates,
        title=title,
        venue_hint=venue_hint,
        venue_type_hint=venue_type_hint,
    )
    if best_candidate is None:
        log("[verify_publication_metadata] No high-confidence publication match found; keeping existing metadata.")
        return data

    log(
        "[verify_publication_metadata] Applying verified publication metadata: "
        f"venue={clean_text(best_candidate.get('venue'))}, "
        f"year={clean_text(best_candidate.get('year')) or 'null'}, "
        f"source={clean_text(best_candidate.get('source'))}."
    )
    return apply_candidate(data, best_candidate)


def main() -> None:
    log("[1/4] Loading command line arguments")
    args = parse_args()
    json_path = resolve_path(args.json)

    log("[2/4] Reading JSON file")
    data = load_json(json_path)

    title = clean_text(data.get("title"))
    venue = clean_text(data.get("venue"))
    year = clean_text(data.get("year"))
    markdown_evidence = load_markdown_evidence(json_path)
    doi = extract_doi(markdown_evidence)

    if args.dry_run:
        print(f"[DRY RUN] JSON file: {json_path}")
        print(f"[DRY RUN] Title: {title or '(missing)'}")
        print(f"[DRY RUN] Current venue: {venue or '(missing)'}")
        print(f"[DRY RUN] Current year: {year or '(missing)'}")
        print(f"[DRY RUN] Local DOI candidate: {doi or '(none)'}")
        print("[DRY RUN] No web request was made.")
        return

    log("[3/4] Verifying publication metadata")
    verified_data = verify_metadata(data, json_path=json_path)

    log("[4/4] Saving JSON output")
    save_json(json_path, verified_data)
    print(f"Saved verified JSON to: {json_path}")


if __name__ == "__main__":
    main()
