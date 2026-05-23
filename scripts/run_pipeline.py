from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import TextIO

# This file lives in scripts/, so the project root is one level above that folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOMAIN = "MedAI"
LOGS_DIR = PROJECT_ROOT / "logs"
STATUS_PATH = PROJECT_ROOT / "temp" / "pipeline_status.json"


def configure_console_encoding() -> None:
    """Prefer UTF-8 console output when supported."""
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

    This keeps the script runnable as:
    `python scripts/run_pipeline.py ...`
    """
    venv_site_packages = PROJECT_ROOT / ".venv" / "Lib" / "site-packages"
    if venv_site_packages.exists():
        sys.path.insert(0, str(venv_site_packages))


configure_console_encoding()
bootstrap_local_venv()

from dotenv import dotenv_values


def parse_args() -> argparse.Namespace:
    """Read command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run the single-paper ResearchGraphAgent pipeline."
    )
    parser.add_argument("--pdf", required=True, help="Input PDF file path.")
    parser.add_argument("--vault", required=True, help="Obsidian Vault root directory.")
    parser.add_argument(
        "--domain",
        default=DEFAULT_DOMAIN,
        help=f"Research domain label. Default: {DEFAULT_DOMAIN}.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only validate configuration and print the pipeline plan.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing Obsidian note in step 4.",
    )
    parser.add_argument(
        "--strict-validate",
        action="store_true",
        help="Run JSON validation in strict mode so WARN findings also stop the pipeline.",
    )
    return parser.parse_args()


def load_env() -> dict[str, str]:
    """Load .env with python-dotenv and validate required API keys."""
    env_path = PROJECT_ROOT / ".env"
    env_values = dotenv_values(env_path)

    required_keys = ("LLAMA_CLOUD_API_KEY", "OPENAI_API_KEY")
    missing_keys = [key for key in required_keys if not env_values.get(key)]
    if missing_keys:
        missing_text = ", ".join(missing_keys)
        raise ValueError(f"Missing required environment variable(s) in .env: {missing_text}")

    return {
        key: str(value)
        for key, value in env_values.items()
        if value is not None
    }


def check_required_files(pdf_path: Path, vault_path: Path) -> None:
    """Validate required project files and input paths."""
    required_scripts = [
        PROJECT_ROOT / "scripts" / "parse_paper.py",
        PROJECT_ROOT / "scripts" / "extract_metadata.py",
        PROJECT_ROOT / "scripts" / "verify_publication_metadata.py",
        PROJECT_ROOT / "scripts" / "validate_metadata_json.py",
        PROJECT_ROOT / "scripts" / "write_obsidian_note.py",
    ]
    required_files = [
        PROJECT_ROOT / ".env",
        PROJECT_ROOT / "prompts" / "med_ai_system_prompt.md",
        PROJECT_ROOT / "prompts" / "stoplist_med_ai.txt",
        *required_scripts,
    ]

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF path is not a file: {pdf_path}")

    if not vault_path.exists():
        raise FileNotFoundError(f"Vault path not found: {vault_path}")
    if not vault_path.is_dir():
        raise NotADirectoryError(f"Vault path is not a directory: {vault_path}")

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(f"Required file not found: {file_path}")


def ensure_temp_dirs() -> tuple[Path, Path]:
    """Check or create temp output directories."""
    parsed_dir = PROJECT_ROOT / "temp" / "parsed_md"
    json_dir = PROJECT_ROOT / "temp" / "llm_json"

    parsed_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)

    return parsed_dir, json_dir


def write_status(
    *,
    status: str,
    message: str,
    pdf_path: Path | None = None,
    vault_path: Path | None = None,
    domain: str | None = None,
    current_step: str | None = None,
    step_index: int | None = None,
    total_steps: int = 5,
    overwrite: bool | None = None,
    strict_validate: bool | None = None,
    dry_run: bool | None = None,
    log_path: Path | None = None,
    generated_path: Path | None = None,
    error: str | None = None,
) -> None:
    """Persist the current pipeline status for external polling clients such as Zotero."""
    STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": status,
        "message": message,
        "current_step": current_step,
        "step_index": step_index,
        "total_steps": total_steps,
        "pdf_path": str(pdf_path) if pdf_path is not None else None,
        "vault_path": str(vault_path) if vault_path is not None else None,
        "domain": domain,
        "overwrite": overwrite,
        "strict_validate": strict_validate,
        "dry_run": dry_run,
        "log_path": str(log_path) if log_path is not None else None,
        "generated_path": str(generated_path) if generated_path is not None else None,
        "error": error,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    temp_path = STATUS_PATH.with_suffix(".json.tmp")
    temp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temp_path.replace(STATUS_PATH)


def setup_logger() -> tuple[logging.Logger, Path]:
    """Create one log file per pipeline run under the project logs directory."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_path = LOGS_DIR / f"pipeline_{timestamp}.log"

    logger = logging.getLogger(f"run_pipeline.{timestamp}")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(file_handler)

    return logger, log_path


def log_header(
    logger: logging.Logger,
    *,
    start_time: datetime,
    pdf_path: Path,
    vault_path: Path,
    domain: str,
    dry_run: bool,
    overwrite: bool,
    strict_validate: bool,
) -> None:
    """Write the top-level run metadata to the log file."""
    header_lines = [
        "=== ResearchGraphAgent Pipeline Run ===",
        f"start time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"working directory: {PROJECT_ROOT}",
        f"input PDF path: {pdf_path}",
        f"vault path: {vault_path}",
        f"domain: {domain}",
        f"dry_run: {dry_run}",
        f"overwrite: {overwrite}",
        f"strict_validate: {strict_validate}",
        "",
    ]
    logger.info("\n".join(header_lines))


def log_command_result(
    logger: logging.Logger,
    *,
    step_name: str,
    command: list[str],
    stdout: str,
    stderr: str,
    return_code: int,
    generated_label: str,
    generated_path: Path | None,
) -> None:
    """Write one step's command, outputs, exit code, and artifact path to the log."""
    stdout_text = stdout.rstrip() or "(empty)"
    stderr_text = stderr.rstrip() or "(empty)"
    artifact_text = str(generated_path) if generated_path is not None else "(not generated)"

    lines = [
        f"{step_name} command: {' '.join(command)}",
        f"{step_name} stdout:",
        stdout_text,
        f"{step_name} stderr:",
        stderr_text,
        f"{step_name} return code: {return_code}",
        f"{step_name} generated {generated_label}: {artifact_text}",
        "",
    ]
    logger.info("\n".join(lines))


def log_final_status(
    logger: logging.Logger,
    *,
    final_status: str,
    end_time: datetime,
    error_message: str | None = None,
) -> None:
    """Write the final pipeline status and end time to the log."""
    lines = [f"final status: {final_status}"]
    if error_message:
        lines.append(f"error: {error_message}")
    lines.append(f"end time: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("\n".join(lines))


def echo_text(text: str, stream: TextIO) -> None:
    """Replay captured subprocess output to the terminal."""
    if text:
        print(text, end="" if text.endswith("\n") else "\n", file=stream, flush=True)


def snapshot_files(directory: Path, suffix: str) -> dict[Path, int]:
    """Capture file modification times for files with the given suffix."""
    snapshot: dict[Path, int] = {}
    for path in directory.glob(f"*{suffix}"):
        if path.is_file():
            snapshot[path.resolve()] = path.stat().st_mtime_ns
    return snapshot


def find_new_or_latest_file(
    before_snapshot: dict[Path, int],
    after_snapshot: dict[Path, int],
) -> Path | None:
    """Return the newest added or modified file after a pipeline step."""
    candidates: list[tuple[int, Path]] = []

    for path, mtime_ns in after_snapshot.items():
        previous_mtime = before_snapshot.get(path)
        if previous_mtime is None or mtime_ns > previous_mtime:
            candidates.append((mtime_ns, path))

    if not candidates:
        return None

    candidates.sort(key=lambda item: (item[0], str(item[1])))
    return candidates[-1][1]


def find_expected_or_latest_file(
    before_snapshot: dict[Path, int],
    after_snapshot: dict[Path, int],
    expected_path: Path,
) -> Path | None:
    """
    Prefer the expected primary artifact path when it was added or updated.

    This prevents sidecar files from being mistaken as the main step output.
    """
    resolved_expected = expected_path.resolve()
    expected_mtime = after_snapshot.get(resolved_expected)
    if expected_mtime is not None:
        previous_mtime = before_snapshot.get(resolved_expected)
        if previous_mtime is None or expected_mtime > previous_mtime:
            return resolved_expected

    return find_new_or_latest_file(before_snapshot, after_snapshot)


def run_command(cmd: list[str], step_name: str) -> subprocess.CompletedProcess[str]:
    """Run one subprocess, replay output, and return the completed process."""
    print(f"[RUN] {' '.join(cmd)}", flush=True)
    completed = subprocess.run(
        cmd,
        check=False,
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    echo_text(completed.stdout, sys.stdout)
    echo_text(completed.stderr, sys.stderr)
    return completed


def dry_run(args: argparse.Namespace, logger: logging.Logger, log_path: Path) -> None:
    """Validate configuration and print the planned pipeline without executing it."""
    pdf_path = Path(args.pdf).expanduser().resolve()
    vault_path = Path(args.vault).expanduser().resolve()

    check_required_files(pdf_path, vault_path)
    load_env()
    parsed_dir, json_dir = ensure_temp_dirs()
    write_status(
        status="running",
        message="Dry run: validating configuration and preparing plan.",
        pdf_path=pdf_path,
        vault_path=vault_path,
        domain=args.domain,
        current_step="dry_run",
        step_index=0,
        overwrite=args.overwrite,
        strict_validate=args.strict_validate,
        dry_run=True,
        log_path=log_path,
    )
    parse_script = PROJECT_ROOT / "scripts" / "parse_paper.py"
    extract_script = PROJECT_ROOT / "scripts" / "extract_metadata.py"
    validate_script = PROJECT_ROOT / "scripts" / "validate_metadata_json.py"
    verify_script = PROJECT_ROOT / "scripts" / "verify_publication_metadata.py"
    note_script = PROJECT_ROOT / "scripts" / "write_obsidian_note.py"

    step1_cmd = [
        sys.executable,
        str(parse_script),
        "--pdf",
        str(pdf_path),
        "--domain",
        args.domain,
    ]
    step2_cmd = [
        sys.executable,
        str(extract_script),
        "--md",
        str(parsed_dir / f"{pdf_path.stem}.md"),
        "--domain",
        args.domain,
    ]
    step3_cmd = [
        sys.executable,
        str(verify_script),
        "--json",
        str(json_dir / f"{pdf_path.stem}.json"),
    ]

    step4_cmd = [
        sys.executable,
        str(validate_script),
        "--json",
        str(json_dir / f"{pdf_path.stem}.json"),
    ]
    if args.strict_validate:
        step4_cmd.append("--strict")

    step5_cmd = [
        sys.executable,
        str(note_script),
        "--json",
        str(json_dir / f"{pdf_path.stem}.json"),
        "--vault",
        str(vault_path),
        "--domain",
        args.domain,
    ]
    if args.overwrite:
        step5_cmd.append("--overwrite")

    print("[DRY RUN] Configuration check passed.", flush=True)
    print(f"[DRY RUN] PDF: {pdf_path}", flush=True)
    print(f"[DRY RUN] Vault: {vault_path}", flush=True)
    print(f"[DRY RUN] Domain: {args.domain}", flush=True)
    print(f"[DRY RUN] Parsed Markdown directory ready: {parsed_dir}", flush=True)
    print(f"[DRY RUN] JSON output directory ready: {json_dir}", flush=True)
    print("Pipeline plan:", flush=True)
    print("Step 1: PDF -> Markdown", flush=True)
    print("Step 2: Markdown -> JSON", flush=True)
    print("Step 3: Verify publication metadata", flush=True)
    print("Step 4: Validate JSON", flush=True)
    print("Step 5: JSON -> Obsidian note", flush=True)
    print("[DRY RUN] No API call was made.", flush=True)
    print("[DRY RUN] No Obsidian file was written.", flush=True)

    logger.info("[DRY RUN] No API call was made.")
    logger.info("[DRY RUN] No Obsidian file was written.")
    logger.info("")
    log_command_result(
        logger,
        step_name="Step 1",
        command=step1_cmd,
        stdout="[DRY RUN] Step not executed.",
        stderr="",
        return_code=0,
        generated_label="Markdown path",
        generated_path=parsed_dir / f"{pdf_path.stem}.md",
    )
    log_command_result(
        logger,
        step_name="Step 2",
        command=step2_cmd,
        stdout="[DRY RUN] Step not executed.",
        stderr="",
        return_code=0,
        generated_label="JSON path",
        generated_path=json_dir / f"{pdf_path.stem}.json",
    )
    log_command_result(
        logger,
        step_name="Step 3",
        command=step3_cmd,
        stdout="[DRY RUN] Step not executed.",
        stderr="",
        return_code=0,
        generated_label="verified JSON path",
        generated_path=json_dir / f"{pdf_path.stem}.json",
    )
    log_command_result(
        logger,
        step_name="Step 4",
        command=step4_cmd,
        stdout="[DRY RUN] Step not executed.",
        stderr="",
        return_code=0,
        generated_label="validation target",
        generated_path=json_dir / f"{pdf_path.stem}.json",
    )
    log_command_result(
        logger,
        step_name="Step 5",
        command=step5_cmd,
        stdout="[DRY RUN] Step not executed.",
        stderr="",
        return_code=0,
        generated_label="output path",
        generated_path=None,
    )
    write_status(
        status="success",
        message="Dry run completed successfully.",
        pdf_path=pdf_path,
        vault_path=vault_path,
        domain=args.domain,
        current_step="dry_run",
        step_index=5,
        overwrite=args.overwrite,
        strict_validate=args.strict_validate,
        dry_run=True,
        log_path=log_path,
    )


def run_pipeline(args: argparse.Namespace, logger: logging.Logger, log_path: Path) -> None:
    """Run the four-stage single-paper pipeline."""
    pdf_path = Path(args.pdf).expanduser().resolve()
    vault_path = Path(args.vault).expanduser().resolve()

    check_required_files(pdf_path, vault_path)
    load_env()
    parsed_dir, json_dir = ensure_temp_dirs()

    parse_script = PROJECT_ROOT / "scripts" / "parse_paper.py"
    extract_script = PROJECT_ROOT / "scripts" / "extract_metadata.py"
    verify_script = PROJECT_ROOT / "scripts" / "verify_publication_metadata.py"
    validate_script = PROJECT_ROOT / "scripts" / "validate_metadata_json.py"
    note_script = PROJECT_ROOT / "scripts" / "write_obsidian_note.py"

    write_status(
        status="running",
        message="Running Step 1/5: PDF -> Markdown",
        pdf_path=pdf_path,
        vault_path=vault_path,
        domain=args.domain,
        current_step="parse_paper",
        step_index=1,
        overwrite=args.overwrite,
        strict_validate=args.strict_validate,
        dry_run=False,
        log_path=log_path,
    )
    print("[STEP 1/5] PDF -> Markdown", flush=True)
    before_md = snapshot_files(parsed_dir, ".md")
    expected_md_output = (parsed_dir / f"{pdf_path.stem}.md").resolve()
    step1_cmd = [
        sys.executable,
        str(parse_script),
        "--pdf",
        str(pdf_path),
        "--domain",
        args.domain,
    ]
    step1_completed = run_command(
        step1_cmd,
        "Step 1",
    )
    after_md = snapshot_files(parsed_dir, ".md")
    step1_output = find_expected_or_latest_file(
        before_md,
        after_md,
        expected_md_output,
    )
    log_command_result(
        logger,
        step_name="Step 1",
        command=step1_cmd,
        stdout=step1_completed.stdout,
        stderr=step1_completed.stderr,
        return_code=step1_completed.returncode,
        generated_label="Markdown path",
        generated_path=step1_output,
    )
    if step1_completed.returncode != 0:
        raise RuntimeError(f"Step 1 failed with exit code {step1_completed.returncode}.")
    if step1_output is None:
        raise FileNotFoundError("Step 1 did not produce a new or updated Markdown file.")
    print(f"[OK] Markdown generated: {step1_output}", flush=True)
    print(flush=True)

    write_status(
        status="running",
        message="Running Step 2/5: Markdown -> JSON",
        pdf_path=pdf_path,
        vault_path=vault_path,
        domain=args.domain,
        current_step="extract_metadata",
        step_index=2,
        overwrite=args.overwrite,
        strict_validate=args.strict_validate,
        dry_run=False,
        log_path=log_path,
        generated_path=step1_output,
    )
    print("[STEP 2/5] Markdown -> JSON", flush=True)
    before_json = snapshot_files(json_dir, ".json")
    step2_cmd = [
        sys.executable,
        str(extract_script),
        "--md",
        str(step1_output),
        "--domain",
        args.domain,
    ]
    step2_completed = run_command(
        step2_cmd,
        "Step 2",
    )
    after_json = snapshot_files(json_dir, ".json")
    step2_output = find_new_or_latest_file(before_json, after_json)
    log_command_result(
        logger,
        step_name="Step 2",
        command=step2_cmd,
        stdout=step2_completed.stdout,
        stderr=step2_completed.stderr,
        return_code=step2_completed.returncode,
        generated_label="JSON path",
        generated_path=step2_output,
    )
    if step2_completed.returncode != 0:
        raise RuntimeError(f"Step 2 failed with exit code {step2_completed.returncode}.")
    if step2_output is None:
        raise FileNotFoundError("Step 2 did not produce a new or updated JSON file.")
    print(f"[OK] JSON generated: {step2_output}", flush=True)
    print(flush=True)

    write_status(
        status="running",
        message="Running Step 3/5: Verify publication metadata",
        pdf_path=pdf_path,
        vault_path=vault_path,
        domain=args.domain,
        current_step="verify_publication_metadata",
        step_index=3,
        overwrite=args.overwrite,
        strict_validate=args.strict_validate,
        dry_run=False,
        log_path=log_path,
        generated_path=step2_output,
    )
    print("[STEP 3/5] Verify publication metadata", flush=True)
    step3_cmd = [
        sys.executable,
        str(verify_script),
        "--json",
        str(step2_output),
    ]

    step3_completed = run_command(step3_cmd, "Step 3")
    log_command_result(
        logger,
        step_name="Step 3",
        command=step3_cmd,
        stdout=step3_completed.stdout,
        stderr=step3_completed.stderr,
        return_code=step3_completed.returncode,
        generated_label="verified JSON path",
        generated_path=step2_output,
    )
    if step3_completed.returncode != 0:
        raise RuntimeError(f"Step 3 failed with exit code {step3_completed.returncode}.")
    print("[OK] Publication metadata verification finished.", flush=True)
    print(flush=True)

    write_status(
        status="running",
        message="Running Step 4/5: Validate JSON",
        pdf_path=pdf_path,
        vault_path=vault_path,
        domain=args.domain,
        current_step="validate_metadata_json",
        step_index=4,
        overwrite=args.overwrite,
        strict_validate=args.strict_validate,
        dry_run=False,
        log_path=log_path,
        generated_path=step2_output,
    )
    print("[STEP 4/5] Validate JSON", flush=True)
    step4_cmd = [
        sys.executable,
        str(validate_script),
        "--json",
        str(step2_output),
    ]
    if args.strict_validate:
        step4_cmd.append("--strict")

    step4_completed = run_command(step4_cmd, "Step 4")
    log_command_result(
        logger,
        step_name="Step 4",
        command=step4_cmd,
        stdout=step4_completed.stdout,
        stderr=step4_completed.stderr,
        return_code=step4_completed.returncode,
        generated_label="validation target",
        generated_path=step2_output,
    )
    if step4_completed.returncode != 0:
        print("[ERROR] JSON validation failed.", flush=True)
        raise RuntimeError("JSON validation failed.")
    print("[OK] JSON validation passed.", flush=True)
    print(flush=True)

    write_status(
        status="running",
        message="Running Step 5/5: JSON -> Obsidian note",
        pdf_path=pdf_path,
        vault_path=vault_path,
        domain=args.domain,
        current_step="write_obsidian_note",
        step_index=5,
        overwrite=args.overwrite,
        strict_validate=args.strict_validate,
        dry_run=False,
        log_path=log_path,
        generated_path=step2_output,
    )
    print("[STEP 5/5] JSON -> Obsidian note", flush=True)
    step5_cmd = [
        sys.executable,
        str(note_script),
        "--json",
        str(step2_output),
        "--vault",
        str(vault_path),
        "--domain",
        args.domain,
    ]
    if args.overwrite:
        step5_cmd.append("--overwrite")

    step5_completed = run_command(step5_cmd, "Step 5")
    log_command_result(
        logger,
        step_name="Step 5",
        command=step5_cmd,
        stdout=step5_completed.stdout,
        stderr=step5_completed.stderr,
        return_code=step5_completed.returncode,
        generated_label="output path",
        generated_path=None,
    )
    if step5_completed.returncode != 0:
        raise RuntimeError(f"Step 5 failed with exit code {step5_completed.returncode}.")
    print("[OK] Obsidian note generated.", flush=True)
    print(flush=True)
    print("[DONE] Pipeline completed successfully.", flush=True)
    write_status(
        status="success",
        message="Pipeline completed successfully.",
        pdf_path=pdf_path,
        vault_path=vault_path,
        domain=args.domain,
        current_step="completed",
        step_index=4,
        overwrite=args.overwrite,
        strict_validate=args.strict_validate,
        dry_run=False,
        log_path=log_path,
        generated_path=step2_output,
    )


def main() -> None:
    """Entry point."""
    logger, log_path = setup_logger()
    start_time = datetime.now()
    try:
        args = parse_args()
        pdf_path = Path(args.pdf).expanduser().resolve()
        vault_path = Path(args.vault).expanduser().resolve()
        log_header(
            logger,
            start_time=start_time,
            pdf_path=pdf_path,
            vault_path=vault_path,
            domain=args.domain,
            dry_run=args.dry_run,
            overwrite=args.overwrite,
            strict_validate=args.strict_validate,
        )
        print(f"[LOG] Pipeline log: {log_path}", flush=True)

        if args.dry_run:
            dry_run(args, logger, log_path)
            log_final_status(
                logger,
                final_status="SUCCESS",
                end_time=datetime.now(),
            )
            return

        run_pipeline(args, logger, log_path)
        log_final_status(
            logger,
            final_status="SUCCESS",
            end_time=datetime.now(),
        )
    except BaseException as exc:
        write_status(
            status="failed",
            message="Pipeline failed.",
            pdf_path=Path(args.pdf).expanduser().resolve() if "args" in locals() else None,
            vault_path=Path(args.vault).expanduser().resolve() if "args" in locals() else None,
            domain=args.domain if "args" in locals() else None,
            current_step=None,
            step_index=None,
            overwrite=args.overwrite if "args" in locals() else None,
            strict_validate=args.strict_validate if "args" in locals() else None,
            dry_run=args.dry_run if "args" in locals() else None,
            log_path=log_path,
            error=str(exc),
        )
        log_final_status(
            logger,
            final_status="FAILED",
            end_time=datetime.now(),
            error_message=str(exc),
        )
        if isinstance(exc, SystemExit):
            raise
        if str(exc) != "JSON validation failed.":
            print(f"[ERROR] {exc}", flush=True)
        if "args" in locals() and not args.dry_run:
            print("Pipeline stopped. No Obsidian note was written.", flush=True)
        raise SystemExit(1) from exc
    finally:
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)


if __name__ == "__main__":
    main()
