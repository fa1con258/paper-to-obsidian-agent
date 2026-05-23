# ResearchGraphAgent

ResearchGraphAgent is a local paper-processing pipeline for turning a single PDF into structured metadata and an Obsidian note.

## What It Does

The main pipeline runs five steps:

1. PDF -> Markdown
2. Markdown -> JSON
3. Verify publication metadata
4. Validate JSON
5. JSON -> Obsidian note

The primary entrypoint is `scripts/run_pipeline.py`.

## Project Structure

```text
.
|- prompts/                  Prompt and stopword files used by the pipeline
|- scripts/                  Pipeline scripts and helpers
|- logs/                     Runtime logs
|- temp/                     Intermediate outputs and status files
|- backups/                  Local backup data
|- requirements.txt          Python dependencies
|- .env                      Local API keys and machine-specific settings
|- .gitignore                Git ignore rules
```

## Requirements

- Python virtual environment in `.venv`
- Dependencies from `requirements.txt`
- A valid `.env` file with:
  - `LLAMA_CLOUD_API_KEY`
  - `OPENAI_API_KEY`
  - `OBSIDIAN_VAULT_PATH`

## Install

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Run the full pipeline:

```powershell
python scripts\run_pipeline.py --pdf "C:\path\to\paper.pdf" --vault "D:\read_learn\ResearchVault" --domain MedAI
```

Useful options:

- `--dry-run`: validate config and print the planned steps without executing them
- `--overwrite`: allow overwriting an existing Obsidian note
- `--strict-validate`: treat validation warnings as blocking

Windows batch wrapper:

```powershell
scripts\run_from_zotero.bat "C:\path\to\paper.pdf"
```

## Notes

- `.env`, `.venv/`, `logs/`, `temp/`, and `backups/` are excluded from Git.
- This repository is intended for local workflow management first; add a remote when you are ready to sync it elsewhere.
