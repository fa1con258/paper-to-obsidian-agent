@echo off
setlocal

if "%~1"=="" (
    echo [ERROR] Missing PDF path.
    exit /b 1
)

set "PDF_PATH=%~1"
set "OVERWRITE_ARG="

if /I "%~2"=="--overwrite" (
    set "OVERWRITE_ARG=--overwrite"
) else if not "%~2"=="" (
    echo [ERROR] Unsupported argument: %~2
    exit /b 1
)

cd /d "D:\read_learn\ResearchGraphAgent"
call ".venv\Scripts\activate.bat"

python scripts\run_pipeline.py --pdf "%PDF_PATH%" --vault "D:\read_learn\ResearchVault" --domain MedAI %OVERWRITE_ARG%
if errorlevel 1 (
    echo [ERROR] Pipeline failed.
    exit /b 1
)

echo [OK] Pipeline completed.
exit /b 0
