$ErrorActionPreference = "Stop"

$env:PHASE2_DEPLOYMENT_PROFILE = "single-worker"
$env:PHASE2_SINGLE_WORKER = "true"
$env:WEB_CONCURRENCY = "1"
$env:UVICORN_WORKERS = "1"
$env:PHASE2_WORKERS = "1"

Write-Host "Starting supported Phase 2 operational API with one worker..."
& ".\.venv\Scripts\uvicorn.exe" backend.app.main:app --host 127.0.0.1 --port 8000 --workers 1
$uvicornExitCode = $LASTEXITCODE
if ($uvicornExitCode -ne 0) {
    exit $uvicornExitCode
}
