<#
.SYNOPSIS
  Runs the whole TEP fault detection project in one go on Windows.

.DESCRIPTION
  1. creates a virtual environment (.venv) and installs requirements.txt
  2. runs the tests
  3. downloads the data from Harvard Dataverse (or a Kaggle mirror) if data\raw is empty
  4. runs main.py (EDA, Tasks A, B, C, delay, importance)
  5. builds the Word report and the proposal

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File .\run_all.ps1
  powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -Demo
  powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -NTrainRuns 20 -NTestRuns 5 -Authors "Ali, Sara, Hamza"
#>
[CmdletBinding()]
param(
    [switch]$Demo,                 # synthetic data, only checks that everything runs (NOT TEP results)
    [switch]$SkipDownload,         # do not try to download, use what is in data\raw
    [switch]$SkipTests,
    [switch]$Svm,                  # also train the linear SVM (slower)
    [int]$NTrainRuns = 40,         # runs per fault kept from the training files (0 = all, needs lots of RAM)
    [int]$NTestRuns = 10,          # runs per fault kept from the testing files
    [string]$KaggleSlug = "",      # optional: owner/dataset-name of a Kaggle mirror you have checked
    [string]$Authors = "Group members: add names and roll numbers here",
    [string]$Members = "add names and roll numbers",
    [string]$Section = "add section"
)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

function Write-Step([string]$Text) {
    Write-Host ""
    Write-Host "=== $Text ===" -ForegroundColor Cyan
}

function Invoke-Checked([string]$Exe, [string[]]$ArgList) {
    & $Exe @ArgList
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed (exit code $LASTEXITCODE): $Exe $($ArgList -join ' ')"
    }
}

$watch = [System.Diagnostics.Stopwatch]::StartNew()

# ---------------------------------------------------------------- 1. Python and venv
Write-Step "1/5 Python environment"
$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    if (Get-Command python -ErrorAction SilentlyContinue) {
        Invoke-Checked "python" @("-m", "venv", ".venv")
    }
    elseif (Get-Command py -ErrorAction SilentlyContinue) {
        Invoke-Checked "py" @("-3", "-m", "venv", ".venv")
    }
    else {
        throw "Python 3.10 or newer was not found. Install it from python.org (tick 'Add Python to PATH') and run this script again."
    }
}
Invoke-Checked $venvPy @("-m", "pip", "install", "--quiet", "--upgrade", "pip")
Invoke-Checked $venvPy @("-m", "pip", "install", "--quiet", "-r", "requirements.txt")
Write-Host "environment ready"

# ---------------------------------------------------------------- 2. tests
if ($SkipTests) {
    Write-Step "2/5 Tests (skipped)"
}
else {
    Write-Step "2/5 Tests"
    Invoke-Checked $venvPy @("-m", "pytest", "-q")
}

# ---------------------------------------------------------------- 3. data
Write-Step "3/5 Data"
if ($Demo) {
    Write-Host "Demo mode: using small synthetic data. Results are NOT Tennessee Eastman results." -ForegroundColor Yellow
}
else {
    New-Item -ItemType Directory -Force -Path "data\raw" | Out-Null
    $have = @(Get-ChildItem -Path "data\raw" -Recurse -File -ErrorAction SilentlyContinue |
              Where-Object { $_.BaseName -like "TEP_*" -and $_.Extension -in @(".RData", ".rdata", ".rda", ".csv") })
    if ($have.Count -ge 4) {
        Write-Host "found $($have.Count) TEP files in data\raw, no download needed"
    }
    elseif ($SkipDownload) {
        throw "data\raw does not contain the four TEP files and -SkipDownload was given. Put the files there (see README.md) and run again."
    }
    else {
        if ($KaggleSlug -ne "") {
            Write-Host "downloading from Kaggle: $KaggleSlug (needs a Kaggle API token)"
            Invoke-Checked $venvPy @("-m", "pip", "install", "--quiet", "kagglehub")
            Invoke-Checked $venvPy @("-c", "from src.download import download_kaggle; download_kaggle('$KaggleSlug')")
        }
        else {
            Write-Host "downloading from Harvard Dataverse (several GB, this can take a while)"
            Invoke-Checked $venvPy @("-c", "from src.download import download_dataverse; download_dataverse()")
        }
    }
}

# ---------------------------------------------------------------- 4. pipeline
Write-Step "4/5 Pipeline (main.py)"
$mainArgs = @("main.py")
if ($Demo) { $mainArgs += "--demo" }
else { $mainArgs += @("--n-train-runs", "$NTrainRuns", "--n-test-runs", "$NTestRuns") }
if ($Svm) { $mainArgs += "--svm" }
Invoke-Checked $venvPy $mainArgs

# ---------------------------------------------------------------- 5. documents
Write-Step "5/5 Report and proposal"
$resultsDir = if ($Demo) { "results_demo" } else { "results" }
Invoke-Checked $venvPy @("report\build_report.py", "--results-dir", $resultsDir, "--authors", $Authors)
Invoke-Checked $venvPy @("docs\make_proposal.py", "--members", $Members, "--section", $Section)

# ---------------------------------------------------------------- done
$watch.Stop()
Write-Host ""
Write-Host "Finished in $([math]::Round($watch.Elapsed.TotalMinutes, 1)) minutes." -ForegroundColor Green
Write-Host "  tables and figures : $resultsDir\ (figures in $resultsDir\figures)"
if ($Demo) {
    Write-Host "  report             : docs\Technical_Report_DEMO_SYNTHETIC.docx (synthetic data, do not submit)"
}
else {
    Write-Host "  report             : docs\Technical_Report.docx"
}
Write-Host "  proposal           : docs\Proposal.docx"
