# ============================================================
#  TM4C123 Tiny MLP - pip bootstrap
# ------------------------------------------------------------
#  Two modes:
#    -Mode Dashboard   Python + pyserial only (~20-30 MB)
#    -Mode Torch       add PyTorch CPU backend only (~400 MB)
#    -Mode ML          full ML stack (numpy/pandas/scipy/
#                      scikit-learn/matplotlib/torch) (~1 GB)
#
#  If 03_Python_Runtime\python.exe is missing, this script
#  downloads the official Python 3.14.10 embeddable zip,
#  extracts it, enables site-packages in python314._pth,
#  downloads get-pip.py, bootstraps pip, and installs the
#  selected requirements.
#
#  It does NOT redistribute Python or the packages; each user
#  downloads them from python.org / PyPI and accepts the
#  upstream licenses.
# ============================================================

[CmdletBinding()]
param(
    [ValidateSet("Dashboard", "Torch", "ML")]
    [string]$Mode = "Dashboard",
    [switch]$Force,
    [switch]$Yes
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

# Keep the portable runtime self-contained; do not import a user-site torch/numpy.
$env:PYTHONNOUSERSITE = "1"
$Runtime = Join-Path $Root "03_Python_Runtime"
$PythonExe = Join-Path $Runtime "python.exe"
$TempDir = Join-Path $env:TEMP "TM4C123_PipSetup"
$PythonZipUrl = "https://www.python.org/ftp/python/3.14.10/python-3.14.10-embed-amd64.zip"
$GetPipUrl = "https://bootstrap.pypa.io/get-pip.py"

function Write-Step([string]$Text) {
    Write-Host ""
    Write-Host "== $Text ==" -ForegroundColor Cyan
}

function Confirm-Continue {
    Write-Host ""
    Write-Host "This script downloads Python/PyPI packages from the Internet." -ForegroundColor Yellow
    Write-Host "Python, pip and each package have their own licenses." -ForegroundColor Yellow
    Write-Host "By continuing you agree to the upstream licenses." -ForegroundColor Yellow
    Write-Host ""
    if ($Yes) { return $true }
    $answer = Read-Host "Continue? [y/N]"
    return ($answer -match '^(y|yes)$')
}

function Ensure-EmbeddedPython {
    if (Test-Path $PythonExe) {
        Write-Host "[ok] Python already exists: $PythonExe"
        return
    }

    if (-not (Test-Path $Runtime)) {
        New-Item -ItemType Directory -Force $Runtime | Out-Null
    } elseif ((Get-ChildItem $Runtime -Force | Measure-Object).Count -gt 0 -and -not $Force) {
        throw "Runtime directory exists but python.exe is missing: $Runtime`nUse -Force to replace it."
    } elseif ($Force) {
        $bak = "$Runtime.bak_" + (Get-Date -Format "yyyyMMdd_HHmmss")
        Rename-Item $Runtime $bak
        New-Item -ItemType Directory -Force $Runtime | Out-Null
    }

    New-Item -ItemType Directory -Force $TempDir | Out-Null
    $zip = Join-Path $TempDir "python-3.14.10-embed-amd64.zip"
    Write-Host "Downloading official Python embeddable..."
    Invoke-WebRequest -Uri $PythonZipUrl -OutFile $zip -UseBasicParsing
    Write-Host ("Downloaded {0:N1} MB" -f ((Get-Item $zip).Length / 1MB))
    Expand-Archive -Path $zip -DestinationPath $Runtime -Force

    # Enable site-packages in the embeddable distribution.
    $pth = Join-Path $Runtime "python314._pth"
    $desired = @(
        "python314.zip",
        ".",
        "Lib\site-packages",
        "import site"
    ) -join "`r`n"
    Set-Content -Path $pth -Value $desired -Encoding ASCII
    New-Item -ItemType Directory -Force (Join-Path $Runtime "Lib\site-packages") | Out-Null
    Write-Host "[ok] extracted Python and enabled site-packages"
}

function Ensure-Pip {
    Write-Host "Checking pip..."
    $old = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $PythonExe -m pip --version 2>$null | Out-Null
    $hasPip = ($LASTEXITCODE -eq 0)
    $ErrorActionPreference = $old
    if ($hasPip) {
        Write-Host "[ok] pip is available"
        return
    }

    New-Item -ItemType Directory -Force $TempDir | Out-Null
    $getPip = Join-Path $TempDir "get-pip.py"
    Write-Host "Downloading get-pip.py..."
    Invoke-WebRequest -Uri $GetPipUrl -OutFile $getPip -UseBasicParsing
    & $PythonExe $getPip --no-warn-script-location
    if ($LASTEXITCODE -ne 0) { throw "get-pip.py failed." }
    Write-Host "[ok] pip installed"
}

function Install-Requirements {
    $req = if ($Mode -eq "Dashboard") {
        Join-Path $Root "requirements-dashboard.txt"
    } elseif ($Mode -eq "Torch") {
        Join-Path $Root "requirements-torch.txt"
    } else {
        Join-Path $Root "requirements.txt"
    }
    if (-not (Test-Path $req)) { throw "Requirements file not found: $req" }

    Write-Step "Installing $Mode requirements"
    Write-Host "Using: $req"
    Push-Location $Root
    try {
        & $PythonExe -m pip install --upgrade pip --no-cache-dir
        & $PythonExe -m pip install -r $req --only-binary=:all: --no-cache-dir
        if ($LASTEXITCODE -ne 0) { throw "pip install failed." }
    } finally {
        Pop-Location
    }
}

Write-Host "TM4C123 Tiny MLP - pip bootstrap"
Write-Host "Project root: $Root"
Write-Host "Mode: $Mode"

if (-not (Confirm-Continue)) {
    Write-Host "Cancelled."
    exit 0
}

if ($Mode -eq "Torch" -or $Mode -eq "ML") {
    $free = (Get-PSDrive C).Free / 1GB
    if ($free -lt 2) {
        Write-Warning ("Only {0:N1} GB free on C:. PyTorch needs several hundred MB plus workspace." -f $free)
    }
}

New-Item -ItemType Directory -Force $TempDir | Out-Null

Ensure-EmbeddedPython
Ensure-Pip
Install-Requirements

Write-Step "Verify"
& $PythonExe --version
if ($Mode -eq "Dashboard") {
    & $PythonExe -c "import serial; print('pyserial', serial.__version__)"
} elseif ($Mode -eq "Torch") {
    & $PythonExe -c "import torch,serial; print('torch',torch.__version__); print('pyserial',serial.__version__)"
} else {
    & $PythonExe -c "import numpy,pandas,sklearn,scipy,matplotlib,torch,serial; print('numpy',numpy.__version__); print('pandas',pandas.__version__); print('sklearn',sklearn.__version__); print('torch',torch.__version__); print('pyserial',serial.__version__)"
}

Write-Step "Done"
Write-Host "Dashboard:"
Write-Host "  03_Python_Runtime\python.exe 02_Python_Monitor\run_dashboard.py"
Write-Host "Full ML pipeline:"
Write-Host "  03_Python_Runtime\python.exe run_all.py --no-dashboard"