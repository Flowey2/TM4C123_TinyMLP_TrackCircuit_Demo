# ============================================================
#  TM4C123 Tiny MLP - release asset bootstrap
# ------------------------------------------------------------
#  This script restores the large / optional folders that are
#  intentionally not committed to the public Git repository:
#
#    03_Python_Runtime   Python embeddable + pyserial + ML deps
#    08_VSCodium         portable VSCodium (optional)
#    07_Test_Evidence    optional archive (normally keep in Git)
#
#  Before using it, publish these files as Release assets and
#  replace ReleaseBase below with your real release URL:
#
#    https://github.com/<user>/<repo>/releases/download/v1.0
#
#  Asset zip layout MUST contain the top-level folder, e.g.
#    03_Python_Runtime.zip  -> 03_Python_Runtime\python.exe ...
#    08_VSCodium.zip        -> 08_VSCodium\VSCodium.exe ...
#
#  The script does NOT download TivaWare, IAR, or vendor PDFs.
#  Those have their own license / login requirements; see the
#  printed links and PUBLISHING.md.
# ============================================================

[CmdletBinding()]
param(
    [switch]$Force,
    [switch]$SkipExtensions,
    [switch]$SkipRuntime,
    [switch]$SkipVSCodium,
    [switch]$Yes,
    [string]$ReleaseBase = "https://github.com/<your-account>/<your-repo>/releases/download/v1.0"
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$TempDir = Join-Path $env:TEMP "TM4C123_TinyMLP_Setup"

# Required = true means the script should stop if the asset is missing.
$Assets = @(
    @{ Name = "03_Python_Runtime.zip"; Dest = "03_Python_Runtime"; Required = $true  },
    @{ Name = "08_VSCodium.zip";       Dest = "08_VSCodium";       Required = $false },
    @{ Name = "07_Test_Evidence.zip";  Dest = "07_Test_Evidence";  Required = $false }
)

function Write-Step([string]$Text) {
    Write-Host ""
    Write-Host "== $Text ==" -ForegroundColor Cyan
}

function Confirm-Continue {
    Write-Host ""
    Write-Host "This script downloads third-party software from the Internet." -ForegroundColor Yellow
    Write-Host "Python, VSCodium and extensions have their own licenses." -ForegroundColor Yellow
    Write-Host "By continuing you agree to the upstream licenses." -ForegroundColor Yellow
    Write-Host "The project itself is MIT; see LICENSE and THIRD_PARTY_NOTICES.md."
    Write-Host ""
    $answer = Read-Host "Continue? [y/N]"
    return ($answer -match '^(y|yes)$')
}

function Backup-Existing([string]$Path) {
    if (-not (Test-Path $Path)) { return }
    if (-not $Force) {
        throw "Destination already exists: $Path`nUse -Force to replace it (a .bak folder will be created)."
    }
    $bak = "$Path.bak_" + (Get-Date -Format "yyyyMMdd_HHmmss")
    Write-Host "Backup: $Path -> $bak"
    Rename-Item -Path $Path -NewName (Split-Path $bak -Leaf)
}

function Get-Asset([string]$Name, [string]$Dest) {
    $destPath = Join-Path $Root $Dest
    if ((Test-Path $destPath) -and -not $Force) {
        Write-Host "[skip] $Dest already exists. Use -Force to replace." -ForegroundColor DarkGray
        return
    }

    $url = "$ReleaseBase/$Name"
    $zip = Join-Path $TempDir $Name
    Write-Host "Downloading $url"
    Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing
    Write-Host ("Downloaded {0:N1} MB" -f ((Get-Item $zip).Length / 1MB))

    Backup-Existing $destPath
    Write-Host "Extracting $Name -> $Root"
    Expand-Archive -Path $zip -DestinationPath $Root -Force
    Write-Host "[ok] $Dest"
}

function Install-VSCodiumExtensions {
    $codium = Join-Path $Root "08_VSCodium\bin\codium.cmd"
    if (-not (Test-Path $codium)) {
        Write-Host "[skip] VSCodium CLI not found: $codium" -ForegroundColor DarkGray
        return
    }

    $extensions = @(
        "ms-ceintl.vscode-language-pack-zh-hans",
        "ms-python.python",
        "ms-python.debugpy",
        "ms-python.vscode-python-envs"
    )

    foreach ($ext in $extensions) {
        Write-Host "Installing VSCodium extension: $ext"
        try {
            & $codium --install-extension $ext --force
        } catch {
            Write-Warning "Extension failed: $ext ($($_.Exception.Message))"
        }
    }
    Write-Host "Pylance is not on Open VSX; Python basic editing/run still works." -ForegroundColor Yellow
}

Write-Host "TM4C123 Tiny MLP - release bootstrap"
Write-Host "Project root: $Root"

if ($ReleaseBase -match '<') {
    Write-Host ""
    Write-Host "No ReleaseBase configured." -ForegroundColor Yellow
    Write-Host "Example: https://github.com/<user>/<repo>/releases/download/v1.0"
    $inputUrl = Read-Host "Paste release base URL (empty = cancel)"
    if ([string]::IsNullOrWhiteSpace($inputUrl)) { exit 1 }
    $ReleaseBase = $inputUrl.Trim().TrimEnd('/')
}

if (-not $Yes -and -not (Confirm-Continue)) {
    Write-Host "Cancelled."
    exit 0
}

New-Item -ItemType Directory -Force $TempDir | Out-Null

foreach ($a in $Assets) {
    if ($SkipRuntime -and $a.Dest -eq "03_Python_Runtime") {
        Write-Host "[skip] runtime skipped by -SkipRuntime" -ForegroundColor DarkGray
        continue
    }
    if ($SkipVSCodium -and $a.Dest -eq "08_VSCodium") {
        Write-Host "[skip] VSCodium skipped by -SkipVSCodium" -ForegroundColor DarkGray
        continue
    }
    try {
        Get-Asset $a.Name $a.Dest
    } catch {
        if ($a.Required) { throw }
        Write-Warning "$($a.Name) not restored: $($_.Exception.Message)"
    }
}

$runtime = Join-Path $Root "03_Python_Runtime\python.exe"
if (Test-Path $runtime) {
    Write-Step "Python runtime"
    & $runtime --version
} else {
    Write-Warning "03_Python_Runtime\python.exe not found."
}

$vscodium = Join-Path $Root "08_VSCodium\VSCodium.exe"
if (Test-Path $vscodium) {
    Write-Step "VSCodium"
    if (-not $SkipExtensions) {
        Install-VSCodiumExtensions
    }
} else {
    Write-Host "[info] 08_VSCodium not restored; use your own VS Code if you prefer." -ForegroundColor DarkGray
}

Write-Step "Manual dependencies"
Write-Host "TivaWare (required to build firmware):"
Write-Host "  https://www.ti.com/tool/SW-TM4C"
Write-Host "IAR EWARM (required to build firmware; license required):"
Write-Host "  https://www.iar.com/"
Write-Host "Vendor board PDFs / lab guide: obtain from the board vendor or course provider."

Write-Step "Done"
Write-Host "Run the dashboard:"
Write-Host "  03_Python_Runtime\python.exe 02_Python_Monitor\run_dashboard.py"
Write-Host "or:"
Write-Host "  03_Python_Runtime\python.exe run_all.py --dashboard-only"