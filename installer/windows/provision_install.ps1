# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$InstallRoot,

    [Parameter(Mandatory = $true)]
    [string]$PythonArchive,

    [Parameter(Mandatory = $true)]
    [string]$PipZipApp,

    [ValidateSet("All", "Runtime", "Bootstrap", "Requirements", "Verify")]
    [string]$Phase = "All",

    [ValidateSet("both", "mdao", "cae")]
    [string]$Workspaces = "both"
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

function Assert-PathWithinInstall {
    param([Parameter(Mandatory = $true)][string]$Candidate)

    $root = [System.IO.Path]::GetFullPath($InstallRoot).TrimEnd("\")
    $resolved = [System.IO.Path]::GetFullPath($Candidate)
    if (-not $resolved.StartsWith(
        "$root\",
        [System.StringComparison]::OrdinalIgnoreCase
    )) {
        throw "This path is outside the PyLCSS installation: $resolved"
    }
}

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)][string]$Executable,
        [Parameter(Mandatory = $true)][string[]]$Arguments
    )

    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Executable failed with exit code $LASTEXITCODE."
    }
}

function Write-InstallStatus {
    param(
        [Parameter(Mandatory = $true)][string]$Stage,
        [Parameter(Mandatory = $true)][string]$State,
        [Parameter(Mandatory = $true)][string]$Message
    )

    $status = [ordered]@{
        stage = $Stage
        state = $State
        message = $Message
        updated_at = (Get-Date).ToUniversalTime().ToString("o")
    }
    $status | ConvertTo-Json -Depth 2 |
        Set-Content -LiteralPath $statusPath -Encoding utf8
}

$root = [System.IO.Path]::GetFullPath($InstallRoot)
$runtimeRoot = Join-Path $root "runtime"
$pythonRoot = Join-Path $runtimeRoot "python"
$pythonExe = Join-Path $pythonRoot "python.exe"
$applicationRoot = Join-Path $root "app"
$selectedWorkspaces = if ($Workspaces -eq "both") { @("mdao", "cae") } else { @($Workspaces) }
$requirementsName = if ($Workspaces -eq "both") { "requirements.txt" } else { "requirements-$Workspaces.txt" }
$lockName = if ($Workspaces -eq "both") { "requirements-windows-py312.lock" } else { "requirements-$Workspaces-windows-py312.lock" }
$requirements = Join-Path $applicationRoot $requirementsName
$requirementsLock = Join-Path $applicationRoot $lockName
$bootstrapLock = Join-Path $InstallRoot "installer\bootstrap-requirements.lock"
$licenseExporter = Join-Path $applicationRoot "scripts\export_third_party_licenses.py"
$pythonLicenseRoot = Join-Path $applicationRoot "THIRD_PARTY_LICENSES\python-packages"
$logRoot = Join-Path $root "install\logs"
$receiptPath = Join-Path $root "install\installation.json"
$statusPath = Join-Path $root "install\status.json"

Assert-PathWithinInstall -Candidate $runtimeRoot
Assert-PathWithinInstall -Candidate $pythonRoot
Assert-PathWithinInstall -Candidate $pythonLicenseRoot
Assert-PathWithinInstall -Candidate $logRoot
Assert-PathWithinInstall -Candidate $receiptPath
Assert-PathWithinInstall -Candidate $statusPath

New-Item -ItemType Directory -Path $runtimeRoot -Force | Out-Null
New-Item -ItemType Directory -Path $logRoot -Force | Out-Null
$logPath = Join-Path $logRoot (
    "provision-$($Phase.ToLowerInvariant())-" +
    "$((Get-Date).ToString('yyyyMMdd-HHmmss-fff')).log"
)

Start-Transcript -Path $logPath -Force | Out-Null
try {
    if ($Phase -in @("All", "Runtime")) {
        Write-InstallStatus `
            -Stage "runtime" `
            -State "running" `
            -Message "Setting up Python."

        if (-not (Test-Path -LiteralPath $PythonArchive -PathType Leaf)) {
            throw "Bundled Python archive is missing: $PythonArchive"
        }
        $archiveName = [System.IO.Path]::GetFileName($PythonArchive)
        if ($archiveName -notmatch '^python-(\d+\.\d+\.\d+)-embed-amd64\.zip$') {
            throw "Could not determine the bundled Python version from $archiveName"
        }
        $desiredPythonVersion = $Matches[1]
        $installedPythonVersion = ""
        if (Test-Path -LiteralPath $pythonExe -PathType Leaf) {
            try {
                $installedPythonVersion = (
                    & $pythonExe --version 2>&1 | Out-String
                ).Trim() -replace '^Python\s+', ''
            }
            catch {
                $installedPythonVersion = ""
            }
        }
        if ($installedPythonVersion -ne $desiredPythonVersion) {
            if (Test-Path -LiteralPath $pythonRoot) {
                Assert-PathWithinInstall -Candidate $pythonRoot
                Remove-Item -LiteralPath $pythonRoot -Recurse -Force
            }
            New-Item -ItemType Directory -Path $pythonRoot -Force | Out-Null
            Expand-Archive `
                -LiteralPath $PythonArchive `
                -DestinationPath $pythonRoot `
                -Force
        }

        $pthFile = Get-ChildItem -LiteralPath $pythonRoot -Filter "python*._pth" |
            Select-Object -First 1
        if ($null -eq $pthFile) {
            throw "The path configuration (._pth) of the bundled Python was not found."
        }
        # CPython's embeddable runtime ignores PYTHONPATH while a ._pth file is
        # active. The application directory must therefore be listed here. Keep
        # it relative to python.exe: an absolute path contains the Windows user
        # name, and ASCII cannot hold names with letters such as an umlaut. Do
        # not write UTF-8 instead, because Windows PowerShell 5.1 adds a byte
        # order mark that breaks the first entry.
        $applicationEntry = "..\..\app"
        $pthLines = @(
            Get-Content -LiteralPath $pthFile.FullName |
                # Drop the absolute entry that PyLCSS 3.0.0 wrote.
                Where-Object { $_ -notmatch '^[A-Za-z]:\\' } |
                ForEach-Object {
                    if ($_ -eq "#import site") { "import site" } else { $_ }
                }
        )
        foreach ($entry in @("Lib\site-packages", $applicationEntry)) {
            if ($pthLines -notcontains $entry) {
                $pthLines += $entry
            }
        }
        Set-Content `
            -LiteralPath $pthFile.FullName `
            -Value $pthLines `
            -Encoding ascii

        Write-InstallStatus `
            -Stage "runtime" `
            -State "complete" `
            -Message "Python is ready."
    }

    if (-not (Test-Path -LiteralPath $requirements -PathType Leaf)) {
        throw "requirements.txt is missing from the installed application."
    }
    if (-not (Test-Path -LiteralPath $requirementsLock -PathType Leaf)) {
        throw "The list of package versions and hashes is missing: $requirementsLock"
    }
    if (-not (Test-Path -LiteralPath $bootstrapLock -PathType Leaf)) {
        throw "The list of installer package versions and hashes is missing: $bootstrapLock"
    }
    if (-not (Test-Path -LiteralPath $PipZipApp -PathType Leaf)) {
        throw "The bundled pip is missing: $PipZipApp"
    }

    $env:PIP_DISABLE_PIP_VERSION_CHECK = "1"
    $env:PIP_NO_INPUT = "1"
    $env:PIP_DEFAULT_TIMEOUT = "120"
    $env:PIP_RETRIES = "5"
    $env:PYTHONNOUSERSITE = "1"
    $env:PYTHONPATH = $applicationRoot

    if ($Phase -in @("All", "Bootstrap")) {
        Write-InstallStatus `
            -Stage "bootstrap" `
            -State "running" `
            -Message "Installing pip."
        Invoke-Checked -Executable $pythonExe -Arguments @(
            $PipZipApp,
            "install",
            "--no-warn-script-location",
            "--upgrade",
            "--only-binary=:all:",
            "--require-hashes",
            "--requirement",
            $bootstrapLock
        )
        Write-InstallStatus `
            -Stage "bootstrap" `
            -State "complete" `
            -Message "pip is ready."
    }

    if ($Phase -in @("All", "Requirements")) {
        Write-InstallStatus `
            -Stage "requirements" `
            -State "running" `
            -Message "Installing the Python packages. This is a large download."
        Invoke-Checked -Executable $pythonExe -Arguments @(
            "-m",
            "pip",
            "install",
            "--no-warn-script-location",
            "--only-binary=:all:",
            "--require-hashes",
            "--requirement",
            $requirementsLock
        )
        if (-not (Test-Path -LiteralPath $licenseExporter -PathType Leaf)) {
            throw "The script that collects the package licenses is missing: $licenseExporter"
        }
        Invoke-Checked -Executable $pythonExe -Arguments @(
            $licenseExporter,
            "--output",
            $pythonLicenseRoot
        )
        Write-InstallStatus `
            -Stage "requirements" `
            -State "complete" `
            -Message "The Python packages and their license texts are installed."
    }

    if ($Phase -in @("All", "Verify")) {
        Write-InstallStatus `
            -Stage "verify" `
            -State "running" `
            -Message "Checking the installation."
        $updater = Join-Path $applicationRoot "pylcss\updater.py"
        Invoke-Checked -Executable $pythonExe `
            -Arguments (@("-X", "utf8", $updater, "test") + $selectedWorkspaces)

        if ($selectedWorkspaces -contains "cae") {
            # The topology solver is compiled on its first run. PyLCSS works without this step,
            # but the first optimization would then take 16 seconds longer.
            $example = Join-Path $applicationRoot `
                "data\cad_environment\topology_optimization\00_quick_cantilever.study"
            & $pythonExe -m pylcss.cae.cli run $example | Out-Null
        }

        $projectFile = Join-Path $applicationRoot "pyproject.toml"
        $versionLine = Select-String -LiteralPath $projectFile `
            -Pattern '^version\s*=\s*"([^"]+)"' | Select-Object -First 1
        if ($null -eq $versionLine) {
            throw "The PyLCSS version was not found in $projectFile"
        }

        $receipt = [ordered]@{
            product = "PyLCSS"
            workspaces = @($selectedWorkspaces)
            version = $versionLine.Matches[0].Groups[1].Value
            installed_at = (Get-Date).ToUniversalTime().ToString("o")
            python = (& $pythonExe --version 2>&1 | Out-String).Trim()
            runtime = $pythonRoot
            requirements = $requirements
            requirements_lock = $requirementsLock
        }
        New-Item -ItemType Directory -Path (Split-Path $receiptPath) -Force |
            Out-Null
        $receipt | ConvertTo-Json -Depth 3 |
            Set-Content -LiteralPath $receiptPath -Encoding utf8
        Write-InstallStatus `
            -Stage "verify" `
            -State "complete" `
            -Message "The installation is complete."
    }
}
catch {
    Write-InstallStatus `
        -Stage ($Phase.ToLowerInvariant()) `
        -State "failed" `
        -Message $_.Exception.Message
    throw
}
finally {
    Stop-Transcript | Out-Null
}
