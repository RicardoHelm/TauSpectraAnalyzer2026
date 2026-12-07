# Rebuilds dist\TauSpectraAnalyzer\ (standalone, no Python needed on the target PC).
# Run from this folder:  powershell -ExecutionPolicy Bypass -File build_exe.ps1
$ErrorActionPreference = "Stop"
$running = Get-Process TauSpectraAnalyzer -ErrorAction SilentlyContinue |
    Where-Object { $_.Path -like (Join-Path $PSScriptRoot "dist\*") }
if ($running) { throw "Close TauSpectraAnalyzer.exe (running from dist\) before rebuilding." }
# Python used to create the build venv: Anaconda in the user profile, else python from PATH
$base = Join-Path $env:USERPROFILE "anaconda3"
$basePy = if (Test-Path "$base\python.exe") { "$base\python.exe" } else { (Get-Command python -ErrorAction Stop).Source }
$base = Split-Path $basePy
$venv = Join-Path $PSScriptRoot ".buildenv"

if (-not (Test-Path "$venv\Scripts\python.exe")) {
    & $basePy -m venv $venv
    & "$venv\Scripts\python.exe" -m pip install --upgrade pip
    & "$venv\Scripts\python.exe" -m pip install numpy scipy matplotlib PyQt5 pyinstaller
}

# Anaconda keeps DLLs such as ffi.dll in Library\bin; PyInstaller must see them.
$env:PATH = "$base\Library\bin;$env:PATH"

$readme = Join-Path $PSScriptRoot "dist\TauSpectraAnalyzer\README.txt"
$keep = if (Test-Path $readme) { Get-Content $readme -Raw } else { $null }

& "$venv\Scripts\python.exe" -m PyInstaller --noconfirm --windowed --name TauSpectraAnalyzer `
    --distpath (Join-Path $PSScriptRoot "dist") --workpath (Join-Path $PSScriptRoot ".build") `
    --specpath (Join-Path $PSScriptRoot ".build") --exclude-module tkinter `
    --paths (Join-Path $PSScriptRoot "src") `
    --icon (Join-Path $PSScriptRoot "src\icons\tauSA2026.ico") `
    --add-data "$(Join-Path $PSScriptRoot 'src\icons\tauSA2026.ico');icons" `
    (Join-Path $PSScriptRoot "src\tau_analyzer.py")
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }

if ($keep) { Set-Content -Path $readme -Value $keep -Encoding utf8 }
Compress-Archive -Path (Join-Path $PSScriptRoot "dist\TauSpectraAnalyzer") `
    -DestinationPath (Join-Path $PSScriptRoot "dist\TauSpectraAnalyzer.zip") -Force
Write-Host "Done: dist\TauSpectraAnalyzer\TauSpectraAnalyzer.exe and dist\TauSpectraAnalyzer.zip"
