# Run by the Windows installer on the user's PC, after it has copied its files: builds the program's own Python
# environment inside the install folder. Needs internet: Python and the pinned packages (about 1 GB) are downloaded
# (uv, shipped with the installer, does the work). setup\install.json (written by build_installer.py) says which
# Python and how to check the result. A run log is kept in <App>\setup\install.log. Exit code 0 when the program
# imports. The same file serves FathomScan and DEPTH.
param(
    [Parameter(Mandatory = $true)][string]$App,
    [string]$PySpin = ""          # FathomScan: the Spinnaker Python wheel the user pointed to (optional)
)
$ErrorActionPreference = "Stop"
$setup = Join-Path $App "setup"
$log = Join-Path $setup "install.log"
$cfg = Get-Content -Raw (Join-Path $setup "install.json") | ConvertFrom-Json
$name = $cfg.name
$host.UI.RawUI.WindowTitle = "Installing $name (downloads about 1 GB; keep this window open)"
Start-Transcript -Path $log -Force | Out-Null

$uv = Join-Path $setup "uv.exe"
$envDir = Join-Path $App "env"
$python = Join-Path $envDir "python.exe"
$requirements = Join-Path $setup "requirements.txt"
# Python is downloaded under %TEMP% and copied into the install folder; the download and the package cache are
# removed at the end.
$download = Join-Path $env:TEMP "$($name.ToLower())-python"
$env:UV_PYTHON_INSTALL_DIR = $download
# (the cache's own paths are long: kept short under %TEMP%, so a deep install folder never passes Windows' 260-character limit)
$env:UV_CACHE_DIR = Join-Path $env:TEMP "$($name.ToLower())-uv-cache"
$env:UV_LINK_MODE = "copy"
$env:UV_PYTHON_PREFERENCE = "only-managed"
$env:UV_NO_CONFIG = "1"

function Step($text, [scriptblock]$block) {
    Write-Host ""
    Write-Host "== $text" -ForegroundColor Cyan
    & $block
    if ($LASTEXITCODE -ne 0) { throw "failed ($LASTEXITCODE): $text" }
}

try {
    Step "Python $($cfg.python)" { & $uv python install $cfg.python --no-bin }   # (--no-bin: nothing in the user's .local\bin)
    if (Test-Path $envDir) { Remove-Item -Recurse -Force $envDir }   # a reinstall starts clean
    # The environment is a whole Python, not a venv: a venv's python.exe on Windows is a stub that starts the real
    # interpreter as a second process, so the process ids the program records for its workers would name the stub.
    Step "$name's environment" {
        $base = Split-Path -Parent ((& $uv python find $cfg.python | Select-Object -Last 1).Trim())
        Copy-Item -Recurse $base $envDir
        Remove-Item -Force (Join-Path $envDir "Lib\EXTERNALLY-MANAGED") -ErrorAction SilentlyContinue
        Remove-Item -Recurse -Force $download
        & $python -m ensurepip --upgrade | Out-Host          # pip: the Updates button installs newer versions with it
    }
    Step "Packages (the long step)" {
        & $uv pip install --python $python -r $requirements --only-binary ":all:"
    }
    $wheels = @(Get-ChildItem (Join-Path $setup "*.whl") | ForEach-Object { $_.FullName })
    Step $name { & $uv pip install --python $python --no-deps @wheels }
    if ($PySpin) {
        # the camera's Python package, from Teledyne FLIR's download; its numpy kept at the pinned version. The
        # constraint file named from its own folder: uv splits --constraint's value at spaces (as it does
        # UV_CONSTRAINT), so "C:\Users\Jane Doe\...\requirements.txt" became "C:\Users\Jane" (17 Dec 2026)
        Step "PySpin (the camera's Python package)" {
            Push-Location $setup
            try { & $uv pip install --python $python $PySpin --constraint "requirements.txt" } finally { Pop-Location }
        }
    }
    # A current C++ runtime beside python.exe, where Windows looks before a package's own folders (a conda
    # environment has one there too): MS OpenMP (vcomp140.dll), which Windows has only with the Visual C++
    # redistributable, so that numba's parallel loops use OpenMP; without it numba falls back to a threading layer
    # that ends the process when two threads start parallel loops at once. PySide6 ships these files.
    Step "C++ runtime" {
        $runtime = Join-Path $envDir "Lib\site-packages\shiboken6"
        Get-ChildItem $runtime -Filter *.dll | Where-Object { $_.Name -match '^(msvcp140.*|concrt140|vcomp140)\.dll$' } |
            ForEach-Object { Copy-Item -Force $_.FullName $envDir }
        if (-not (Test-Path (Join-Path $envDir "msvcp140.dll"))) { throw "no msvcp140.dll in $runtime" }
        if (-not (Test-Path (Join-Path $envDir "vcomp140.dll"))) { throw "no vcomp140.dll in $runtime" }
        $global:LASTEXITCODE = 0
    }
    Step "Check" { & $python -c $cfg.check | Out-Host }      # (piped, so the transcript keeps it)
    Step "Parallel loops (thread-safe OpenMP)" {
        & $python -c "import numba, numpy as np; f = numba.njit(parallel=True)(lambda x: x + 1); f(np.zeros(4)); layer = numba.threading_layer(); print('numba threading layer:', layer); raise SystemExit(0 if layer in ('omp', 'tbb') else 'numba has no thread-safe threading layer: ' + layer)" | Out-Host
    }
    Write-Host ""
    Write-Host "$name is installed." -ForegroundColor Green
    $code = 0
} catch {
    Write-Host ""
    Write-Host "Installation failed: $_" -ForegroundColor Red
    Write-Host "The log is $log"
    $code = 1
} finally {
    if (Test-Path $env:UV_CACHE_DIR) { Remove-Item -Recurse -Force $env:UV_CACHE_DIR -ErrorAction SilentlyContinue }
    if (Test-Path $download) { Remove-Item -Recurse -Force $download -ErrorAction SilentlyContinue }
    Stop-Transcript | Out-Null
}
exit $code
