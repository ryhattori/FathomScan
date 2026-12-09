@echo off
REM Launch FathomScan in its isolated Python 3.10 environment.
REM The environment is looked for under the usual conda folders of this user
REM and of the PC. Two names are tried: fathomscan, and zaberscope, the name
REM the environment had before the program was renamed.
set "PYEXE="
for %%R in ("%USERPROFILE%\miniconda3" "%USERPROFILE%\anaconda3" "%USERPROFILE%\miniforge3" "%LOCALAPPDATA%\miniconda3" "%ProgramData%\miniconda3") do (
  for %%E in (fathomscan zaberscope) do (
    if not defined PYEXE if exist "%%~R\envs\%%E\python.exe" set "PYEXE=%%~R\envs\%%E\python.exe"
  )
)
if not defined PYEXE (
  echo Could not find the FathomScan environment.
  echo Looked for envs\fathomscan under miniconda3, anaconda3 and miniforge3.
  echo Create it from this folder with:
  echo   conda create -n fathomscan --override-channels -c conda-forge python=3.10 pip
  echo   conda activate fathomscan
  echo   pip install -e .
  echo or, with the environment active, start FathomScan with:  python -m fathomscan
  pause
  exit /b 1
)
cd /d "%~dp0"
"%PYEXE%" -m fathomscan
if errorlevel 1 pause
