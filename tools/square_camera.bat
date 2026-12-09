@echo off
REM Measure how far the camera sits off square. Turn the camera, run again.
REM
REM Same environment lookup as run_fathomscan.bat.
REM
REM A bare "python" on Windows can be the Microsoft Store alias stub, not an
REM interpreter, which is why this file exists.
setlocal enabledelayedexpansion
set "PYEXE="
for %%R in ("%USERPROFILE%\miniconda3" "%USERPROFILE%\anaconda3" "%USERPROFILE%\miniforge3" "%LOCALAPPDATA%\miniconda3" "%ProgramData%\miniconda3") do (
  for %%E in (fathomscan zaberscope) do (
    if not defined PYEXE if exist "%%~R\envs\%%E\python.exe" set "PYEXE=%%~R\envs\%%E\python.exe"
  )
)
if not defined PYEXE (
  echo Could not find the FathomScan environment.
  echo Looked for envs\fathomscan under miniconda3, anaconda3 and miniforge3.
  goto :done
)

"%PYEXE%" "%~dp0square_camera.py" %*

:done
REM Double-clicking from Explorer runs this as `cmd /c "...bat"`, and the
REM window closes the instant it ends - useless for a tool whose entire point
REM is the number you need to read. Pause only in that case: when it was
REM launched from an already-open console the output stays put by itself, and
REM a pause there is just something else to dismiss. The test is whether this
REM script's own name appears in the command line that started the shell.
REM
REM find.exe is spelled out in full deliberately: with Git for Windows on the
REM PATH, a bare `find` resolves to the Unix one, which rejects /i and breaks
REM the test.
echo !cmdcmdline! | "%SystemRoot%\System32\find.exe" /i "%~nx0" >nul
if not errorlevel 1 pause
