@echo off
rem Start Tau Spectra Analyzer directly from the source in ..\src (no exe build).
rem Double-click to open with the sample spectrum, or drop a spectrum (and header) onto this .bat.
rem Errors are printed in this console window.
rem Python: Anaconda in the user profile if present, otherwise python from PATH.
set PY=%USERPROFILE%\anaconda3\python.exe
if not exist "%PY%" set PY=python
set HERE=%~dp0
if "%~1"=="" (
    "%PY%" "%HERE%..\src\tau_analyzer.py" "%HERE%sample_data\synthetic_11.00keV.asc"
) else (
    "%PY%" "%HERE%..\src\tau_analyzer.py" %*
)
if errorlevel 1 pause
