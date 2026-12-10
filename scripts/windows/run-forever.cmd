@echo off
rem Keeps "qt861 run" running on the collection machine: whenever it stops, for any
rem reason, it is started again after one minute. The scheduled task registered by
rem install-task.ps1 starts this file at boot. See docs/operations.md.
rem
rem The data folder is the first argument, else QT861_DATA_DIR, else C:\qt861-data. The
rem full log is <data>\logs\qt861.log; run-console.log only gets warnings, errors and
rem crash reports.
setlocal
if not "%~1"=="" set "QT861_DATA_DIR=%~1"
if "%QT861_DATA_DIR%"=="" set "QT861_DATA_DIR=C:\qt861-data"
set "PYTHONUTF8=1"
set "QT861_REPO=%~dp0..\.."
set "QT861_EXE=%QT861_REPO%\.venv\Scripts\qt861.exe"
set "QT861_CONSOLE=%QT861_DATA_DIR%\logs\run-console.log"
if not exist "%QT861_DATA_DIR%\logs" mkdir "%QT861_DATA_DIR%\logs"
cd /d "%QT861_REPO%"

:loop
rem Keep the console log small: start a new file once it passes about 20 MB.
for %%F in ("%QT861_CONSOLE%") do if %%~zF GTR 20000000 move /y "%QT861_CONSOLE%" "%QT861_CONSOLE%.old" > nul
echo %date% %time% starting qt861 run >> "%QT861_CONSOLE%"
"%QT861_EXE%" -q --data "%QT861_DATA_DIR%" run >> "%QT861_CONSOLE%" 2>&1
echo %date% %time% qt861 run exited with code %errorlevel%, starting again in 60 s >> "%QT861_CONSOLE%"
rem "timeout" fails without a console, so ping is used as a one-minute sleep.
ping -n 61 127.0.0.1 > nul
goto loop
