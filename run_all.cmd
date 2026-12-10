@echo off
REM Runs every revision experiment that is not finished yet (finished tasks are skipped),
REM then rebuilds the tables in results\tables. Uses (logical CPUs - 2) workers at below-normal priority.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_all.ps1"
echo.
echo Kurulum bitti. Deneyler arka planda calisiyor: results\run_all.log
echo Bu pencereyi kapatabilirsiniz.
pause
