@echo off
setlocal
cd /d "%~dp0"
echo Rebuilding the project requires Python 3.12 and internet for package setup.
echo To view the existing demo, just open MaizeDemo.html.
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv
    if errorlevel 1 goto issue
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto issue
".venv\Scripts\python.exe" run.py
if errorlevel 1 goto issue
start "" "MaizeDemo.html"
pause
exit /b 0
:issue
echo Check Python 3.12 and the error above. The prebuilt offline demo also works separately.
pause
exit /b 1
