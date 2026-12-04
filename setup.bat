@echo off
cd /d "%~dp0"
where python >nul 2>&1 || (echo Python 3.11-3.13 must be installed and on PATH.& pause & exit /b 1)
where npm >nul 2>&1 || (echo Node.js LTS must be installed and on PATH.& pause & exit /b 1)
if not exist .venv\Scripts\python.exe python -m venv .venv
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto fail
cd frontend
call npm install
if errorlevel 1 goto fail
call npm run build
if errorlevel 1 goto fail
cd ..
echo Setup complete. Run start.bat. For live YOLO, also run install_yolo.bat.
pause
exit /b 0
:fail
echo Setup failed. Review the error above.
pause
exit /b 1
