@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (echo Run setup.bat first.& pause & exit /b 1)
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip install ultralytics==8.4.222
if errorlevel 1 goto fail
echo YOLO installation finished. Restart the application.
pause
exit /b 0
:fail
echo Install failed. Review the error and do not overwrite your trained weights.
pause
exit /b 1
