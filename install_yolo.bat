@echo off
cd /d "%~dp0"

if not exist .venv\Scripts\python.exe (
    echo Run setup.bat first.
    pause
    exit /b 1
)

.venv\Scripts\python.exe -c "import torch; exit(0 if torch.cuda.is_available() else 1)" >nul 2>&1

if not errorlevel 1 (
    echo Working CUDA installation detected.
    echo Existing GPU-enabled PyTorch will be preserved.
    goto yolo
)

echo Installing CPU-only PyTorch...
.venv\Scripts\python.exe -m pip install torch==2.15.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto fail

:yolo
.venv\Scripts\python.exe -m pip install ultralytics==8.4.222
if errorlevel 1 goto fail

.venv\Scripts\python.exe -m pip check
if errorlevel 1 goto fail

echo YOLO installation completed.
echo Restart the application.
pause
exit /b 0

:fail
echo Installation failed. Review the error above.
pause
exit /b 1
