@echo off
setlocal
cd /d "%~dp0"

echo ========================================
echo Cricket Analytics Studio - GPU Setup
echo ========================================

if not exist .venv\Scripts\python.exe (
    echo Run setup.bat first.
    pause
    exit /b 1
)

where nvidia-smi >nul 2>&1
if errorlevel 1 (
    echo NVIDIA driver not detected.
    echo Use install_yolo.bat for CPU installation.
    pause
    exit /b 1
)

echo Checking NVIDIA GPU...
nvidia-smi
if errorlevel 1 goto fail

echo Installing CUDA-enabled PyTorch...
.venv\Scripts\python.exe -m pip install torch==2.15.0+cu132 torchvision==0.29.2+cu132 --index-url https://download.pytorch.org/whl/cu132
if errorlevel 1 goto fail

echo Installing YOLO...
.venv\Scripts\python.exe -m pip install ultralytics==8.4.222
if errorlevel 1 goto fail

echo Checking dependency compatibility...
.venv\Scripts\python.exe -m pip check
if errorlevel 1 goto fail

echo Verifying CUDA computation...
.venv\Scripts\python.exe -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; x=torch.ones(10,device='cuda'); print('GPU:',torch.cuda.get_device_name(0)); print('CUDA:',torch.version.cuda); print('GPU test:',x.sum().item())"
if errorlevel 1 goto fail

echo GPU setup completed successfully.
echo Restart the application using start.bat.
pause
exit /b 0

:fail
echo GPU setup failed. Review the error above.
pause
exit /b 1
