@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (echo Run setup.bat and install_yolo.bat first.& pause & exit /b 1)
.venv\Scripts\python.exe -m pip install paddleocr==3.7.0 transformers==5.23.0
if errorlevel 1 (echo OCR dependency install failed. Quick and saved modes remain available.& pause & exit /b 1)
echo OCR packages installed. Actual local model initialization still requires testing.
pause
