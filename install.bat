@echo off
rem Creates venv\ next to this file with Kandinsky Image SR and its own torch.
rem Set PYTHON to pick the base interpreter (3.10 or newer), e.g. set PYTHON=py -3.12
rem Set TORCH_INDEX to change the CUDA build (default cu128, needed for RTX 50xx).
setlocal
cd /d "%~dp0"
if "%PYTHON%"=="" set PYTHON=python
if "%TORCH_INDEX%"=="" set TORCH_INDEX=https://download.pytorch.org/whl/cu128

%PYTHON% -m venv venv || goto :fail
venv\Scripts\python.exe -m pip install --upgrade pip || goto :fail
venv\Scripts\python.exe -m pip install torch --index-url %TORCH_INDEX% || goto :fail
venv\Scripts\python.exe -m pip install "git+https://github.com/kandinskylab/kandinsky-image-sr.git" truststore || goto :fail
venv\Scripts\python.exe -c "import torch, kandinsky_image_sr; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" || goto :fail
echo.
echo Done. Restart ComfyUI.
exit /b 0

:fail
echo Install failed.
exit /b 1
