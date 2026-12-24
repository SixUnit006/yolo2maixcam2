@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "CONDA_CMD="
for /f "delims=" %%i in ('where conda.bat 2^>nul') do set "CONDA_CMD=%%i"
if not defined CONDA_CMD if exist "%USERPROFILE%\miniconda3\condabin\conda.bat" set "CONDA_CMD=%USERPROFILE%\miniconda3\condabin\conda.bat"
if not defined CONDA_CMD if exist "%USERPROFILE%\Miniconda3\condabin\conda.bat" set "CONDA_CMD=%USERPROFILE%\Miniconda3\condabin\conda.bat"
if not defined CONDA_CMD if exist "%USERPROFILE%\anaconda3\condabin\conda.bat" set "CONDA_CMD=%USERPROFILE%\anaconda3\condabin\conda.bat"
if not defined CONDA_CMD if exist "%ProgramData%\miniconda3\condabin\conda.bat" set "CONDA_CMD=%ProgramData%\miniconda3\condabin\conda.bat"
if not defined CONDA_CMD if exist "E:\Software\AboutMajor\compiler\miniconda3\condabin\conda.bat" set "CONDA_CMD=E:\Software\AboutMajor\compiler\miniconda3\condabin\conda.bat"

if not defined CONDA_CMD goto :notfound
call "%CONDA_CMD%" run --no-capture-output -n yolo_env python "%~dp0gui.py" %*
exit /b %errorlevel%

:notfound
echo [ERROR] Conda not found. Please install Miniconda3 or run manually:
echo   conda activate yolo_env
echo   python gui.py
pause
exit /b 1
