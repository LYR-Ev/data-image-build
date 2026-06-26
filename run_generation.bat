@echo off
setlocal EnableDelayedExpansion
:: ================================================================
::   Rock Particle Synthetic Dataset Generator - Launcher (CMD)
:: ================================================================

:: ---- Detect Blender location ----
set "BLENDER_CMD="
for %%e in (blender blender.exe) do (
    where %%e >nul 2>&1 && set "BLENDER_CMD=%%e" && goto :found_blender
)

:: Try common installation paths if not in PATH
if not exist "%BLENDER_CMD%" (
    for /d %%p in ("C:\Program Files\Blender Foundation\Blender*" "D:\soft\Blender Foundation\Blender*" "%LOCALAPPDATA%\Blender Foundation\Blender*") do (
        if exist "%%p\blender.exe" (
            set "BLENDER_CMD=%%p\blender.exe"
            goto :found_blender
        )
    )
)

:found_blender
if not exist "%BLENDER_CMD%" (
    echo [ERROR] Blender not found!
    echo.
    echo Please install Blender from: https://www.blender.org/download/
    echo Then add it to system PATH, or edit BLENDER_PATH below.
    pause
    exit /b 1
)

echo [OK] Blender found: %BLENDER_CMD%

:: ---- Parse arguments ----
set "NUM_IMAGES=1000"
set "ENGINE=EEVEE"
set "SAMPLES="
set "LOG_LEVEL=INFO"
set "SEED="
set "VALIDATE=0"

:parse_loop
if "%~1"=="" goto parse_done
if "%~1"=="--num_images" (set "NUM_IMAGES=%~2" & shift & shift & goto parse_loop)
if "%~1"=="-n" (set "NUM_IMAGES=%~2" & shift & shift & goto parse_loop)
if "%~1"=="--engine" (set "ENGINE=%~2" & shift & shift & goto parse_loop)
if "%~1"=="-e" (set "ENGINE=%~2" & shift & shift & goto parse_loop)
if "%~1"=="--samples" (set "SAMPLES=%~2" & shift & shift & goto parse_loop)
if "%~1"=="--log_level" (set "LOG_LEVEL=%~2" & shift & shift & goto parse_loop)
if "%~1"=="--seed" (set "SEED=%~2" & shift & shift & goto parse_loop)
if "%~1"=="--validate" (set "VALIDATE=1" & shift & goto parse_loop)
if "%~1"=="--help" goto show_help
shift
goto parse_loop

:parse_done
echo.
echo Config: images=%NUM_IMAGES% engine=%ENGINE% log=%LOG_LEVEL%
if not "%SAMPLES%"=="" echo         samples=%SAMPLES%
if not "%SEED%"=="" echo          seed=%SEED%
if %VALIDATE%==1 (echo         qwen_validate=ON) else (echo         qwen_validate=OFF)
echo.

:: ---- Build command ----
set "PY_SCRIPT=%~dp0generate.py"
set "ARGS=-b -P "%PY_SCRIPT%" -- --num_images %NUM_IMAGES% --engine %ENGINE% --log_level %LOG_LEVEL%"
if not "%SAMPLES%"=="" set "ARGS=%ARGS% --samples %SAMPLES%"
if not "%SEED%"=="" set "ARGS=%ARGS% --seed %SEED%"
if %VALIDATE%==1 set "ARGS=%ARGS% --validate"

echo Starting generation... (Ctrl+C to stop)
echo ---------------------------------------------------------------
"%BLENDER_CMD%" %ARGS%

echo.
echo ---------------------------------------------------------------
if %ERRORLEVEL% EQU 0 (
    echo [DONE] Generation complete!
    echo Output: %~dp0dataset\
) else (
    echo [FAIL] Check log: %~dp0dataset\generation.log
)
echo ---------------------------------------------------------------
pause
exit /b 0

:show_help
echo.
echo Usage: run_generation.bat [options]
echo.
echo Options:
echo   --num_images, -n N     Number of images (default: 1000)
echo   --engine, -e E         Engine: EEVEE or CYCLES (default: EEVEE)
echo   --samples S            Cycles samples (CYCLES only)
echo   --log_level L          DEBUG/INFO/WARNING/ERROR
echo   --seed S               Random seed for reproducibility
echo   --validate             Enable Ollama/Qwen quality check
echo   --help                 Show this help
echo.
echo Examples:
echo   run_generation.bat -n 20 --seed 42
echo   run_generation.bat -n 500 -e CYCLES
echo   run_generation.bat -n 100 --validate
echo.
pause
exit /b 0
