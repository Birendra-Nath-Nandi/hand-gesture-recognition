@echo off
setlocal EnableExtensions EnableDelayedExpansion

REM ---------------------------------------------------------------------
REM  Hand Gesture Recognition - launcher
REM
REM  Double-click this file, or call it with a shortcut command:
REM     start.bat collect    record gesture data
REM     start.bat train      train the classifier
REM     start.bat dry        recognise only, no key presses
REM     start.bat run        recognise + trigger desktop actions
REM     start.bat test       test the pipeline without a camera
REM     start.bat setup      (re)install dependencies
REM ---------------------------------------------------------------------

cd /d "%~dp0"
title Hand Gesture Recognition
set "PY=%~dp0venv\Scripts\python.exe"
set "INTERACTIVE=0"
set "EXPLICIT_SETUP=0"

REM ---------------- dependency check / first-time setup ----------------
if not exist "%PY%" goto setup
goto dispatch

:setup
echo.
where python >nul 2>&1
if errorlevel 1 goto no_python
if exist "%PY%" goto install_deps
echo [setup] Creating the virtual environment...
python -m venv venv
if not exist "%PY%" goto venv_failed

:install_deps
echo [setup] Installing dependencies. This takes a few minutes the first time.
"%PY%" -m pip install --upgrade pip --quiet
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto pip_failed
echo [setup] Done.
echo.
REM An explicit "start.bat setup" finishes here; a first-run setup carries on
REM to the menu or to the command that was requested.
if "%EXPLICIT_SETUP%"=="1" goto setup_finished
goto dispatch

:setup_finished
set "RC=0"
goto after_action

:no_python
echo.
echo [error] Python was not found on your PATH.
echo         Install Python 3.10 or newer from https://www.python.org/downloads/
echo         and tick "Add python.exe to PATH" during setup.
goto fail

:venv_failed
echo.
echo [error] Could not create the virtual environment in .\venv
goto fail

:pip_failed
echo.
echo [error] Installing dependencies failed. Check your internet connection.
goto fail

REM ---------------- command-line shortcuts ----------------
:dispatch
if /i "%~1"=="collect" goto collect
if /i "%~1"=="train"   goto train
if /i "%~1"=="run"     goto run
if /i "%~1"=="dry"     goto dryrun
if /i "%~1"=="test"    goto synthetic
if /i "%~1"=="setup"   goto explicit_setup
if /i "%~1"=="help"    goto usage
if not "%~1"=="" goto usage
goto menu

REM ---------------- main menu ----------------
:explicit_setup
set "EXPLICIT_SETUP=1"
goto setup

:menu
set "INTERACTIVE=1"
cls
echo ============================================================
echo    REAL-TIME HAND GESTURE RECOGNITION
echo ============================================================
echo.
echo    1. Record gesture data        [collect_data.py]
echo    2. Train the model            [train_model.py]
echo    3. Run recognition - DRY RUN  - safe, no key presses
echo    4. Run recognition - ACTIONS ON
echo    5. Test pipeline without a camera
echo    6. Open the README
echo    0. Exit
echo.
echo   First time here? Do 1, then 2, then 3.
echo.
set "choice="
set /p "choice=Choose an option: "
echo.
if "%choice%"=="1" goto collect
if "%choice%"=="2" goto train
if "%choice%"=="3" goto dryrun
if "%choice%"=="4" goto run
if "%choice%"=="5" goto synthetic
if "%choice%"=="6" goto readme
if "%choice%"=="0" goto done
goto menu

:usage
echo Usage: start.bat [collect^|train^|dry^|run^|test^|setup]
echo.
echo   No argument opens the interactive menu.
echo.
exit /b 2

REM ---------------- actions ----------------
:collect
if /i "%~1"=="collect" shift
cls
echo Recording gesture data. A window will open.
echo   Keys:  0-7 select gesture   SPACE start/pause   R reset   Q save and quit
echo.
"%PY%" src\collect_data.py %1 %2 %3 %4 %5 %6 %7 %8 %9
set "RC=%errorlevel%"
goto after_action

:train
if /i "%~1"=="train" shift
cls
if not exist "data\raw_landmarks.csv" goto no_data
echo Training the classifier...
echo.
"%PY%" src\train_model.py --augment %1 %2 %3 %4 %5 %6 %7 %8 %9
set "RC=%errorlevel%"
goto after_action

:no_data
echo.
echo [error] No dataset found at data\raw_landmarks.csv
echo.
echo         Record some gesture samples first - option 1 on the menu.
echo.
set "RC=1"
goto after_action

:dryrun
if /i "%~1"=="dry" shift
cls
if not exist "models\gesture_classifier.pkl" goto no_model
echo Starting recognition in DRY RUN mode - gestures are detected but no
echo key presses are sent. Press Q in the video window to stop.
echo.
"%PY%" src\inference.py --dry-run %1 %2 %3 %4 %5 %6 %7 %8 %9
set "RC=%errorlevel%"
goto after_action

:run
if /i "%~1"=="run" shift
cls
if not exist "models\gesture_classifier.pkl" goto no_model
echo Starting recognition with ACTIONS ON.
echo Your gestures will control media playback and volume.
echo Press Q in the video window to stop.
echo.
"%PY%" src\inference.py %1 %2 %3 %4 %5 %6 %7 %8 %9
set "RC=%errorlevel%"
goto after_action

:no_model
echo.
echo [error] No trained model found at models\gesture_classifier.pkl
echo.
echo         Do this first:
echo           1. Option 1 - record gesture data
echo           2. Option 2 - train the model
echo.
set "RC=1"
goto after_action

:synthetic
if /i "%~1"=="test" shift
cls
echo Building a synthetic dataset and exercising the whole pipeline.
echo This proves the code works; it does NOT recognise your real hands.
echo.
"%PY%" src\synthetic_data.py --samples 300
if errorlevel 1 goto synthetic_failed
"%PY%" src\train_model.py --data data\synthetic_landmarks.csv --augment
if errorlevel 1 goto synthetic_failed
echo.
"%PY%" tests\smoke_test.py
if errorlevel 1 goto synthetic_failed
set "RC=0"
goto after_action

:synthetic_failed
set "RC=1"
goto after_action

:readme
start "" README.md
goto menu

REM ---------------- return to menu / exit ----------------
:after_action
if not "%RC%"=="0" (
    echo.
    echo [exit code %RC%] Something went wrong - see the messages above.
)
echo.
if "%INTERACTIVE%"=="1" goto pause_menu
exit /b %RC%

:pause_menu
echo Press any key to return to the menu...
pause >nul
goto menu

:done
echo Bye.
endlocal
exit /b 0

:fail
echo.
pause
endlocal
exit /b 1
