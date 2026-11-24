@echo off
setlocal
set "TRACKER_PYTHON=D:\software\Anaconda\envs\t88\python.exe"

if not exist "%TRACKER_PYTHON%" (
    echo [Tracker] Python executable not found: "%TRACKER_PYTHON%"
    pause
    exit /b 1
)

pushd "%~dp0" || (
    echo [Tracker] Could not open the project directory: "%~dp0"
    pause
    exit /b 1
)

"%TRACKER_PYTHON%" -m ttt.tracker.main --fallback --evaluate %*
set "TRACKER_EXIT=%ERRORLEVEL%"
popd

if not "%TRACKER_EXIT%"=="0" (
    echo [Tracker] Startup or runtime failure. Exit code: %TRACKER_EXIT%
    pause
)
exit /b %TRACKER_EXIT%
