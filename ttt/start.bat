@echo off
setlocal
set "ARM_PYTHON=D:\software\Anaconda\envs\t88\python.exe"
pushd "%~dp0.." || exit /b 1
if not exist "%ARM_PYTHON%" goto missing_python

echo [1] PSO simulation
echo [2] PPO policy simulation
echo [3] Tracker simulation
echo [Q] Quit
choice /c 123Q /n /m "Select mode: "
if errorlevel 4 goto quit
if errorlevel 3 (
    set "ARM_MODE=tracker"
) else if errorlevel 2 (
    set "ARM_MODE=ppo"
) else if errorlevel 1 (
    set "ARM_MODE=pso"
) else (
    goto quit
)

choice /c YN /n /m "Check external arm USART connection [Y/N]? "
if errorlevel 2 goto launch
if not errorlevel 1 goto quit
set "ARM_COM_PORT="
set /p "ARM_COM_PORT=Enter COM port: "
"%ARM_PYTHON%" -m ttt.dm_motor_serial
if errorlevel 1 goto done

:launch
goto %ARM_MODE%

:pso
"%ARM_PYTHON%" ttt\main.py
goto done

:ppo
"%ARM_PYTHON%" ttt\PPO\test.py
goto done

:tracker
"%ARM_PYTHON%" -m ttt.tracker.main --fallback --evaluate
goto done

:missing_python
echo Python executable not found: "%ARM_PYTHON%"
pause
popd
exit /b 1

:done
set "ARM_EXIT=%ERRORLEVEL%"
if not "%ARM_EXIT%"=="0" pause
popd
exit /b %ARM_EXIT%

:quit
popd
exit /b 0
