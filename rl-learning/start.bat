@echo off
setlocal
cd /d "%~dp0"
set "PY=%CONDA_PREFIX%\python.exe"
if /i not "%CONDA_DEFAULT_ENV%"=="t88" set "PY=D:\software\Anaconda\envs\t88\python.exe"
if not exist "%PY%" (
    echo Activate conda environment t88, then run start.bat again.
    pause
    exit /b 1
)
:menu
echo(
echo 1. Show untrained policy
echo 2. Start PPO training
echo 3. Resume PPO training
echo 4. Show trained policy
echo 5. View training curves
echo 6. Test policy performance
echo Q. Quit
choice /n /c 123456Q
if errorlevel 7 exit /b
if errorlevel 6 goto test
if errorlevel 5 goto plot
if errorlevel 4 goto after
if errorlevel 3 goto resume
if errorlevel 2 goto train
"%PY%" experiment.py before
goto menu
:train
set "RUN=fetch"
set /p "RUN=New run name [fetch]: "
"%PY%" experiment.py train --run "%RUN%"
goto menu
:resume
set "RUN=fetch"
set /p "RUN=Run name [fetch]: "
"%PY%" experiment.py resume --run "%RUN%"
goto menu
:after
set "RUN=fetch"
set /p "RUN=Run name [fetch]: "
"%PY%" experiment.py after --run "%RUN%"
goto menu
:plot
set "RUN=fetch"
set /p "RUN=Run name [fetch]: "
"%PY%" experiment.py plot --run "%RUN%"
goto menu
:test
set "RUN=fetch"
set /p "RUN=Run name [fetch]: "
"%PY%" experiment.py test --run "%RUN%"
goto menu
