@echo off
setlocal
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
title MuJoCo 7-DOF PPO Reinforcement Learning Training
cd /d "%~dp0"

echo [0] Original target sampling
echo [1-5] Train with the first N fixed goals
choice /c 012345 /n /m "Number of fixed goals [0-5]: "
set "GOAL_CHOICE=%ERRORLEVEL%"
if %GOAL_CHOICE% LSS 1 exit /b 1
if %GOAL_CHOICE% GTR 6 exit /b 1
set /a GOAL_COUNT=GOAL_CHOICE-1 >nul
echo.
echo [1] Standard PPO training (resume if checkpoint exists)
echo [2] Distance reward (local targets when count is 0) (fresh training, evaluate after training)
choice /c 12 /n /m "Select training mode [1/2]: "
if errorlevel 3 exit /b 1
if errorlevel 2 goto local_distance
if not errorlevel 1 exit /b 1

"D:\software\Anaconda\envs\t88\python.exe" train.py --vis_plot --fixed-goal-count %GOAL_COUNT%
goto finish

:local_distance
"D:\software\Anaconda\envs\t88\python.exe" -B train.py --fixed-goal-count %GOAL_COUNT% --target-sampling local --reward-mode distance --no_resume --device auto --eval-episodes 50

:finish
set "TRAIN_EXIT=%ERRORLEVEL%"
pause
exit /b %TRAIN_EXIT%
