@echo off
setlocal EnableExtensions DisableDelayedExpansion
for /f "tokens=2 delims=:" %%P in ('chcp') do for /f %%N in ("%%P") do set "PREVIOUS_CP=%%N"
chcp 936 >nul
set "PYTHONIOENCODING=cp936"
set "CONTROL2_PYTHON=D:\software\Anaconda\envs\t88\python.exe"
set "CONTROL2_RC=1"
set "CONTROL2_SMOKE="
pushd "%~dp0.." || goto restore
if not exist "%CONTROL2_PYTHON%" goto missing
if /i "%~2"=="--smoke" set "CONTROL2_SMOKE=--smoke"
if /i "%~1"=="--smoke-menu" set "CONTROL2_SMOKE=--smoke"
if /i "%~1"=="spatial" goto spatial
if /i "%~1"=="joint" goto joint
if /i "%~1"=="calibration" goto calibration
echo.
echo === Control2 机械臂工作台 ===
echo [1] 实机关节角度控制 - 选择各臂 COM，连接后查看真实反馈
echo     目标滑块可随时编辑，发令条件满足后拖动滑块或发送暂存目标
echo [2] 姿态映射与电机限幅 - 模型预览，串口仅查询反馈
echo [3] PSO 空间点位控制 - 默认纯软件仿真
echo [Q] 退出
choice /c 123Q /n /m "选择 [1/2/3/Q]："
if errorlevel 4 goto quit
if errorlevel 3 goto spatial
if errorlevel 2 goto calibration
if errorlevel 1 goto joint
goto quit

:joint
"%CONTROL2_PYTHON%" -m control2 joint %CONTROL2_SMOKE%
goto result

:calibration
"%CONTROL2_PYTHON%" -m control2 calibration %CONTROL2_SMOKE%
goto result

:spatial
"%CONTROL2_PYTHON%" -m control2 spatial %CONTROL2_SMOKE%
goto result

:result
set "CONTROL2_RC=%ERRORLEVEL%"
if not "%CONTROL2_RC%"=="0" echo 程序退出码 %CONTROL2_RC%。
if not "%CONTROL2_RC%"=="0" if not defined CONTROL2_SMOKE pause
goto done

:missing
echo 找不到 t88 解释器 "%CONTROL2_PYTHON%"。
pause
goto done

:quit
set "CONTROL2_RC=0"

:done
popd

:restore
if defined PREVIOUS_CP chcp %PREVIOUS_CP% >nul
exit /b %CONTROL2_RC%
