@echo off
setlocal EnableExtensions DisableDelayedExpansion
for /f "tokens=2 delims=:" %%P in ('chcp') do for /f %%N in ("%%P") do set "ARM_PREVIOUS_CP=%%N"
chcp 936 >nul
set "PYTHONIOENCODING=cp936"
set "ARM_PYTHON=D:\software\Anaconda\envs\t88\python.exe"
set "ARM_RESULT=1"
set "ARM_DIRECT="
set "ARM_SMOKE="
pushd "%~dp0" || goto no_directory
if not exist "%ARM_PYTHON%" goto no_python
if /i "%~1"=="--smoke" goto direct_smoke
if /i "%~1"=="--check" goto direct_check
if /i "%~1"=="--smoke-menu" set "ARM_SMOKE=--smoke"

echo.
echo === Control Arm 机械臂工作台 ===
echo [1] 双臂 PSO 点位 - 选择连接方式，打开新平台空间控制页
echo [2] PPO / SAC 策略 - 打开单臂仿真空间页，手动开始跟踪
echo [3] 双目识别 - 打开仿真双目页面和左右 RGB，框选同一目标
echo [4] 实机连接与标定 - 查看工作台硬件页，或打开 Control2 关节控制
echo [5] 独立强化学习训练 - 打开训练、评估与导出工具
echo [6] 控制平台总览 - 打开纯仿真、关节控制与监测
echo [7] 双臂姿态映射与电机限幅 - 打开 Control2 只读标定
echo [8] 实机关节角度控制 - 打开 Control2 关节控制
echo [Q] 退出
choice /c 12345678Q /n /m "选择 [1/2/3/4/5/6/7/8/Q]："
if errorlevel 9 goto quit
if errorlevel 8 goto control2_joint
if errorlevel 7 goto calibration
if errorlevel 6 goto overview
if errorlevel 5 goto train
if errorlevel 4 goto hardware
if errorlevel 3 goto vision
if errorlevel 2 goto policy
if errorlevel 1 goto pso
goto quit

:pso
echo.
echo [1] 纯仿真 - 打开双臂空间页；编辑 XYZ 或拖球，点击开始；不打开串口
echo [2] 只读联通 - 输入 COM 口或回车自动查找；仅查询与 Ping
echo     成功显示七轴状态、释放串口并进入双臂仿真；失败显示错误并停留
echo [3] 实机控制 - 打开硬件页；按左右臂选 COM、绑定设备、加载并核验标定
echo     连接先只读。确认标定并使能后，在空间页点击开始才发送参考
echo [Q] 退出
choice /c 123Q /n /m "PSO 连接方式 [1/2/3/Q]："
if errorlevel 4 goto quit
if errorlevel 3 goto dual_hardware
if errorlevel 2 goto readonly
if errorlevel 1 goto spatial
goto quit

:readonly
set "ARM_COM_PORT="
set /p "ARM_COM_PORT=控制板 COM（回车自动查找，Q 退出）："
setlocal EnableDelayedExpansion
if /i "!ARM_COM_PORT!"=="Q" (
    endlocal
    goto quit
)
endlocal
"%ARM_PYTHON%" -m control_arm.backend.dm_motor_serial
if errorlevel 1 goto done

:spatial
"%ARM_PYTHON%" -m control_arm --scene dual --page spatial %ARM_SMOKE%
goto done

:policy
echo.
echo [1] PPO - 内置 arm4 策略，打开仿真空间页；输入目标并点击开始
echo [2] SAC - 内置 arm4 策略，打开仿真空间页；输入目标并点击开始
echo 两项均不打开串口。权重不匹配会在窗口底部提示，Q 退出。
choice /c 12Q /n /m "算法 [1/2/Q]："
if errorlevel 3 goto quit
if errorlevel 2 goto sac
if errorlevel 1 goto ppo
goto quit

:ppo
"%ARM_PYTHON%" -m control_arm --scene arm4 --page spatial --legacy ppo %ARM_SMOKE%
goto done

:sac
"%ARM_PYTHON%" -m control_arm --scene arm4 --page spatial --legacy sac %ARM_SMOKE%
goto done

:vision
echo 框选同一目标后输出世界 XYZ。定位失败会在视觉页显示原因，无串口操作。
"%ARM_PYTHON%" -m control_arm --scene dual --page vision --start-vision %ARM_SMOKE%
goto done

:hardware
echo.
echo [1] arm4 单臂实机 - 单台板卡，打开单臂硬件页
echo [2] 双臂实机 - 打开 arm4_final_gripper 双臂硬件页，左右臂分别连接
echo [3] 实机关节角度控制 - 打开与主菜单 8 相同的 Control2 界面
echo [Q] 退出
choice /c 123Q /n /m "实机入口 [1/2/3/Q]："
if errorlevel 4 goto quit
if errorlevel 3 goto control2_joint
if errorlevel 2 goto dual_hardware
if errorlevel 1 goto single_hardware
goto quit

:single_hardware
set "ARM_HARDWARE_SCENE=arm4"
goto open_hardware

:dual_hardware
set "ARM_HARDWARE_SCENE=dual"

:open_hardware
echo 在硬件页选 COM 后连接，先看七轴反馈。已标定的 arm4 单臂自动同步三维姿态。
echo 原版 H7 使用达妙网页修改板卡标定。支持 0x84 的板卡可在工作台登记并标定。
echo 需要运动时加载或保存运动标定，静止失能时确认本次零位。失败请检查底栏和串口状态。
echo 点击使能才发送使能命令；关节页提交角度或空间页开始跟踪才发送位置参考。
echo 电机存零须单轴失能、静止并确认；关闭工作台结束本次会话。
"%ARM_PYTHON%" -m control_arm --scene %ARM_HARDWARE_SCENE% --mode hardware --page hardware %ARM_SMOKE%
goto done

:train
"%ARM_PYTHON%" -m control_arm.training %ARM_SMOKE%
goto done

:overview
"%ARM_PYTHON%" -m control_arm %ARM_SMOKE%
goto done

:calibration
echo 默认打开双臂夹爪模型。选臂和 COM 后点击连接，程序仅查询电机回读。
echo 滑块调整模型预览。映射和限幅分别保存，状态与输出路径显示在界面底部。
call "%~dp0..\control2\start.bat" calibration %ARM_SMOKE%
goto done

:control2_joint
call "%~dp0..\control2\start.bat" joint %ARM_SMOKE%
goto done

:direct_smoke
set "ARM_DIRECT=1"
"%ARM_PYTHON%" -m control_arm --smoke
goto done

:direct_check
set "ARM_DIRECT=1"
"%ARM_PYTHON%" -m control_arm.check
goto done

:no_python
echo 找不到 t88 解释器 "%ARM_PYTHON%"。
goto failed

:no_directory
echo 无法进入 control-arm 安装目录。
goto restore

:done
set "ARM_RESULT=%ERRORLEVEL%"
if "%ARM_RESULT%"=="0" goto cleanup
echo 程序退出码 %ARM_RESULT%。可先执行 start.bat --check 检查本地依赖。
if not defined ARM_DIRECT if not defined ARM_SMOKE pause
goto cleanup

:failed
pause
goto cleanup

:quit
set "ARM_RESULT=0"

:cleanup
popd

:restore
if defined ARM_PREVIOUS_CP chcp %ARM_PREVIOUS_CP% >nul
exit /b %ARM_RESULT%
