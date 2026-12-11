@echo off
setlocal EnableExtensions DisableDelayedExpansion
for /f "tokens=2 delims=:" %%P in ('chcp') do for /f %%N in ("%%P") do set "ARM_PREVIOUS_CP=%%N"
chcp 936 >nul
set "ARM_PYTHON=D:\software\Anaconda\envs\t88\python.exe"
pushd "%~dp0.." || goto bad_directory
set "ARM_EXIT=1"
set "ARM_CONTROL="

echo.
echo === arm4 机械臂统一启动 ===
echo [1] 双臂 PSO 跟踪 - 选择仿真或实机联动，打开 MuJoCo 和双臂面板
echo [2] PPO 策略回放 - 选择单臂模型，在仿真中运行已有权重
echo [3] 双目识别 - 打开相机画面、目标识别与定位
echo [4] 实机逐关节控制与标定 - 查看实际角度、保存上下限、设置电机零点
echo [Q] 退出
choice /c 1234Q /n /m "请输入选项 [1/2/3/4/Q]："
if errorlevel 5 goto quit
if errorlevel 4 goto manual
if errorlevel 3 goto select_tracker
if errorlevel 2 goto select_ppo
if errorlevel 1 goto select_pso
goto quit

:select_pso
if not exist "%ARM_PYTHON%" goto missing_python
set "ARM_MODE=pso"
goto pso_connection

:select_tracker
if not exist "%ARM_PYTHON%" goto missing_python
set "ARM_MODE=tracker"
goto readonly_choice

:select_ppo
if not exist "%ARM_PYTHON%" goto missing_python
set "ARM_MODE=ppo"
echo.
echo [1] arm4 原版
echo [2] arm4 最终版
echo [3] arm4 最终带夹爪版
echo [Q] 退出
choice /c 123Q /n /m "请选择与训练权重匹配的模型 [1/2/3/Q]："
if errorlevel 4 goto quit
if errorlevel 3 (
    set "ARM_VARIANT=arm4_final_gripper"
) else if errorlevel 2 (
    set "ARM_VARIANT=arm4_final"
) else if errorlevel 1 (
    set "ARM_VARIANT=arm4"
) else (
    goto quit
)

:readonly_choice
echo 只读检查会显示七轴实际角和状态，成功后释放串口并启动所选仿真。
choice /c YNQ /n /m "执行串口检查？[Y 检查/N 直接仿真/Q 退出]："
if errorlevel 3 goto quit
if errorlevel 2 goto launch
if errorlevel 1 goto check_serial
goto quit

:pso_connection
echo.
echo === PSO 连接方式 ===
echo [1] 纯仿真 - 直接打开面板，不打开串口
echo [2] 只读联通 - 输入 STM32 的 COM 口或回车自动查找，显示七轴反馈后释放串口并进入仿真
echo [3] 实机联动 - 读取 ttt\arm4_calibration.json，打开双臂面板。到面板选择对应臂的 COM 口
echo [Q] 退出
choice /c 123Q /n /m "请选择连接方式 [1/2/3/Q]："
if errorlevel 4 goto quit
if errorlevel 3 goto hardware
if errorlevel 2 goto check_serial
if errorlevel 1 goto launch
goto quit

:hardware
set "ARM_HARDWARE_CONFIG="
echo 连接后先读取七轴角度。串口或应答失败会显示在窗口顶部，关闭面板退出。
echo 关节页可先预设目标角，点「零位与行程」保存逐轴上下限后即可使能并发送或实时调节。
echo 点位联动：七轴使能并保存行程后，在点位页点「开始实机跟踪」自动从当前反馈起步。
set "ARM_CONTROL=--hardware"
goto launch

:check_serial
set "ARM_COM_PORT="
echo 连接运行 dm-motor-h7 固件的 STM32 USART1。检查仅发送 Ping 和状态查询。
echo 检查失败会显示端口或应答错误，并停留在终端。
set /p "ARM_COM_PORT=请输入控制板串口（例如 COM11），回车自动查找，Q 退出："
setlocal EnableDelayedExpansion
if /i "!ARM_COM_PORT!"=="Q" (
    endlocal
    goto quit
)
endlocal
"%ARM_PYTHON%" -m ttt.dm_motor_serial
if errorlevel 1 goto done

:launch
goto %ARM_MODE%

:pso
"%ARM_PYTHON%" -m ttt.main %ARM_CONTROL%
goto done

:ppo
"%ARM_PYTHON%" ttt\PPO\test.py --arm4-variant "%ARM_VARIANT%"
goto done

:tracker
"%ARM_PYTHON%" -m ttt.tracker.main --fallback --evaluate
goto done

:manual
if not exist "ttt\dm-motor-h7\run_panel.bat" goto missing_panel
if not exist "ttt\dm-motor-h7\arm_control_panel.html" goto missing_panel
echo.
echo 浏览器打开后，选择左臂或右臂，再连接对应串口。
echo 实际角度随反馈更新。逐轴保存上下限后，可使能并调节目标角。
echo 请使用支持 Web Serial 的浏览器打开 http://localhost:8080/
call "ttt\dm-motor-h7\run_panel.bat"
goto done

:missing_python
echo 找不到 t88 解释器 "%ARM_PYTHON%"
goto failed

:missing_panel
echo 找不到 ttt\dm-motor-h7 下的网页面板或启动文件。
goto failed

:bad_directory
echo 无法进入工程目录。
goto failed_without_pop

:done
set "ARM_EXIT=%ERRORLEVEL%"
if not "%ARM_EXIT%"=="0" pause
goto cleanup

:failed
set "ARM_EXIT=1"
pause
goto cleanup

:failed_without_pop
set "ARM_EXIT=1"
pause
goto restore_cp

:quit
set "ARM_EXIT=0"

:cleanup
popd

:restore_cp
if defined ARM_PREVIOUS_CP chcp %ARM_PREVIOUS_CP% >nul
exit /b %ARM_EXIT%
