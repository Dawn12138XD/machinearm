@echo off
title 7-DOF Robotic Arm Control Panel
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_web.ps1"
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] Failed to start web server. Press any key to exit.
    pause
)
