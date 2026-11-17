@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
title MuJoCo 7-DOF PPO Interactive 3D Viewer & Tracking
cd /d "%~dp0"
echo ====================================================================
echo     MuJoCo 7-DOF Arm PPO 3D Interactive Follower (Drag Red Ball)
echo ====================================================================
"D:\software\Anaconda\envs\t88\python.exe" test.py
pause