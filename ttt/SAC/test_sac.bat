@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
title MuJoCo 7-DOF SAC Interactive 3D Viewer
cd /d "%~dp0"
echo ====================================================================
echo        MuJoCo 7-DOF Arm SAC 3D Interactive Follower (Drag Red Ball)
echo ====================================================================
"D:\software\Anaconda\envs\t88\python.exe" test.py
pause