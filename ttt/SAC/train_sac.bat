@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
title MuJoCo 7-DOF SAC Continuous Reinforcement Learning (RTX 3060)
cd /d "%~dp0"
echo ====================================================================
echo        MuJoCo 7-DOF Arm SAC Training (Infinite Steps - RTX 3060)
echo ====================================================================
"D:\software\Anaconda\envs\t88\python.exe" train.py --total_steps 0
pause