@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
title MuJoCo 7-DOF PPO Reinforcement Learning Training
cd /d "%~dp0"
echo ====================================================================
echo        MuJoCo 7-DOF Arm PPO Training (Live Dashboard & GPU)
echo ====================================================================
"D:\software\Anaconda\envs\t88\python.exe" train.py --vis_plot
pause