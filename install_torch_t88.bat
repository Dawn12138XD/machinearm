@echo off
chcp 936 >nul
title Install PyTorch CUDA into Anaconda t88
cd /d "%~dp0"
echo ====================================================================
echo      Installing PyTorch 2.5.1+cu121 into Anaconda t88
echo ====================================================================
"D:\software\Anaconda\envs\t88\python.exe" -m pip install ".cache\torch-2.5.1+cu121-cp311-cp311-win_amd64.whl" --no-user --no-deps
echo.
echo Complete! Testing PyTorch and CUDA:
"D:\software\Anaconda\envs\t88\python.exe" -c "import torch; print('PyTorch Version:', torch.__version__); print('CUDA Available:', torch.cuda.is_available()); print('GPU Name:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
pause
