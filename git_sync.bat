@echo off
chcp 65001 >nul
cd /d "%~dp0"
if "%~1"=="" goto gui
"D:\software\Anaconda\envs\t88\python.exe" -X utf8 "%~dp0git_sync.py" %*
set "SYNC_EXIT=%ERRORLEVEL%"
pause
exit /b %SYNC_EXIT%
:gui
start "" "D:\software\Anaconda\envs\t88\pythonw.exe" -X utf8 "%~dp0git_sync_gui.py"
