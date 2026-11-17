@echo off
chcp 65001 >nul
echo 正在清理旧版废弃模型工程包 (armarmarm, armarmarm2, armarmarm3)...
if exist "armarmarm" rd /s /q "armarmarm"
if exist "armarmarm2" rd /s /q "armarmarm2"
if exist "armarmarm3" rd /s /q "armarmarm3"
if exist "models\armarmarm" rd /s /q "models\armarmarm"
if exist "models\armarmarm2" rd /s /q "models\armarmarm2"
if exist "models\armarmarm3" rd /s /q "models\armarmarm3"
echo.
echo 清理完成！已释放约 158 MB 空间。
pause