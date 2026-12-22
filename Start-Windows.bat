@echo off
setlocal
cd /d "%~dp0"
set "QT_PLUGIN_PATH=%CD%\runtime\Lib\site-packages\PySide6\plugins"
set "PATH=%CD%\runtime;%CD%\runtime\Lib\site-packages\PySide6;%PATH%"
set "PYTHONDONTWRITEBYTECODE=1"
runtime\python.exe -B -m kinelens
if errorlevel 1 pause
