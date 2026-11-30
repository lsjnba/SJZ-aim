@echo off
chcp 65001 >nul
cd /d "%~dp0"
powershell.exe -NoProfile -File "%~dp0Windows输入桥.ps1"
if errorlevel 1 pause
