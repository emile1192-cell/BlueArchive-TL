@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [案内] まだ初回セットアップが完了していません。
    echo 先に INSTALL.bat をダブルクリックして実行してください。
    echo.
    pause
    exit /b 1
)

if exist ".venv\Scripts\pythonw.exe" (
    start "" .\.venv\Scripts\pythonw.exe -m ba_tl.gui
) else (
    .\.venv\Scripts\python.exe -m ba_tl.gui
)
