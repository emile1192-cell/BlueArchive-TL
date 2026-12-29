@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ========================================
echo   BlueArchive-TL 初回セットアップ (Beta)
echo ========================================
echo.

set "PY_CMD="
py -3.12 --version >nul 2>&1
if %errorlevel%==0 (
    set "PY_CMD=py -3.12"
) else (
    python --version >nul 2>&1
    if %errorlevel%==0 (
        set "PY_CMD=python"
    )
)

if "%PY_CMD%"=="" (
    echo [エラー] Python 3.12 が見つかりませんでした。
    echo 公式サイトから Windows 64bit 版 Python 3.12 をインストールしてください:
    echo   https://www.python.org/downloads/
    echo.
    echo ※インストール画面の下部にある「Add python.exe to PATH」にチェックを入れると確実です。
    echo.
    pause
    exit /b 1
)

echo 使用するPython: %PY_CMD%
%PY_CMD% --version
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [1/4] 仮想環境 ^(.venv^) を作成しています...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [エラー] 仮想環境の作成に失敗しました。
        pause
        exit /b 1
    )
) else (
    echo [1/4] 仮想環境 ^(.venv^) は既に存在します。スキップします。
)

echo [2/4] 必要なライブラリをインストールしています...
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
if errorlevel 1 (
    echo [エラー] ライブラリのインストールに失敗しました。
    echo Python 3.12 64bit版を使用しているか、ネット接続をご確認ください。
    pause
    exit /b 1
)

echo [3/4] 作業フォルダを準備しています...
if not exist "input" mkdir "input"
if not exist "output" mkdir "output"
if not exist "work" mkdir "work"

echo [4/4] 動作チェック ^(pytest^) を実行しています...
.\.venv\Scripts\python.exe -m pytest -q
if errorlevel 1 (
    echo [警告] 一部テストが失敗しました。ログを確認してください。
    pause
    exit /b 1
)

echo.
echo ========================================
echo   セットアップが完了しました！
echo   1. input フォルダに攻略動画 ^(.mp4^) を入れる
echo   2. RUN.bat をダブルクリックして起動する
echo ========================================
echo.
pause
