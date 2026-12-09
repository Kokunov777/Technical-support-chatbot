@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Создание виртуального окружения...
    python -m venv .venv
    if errorlevel 1 goto error
    echo [2/3] Установка зависимостей...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto error
)

if not exist ".env" (
    if exist ".env.example" (
        copy ".env.example" ".env" >nul
        echo Создан файл .env из .env.example
    )
)

echo [3/3] Запуск приложения...
".venv\Scripts\python.exe" run.py %*
goto end

:error
echo.
echo Не удалось подготовить окружение. Проверьте, что установлен Python 3.11+.
exit /b 1

:end
endlocal
