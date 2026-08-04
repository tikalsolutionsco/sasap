@echo off
REM Lanzador. Doble clic, o desde la terminal:  traslate.bat [banderas]
REM Los ajustes salen de %APPDATA%\Traslate\config.json; para crearlo:
REM   traslate.bat --save-config --mode inperson --input "Microfono" --output "Altavoz"

cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo No encuentro venv\Scripts\python.exe
    echo.
    echo Crea el entorno primero:
    echo     python -m venv venv
    echo     venv\Scripts\activate
    echo     pip install -r requirements.txt
    echo     python setup_models.py
    echo.
    pause
    exit /b 1
)

venv\Scripts\python.exe main.py %*
set CODIGO=%ERRORLEVEL%

REM Pausa siempre: al hacer doble clic, la ventana se cerraria de golpe y te
REM perderias el resumen de latencias que se imprime al salir con Ctrl+C.
echo.
pause
exit /b %CODIGO%
