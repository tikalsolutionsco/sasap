@echo off
REM Abre la aplicacion con ventana. Doble clic y listo.
REM Los ajustes salen de %APPDATA%\Traslate\config.json y se editan en la
REM pestana "Ajustes" de la propia ventana.

cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo No encuentro el entorno virtual en venv\
    echo.
    echo Crealo primero:
    echo     python -m venv venv
    echo     venv\Scripts\activate
    echo     pip install -r requirements.txt
    echo     python setup_models.py
    echo.
    pause
    exit /b 1
)

REM python.exe con la consola minimizada, y NO pythonw.exe.
REM
REM pythonw parecia lo correcto -- sin consola detras de la ventana -- pero
REM probado aqui el proceso arranca, se queda vivo y no llega a crear la
REM ventana: handle 0, sin traza, sin stderr. pythonw deja sys.stdout y
REM sys.stderr en None y algo de la carga de modelos se atasca ahi en
REM silencio.
REM
REM Una ventana que no aparece y no deja rastro es el peor fallo posible para
REM alguien que solo hizo doble clic. La consola minimizada es menos elegante
REM y siempre funciona; ademas deja a mano el detalle de cualquier error.
start "Traslate" /min "venv\Scripts\python.exe" main.py --gui %*
