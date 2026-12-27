@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv
  if errorlevel 1 goto error
)
if not exist ".venv\listo_v4" (
  ".venv\Scripts\python.exe" -m pip install -r requirements-min.txt
  if errorlevel 1 goto error
  echo instalado > ".venv\listo_v4"
)
".venv\Scripts\python.exe" -m streamlit run app.py --server.address localhost --browser.gatherUsageStats false
if errorlevel 1 goto error
exit /b 0
:error
echo Verifica Python 3.12 de 64 bits y la conexion a Internet. Consulta README.md.
pause
exit /b 1
