@echo off
setlocal
cd /d "%~dp0"
set "WORKBENCH_PYTHON=python"
if exist ".venv\Scripts\python.exe" set "WORKBENCH_PYTHON=.venv\Scripts\python.exe"
"%WORKBENCH_PYTHON%" -m evidenceflow.webui --start-local-milvus %*
exit /b %errorlevel%
