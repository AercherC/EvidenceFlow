@echo off
setlocal
cd /d "%~dp0"
rem 允许显式使用已安装项目依赖且可写会话库的解释器。
if not defined WORKBENCH_PYTHON (
    set "WORKBENCH_PYTHON=python"
    if exist ".venv\Scripts\python.exe" set "WORKBENCH_PYTHON=.venv\Scripts\python.exe"
)
"%WORKBENCH_PYTHON%" -m evidenceflow.webui --start-local-milvus %*
exit /b %errorlevel%
