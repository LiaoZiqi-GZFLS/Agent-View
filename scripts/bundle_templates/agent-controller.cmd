@echo off
setlocal

rem Resolve bundle root to the directory containing this script.
set "AGENT_CONTROLLER_HOME=%~dp0"
if "%AGENT_CONTROLLER_HOME:~-1%"=="\" set "AGENT_CONTROLLER_HOME=%AGENT_CONTROLLER_HOME:~0,-1%"

set "PATH=%AGENT_CONTROLLER_HOME%\node;%PATH%"
set "npm_config_cache=%AGENT_CONTROLLER_HOME%\npm-cache"

rem First-run: relocate the conda-pack environment to this machine's path.
if not exist "%AGENT_CONTROLLER_HOME%\env\.unpacked" (
    echo First run: relocating bundled environment ...
    "%AGENT_CONTROLLER_HOME%\env\Scripts\conda-unpack.exe"
    if errorlevel 1 (
        echo conda-unpack failed; see output above.
        exit /b 1
    )
    echo. > "%AGENT_CONTROLLER_HOME%\env\.unpacked"
)

rem Seed a user-editable .env from the template if none exists.
if not exist "%AGENT_CONTROLLER_HOME%\.env" (
    copy "%AGENT_CONTROLLER_HOME%\.env.example" "%AGENT_CONTROLLER_HOME%\.env" >nul
    if errorlevel 1 (
        echo Failed to create %AGENT_CONTROLLER_HOME%\.env from template.
        exit /b 1
    )
    echo Created %AGENT_CONTROLLER_HOME%\.env from template.
    echo Please edit it and set your LLM_API_KEY before running again.
    exit /b 0
)

rem Forward all arguments to the bundled agent.
"%AGENT_CONTROLLER_HOME%\env\python.exe" -m agent_controller.cli %*
