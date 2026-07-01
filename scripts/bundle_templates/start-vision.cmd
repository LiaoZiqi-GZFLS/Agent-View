@echo off
setlocal

set "AGENT_CONTROLLER_HOME=%~dp0"
if "%AGENT_CONTROLLER_HOME:~-1%"=="\" set "AGENT_CONTROLLER_HOME=%AGENT_CONTROLLER_HOME:~0,-1%"

set "LLAMA_BIN=%AGENT_CONTROLLER_HOME%\llama\llama-server.exe"
set "VISION_MODELS=%AGENT_CONTROLLER_HOME%\vision-models"

if not exist "%LLAMA_BIN%" (
    echo llama-server.exe not found at %LLAMA_BIN%
    exit /b 1
)

start "ui-tars-grounding :8000" "%LLAMA_BIN%" ^
    -m "%VISION_MODELS%\{{VISION_GROUNDING_GGUF}}" ^
    --mmproj "%VISION_MODELS%\{{VISION_GROUNDING_MMPROJ}}" ^
    --host 127.0.0.1 --port 8000 ^
    --n-gpu-layers 99 --ctx-size 4096 --jinja

start "kimi-vl-look :8001" "%LLAMA_BIN%" ^
    -m "%VISION_MODELS%\{{VISION_LOOK_GGUF}}" ^
    --mmproj "%VISION_MODELS%\{{VISION_LOOK_MMPROJ}}" ^
    --host 127.0.0.1 --port 8001 ^
    --n-gpu-layers 99 --ctx-size 4096 --jinja

echo Vision servers launched on :8000 (UI-TARS) and :8001 (Kimi-VL).
echo Close the two console windows to stop them.
