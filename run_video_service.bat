@echo off
rem ============================================================
rem  独立视频生成服务 (minimax-h3-service)
rem
rem  只借用 ComfyUI 的 python 环境（python_embeded）和模型文件，
rem  不加载 ComfyUI 运行时，也不 import comfy.* / 节点包。
rem  output / cache / input / state 全部落在本项目下的 video_service_data\；
rem  默认端口 8190，主实例 8188 完全不动。
rem
rem  ComfyUI 运行环境：默认取与本项目同级的 ..\comfyui。
rem  装在别处就先改这个环境变量：
rem      set COMFYUI_DIR=D:\ComfyUI
rem  它同时决定：
rem    - 解释器 %COMFYUI_DIR%\python_embeded\python.exe
rem    - 传给服务的 --comfyui-dir（模型 / 分词器都从它推）
rem
rem  常用：
rem    run_video_service.bat                      默认 127.0.0.1:8190，本机每张 CUDA 卡各一个副本
rem    run_video_service.bat --port 8199          换端口
rem    run_video_service.bat --device cpu         无卡自检（probe）用
rem    run_video_service.bat --devices cuda:0,cuda:1  只用这两张（默认=全部可见卡）
rem    run_video_service.bat --data-dir D:\h3svc  换数据目录
rem    run_video_service.bat --dtype float16      bf16 不支持的卡
rem
rem  注意：旧启动参数 --cuda-device / --reserve-vram / --disable-cuda-malloc
rem        是给 ComfyUI 引擎用的，本服务不再接受，传了会直接报错。
rem  注意：和主实例同时跑会各占一份显存；同一组卡上不要同时真出片。
rem ============================================================
chcp 936 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1

rem T10 没有 CUDA memory pool，cudaMallocAsync / expandable_segments 都不能开。
rem H3MG_* 是导演节点权重交换用的，本服务没有那段逻辑，所以不再设置。
set PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.3

if not defined COMFYUI_DIR set "COMFYUI_DIR=%~dp0..\comfyui"
set "PY=%COMFYUI_DIR%\python_embeded\python.exe"
if not exist "%PY%" (
    echo [error] 找不到 ComfyUI 的 python 解释器：%PY%
    echo         先 set COMFYUI_DIR=你的ComfyUI便携包根目录 再运行
    pause
    exit /b 1
)

echo ==========================================================
echo  video service : http://127.0.0.1:8190
echo  project       : %~dp0
echo  data root     : %~dp0video_service_data
echo  comfyui       : %COMFYUI_DIR%
echo  python        : %PY%
echo.
echo  API：POST /v1/generations、GET /v1/generations/{id}、
echo       GET /v1/generations/{id}/events (SSE)、/view、/upload/image
echo  不加载 ComfyUI；启动后可查 /v1/health 里 comfy_modules_loaded 应为 []
echo ==========================================================
echo.

"%PY%" -s "%~dp0video_service.py" --comfyui-dir "%COMFYUI_DIR%" %*

echo.
echo [video service exited with code %ERRORLEVEL%]
pause
