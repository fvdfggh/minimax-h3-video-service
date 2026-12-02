# MiniMax-H3 独立视频服务（h3svc）

跑在 ComfyUI 便携包的 Python 解释器上，但**不启动、不导入、不连接 ComfyUI 运行时**的视频生成服务。
它只借用 ComfyUI 目录里的模型文件与 Qwen 分词器；H3 的文本编码、DiT 采样、VAE 编解码、
二采和多段续接全部由 `h3svc` 自己实现，对外提供一套 `/v1/generations` HTTP API。

判断有没有偷偷加载 ComfyUI：`GET /v1/health` 里的 `comfy_modules_loaded` 应为 `[]`。

## 能力

- 流水线：单段 `generate`、多段系列 `series`、显存探针 `probe`、模型映射 `mapping`
- 条件：参考图、参考视频、音频、关键帧（图片 / 视频 / 文本）进条件；视频与音频两路 VAE
- 一采 + 二采：`second_stage: "pair"` 时**每段自己跑一采**，二采可换模型、LoRA、采样器、
  注意力后端；`"direct"` 只跑二采并复用一采 latent
- 段间连续性：把上游尾部 latent 写进下一段头部（`continuity`），可选成品尾中继
- 多卡：每张可见卡一份完整副本，段与段并行；`pipeline_cards` / `pipeline_split` 决定用哪些卡、怎么切
- 结果 / 段 / 编码素材的磁盘缓存、任务事件 SSE、分段与整集导出、上传与取片

## 实现要点

- **DiT 流式上卡**：每个 int8 block 读一次到主机 pinned 内存并打包成一个扁平缓冲；前向时按窗口
  异步 H2D，块 `i` 计算时块 `i+1` 已在搬运（Gen3 x4 实测约 3.0 GB/s，链路即上限）。逐出只把指针
  换回 pinned 视图，不产生 D2H 拷贝。
- **int8_convrot 权重**：DiT 与 VAE 都是 convrot int8；注意力走 Sol SM75 专用内核，视频 VAE
  可选 Sol all-int8 解码。
- **文本编码**：Qwen3-VL-32B int8（W8A8）。`--te-backend pk` 可换成 Qwen3.5-9B donor +
  Plato's Key 仿射投影，速度更快但**只是近似，不与 native 逐位一致**。
- **显存**：块常驻窗口按空闲显存扩大；激活峰值由解析清单求解，star7 分块与窗口联合选择。
- **pinned 回退**：主机内存被策略限制时退回 pageable，并消费 CUDA 线程级错误锁存，
  否则下一次内核启动会把已处理的分配失败误报成“显存不足”。

## 环境

- Windows + NVIDIA 显卡；本机实测 4× Tesla T10（sm75，16 GB）。
- ComfyUI 便携包：需要 `python_embeded\python.exe`、模型目录与 `qwen25_tokenizer`。
  默认取本项目同级的 `..\comfyui`，可用 `--comfyui-dir` 或环境变量 `H3SVC_COMFYUI_DIR` 指定。
- `--dtype auto`：sm80 以下用 fp16，sm80 及以上用 bf16，CPU 用 fp32。

## 模型文件

默认在 `<comfyui-dir>\ComfyUI\models` 下按 ComfyUI 时代的文件名查找，清单见
`h3svc/models/specs.py`：

| 用途 | 目录 | 文件 |
|---|---|---|
| DiT（任选其一） | `unet` | `MiniMax_H3_Ref2VA_pruned_int8_convrot.safetensors`<br>`MiniMax_H3_FL2VA_pruned_int8_convrot.safetensors`<br>`minimax_h3_hybrid_fl2va_ref2va_b20-49-int8.safetensors`<br>`minimax_h3_tiny_17b_fewstep_ref2va_int8_convrot.safetensors` |
| 文本编码 | `text_encoders` | `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` |
| 视频 VAE | `vae` | `minimax_h3_video_vae_int8_convrot (2).safetensors` |
| Sol VAE（可选） | `vae` | `minimax_h3_sol_vae_int8_convrot.safetensors` |
| 音频 VAE | `vae` | `minimax_h3_audio_vae_fp32.safetensors` |
| 3D 放大（可选） | `latent_upscale_models` | `minimax_h3_latent_upscaler_3d_fp16.safetensors` |
| LoRA | `loras` | 按请求里的名字查找；不传时用内置生产默认 |

## 启动

Windows 上直接用 `run_video_service.bat`（GBK 编码，`chcp 936`）：

```bat
run_video_service.bat                            :: 127.0.0.1:8190，每个可见 CUDA 卡一个副本
run_video_service.bat --port 8199                :: 换端口
run_video_service.bat --devices cuda:0,cuda:1    :: 只用指定卡
run_video_service.bat --device cpu               :: 无卡自检（probe）
set COMFYUI_DIR=D:\ComfyUI && run_video_service.bat
```

脚本会先找 `%COMFYUI_DIR%\python_embeded\python.exe`，再执行 `video_service.py`；
`PYTHONIOENCODING` / `PYTHONUTF8` 设为 UTF-8，`PYTORCH_CUDA_ALLOC_CONF` 设了 GC 阈值。

## 命令行参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `--host` / `--port` | `127.0.0.1` / `8190` | 监听地址；环境变量 `H3SVC_HOST` / `H3SVC_PORT` |
| `--data-dir` | 项目内 `video_service_data` | `output/` `cache/` `input/` `state/` 的根 |
| `--comfyui-dir` | 同级 `..\comfyui` | 便携包根目录（含 `python_embeded/` 与 `ComfyUI/`） |
| `--models-dir` / `--tokenizer-dir` | ComfyUI 下对应目录 | 单独覆盖模型 / 分词器位置 |
| `--device` | 所有可见 CUDA 卡 | 单卡：`cuda:N` / `cpu` |
| `--devices` | 空 | 复制型副本列表（`cuda:0,cuda:1`），覆盖 `--device` |
| `--dtype` | `auto` | DiT 计算精度；sm75 用 fp16 |
| `--keep-models` | 关 | 队列空闲后仍保留约 42 GB pinned 主机权重 |
| `--keep-jobs` | `500` | 磁盘保留的已完成任务记录数 |
| `--lora PATH[@STRENGTH]` | 生产默认 | 可重复；`none` 表示不合并 |
| `--cache-max-gb` / `--cache-none` | `20` | 结果与段缓存预算，LRU 淘汰 |
| `--material-cache-entries` / `--material-cache-mb` | `64` / `512` | 编码素材内存缓存 |
| `--vision-cache-items` / `--vision-cache-mb` | `8` / `1024` | ViT 特征缓存 |
| `--te-backend` | `native` | `native`（Qwen3-VL int8）或 `pk`（donor 近似） |
| `--pk-donor` / `--pk-key` / `--pk-donor-tokenizer` / `--pk-sink` | 自动探测 | `pk` 后端所需文件 |

## API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/v1/health` | 存活、设备清单、是否加载了 ComfyUI 模块 |
| GET | `/v1/models` | 可用模型与参数枚举（LoRA、采样器等） |
| GET | `/v1/system/dependencies` | 运行环境依赖视图 |
| POST | `/v1/generations` | 提交任务（`generate` / `series` / `probe` / `mapping`） |
| GET | `/v1/generations` | 任务列表 |
| GET | `/v1/generations/{id}` | 任务状态、进度、产物 |
| POST | `/v1/generations/{id}/cancel` | 取消 |
| GET | `/v1/generations/{id}/events` | 事件回放；`Accept: text/event-stream` 走 SSE |
| GET | `/v1/generations/{id}/files/{name}` | 取产物文件 |
| POST | `/v1/generations/{id}/export` | 导出（分段 / 连段） |
| GET/POST | `/v1/generations/{id}/export/status` | 导出状态 |
| GET/POST | `/v1/generations/{id}/second_sample_status` | 二采状态 |
| GET | `/v1/generations/{id}/exports/{name}` | 取导出文件 |
| POST | `/v1/cache/clear` | 清磁盘缓存 |
| POST | `/upload/image`（别名 `/api/upload/image`） | 上传参考图 |
| GET | `/view`（别名 `/api/view`） | 查看已上传素材 |

### 提交示例

```json
{
  "kind": "series",
  "model": "<模型 id>",
  "width": 864,
  "height": 480,
  "num_frames": 121,
  "fps": 24,
  "seed": 42,
  "steps": 6,
  "guidance": 1.0,
  "sampler": "euler",
  "scheduler": "simple",
  "ref_image_size": 1024,
  "loras": [{"name": "pika.safetensors", "strength": 0.75}],
  "second_stage": "pair",
  "second": {
    "model": "same",
    "sampler": "",
    "loras": [{"name": "other.safetensors", "strength": 0.6}],
    "attention_backend": ""
  },
  "pass2": {"seed": 42, "sigmas": []},
  "upscale": {},
  "pipeline_cards": [0, 1, 3],
  "pipeline_split": "auto",
  "scope": "my-film",
  "continuity": true,
  "segments": [
    {
      "prompt": "<六段式提示词>",
      "num_frames": 121,
      "continuity": false,
      "references": [{"name": "Picture1.png", "subfolder": "shared_params"}]
    }
  ]
}
```

单段把 `kind` 换成 `generate` 并去掉 `segments` 即可。二采只想要不同权重时，
`second` 里填另一套模型 / LoRA / 采样器；只要二采时用 `second_stage: "direct"`。

## 数据目录

```
video_service_data/
  output/          成片、分段视频
  cache/           结果 / 段 / 编码素材缓存（默认 20 GB，LRU）
  input/           上传的参考图等
  state/
    jobs/          任务记录（默认保留 500 条）
    events/        事件日志（SSE 回放）
```

## 目录结构

```
video_service.py      入口（调 h3svc.__main__）
run_video_service.bat Windows 启动脚本
h3svc/
  api.py              aiohttp 路由与请求解析
  jobs.py             任务队列、取消、事件
  chain.py            多段链式调度
  continuity.py       段间续接（尾 latent 写入下一段头部）
  slots.py            按段位查找一采 latent
  diskcache.py        结果 / 段缓存与 LRU
  models/             DiT / TE / VAE 加载、int8 映射、流式卸载、副本池
  pipelines/          generate / series / probe / mapping
  kernels/            Sol SM75 内核（含 NOTICE）
```

## 许可

Sol SM75 内核的第三方声明见 `h3svc/kernels/NOTICE.md`。
