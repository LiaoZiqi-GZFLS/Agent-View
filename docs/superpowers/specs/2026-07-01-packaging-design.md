# Agent-Controller 打包设计（Packaging Design）

> Date: 2026-07-01
> Status: Approved design, pending spec review → writing-plans
> Author: brainstorming session

## 1. 目标与约束

把处于开发阶段的 Agent-Controller 打包成**成熟、可方便使用的 CLI 应用**，可把整个环境 + 代码搬到目标机直接用。

**已确认的约束（来自需求澄清）：**

1. **分发目标 = 自用 / 少数机器部署。** 目标机可接受 Python/conda，不要求"免 Python 运行时"。
2. **算力档位 = CPU 精简档 + GPU 全量档，两档都要。** 通过安装不同依赖组实现，而非维护两套代码。
3. **外挂范围 = 尽量一起打进去。** 模型权重、Node/npx MCP 运行时、**本地视觉服务（Kimi-VL / UI-TARS）** 全部塞进产物；只有 caption venv（transformers 版本冲突）保持隔离。
4. **平台 = Windows（当前唯一验证平台）。**

**贯穿全程的工程约束（沿用项目既有风格）：**

- 新增能力 best-effort、可开关、绝不拖垮主任务；
- 不把含真实密钥的 `.env` 打进产物（只随包 `.env.example`）；
- 打包脚本只显式 stage 指定文件，绝不 `git add -A`。

## 2. 路线决策

**采用：A（打包地基）+ C（conda-pack 自包含可迁移包），产出 CPU / GPU 双档 zip。**

排除的方案与理由：

- **Docker：** 桌面 GUI 自动化（pyautogui 驱动真实鼠标键盘 + 截屏）无法在容器内跑，直接排除。
- **PyInstaller（B）：** 冻结 GPU 版 paddle/torch + cuDNN native DLL 极其脆弱，正好撞项目已知的 torch/paddle cuDNN `WinError 127` 冲突；且用户接受 Python/conda，无需为"免运行时"付这个代价。
- **conda-pack（C）优势：** 原样搬走**整个已调通的 conda 环境**（含 nvrtc + cudnn 9.9 + modelscope-stub 修复后的 native DLL），换机解压即用，最贴合"GPU 全量 + 尽量打进去"。

分层关系：**A 是永久地基（规范化 pyproject），C 建立在 A 之上做真正的一键分发。**

## 3. 层 A：打包地基（pyproject 规范化）

### 3.1 Console 入口点

`pyproject.toml` 增加：

```toml
[project.scripts]
agent-controller = "agent_controller.cli:main"
```

安装后 `agent-controller "打开计算器"` 即可，替代 `python -m agent_controller.cli`。
（`cli.main` 已返回 `int`，签名兼容 console_scripts。）

### 3.2 依赖分组（optional-dependencies）

把当前挤在一起的 `dependencies` 拆成"最小核心 + 可选组"：

| 分组 | 内容 | 属于哪档 |
|------|------|---------|
| `dependencies`（必装核心） | smolagents, litellm, Pillow, mss, pyautogui, pygetwindow, psutil, pydantic-settings, loguru | 两档 |
| `[ocr-cpu]` | easyocr | CPU 档 |
| `[ocr-gpu]` | paddlepaddle-gpu, nvidia-cudnn-cu12==9.9.*, nvidia-cuda-nvrtc-cu12, paddleocr | GPU 档 |
| `[detect]` | ultralytics, torch, torchvision（OmniParser YOLO） | 按需 |
| `[mcp]` | mcp, playwright, uiautomation | 两档默认 |
| `[web]` | ddgs | 两档默认 |
| `[all-cpu]` | ocr-cpu + mcp + web 聚合 | 打包脚本用 |
| `[all-gpu]` | ocr-gpu + detect + mcp + web 聚合 | 打包脚本用 |
| `[dev]` | pytest, segno（已存在） | 开发 |

**关键取舍：**

- `paddleocr` 从核心 dep **移入 `[ocr-gpu]`**；CPU 档用 easyocr。与 `OCR_BACKEND=auto` 的"GPU paddle → CPU easyocr"降级链一致。
- **`caption`（Florence-2）不进主 env 分组。** 它钉死 `transformers==4.49`，与主 env 现代 transformers（vLLM/llama 生态需要）冲突。方案改为：主代码不直接 import transformers，而是通过 **子进程 worker + 独立 `env-caption/`** 调用 caption，物理隔离两个 Python 环境（见 §3.3）。

### 3.3 caption 子进程 worker（`env-caption/`）

**为什么必须隔离：**

`IconCaptioner` 依赖 `transformers==4.49.0`，而主 conda 环境（GPU 档含 vLLM/llama.cpp 服务端生态）需要现代 `transformers>=4.50`，两者装在一个 env 里 `AutoModelForCausalLM.from_pretrained` 会冲突并可能触发 Florence-2 KV-cache 错误。

**隔离机制：**

- 主进程 `IconCaptioner.caption()` 不再直接 import transformers；改为把待 caption 的图像 crop 写到临时 PNG，然后启动子进程：

  ```
  env-caption\Scripts\python.exe scripts\caption_worker.py
      --image  <tmp.png>
      --bboxes-json "[[l,t,w,h], ...]"
      --weights weights\icon_caption_florence
      --device  cuda|cpu
  ```

- `caption_worker.py` 在自己的进程空间加载 `transformers==4.49.0` 与 Florence-2 权重，推理完成后把结果以 JSON 数组写回 stdout。
- 主进程用 `subprocess.run(..., check=False, timeout=CAPTION_TIMEOUT)` 读取 stdout，失败/超时返回空列表，主任务 best-effort 降级。

**bundle 内目录：**

```
agent-controller-<profile>-win64/
├── env/                  # 主 conda env（无 transformers 4.49）
├── env-caption/          # 独立 venv：requirements-caption.txt + torch
│   └── Scripts/python.exe
├── scripts/caption_worker.py
└── weights/icon_caption_florence/
```

CPU 档若启用 caption 也需要 `env-caption/`（Florence-2 CPU 同样要 transformers 4.49），只是权重本身也可共用；因此 `env-caption/` 是**两档共有的可选组件**。

**`env-caption/` 构建方式：**

```bash
python -m venv env-caption --system-site-packages
env-caption\Scripts\python -m pip install -r requirements-caption.txt
```

`--system-site-packages` 继承主 env 的 Pillow/numpy 等，但 venv 内的 `transformers==4.49.0` 会覆盖主 env 的 transformers，从而实现隔离。

**保留 `requirements.txt`** 作为 core-only 安装路径（不变）。

## 4. 层 C：conda-pack 自包含双档包

### 4.1 产物

构建脚本产出两个 zip：

- `agent-controller-cpu-win64.zip` — opencv 检测 + easyocr + 可选 caption，无 GPU/视觉服务依赖，体积较小（数 GB 级，主要来自 caption 权重）。
- `agent-controller-gpu-win64.zip` — paddle-gpu + cudnn/nvrtc + OmniParser 权重 + **本地视觉服务模型与运行时**，体积**几十 GB 级**（用户已知悉并接受）。

### 4.2 包内目录布局

```
agent-controller-<profile>-win64/
├── agent-controller.cmd          # 主启动器（见 §6）
├── start-vision.cmd              # 仅 GPU 档：启动本地视觉服务
├── env/                          # conda-pack 打出的可迁移 conda 环境
│   ├── python.exe
│   ├── Scripts/conda-unpack.exe  # 首次运行做路径重定位
│   └── ...（本包已 pip install 进此环境）
├── env-caption/                  # 独立 venv：transformers==4.49 + torch
│   └── Scripts/python.exe
├── node/                         # 便携 Node（解压版 node-vXX-win-x64）
│   └── npx.cmd ...
├── npm-cache/                    # 预热的 npx 缓存（open-websearch/firecrawl 包）
├── scripts/                      # 子进程 worker 等打包脚本
│   └── caption_worker.py
├── weights/                      # 仅 GPU 档：OmniParser 权重（预取）
│   └── icon_caption_florence/    # 仅当启用 caption 时需要
├── vision-models/                # 仅 GPU 档：Kimi-VL / UI-TARS GGUF 权重
├── llama/                        # 仅 GPU 档：llama.cpp llama-server.exe 运行时
├── .env.example                  # 随包模板（不含真实密钥）
└── README-bundle.txt             # 目标机使用说明
```

CPU 档省略 `weights/`、`vision-models/`、`llama/`、`start-vision.cmd`，但**可以保留 `env-caption/` + `weights/icon_caption_florence/`** 以支持 `OMNIPARSER_ENABLE_CAPTION=true`（Florence-2 的 transformers 4.49 隔离与 GPU/CPU 无关）。

### 4.3 各"外挂"的打包策略

| 外挂 | 策略 | 离线性 |
|------|------|--------|
| OmniParser 权重 | 构建时 `download_omniparser_weights.py` 预取进 `weights/`，`.env` 指过去 | 完全离线 |
| Node/npx MCP | 便携 Node 进 `node/`，启动器加进 PATH；构建时预热 `npm-cache/` | 包离线，搜索本身需联网（搜索性质，非打包可解） |
| **本地视觉服务（GPU 档）** | GGUF 权重进 `vision-models/`，`llama-server.exe` 进 `llama/`，`start-vision.cmd` 拉起 `:8000`(UI-TARS)/`:8001`(Kimi-VL)，`.env` 指 localhost | 完全离线 |
| **caption venv（两档）** | 独立 `env-caption/` + `scripts/caption_worker.py`；主进程子进程调用 `transformers==4.49`，与主 env 现代 transformers 物理隔离 | 完全离线（启动 caption 时不再联网） |

**本地视觉服务细节：** GPU 档的 `.env.example` 预置 `VISION_BASE_URL=http://localhost:8001/v1`、`GROUNDING_UITARS_BASE_URL=http://localhost:8000/v1`。用户先跑 `start-vision.cmd`（后台起两个 llama-server，Q4 GGUF 共驻 GPU），再跑 `agent-controller.cmd`。主 agent 不强依赖视觉服务在线：服务未起时 `look`/UI-TARS 专家按既有 best-effort 逻辑降级，不崩。

**caption worker 细节：** 主进程 `IconCaptioner` 不再 import transformers；它把 crop 写成临时 PNG，调用 `env-caption\Scripts\python scripts\caption_worker.py` 并把 bboxes 以 JSON 传入。worker 推理后写回 JSON 数组。主进程 `subprocess.run` 设 `check=False` 与超时，任何失败都返回空 captions，不阻断主任务。

## 5. 可迁移性（relocatable）的两个真问题

### 5.1 配置定位

**问题：** `config.py` 现为 `SettingsConfigDict(env_file=".env")`，相对 CWD 加载；解压包双击运行时 CWD 不确定。

**方案：** 引入 `AGENT_CONTROLLER_HOME` 环境变量作为配置根：

- `config.py` 解析 env_file 时优先用 `os.environ["AGENT_CONTROLLER_HOME"]/.env`，未设则回退当前的 `.env`（相对 CWD）——**默认行为逐字节不变**，仅打包场景由启动器注入该变量。
- 启动器 `.cmd` 设 `AGENT_CONTROLLER_HOME=<bundle 根>`，config 从 `bundle/.env` 读。
- 包内只放 `.env.example`；启动器首次运行若 `bundle/.env` 不存在则复制 `.env.example` → `.env`（不含真实密钥，用户填自己的 key）。

### 5.2 conda-pack 路径重定位

conda-pack 生成的环境含硬编码前缀路径，需目标机首次运行执行自带的 `conda-unpack` 修正。

**方案：** 启动器首次运行检测 `bundle/env/.unpacked` 标记文件；不存在则跑 `env\Scripts\conda-unpack.exe` 并落标记，只做一次。

## 6. 启动器（agent-controller.cmd）职责

顺序：

1. `cd` 到 bundle 根，设 `AGENT_CONTROLLER_HOME=%~dp0`。
2. 把 `node\` 加进 `PATH`，设 `npm_config_cache=%~dp0npm-cache`。
3. 若 `env\.unpacked` 不存在 → 跑 `conda-unpack` 并落标记。
4. 若 `.env` 不存在 → 复制 `.env.example`，提示用户填 `LLM_API_KEY`。
5. 用 `env\python.exe -m agent_controller.cli %*` 转发所有参数（等价 `agent-controller <args>`）。

`start-vision.cmd`（GPU 档）：后台起 `llama\llama-server.exe` × 2（指向 `vision-models/` 的两个 GGUF，绑定 `:8000` / `:8001`）。

## 7. 构建工具

- `scripts/build_bundle.py`（或 `.ps1`）：
  1. 从锁定 spec 建 conda 环境（`environment-cpu.yml` / `environment-gpu.yml`）；
  2. `pip install .[all-cpu]` 或 `.[all-gpu]` 进该环境；
  3. 预取权重（GPU 档）、预热 npx 缓存、下载便携 Node、（GPU 档）拉 GGUF + llama-server；
  4. `conda-pack` 打环境 → `env/`；
  5. 组装目录 + 启动器 + `.env.example`；
  6. zip。
- **锁定文件**（`environment-*.yml` 或 pip lock）保证少数机器间可复现。
- 构建脚本显式列出要 stage 的文件，绝不 `git add -A`。

## 8. 目标机使用流程（交付体验）

1. 拷贝 `agent-controller-<profile>-win64.zip` 到目标机，解压。
2. （首次）双击 / 命令行跑 `agent-controller.cmd`：自动 conda-unpack + 生成 `.env`。
3. 编辑 `bundle\.env` 填 `LLM_API_KEY`（及可选视觉服务开关）。
4. GPU 档如需视觉：先跑 `start-vision.cmd`。
5. `agent-controller "打开计算器，计算 1+1"` 或 `agent-controller chat` 进 REPL。

无需 pip、无需联网装依赖（搜索类联网任务除外）。

## 9. 测试策略

- **层 A（可 CI）：** `pip install .[dev]` 后跑 `pytest -m "not integration"`；验证 `agent-controller --help` console 入口可用；验证依赖分组可分别 `pip install .[ocr-cpu]` / `.[mcp]`。
- **config 重定位单测：** 设/不设 `AGENT_CONTROLLER_HOME` 时 env_file 解析路径正确；未设时逐字节等价旧行为。
- **层 C（手动，需目标机）：** 在干净 Windows 机上解压双档包，跑首启流程 + 一个真实任务；GPU 档额外验证 `start-vision.cmd` 起服务 + `look`/UI-TARS grounding 走本地端点。conda-pack 产物体积大、依赖真实 GPU，不进 CI。

## 10. 明确不做（YAGNI / 范围外）

- 不做 Docker / PyInstaller。
- 不做跨平台（Linux/mac）打包——当前仅 Windows 验证。
- **caption 与主 env 不合并**，但**随包附带独立 `env-caption/` + 子进程 worker**——它现在属于打包范围，只是不塞进主 conda env。
- 不做自动更新 / 安装器 UI（自用少数机器，解压即用足够）。
- 不把真实 `.env` / 密钥打进产物。

## 11. 风险与缓解

| 风险 | 缓解 |
|------|------|
| GPU 包体积几十 GB，分发/拷贝慢 | 用户已确认接受；提供 CPU 精简档作为轻量替代 |
| conda-pack 跨机 CUDA 驱动差异 | 目标机需装匹配 NVIDIA 驱动（运行时非打包内容），README-bundle 说明最低驱动版本 |
| 便携 Node 版本 / npx 缓存失效 | 锁定 Node 版本；npx 缓存失效时回退在线 `npx`（best-effort，既有行为） |
| 视觉服务 GGUF 显存不足 | 沿用现有 Q4 共驻方案；服务起不来时 agent best-effort 降级不崩 |
| `AGENT_CONTROLLER_HOME` 改动影响现有开发流 | 未设该变量时逐字节回退旧 `.env` 加载；有单测守护 |

## 12. 实现顺序建议（供 writing-plans 拆解）

1. **层 A 地基**（低风险、独立收益）：console 入口 + 依赖分组 + `requirements.txt` 保持；单测验证入口与分组安装。
2. **config 重定位**：`AGENT_CONTROLLER_HOME` 支持 + 单测（默认行为不变）。
3. **caption 子进程隔离**：新增 `scripts/caption_worker.py`；改造 `IconCaptioner` 不再直接 import transformers，改为调用独立 `env-caption/` 子进程；单测验证 worker 输出 / 失败降级。
4. **启动器与包布局**：`.cmd` 启动器 + `.env.example` 随包逻辑（含 `env-caption/` 目录与 worker 路径）；可先在源码树内模拟目录验证。
5. **构建脚本**：`build_bundle.py` + `environment-*.yml`；先打通 CPU 档（快、无视觉服务），再 GPU 全量档。
6. **文档**：`README-bundle.txt` + 主 README 增"打包与分发"节。
