# ComfyUI-AutoSub-QwenASR

面向长视频/教学课程的**纯原生全自动高精度中文字幕** ComfyUI 自定义节点与工作流（支持 Windows / Linux / macOS，**零 WSL 依赖、零端口监听、不污染 ComfyUI 自带环境**）。

针对传统 `Whisper` 在教学视频、伴奏/乐器混音、低电平录音上容易大段漏句、出现“点赞订阅”幻觉以及中英术语识别崩坏的问题，本工作流采用以下全本地流水线：

1. **`1. Video Input (AutoSub)`**：单栏直点弹出系统原生文件选择框，选任意大小（2GB / 20GB+）本地视频均不走 HTTP 上传、不复制文件，`ffmpeg` 流式提取音轨。
2. **`2A. Vocal Separation & Loudnorm`**：`Demucs`（`htdemucs_ft` / `htdemucs`）**自动 10 分钟重叠分段人声分离（支持断点续跑，超长视频内存占用 < 2 GB）**，剥离 BGM 与乐器后再做 `80Hz` 高通 + 动态压缩 + EBU R128（`-16 LUFS`）响度归一。
3. **`2B. Dynamic Slide Glossary (AutoSub)`**：默认 `auto_if_empty`——用户未手填词表时自动对视频抽帧去重，用离线 `RapidOCR`（或可选 VLM API）自动提取画面课件/代码/谱面中的专有名词。
4. **`3. Qwen3-ASR + ForcedAligner`**：在纯人声轨上跑带迟滞保护的 `Silero VAD` 自然意群切分 → `Qwen3-ASR-1.7B` 热词偏置识别 + `Qwen3-ForcedAligner-0.6B` 字级时间戳对齐 + **自动漏句审计补录**。
5. **`4. LLM Proofread (Switch)`**：直接从 ComfyUI `models/LLM/` 下拉选择本地模型（如 `Qwen3-14B-FP8` / `Qwen2.5-7B-Instruct`，纯本地推理无需端口监听/Ollama）进行上下文术语精校与去口吃，同时保留 `basic_clean_only`、`openai_compatible_api` 与 `off` 开关。
6. **`5. Build SRT/ASS/TXT & Soft-Sub MP4`**：字级时间戳精准映射与智能断行，一键输出 `.zh.srt`、`.zh.ass`、带时间戳 `.zh.txt` 文稿，以及 `ffmpeg -c copy` **无损内封软字幕 MP4**。

---

## 模型放置目录

放入 ComfyUI 的 `models/` 目录后，节点会自动下拉识别：

```text
models/
├── asr/
│   ├── Qwen3-ASR-1.7B/
│   └── Qwen3-ForcedAligner-0.6B/
└── LLM/
    └── Qwen3-14B-FP8/          # 或其他 HuggingFace 格式对话模型（如 Qwen2.5-7B-Instruct）
```

> **显存建议**：RTX 4090（24GB）可全本地流畅运行 `htdemucs_ft` + `Qwen3-ASR-1.7B` + `Qwen3-ForcedAligner-0.6B` + `Qwen3-14B-FP8`；12–16GB 显存可将精校 LLM 换成 `Qwen3-8B` 或切到 `basic_clean_only` / `openai_compatible_api`。

---

## 安装与使用

### 1. 安装自定义节点
将本仓库放到 `ComfyUI/custom_nodes/ComfyUI-AutoSub-QwenASR/`。

> 节点本身仅依赖 Python 标准库，**不会改动或降级 ComfyUI Desktop 内置的 `transformers` 等核心依赖**。

### 2. 创建独立后端虚拟环境（推荐 Python 3.12）

**Windows（NVIDIA GPU，使用 `uv`）：**
```powershell
uv venv D:\Comfy-Desktop\AutoSub-venv --python 3.12 --seed
uv pip install --python D:\Comfy-Desktop\AutoSub-venv\Scripts\python.exe --index-url https://download.pytorch.org/whl/cu128 torch torchaudio
uv pip install --python D:\Comfy-Desktop\AutoSub-venv\Scripts\python.exe -r requirements-backend.txt
```

**Linux / macOS：**
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-backend.txt
```

节点会自动查找 `<node_dir>/.venv`、`AutoSub-venv`，也可通过环境变量 `AUTOSUB_PYTHON` 指定任意独立虚拟环境的 Python 路径（以及通过 `AUTOSUB_MODELS_DIR` 指定额外模型目录）。

### 3. 导入工作流
重启 ComfyUI 后，将 [`workflows/AutoSub_Qwen3ASR_Workflow.json`](workflows/AutoSub_Qwen3ASR_Workflow.json) 拖入画布，点击节点 1 顶栏选择任意本地视频，点 **Run** 即可一键生成。
