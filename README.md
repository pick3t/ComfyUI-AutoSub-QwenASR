# ComfyUI-AutoSub-QwenASR

面向长视频/教学课程的高精度全自动中文字幕 ComfyUI 自定义节点与工作流。

针对传统 `Whisper` 在教学视频、伴奏/乐器混音、低电平录音上容易大段漏句、出现“点赞订阅”幻觉以及中英术语识别崩坏的问题，本工作流采用以下全本地流水线：

1. **`1. Video Input (AutoSub)`**：原生视频选择器 + 上传按钮（也支持直接填超大视频本地路径免复制），`ffmpeg` 流式提取音轨，95 分钟+ 长视频不爆内存。
2. **`2A. Vocal Separation & Loudnorm`**：`Demucs`（`htdemucs_ft` / `htdemucs`）人声分离剥离 BGM 与乐器，再做 `80Hz` 高通 + 动态压缩 + EBU R128（`-16 LUFS`）响度归一，解决低电平人声漏检。
3. **`2B. Dynamic Slide Glossary (AutoSub)`**：支持 `auto_if_empty`（用户未手填词表时自动对视频抽帧去重，并用离线 `RapidOCR` 或可选 VLM API 提取画面课件/代码/标题中的专有名词）、`force_auto_ocr`、`force_auto_vlm_api`、`from_file`、`manual_only`。
4. **`3. Qwen3-ASR + ForcedAligner`**：在纯人声轨上跑带迟滞保护的 `Silero VAD` 自然意群切分 → `Qwen3-ASR-1.7B` 热词偏置识别 + `Qwen3-ForcedAligner-0.6B` 字级时间戳对齐 + **自动漏句审计补录**。
5. **`4. LLM Proofread (Switch)`**：支持直接从 ComfyUI `models/LLM/` 目录选择本地模型（如 `Qwen3-14B-FP8` / `Qwen2.5-7B-Instruct`，无需端口监听/Ollama）进行上下文术语精校与去口吃，同时保留 `basic_clean_only`、`openai_compatible_api` 与 `off` 开关。
6. **`5. Build SRT/ASS/TXT & Soft-Sub MP4`**：字符级时间戳精准映射与智能断行，一键输出 `.zh.srt`、`.zh.ass`、带时间戳 `.zh.txt` 文稿，以及 `ffmpeg -c copy` **无损内封软字幕 MP4**。

---

## 目录结构与模型放置

将模型放入 ComfyUI 的 `models/` 目录（节点会自动下拉识别）：

```text
models/
├── asr/
│   ├── Qwen3-ASR-1.7B/
│   └── Qwen3-ForcedAligner-0.6B/
└── LLM/
    └── Qwen3-14B-FP8/          # 或其他 HuggingFace 格式对话模型（如 Qwen2.5-7B-Instruct）
```

> **显存建议**：RTX 4090（24GB）可全本地流畅运行 `htdemucs_ft` + `Qwen3-ASR-1.7B` + `Qwen3-ForcedAligner-0.6B` + `Qwen3-14B-FP8`；12–16GB 显存可将精校 LLM 换成 `Qwen3-8B`（或 4-bit/FP8 版本）或切到 `basic_clean_only` / `openai_compatible_api`。

---

## 安装与使用

### 1. 安装自定义节点
将本仓库放到 `ComfyUI/custom_nodes/ComfyUI-AutoSub-QwenASR/`。

> 节点本身仅依赖 Python 标准库，**不会改动或降级 ComfyUI Desktop 内置的 `transformers` 等核心依赖**。

### 2. 配置后端 Python 环境
在独立虚拟环境（Linux 或 Windows WSL2 Ubuntu）中安装后端依赖与 `ffmpeg`：

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-backend.txt
```

在 Windows ComfyUI Desktop 下运行时，可通过环境变量指定 WSL2 发行版与后端 Python 路径（或在 `nodes.py` 顶部修改默认值）：

- `AUTOSUB_WSL_DISTRO`（默认 `Ubuntu-24.04`）
- `AUTOSUB_WSL_PYTHON`（后端 `.venv/bin/python` 路径）
- `AUTOSUB_MODELS_DIR`（可选，额外模型目录）
- `AUTOSUB_DISABLE_FAST_CACHE=1`（可选，关闭 WSL2 自动 ext4 高速模型镜像缓存）

### 3. 导入工作流
重启 ComfyUI 后，将 [`workflows/AutoSub_Qwen3ASR_Workflow.json`](workflows/AutoSub_Qwen3ASR_Workflow.json) 拖入画布，选择视频即可点击 **Run** 一键生成。
