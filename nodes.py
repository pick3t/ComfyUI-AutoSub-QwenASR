"""ComfyUI Custom Nodes for AutoSub-QwenASR.
Runs inside ComfyUI Desktop (Windows Python 3.13) with ZERO extra pip dependencies
by delegating GPU audio/ASR tasks cleanly to the verified WSL2 Ubuntu-24.04 backend.
"""
import base64
import json
import os
import re
import subprocess
import sys
import urllib.request
import urllib.error
import uuid
from pathlib import Path

try:
    import folder_paths
except ImportError:
    folder_paths = None

try:
    from server import PromptServer
    from aiohttp import web
except ImportError:
    PromptServer = None
    web = None

WSL_DISTRO = os.environ.get("AUTOSUB_WSL_DISTRO", "Ubuntu-24.04")
WSL_PYTHON = os.environ.get("AUTOSUB_WSL_PYTHON", "/home/pick3t/Guitar/work_v2/.venv/bin/python")
NODE_DIR = Path(__file__).resolve().parent
WORKER_FILE = NODE_DIR / "wsl_worker.py"

DEFAULT_GLOSSARY = ""

DEFAULT_PROOFREAD_PROMPT = (
    "你是专业的中文教学课程字幕精校编辑。请结合上下文和给定的【领域术语表】，对下面按编号排列的语音识别文本逐条校对：\n"
    "1. 重点修正语音识别造成的同音/谐音错词，尤其是把英文术语或专业词误听成中文谐音的情况（请积极对照【领域术语表】还原，例如把 Zone 误听成“纵/宗/颂”、把唱名/音名/和弦名误听成普通汉字等），并规范英文术语大小写；\n"
    "2. 顺滑明显口吃和卡壳重复词（如“你你你”→“你”、“就就就就”→“就”、“这这些这些”→“这些”、“在在呃”→“在”、“啊啊”→“啊”），保留讲师自然流畅的口语风格；\n"
    "3. 严禁删减有意义的句子或信息、严禁合并或拆分编号、严禁改写原意；\n"
    "4. 只输出严格的 JSON 对象，键为输入中的字符串编号（如 \"0\", \"1\"），值为校对后的文本，不要输出任何额外说明。"
)


def is_windows():
    return os.name == "nt"


def win_to_wsl(path_str: str) -> str:
    p = str(path_str).strip().strip('"').strip("'")
    if not p:
        return ""
    if p.startswith("/"):
        return p
    # Handle \\wsl.localhost\Ubuntu-24.04\... or \\wsl$\Ubuntu-24.04\...
    m_wsl = re.match(r"^[\\/]{2}(?:wsl\.localhost|wsl\$)[\\/][^\\/]+([\\/].*)$", p, re.I)
    if m_wsl:
        return m_wsl.group(1).replace("\\", "/")
    # Handle drive letter D:\foo\bar -> /mnt/d/foo/bar
    m_drv = re.match(r"^([A-Za-z]):[\\/](.*)$", p)
    if m_drv:
        drv = m_drv.group(1).lower()
        rest = m_drv.group(2).replace("\\", "/")
        return f"/mnt/{drv}/{rest}"
    return p.replace("\\", "/")


def wsl_to_win(path_str: str) -> str:
    p = str(path_str).strip()
    if not p:
        return ""
    if not is_windows():
        return p
    m_mnt = re.match(r"^/mnt/([a-zA-Z])/(.*)$", p)
    if m_mnt:
        drv = m_mnt.group(1).upper()
        rest = m_mnt.group(2).replace("/", "\\")
        return f"{drv}:\\{rest}"
    if p.startswith("/"):
        return f"\\\\wsl.localhost\\{WSL_DISTRO}" + p.replace("/", "\\")
    return p


def get_base_output_dir() -> Path:
    if folder_paths is not None:
        return Path(folder_paths.get_output_directory())
    return Path.cwd() / "output"


LLM_EMPTY_PLACEHOLDER = "(请将 HuggingFace 模型文件夹放入 models/LLM/)"


def _get_model_roots() -> list:
    roots = []
    if folder_paths is not None:
        if hasattr(folder_paths, "models_dir") and folder_paths.models_dir:
            roots.append(Path(folder_paths.models_dir))
        try:
            for cp in folder_paths.get_folder_paths("checkpoints"):
                roots.append(Path(cp).parent)
        except Exception:
            pass
    # Also include ComfyUI Desktop shared models dir explicitly
    if is_windows():
        roots.append(Path(r"D:\Comfy-Desktop\ComfyUI-Shared\models"))
    else:
        roots.append(Path("/mnt/d/Comfy-Desktop/ComfyUI-Shared/models"))
    dedup = []
    seen = set()
    for r in roots:
        key = str(r).lower()
        if key not in seen and r.exists():
            seen.add(key)
            dedup.append(r)
    return dedup


def _list_model_dirs(subdir: str, include_fn=None, prefer_substr: str = "", extra_choices=None) -> list:
    found = {}
    for root in _get_model_roots():
        d = root / subdir
        if not d.is_dir():
            continue
        for entry in sorted(d.iterdir()):
            if entry.is_dir() and (entry / "config.json").exists():
                name = entry.name
                if include_fn is None or include_fn(name):
                    found.setdefault(name, entry)
    names = sorted(found.keys())
    if prefer_substr:
        pref = [n for n in names if prefer_substr.lower() in n.lower()]
        rest = [n for n in names if n not in pref]
        names = pref + rest
    if extra_choices:
        for ec in extra_choices:
            if ec not in names:
                names.append(ec)
    return names


def _resolve_model_dir(subdir: str, choice: str) -> str:
    if not choice or choice == LLM_EMPTY_PLACEHOLDER or choice.lower() in ("none", "off"):
        return ""
    for root in _get_model_roots():
        cand = root / subdir / choice
        if cand.is_dir():
            return str(cand)
    if Path(choice).exists():
        return choice
    return ""


def resolve_input_video(video_path: str) -> str:
    p = video_path.strip().strip('"').strip("'")
    if not p:
        raise ValueError("video_path 不能为空")
    # Direct absolute path (Windows or WSL)
    if p.startswith("/") or re.match(r"^[A-Za-z]:[\\/]", p) or p.startswith("\\\\"):
        return p
    # Check ComfyUI input directory
    if folder_paths is not None:
        cand = Path(folder_paths.get_input_directory()) / p
        if cand.exists():
            return str(cand)
    cand2 = Path(p)
    if cand2.exists():
        return str(cand2.resolve())
    raise FileNotFoundError(f"找不到视频文件: {p}（请填完整路径，或放入 ComfyUI/input 目录）")


def run_worker_action(action: str, job_payload: dict, work_dir_host: Path) -> dict:
    jobs_dir = work_dir_host / "_jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    uid = uuid.uuid4().hex[:8]
    job_file = jobs_dir / f"{action}_{uid}_in.json"
    res_file = jobs_dir / f"{action}_{uid}_out.json"

    job_file.write_text(json.dumps(job_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if is_windows():
        cmd = [
            "wsl.exe", "-d", WSL_DISTRO, "--",
            WSL_PYTHON,
            win_to_wsl(str(WORKER_FILE)),
            action,
            win_to_wsl(str(job_file)),
            win_to_wsl(str(res_file)),
        ]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    else:
        py = WSL_PYTHON if Path(WSL_PYTHON).exists() else sys.executable
        cmd = [py, str(WORKER_FILE), action, str(job_file), str(res_file)]
        creationflags = 0

    print(f"[AutoSub] Running action={action} ...", flush=True)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=creationflags,
    )
    log_tail = []
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip("\r\n")
        print(line, flush=True)
        log_tail.append(line)
        if len(log_tail) > 40:
            log_tail.pop(0)
    ret = proc.wait()
    if ret != 0 or not res_file.exists():
        raise RuntimeError(f"AutoSub worker failed (action={action}, exit={ret}):\n" + "\n".join(log_tail[-15:]))
    return json.loads(res_file.read_text(encoding="utf-8"))


# ---- Node 1: Video Input & Stream Audio Extract ----
VIDEO_AUDIO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".m4v", ".ts", ".mp3", ".wav", ".m4a", ".flac"}


def _list_input_videos():
    files = []
    if folder_paths is not None:
        input_dir = folder_paths.get_input_directory()
        if os.path.isdir(input_dir):
            for root, _, fnames in os.walk(input_dir):
                for fn in fnames:
                    if Path(fn).suffix.lower() in VIDEO_AUDIO_EXTS:
                        rel = os.path.relpath(os.path.join(root, fn), input_dir).replace("\\", "/")
                        files.append(rel)
    files = sorted(files) or ["pilot_5min.mp4"]
    if "pilot_5min.mp4" in files:
        files.remove("pilot_5min.mp4")
        files.insert(0, "pilot_5min.mp4")
    return files


class AutoSubVideoInput:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video": (_list_input_videos(), {
                    "tooltip": "从 ComfyUI input/ 目录选择视频；超大视频请点下方 Browse Local Video 按钮直接选本地文件（不走 100MB 上传限制）",
                }),
                "output_subdir": ("STRING", {"default": "autosub", "multiline": False}),
                "start_sec": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 86400.0, "step": 1.0}),
                "duration_sec": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 86400.0, "step": 1.0,
                    "tooltip": "0 表示处理整部视频；填 330 可只测前 5.5 分钟",
                }),
                "skip_if_cached": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "custom_video_path": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "点下方 Browse Local Video 按钮选择任意大小本地视频（2GB/20GB 无限制且不复制），留空则使用上面 input 下拉框",
                }),
            },
        }

    RETURN_TYPES = ("AUTOSUB_JOB", "STRING")
    RETURN_NAMES = ("job", "status_text")
    FUNCTION = "run"
    CATEGORY = "AutoSub/Qwen3-ASR"

    @classmethod
    def IS_CHANGED(cls, video, output_subdir, start_sec, duration_sec, skip_if_cached, custom_video_path=""):
        target = custom_video_path.strip() if custom_video_path and custom_video_path.strip() else video
        try:
            p = resolve_input_video(target)
            if os.path.exists(p):
                return f"{p}:{os.path.getmtime(p)}:{start_sec}:{duration_sec}"
        except Exception:
            pass
        return f"{target}:{start_sec}:{duration_sec}"

    @classmethod
    def VALIDATE_INPUTS(cls, video="", custom_video_path="", **kwargs):
        if custom_video_path and custom_video_path.strip():
            return True
        if folder_paths is not None and video:
            if folder_paths.exists_annotated_filepath(video):
                return True
            cand = Path(folder_paths.get_input_directory()) / video
            if cand.exists():
                return True
        return True

    def run(self, video, output_subdir, start_sec, duration_sec, skip_if_cached, custom_video_path=""):
        chosen = custom_video_path.strip() if (custom_video_path and custom_video_path.strip()) else video
        if not custom_video_path.strip() and folder_paths is not None and folder_paths.exists_annotated_filepath(chosen):
            resolved_host = folder_paths.get_annotated_filepath(chosen)
        else:
            resolved_host = resolve_input_video(chosen)
        stem = Path(resolved_host.replace("\\", "/")).stem
        tag = f"_{int(start_sec)}s_{int(duration_sec)}s" if (start_sec > 0 or duration_sec > 0) else ""
        safe_stem = f"{stem}{tag}"

        out_dir_host = get_base_output_dir() / output_subdir / safe_stem
        work_dir_host = out_dir_host / "_work"
        work_dir_host.mkdir(parents=True, exist_ok=True)

        wav_host = work_dir_host / "raw_44k.wav"
        res = run_worker_action(
            "extract_audio",
            {
                "video_path": win_to_wsl(resolved_host),
                "out_wav": win_to_wsl(str(wav_host)),
                "start_sec": start_sec,
                "duration_sec": duration_sec,
                "skip_if_cached": skip_if_cached,
            },
            work_dir_host,
        )

        job = {
            "video_path_host": resolved_host,
            "video_path_wsl": win_to_wsl(resolved_host),
            "output_stem": safe_stem,
            "out_dir_host": str(out_dir_host),
            "out_dir_wsl": win_to_wsl(str(out_dir_host)),
            "work_dir_host": str(work_dir_host),
            "work_dir_wsl": win_to_wsl(str(work_dir_host)),
            "start_sec": start_sec,
            "duration_sec": duration_sec,
            "raw_wav_wsl": res["wav_path"],
        }
        status = f"Video: {resolved_host}\nOutput Dir: {out_dir_host}\nRaw Audio: {res.get('volume', '')}"
        return (job, status)


# ---- Node 2: Vocal Separation (Demucs) & Loudness Normalization ----
class AutoSubVocalSepNorm:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "job": ("AUTOSUB_JOB",),
                "enable_demucs": ("BOOLEAN", {"default": True}),
                "demucs_model": (["htdemucs_ft", "htdemucs"], {"default": "htdemucs_ft"}),
                "target_lufs": ("FLOAT", {"default": -16.0, "min": -24.0, "max": -10.0, "step": 0.5}),
                "skip_if_cached": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("AUTOSUB_JOB", "STRING")
    RETURN_NAMES = ("job", "status_text")
    FUNCTION = "run"
    CATEGORY = "AutoSub/Qwen3-ASR"

    def run(self, job, enable_demucs, demucs_model, target_lufs, skip_if_cached):
        job = dict(job)
        work_dir_host = Path(job["work_dir_host"])
        res = run_worker_action(
            "vocal_sep_norm",
            {
                "input_wav": job["raw_wav_wsl"],
                "work_dir": job["work_dir_wsl"],
                "enable_demucs": enable_demucs,
                "demucs_model": demucs_model,
                "target_lufs": target_lufs,
                "skip_if_cached": skip_if_cached,
            },
            work_dir_host,
        )
        job["vocals_16k_wsl"] = res["vocals_16k"]
        status = (
            f"Demucs: {'ON (' + demucs_model + ')' if enable_demucs else 'OFF'}\n"
            f"Raw Vocals: {res.get('raw_vocals_volume', 'N/A')}\n"
            f"Normalized 16k: {res.get('volume', '')}"
        )
        return (job, status)


# ---- Node 2B: Dynamic Slide Glossary Extractor ----
def _call_vlm_glossary(base_url: str, api_key: str, model: str, sheet_paths_host: list) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    content_parts = [{
        "type": "text",
        "text": (
            "以下是同一部教学视频的抽帧拼图。请提取画面课件、标题、代码、乐谱或板书中出现的"
            "专有名词、英文术语、缩写、和弦/符号、人名/曲名/课程名，去重后只输出一段用英文逗号分隔的术语列表"
            "（最多 50 个最关键术语，不要解释、不要序号）。"
        ),
    }]
    for sp in sheet_paths_host[:3]:
        b64 = base64.b64encode(Path(sp).read_bytes()).decode("ascii")
        content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    payload = {"model": model, "temperature": 0.1, "messages": [{"role": "user", "content": content_parts}]}
    headers = {"Content-Type": "application/json"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=180) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["choices"][0]["message"]["content"].strip()


class AutoSubGlossary:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "job": ("AUTOSUB_JOB",),
                "mode": ([
                    "auto_if_empty",
                    "force_auto_ocr",
                    "force_auto_vlm_api",
                    "from_file",
                    "manual_only",
                ], {"default": "auto_if_empty"}),
                "manual_glossary": ("STRING", {
                    "default": DEFAULT_GLOSSARY,
                    "multiline": True,
                    "tooltip": "当前保留本课默认词表；换新视频时清空此框，auto_if_empty 模式会自动从新视频抽帧提取术语",
                }),
                "glossary_file": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "可选：外部 .txt 词表路径（系列课复用）",
                }),
                "max_frames": ("INT", {"default": 24, "min": 4, "max": 80}),
                "max_terms": ("INT", {"default": 50, "min": 10, "max": 120}),
                "skip_if_cached": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "vlm_api_base_url": ("STRING", {"default": "", "multiline": False}),
                "vlm_api_key": ("STRING", {"default": "", "multiline": False}),
                "vlm_model": ("STRING", {"default": "qwen2.5vl:7b", "multiline": False}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("glossary_text", "status_text")
    FUNCTION = "run"
    CATEGORY = "AutoSub/Qwen3-ASR"

    def run(
        self, job, mode, manual_glossary, glossary_file, max_frames, max_terms, skip_if_cached,
        vlm_api_base_url="", vlm_api_key="", vlm_model="qwen2.5vl:7b"
    ):
        manual = (manual_glossary or "").strip()
        file_txt = ""
        if glossary_file and glossary_file.strip():
            fp = Path(glossary_file.strip().strip('"').strip("'"))
            if fp.exists():
                lines = [l.strip() for l in fp.read_text(encoding="utf-8").splitlines() if l.strip() and not l.strip().startswith("#")]
                file_txt = ", ".join(lines)

        if mode == "manual_only":
            return (manual, f"Mode: manual_only ({len(manual)} chars)")
        if mode == "from_file":
            chosen = file_txt or manual
            return (chosen, f"Mode: from_file ({len(chosen)} chars)")
        if mode == "auto_if_empty":
            if file_txt:
                return (file_txt, f"Mode: auto_if_empty -> used glossary_file ({len(file_txt)} chars)")
            if manual:
                return (manual, f"Mode: auto_if_empty -> used manual_glossary ({len(manual)} chars)")

        # Auto-extract from video keyframes
        work_dir_host = Path(job["work_dir_host"])
        use_vlm = (mode == "force_auto_vlm_api") or (mode == "auto_if_empty" and bool(vlm_api_base_url.strip()))
        engine = "vlm_sheets" if use_vlm else "local_ocr"

        res = run_worker_action(
            "extract_glossary",
            {
                "video_path": job["video_path_wsl"],
                "work_dir": job["work_dir_wsl"],
                "engine": engine,
                "max_frames": max_frames,
                "max_terms": max_terms,
                "start_sec": float(job.get("start_sec", 0.0)),
                "duration_sec": float(job.get("duration_sec", 0.0)),
                "skip_if_cached": skip_if_cached,
            },
            work_dir_host,
        )

        auto_glossary = res.get("glossary", "")
        if use_vlm and res.get("sheet_paths"):
            sheets_host = [wsl_to_win(p) for p in res["sheet_paths"]]
            try:
                auto_glossary = _call_vlm_glossary(vlm_api_base_url, vlm_api_key, vlm_model, sheets_host)
            except Exception as ex:
                print(f"[AutoSub] WARNING: VLM glossary failed ({ex}), falling back to local_ocr", flush=True)
                res_fb = run_worker_action(
                    "extract_glossary",
                    {
                        "video_path": job["video_path_wsl"],
                        "work_dir": job["work_dir_wsl"],
                        "engine": "local_ocr",
                        "max_frames": max_frames,
                        "max_terms": max_terms,
                        "start_sec": float(job.get("start_sec", 0.0)),
                        "duration_sec": float(job.get("duration_sec", 0.0)),
                        "skip_if_cached": False,
                    },
                    work_dir_host,
                )
                auto_glossary = res_fb.get("glossary", "")
                engine = "local_ocr (fallback)"

        # Merge manual terms if force_auto_* was selected alongside manual text
        if mode in ("force_auto_ocr", "force_auto_vlm_api") and manual:
            final_glossary = f"{manual}, {auto_glossary}" if auto_glossary else manual
        else:
            final_glossary = auto_glossary

        status = (
            f"Mode: {mode} | Engine: {engine}\n"
            f"Sampled: {res.get('sampled_frames', 0)} frames -> {res.get('unique_slides', 0)} unique slides\n"
            f"Glossary ({len(final_glossary)} chars): {final_glossary[:180]}"
        )
        return (final_glossary, status)


# ---- Node 3: Qwen3-ASR-1.7B + ForcedAligner-0.6B + Gap Audit ----
class AutoSubQwen3ASR:
    @classmethod
    def INPUT_TYPES(cls):
        asr_choices = _list_model_dirs(
            "asr",
            include_fn=lambda n: "aligner" not in n.lower(),
            prefer_substr="Qwen3-ASR-1.7B",
        ) or ["Qwen3-ASR-1.7B"]
        aligner_choices = _list_model_dirs(
            "asr",
            include_fn=lambda n: "aligner" in n.lower(),
            prefer_substr="Qwen3-ForcedAligner",
            extra_choices=["none"],
        ) or ["Qwen3-ForcedAligner-0.6B", "none"]
        return {
            "required": {
                "job": ("AUTOSUB_JOB",),
                "asr_model": (asr_choices, {"tooltip": "从 ComfyUI models/asr/ 目录选择 ASR 模型"}),
                "aligner_model": (aligner_choices, {"tooltip": "从 ComfyUI models/asr/ 目录选择 ForcedAligner 对齐模型"}),
                "context_glossary": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "可直接连上游 2B. Dynamic Slide Glossary 节点；未连线时可手填或留空",
                }),
                "language": (["Chinese", "Auto", "English"], {"default": "Chinese"}),
                "batch_size": ("INT", {"default": 8, "min": 1, "max": 32}),
                "vad_threshold": ("FLOAT", {"default": 0.35, "min": 0.1, "max": 0.9, "step": 0.05}),
                "vad_neg_threshold": ("FLOAT", {"default": 0.20, "min": 0.05, "max": 0.85, "step": 0.05}),
                "min_silence_ms": ("INT", {"default": 550, "min": 150, "max": 2000, "step": 50}),
                "enable_gap_audit": ("BOOLEAN", {"default": True}),
                "skip_if_cached": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "glossary_in": ("STRING", {"forceInput": True}),
            },
        }

    RETURN_TYPES = ("AUTOSUB_JOB", "STRING", "STRING")
    RETURN_NAMES = ("job", "raw_transcript", "stats_text")
    FUNCTION = "run"
    CATEGORY = "AutoSub/Qwen3-ASR"

    def run(
        self, job, asr_model, aligner_model, context_glossary, language, batch_size,
        vad_threshold, vad_neg_threshold, min_silence_ms, enable_gap_audit, skip_if_cached,
        glossary_in=None,
    ):
        job = dict(job)
        work_dir_host = Path(job["work_dir_host"])
        raw_json_host = work_dir_host / "transcript_raw.json"
        active_glossary = (glossary_in if (glossary_in is not None and glossary_in.strip()) else context_glossary).strip()
        ctx_str = f"这是一节中文教学课程，可能涉及术语：{active_glossary}" if active_glossary else ""

        asr_host = _resolve_model_dir("asr", asr_model)
        aligner_host = "none" if aligner_model == "none" else _resolve_model_dir("asr", aligner_model)

        res = run_worker_action(
            "transcribe",
            {
                "audio_16k": job["vocals_16k_wsl"],
                "out_json": win_to_wsl(str(raw_json_host)),
                "offset_s": float(job.get("start_sec", 0.0)),
                "asr_model": win_to_wsl(asr_host) if asr_host else "",
                "aligner_model": "none" if aligner_host == "none" else (win_to_wsl(aligner_host) if aligner_host else ""),
                "language": language,
                "context": ctx_str,
                "batch_size": batch_size,
                "vad_threshold": vad_threshold,
                "vad_neg_threshold": vad_neg_threshold,
                "min_silence_ms": min_silence_ms,
                "enable_gap_audit": enable_gap_audit,
                "skip_if_cached": skip_if_cached,
            },
            work_dir_host,
        )
        job["raw_json_host"] = str(raw_json_host)
        job["raw_json_wsl"] = res["out_json"]
        job["glossary"] = active_glossary

        data = json.loads(raw_json_host.read_text(encoding="utf-8"))
        lines = [f"[{c['start']:.1f}s] {c['text']}" for c in data["chunks"]]
        info = res.get("info", {})
        stats = (
            f"Duration: {info.get('duration_s', 0)}s | VAD Speech: {info.get('vad_speech_s', 0)}s\n"
            f"Chunks: {info.get('chunks', 0)} | Chars: {info.get('total_chars', 0)}\n"
            f"Gap Audit: active={info.get('gaps_active', 0)}, recovered={info.get('gaps_recovered', 0)}\n"
            f"Elapsed: {info.get('elapsed_s', 0)}s"
        )
        return (job, "\n".join(lines), stats)


# ---- Node 4: Optional LLM Proofread Switch ----
def _basic_clean_text(text: str, glossary: str) -> str:
    t = text.strip()
    # Normalize spaced single-letter acronyms like "O K" -> "OK"
    t = re.sub(r"\bO\s+K\b", "OK", t, flags=re.I)
    # Smooth heavy triple+ character stutters (e.g., 你你你 -> 你, 就就就就 -> 就)
    t = re.sub(r"([你我他它就这那是在的啊嗯呃])\1{2,}", r"\1", t)
    # Normalize English term casing based on glossary entries
    terms = [w.strip() for w in re.split(r"[,，\n]+", glossary or "") if w.strip()]
    eng_terms = sorted({w for w in terms if re.search(r"[A-Za-z]", w) and len(w) >= 3}, key=len, reverse=True)
    for term in eng_terms:
        pat = re.compile(r"(?<![A-Za-z])" + re.escape(term) + r"(?![A-Za-z])", re.I)
        t = pat.sub(term, t)
    # Clean stray spaces around punctuation
    t = re.sub(r"\s+([，。！？；：、])", r"\1", t)
    t = re.sub(r"([，。！？；：、])\s+(?=[\u4e00-\u9fff])", r"\1", t)
    return t.strip()


def _call_openai_compat(base_url: str, api_key: str, model: str, system_prompt: str, user_content: str) -> dict:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    }
    headers = {"Content-Type": "application/json"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=180) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    content = body["choices"][0]["message"]["content"].strip()
    # Strip markdown code fences if present
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.S)
    if m:
        content = m.group(1)
    else:
        m2 = re.search(r"\{.*\}", content, re.S)
        if m2:
            content = m2.group(0)
    return json.loads(content)


class AutoSubLLMProofread:
    @classmethod
    def INPUT_TYPES(cls):
        llm_dirs = _list_model_dirs("LLM", prefer_substr="Qwen3-14B")
        llm_choices = llm_dirs or [LLM_EMPTY_PLACEHOLDER]
        default_mode = "local_model" if llm_dirs else "basic_clean_only"
        return {
            "required": {
                "job": ("AUTOSUB_JOB",),
                "mode": (["local_model", "basic_clean_only", "openai_compatible_api", "off"], {"default": default_mode}),
                "local_llm_model": (llm_choices, {
                    "tooltip": "从 ComfyUI models/LLM/ 目录直接加载本地模型（无需端口监听/Ollama）",
                }),
                "batch_chunks": ("INT", {"default": 10, "min": 1, "max": 30}),
                "system_prompt": ("STRING", {"default": DEFAULT_PROOFREAD_PROMPT, "multiline": True}),
            },
            "optional": {
                "api_base_url": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "仅当 mode=openai_compatible_api 时使用（如 DeepSeek/OpenAI/Gemini/Ollama）",
                }),
                "api_key": ("STRING", {"default": "", "multiline": False}),
                "api_model": ("STRING", {"default": "", "multiline": False}),
                "extra_glossary": ("STRING", {"default": "", "multiline": True}),
            },
        }

    RETURN_TYPES = ("AUTOSUB_JOB", "STRING")
    RETURN_NAMES = ("job", "proofread_text")
    FUNCTION = "run"
    CATEGORY = "AutoSub/Qwen3-ASR"

    def run(
        self, job, mode, local_llm_model, batch_chunks, system_prompt,
        api_base_url="", api_key="", api_model="", extra_glossary="",
    ):
        job = dict(job)
        work_dir_host = Path(job["work_dir_host"])
        raw_data = json.loads(Path(job["raw_json_host"]).read_text(encoding="utf-8"))
        glossary = ", ".join(x for x in [job.get("glossary", ""), extra_glossary] if x.strip())
        out_json_host = work_dir_host / "transcript_proofread.json"

        if mode == "local_model":
            llm_host = _resolve_model_dir("LLM", local_llm_model)
            if not llm_host:
                raise FileNotFoundError(
                    f"未找到本地 LLM 模型 '{local_llm_model}'。请将模型文件夹（含 config.json，如 Qwen2.5-7B-Instruct 或 Qwen3-8B）下载到 "
                    f"ComfyUI-Shared\\models\\LLM\\ 后刷新节点。"
                )
            run_worker_action(
                "local_llm_proofread",
                {
                    "model_path": win_to_wsl(llm_host),
                    "raw_json": job["raw_json_wsl"],
                    "out_json": win_to_wsl(str(out_json_host)),
                    "glossary": glossary,
                    "system_prompt": system_prompt,
                    "batch_chunks": batch_chunks,
                },
                work_dir_host,
            )
            out_data = json.loads(out_json_host.read_text(encoding="utf-8"))
            chunks = out_data["chunks"]
        else:
            chunks = [dict(c) for c in raw_data["chunks"]]
            if mode == "basic_clean_only":
                for c in chunks:
                    c["raw_text"] = c["text"]
                    c["text"] = _basic_clean_text(c["text"], glossary)
            elif mode == "openai_compatible_api":
                if not api_base_url.strip() or not api_model.strip():
                    raise ValueError("mode=openai_compatible_api 时请填写 api_base_url 和 api_model")
                for i in range(0, len(chunks), batch_chunks):
                    sub = chunks[i:i + batch_chunks]
                    req_map = {str(i + k): c["text"] for k, c in enumerate(sub)}
                    user_msg = f"【领域术语表】\n{glossary}\n\n【待校对 JSON】\n{json.dumps(req_map, ensure_ascii=False, indent=2)}"
                    try:
                        fixed_map = _call_openai_compat(api_base_url, api_key, api_model, system_prompt, user_msg)
                        for k, c in enumerate(sub):
                            key = str(i + k)
                            c["raw_text"] = c["text"]
                            cand = fixed_map.get(key)
                            c["text"] = cand.strip() if isinstance(cand, str) and cand.strip() else _basic_clean_text(c["text"], glossary)
                        print(f"[AutoSub] LLM proofread {min(i + batch_chunks, len(chunks))}/{len(chunks)}", flush=True)
                    except Exception as ex:
                        print(f"[AutoSub] WARNING: LLM batch {i} failed ({ex}), falling back to basic_clean", flush=True)
                        for c in sub:
                            c["raw_text"] = c["text"]
                            c["text"] = _basic_clean_text(c["text"], glossary)
            out_data = {"info": dict(raw_data.get("info", {}), proofread_mode=mode), "chunks": chunks}
            out_json_host.write_text(json.dumps(out_data, ensure_ascii=False, indent=2), encoding="utf-8")

        job["proofread_json_host"] = str(out_json_host)
        job["proofread_json_wsl"] = win_to_wsl(str(out_json_host))
        lines = [f"[{c['start']:.1f}s] {c['text']}" for c in chunks]
        return (job, "\n".join(lines))


# ---- Node 5: Build SRT/ASS/TXT & Lossless Soft-Sub MP4 ----
class AutoSubBuildAndMux:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "job": ("AUTOSUB_JOB",),
                "max_line_chars": ("INT", {"default": 22, "min": 12, "max": 36}),
                "font_name": ("STRING", {"default": "Microsoft YaHei", "multiline": False}),
                "font_size": ("INT", {"default": 64, "min": 24, "max": 120}),
                "mux_softsub_mp4": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("srt_path", "ass_path", "txt_path", "mp4_path", "preview_text")
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "AutoSub/Qwen3-ASR"

    def run(self, job, max_line_chars, font_name, font_size, mux_softsub_mp4):
        work_dir_host = Path(job["work_dir_host"])
        transcript_wsl = job.get("proofread_json_wsl") or job["raw_json_wsl"]
        res = run_worker_action(
            "build_and_mux",
            {
                "transcript_json": transcript_wsl,
                "out_dir": job["out_dir_wsl"],
                "output_stem": job["output_stem"],
                "max_line_chars": max_line_chars,
                "font_name": font_name,
                "font_size": font_size,
                "mux_softsub_mp4": mux_softsub_mp4,
                "video_path": job["video_path_wsl"],
                "start_sec": float(job.get("start_sec", 0.0)),
                "duration_sec": float(job.get("duration_sec", 0.0)),
            },
            work_dir_host,
        )
        srt_w = wsl_to_win(res["srt_path"])
        ass_w = wsl_to_win(res["ass_path"])
        txt_w = wsl_to_win(res["txt_path"])
        mp4_w = wsl_to_win(res["mp4_path"]) if res.get("mp4_path") else ""
        summary = (
            f"Done! {res.get('cue_count', 0)} cues\n"
            f"SRT: {srt_w}\nASS: {ass_w}\nTXT: {txt_w}\nMP4: {mp4_w}\n\n"
            f"--- Preview (first 30 cues) ---\n{res.get('preview', '')}"
        )
        return {
            "ui": {"text": [summary]},
            "result": (srt_w, ass_w, txt_w, mp4_w, summary),
        }


def _open_native_video_dialog() -> str:
    """Open OS native file picker and return absolute file path (no upload, no size limit)."""
    if is_windows():
        ps_script = (
            "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$owner = New-Object System.Windows.Forms.Form; "
            "$owner.TopMost = $true; $owner.StartPosition = 'CenterScreen'; "
            "$dlg = New-Object System.Windows.Forms.OpenFileDialog; "
            "$dlg.Title = 'Select Video / Audio File (No Size Limit)'; "
            "$dlg.Filter = 'Video/Audio (*.mp4;*.mkv;*.mov;*.avi;*.webm;*.flv;*.m4v;*.ts;*.wav;*.mp3;*.m4a)|"
            "*.mp4;*.mkv;*.mov;*.avi;*.webm;*.flv;*.m4v;*.ts;*.wav;*.mp3;*.m4a|All Files (*.*)|*.*'; "
            "if ($dlg.ShowDialog($owner) -eq [System.Windows.Forms.DialogResult]::OK) { "
            "  Write-Output $dlg.FileName "
            "}; $owner.Dispose()"
        )
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        p = subprocess.run(
            ["powershell.exe", "-NoProfile", "-STA", "-Command", ps_script],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
        )
        return p.stdout.strip()
    else:
        py_script = (
            "import tkinter as tk; from tkinter import filedialog; "
            "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); "
            "p = filedialog.askopenfilename(title='Select Video / Audio File'); "
            "print(p or '')"
        )
        p = subprocess.run([sys.executable, "-c", py_script], capture_output=True, text=True)
        return p.stdout.strip()


if PromptServer is not None and web is not None:
    import asyncio

    @PromptServer.instance.routes.post("/autosub/pick_video")
    async def autosub_pick_video(request):
        try:
            chosen = await asyncio.to_thread(_open_native_video_dialog)
            return web.json_response({"path": chosen})
        except Exception as ex:
            return web.json_response({"path": "", "error": str(ex)}, status=500)


NODE_CLASS_MAPPINGS = {
    "AutoSubVideoInput": AutoSubVideoInput,
    "AutoSubVocalSepNorm": AutoSubVocalSepNorm,
    "AutoSubGlossary": AutoSubGlossary,
    "AutoSubQwen3ASR": AutoSubQwen3ASR,
    "AutoSubLLMProofread": AutoSubLLMProofread,
    "AutoSubBuildAndMux": AutoSubBuildAndMux,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AutoSubVideoInput": "1. Video Input (AutoSub)",
    "AutoSubVocalSepNorm": "2A. Vocal Separation & Loudnorm",
    "AutoSubGlossary": "2B. Dynamic Slide Glossary (AutoSub)",
    "AutoSubQwen3ASR": "3. Qwen3-ASR + ForcedAligner",
    "AutoSubLLMProofread": "4. LLM Proofread (Switch)",
    "AutoSubBuildAndMux": "5. Build SRT/ASS/TXT & Soft-Sub MP4",
}
