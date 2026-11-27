"""ComfyUI Custom Nodes for AutoSub-QwenASR (100% Pure Native Windows / Linux / macOS — Zero WSL).
Keeps ComfyUI's own Python environment untouched by running heavy GPU tasks in an isolated
local venv (auto-detected at AutoSub-venv or via AUTOSUB_PYTHON).
"""
import base64
import json
import os
import re
import subprocess
import sys
import urllib.request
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

NODE_DIR = Path(__file__).resolve().parent
WORKER_FILE = NODE_DIR / "worker.py"
LLM_EMPTY_PLACEHOLDER = "(请将 HuggingFace 模型文件夹放入 models/LLM/)"

DEFAULT_PROOFREAD_PROMPT = (
    "你是专业的中文教学课程字幕精校编辑。请结合上下文和给定的【领域术语表】，对下面按编号排列的语音识别文本逐条校对：\n"
    "1. 重点修正语音识别造成的同音/谐音错词，尤其是把英文术语或专业词误听成中文谐音的情况（请积极对照【领域术语表】还原，例如把 Zone 误听成“纵/宗/颂”、把唱名/音名/和弦名误听成普通汉字等），并规范英文术语大小写；\n"
    "2. 顺滑明显口吃和卡壳重复词（如“你你你”→“你”、“就就就就”→“就”、“这这些这些”→“这些”、“在在呃”→“在”、“啊啊”→“啊”），保留讲师自然流畅的口语风格；\n"
    "3. 严禁删减有意义的句子或信息、严禁合并或拆分编号、严禁改写原意；\n"
    "4. 只输出严格的 JSON 对象，键为输入中的字符串编号（如 \"0\", \"1\"），值为校对后的文本，不要输出任何额外说明。"
)


def is_windows() -> bool:
    return os.name == "nt"


def get_backend_python() -> str:
    """Locate isolated backend Python venv without polluting ComfyUI's standalone-env."""
    env_py = os.environ.get("AUTOSUB_PYTHON", "").strip()
    if env_py and Path(env_py).exists():
        return env_py

    candidates = []
    if is_windows():
        candidates.extend([
            NODE_DIR / ".venv" / "Scripts" / "python.exe",
            Path(r"D:\Comfy-Desktop\AutoSub-venv\Scripts\python.exe"),
        ])
        # Also look relative to ComfyUI install root (../../.. / AutoSub-venv)
        for p in NODE_DIR.parents:
            cand = p / "AutoSub-venv" / "Scripts" / "python.exe"
            candidates.append(cand)
    else:
        candidates.append(NODE_DIR / ".venv" / "bin" / "python")
        for p in NODE_DIR.parents:
            candidates.append(p / "AutoSub-venv" / "bin" / "python")

    for c in candidates:
        if c.exists():
            return str(c)
    return sys.executable


def get_base_output_dir() -> Path:
    if folder_paths is not None:
        return Path(folder_paths.get_output_directory())
    return Path.cwd() / "output"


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
    extra_dir = os.environ.get("AUTOSUB_MODELS_DIR", "").strip()
    if extra_dir:
        roots.append(Path(extra_dir))
    elif is_windows():
        roots.append(Path(r"D:\Comfy-Desktop\ComfyUI-Shared\models"))

    dedup, seen = [], set()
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
    if Path(p).is_absolute() and Path(p).exists():
        return str(Path(p))
    if folder_paths is not None:
        if folder_paths.exists_annotated_filepath(p):
            return folder_paths.get_annotated_filepath(p)
        cand = Path(folder_paths.get_input_directory()) / p
        if cand.exists():
            return str(cand)
    cand2 = Path(p)
    if cand2.exists():
        return str(cand2.resolve())
    raise FileNotFoundError(f"找不到视频文件: {p}（请点击视频栏选择本地文件）")


def run_worker_action(action: str, job_payload: dict, work_dir: Path) -> dict:
    jobs_dir = work_dir / "_jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    uid = uuid.uuid4().hex[:8]
    job_file = jobs_dir / f"{action}_{uid}_in.json"
    res_file = jobs_dir / f"{action}_{uid}_out.json"

    job_file.write_text(json.dumps(job_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    py = get_backend_python()
    cmd = [py, str(WORKER_FILE), action, str(job_file), str(res_file)]
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if is_windows() else 0

    print(f"[AutoSub] Running native action={action} (python={py}) ...", flush=True)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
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


# ---- Node 1: Video Input (Single Click-to-Browse Bar) ----
class AutoSubVideoInput:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_path": ("STRING", {
                    "default": "pilot_5min.mp4",
                    "multiline": False,
                    "tooltip": "点击此栏直接打开本地文件选择框（无大小限制、不复制视频）",
                }),
                "output_subdir": ("STRING", {"default": "autosub", "multiline": False}),
                "start_sec": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 86400.0, "step": 1.0}),
                "duration_sec": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 86400.0, "step": 1.0,
                    "tooltip": "0 表示处理整部视频；填 330 可只测前 5.5 分钟",
                }),
                "skip_if_cached": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("AUTOSUB_JOB", "STRING")
    RETURN_NAMES = ("job", "status_text")
    FUNCTION = "run"
    CATEGORY = "AutoSub/Qwen3-ASR"

    @classmethod
    def IS_CHANGED(cls, video_path, output_subdir, start_sec, duration_sec, skip_if_cached):
        try:
            p = resolve_input_video(video_path)
            if os.path.exists(p):
                return f"{p}:{os.path.getmtime(p)}:{start_sec}:{duration_sec}"
        except Exception:
            pass
        return f"{video_path}:{start_sec}:{duration_sec}"

    def run(self, video_path, output_subdir, start_sec, duration_sec, skip_if_cached):
        resolved = resolve_input_video(video_path)
        stem = Path(resolved).stem
        tag = f"_{int(start_sec)}s_{int(duration_sec)}s" if (start_sec > 0 or duration_sec > 0) else ""
        safe_stem = f"{stem}{tag}"

        out_dir = get_base_output_dir() / output_subdir / safe_stem
        work_dir = out_dir / "_work"
        work_dir.mkdir(parents=True, exist_ok=True)

        wav_path = work_dir / "raw_44k.wav"
        res = run_worker_action(
            "extract_audio",
            {
                "video_path": resolved,
                "out_wav": str(wav_path),
                "start_sec": start_sec,
                "duration_sec": duration_sec,
                "skip_if_cached": skip_if_cached,
            },
            work_dir,
        )

        job = {
            "video_path": resolved,
            "output_stem": safe_stem,
            "out_dir": str(out_dir),
            "work_dir": str(work_dir),
            "start_sec": start_sec,
            "duration_sec": duration_sec,
            "raw_wav": res["wav_path"],
        }
        status = f"Video: {resolved}\nOutput Dir: {out_dir}\nRaw Audio: {res.get('volume', '')}"
        return (job, status)


# ---- Node 2A: Vocal Separation (Demucs Chunked Low-RAM) & Loudness Norm ----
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
        work_dir = Path(job["work_dir"])
        res = run_worker_action(
            "vocal_sep_norm",
            {
                "input_wav": job["raw_wav"],
                "work_dir": str(work_dir),
                "enable_demucs": enable_demucs,
                "demucs_model": demucs_model,
                "target_lufs": target_lufs,
                "skip_if_cached": skip_if_cached,
            },
            work_dir,
        )
        job["vocals_16k"] = res["vocals_16k"]
        status = (
            f"Demucs: {'ON (' + demucs_model + ')' if enable_demucs else 'OFF'}\n"
            f"Raw Vocals: {res.get('raw_vocals_volume', 'N/A')}\n"
            f"Normalized 16k: {res.get('volume', '')}"
        )
        return (job, status)


# ---- Node 2B: Dynamic Slide Glossary Extractor ----
def _call_vlm_glossary(base_url: str, api_key: str, model: str, sheet_paths: list) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    content_parts = [{
        "type": "text",
        "text": (
            "以下是同一部教学视频的抽帧拼图。请提取画面课件、标题、代码、乐谱或板书中出现的"
            "专有名词、英文术语、缩写、和弦/符号、人名/曲名/课程名，去重后只输出一段用英文逗号分隔的术语列表"
            "（最多 50 个最关键术语，不要解释、不要序号）。"
        ),
    }]
    for sp in sheet_paths[:3]:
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
                    "default": "",
                    "multiline": True,
                    "tooltip": "留空时 auto_if_empty 模式会自动从视频抽帧提取术语；手填则优先使用手填词表",
                }),
                "glossary_file": ("STRING", {"default": "", "multiline": False}),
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
        vlm_api_base_url="", vlm_api_key="", vlm_model="qwen2.5vl:7b",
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

        work_dir = Path(job["work_dir"])
        use_vlm = (mode == "force_auto_vlm_api") or (mode == "auto_if_empty" and bool(vlm_api_base_url.strip()))
        engine = "vlm_sheets" if use_vlm else "local_ocr"

        res = run_worker_action(
            "extract_glossary",
            {
                "video_path": job["video_path"],
                "work_dir": str(work_dir),
                "engine": engine,
                "max_frames": max_frames,
                "max_terms": max_terms,
                "start_sec": float(job.get("start_sec", 0.0)),
                "duration_sec": float(job.get("duration_sec", 0.0)),
                "skip_if_cached": skip_if_cached,
            },
            work_dir,
        )

        auto_glossary = res.get("glossary", "")
        if use_vlm and res.get("sheet_paths"):
            try:
                auto_glossary = _call_vlm_glossary(vlm_api_base_url, vlm_api_key, vlm_model, res["sheet_paths"])
            except Exception as ex:
                print(f"[AutoSub] WARNING: VLM glossary failed ({ex}), falling back to local_ocr", flush=True)
                res_fb = run_worker_action(
                    "extract_glossary",
                    {
                        "video_path": job["video_path"],
                        "work_dir": str(work_dir),
                        "engine": "local_ocr",
                        "max_frames": max_frames,
                        "max_terms": max_terms,
                        "start_sec": float(job.get("start_sec", 0.0)),
                        "duration_sec": float(job.get("duration_sec", 0.0)),
                        "skip_if_cached": False,
                    },
                    work_dir,
                )
                auto_glossary = res_fb.get("glossary", "")
                engine = "local_ocr (fallback)"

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


# ---- Node 3: Qwen3-ASR + ForcedAligner + Gap Audit ----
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
        work_dir = Path(job["work_dir"])
        raw_json = work_dir / "transcript_raw.json"
        active_glossary = (glossary_in if (glossary_in is not None and glossary_in.strip()) else context_glossary).strip()
        ctx_str = f"这是一节中文教学课程，可能涉及术语：{active_glossary}" if active_glossary else ""

        asr_path = _resolve_model_dir("asr", asr_model)
        aligner_path = "none" if aligner_model == "none" else _resolve_model_dir("asr", aligner_model)

        res = run_worker_action(
            "transcribe",
            {
                "audio_16k": job["vocals_16k"],
                "out_json": str(raw_json),
                "offset_s": float(job.get("start_sec", 0.0)),
                "asr_model": asr_path,
                "aligner_model": aligner_path,
                "language": language,
                "context": ctx_str,
                "batch_size": batch_size,
                "vad_threshold": vad_threshold,
                "vad_neg_threshold": vad_neg_threshold,
                "min_silence_ms": min_silence_ms,
                "enable_gap_audit": enable_gap_audit,
                "skip_if_cached": skip_if_cached,
            },
            work_dir,
        )
        job["raw_json"] = str(raw_json)
        job["glossary"] = active_glossary

        data = json.loads(raw_json.read_text(encoding="utf-8"))
        lines = [f"[{c['start']:.1f}s] {c['text']}" for c in data["chunks"]]
        info = res.get("info", {})
        stats = (
            f"Duration: {info.get('duration_s', 0)}s | VAD Speech: {info.get('vad_speech_s', 0)}s\n"
            f"Chunks: {info.get('chunks', 0)} | Chars: {info.get('total_chars', 0)}\n"
            f"Gap Audit: active={info.get('gaps_active', 0)}, recovered={info.get('gaps_recovered', 0)}\n"
            f"Elapsed: {info.get('elapsed_s', 0)}s"
        )
        return (job, "\n".join(lines), stats)


# ---- Node 4: LLM Proofread Switch (Local Model / Basic Clean / API / Off) ----
def _basic_clean_text(text: str, glossary: str) -> str:
    t = text.strip()
    t = re.sub(r"\bO\s+K\b", "OK", t, flags=re.I)
    t = re.sub(r"([你我他它就这那是在的啊嗯呃])\1{2,}", r"\1", t)
    terms = [w.strip() for w in re.split(r"[,，\n]+", glossary or "") if w.strip()]
    eng_terms = sorted({w for w in terms if re.search(r"[A-Za-z]", w) and len(w) >= 3}, key=len, reverse=True)
    for term in eng_terms:
        pat = re.compile(r"(?<![A-Za-z])" + re.escape(term) + r"(?![A-Za-z])", re.I)
        t = pat.sub(term, t)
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
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.S)
    m2 = re.search(r"\{.*\}", content, re.S)
    json_str = m.group(1) if m else (m2.group(0) if m2 else content)
    return json.loads(json_str)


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
                    "tooltip": "从 ComfyUI models/LLM/ 目录直接加载本地模型（纯原生推理，无需端口监听/Ollama）",
                }),
                "batch_chunks": ("INT", {"default": 10, "min": 1, "max": 30}),
                "system_prompt": ("STRING", {"default": DEFAULT_PROOFREAD_PROMPT, "multiline": True}),
            },
            "optional": {
                "api_base_url": ("STRING", {"default": "", "multiline": False}),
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
        work_dir = Path(job["work_dir"])
        raw_data = json.loads(Path(job["raw_json"]).read_text(encoding="utf-8"))
        glossary = ", ".join(x for x in [job.get("glossary", ""), extra_glossary] if x.strip())
        out_json = work_dir / "transcript_proofread.json"

        if mode == "local_model":
            llm_path = _resolve_model_dir("LLM", local_llm_model)
            if not llm_path:
                raise FileNotFoundError(
                    f"未找到本地 LLM 模型 '{local_llm_model}'。请将模型文件夹（含 config.json，如 Qwen3-14B-FP8）放到 models/LLM/ 后重启 ComfyUI。"
                )
            run_worker_action(
                "local_llm_proofread",
                {
                    "model_path": llm_path,
                    "raw_json": job["raw_json"],
                    "out_json": str(out_json),
                    "glossary": glossary,
                    "system_prompt": system_prompt,
                    "batch_chunks": batch_chunks,
                },
                work_dir,
            )
            out_data = json.loads(out_json.read_text(encoding="utf-8"))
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
                            c["raw_text"] = c["text"]
                            cand = fixed_map.get(str(i + k))
                            c["text"] = cand.strip() if isinstance(cand, str) and cand.strip() else _basic_clean_text(c["text"], glossary)
                        print(f"[AutoSub] LLM proofread {min(i + batch_chunks, len(chunks))}/{len(chunks)}", flush=True)
                    except Exception as ex:
                        print(f"[AutoSub] WARNING: LLM batch {i} failed ({ex}), falling back to basic_clean", flush=True)
                        for c in sub:
                            c["raw_text"] = c["text"]
                            c["text"] = _basic_clean_text(c["text"], glossary)
            out_data = {"info": dict(raw_data.get("info", {}), proofread_mode=mode), "chunks": chunks}
            out_json.write_text(json.dumps(out_data, ensure_ascii=False, indent=2), encoding="utf-8")

        job["proofread_json"] = str(out_json)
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
        work_dir = Path(job["work_dir"])
        transcript_json = job.get("proofread_json") or job["raw_json"]
        res = run_worker_action(
            "build_and_mux",
            {
                "transcript_json": transcript_json,
                "out_dir": job["out_dir"],
                "output_stem": job["output_stem"],
                "max_line_chars": max_line_chars,
                "font_name": font_name,
                "font_size": font_size,
                "mux_softsub_mp4": mux_softsub_mp4,
                "video_path": job["video_path"],
            },
            work_dir,
        )
        srt_p = res["srt_path"]
        ass_p = res["ass_path"]
        txt_p = res["txt_path"]
        mp4_p = res.get("mp4_path") or ""
        summary = (
            f"Done! {res.get('cue_count', 0)} cues\n"
            f"SRT: {srt_p}\nASS: {ass_p}\nTXT: {txt_p}\nMP4: {mp4_p}\n\n"
            f"--- Preview (first 30 cues) ---\n{res.get('preview', '')}"
        )
        return {
            "ui": {"text": [summary]},
            "result": (srt_p, ass_p, txt_p, mp4_p, summary),
        }


# ---- Native OS File Picker Route (No Upload / No Size Limit) ----
def _open_native_video_dialog() -> str:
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
