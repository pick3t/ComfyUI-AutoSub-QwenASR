"""WSL2 GPU Worker for ComfyUI-AutoSub-QwenASR.
Invoked via JSON job file so Windows/Unicode paths never suffer argv encoding issues.
Actions:
  - extract_audio: stream-extract audio slice from video with ffmpeg
  - vocal_sep_norm: Demucs htdemucs vocal separation + highpass/compressor/loudnorm (-16 LUFS)
  - transcribe: Silero VAD + Qwen3-ASR-1.7B + Qwen3-ForcedAligner-0.6B + Gap Audit recovery
  - build_and_mux: build SRT/ASS/TXT from aligned chunks + lossless ffmpeg soft-sub MP4 mux
"""
import argparse
import difflib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

SR = 16000
FAST_MODEL_CACHE = Path(os.environ.get("AUTOSUB_FAST_CACHE", str(Path.home() / ".cache" / "autosub_models")))


def _ensure_fast_local_model(model_path_str: str) -> str:
    """Mirror /mnt/* model directories onto native WSL2 ext4 once so safetensors loads in ~6s instead of 6min."""
    if not model_path_str or os.environ.get("AUTOSUB_DISABLE_FAST_CACHE") == "1":
        return model_path_str
    p = Path(model_path_str)
    if not str(p).startswith("/mnt/") or not p.is_dir():
        return model_path_str
    FAST_MODEL_CACHE.mkdir(parents=True, exist_ok=True)
    dst = FAST_MODEL_CACHE / p.name
    src_files = sorted(f for f in p.iterdir() if f.is_file())
    # Check if already mirrored with matching filenames & sizes
    if dst.is_dir():
        ok = True
        for sf in src_files:
            df = dst / sf.name
            if not df.exists() or df.stat().st_size != sf.stat().st_size:
                ok = False
                break
        if ok and src_files:
            return str(dst)
    t0 = time.time()
    print(f"[AutoSub] Caching {p.name} to fast WSL2 ext4 ({dst}) for 50x faster loading...", flush=True)
    dst.mkdir(parents=True, exist_ok=True)
    import shutil
    for sf in src_files:
        df = dst / sf.name
        if not df.exists() or df.stat().st_size != sf.stat().st_size:
            shutil.copy2(sf, df)
    print(f"[AutoSub] Cached {p.name} in {time.time() - t0:.1f}s", flush=True)
    return str(dst)


def run_cmd(cmd):
    print("[AutoSub] +", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, check=True)


def measure_volume(wav_path):
    p = subprocess.run(
        ["ffmpeg", "-v", "info", "-i", str(wav_path), "-af", "volumedetect", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    vals = [l.strip() for l in p.stderr.splitlines() if "mean_volume" in l or "max_volume" in l]
    return " | ".join(vals)


def action_extract_audio(job):
    video = Path(job["video_path"])
    out_wav = Path(job["out_wav"])
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    start_sec = float(job.get("start_sec", 0.0))
    duration_sec = float(job.get("duration_sec", 0.0))
    skip_cached = bool(job.get("skip_if_cached", True))

    if skip_cached and out_wav.exists() and out_wav.stat().st_size > 10000:
        print(f"[AutoSub] Using cached extracted audio: {out_wav}", flush=True)
        return {"wav_path": str(out_wav), "volume": measure_volume(out_wav)}

    cmd = ["ffmpeg", "-v", "error", "-y"]
    if start_sec > 0:
        cmd += ["-ss", f"{start_sec:.3f}"]
    if duration_sec > 0:
        cmd += ["-t", f"{duration_sec:.3f}"]
    cmd += ["-i", str(video), "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", str(out_wav)]
    run_cmd(cmd)
    return {"wav_path": str(out_wav), "volume": measure_volume(out_wav)}


def _separate_vocals_chunked(inp: Path, work_dir: Path, demucs_model: str, skip_cached: bool) -> Path:
    """Run Demucs in 10-minute overlapped chunks so even 3-5 hour videos use < 2GB RAM and support resume."""
    import numpy as np
    import soundfile as sf

    info = sf.info(str(inp))
    sr = info.samplerate
    total_frames = info.frames
    dur_s = total_frames / sr

    chunk_s = 600.0   # 10 minutes per chunk -> ~1.5GB peak RAM even for htdemucs_ft
    pad_s = 4.0       # 4s overlap on each side, trimmed after separation for seamless boundaries

    # Short audio (<= 12 min): single pass directly
    if dur_s <= chunk_s + 120.0:
        demucs_dir = work_dir / "demucs_out"
        vocals_wav = demucs_dir / demucs_model / inp.stem / "vocals.wav"
        if not (skip_cached and vocals_wav.exists() and vocals_wav.stat().st_size > 10000):
            t0 = time.time()
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            run_cmd([
                sys.executable, "-m", "demucs",
                "-n", demucs_model,
                "--two-stems=vocals",
                "-d", "cuda",
                "-o", str(demucs_dir),
                str(inp),
            ])
            print(f"[AutoSub] Demucs done in {time.time() - t0:.1f}s", flush=True)
        if not vocals_wav.exists():
            raise FileNotFoundError(f"Demucs vocals not found: {vocals_wav}")
        return vocals_wav

    # Long audio (> 12 min): overlapped chunked separation with per-chunk resume cache
    chunks_dir = work_dir / f"demucs_chunks_{demucs_model}"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    merged_vocals = chunks_dir / "vocals_merged.wav"
    if skip_cached and merged_vocals.exists() and merged_vocals.stat().st_size > 10000:
        print(f"[AutoSub] Using cached merged Demucs vocals: {merged_vocals}", flush=True)
        return merged_vocals

    chunk_frames = int(chunk_s * sr)
    pad_frames = int(pad_s * sr)
    n_chunks = (total_frames + chunk_frames - 1) // chunk_frames
    print(f"[AutoSub] Long audio ({dur_s/60:.1f} min): running {demucs_model} in {n_chunks} chunks (10 min each, low-RAM mode)", flush=True)

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    trimmed_parts = []
    t_all = time.time()

    for ci in range(n_chunks):
        core_s = ci * chunk_frames
        core_e = min(total_frames, (ci + 1) * chunk_frames)
        read_s = max(0, core_s - pad_frames)
        read_e = min(total_frames, core_e + pad_frames)
        trim_l = core_s - read_s
        trim_len = core_e - core_s

        part_trimmed = chunks_dir / f"part_{ci:03d}_vocals.wav"
        if skip_cached and part_trimmed.exists() and part_trimmed.stat().st_size > 10000:
            print(f"[AutoSub] Chunk {ci+1}/{n_chunks}: cached", flush=True)
            trimmed_parts.append(part_trimmed)
            continue

        part_in = chunks_dir / f"part_{ci:03d}_in.wav"
        data, _ = sf.read(str(inp), start=read_s, stop=read_e, dtype="float32", always_2d=True)
        sf.write(str(part_in), data, sr, subtype="PCM_16")
        del data

        demucs_tmp = chunks_dir / "tmp_out"
        t0 = time.time()
        print(f"[AutoSub] Demucs chunk {ci+1}/{n_chunks} ({core_s/sr/60:.1f}-{core_e/sr/60:.1f} min)...", flush=True)
        run_cmd([
            sys.executable, "-m", "demucs",
            "-n", demucs_model,
            "--two-stems=vocals",
            "-d", "cuda",
            "-o", str(demucs_tmp),
            str(part_in),
        ])
        raw_voc = demucs_tmp / demucs_model / part_in.stem / "vocals.wav"
        if not raw_voc.exists():
            raise FileNotFoundError(f"Missing chunk vocals: {raw_voc}")

        vdata, vsr = sf.read(str(raw_voc), dtype="float32", always_2d=True)
        sliced = vdata[trim_l:trim_l + trim_len]
        sf.write(str(part_trimmed), sliced, vsr, subtype="PCM_16")
        del vdata, sliced

        # Clean temporary input & raw demucs chunk to keep disk tidy
        try:
            part_in.unlink(missing_ok=True)
            import shutil
            shutil.rmtree(demucs_tmp / demucs_model / part_in.stem, ignore_errors=True)
        except Exception:
            pass
        print(f"[AutoSub] Chunk {ci+1}/{n_chunks} done in {time.time() - t0:.1f}s", flush=True)
        trimmed_parts.append(part_trimmed)

    # Concatenate all trimmed vocal chunks losslessly with ffmpeg
    concat_list = chunks_dir / "concat.txt"
    concat_lines = [f"file '{str(p).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'" for p in trimmed_parts]
    concat_list.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")
    run_cmd([
        "ffmpeg", "-v", "error", "-y",
        "-f", "concat", "-safe", "0", "-i", str(concat_list),
        "-c", "copy", str(merged_vocals),
    ])
    print(f"[AutoSub] All {n_chunks} Demucs chunks merged in {time.time() - t_all:.1f}s -> {merged_vocals}", flush=True)
    return merged_vocals


def action_vocal_sep_norm(job):
    inp = Path(job["input_wav"])
    work_dir = Path(job["work_dir"])
    work_dir.mkdir(parents=True, exist_ok=True)
    clean_16k = work_dir / "vocals_clean_16k.wav"
    enable_demucs = bool(job.get("enable_demucs", True))
    demucs_model = job.get("demucs_model", "htdemucs")
    target_lufs = float(job.get("target_lufs", -16.0))
    skip_cached = bool(job.get("skip_if_cached", True))

    if skip_cached and clean_16k.exists() and clean_16k.stat().st_size > 10000:
        print(f"[AutoSub] Using cached clean vocals: {clean_16k}", flush=True)
        return {"vocals_16k": str(clean_16k), "volume": measure_volume(clean_16k)}

    src_for_norm = inp
    raw_vocals_vol = ""
    if enable_demucs:
        vocals_wav = _separate_vocals_chunked(inp, work_dir, demucs_model, skip_cached)
        raw_vocals_vol = measure_volume(vocals_wav)
        src_for_norm = vocals_wav

    af = (
        f"highpass=f=80,"
        f"acompressor=threshold=-28dB:ratio=2.5:attack=10:release=150:makeup=2,"
        f"loudnorm=I={target_lufs:.1f}:TP=-1.5:LRA=11"
    )
    run_cmd([
        "ffmpeg", "-v", "error", "-y",
        "-i", str(src_for_norm),
        "-af", af,
        "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le",
        str(clean_16k),
    ])
    return {
        "vocals_16k": str(clean_16k),
        "raw_vocals_volume": raw_vocals_vol,
        "volume": measure_volume(clean_16k),
    }


def _merge_vad_spans(spans, max_gap_s=1.2, max_chunk_s=32.0):
    if not spans:
        return []
    merged = [{"start": spans[0]["start"], "end": spans[0]["end"]}]
    for sp in spans[1:]:
        cur = merged[-1]
        gap = (sp["start"] - cur["end"]) / SR
        new_dur = (sp["end"] - cur["start"]) / SR
        if gap <= max_gap_s and new_dur <= max_chunk_s:
            cur["end"] = sp["end"]
        else:
            merged.append({"start": sp["start"], "end": sp["end"]})
    return merged


def _split_long_span(audio, start, end, max_s=35.0):
    import numpy as np
    if (end - start) / SR <= max_s:
        return [(start, end)]
    out = []
    cur = start
    target = int(28.0 * SR)
    win = int(4.0 * SR)
    frame = int(0.05 * SR)
    while end - cur > int(max_s * SR):
        search_l = cur + target - win
        search_r = min(end - int(5.0 * SR), cur + target + win)
        best_p, best_e = cur + target, float("inf")
        for p in range(search_l, search_r, frame):
            e = float(np.mean(audio[p:p + frame] ** 2))
            if e < best_e:
                best_e, best_p = e, p
        out.append((cur, best_p))
        cur = best_p
    if end - cur > int(0.2 * SR):
        out.append((cur, end))
    return out


def _extract_timestamps(res, chunk_offset_s):
    items = []
    ts = getattr(res, "time_stamps", None)
    if not ts:
        return items
    seq = getattr(ts, "items", ts)
    for it in seq:
        txt = getattr(it, "text", None)
        st = getattr(it, "start_time", None)
        et = getattr(it, "end_time", None)
        if txt is None and isinstance(it, dict):
            txt = it.get("text", "")
            st = it.get("start_time", it.get("start", 0.0))
            et = it.get("end_time", it.get("end", 0.0))
        if txt is not None:
            items.append({
                "text": str(txt),
                "start": round(chunk_offset_s + float(st), 3),
                "end": round(chunk_offset_s + float(et), 3),
            })
    return items


def _find_uncovered_vad_gaps(vad_spans, chunks_out, offset_s, min_gap_s=1.5):
    covered = []
    for ch in chunks_out:
        if ch["text"].strip():
            if ch["words"]:
                covered.append((ch["words"][0]["start"] - 0.5, ch["words"][-1]["end"] + 0.5))
            else:
                covered.append((ch["start"], ch["end"]))
    covered.sort()
    merged_cov = []
    for cs, ce in covered:
        if merged_cov and cs <= merged_cov[-1][1]:
            merged_cov[-1] = (merged_cov[-1][0], max(merged_cov[-1][1], ce))
        else:
            merged_cov.append((cs, ce))

    gaps = []
    for sp in vad_spans:
        s = offset_s + sp["start"] / SR
        e = offset_s + sp["end"] / SR
        if e - s < min_gap_s:
            continue
        rem = [(s, e)]
        for cs, ce in merged_cov:
            nxt = []
            for rs, re_ in rem:
                if ce <= rs or cs >= re_:
                    nxt.append((rs, re_))
                else:
                    if rs < cs:
                        nxt.append((rs, cs))
                    if ce < re_:
                        nxt.append((ce, re_))
            rem = nxt
        for rs, re_ in rem:
            if re_ - rs >= min_gap_s:
                gaps.append({"start": round(rs, 3), "end": round(re_, 3), "dur": round(re_ - rs, 3)})
    return gaps


def action_transcribe(job):
    import numpy as np
    import soundfile as sf
    import torch
    from silero_vad import load_silero_vad, get_speech_timestamps
    from qwen_asr import Qwen3ASRModel

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    audio_path = Path(job["audio_16k"])
    out_json = Path(job["out_json"])
    out_json.parent.mkdir(parents=True, exist_ok=True)
    skip_cached = bool(job.get("skip_if_cached", False))

    if skip_cached and out_json.exists() and out_json.stat().st_size > 100:
        d = json.loads(out_json.read_text(encoding="utf-8"))
        if not d.get("info", {}).get("partial"):
            print(f"[AutoSub] Using cached transcript: {out_json}", flush=True)
            return {"out_json": str(out_json), "info": d["info"]}

    asr_model = job.get("asr_model") or "Qwen/Qwen3-ASR-1.7B"
    aligner_model = job.get("aligner_model")
    if aligner_model is None or aligner_model == "":
        aligner_model = "Qwen/Qwen3-ForcedAligner-0.6B"
    use_aligner = str(aligner_model).lower() not in ("none", "off", "disable")
    offset_s = float(job.get("offset_s", 0.0))
    language = job.get("language", "Chinese")
    if language in ("", "auto", "Auto"):
        language = None
    context = (job.get("context") or "").strip()
    batch_size = int(job.get("batch_size", 8))
    vad_thr = float(job.get("vad_threshold", 0.35))
    vad_neg = float(job.get("vad_neg_threshold", 0.20))
    min_sil_ms = int(job.get("min_silence_ms", 550))
    enable_gap_audit = bool(job.get("enable_gap_audit", True))

    t0 = time.time()
    audio, sr = sf.read(str(audio_path), dtype="float32")
    assert sr == SR, f"Expected {SR}Hz, got {sr}"
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    dur_s = len(audio) / SR

    vad_model = load_silero_vad()
    raw_spans = get_speech_timestamps(
        torch.from_numpy(audio),
        vad_model,
        sampling_rate=SR,
        threshold=vad_thr,
        neg_threshold=vad_neg,
        min_speech_duration_ms=200,
        min_silence_duration_ms=min_sil_ms,
        speech_pad_ms=350,
    )
    raw_speech_s = sum(sp["end"] - sp["start"] for sp in raw_spans) / SR
    merged = _merge_vad_spans(raw_spans, max_gap_s=1.2, max_chunk_s=32.0)
    chunks = []
    for m in merged:
        chunks.extend(_split_long_span(audio, m["start"], m["end"], max_s=35.0))
    print(f"[AutoSub] VAD: {len(raw_spans)} spans ({raw_speech_s:.1f}s / {dur_s:.1f}s) -> {len(chunks)} chunks", flush=True)

    asr_model = _ensure_fast_local_model(asr_model)
    if use_aligner:
        aligner_model = _ensure_fast_local_model(aligner_model)

    load_kw = dict(
        dtype=torch.bfloat16,
        device_map="cuda:0",
        max_inference_batch_size=batch_size,
        max_new_tokens=512,
    )
    if use_aligner:
        load_kw["forced_aligner"] = aligner_model
        load_kw["forced_aligner_kwargs"] = {"dtype": torch.bfloat16, "device_map": "cuda:0"}
    model = Qwen3ASRModel.from_pretrained(asr_model, **load_kw)

    results_out = []
    t2 = time.time()
    for bi in range(0, len(chunks), batch_size):
        batch = chunks[bi:bi + batch_size]
        wavs = [(audio[cs:ce], SR) for cs, ce in batch]
        res_list = model.transcribe(
            audio=wavs,
            language=[language] * len(batch),
            context=[context] * len(batch) if context else None,
            return_time_stamps=use_aligner,
        )
        for (cs, ce), r in zip(batch, res_list):
            off = offset_s + cs / SR
            words = _extract_timestamps(r, off)
            results_out.append({
                "start": round(off, 3),
                "end": round(offset_s + ce / SR, 3),
                "language": getattr(r, "language", language or ""),
                "text": (r.text or "").strip(),
                "words": words,
            })
        done_n = min(bi + batch_size, len(chunks))
        print(f"[AutoSub] Transcribed {done_n}/{len(chunks)} ({time.time() - t2:.1f}s)", flush=True)
        if done_n % 40 == 0 or done_n == len(chunks):
            out_json.write_text(
                json.dumps({"info": {"partial": True, "done": done_n, "total": len(chunks)}, "chunks": results_out}, ensure_ascii=False),
                encoding="utf-8",
            )

    recovered = []
    active_gaps = []
    if enable_gap_audit:
        gaps = _find_uncovered_vad_gaps(raw_spans, results_out, offset_s, min_gap_s=1.5)
        for g in gaps:
            a = max(0, int((g["start"] - offset_s) * SR))
            b = min(len(audio), int((g["end"] - offset_s) * SR))
            rms_db = float(20 * np.log10(np.sqrt(np.mean(audio[a:b] ** 2)) + 1e-9)) if b > a else -99.0
            g["rms_db"] = round(rms_db, 1)
            if rms_db > -38.0:
                active_gaps.append(g)
        for g in active_gaps:
            cs = max(0, int((g["start"] - offset_s - 0.4) * SR))
            ce = min(len(audio), int((g["end"] - offset_s + 0.4) * SR))
            r = model.transcribe(
                audio=[(audio[cs:ce], SR)],
                language=[None],
                context=[context] if context else None,
                return_time_stamps=use_aligner,
            )[0]
            txt = (r.text or "").strip()
            if txt:
                off = offset_s + cs / SR
                recovered.append({
                    "start": round(off, 3),
                    "end": round(offset_s + ce / SR, 3),
                    "language": getattr(r, "language", ""),
                    "text": txt,
                    "words": _extract_timestamps(r, off),
                    "recovered_gap": True,
                })

    all_chunks = sorted(results_out + recovered, key=lambda x: x["start"])
    total_chars = sum(len(re.sub(r"\s+", "", c["text"])) for c in all_chunks)
    info = {
        "asr_model": asr_model,
        "aligner_model": aligner_model,
        "offset_s": offset_s,
        "duration_s": round(dur_s, 2),
        "vad_speech_s": round(raw_speech_s, 2),
        "chunks": len(all_chunks),
        "total_chars": total_chars,
        "gaps_active": len(active_gaps),
        "gaps_recovered": len(recovered),
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_json.write_text(json.dumps({"info": info, "chunks": all_chunks}, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"out_json": str(out_json), "info": info}


# ---- Subtitle Builder & Lossless Soft-Sub Mux ----
HARD_PUNCT = set("。！？!?；;…")
SOFT_PUNCT = set("，,、：:")
BAD_SPLIT_AFTER = set("的地得个种和跟与是在把被这那")

ASS_HEADER_TMPL = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},{font_size},&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3.0,1.2,2,60,60,46,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _fmt_srt(t):
    ms = int(round(max(0.0, t) * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _fmt_ass(t):
    cs = int(round(max(0.0, t) * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _vlen(s):
    return sum(0.55 if ord(c) < 128 else 1.0 for c in s)


def _map_chars(text, words, seg_s, seg_e):
    raw_chars = []
    for w in (words or []):
        wt = w["text"].strip()
        if not wt:
            continue
        ws, we = float(w["start"]), float(w["end"])
        n = len(wt)
        for i, ch in enumerate(wt):
            raw_chars.append((ch.lower(), ws + (we - ws) * i / n, ws + (we - ws) * (i + 1) / n))
    if not raw_chars:
        n = max(len(text), 1)
        return [(ch, seg_s + (seg_e - seg_s) * i / n, seg_s + (seg_e - seg_s) * (i + 1) / n) for i, ch in enumerate(text)]

    raw_str = "".join(c[0] for c in raw_chars)
    sm = difflib.SequenceMatcher(None, raw_str, text.lower(), autojunk=False)
    out = [None] * len(text)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(j2 - j1):
                out[j1 + k] = (text[j1 + k], raw_chars[i1 + k][1], raw_chars[i1 + k][2])
        elif tag == "replace":
            ts, te = raw_chars[i1][1], raw_chars[i2 - 1][2]
            cnt = j2 - j1
            for k in range(cnt):
                out[j1 + k] = (text[j1 + k], ts + (te - ts) * k / cnt, ts + (te - ts) * (k + 1) / cnt)
        elif tag == "insert":
            tp = raw_chars[i1 - 1][2] if i1 > 0 else raw_chars[0][1]
            tn = raw_chars[i1][1] if i1 < len(raw_chars) else raw_chars[-1][2]
            tn = max(tn, tp)
            cnt = j2 - j1
            for k in range(cnt):
                out[j1 + k] = (text[j1 + k], tp + (tn - tp) * k / cnt, tp + (tn - tp) * (k + 1) / cnt)
    for idx, item in enumerate(out):
        if item is None:
            t = out[idx - 1][2] if idx > 0 and out[idx - 1] else seg_s
            out[idx] = (text[idx], t, t)
    return out


def _split_cues(chars, max_cue_chars=22):
    cues, cur = [], []
    hard_max = max(max_cue_chars + 14, 34)

    def flush():
        nonlocal cur
        while cur and cur[0][0] in " ，,、。；;：:！？!?":
            cur.pop(0)
        while cur and cur[-1][0] in " ，,、。；;：:":
            cur.pop()
        if cur:
            txt = "".join(c[0] for c in cur).strip()
            if txt:
                cues.append({"start": cur[0][1], "end": cur[-1][2], "text": txt})
        cur = []

    for ch, st, et in chars:
        if cur and ch not in (HARD_PUNCT | SOFT_PUNCT) and (st - cur[-1][2]) >= 0.55 and _vlen("".join(c[0] for c in cur)) >= 4:
            flush()
        cur.append((ch, st, et))
        vl = _vlen("".join(c[0] for c in cur))
        if ch in HARD_PUNCT and vl >= 3:
            flush()
        elif ch in SOFT_PUNCT and vl >= 12:
            flush()
        elif vl >= max_cue_chars:
            cut = -1
            for j in range(len(cur) - 1, max(len(cur) - 12, 2), -1):
                if cur[j][0] in SOFT_PUNCT:
                    cut = j + 1
                    break
            if cut == -1:
                for j in range(len(cur) - 1, max(len(cur) - 10, 2), -1):
                    if cur[j][0] == " " and j > 0 and cur[j - 1][0] not in BAD_SPLIT_AFTER:
                        cut = j + 1
                        break
            if cut > 3:
                saved = cur[cut:]
                cur = cur[:cut]
                flush()
                cur = saved
            elif vl >= hard_max:
                cut2 = len(cur)
                while cut2 > 4 and cur[cut2 - 1][0].isascii() and cur[cut2 - 1][0].isalnum():
                    cut2 -= 1
                while cut2 > 4 and cur[cut2 - 1][0] in BAD_SPLIT_AFTER:
                    cut2 -= 1
                if cut2 <= 4:
                    cut2 = len(cur)
                saved = cur[cut2:]
                cur = cur[:cut2]
                flush()
                cur = saved
    flush()
    return cues


def _wrap_line(text, max_line=22):
    text = text.strip()
    if _vlen(text) <= max_line:
        return text
    mid = len(text) / 2
    best = None
    for i in range(3, len(text) - 2):
        if text[i - 1].isascii() and text[i - 1].isalnum() and text[i].isascii() and text[i].isalnum():
            continue
        score = abs(i - mid)
        if text[i - 1] in SOFT_PUNCT:
            score -= 6
        elif text[i - 1] == " ":
            score -= 3
        if text[i - 1] in BAD_SPLIT_AFTER:
            score += 20
        if text[i] in "的了吗呢吧啊呀嘛":
            score += 20
        if best is None or score < best[0]:
            best = (score, i)
    cut = best[1] if best else int(mid)
    return text[:cut].rstrip(" ，,") + "\n" + text[cut:].lstrip(" ，,")


def action_build_and_mux(job):
    data = json.loads(Path(job["transcript_json"]).read_text(encoding="utf-8"))
    out_dir = Path(job["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = job["output_stem"]
    max_line = int(job.get("max_line_chars", 22))
    font_name = job.get("font_name", "Microsoft YaHei")
    font_size = int(job.get("font_size", 64))
    mux_mp4 = bool(job.get("mux_softsub_mp4", True))
    video_path = job.get("video_path", "")
    start_sec = float(job.get("start_sec", 0.0))
    duration_sec = float(job.get("duration_sec", 0.0))

    # If video was sliced with start_sec > 0 AND we're muxing the original unsliced video, keep original timestamps.
    # If input video IS already sliced (start_sec == 0), timestamps start from 0.
    cues = []
    for ch in data["chunks"]:
        if ch.get("skip"):
            continue
        text = (ch.get("text") or "").strip()
        if not text:
            continue
        chars = _map_chars(text, ch.get("words") or [], ch["start"], ch["end"])
        cues.extend(_split_cues(chars, max_cue_chars=max_line))

    merged = []
    for c in cues:
        if merged and (c["start"] - merged[-1]["end"]) <= 0.35:
            comb = merged[-1]["text"] + "，" + c["text"]
            if (_vlen(merged[-1]["text"]) <= 4 or _vlen(c["text"]) <= 4) and _vlen(comb) <= max_line:
                sep = "，" if merged[-1]["text"][-1] not in (HARD_PUNCT | SOFT_PUNCT) else ""
                merged[-1]["text"] = merged[-1]["text"] + sep + c["text"]
                merged[-1]["end"] = max(merged[-1]["end"], c["end"])
                continue
        merged.append(c)
    cues = merged

    for i, c in enumerate(cues):
        nxt = cues[i + 1]["start"] if i + 1 < len(cues) else c["end"] + 2.0
        c["end"] = max(c["end"], min(c["start"] + 0.9, nxt - 0.04))
        c["end"] = min(c["end"], c["start"] + 6.5, nxt - 0.04)
        if c["end"] <= c["start"] + 0.15:
            c["end"] = min(nxt - 0.01, c["start"] + 0.45)

    out_srt = out_dir / f"{stem}.zh.srt"
    out_ass = out_dir / f"{stem}.zh.ass"
    out_txt = out_dir / f"{stem}.zh.txt"

    with open(out_srt, "w", encoding="utf-8") as f:
        for i, c in enumerate(cues, 1):
            f.write(f"{i}\n{_fmt_srt(c['start'])} --> {_fmt_srt(c['end'])}\n{_wrap_line(c['text'], max_line)}\n\n")

    with open(out_ass, "w", encoding="utf-8") as f:
        f.write(ASS_HEADER_TMPL.format(font_name=font_name, font_size=font_size))
        for c in cues:
            body = _wrap_line(c["text"], max_line).replace("\n", "\\N")
            f.write(f"Dialogue: 0,{_fmt_ass(c['start'])},{_fmt_ass(c['end'])},Default,,0,0,0,,{body}\n")

    with open(out_txt, "w", encoding="utf-8") as f:
        for c in cues:
            f.write(f"[{_fmt_srt(c['start'])}] {c['text']}\n")

    out_mp4 = ""
    if mux_mp4 and video_path and Path(video_path).exists():
        out_mp4_path = out_dir / f"{stem}.softsub.mp4"
        # Lossless soft-subtitle mux (mov_text for MP4 compatibility across PotPlayer/VLC/MPC/Windows)
        cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(video_path), "-i", str(out_srt),
               "-map", "0:v", "-map", "0:a", "-map", "1:0",
               "-c:v", "copy", "-c:a", "copy", "-c:s", "mov_text",
               "-metadata:s:s:0", "language=zho", "-metadata:s:s:0", "title=中文",
               "-disposition:s:0", "default",
               str(out_mp4_path)]
        run_cmd(cmd)
        out_mp4 = str(out_mp4_path)

    preview_lines = [f"[{_fmt_srt(c['start'])} --> {_fmt_srt(c['end'])}] {c['text']}" for c in cues[:30]]
    return {
        "srt_path": str(out_srt),
        "ass_path": str(out_ass),
        "txt_path": str(out_txt),
        "mp4_path": out_mp4,
        "cue_count": len(cues),
        "preview": "\n".join(preview_lines),
    }


def _probe_duration(video_path: Path) -> float:
    p = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)],
        capture_output=True, text=True,
    )
    try:
        return max(0.0, float(p.stdout.strip()))
    except Exception:
        return 0.0


def _clean_ocr_terms(lines_with_counts, max_terms=50):
    """Filter OCR noise (tab numbers, timestamps, prose fragments) and rank clean domain terms."""
    candidates = {}
    for raw_line, freq in lines_with_counts.items():
        # Split on common slide separators
        parts = re.split(r"[·•|｜/／、，,;；？?！!]+", raw_line)
        for p in parts:
            t = p.replace("（", "(").replace("）", ")")
            t = re.sub(r"\s+", " ", t).strip(" -:：[]【】'\".,!?！？")
            # Balance parentheses (strip unmatched opening/closing)
            if t.count("(") > t.count(")"):
                t = t + ")" if re.search(r"\([A-Za-z0-9#b+\-]+$", t) else t.rstrip("(")
            elif t.count(")") > t.count("("):
                t = t.lstrip(")")
            t = t.strip(" -:")
            if not t:
                continue
            # Skip dialogue/Q&A sentence fragments or ellipsized UI tab names (e.g. "GT...one")
            if ".." in t or "…" in t:
                continue
            if re.search(r"^(问|答|但|因为|所以|如果|就是)[:：]?", t) or re.search(r"[嘛呢吧吗]$", t) or "：" in t:
                continue
            alnum = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff#b+\-]", "", t)
            if len(alnum) < 2:
                continue
            if re.fullmatch(r"[\d\s\-_.:/%]+", t):
                continue
            digits = sum(c.isdigit() for c in t)
            if digits > 0 and digits / max(len(alnum), 1) > 0.65 and not re.search(r"[A-G](?:maj|min|m|dim|aug|sus|add)?\d", t):
                continue
            cjk = sum("\u4e00" <= c <= "\u9fff" for c in t)
            if cjk > 10 or len(t) > 32:
                continue
            # Deduplicate ignoring spaces & case (e.g. DorianLine vs DORIAN LINE)
            key = re.sub(r"\s+", "", t).lower()
            if key not in candidates:
                candidates[key] = [t, freq]
            else:
                candidates[key][1] += freq
                # Prefer version with natural spacing & mixed case
                cur = candidates[key][0]
                if (" " in t and " " not in cur) or (any(c.islower() for c in t) and cur.isupper()):
                    candidates[key][0] = t

    def score(item):
        term, freq = item
        has_eng = bool(re.search(r"[A-Za-z]{2,}", term))
        has_chord = bool(re.search(r"\b[A-G][b#]?(?:maj|min|m|dim|aug|sus|add)?\d", term))
        return (freq * 2.0) + (2.5 if has_chord else 0.0) + (1.5 if has_eng else 0.0)

    ranked = sorted(candidates.values(), key=score, reverse=True)
    return [t for t, _ in ranked[:max_terms]]


def action_extract_glossary(job):
    import numpy as np
    from PIL import Image

    video = Path(job["video_path"])
    work_dir = Path(job["work_dir"])
    slides_dir = work_dir / "slides_auto"
    slides_dir.mkdir(parents=True, exist_ok=True)
    cache_file = work_dir / "glossary_auto.json"

    engine = job.get("engine", "local_ocr")  # "local_ocr" or "vlm_sheets"
    max_frames = int(job.get("max_frames", 24))
    max_terms = int(job.get("max_terms", 50))
    start_sec = float(job.get("start_sec", 0.0))
    duration_sec = float(job.get("duration_sec", 0.0))
    skip_cached = bool(job.get("skip_if_cached", True))

    if skip_cached and cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if cached.get("engine") == engine and cached.get("max_frames") == max_frames:
            print(f"[AutoSub] Using cached auto glossary ({len(cached.get('terms', []))} terms)", flush=True)
            return cached

    total_dur = _probe_duration(video)
    span = duration_sec if duration_sec > 0 else max(total_dur - start_sec, 10.0)
    n_samples = max(4, min(max_frames, int(span / 10) + 1))
    times = [start_sec + span * (i + 0.5) / n_samples for i in range(n_samples)]

    t0 = time.time()
    frame_paths = []
    for idx, ts in enumerate(times):
        out_jpg = slides_dir / f"kf_{idx:03d}.jpg"
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-ss", f"{ts:.2f}", "-i", str(video),
             "-vframes", "1", "-vf", "scale=1280:-1", "-q:v", "4", str(out_jpg)],
            check=False,
        )
        if out_jpg.exists() and out_jpg.stat().st_size > 1000:
            frame_paths.append(out_jpg)

    # Deduplicate frames using top 75% grayscale thumbnail
    kept = []
    vecs = []
    for fp in frame_paths:
        img = Image.open(fp).convert("L")
        w, h = img.size
        crop = img.crop((0, 0, w, int(h * 0.75))).resize((64, 36))
        v = np.asarray(crop, dtype=np.float32)
        if not vecs or min(float(np.mean(np.abs(v - pv))) for pv in vecs) > 8.0:
            kept.append(fp)
            vecs.append(v)

    print(f"[AutoSub] Sampled {len(frame_paths)} frames -> {len(kept)} unique slides ({time.time() - t0:.1f}s)", flush=True)

    terms = []
    sheet_paths = []
    if engine == "local_ocr":
        from rapidocr_onnxruntime import RapidOCR
        ocr = RapidOCR()
        counts = {}
        for fp in kept:
            res, _ = ocr(str(fp))
            if not res:
                continue
            seen_in_frame = set()
            for item in res:
                text = str(item[1]).strip()
                conf = float(item[2]) if len(item) > 2 else 1.0
                if conf < 0.72 or not text:
                    continue
                if text not in seen_in_frame:
                    counts[text] = counts.get(text, 0) + 1
                    seen_in_frame.add(text)
        terms = _clean_ocr_terms(counts, max_terms=max_terms)
        print(f"[AutoSub] RapidOCR extracted {len(terms)} terms in {time.time() - t0:.1f}s", flush=True)
    else:
        # Build 3x3 contact sheets for VLM API calls
        per_sheet = 9
        for si in range(0, len(kept), per_sheet):
            batch = kept[si:si + per_sheet]
            cols, rows = 3, (len(batch) + 2) // 3
            tw, th = 640, 360
            canvas = Image.new("RGB", (cols * tw, rows * th), (0, 0, 0))
            for k, fp in enumerate(batch):
                im = Image.open(fp).convert("RGB").resize((tw, th))
                canvas.paste(im, ((k % cols) * tw, (k // cols) * th))
            sp = slides_dir / f"vlm_sheet_{si // per_sheet + 1}.jpg"
            canvas.save(sp, quality=85)
            sheet_paths.append(str(sp))

    out = {
        "engine": engine,
        "max_frames": max_frames,
        "sampled_frames": len(frame_paths),
        "unique_slides": len(kept),
        "terms": terms,
        "glossary": ", ".join(terms),
        "sheet_paths": sheet_paths,
    }
    cache_file.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def _basic_clean_worker(text: str, glossary: str) -> str:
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


def action_local_llm_proofread(job):
    """Run direct local HuggingFace LLM inference from ComfyUI models/LLM/ (no server/port needed)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    model_path = Path(job["model_path"])
    if not model_path.exists():
        raise FileNotFoundError(f"Local LLM model not found: {model_path}")

    raw_data = json.loads(Path(job["raw_json"]).read_text(encoding="utf-8"))
    out_json = Path(job["out_json"])
    glossary = job.get("glossary", "")
    system_prompt = job.get("system_prompt", "")
    batch_chunks = int(job.get("batch_chunks", 10))
    chunks = [dict(c) for c in raw_data["chunks"]]

    t0 = time.time()
    fast_path = _ensure_fast_local_model(str(model_path))
    print(f"[AutoSub] Loading local LLM from {fast_path} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(fast_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        fast_path,
        dtype="auto",
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    print(f"[AutoSub] Local LLM loaded in {time.time() - t0:.1f}s", flush=True)

    for i in range(0, len(chunks), batch_chunks):
        sub = chunks[i:i + batch_chunks]
        req_map = {str(i + k): c["text"] for k, c in enumerate(sub)}
        user_msg = f"【领域术语表】\n{glossary}\n\n【待校对 JSON】\n{json.dumps(req_map, ensure_ascii=False, indent=2)}"
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ]
        try:
            try:
                prompt_text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                prompt_text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            inputs = tokenizer([prompt_text], return_tensors="pt").to(model.device)
            with torch.inference_mode():
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=2048,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            new_tokens = gen_ids[0][inputs["input_ids"].shape[1]:]
            content = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            # Strip any <think>...</think> block if present
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
            m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.S)
            json_str = m.group(1) if m else (re.search(r"\{.*\}", content, re.S).group(0) if re.search(r"\{.*\}", content, re.S) else content)
            fixed_map = json.loads(json_str)
            for k, c in enumerate(sub):
                c["raw_text"] = c["text"]
                cand = fixed_map.get(str(i + k))
                c["text"] = cand.strip() if isinstance(cand, str) and cand.strip() else _basic_clean_worker(c["text"], glossary)
            print(f"[AutoSub] Local LLM proofread {min(i + batch_chunks, len(chunks))}/{len(chunks)}", flush=True)
        except Exception as ex:
            print(f"[AutoSub] WARNING: Local LLM batch {i} failed ({ex}), falling back to basic_clean", flush=True)
            for c in sub:
                c["raw_text"] = c["text"]
                c["text"] = _basic_clean_worker(c["text"], glossary)

    del model
    torch.cuda.empty_cache()

    out_data = {"info": dict(raw_data.get("info", {}), proofread_mode=f"local_model:{model_path.name}"), "chunks": chunks}
    out_json.write_text(json.dumps(out_data, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"out_json": str(out_json), "chunks": len(chunks), "elapsed_s": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "action",
        choices=["extract_audio", "vocal_sep_norm", "extract_glossary", "transcribe", "local_llm_proofread", "build_and_mux"],
    )
    ap.add_argument("job_json")
    ap.add_argument("result_json")
    args = ap.parse_args()

    job = json.loads(Path(args.job_json).read_text(encoding="utf-8"))
    fn = {
        "extract_audio": action_extract_audio,
        "vocal_sep_norm": action_vocal_sep_norm,
        "extract_glossary": action_extract_glossary,
        "transcribe": action_transcribe,
        "local_llm_proofread": action_local_llm_proofread,
        "build_and_mux": action_build_and_mux,
    }[args.action]
    res = fn(job)
    Path(args.result_json).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
