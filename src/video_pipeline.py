import json
import math
import os
import re
import subprocess
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image, ImageOps

from classes.Tts import TTS
from comfyui_client import ComfyUIClient
from config import (
    ROOT_DIR,
    assert_folder_structure,
    get_aspect_ratio,
    get_bgm_volume,
    get_comfyui_base_url,
    get_comfyui_cfg,
    get_comfyui_custom_workflow,
    get_comfyui_negative_prompt,
    get_comfyui_preset,
    get_comfyui_prompt_language,
    get_comfyui_prompt_model,
    get_comfyui_prompt_mode,
    get_comfyui_steps,
    get_enable_ken_burns,
    get_enable_subtitles,
    get_gemini_api_key,
    get_gemini_vision_model,
    get_image_count,
    get_image_fit_mode,
    get_image_provider,
    get_nanobanana2_api_base_url,
    get_nanobanana2_api_key,
    get_nanobanana2_model,
    get_ollama_base_url,
    get_ollama_model,
    get_pexels_api_key,
    get_pixabay_api_key,
    get_script_sentence_length,
    get_tts_provider,
    get_tts_voice,
    get_vision_ollama_model,
    get_vision_provider,
    get_whisper_compute_type,
    get_whisper_device,
    get_whisper_model,
)
from llm_provider import generate_text
from media_providers import (
    fetch_free_stock_image,
    fetch_nanobanana2_image,
    fetch_pexels_image,
    fetch_pixabay_image,
)
from vision_analyzer import analyze_images_for_narration

OUTPUT_DIMENSIONS: Dict[str, Tuple[int, int]] = {
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
    "4:5": (1080, 1350),
}

STOCK_PROVIDERS = {"free_stock", "pexels", "pixabay"}
MAX_VIDEO_MINUTES = 60
MAX_VIDEO_SECONDS = MAX_VIDEO_MINUTES * 60
MAX_IMAGE_COUNT = 360
MAX_SENTENCE_LENGTH = 500

_NVENC_AVAILABLE: Optional[bool] = None


class JobCancelledError(Exception):
    pass


def _has_nvenc() -> bool:
    global _NVENC_AVAILABLE
    if _NVENC_AVAILABLE is not None:
        return _NVENC_AVAILABLE
    try:
        r = subprocess.run(
            [
                "ffmpeg", "-y", "-f", "lavfi",
                "-i", "color=c=black:s=256x256:d=0.2:r=30",
                "-c:v", "h264_nvenc", "-preset", "p4", "-f", "null", "-",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        _NVENC_AVAILABLE = r.returncode == 0
    except Exception:
        _NVENC_AVAILABLE = False
    return _NVENC_AVAILABLE


def _video_codec_args(fast_still: bool = False) -> List[str]:
    if _has_nvenc():
        return ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "22", "-pix_fmt", "yuv420p"]
    args = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p"]
    if fast_still:
        args.extend(["-tune", "stillimage"])
    return args


def _probe_duration(media_path: str) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            media_path,
        ],
        text=True,
    ).strip()
    return max(0.5, float(out))


def _format_srt_ts(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    h = ms // 3600000
    m = (ms % 3600000) // 60000
    s = (ms % 60000) // 1000
    rem = ms % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{rem:03d}"


def _format_ass_ts(seconds: float) -> str:
    cs = max(0, int(round(seconds * 100)))
    h = cs // 360000
    m = (cs % 360000) // 6000
    s = (cs % 6000) // 100
    rem = cs % 100
    return f"{h}:{m:02d}:{s:02d}.{rem:02d}"


def _split_script_chunks(script: str, max_chars: int = 18) -> List[str]:
    raw_parts = re.split(r"([。！？!?\n]+|(?<!\d)\.(?!\d))", script.strip())
    sentences: List[str] = []
    buf = ""
    for part in raw_parts:
        if not part:
            continue
        buf += part
        if re.match(r"^[。！？!?\n.]+$", part):
            cleaned = buf.strip()
            if cleaned:
                sentences.append(cleaned)
            buf = ""
    if buf.strip():
        sentences.append(buf.strip())

    chunks: List[str] = []
    for sent in sentences:
        cjk_count = len(re.findall(r"[\u4e00-\u9fff\u3040-\u30ff]", sent))
        if cjk_count > len(sent) * 0.3:
            sub_parts = re.split(r"[，、；,;]+", sent)
            for sp in sub_parts:
                sp = sp.strip(" 。！？!?")
                if not sp:
                    continue
                while len(sp) > max_chars:
                    chunks.append(sp[:max_chars])
                    sp = sp[max_chars:]
                if sp:
                    chunks.append(sp)
        else:
            words = sent.split()
            line = ""
            for w in words:
                if len(line) + len(w) + 1 > max_chars * 2 and line:
                    chunks.append(line.strip())
                    line = w
                else:
                    line = (line + " " + w).strip()
            if line:
                chunks.append(line.strip())
    return chunks or [script.strip()]


def _write_ass_from_segments(
    segments: List[Tuple[float, float, str]],
    ass_path: str,
    width: int,
    height: int,
) -> str:
    font_size = 58 if height >= 1600 else 44
    margin_v = int(height * 0.14)
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 1
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Noto Sans CJK TC,{font_size},&H0000F2FF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,1,0,1,4,2,2,60,60,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    for start, end, text in segments:
        safe_txt = text.replace("\n", "\\N").replace("{", "(").replace("}", ")")
        lines.append(
            f"Dialogue: 0,{_format_ass_ts(start)},{_format_ass_ts(end)},Default,,0,0,0,,{safe_txt}"
        )
    with open(ass_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return ass_path


def _generate_subtitles_ass(
    audio_path: str,
    script: str,
    duration: float,
    ass_path: str,
    srt_path: str,
    width: int,
    height: int,
    stt_mode: str = "local_whisper",
    log_cb: Optional[Callable[[str], None]] = None,
    cancel_check: Optional[Callable[[], None]] = None,
    timed_blocks: Optional[List[Tuple[float, float, str]]] = None,
) -> Optional[str]:
    segments: List[Tuple[float, float, str]] = []

    if stt_mode == "local_whisper":
        try:
            from faster_whisper import WhisperModel

            if log_cb:
                log_cb(f"正在使用本地 Whisper ({get_whisper_model()}) 進行語音字幕對齊...")
            model = WhisperModel(
                get_whisper_model(),
                device=get_whisper_device(),
                compute_type=get_whisper_compute_type(),
            )
            # Chunk audio in 10-minute (600s) windows so even 1-hour audio stays low-RAM and reports progress
            window_sec = 600.0
            n_windows = max(1, int(math.ceil(duration / window_sec)))
            for w_idx in range(n_windows):
                if cancel_check:
                    cancel_check()
                offset = w_idx * window_sec
                chunk_len = min(window_sec, max(0.5, duration - offset))
                if n_windows > 1 and log_cb:
                    log_cb(f"Whisper 語音對齊第 {w_idx + 1}/{n_windows} 段（{int(offset // 60)}–{int((offset + chunk_len) // 60)} 分）...")
                pcm = subprocess.check_output(
                    [
                        "ffmpeg", "-ss", f"{offset:.3f}", "-t", f"{chunk_len:.3f}",
                        "-i", audio_path, "-f", "f32le", "-ac", "1", "-ar", "16000", "-",
                    ],
                    stderr=subprocess.DEVNULL,
                )
                audio_np = np.frombuffer(pcm, dtype=np.float32)
                if len(audio_np) < 800:
                    continue
                raw_segs, _ = model.transcribe(audio_np, vad_filter=True)
                for seg in raw_segs:
                    txt = str(seg.text).strip()
                    if not txt:
                        continue
                    s0 = offset + seg.start
                    e0 = min(duration, offset + seg.end)
                    sub_chunks = _split_script_chunks(txt, max_chars=16)
                    if len(sub_chunks) == 1:
                        segments.append((s0, e0, sub_chunks[0]))
                    else:
                        total_len = sum(len(c) for c in sub_chunks) or 1
                        cur = s0
                        span = max(0.2, e0 - s0)
                        for c in sub_chunks:
                            dt = span * (len(c) / total_len)
                            segments.append((cur, min(e0, cur + dt), c))
                            cur += dt
        except JobCancelledError:
            raise
        except Exception as e:
            if log_cb:
                log_cb(f"Whisper 字幕辨識失敗 ({e})，自動改用腳本比例對齊字幕。")

    if not segments:
        if timed_blocks:
            for b_start, b_end, b_text in timed_blocks:
                chunks = _split_script_chunks(b_text, max_chars=16)
                total_len = sum(len(c) for c in chunks) or 1
                cur = b_start
                span = max(0.2, b_end - b_start)
                for c in chunks:
                    dt = span * (len(c) / total_len)
                    segments.append((cur, min(b_end, cur + dt), c))
                    cur += dt
        else:
            chunks = _split_script_chunks(script, max_chars=16)
            total_len = sum(len(c) for c in chunks) or 1
            cur = 0.0
            for c in chunks:
                dt = duration * (len(c) / total_len)
                segments.append((cur, min(duration, cur + dt), c))
                cur += dt

    srt_lines: List[str] = []
    for idx, (s, e, txt) in enumerate(segments, start=1):
        srt_lines.append(str(idx))
        srt_lines.append(f"{_format_srt_ts(s)} --> {_format_srt_ts(e)}")
        srt_lines.append(txt)
        srt_lines.append("")
    with open(srt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(srt_lines))

    return _write_ass_from_segments(segments, ass_path, width, height)


def _fit_image(
    src_path: str,
    dst_path: str,
    target_w: int,
    target_h: int,
    fit_mode: str = "white_frame",
) -> None:
    """Fits an image into target_w x target_h.

    - white_frame (default): preserves 100% of the image without cropping, centered on a white
      canvas with a 5% white outer frame on all 4 sides (safe even with Ken Burns 1.08x zoom).
    - black_frame: preserves 100% of the image without cropping on a dark frame canvas.
    - cover: fills the entire frame by center-cropping excess edges.
    """
    mode = (fit_mode or "white_frame").lower()
    with Image.open(src_path) as raw_im:
        im = ImageOps.exif_transpose(raw_im)
        # Composite transparent PNGs cleanly over white/dark background
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            bg_rgb = (11, 15, 23) if mode == "black_frame" else (255, 255, 255)
            rgba = im.convert("RGBA")
            base = Image.new("RGBA", rgba.size, (*bg_rgb, 255))
            im = Image.alpha_composite(base, rgba).convert("RGB")
        else:
            im = im.convert("RGB")

        if mode == "cover":
            src_ratio = im.width / im.height
            tgt_ratio = target_w / target_h
            if src_ratio > tgt_ratio:
                new_h = target_h
                new_w = int(round(new_h * src_ratio))
            else:
                new_w = target_w
                new_h = int(round(new_w / src_ratio))
            im = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
            left = (new_w - target_w) // 2
            top = (new_h - target_h) // 2
            im = im.crop((left, top, left + target_w, top + target_h))
            im.save(dst_path, format="PNG")
            return

        # Zero-crop contain mode with outer frame margin (5% on each side -> inner box 90% x 90%)
        bg_color = (11, 15, 23) if mode == "black_frame" else (255, 255, 255)
        canvas = Image.new("RGB", (target_w, target_h), bg_color)
        margin_x = int(round(target_w * 0.05))
        margin_y = int(round(target_h * 0.05))
        max_w = max(64, target_w - 2 * margin_x)
        max_h = max(64, target_h - 2 * margin_y)

        scale = min(max_w / im.width, max_h / im.height)
        new_w = max(1, int(round(im.width * scale)))
        new_h = max(1, int(round(im.height * scale)))
        resized = im.resize((new_w, new_h), Image.Resampling.LANCZOS)

        offset_x = (target_w - new_w) // 2
        offset_y = (target_h - new_h) // 2
        canvas.paste(resized, (offset_x, offset_y))
        canvas.save(dst_path, format="PNG")


def _extract_json_array(raw_text: str) -> List[str]:
    cleaned = raw_text.replace("```json", "").replace("```", "").strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            for v in parsed.values():
                if isinstance(v, list):
                    return [str(x).strip() for x in v if str(x).strip()]
        if isinstance(parsed, list):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except Exception:
        pass

    match = re.search(r"\[[\s\S]*\]", cleaned)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except Exception:
            pass

    lines = []
    for line in cleaned.splitlines():
        line = re.sub(r"^\s*[\d\-\*\•]+[\.\)\:]?\s*", "", line).strip().strip('"').strip("'")
        if len(line) >= 3:
            lines.append(line)
    return lines


def _is_cjk_language(language: str) -> bool:
    low = (language or "").lower()
    return any(k in low for k in ("中文", "chinese", "日", "japanese", "zh", "ja"))


def _generate_long_form_script(
    topic: str,
    language: str,
    target_minutes: float,
    sentence_length: int,
    ollama_model: str,
    ollama_url: str,
    log_cb: Optional[Callable[[str, int], None]] = None,
    cancel_check: Optional[Callable[[], None]] = None,
) -> str:
    """Generates short or long-form (up to 60 min) spoken scripts using chapter chunking."""
    use_long_mode = target_minutes >= 2.5 or sentence_length > 20

    if not use_long_mode:
        if target_minutes > 0:
            if _is_cjk_language(language):
                target_unit = f"約 {int(target_minutes * 240)} 字（約 {target_minutes:g} 分鐘口播長度）"
            else:
                target_unit = f"about {int(target_minutes * 145)} words (~{target_minutes:g} minute spoken length)"
        else:
            target_unit = f"approximately {sentence_length} concise, punchy spoken sentences"

        prompt = (
            f"Write a compelling spoken narration script for a video about: {topic}\n"
            f"Requirements:\n"
            f"- Language: {language}\n"
            f"- Target length: {target_unit}.\n"
            f"- Start directly with a strong hook (no 'welcome to this video').\n"
            f"- Plain spoken narration ONLY. No markdown, no titles, no speaker labels, no stage directions.\n"
        )
        script = generate_text(prompt, model_name=ollama_model, base_url=ollama_url)
        return re.sub(r"[*_#`]+", "", script).strip()

    # Long-form chapter-by-chapter script generation (up to 60 minutes)
    eff_minutes = min(float(MAX_VIDEO_MINUTES), target_minutes if target_minutes > 0 else max(3.0, sentence_length / 8.0))
    n_chapters = max(2, min(20, int(round(eff_minutes / 3.2))))
    mins_per_chapter = eff_minutes / n_chapters
    is_cjk = _is_cjk_language(language)
    per_ch_target = (
        f"約 {int(mins_per_chapter * 245)}～{int(mins_per_chapter * 270)} 個中文字"
        if is_cjk
        else f"about {int(mins_per_chapter * 145)} to {int(mins_per_chapter * 165)} English words"
    )

    if log_cb:
        log_cb(f"長影片模式（目標 {eff_minutes:.0f} 分鐘）：正在請 Ollama ({ollama_model}) 規劃 {n_chapters} 個章節大綱...", 15)

    outline_prompt = (
        f"Create a structured {n_chapters}-chapter outline for a {eff_minutes:.0f}-minute documentary / deep-dive video about: {topic}\n"
        f"Language: {language}\n"
        f"Return ONLY a JSON array of {n_chapters} short strings, where each string describes one chapter's title and core talking points.\n"
        f'Example: ["第1章：開場與核心問題 - 說明背景與痛點", "第2章：核心技術原理 - 深入解析架構"]\n'
    )
    raw_outline = generate_text(outline_prompt, model_name=ollama_model, base_url=ollama_url)
    chapters = _extract_json_array(raw_outline)
    while len(chapters) < n_chapters:
        chapters.append(f"Part {len(chapters) + 1}: Deep dive into {topic}")
    chapters = chapters[:n_chapters]

    chapter_texts: List[str] = []
    prev_tail = ""
    for idx, ch_desc in enumerate(chapters):
        if cancel_check:
            cancel_check()
        pct = 16 + int(((idx) / n_chapters) * 10)
        if log_cb:
            log_cb(f"正在撰寫第 {idx + 1}/{n_chapters} 章旁白：{ch_desc[:45]}...", pct)

        continuity = f"Previous chapter ended with: \"{prev_tail}\"\nContinue seamlessly without repeating." if prev_tail else "Start with a gripping opening hook."
        ch_prompt = (
            f"Write the full spoken narration for Chapter {idx + 1} of {n_chapters} of a long-form video.\n"
            f"Main Topic: {topic}\n"
            f"Chapter Focus: {ch_desc}\n"
            f"Language: {language}\n"
            f"Target Length for THIS chapter: {per_ch_target}.\n"
            f"{continuity}\n"
            f"Rules:\n"
            f"- Write rich, engaging, detailed spoken narration suitable for voiceover.\n"
            f"- Plain spoken text ONLY. Do NOT include markdown, headings, bullet lists, chapter numbers, 'Narrator:', or stage directions.\n"
        )
        ch_script = generate_text(ch_prompt, model_name=ollama_model, base_url=ollama_url)
        ch_script = re.sub(r"[*_#`]+", "", ch_script).strip()
        if ch_script:
            chapter_texts.append(ch_script)
            prev_tail = ch_script[-160:]

    return "\n\n".join(chapter_texts).strip()


def _split_script_into_segments(script: str, count: int) -> List[str]:
    """Splits a narration script cleanly on sentence boundaries into `count` scene-aligned segments."""
    count = max(1, int(count))
    clean = re.sub(r"\s+", " ", (script or "").strip())
    if not clean:
        return [""] * count

    # Split into natural sentences while preserving punctuation
    parts = re.split(r"([。！？!?\n]+|(?<!\d)\.(?!\d)\s+)", clean)
    sentences: List[str] = []
    buf = ""
    for p in parts:
        if not p:
            continue
        buf += p
        if re.match(r"^([。！？!?\n]+|\.\s+)$", p):
            if buf.strip():
                sentences.append(buf.strip())
            buf = ""
    if buf.strip():
        sentences.append(buf.strip())

    if len(sentences) >= count:
        # Distribute sentences proportionally by character length into `count` buckets
        total_chars = sum(len(s) for s in sentences) or 1
        target_per_bucket = total_chars / count
        buckets: List[List[str]] = [[] for _ in range(count)]
        b_idx = 0
        acc = 0
        for i, sent in enumerate(sentences):
            remaining_sents = len(sentences) - i
            remaining_buckets = count - b_idx
            if b_idx < count - 1 and buckets[b_idx] and (acc >= target_per_bucket or remaining_sents <= remaining_buckets - 1):
                b_idx += 1
                acc = 0
            buckets[b_idx].append(sent)
            acc += len(sent)
        return [" ".join(b).strip() for b in buckets]

    # Fewer sentences than count: slice evenly by characters around punctuation/spaces
    segments: List[str] = []
    step = len(clean) / count
    for i in range(count):
        s0 = int(round(i * step))
        s1 = int(round((i + 1) * step))
        seg = clean[s0:s1].strip()
        segments.append(seg or clean[:220])
    return segments


def build_direct_script_prompts(
    topic: str,
    script: str,
    description: str,
    image_count: int,
    visual_style: str = "",
) -> List[str]:
    """Builds ComfyUI prompts directly from the video description/summary and per-scene narration script."""
    segments = _split_script_into_segments(script, image_count)
    style_prefix = f"{visual_style.strip()}, " if (visual_style or "").strip() else ""
    desc_clean = re.sub(r"\s+", " ", (description or "").strip())[:240]
    topic_clean = re.sub(r"\s+", " ", (topic or "").strip())[:140]

    prompts: List[str] = []
    for seg in segments:
        seg_clean = re.sub(r"\s+", " ", (seg or "").strip())[:320]
        pieces: List[str] = []
        if seg_clean:
            pieces.append(seg_clean)
        if desc_clean and desc_clean not in seg_clean:
            pieces.append(f"影片簡介：{desc_clean}")
        elif topic_clean and topic_clean not in seg_clean:
            pieces.append(f"主題：{topic_clean}")
        body = " | ".join(pieces) if pieces else (topic_clean or "high quality cinematic visual scene")
        prompts.append(f"{style_prefix}{body}".strip())
    return prompts


def _generate_batched_visual_prompts(
    topic: str,
    script: str,
    image_count: int,
    is_stock: bool,
    visual_style: str,
    ollama_model: str,
    ollama_url: str,
    description: str = "",
    prompt_mode: str = "ollama_generate",
    prompt_language: str = "en",
    video_language: str = "繁體中文",
    log_cb: Optional[Callable[[str, int], None]] = None,
    cancel_check: Optional[Callable[[], None]] = None,
) -> List[str]:
    """Generates up to 360 scene prompts/keywords aligned to script segments + video description."""
    mode = (prompt_mode or "ollama_generate").lower()
    if not is_stock and mode == "script_direct":
        if log_cb:
            log_cb(f"已直接使用「影片簡介 + 對應旁白腳本段落」組成 {image_count} 組生圖提示詞。", 40)
        return build_direct_script_prompts(
            topic=topic,
            script=script,
            description=description,
            image_count=image_count,
            visual_style=visual_style,
        )

    segments = _split_script_into_segments(script, image_count)
    desc_clean = re.sub(r"\s+", " ", (description or "").strip())[:600]
    batch_size = 12
    n_batches = max(1, int(math.ceil(image_count / batch_size)))
    all_prompts: List[str] = []

    for b in range(n_batches):
        if cancel_check:
            cancel_check()
        start_idx = len(all_prompts)
        need = min(batch_size, image_count - start_idx)
        batch_segs = segments[start_idx : start_idx + need]
        numbered_segs = "\n".join(
            f"Scene {i + 1}: {seg[:360]}" for i, seg in enumerate(batch_segs)
        )
        desc_block = f"Video Summary / Description: {desc_clean}\n" if desc_clean else ""

        if n_batches > 1 and log_cb:
            pct = 36 + int((b / n_batches) * 6)
            log_cb(f"正在使用 Ollama ({ollama_model}) 分批生成分鏡提示詞（第 {b + 1}/{n_batches} 批，共 {need} 張）...", pct)

        if is_stock:
            req = (
                f"Generate exactly {need} concise English stock-photo search queries (2 to 4 words each), "
                f"one for each numbered narration scene below.\n"
                f"Video Topic: {topic}\n"
                f"{desc_block}"
                f"Narration Scenes:\n{numbered_segs}\n"
                f"Requirements:\n"
                f"- Each query MUST be short, concrete, photography-friendly English keywords matching its corresponding Scene.\n"
                f"- Make each query distinct.\n"
                f"- Return ONLY a valid JSON array of {need} strings. No extra text.\n"
            )
        else:
            style_clause = (
                f"Every prompt must incorporate this visual style: {visual_style}."
                if visual_style
                else "Use cinematic photography / high-detail film still style with rich lighting."
            )
            p_lang = (prompt_language or "en").lower()
            if p_lang == "same":
                lang_clause = f"Write every visual prompt in {video_language} (clear, vivid scene descriptions suitable for Qwen-Image / diffusion models)."
            elif p_lang == "bilingual":
                lang_clause = f"Write rich English visual prompts while keeping key culturally specific terms or subject names in {video_language} if helpful."
            else:
                lang_clause = "Write every visual prompt in vivid, concrete English (subject, action, composition, lighting, camera angle, atmosphere)."

            req = (
                f"You are an expert AI storyboard & ComfyUI prompt director.\n"
                f"Generate exactly {need} detailed AI image generation prompts, strictly 1-to-1 matching the {need} numbered narration scenes below.\n"
                f"Video Topic: {topic}\n"
                f"{desc_block}"
                f"Narration Scenes:\n{numbered_segs}\n"
                f"Requirements:\n"
                f"- Each prompt MUST visually depict the exact idea of its corresponding narration scene while staying consistent with the Video Topic and Summary/Description.\n"
                f"- {style_clause}\n"
                f"- {lang_clause}\n"
                f"- Avoid embedded text, subtitles, logos, or watermarks in the image.\n"
                f"- Return ONLY a valid JSON array of {need} strings. No markdown, no numbering outside JSON, no extra text.\n"
            )

        raw = generate_text(req, model_name=ollama_model, base_url=ollama_url)
        batch_items = _extract_json_array(raw)
        if not batch_items:
            if is_stock:
                batch_items = ["technology futuristic landscape"] * need
            else:
                batch_items = build_direct_script_prompts(
                    topic=topic,
                    script="\n".join(batch_segs),
                    description=desc_clean,
                    image_count=need,
                    visual_style=visual_style,
                )
        while len(batch_items) < need:
            batch_items.append(batch_items[-1])
        all_prompts.extend(batch_items[:need])

    return all_prompts[:image_count]


def preview_visual_prompts(
    topic: str,
    script: str,
    description: str,
    image_count: int,
    image_provider: str,
    prompt_mode: str,
    visual_style: str,
    ollama_base_url: str,
    ollama_model: str,
    prompt_language: str = "en",
    video_language: str = "繁體中文",
) -> Dict[str, Any]:
    """Generates a preview list of image prompts (or direct script+description prompts) before video creation."""
    is_stock = (image_provider or "").lower() in STOCK_PROVIDERS
    clean_script = (script or "").strip()
    clean_desc = (description or "").strip()
    clean_topic = (topic or "").strip()
    if not clean_script and not clean_desc and not clean_topic:
        raise ValueError("請先填寫影片主題、簡介或旁白腳本，或先點「用 Ollama 生成腳本草稿」。")

    if not clean_script:
        clean_script = clean_desc or clean_topic

    prompts = _generate_batched_visual_prompts(
        topic=clean_topic,
        script=clean_script,
        image_count=max(1, min(MAX_IMAGE_COUNT, int(image_count or 5))),
        is_stock=is_stock,
        visual_style=visual_style,
        ollama_model=ollama_model,
        ollama_url=ollama_base_url,
        description=clean_desc,
        prompt_mode=prompt_mode,
        prompt_language=prompt_language,
        video_language=video_language,
    )
    return {"prompts": prompts, "prompt_mode": prompt_mode, "count": len(prompts)}


def preview_script_with_ollama(
    topic: str,
    niche: str,
    language: str,
    sentence_length: int,
    ollama_base_url: str,
    ollama_model: str,
    target_duration_minutes: float = 0,
) -> Dict[str, str]:
    subject = topic.strip()
    if not subject:
        if not niche.strip():
            raise ValueError("請填寫影片主題或領域。")
        subject = generate_text(
            f"Please generate ONE specific, engaging video topic idea about: {niche}. "
            f"Write it in {language}. Return ONLY the topic in one sentence, nothing else.",
            model_name=ollama_model,
            base_url=ollama_base_url,
        ).strip().strip('"')

    # Cap preview to at most 10 minutes so browser preview doesn't time out; full 60-min runs in background job
    eff_preview_mins = min(10.0, max(0.0, float(target_duration_minutes or 0)))
    script = _generate_long_form_script(
        topic=subject,
        language=language,
        target_minutes=eff_preview_mins,
        sentence_length=min(60, max(2, int(sentence_length or 5))),
        ollama_model=ollama_model,
        ollama_url=ollama_base_url,
    )
    description = ""
    try:
        description = generate_text(
            f"Write a concise 2-3 sentence video summary/description in {language} for this topic and script:\n"
            f"Topic: {subject}\nScript: {script[:2000]}\nReturn ONLY the description.",
            model_name=ollama_model,
            base_url=ollama_base_url,
        ).strip()
    except Exception:
        description = script[:200]
    return {"topic": subject, "script": script, "description": description}


def run_video_pipeline(
    params: Dict[str, Any],
    on_update: Optional[Callable[[Dict[str, Any]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Dict[str, Any]:
    assert_folder_structure()

    job_id = params.get("job_id") or datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    job_dir = os.path.join(ROOT_DIR, "outputs", job_id)
    os.makedirs(job_dir, exist_ok=True)
    images_dir = os.path.join(job_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    user_images_dir = os.path.join(ROOT_DIR, "user_images")

    video_mode = str(params.get("video_mode") or "topic_script").lower()
    vision_provider = str(params.get("vision_provider") or get_vision_provider() or "ollama").lower()
    vision_ollama_model = (params.get("vision_ollama_model") or "").strip() or get_vision_ollama_model()
    gemini_api_key = (params.get("gemini_api_key") or "").strip() or get_gemini_api_key()
    gemini_vision_model = (params.get("gemini_vision_model") or "").strip() or get_gemini_vision_model()
    vision_style = (params.get("vision_style") or "專業科普解說").strip()
    vision_seconds_per_image = max(5, min(180, int(params.get("vision_seconds_per_image") or 15)))
    vision_instruction = (params.get("vision_instruction") or "").strip()
    pre_image_narrations: List[Dict[str, str]] = list(params.get("image_narrations") or [])

    ollama_url = params.get("ollama_base_url") or get_ollama_base_url()
    ollama_model = params.get("ollama_model") or get_ollama_model()
    image_provider = "upload" if video_mode == "image_narration" else str(params.get("image_provider") or get_image_provider() or "comfyui").lower()
    comfy_url = params.get("comfyui_base_url") or get_comfyui_base_url()
    comfy_preset = params.get("comfyui_preset") or get_comfyui_preset()
    comfy_steps = int(params.get("comfyui_steps") or get_comfyui_steps())
    comfy_cfg = float(params.get("comfyui_cfg") if params.get("comfyui_cfg") is not None else get_comfyui_cfg())
    negative_prompt = params.get("comfyui_negative_prompt") or get_comfyui_negative_prompt()
    custom_workflow = params.get("comfyui_custom_workflow") or get_comfyui_custom_workflow()
    comfy_prompt_mode = str(params.get("comfyui_prompt_mode") or get_comfyui_prompt_mode() or "ollama_generate").lower()
    comfy_prompt_model = (params.get("comfyui_prompt_model") or "").strip() or get_comfyui_prompt_model()
    comfy_prompt_language = str(params.get("comfyui_prompt_language") or get_comfyui_prompt_language() or "en").lower()
    custom_description = (params.get("custom_description") or "").strip()
    custom_image_prompts: List[str] = [str(p).strip() for p in (params.get("custom_image_prompts") or []) if str(p).strip()]
    nanobanana2_api_key = (params.get("nanobanana2_api_key") or "").strip() or get_nanobanana2_api_key()
    nanobanana2_api_base_url = (params.get("nanobanana2_api_base_url") or "").strip() or get_nanobanana2_api_base_url()
    nanobanana2_model = (params.get("nanobanana2_model") or "").strip() or get_nanobanana2_model()
    pexels_api_key = (params.get("pexels_api_key") or "").strip() or get_pexels_api_key()
    pixabay_api_key = (params.get("pixabay_api_key") or "").strip() or get_pixabay_api_key()
    uploaded_images: List[str] = list(params.get("uploaded_images") or [])
    aspect_ratio = params.get("aspect_ratio") or get_aspect_ratio()
    image_fit_mode = str(params.get("image_fit_mode") or get_image_fit_mode() or "white_frame").lower()
    target_duration_minutes = max(0.0, min(float(MAX_VIDEO_MINUTES), float(params.get("target_duration_minutes") or 0)))
    image_count = max(1, min(MAX_IMAGE_COUNT, int(params.get("image_count") or get_image_count())))
    language = params.get("language") or "繁體中文"
    sentence_length = max(2, min(MAX_SENTENCE_LENGTH, int(params.get("script_sentence_length") or get_script_sentence_length())))
    visual_style = (params.get("visual_style") or "").strip()
    tts_provider = params.get("tts_provider") or get_tts_provider()
    tts_voice = params.get("tts_voice") or get_tts_voice()
    enable_subtitles = bool(params.get("enable_subtitles") if params.get("enable_subtitles") is not None else get_enable_subtitles())
    stt_mode = params.get("stt_mode") or "local_whisper"
    enable_ken_burns = bool(params.get("enable_ken_burns") if params.get("enable_ken_burns") is not None else get_enable_ken_burns())
    bgm_filename = (params.get("bgm_filename") or "").strip()
    bgm_volume = float(params.get("bgm_volume") if params.get("bgm_volume") is not None else get_bgm_volume())

    target_w, target_h = OUTPUT_DIMENSIONS.get(aspect_ratio, (1080, 1920))

    provider_labels = {
        "comfyui": f"ComfyUI ({comfy_preset})",
        "upload": f"圖片視覺解說 ({'Gemini ' + gemini_vision_model if vision_provider == 'gemini' else 'Ollama ' + vision_ollama_model})" if video_mode == "image_narration" else "自行上傳圖片",
        "free_stock": "免費公開圖庫 (Openverse/Wikimedia)",
        "pexels": "Pexels 第三方圖庫",
        "pixabay": "Pixabay 第三方圖庫",
        "nanobanana2": f"Nano Banana 2 ({nanobanana2_model})",
    }

    logs: List[str] = []
    state: Dict[str, Any] = {
        "job_id": job_id,
        "status": "running",
        "stage": "init",
        "progress": 2,
        "video_mode": video_mode,
        "topic": (params.get("topic") or "").strip(),
        "niche": (params.get("niche") or "").strip(),
        "language": language,
        "target_duration_minutes": target_duration_minutes,
        "ollama_model": (vision_ollama_model if (video_mode == "image_narration" and vision_provider == "ollama") else (gemini_vision_model if video_mode == "image_narration" else ollama_model)),
        "image_provider": image_provider,
        "image_provider_label": provider_labels.get(image_provider, image_provider),
        "comfyui_preset": comfy_preset,
        "aspect_ratio": aspect_ratio,
        "script": (params.get("custom_script") or "").strip(),
        "title": "",
        "description": custom_description,
        "image_prompts": [],
        "images": [],
        "video_url": None,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "logs": logs,
        "error": None,
    }

    def check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("任務已由使用者取消。")

    def emit(stage: str, progress: int, msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        logs.append(f"[{ts}] {msg}")
        state["stage"] = stage
        state["progress"] = progress
        if on_update:
            on_update(dict(state))

    def save_meta() -> None:
        with open(os.path.join(job_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)

    try:
        check_cancel()
        resolved_upload_paths: List[str] = []
        if image_provider == "upload":
            for fname in uploaded_images:
                safe = os.path.basename(fname)
                fp = os.path.join(user_images_dir, safe)
                if os.path.isfile(fp):
                    resolved_upload_paths.append(fp)
            if not resolved_upload_paths:
                raise ValueError("尚未上傳或選取任何圖片。請先在左側上傳圖片後再開始製作。")

        raw_img_paths: List[str] = []
        per_image_durations: Optional[List[float]] = None
        timed_subtitle_blocks: Optional[List[Tuple[float, float, str]]] = None
        audio_path = os.path.join(job_dir, "narration.wav")

        if video_mode == "image_narration":
            # === Dedicated Image-to-Narration (Vision AI) Audio-Synced Pipeline ===
            emit("images", 8, f"正在準備 {len(resolved_upload_paths)} 張圖片進行 AI 視覺分析解說...")
            for idx, src_path in enumerate(resolved_upload_paths):
                check_cancel()
                fit_path = os.path.join(images_dir, f"scene_{idx + 1:04d}.png")
                _fit_image(src_path, fit_path, target_w, target_h, fit_mode=image_fit_mode)
                raw_img_paths.append(fit_path)
                state["images"].append(f"/outputs/{job_id}/images/scene_{idx + 1:04d}.png")
            save_meta()

            # Check if user already pre-analyzed & edited per-image narrations
            preset_map = {
                os.path.basename(str(item.get("filename", ""))): str(item.get("narration", "")).strip()
                for item in pre_image_narrations
                if isinstance(item, dict) and str(item.get("narration", "")).strip()
            }
            all_have_preset = all(os.path.basename(p) in preset_map for p in resolved_upload_paths)

            per_image_scripts: List[str] = []
            if all_have_preset:
                per_image_scripts = [preset_map[os.path.basename(p)] for p in resolved_upload_paths]
                emit("script", 42, f"已載入您預先編修的 {len(per_image_scripts)} 段逐圖解說稿。")
            else:
                v_label = f"Gemini ({gemini_vision_model})" if vision_provider == "gemini" else f"地端 Ollama ({vision_ollama_model})"
                emit("script", 14, f"正在使用 {v_label} 逐張分析圖片並撰寫「{vision_style}」解說稿...")

                def on_vision_progress(done: int, total: int, latest_txt: str) -> None:
                    pct = 14 + int((done / max(1, total)) * 34)
                    state["image_prompts"].append(latest_txt)
                    state["script"] = "\n\n".join(state["image_prompts"])
                    emit("script", pct, f"已完成第 {done}/{total} 張圖片分析與解說（{len(latest_txt)} 字）。")
                    save_meta()

                analyzed = analyze_images_for_narration(
                    image_paths=resolved_upload_paths,
                    topic=state["topic"],
                    language=language,
                    style=vision_style,
                    custom_instruction=vision_instruction,
                    seconds_per_image=vision_seconds_per_image,
                    vision_provider=vision_provider,
                    ollama_model=vision_ollama_model,
                    ollama_base_url=ollama_url,
                    gemini_api_key=gemini_api_key,
                    gemini_model=gemini_vision_model,
                    gemini_base_url=nanobanana2_api_base_url,
                    progress_cb=on_vision_progress,
                    cancel_check=check_cancel,
                )
                per_image_scripts = [x["narration"] for x in analyzed]

            state["image_prompts"] = per_image_scripts
            state["script"] = "\n\n".join(per_image_scripts)
            state["title"] = state["topic"] or f"AI 圖片深度解說（共 {len(per_image_scripts)} 張）"
            state["description"] = state["script"][:260]
            save_meta()

            # Synthesize PER-IMAGE TTS so each image stays on screen for the EXACT duration of its own commentary!
            emit("tts", 52, f"正在使用 {tts_provider} ({tts_voice}) 逐張合成專屬旁白語音（音畫精準同步）...")
            tts = TTS(provider=tts_provider, voice=tts_voice)
            slide_wavs: List[str] = []
            per_image_durations = []
            timed_subtitle_blocks = []
            cursor_sec = 0.0
            pause_sec = 0.35

            silence_wav = os.path.join(job_dir, "silence_pause.wav")
            subprocess.run(
                [
                    "ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono",
                    "-t", f"{pause_sec:.2f}", "-c:a", "pcm_s16le", silence_wav,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

            for idx, slide_txt in enumerate(per_image_scripts):
                check_cancel()
                slide_wav = os.path.join(job_dir, f"slide_tts_{idx + 1:04d}.wav")
                tts.synthesize(slide_txt, slide_wav, cancel_check=check_cancel)
                dur = _probe_duration(slide_wav)
                slide_wavs.append(slide_wav)
                timed_subtitle_blocks.append((cursor_sec, cursor_sec + dur, slide_txt))
                if idx < len(per_image_scripts) - 1:
                    slide_wavs.append(silence_wav)
                    per_image_durations.append(dur + pause_sec)
                    cursor_sec += dur + pause_sec
                else:
                    per_image_durations.append(dur)
                    cursor_sec += dur
                pct = 52 + int(((idx + 1) / len(per_image_scripts)) * 30)
                emit("tts", pct, f"第 {idx + 1}/{len(per_image_scripts)} 張圖片旁白合成完成（{dur:.1f} 秒）。")

            audio_list = os.path.join(job_dir, "concat_slides_audio.txt")
            with open(audio_list, "w", encoding="utf-8") as f:
                for p in slide_wavs:
                    f.write(f"file '{p}'\n")
            subprocess.run(
                [
                    "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", audio_list,
                    "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", audio_path,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            for p in set(slide_wavs + [audio_list, silence_wav]):
                if os.path.exists(p):
                    os.remove(p)

            audio_duration = _probe_duration(audio_path)
            emit("tts", 83, f"全部逐圖語音串接完成（總長度 {audio_duration / 60:.1f} 分鐘 / {audio_duration:.1f} 秒）。")
        else:
            # === Standard Topic / Script Video Pipeline ===
            # 1. Topic & Script via Ollama
            if not state["topic"]:
                niche = state["niche"] or "AI 科技與未來趨勢"
                emit("topic", 6, f"使用 Ollama ({ollama_model}) 依領域「{niche}」發想影片主題...")
                state["topic"] = generate_text(
                    f"Generate ONE specific, engaging video topic about: {niche}. "
                    f"Write in {language}. Return ONLY the topic in one sentence.",
                    model_name=ollama_model,
                    base_url=ollama_url,
                ).strip().strip('"')
                emit("topic", 10, f"主題確定：{state['topic']}")
            else:
                emit("topic", 10, f"使用指定主題：{state['topic']}")

            check_cancel()
            if not state["script"]:
                label_len = f"目標 {target_duration_minutes:g} 分鐘" if target_duration_minutes > 0 else f"{sentence_length} 句"
                emit("script", 14, f"使用 Ollama ({ollama_model}) 撰寫旁白腳本（{label_len}）...")
                state["script"] = _generate_long_form_script(
                    topic=state["topic"],
                    language=language,
                    target_minutes=target_duration_minutes,
                    sentence_length=sentence_length,
                    ollama_model=ollama_model,
                    ollama_url=ollama_url,
                    log_cb=lambda m, p: emit("script", p, m),
                    cancel_check=check_cancel,
                )
                emit("script", 26, f"腳本完成（共 {len(state['script'])} 字）。")
                save_meta()
            else:
                emit("script", 26, f"使用自訂腳本（共 {len(state['script'])} 字）。")

            check_cancel()
            # 2. Metadata via Ollama
            if ollama_model:
                emit("metadata", 29, "使用 Ollama 產生影片標題與簡介...")
                title = generate_text(
                    f"Write ONE catchy YouTube video title (under 80 characters, with 2-3 hashtags) in {language} for: {state['topic']}. Return ONLY the title.",
                    model_name=ollama_model,
                    base_url=ollama_url,
                ).strip().strip('"')[:100]
                if custom_description:
                    description = custom_description
                else:
                    description = generate_text(
                        f"Write a concise 2-3 sentence video description in {language} for this script excerpt:\n{state['script'][:2000]}\nReturn ONLY the description.",
                        model_name=ollama_model,
                        base_url=ollama_url,
                    ).strip()
                state["title"] = title
                state["description"] = description
                emit("metadata", 33, f"標題：{title}")
            else:
                state["title"] = state["topic"][:100]
                state["description"] = custom_description or state["script"][:200]

            check_cancel()
            # 3 & 4. Acquire Images
            if image_provider == "upload":
                emit("images", 44, f"正在處理您自行提供的 {len(resolved_upload_paths)} 張圖片...")
                state["image_prompts"] = [f"自備素材：{os.path.basename(p)}" for p in resolved_upload_paths]
                for idx, src_path in enumerate(resolved_upload_paths):
                    check_cancel()
                    fit_path = os.path.join(images_dir, f"scene_{idx + 1:04d}.png")
                    _fit_image(src_path, fit_path, target_w, target_h, fit_mode=image_fit_mode)
                    raw_img_paths.append(fit_path)
                    state["images"].append(f"/outputs/{job_id}/images/scene_{idx + 1:04d}.png")
                    pct = 44 + int(((idx + 1) / len(resolved_upload_paths)) * 28)
                    emit("images", pct, f"已處理第 {idx + 1}/{len(resolved_upload_paths)} 張自備圖片（{os.path.basename(src_path)}）。")
                save_meta()
            else:
                is_stock = image_provider in STOCK_PROVIDERS
                prompt_llm_model = comfy_prompt_model or ollama_model
                if custom_image_prompts:
                    prompts = list(custom_image_prompts[:image_count])
                    while len(prompts) < image_count:
                        prompts.append(prompts[-1])
                    emit("prompts", 42, f"已套用您預先審閱／修改的 {len(prompts)} 組分鏡提示詞。")
                else:
                    if is_stock:
                        emit("prompts", 36, f"使用 Ollama ({prompt_llm_model}) 依旁白與簡介規劃 {image_count} 組圖庫關鍵字...")
                    elif comfy_prompt_mode == "script_direct":
                        emit("prompts", 36, f"直接以「影片簡介 + 旁白腳本段落」組合 {image_count} 組 ComfyUI 生圖提示詞...")
                    else:
                        emit("prompts", 36, f"請 Ollama ({prompt_llm_model}) 根據「旁白腳本 + 影片簡介」生成 {image_count} 組 ComfyUI 專屬視覺提示詞...")
                    prompts = _generate_batched_visual_prompts(
                        topic=state["topic"],
                        script=state["script"],
                        image_count=image_count,
                        is_stock=is_stock,
                        visual_style=visual_style,
                        ollama_model=prompt_llm_model,
                        ollama_url=ollama_url,
                        description=state["description"],
                        prompt_mode=comfy_prompt_mode,
                        prompt_language=comfy_prompt_language,
                        video_language=language,
                        log_cb=lambda m, p: emit("prompts", p, m),
                        cancel_check=check_cancel,
                    )
                    emit("prompts", 42, f"完成 {len(prompts)} 組視覺分鏡指示。")
                state["image_prompts"] = prompts
                save_meta()

                comfy: Optional[ComfyUIClient] = None
                if image_provider == "comfyui":
                    comfy = ComfyUIClient(base_url=comfy_url, timeout=360)
                    hc = comfy.health_check()
                    if not hc.get("ok"):
                        raise RuntimeError(f"無法連線到 ComfyUI ({comfy_url}): {hc.get('error')}")

                used_urls: Set[str] = set()
                for idx, img_prompt in enumerate(prompts):
                    check_cancel()
                    pct = 44 + int((idx / len(prompts)) * 28)
                    emit("images", pct, f"[{state['image_provider_label']}] 取得第 {idx + 1}/{len(prompts)} 張圖：{img_prompt[:60]}")

                    if image_provider == "comfyui":
                        assert comfy is not None
                        img_bytes = comfy.generate_image(
                            prompt=img_prompt,
                            preset=comfy_preset,
                            aspect_ratio=aspect_ratio,
                            negative_prompt=negative_prompt,
                            steps=comfy_steps,
                            cfg=comfy_cfg,
                            custom_workflow_json=custom_workflow,
                        )
                    elif image_provider == "nanobanana2":
                        img_bytes = fetch_nanobanana2_image(
                            prompt=img_prompt,
                            api_key=nanobanana2_api_key,
                            base_url=nanobanana2_api_base_url,
                            model=nanobanana2_model,
                            aspect_ratio=aspect_ratio,
                        )
                    elif image_provider == "pexels":
                        img_bytes = fetch_pexels_image(
                            query=img_prompt,
                            api_key=pexels_api_key,
                            aspect_ratio=aspect_ratio,
                            used_urls=used_urls,
                        )
                    elif image_provider == "pixabay":
                        img_bytes = fetch_pixabay_image(
                            query=img_prompt,
                            api_key=pixabay_api_key,
                            aspect_ratio=aspect_ratio,
                            used_urls=used_urls,
                        )
                    elif image_provider == "free_stock":
                        img_bytes = fetch_free_stock_image(
                            query=img_prompt,
                            aspect_ratio=aspect_ratio,
                            used_urls=used_urls,
                        )
                    else:
                        raise ValueError(f"不支援的圖片來源：{image_provider}")

                    raw_path = os.path.join(images_dir, f"scene_{idx + 1:04d}_raw.png")
                    fit_path = os.path.join(images_dir, f"scene_{idx + 1:04d}.png")
                    with open(raw_path, "wb") as f:
                        f.write(img_bytes)
                    _fit_image(raw_path, fit_path, target_w, target_h, fit_mode=image_fit_mode)
                    os.remove(raw_path)
                    raw_img_paths.append(fit_path)
                    state["images"].append(f"/outputs/{job_id}/images/scene_{idx + 1:04d}.png")
                    emit("images", 44 + int(((idx + 1) / len(prompts)) * 28), f"第 {idx + 1}/{len(prompts)} 張圖完成。")
                    if (idx + 1) % 5 == 0 or idx + 1 == len(prompts):
                        save_meta()

            check_cancel()
            # 5. Synthesize TTS Audio (auto-chunked for up to 60 minutes)
            emit("tts", 73, f"正在使用 {tts_provider} ({tts_voice}) 合成旁白語音...")
            tts = TTS(provider=tts_provider, voice=tts_voice)
            tts.synthesize(
                state["script"],
                audio_path,
                progress_cb=lambda done, total: emit("tts", 73 + int((done / max(1, total)) * 9), f"語音合成進度：{done}/{total} 段") if total > 1 else None,
                cancel_check=check_cancel,
            )
            audio_duration = _probe_duration(audio_path)
            if audio_duration > MAX_VIDEO_SECONDS:
                emit("tts", 82, f"語音長度 {audio_duration:.1f} 秒超過 60 分鐘上限，自動裁切至 {MAX_VIDEO_SECONDS} 秒。")
                trimmed_wav = os.path.join(job_dir, "narration_trim.wav")
                subprocess.run(
                    ["ffmpeg", "-y", "-i", audio_path, "-t", str(MAX_VIDEO_SECONDS), "-c", "copy", trimmed_wav],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                os.replace(trimmed_wav, audio_path)
                audio_duration = float(MAX_VIDEO_SECONDS)
            emit("tts", 83, f"語音合成完成（總長度 {audio_duration / 60:.1f} 分鐘 / {audio_duration:.1f} 秒）。")

        check_cancel()
        # 6. Subtitles
        ass_path = os.path.join(job_dir, "subtitles.ass")
        srt_path = os.path.join(job_dir, "subtitles.srt")
        sub_file: Optional[str] = None
        if enable_subtitles:
            emit("subtitles", 84, "正在生成同步字幕...")
            sub_file = _generate_subtitles_ass(
                audio_path=audio_path,
                script=state["script"],
                duration=audio_duration,
                ass_path=ass_path,
                srt_path=srt_path,
                width=target_w,
                height=target_h,
                stt_mode=stt_mode,
                log_cb=lambda m: emit("subtitles", 86, m),
                cancel_check=check_cancel,
                timed_blocks=timed_subtitle_blocks,
            )
            emit("subtitles", 88, "字幕生成完成。")

        check_cancel()
        # 7. Render Final Video with FFmpeg (NVENC hardware accel + parallel workers)
        use_nvenc = _has_nvenc()
        codec_args = _video_codec_args(fast_still=not enable_ken_burns)
        emit(
            "render",
            89,
            f"正在使用 FFmpeg ({'NVIDIA NVENC 硬體編碼' if use_nvenc else 'CPU libx264'}) 平行合成影片...",
        )
        fps = 30
        n_imgs = len(raw_img_paths)
        default_seg_dur = max(1.0, audio_duration / n_imgs)
        seg_durs = per_image_durations if (per_image_durations and len(per_image_durations) == n_imgs) else [default_seg_dur] * n_imgs

        kb_w = int(math.ceil((target_w * 1.16) / 2.0) * 2)
        kb_h = int(math.ceil((target_h * 1.16) / 2.0) * 2)

        def render_segment(idx: int, img_path: str) -> Tuple[int, str]:
            check_cancel()
            seg_dur = max(0.8, seg_durs[idx])
            seg_frames = max(fps, int(math.ceil(seg_dur * fps)))
            seg_out = os.path.join(job_dir, f"seg_{idx + 1:04d}.mp4")
            if enable_ken_burns:
                if idx % 2 == 0:
                    z_expr = f"min(1.0+0.08*on/{seg_frames},1.08)"
                else:
                    z_expr = f"max(1.08-0.08*on/{seg_frames},1.0)"
                vf = (
                    f"scale={kb_w}:{kb_h},"
                    f"zoompan=z='{z_expr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
                    f"d={seg_frames}:s={target_w}x{target_h}:fps={fps},format=yuv420p"
                )
                cmd = [
                    "ffmpeg", "-y",
                    "-i", img_path,
                    "-vf", vf,
                    "-t", f"{seg_dur:.3f}",
                    *codec_args,
                    "-an",
                    seg_out,
                ]
            else:
                cmd = [
                    "ffmpeg", "-y",
                    "-loop", "1", "-framerate", str(fps), "-t", f"{seg_dur:.3f}",
                    "-i", img_path,
                    "-vf", f"scale={target_w}:{target_h},format=yuv420p",
                    *codec_args,
                    "-an",
                    seg_out,
                ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            return idx, seg_out

        segment_map: Dict[int, str] = {}
        max_workers = 4 if n_imgs > 1 else 1
        completed_segs = 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(render_segment, i, p) for i, p in enumerate(raw_img_paths)]
            for fut in as_completed(futures):
                idx, seg_out = fut.result()
                segment_map[idx] = seg_out
                completed_segs += 1
                if n_imgs >= 6 and (completed_segs % max(1, n_imgs // 6) == 0 or completed_segs == n_imgs):
                    pct = 89 + int((completed_segs / n_imgs) * 6)
                    emit("render", pct, f"畫面片段編碼進度：{completed_segs}/{n_imgs}")

        segment_mp4s = [segment_map[i] for i in range(n_imgs)]
        check_cancel()

        concat_list = os.path.join(job_dir, "concat.txt")
        with open(concat_list, "w", encoding="utf-8") as f:
            for seg in segment_mp4s:
                f.write(f"file '{seg}'\n")

        concat_video = os.path.join(job_dir, "video_nosub.mp4")
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-f", "concat", "-safe", "0", "-i", concat_list,
                "-c", "copy",
                concat_video,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        final_audio = audio_path
        bgm_path = os.path.join(ROOT_DIR, "Songs", os.path.basename(bgm_filename)) if bgm_filename else ""
        if bgm_filename and os.path.isfile(bgm_path) and bgm_volume > 0:
            emit("render", 96, f"正在混音背景音樂（{bgm_filename}）...")
            mixed_audio = os.path.join(job_dir, "mixed_audio.m4a")
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-i", audio_path,
                    "-stream_loop", "-1", "-i", bgm_path,
                    "-filter_complex",
                    f"[0:a]volume=1.0[a0];[1:a]volume={bgm_volume:.3f}[a1];[a0][a1]amix=inputs=2:duration=first:dropout_transition=2[aout]",
                    "-map", "[aout]",
                    "-c:a", "aac", "-b:a", "192k",
                    "-t", f"{audio_duration:.3f}",
                    mixed_audio,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            final_audio = mixed_audio

        check_cancel()
        emit("render", 97, "正在封裝最終 MP4 影片" + ("並燒錄字幕..." if sub_file else "..."))
        final_mp4 = os.path.join(job_dir, "final.mp4")
        if sub_file and os.path.exists(sub_file):
            escaped_ass = sub_file.replace("\\", "/").replace(":", "\\:")
            final_codec = _video_codec_args(fast_still=False)
            cmd = [
                "ffmpeg", "-y",
                "-i", concat_video,
                "-i", final_audio,
                "-vf", f"ass='{escaped_ass}'",
                "-map", "0:v:0", "-map", "1:a:0",
                *final_codec,
                "-c:a", "aac", "-b:a", "192k",
                "-shortest",
                "-movflags", "+faststart",
                final_mp4,
            ]
        else:
            cmd = [
                "ffmpeg", "-y",
                "-i", concat_video,
                "-i", final_audio,
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy",
                "-c:a", "aac", "-b:a", "192k",
                "-shortest",
                "-movflags", "+faststart",
                final_mp4,
            ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

        for seg in segment_mp4s + [concat_list, concat_video]:
            if os.path.exists(seg):
                os.remove(seg)

        state["video_url"] = f"/outputs/{job_id}/final.mp4"
        state["video_path"] = final_mp4
        state["duration"] = round(audio_duration, 1)
        state["status"] = "completed"
        emit("done", 100, f"影片製作完成！總長度 {audio_duration / 60:.1f} 分鐘（{audio_duration:.1f} 秒），輸出：{final_mp4}")
        save_meta()
        return state

    except JobCancelledError as e:
        state["status"] = "cancelled"
        state["error"] = str(e)
        emit("cancelled", state["progress"], f"⏹ {e}")
        save_meta()
        return state
    except Exception as e:
        state["status"] = "failed"
        state["error"] = str(e)
        emit("error", state["progress"], f"製作失敗：{e}")
        save_meta()
        return state
