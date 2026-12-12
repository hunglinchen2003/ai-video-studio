import base64
import io
import os
import re
from typing import Any, Callable, Dict, List, Optional

import ollama
import requests
from PIL import Image

from config import (
    get_gemini_api_key,
    get_gemini_vision_model,
    get_nanobanana2_api_base_url,
    get_ollama_base_url,
)
from llm_provider import strip_thinking

DEFAULT_GEMINI_VISION_MODELS = [
    {"id": "gemini-2.5-flash", "label": "Gemini 2.5 Flash（推薦：快速高畫質理解）"},
    {"id": "gemini-2.5-pro", "label": "Gemini 2.5 Pro（深度分析與長解說）"},
    {"id": "gemini-2.0-flash", "label": "Gemini 2.0 Flash（輕量高速）"},
]

VISION_STYLE_PRESETS = [
    {"id": "專業科普解說", "desc": "清楚、生動、條理分明的科普與知識解說風格"},
    {"id": "簡報演講主講人", "desc": "像專業講者逐頁導覽簡報重點，邏輯嚴謹且具說服力"},
    {"id": "產品介紹行銷", "desc": "突出外觀亮點、功能價值與使用情境的吸引人行銷口吻"},
    {"id": "輕鬆說書故事", "desc": "帶有畫面感、情感與節奏的敘事說書風格"},
    {"id": "旅遊攝影導覽", "desc": "描繪場景細節、氛圍與文化背景的沉浸式導覽風格"},
    {"id": "學術研究圖表解析", "desc": "精準解讀實驗數據、圖表趨勢、結構特徵與科學意義"},
]


def _encode_image_jpeg_b64(image_path: str, max_side: int = 1280) -> str:
    with Image.open(image_path) as im:
        im = im.convert("RGB")
        if max(im.width, im.height) > max_side:
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=88)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def list_ollama_vision_models(base_url: Optional[str] = None) -> List[str]:
    """Returns Ollama models that advertise `vision` capability (falls back to name heuristics)."""
    url = (base_url or get_ollama_base_url()).rstrip("/")
    vision_models: List[str] = []
    try:
        r = requests.get(f"{url}/api/tags", timeout=5)
        r.raise_for_status()
        models = [m.get("name", "") for m in r.json().get("models", []) if m.get("name")]
        for m in models:
            caps: List[str] = []
            try:
                sr = requests.post(f"{url}/api/show", json={"model": m}, timeout=4)
                if sr.ok:
                    caps = sr.json().get("capabilities") or []
            except Exception:
                pass
            low = m.lower()
            if "vision" in caps or any(k in low for k in ("vl", "vision", "llava", "gemma4", "qwen3.6", "minicpm-v", "pixtral", "moondream")):
                vision_models.append(m)
    except Exception:
        pass
    return sorted(set(vision_models))


def analyze_image_ollama(
    image_path: str,
    prompt: str,
    model: str,
    base_url: Optional[str] = None,
) -> str:
    if not model:
        raise RuntimeError("尚未選擇地端 Ollama 視覺模型（例如 gemma4:31b 或 qwen3.6:35b）。")
    img_b64 = _encode_image_jpeg_b64(image_path, max_side=1280)
    client = ollama.Client(host=(base_url or get_ollama_base_url()))
    messages = [{"role": "user", "content": prompt, "images": [img_b64]}]
    kwargs: Dict[str, Any] = {"model": model, "messages": messages, "think": False}
    try:
        resp = client.chat(**kwargs)
    except Exception:
        kwargs.pop("think", None)
        resp = client.chat(**kwargs)
    return strip_thinking(resp["message"]["content"])


def analyze_image_gemini(
    image_path: str,
    prompt: str,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: int = 120,
) -> str:
    key = (api_key or "").strip() or get_gemini_api_key()
    if not key:
        raise RuntimeError("尚未填入 Gemini API Key，請於介面輸入或切換為「地端 Ollama 視覺模型」。")
    mdl = (model or "").strip() or get_gemini_vision_model()
    b_url = (base_url or "").strip() or get_nanobanana2_api_base_url()
    img_b64 = _encode_image_jpeg_b64(image_path, max_side=1536)

    endpoint = f"{b_url.rstrip('/')}/models/{mdl}:generateContent"
    payload = {
        "contents": [
            {
                "parts": [
                    {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}},
                    {"text": prompt},
                ]
            }
        ],
        "generationConfig": {"temperature": 0.6},
    }
    resp = requests.post(
        endpoint,
        headers={"x-goog-api-key": key, "Content-Type": "application/json"},
        json=payload,
        timeout=timeout,
    )
    if not resp.ok:
        raise RuntimeError(f"Gemini Vision API 錯誤 ({resp.status_code}): {resp.text[:400]}")

    body = resp.json()
    texts: List[str] = []
    for cand in body.get("candidates", []):
        for part in cand.get("content", {}).get("parts", []):
            if part.get("text"):
                texts.append(str(part["text"]))
    out = "\n".join(texts).strip()
    if not out:
        raise RuntimeError(f"Gemini Vision API 未回傳解說文字：{str(body)[:300]}")
    return out


def analyze_single_image(
    image_path: str,
    prompt: str,
    vision_provider: str = "ollama",
    ollama_model: str = "gemma4:31b",
    ollama_base_url: Optional[str] = None,
    gemini_api_key: Optional[str] = None,
    gemini_model: Optional[str] = None,
    gemini_base_url: Optional[str] = None,
) -> str:
    provider = (vision_provider or "ollama").lower()
    if provider == "gemini":
        return analyze_image_gemini(
            image_path=image_path,
            prompt=prompt,
            api_key=gemini_api_key,
            model=gemini_model,
            base_url=gemini_base_url,
        )
    return analyze_image_ollama(
        image_path=image_path,
        prompt=prompt,
        model=ollama_model,
        base_url=ollama_base_url,
    )


def analyze_images_for_narration(
    image_paths: List[str],
    topic: str = "",
    language: str = "繁體中文",
    style: str = "專業科普解說",
    custom_instruction: str = "",
    seconds_per_image: int = 15,
    vision_provider: str = "ollama",
    ollama_model: str = "gemma4:31b",
    ollama_base_url: Optional[str] = None,
    gemini_api_key: Optional[str] = None,
    gemini_model: Optional[str] = None,
    gemini_base_url: Optional[str] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], None]] = None,
) -> List[Dict[str, str]]:
    """Analyzes each image sequentially with narrative continuity, returning per-image voiceover scripts."""
    total = len(image_paths)
    if total == 0:
        raise ValueError("請至少提供一張圖片進行分析。")

    is_cjk = any(k in (language or "").lower() for k in ("中文", "chinese", "日", "japanese", "zh", "ja"))
    sec = max(5, min(180, int(seconds_per_image or 15)))
    target_len = (
        f"約 {int(sec * 3.6)}～{int(sec * 4.4)} 個字（朗讀約 {sec} 秒）"
        if is_cjk
        else f"about {int(sec * 2.2)} to {int(sec * 2.7)} words (~{sec} seconds spoken)"
    )

    style_desc = next((s["desc"] for s in VISION_STYLE_PRESETS if s["id"] == style), style)
    results: List[Dict[str, str]] = []
    prev_summary = ""

    for idx, img_path in enumerate(image_paths):
        if cancel_check:
            cancel_check()

        pos_hint = (
            "This is the OPENING image: hook the viewer right away and introduce the theme."
            if idx == 0 and total > 1
            else (
                "This is the FINAL image: explain what is shown and wrap up with a memorable conclusion."
                if idx == total - 1 and total > 1
                else f"This is image {idx + 1} of {total}: smoothly connect from the previous scene and explain what is visible in THIS image."
            )
        )
        prev_clause = f"\nPrevious image's narration ended with: \"{prev_summary}\"\nContinue naturally without repeating it." if prev_summary else ""
        topic_clause = f"\nOverall Video Topic / Context: {topic}" if topic.strip() else ""
        extra_clause = f"\nAdditional User Instructions: {custom_instruction.strip()}" if custom_instruction.strip() else ""

        prompt = (
            f"You are an expert video narrator creating spoken voiceover commentary for image {idx + 1} of {total}.\n"
            f"Carefully observe EVERY important detail, text, object, chart, lighting, and meaning in this image.{topic_clause}\n"
            f"Style & Tone: {style} ({style_desc})\n"
            f"Language: {language}\n"
            f"Target Narration Length: {target_len}\n"
            f"Position Note: {pos_hint}{prev_clause}{extra_clause}\n"
            f"Strict Rules:\n"
            f"- Describe and explain what is ACTUALLY in this image accurately and engagingly.\n"
            f"- Output ONLY raw spoken narration text ready for text-to-speech.\n"
            f"- NO markdown, NO headings, NO bullet points, NO 'Slide 1:', NO 'Narrator:', NO stage directions or brackets.\n"
        )

        text = analyze_single_image(
            image_path=img_path,
            prompt=prompt,
            vision_provider=vision_provider,
            ollama_model=ollama_model,
            ollama_base_url=ollama_base_url,
            gemini_api_key=gemini_api_key,
            gemini_model=gemini_model,
            gemini_base_url=gemini_base_url,
        )
        cleaned = re.sub(r"[*_#`]+", "", text).strip()
        results.append(
            {
                "filename": os.path.basename(img_path),
                "narration": cleaned,
            }
        )
        prev_summary = cleaned[-150:]
        if progress_cb:
            progress_cb(idx + 1, total, cleaned)

    return results
