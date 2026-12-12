import io
import json
import os
import shutil
import sys
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from classes.Tts import EDGE_TTS_VOICES, KITTEN_TTS_VOICES
from comfyui_client import (
    ComfyUIClient,
    build_qwen_image_2_1_workflow,
    build_sd15_workflow,
)
from config import (
    assert_folder_structure,
    get_comfyui_base_url,
    get_gemini_api_key,
    get_gemini_vision_model,
    get_nanobanana2_api_base_url,
    get_nanobanana2_api_key,
    get_nanobanana2_model,
    get_ollama_base_url,
    get_pexels_api_key,
    get_pixabay_api_key,
    get_vision_ollama_model,
    get_vision_provider,
    load_config,
    save_config,
)
from llm_provider import generate_text, health_check as ollama_health_check
from media_providers import (
    fetch_free_stock_image,
    fetch_nanobanana2_image,
    fetch_pexels_image,
    fetch_pixabay_image,
)
from video_pipeline import (
    preview_script_with_ollama,
    preview_visual_prompts,
    run_video_pipeline,
)
from vision_analyzer import (
    DEFAULT_GEMINI_VISION_MODELS,
    VISION_STYLE_PRESETS,
    analyze_images_for_narration,
    analyze_single_image,
    list_ollama_vision_models,
)

assert_folder_structure()

app = FastAPI(title="AI影片製作軟體", version="1.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
OUTPUTS_DIR = os.path.join(ROOT_DIR, "outputs")
SONGS_DIR = os.path.join(ROOT_DIR, "Songs")
USER_IMAGES_DIR = os.path.join(ROOT_DIR, "user_images")
os.makedirs(OUTPUTS_DIR, exist_ok=True)
os.makedirs(SONGS_DIR, exist_ok=True)
os.makedirs(USER_IMAGES_DIR, exist_ok=True)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/outputs", StaticFiles(directory=OUTPUTS_DIR), name="outputs")
app.mount("/user_images", StaticFiles(directory=USER_IMAGES_DIR), name="user_images")

_jobs_lock = threading.Lock()
_jobs: Dict[str, Dict[str, Any]] = {}
_job_cancel_events: Dict[str, threading.Event] = {}
_analyze_lock = threading.Lock()
_analyze_tasks: Dict[str, Dict[str, Any]] = {}


def _list_bgm_files() -> List[str]:
    exts = (".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac")
    if not os.path.isdir(SONGS_DIR):
        return []
    return sorted(
        f
        for f in os.listdir(SONGS_DIR)
        if os.path.isfile(os.path.join(SONGS_DIR, f)) and f.lower().endswith(exts)
    )


def _list_user_images() -> List[Dict[str, Any]]:
    exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
    if not os.path.isdir(USER_IMAGES_DIR):
        return []
    items = []
    for f in os.listdir(USER_IMAGES_DIR):
        full = os.path.join(USER_IMAGES_DIR, f)
        if os.path.isfile(full) and f.lower().endswith(exts):
            items.append(
                {
                    "filename": f,
                    "url": f"/user_images/{f}",
                    "mtime": os.path.getmtime(full),
                }
            )
    items.sort(key=lambda x: x["mtime"])
    return [{"filename": x["filename"], "url": x["url"]} for x in items]


def _load_disk_jobs() -> Dict[str, Dict[str, Any]]:
    found: Dict[str, Dict[str, Any]] = {}
    if not os.path.isdir(OUTPUTS_DIR):
        return found
    for entry in os.listdir(OUTPUTS_DIR):
        if entry.startswith("_"):
            continue
        meta_path = os.path.join(OUTPUTS_DIR, entry, "meta.json")
        if os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                found[data.get("job_id", entry)] = data
            except Exception:
                continue
    return found


class TestOllamaRequest(BaseModel):
    ollama_base_url: Optional[str] = None
    ollama_model: str


class TestImageSourceRequest(BaseModel):
    image_provider: str = "comfyui"
    aspect_ratio: str = "9:16"
    prompt: str = ""
    topic: str = ""
    custom_script: str = ""
    custom_description: str = ""
    visual_style: str = ""
    language: str = "繁體中文"
    ollama_base_url: Optional[str] = None
    ollama_model: Optional[str] = None
    comfyui_base_url: Optional[str] = None
    comfyui_preset: str = "qwen_image_2_1"
    comfyui_steps: int = 8
    comfyui_cfg: float = 1.0
    comfyui_negative_prompt: str = "low quality, blurry, watermark"
    comfyui_custom_workflow: str = ""
    comfyui_prompt_mode: str = "ollama_generate"
    comfyui_prompt_model: Optional[str] = None
    comfyui_prompt_language: str = "en"
    nanobanana2_api_base_url: Optional[str] = None
    nanobanana2_api_key: Optional[str] = None
    nanobanana2_model: Optional[str] = None
    pexels_api_key: Optional[str] = None
    pixabay_api_key: Optional[str] = None


class PreviewImagePromptsRequest(BaseModel):
    topic: str = ""
    custom_script: str = ""
    custom_description: str = ""
    image_count: int = 5
    image_provider: str = "comfyui"
    visual_style: str = ""
    language: str = "繁體中文"
    ollama_base_url: Optional[str] = None
    ollama_model: str = ""
    comfyui_prompt_mode: str = "ollama_generate"
    comfyui_prompt_model: Optional[str] = None
    comfyui_prompt_language: str = "en"


class PreviewScriptRequest(BaseModel):
    topic: str = ""
    niche: str = ""
    language: str = "繁體中文"
    target_duration_minutes: float = 0
    script_sentence_length: int = 5
    ollama_base_url: Optional[str] = None
    ollama_model: str


class AnalyzeImagesRequest(BaseModel):
    uploaded_images: List[str] = []
    topic: str = ""
    language: str = "繁體中文"
    vision_style: str = "專業科普解說"
    vision_instruction: str = ""
    vision_seconds_per_image: int = 15
    vision_provider: str = "ollama"
    vision_ollama_model: str = "gemma4:31b"
    ollama_base_url: Optional[str] = None
    gemini_api_key: Optional[str] = None
    gemini_vision_model: Optional[str] = None
    nanobanana2_api_base_url: Optional[str] = None


class AnalyzeSingleImageRequest(BaseModel):
    filename: str
    index: int = 0
    total: int = 1
    prev_narration: str = ""
    topic: str = ""
    language: str = "繁體中文"
    vision_style: str = "專業科普解說"
    vision_instruction: str = ""
    vision_seconds_per_image: int = 15
    vision_provider: str = "ollama"
    vision_ollama_model: str = "gemma4:31b"
    ollama_base_url: Optional[str] = None
    gemini_api_key: Optional[str] = None
    gemini_vision_model: Optional[str] = None
    nanobanana2_api_base_url: Optional[str] = None


class TestVisionRequest(BaseModel):
    vision_provider: str = "ollama"
    vision_ollama_model: str = "gemma4:31b"
    ollama_base_url: Optional[str] = None
    gemini_api_key: Optional[str] = None
    gemini_vision_model: Optional[str] = None
    nanobanana2_api_base_url: Optional[str] = None
    sample_image: Optional[str] = None


class CreateJobRequest(BaseModel):
    video_mode: str = "topic_script"
    topic: str = ""
    niche: str = ""
    custom_script: str = ""
    custom_description: str = ""
    language: str = "繁體中文"
    target_duration_minutes: float = 0
    script_sentence_length: int = 5
    image_count: int = 5
    visual_style: str = ""
    ollama_base_url: Optional[str] = None
    ollama_model: Optional[str] = None
    vision_provider: str = "ollama"
    vision_ollama_model: Optional[str] = None
    gemini_api_key: Optional[str] = None
    gemini_vision_model: Optional[str] = None
    vision_style: str = "專業科普解說"
    vision_seconds_per_image: int = 15
    vision_instruction: str = ""
    image_narrations: List[Dict[str, str]] = []
    image_provider: str = "comfyui"
    uploaded_images: List[str] = []
    comfyui_base_url: Optional[str] = None
    comfyui_preset: str = "qwen_image_2_1"
    comfyui_steps: int = 8
    comfyui_cfg: float = 1.0
    comfyui_negative_prompt: str = "low quality, blurry, watermark, text, logo, bad anatomy, extra limbs"
    comfyui_custom_workflow: str = ""
    comfyui_prompt_mode: str = "ollama_generate"
    comfyui_prompt_model: Optional[str] = None
    comfyui_prompt_language: str = "en"
    custom_image_prompts: List[str] = []
    nanobanana2_api_base_url: Optional[str] = None
    nanobanana2_api_key: Optional[str] = None
    nanobanana2_model: Optional[str] = None
    pexels_api_key: Optional[str] = None
    pixabay_api_key: Optional[str] = None
    aspect_ratio: str = "9:16"
    image_fit_mode: str = "white_frame"
    tts_provider: str = "edge_tts"
    tts_voice: str = "zh-TW-HsiaoChenNeural"
    enable_subtitles: bool = True
    stt_mode: str = "local_whisper"
    enable_ken_burns: bool = True
    bgm_filename: str = ""
    bgm_volume: float = 0.12


@app.get("/")
def serve_index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/status")
def api_status(ollama_url: Optional[str] = None, comfy_url: Optional[str] = None):
    cfg = load_config()
    o_url = ollama_url or cfg.get("ollama_base_url") or get_ollama_base_url()
    c_url = comfy_url or cfg.get("comfyui_base_url") or get_comfyui_base_url()
    o_status = ollama_health_check(o_url)
    c_status = ComfyUIClient(c_url).health_check()
    vision_models = list_ollama_vision_models(o_url) if o_status.get("ok") else []
    return {
        "ollama": o_status,
        "comfyui": c_status,
        "config": cfg,
        "bgm_files": _list_bgm_files(),
        "user_images": _list_user_images(),
        "vision_ollama_models": vision_models,
        "gemini_vision_models": DEFAULT_GEMINI_VISION_MODELS,
        "vision_styles": VISION_STYLE_PRESETS,
        "voices": {
            "edge_tts": EDGE_TTS_VOICES,
            "kittentts": KITTEN_TTS_VOICES,
        },
    }


@app.post("/api/config")
def api_save_config(payload: Dict[str, Any]):
    allowed_keys = {
        "ollama_base_url",
        "ollama_model",
        "image_provider",
        "comfyui_base_url",
        "comfyui_preset",
        "comfyui_steps",
        "comfyui_cfg",
        "comfyui_negative_prompt",
        "comfyui_custom_workflow",
        "comfyui_prompt_mode",
        "comfyui_prompt_model",
        "comfyui_prompt_language",
        "nanobanana2_api_base_url",
        "nanobanana2_api_key",
        "nanobanana2_model",
        "nanobanana2_aspect_ratio",
        "pexels_api_key",
        "pixabay_api_key",
        "gemini_api_key",
        "vision_provider",
        "vision_ollama_model",
        "gemini_vision_model",
        "vision_style",
        "vision_seconds_per_image",
        "aspect_ratio",
        "image_fit_mode",
        "target_duration_minutes",
        "image_count",
        "script_sentence_length",
        "tts_provider",
        "tts_voice",
        "enable_subtitles",
        "enable_ken_burns",
        "bgm_volume",
        "stt_provider",
        "whisper_model",
    }
    filtered = {k: v for k, v in payload.items() if k in allowed_keys}
    updated = save_config(filtered)
    return {"ok": True, "config": updated}


@app.get("/api/presets/workflow/{name}")
def api_preset_workflow(name: str):
    if name == "sd15":
        wf = build_sd15_workflow(
            prompt="{{PROMPT}}",
            negative_prompt="{{NEGATIVE_PROMPT}}",
            width=512,
            height=896,
            steps=20,
            cfg=7.0,
            seed=42,
        )
        wf["5"]["inputs"]["width"] = "{{WIDTH}}"
        wf["5"]["inputs"]["height"] = "{{HEIGHT}}"
        wf["3"]["inputs"]["seed"] = "{{SEED}}"
        wf["3"]["inputs"]["steps"] = "{{STEPS}}"
        wf["3"]["inputs"]["cfg"] = "{{CFG}}"
        return {"workflow": wf}
    wf = build_qwen_image_2_1_workflow(
        prompt="{{PROMPT}}",
        negative_prompt="{{NEGATIVE_PROMPT}}",
        width=768,
        height=1344,
        steps=8,
        cfg=1.0,
        seed=42,
    )
    wf["68"]["inputs"]["width"] = "{{WIDTH}}"
    wf["68"]["inputs"]["height"] = "{{HEIGHT}}"
    wf["70"]["inputs"]["seed"] = "{{SEED}}"
    wf["70"]["inputs"]["steps"] = "{{STEPS}}"
    wf["70"]["inputs"]["cfg"] = "{{CFG}}"
    return {"workflow": wf}


@app.post("/api/test/ollama")
def api_test_ollama(req: TestOllamaRequest):
    t0 = time.time()
    try:
        text = generate_text(
            "Reply with ONE short cheerful sentence confirming DGX Spark Ollama is ready for AI Video Studio.",
            model_name=req.ollama_model,
            base_url=req.ollama_base_url or get_ollama_base_url(),
        )
        return {"ok": True, "reply": text, "elapsed_sec": round(time.time() - t0, 2)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/test/comfyui")
@app.post("/api/test/image-source")
def api_test_image_source(req: TestImageSourceRequest):
    t0 = time.time()
    try:
        provider = (req.image_provider or "comfyui").lower()
        used_prompt = (req.prompt or "").strip()
        if provider == "comfyui" and not used_prompt:
            if req.custom_script.strip() or req.custom_description.strip() or req.topic.strip():
                prompt_model = (req.comfyui_prompt_model or "").strip() or (req.ollama_model or "").strip()
                res_p = preview_visual_prompts(
                    topic=req.topic,
                    script=req.custom_script,
                    description=req.custom_description,
                    image_count=1,
                    image_provider="comfyui",
                    prompt_mode=req.comfyui_prompt_mode,
                    visual_style=req.visual_style,
                    ollama_base_url=req.ollama_base_url or get_ollama_base_url(),
                    ollama_model=prompt_model,
                    prompt_language=req.comfyui_prompt_language,
                    video_language=req.language,
                )
                used_prompt = (res_p.get("prompts") or [""])[0]
        if not used_prompt:
            used_prompt = "A futuristic glowing AI data center in Taipei at sunset, cinematic 8k photography, vibrant neon reflections"

        if provider == "comfyui":
            client = ComfyUIClient(base_url=req.comfyui_base_url or get_comfyui_base_url(), timeout=300)
            img_bytes = client.generate_image(
                prompt=used_prompt,
                preset=req.comfyui_preset,
                aspect_ratio=req.aspect_ratio,
                negative_prompt=req.comfyui_negative_prompt,
                steps=req.comfyui_steps,
                cfg=req.comfyui_cfg,
                custom_workflow_json=req.comfyui_custom_workflow,
            )
        elif provider == "nanobanana2":
            img_bytes = fetch_nanobanana2_image(
                prompt=used_prompt,
                api_key=(req.nanobanana2_api_key or "").strip() or get_nanobanana2_api_key(),
                base_url=(req.nanobanana2_api_base_url or "").strip() or get_nanobanana2_api_base_url(),
                model=(req.nanobanana2_model or "").strip() or get_nanobanana2_model(),
                aspect_ratio=req.aspect_ratio,
            )
        elif provider == "pexels":
            img_bytes = fetch_pexels_image(
                query=used_prompt,
                api_key=(req.pexels_api_key or "").strip() or get_pexels_api_key(),
                aspect_ratio=req.aspect_ratio,
            )
        elif provider == "pixabay":
            img_bytes = fetch_pixabay_image(
                query=used_prompt,
                api_key=(req.pixabay_api_key or "").strip() or get_pixabay_api_key(),
                aspect_ratio=req.aspect_ratio,
            )
        elif provider == "free_stock":
            img_bytes = fetch_free_stock_image(
                query=used_prompt,
                aspect_ratio=req.aspect_ratio,
            )
        else:
            raise HTTPException(status_code=400, detail=f"不支援測試此來源：{provider}")

        test_dir = os.path.join(OUTPUTS_DIR, "_tests")
        os.makedirs(test_dir, exist_ok=True)
        fname = f"test_{provider}_{uuid.uuid4().hex[:8]}.png"
        with open(os.path.join(test_dir, fname), "wb") as f:
            f.write(img_bytes)
        return {
            "ok": True,
            "provider": provider,
            "used_prompt": used_prompt,
            "image_url": f"/outputs/_tests/{fname}",
            "elapsed_sec": round(time.time() - t0, 2),
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/images")
def api_list_user_images():
    return {"images": _list_user_images()}


@app.post("/api/images/upload")
async def api_upload_user_images(files: List[UploadFile] = File(...)):
    uploaded = []
    for file in files:
        orig_name = os.path.basename(file.filename or "image.png")
        ext = os.path.splitext(orig_name)[1].lower()
        if ext not in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
            raise HTTPException(status_code=400, detail=f"不支援的圖片格式：{orig_name}（請使用 PNG/JPG/WEBP/BMP）")
        raw = await file.read()
        try:
            with Image.open(io.BytesIO(raw)) as im:
                im.verify()
        except Exception:
            raise HTTPException(status_code=400, detail=f"檔案不是有效的圖片：{orig_name}")

        safe_stem = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in os.path.splitext(orig_name)[0])[:40] or "img"
        fname = f"{int(time.time()*1000)}_{uuid.uuid4().hex[:5]}_{safe_stem}{ext}"
        dest = os.path.join(USER_IMAGES_DIR, fname)
        with open(dest, "wb") as f:
            f.write(raw)
        uploaded.append({"filename": fname, "url": f"/user_images/{fname}"})
    return {"ok": True, "uploaded": uploaded, "images": _list_user_images()}


@app.delete("/api/images/{filename}")
def api_delete_user_image(filename: str):
    safe = os.path.basename(filename)
    path = os.path.join(USER_IMAGES_DIR, safe)
    if os.path.isfile(path):
        os.remove(path)
    return {"ok": True, "images": _list_user_images()}


@app.delete("/api/images")
def api_clear_user_images():
    for item in _list_user_images():
        p = os.path.join(USER_IMAGES_DIR, item["filename"])
        if os.path.isfile(p):
            os.remove(p)
    return {"ok": True, "images": []}


@app.post("/api/test/vision")
def api_test_vision(req: TestVisionRequest):
    t0 = time.time()
    tmp_path = None
    try:
        img_path = None
        if req.sample_image:
            cand = os.path.join(USER_IMAGES_DIR, os.path.basename(req.sample_image))
            if os.path.isfile(cand):
                img_path = cand
        if not img_path:
            # Generate a tiny test diagram image in memory
            tmp_path = os.path.join(OUTPUTS_DIR, "_tests", f"vision_probe_{uuid.uuid4().hex[:6]}.png")
            os.makedirs(os.path.dirname(tmp_path), exist_ok=True)
            im = Image.new("RGB", (512, 320), (18, 42, 88))
            im.save(tmp_path, format="PNG")
            img_path = tmp_path

        reply = analyze_single_image(
            image_path=img_path,
            prompt="Briefly describe what color/content you see in this image in one short Traditional Chinese sentence.",
            vision_provider=req.vision_provider,
            ollama_model=req.vision_ollama_model or get_vision_ollama_model(),
            ollama_base_url=req.ollama_base_url or get_ollama_base_url(),
            gemini_api_key=(req.gemini_api_key or "").strip() or get_gemini_api_key(),
            gemini_model=(req.gemini_vision_model or "").strip() or get_gemini_vision_model(),
            gemini_base_url=req.nanobanana2_api_base_url or get_nanobanana2_api_base_url(),
        )
        return {"ok": True, "reply": reply, "elapsed_sec": round(time.time() - t0, 2)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/api/analyze-images/start")
def api_start_analyze_images(req: AnalyzeImagesRequest):
    paths: List[str] = []
    for fname in req.uploaded_images:
        p = os.path.join(USER_IMAGES_DIR, os.path.basename(fname))
        if os.path.isfile(p):
            paths.append(p)
    if not paths:
        raise HTTPException(status_code=400, detail="請先上傳至少一張圖片再進行 AI 分析。")

    task_id = "ana_" + uuid.uuid4().hex[:8]
    init_state: Dict[str, Any] = {
        "task_id": task_id,
        "status": "running",
        "done": 0,
        "total": len(paths),
        "items": [],
        "error": None,
        "started_at": time.time(),
        "elapsed_sec": 0.0,
    }
    with _analyze_lock:
        _analyze_tasks[task_id] = init_state

    def worker():
        t0 = time.time()
        collected: List[Dict[str, str]] = []
        try:
            def on_prog(done: int, total: int, latest_txt: str):
                collected.append(
                    {
                        "filename": os.path.basename(paths[done - 1]),
                        "narration": latest_txt,
                    }
                )
                with _analyze_lock:
                    _analyze_tasks[task_id].update(
                        {
                            "done": done,
                            "total": total,
                            "items": list(collected),
                            "elapsed_sec": round(time.time() - t0, 1),
                        }
                    )

            items = analyze_images_for_narration(
                image_paths=paths,
                topic=req.topic,
                language=req.language,
                style=req.vision_style,
                custom_instruction=req.vision_instruction,
                seconds_per_image=req.vision_seconds_per_image,
                vision_provider=req.vision_provider,
                ollama_model=req.vision_ollama_model or get_vision_ollama_model(),
                ollama_base_url=req.ollama_base_url or get_ollama_base_url(),
                gemini_api_key=(req.gemini_api_key or "").strip() or get_gemini_api_key(),
                gemini_model=(req.gemini_vision_model or "").strip() or get_gemini_vision_model(),
                gemini_base_url=req.nanobanana2_api_base_url or get_nanobanana2_api_base_url(),
                progress_cb=on_prog,
            )
            with _analyze_lock:
                _analyze_tasks[task_id].update(
                    {
                        "status": "completed",
                        "done": len(items),
                        "total": len(paths),
                        "items": items,
                        "elapsed_sec": round(time.time() - t0, 1),
                    }
                )
        except Exception as e:
            with _analyze_lock:
                _analyze_tasks[task_id].update(
                    {
                        "status": "failed",
                        "error": str(e),
                        "elapsed_sec": round(time.time() - t0, 1),
                    }
                )

    threading.Thread(target=worker, daemon=True).start()
    return {"ok": True, "task_id": task_id, "total": len(paths)}


@app.get("/api/analyze-images/{task_id}")
def api_get_analyze_task(task_id: str):
    with _analyze_lock:
        task = _analyze_tasks.get(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="找不到分析任務")
        return dict(task)


@app.post("/api/analyze-images/single")
def api_analyze_single_image(req: AnalyzeSingleImageRequest):
    p = os.path.join(USER_IMAGES_DIR, os.path.basename(req.filename))
    if not os.path.isfile(p):
        raise HTTPException(status_code=404, detail="找不到該圖片檔案")
    t0 = time.time()
    try:
        items = analyze_images_for_narration(
            image_paths=[p],
            topic=req.topic,
            language=req.language,
            style=req.vision_style,
            custom_instruction=(
                (req.vision_instruction + "\n" if req.vision_instruction else "")
                + (f"Previous slide context: {req.prev_narration[-150:]}" if req.prev_narration else "")
            ),
            seconds_per_image=req.vision_seconds_per_image,
            vision_provider=req.vision_provider,
            ollama_model=req.vision_ollama_model or get_vision_ollama_model(),
            ollama_base_url=req.ollama_base_url or get_ollama_base_url(),
            gemini_api_key=(req.gemini_api_key or "").strip() or get_gemini_api_key(),
            gemini_model=(req.gemini_vision_model or "").strip() or get_gemini_vision_model(),
            gemini_base_url=req.nanobanana2_api_base_url or get_nanobanana2_api_base_url(),
        )
        return {
            "ok": True,
            "filename": os.path.basename(p),
            "narration": items[0]["narration"] if items else "",
            "elapsed_sec": round(time.time() - t0, 2),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/analyze-images")
def api_analyze_images(req: AnalyzeImagesRequest):
    paths: List[str] = []
    for fname in req.uploaded_images:
        p = os.path.join(USER_IMAGES_DIR, os.path.basename(fname))
        if os.path.isfile(p):
            paths.append(p)
    if not paths:
        raise HTTPException(status_code=400, detail="請先上傳至少一張圖片再進行 AI 分析。")

    t0 = time.time()
    try:
        items = analyze_images_for_narration(
            image_paths=paths,
            topic=req.topic,
            language=req.language,
            style=req.vision_style,
            custom_instruction=req.vision_instruction,
            seconds_per_image=req.vision_seconds_per_image,
            vision_provider=req.vision_provider,
            ollama_model=req.vision_ollama_model or get_vision_ollama_model(),
            ollama_base_url=req.ollama_base_url or get_ollama_base_url(),
            gemini_api_key=(req.gemini_api_key or "").strip() or get_gemini_api_key(),
            gemini_model=(req.gemini_vision_model or "").strip() or get_gemini_vision_model(),
            gemini_base_url=req.nanobanana2_api_base_url or get_nanobanana2_api_base_url(),
        )
        return {"ok": True, "items": items, "elapsed_sec": round(time.time() - t0, 2)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/preview-script")
def api_preview_script(req: PreviewScriptRequest):
    try:
        res = preview_script_with_ollama(
            topic=req.topic,
            niche=req.niche,
            language=req.language,
            sentence_length=req.script_sentence_length,
            ollama_base_url=req.ollama_base_url or get_ollama_base_url(),
            ollama_model=req.ollama_model,
            target_duration_minutes=req.target_duration_minutes,
        )
        return {"ok": True, **res}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/preview-image-prompts")
def api_preview_image_prompts(req: PreviewImagePromptsRequest):
    t0 = time.time()
    try:
        prompt_model = (req.comfyui_prompt_model or "").strip() or (req.ollama_model or "").strip()
        res = preview_visual_prompts(
            topic=req.topic,
            script=req.custom_script,
            description=req.custom_description,
            image_count=req.image_count,
            image_provider=req.image_provider,
            prompt_mode=req.comfyui_prompt_mode,
            visual_style=req.visual_style,
            ollama_base_url=req.ollama_base_url or get_ollama_base_url(),
            ollama_model=prompt_model,
            prompt_language=req.comfyui_prompt_language,
            video_language=req.language,
        )
        return {"ok": True, **res, "elapsed_sec": round(time.time() - t0, 2)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/bgm/upload")
async def api_upload_bgm(file: UploadFile = File(...)):
    name = os.path.basename(file.filename or "bgm.mp3")
    if not name.lower().endswith((".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac")):
        raise HTTPException(status_code=400, detail="僅支援音訊格式 (.mp3, .wav, .m4a, .ogg, .flac)")
    dest = os.path.join(SONGS_DIR, name)
    with open(dest, "wb") as f:
        f.write(await file.read())
    return {"ok": True, "filename": name, "bgm_files": _list_bgm_files()}


@app.post("/api/jobs")
def api_create_job(req: CreateJobRequest):
    if req.video_mode == "image_narration":
        if not req.uploaded_images:
            raise HTTPException(status_code=400, detail="請先上傳至少一張圖片，才能分析解說並製作影片。")
    else:
        if not req.topic.strip() and not req.niche.strip():
            raise HTTPException(status_code=400, detail="請至少填寫「影片主題」或「領域」其中一項。")
        if req.image_provider == "upload" and not req.uploaded_images:
            raise HTTPException(status_code=400, detail="請先上傳至少一張自備圖片，再開始製作影片。")

    job_id = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    params = req.model_dump()
    params["job_id"] = job_id

    initial_state = {
        "job_id": job_id,
        "status": "queued",
        "stage": "queued",
        "progress": 0,
        "topic": req.topic,
        "niche": req.niche,
        "language": req.language,
        "ollama_model": req.ollama_model,
        "image_provider": req.image_provider,
        "comfyui_preset": req.comfyui_preset,
        "aspect_ratio": req.aspect_ratio,
        "script": req.custom_script,
        "title": "",
        "description": "",
        "image_prompts": [],
        "images": [],
        "video_url": None,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "logs": ["[系統] 任務已加入排程，準備啟動..."],
        "error": None,
    }
    cancel_event = threading.Event()
    with _jobs_lock:
        _jobs[job_id] = initial_state
        _job_cancel_events[job_id] = cancel_event

    def worker():
        def on_update(st: Dict[str, Any]):
            with _jobs_lock:
                _jobs[job_id] = st

        final_state = run_video_pipeline(params, on_update=on_update, cancel_event=cancel_event)
        with _jobs_lock:
            _jobs[job_id] = final_state
            _job_cancel_events.pop(job_id, None)

    threading.Thread(target=worker, daemon=True).start()
    return {"ok": True, "job_id": job_id}


@app.post("/api/jobs/{job_id}/cancel")
def api_cancel_job(job_id: str):
    safe_id = os.path.basename(job_id)
    with _jobs_lock:
        ev = _job_cancel_events.get(safe_id)
        if ev is None:
            raise HTTPException(status_code=400, detail="此任務目前不在執行中。")
        ev.set()
    return {"ok": True, "job_id": safe_id}


@app.get("/api/jobs")
def api_list_jobs():
    disk = _load_disk_jobs()
    with _jobs_lock:
        merged = {**disk, **_jobs}
    items = sorted(merged.values(), key=lambda x: x.get("created_at", ""), reverse=True)
    return {"jobs": items}


@app.get("/api/jobs/{job_id}")
def api_get_job(job_id: str):
    with _jobs_lock:
        if job_id in _jobs:
            return _jobs[job_id]
    meta_path = os.path.join(OUTPUTS_DIR, os.path.basename(job_id), "meta.json")
    if os.path.isfile(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)
    raise HTTPException(status_code=404, detail="找不到該影片任務")


@app.delete("/api/jobs/{job_id}")
def api_delete_job(job_id: str):
    safe_id = os.path.basename(job_id)
    with _jobs_lock:
        if safe_id in _jobs and _jobs[safe_id].get("status") == "running":
            raise HTTPException(status_code=400, detail="任務正在執行中，無法刪除")
        _jobs.pop(safe_id, None)
    target = os.path.join(OUTPUTS_DIR, safe_id)
    if os.path.isdir(target):
        shutil.rmtree(target)
    return {"ok": True}
