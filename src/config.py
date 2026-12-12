import json
import os
import srt_equalizer
from typing import Any, Dict

from termcolor import colored

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config() -> Dict[str, Any]:
    cfg_path = os.path.join(ROOT_DIR, "config.json")
    if not os.path.exists(cfg_path):
        example_path = os.path.join(ROOT_DIR, "config.example.json")
        if os.path.exists(example_path):
            with open(example_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}
    with open(cfg_path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_config(updates: Dict[str, Any]) -> Dict[str, Any]:
    cfg = load_config()
    cfg.update(updates)
    with open(os.path.join(ROOT_DIR, "config.json"), "w", encoding="utf-8") as file:
        json.dump(cfg, file, indent=2, ensure_ascii=False)
    return cfg


def assert_folder_structure() -> None:
    """Make sure that the necessary folder structure is present."""
    for folder in (".mp", "outputs", "Songs", "user_images"):
        path = os.path.join(ROOT_DIR, folder)
        if not os.path.exists(path):
            if get_verbose():
                print(colored(f"=> Creating {folder} folder at {path}", "green"))
            os.makedirs(path, exist_ok=True)


def get_first_time_running() -> bool:
    return not os.path.exists(os.path.join(ROOT_DIR, ".mp"))


def get_email_credentials() -> dict:
    return load_config().get("email", {})


def get_verbose() -> bool:
    return bool(load_config().get("verbose", True))


def get_firefox_profile_path() -> str:
    return load_config().get("firefox_profile", "")


def get_headless() -> bool:
    return bool(load_config().get("headless", False))


def get_ollama_base_url() -> str:
    return load_config().get("ollama_base_url", "http://127.0.0.1:11434")


def get_ollama_model() -> str:
    return load_config().get("ollama_model", "")


def get_image_provider() -> str:
    return load_config().get("image_provider", "comfyui")


def get_comfyui_base_url() -> str:
    return load_config().get("comfyui_base_url", "http://127.0.0.1:8188")


def get_comfyui_preset() -> str:
    return load_config().get("comfyui_preset", "qwen_image_2_1")


def get_comfyui_steps() -> int:
    val = load_config().get("comfyui_steps")
    return int(val) if val is not None else 8


def get_comfyui_cfg() -> float:
    val = load_config().get("comfyui_cfg")
    return float(val) if val is not None else 1.0


def get_comfyui_negative_prompt() -> str:
    return load_config().get(
        "comfyui_negative_prompt",
        "low quality, blurry, watermark, text, logo, bad anatomy, extra digits, extra limbs",
    )


def get_comfyui_custom_workflow() -> str:
    return load_config().get("comfyui_custom_workflow", "")


def get_comfyui_prompt_mode() -> str:
    return load_config().get("comfyui_prompt_mode", "ollama_generate")


def get_comfyui_prompt_model() -> str:
    return load_config().get("comfyui_prompt_model", "")


def get_comfyui_prompt_language() -> str:
    return load_config().get("comfyui_prompt_language", "en")


def get_pexels_api_key() -> str:
    configured = load_config().get("pexels_api_key", "")
    return configured or os.environ.get("PEXELS_API_KEY", "")


def get_pixabay_api_key() -> str:
    configured = load_config().get("pixabay_api_key", "")
    return configured or os.environ.get("PIXABAY_API_KEY", "")


def get_gemini_api_key() -> str:
    cfg = load_config()
    configured = (cfg.get("gemini_api_key") or cfg.get("nanobanana2_api_key") or "").strip()
    return configured or os.environ.get("GEMINI_API_KEY", "")


def get_vision_provider() -> str:
    return load_config().get("vision_provider", "ollama")


def get_vision_ollama_model() -> str:
    return load_config().get("vision_ollama_model", "gemma4:31b")


def get_gemini_vision_model() -> str:
    return load_config().get("gemini_vision_model", "gemini-2.5-flash")


def get_aspect_ratio() -> str:
    return load_config().get("aspect_ratio", "9:16")


def get_image_fit_mode() -> str:
    return load_config().get("image_fit_mode", "white_frame")


def get_image_count() -> int:
    val = load_config().get("image_count")
    return max(1, int(val)) if val is not None else 5


def get_tts_provider() -> str:
    return load_config().get("tts_provider", "edge_tts")


def get_enable_subtitles() -> bool:
    return bool(load_config().get("enable_subtitles", True))


def get_enable_ken_burns() -> bool:
    return bool(load_config().get("enable_ken_burns", True))


def get_bgm_volume() -> float:
    val = load_config().get("bgm_volume")
    return float(val) if val is not None else 0.12


def get_twitter_language() -> str:
    return load_config().get("twitter_language", "English")


def get_nanobanana2_api_base_url() -> str:
    return load_config().get(
        "nanobanana2_api_base_url",
        "https://generativelanguage.googleapis.com/v1beta",
    )


def get_nanobanana2_api_key() -> str:
    configured = load_config().get("nanobanana2_api_key", "")
    return configured or os.environ.get("GEMINI_API_KEY", "")


def get_nanobanana2_model() -> str:
    return load_config().get("nanobanana2_model", "gemini-3.1-flash-image-preview")


def get_nanobanana2_aspect_ratio() -> str:
    return load_config().get("nanobanana2_aspect_ratio", "9:16")


def get_threads() -> int:
    return int(load_config().get("threads", 4))


def get_zip_url() -> str:
    return load_config().get("zip_url", "")


def get_is_for_kids() -> bool:
    return bool(load_config().get("is_for_kids", False))


def get_google_maps_scraper_zip_url() -> str:
    return load_config().get("google_maps_scraper", "")


def get_google_maps_scraper_niche() -> str:
    return load_config().get("google_maps_scraper_niche", "")


def get_scraper_timeout() -> int:
    return int(load_config().get("scraper_timeout") or 300)


def get_outreach_message_subject() -> str:
    return load_config().get("outreach_message_subject", "I have a question...")


def get_outreach_message_body_file() -> str:
    return load_config().get("outreach_message_body_file", "outreach_message.html")


def get_tts_voice() -> str:
    return load_config().get("tts_voice", "zh-TW-HsiaoChenNeural")


def get_assemblyai_api_key() -> str:
    return load_config().get("assembly_ai_api_key", "")


def get_stt_provider() -> str:
    return load_config().get("stt_provider", "local_whisper")


def get_whisper_model() -> str:
    return load_config().get("whisper_model", "base")


def get_whisper_device() -> str:
    return load_config().get("whisper_device", "cpu")


def get_whisper_compute_type() -> str:
    return load_config().get("whisper_compute_type", "int8")


def equalize_subtitles(srt_path: str, max_chars: int = 16) -> None:
    srt_equalizer.equalize_srt_file(srt_path, srt_path, max_chars)


def get_font() -> str:
    return load_config().get("font", "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc")


def get_fonts_dir() -> str:
    return os.path.join(ROOT_DIR, "fonts")


def get_resolved_font_path() -> str:
    font = get_font()
    if os.path.isabs(font) and os.path.exists(font):
        return font
    local_candidate = os.path.join(get_fonts_dir(), font)
    if os.path.exists(local_candidate):
        return local_candidate
    for fallback in (
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        os.path.join(get_fonts_dir(), "bold_font.ttf"),
    ):
        if os.path.exists(fallback):
            return fallback
    return font


def get_imagemagick_path() -> str:
    return load_config().get("imagemagick_path", "/usr/bin/convert")


def get_script_sentence_length() -> int:
    val = load_config().get("script_sentence_length")
    return int(val) if val is not None else 5


def get_post_bridge_config() -> dict:
    defaults = {
        "enabled": False,
        "api_key": "",
        "platforms": ["tiktok", "instagram"],
        "account_ids": [],
        "auto_crosspost": False,
    }
    supported_platforms = {"tiktok", "instagram"}
    config_json = load_config()
    raw_config = config_json.get("post_bridge", {})
    if not isinstance(raw_config, dict):
        raw_config = {}

    raw_platforms = raw_config.get("platforms")
    normalized_platforms = []
    seen_platforms = set()

    if raw_platforms is None:
        normalized_platforms = defaults["platforms"].copy()
    elif isinstance(raw_platforms, list):
        for platform in raw_platforms:
            normalized_platform = str(platform).strip().lower()
            if (
                normalized_platform in supported_platforms
                and normalized_platform not in seen_platforms
            ):
                normalized_platforms.append(normalized_platform)
                seen_platforms.add(normalized_platform)

    raw_account_ids = raw_config.get("account_ids", defaults["account_ids"])
    normalized_account_ids = []
    if isinstance(raw_account_ids, list):
        for account_id in raw_account_ids:
            try:
                normalized_account_ids.append(int(account_id))
            except (TypeError, ValueError):
                continue

    api_key = str(raw_config.get("api_key", "")).strip()
    if not api_key:
        api_key = os.environ.get("POST_BRIDGE_API_KEY", "").strip()

    return {
        "enabled": bool(raw_config.get("enabled", defaults["enabled"])),
        "api_key": api_key,
        "platforms": normalized_platforms,
        "account_ids": normalized_account_ids,
        "auto_crosspost": bool(
            raw_config.get("auto_crosspost", defaults["auto_crosspost"])
        ),
    }
