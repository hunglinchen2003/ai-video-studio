import base64
import io
from typing import Optional, Set

import requests
from PIL import Image

USER_AGENT = "MoneyPrinterV2-DGXSpark/1.0 (https://github.com/FujiwaraChoki/MoneyPrinterV2)"


def _download_valid_image(url: str, timeout: int = 30, min_side: int = 320) -> Optional[bytes]:
    try:
        r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
        r.raise_for_status()
        data = r.content
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
        with Image.open(io.BytesIO(data)) as im:
            if min(im.width, im.height) < min_side:
                return None
            out = io.BytesIO()
            im.convert("RGB").save(out, format="PNG")
            return out.getvalue()
    except Exception:
        return None


def fetch_nanobanana2_image(
    prompt: str,
    api_key: str,
    base_url: str = "https://generativelanguage.googleapis.com/v1beta",
    model: str = "gemini-3.1-flash-image-preview",
    aspect_ratio: str = "9:16",
    timeout: int = 180,
) -> bytes:
    """MoneyPrinterV2's built-in Nano Banana 2 (Google Gemini Image API) provider."""
    if not api_key or not api_key.strip():
        raise RuntimeError("尚未設定 Nano Banana 2 / Gemini API Key，請先在介面或 config.json 填入。")

    endpoint = f"{base_url.rstrip('/')}/models/{model}:generateContent"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseModalities": ["IMAGE"],
            "imageConfig": {"aspectRatio": aspect_ratio},
        },
    }
    resp = requests.post(
        endpoint,
        headers={"x-goog-api-key": api_key.strip(), "Content-Type": "application/json"},
        json=payload,
        timeout=timeout,
    )
    if not resp.ok:
        raise RuntimeError(f"Nano Banana 2 API 錯誤 ({resp.status_code}): {resp.text[:400]}")
    body = resp.json()
    for candidate in body.get("candidates", []):
        content = candidate.get("content", {})
        for part in content.get("parts", []):
            inline_data = part.get("inlineData") or part.get("inline_data")
            if not inline_data:
                continue
            data = inline_data.get("data")
            mime_type = str(inline_data.get("mimeType") or inline_data.get("mime_type", ""))
            if data and mime_type.startswith("image/"):
                return base64.b64decode(data)
    raise RuntimeError(f"Nano Banana 2 API 未回傳圖片內容：{str(body)[:300]}")


def fetch_pexels_image(
    query: str,
    api_key: str,
    aspect_ratio: str = "9:16",
    used_urls: Optional[Set[str]] = None,
) -> bytes:
    """Downloads a high-res photo from Pexels Stock Photos API."""
    if not api_key or not api_key.strip():
        raise RuntimeError("尚未設定 Pexels API Key（可至 pexels.com/api 免費申請）。")

    used = used_urls if used_urls is not None else set()
    orientation = "portrait" if aspect_ratio in ("9:16", "4:5") else ("landscape" if aspect_ratio == "16:9" else "square")
    resp = requests.get(
        "https://api.pexels.com/v1/search",
        headers={"Authorization": api_key.strip(), "User-Agent": USER_AGENT},
        params={"query": query, "orientation": orientation, "per_page": 15},
        timeout=20,
    )
    if not resp.ok:
        raise RuntimeError(f"Pexels API 錯誤 ({resp.status_code}): {resp.text[:300]}")
    photos = resp.json().get("photos", [])
    if not photos:
        # Retry without orientation constraint
        resp = requests.get(
            "https://api.pexels.com/v1/search",
            headers={"Authorization": api_key.strip(), "User-Agent": USER_AGENT},
            params={"query": query, "per_page": 15},
            timeout=20,
        )
        photos = resp.json().get("photos", []) if resp.ok else []

    for photo in photos:
        src = photo.get("src", {})
        url = src.get("large2x") or src.get("original") or src.get("large")
        if not url or url in used:
            continue
        img_bytes = _download_valid_image(url)
        if img_bytes:
            used.add(url)
            return img_bytes

    raise RuntimeError(f"Pexels 找不到關鍵字「{query}」的可用圖片。")


def fetch_pixabay_image(
    query: str,
    api_key: str,
    aspect_ratio: str = "9:16",
    used_urls: Optional[Set[str]] = None,
) -> bytes:
    """Downloads a high-res photo from Pixabay Stock Photos API."""
    if not api_key or not api_key.strip():
        raise RuntimeError("尚未設定 Pixabay API Key（可至 pixabay.com/api/docs 免費申請）。")

    used = used_urls if used_urls is not None else set()
    orientation = "vertical" if aspect_ratio in ("9:16", "4:5") else ("horizontal" if aspect_ratio == "16:9" else "all")
    resp = requests.get(
        "https://pixabay.com/api/",
        headers={"User-Agent": USER_AGENT},
        params={
            "key": api_key.strip(),
            "q": query[:95],
            "image_type": "photo",
            "orientation": orientation,
            "safesearch": "true",
            "per_page": 15,
        },
        timeout=20,
    )
    if not resp.ok:
        raise RuntimeError(f"Pixabay API 錯誤 ({resp.status_code}): {resp.text[:300]}")
    hits = resp.json().get("hits", [])
    if not hits:
        resp = requests.get(
            "https://pixabay.com/api/",
            headers={"User-Agent": USER_AGENT},
            params={"key": api_key.strip(), "q": query[:95], "image_type": "photo", "safesearch": "true", "per_page": 15},
            timeout=20,
        )
        hits = resp.json().get("hits", []) if resp.ok else []

    for hit in hits:
        url = hit.get("largeImageURL") or hit.get("webformatURL")
        if not url or url in used:
            continue
        img_bytes = _download_valid_image(url)
        if img_bytes:
            used.add(url)
            return img_bytes

    raise RuntimeError(f"Pixabay 找不到關鍵字「{query}」的可用圖片。")


def fetch_wikimedia_image(
    query: str,
    used_urls: Optional[Set[str]] = None,
) -> Optional[bytes]:
    used = used_urls if used_urls is not None else set()
    try:
        r = requests.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": f"filetype:bitmap {query}",
                "gsrnamespace": 6,
                "gsrlimit": 15,
                "prop": "imageinfo",
                "iiprop": "url|size|mime",
                "iiurlwidth": 1280,
                "format": "json",
            },
            headers={"User-Agent": USER_AGENT},
            timeout=15,
        )
        if not r.ok:
            return None
        pages = r.json().get("query", {}).get("pages", {})
        for page in pages.values():
            infos = page.get("imageinfo") or []
            if not infos:
                continue
            ii = infos[0]
            mime = str(ii.get("mime", ""))
            if not mime.startswith("image/") or "svg" in mime or "gif" in mime or "tiff" in mime:
                continue
            url = ii.get("thumburl") or ii.get("url")
            if not url or url in used:
                continue
            img_bytes = _download_valid_image(url)
            if img_bytes:
                used.add(url)
                return img_bytes
    except Exception:
        return None
    return None


def fetch_openverse_image(
    query: str,
    aspect_ratio: str = "9:16",
    used_urls: Optional[Set[str]] = None,
) -> Optional[bytes]:
    used = used_urls if used_urls is not None else set()
    ar_param = "tall" if aspect_ratio in ("9:16", "4:5") else ("wide" if aspect_ratio == "16:9" else "square")
    for params in (
        {"q": query, "aspect_ratio": ar_param, "page_size": 15, "mature": "false"},
        {"q": query, "page_size": 15, "mature": "false"},
    ):
        try:
            r = requests.get(
                "https://api.openverse.org/v1/images/",
                params=params,
                headers={"User-Agent": USER_AGENT},
                timeout=12,
            )
            if not r.ok:
                continue
            for item in r.json().get("results", []):
                url = item.get("url")
                if not url or url in used:
                    continue
                img_bytes = _download_valid_image(url, timeout=15)
                if img_bytes:
                    used.add(url)
                    return img_bytes
        except Exception:
            continue
    return None


def fetch_free_stock_image(
    query: str,
    aspect_ratio: str = "9:16",
    used_urls: Optional[Set[str]] = None,
) -> bytes:
    """No-API-Key free stock photo search (Openverse CC + Wikimedia Commons fallback)."""
    img = fetch_openverse_image(query, aspect_ratio=aspect_ratio, used_urls=used_urls)
    if img:
        return img
    img = fetch_wikimedia_image(query, used_urls=used_urls)
    if img:
        return img
    # Broaden query to first 2 words as fallback
    short_q = " ".join(query.split()[:2]).strip()
    if short_q and short_q != query:
        img = fetch_openverse_image(short_q, aspect_ratio=aspect_ratio, used_urls=used_urls)
        if img:
            return img
        img = fetch_wikimedia_image(short_q, used_urls=used_urls)
        if img:
            return img
    raise RuntimeError(f"免費公開圖庫找不到關鍵字「{query}」的可用高解析度圖片，請嘗試較通用的英文關鍵字或切換其他圖片來源。")
