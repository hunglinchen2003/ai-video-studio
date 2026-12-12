import asyncio
import os
import re
import subprocess
import tempfile
import time
from typing import Callable, List, Optional

from config import ROOT_DIR, get_tts_provider, get_tts_voice

KITTEN_MODEL = "KittenML/kitten-tts-mini-0.8"
KITTEN_SAMPLE_RATE = 24000

EDGE_TTS_VOICES = [
    {"id": "zh-TW-HsiaoChenNeural", "label": "繁體中文 - 曉臻 (女聲)"},
    {"id": "zh-TW-YunJheNeural", "label": "繁體中文 - 雲哲 (男聲)"},
    {"id": "zh-TW-HsiaoYuNeural", "label": "繁體中文 - 曉雨 (女聲)"},
    {"id": "zh-CN-XiaoxiaoNeural", "label": "簡體中文 - 曉曉 (女聲)"},
    {"id": "zh-CN-YunxiNeural", "label": "簡體中文 - 雲希 (男聲)"},
    {"id": "en-US-AriaNeural", "label": "English (US) - Aria (Female)"},
    {"id": "en-US-ChristopherNeural", "label": "English (US) - Christopher (Male)"},
    {"id": "en-US-GuyNeural", "label": "English (US) - Guy (Male)"},
    {"id": "ja-JP-NanamiNeural", "label": "日本語 - 七海 (女聲)"},
    {"id": "ja-JP-KeitaNeural", "label": "日本語 - 圭太 (男聲)"},
]

KITTEN_TTS_VOICES = [
    {"id": "Jasper", "label": "KittenTTS (Offline EN) - Jasper"},
    {"id": "Bella", "label": "KittenTTS (Offline EN) - Bella"},
    {"id": "Luna", "label": "KittenTTS (Offline EN) - Luna"},
    {"id": "Bruno", "label": "KittenTTS (Offline EN) - Bruno"},
    {"id": "Rosie", "label": "KittenTTS (Offline EN) - Rosie"},
    {"id": "Hugo", "label": "KittenTTS (Offline EN) - Hugo"},
    {"id": "Kiki", "label": "KittenTTS (Offline EN) - Kiki"},
    {"id": "Leo", "label": "KittenTTS (Offline EN) - Leo"},
]


def split_tts_chunks(text: str, max_chars: int = 500) -> List[str]:
    """Splits long narration text cleanly on sentence boundaries for reliable long-form TTS."""
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    parts = re.split(r"([。！？!?\n]+|(?<!\d)\.(?!\d)\s+)", text)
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

    chunks: List[str] = []
    cur = ""
    for sent in sentences:
        if len(sent) > max_chars:
            if cur:
                chunks.append(cur.strip())
                cur = ""
            # Hard-split overly long sentence on commas or length
            sub = re.split(r"([，、；,;]+)", sent)
            sbuf = ""
            for sp in sub:
                if len(sbuf) + len(sp) > max_chars and sbuf.strip():
                    chunks.append(sbuf.strip())
                    sbuf = sp
                else:
                    sbuf += sp
            if sbuf.strip():
                while len(sbuf) > max_chars:
                    chunks.append(sbuf[:max_chars].strip())
                    sbuf = sbuf[max_chars:]
                if sbuf.strip():
                    chunks.append(sbuf.strip())
        elif len(cur) + len(sent) + 1 > max_chars and cur:
            chunks.append(cur.strip())
            cur = sent
        else:
            cur = (cur + " " + sent).strip() if cur else sent
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


class TTS:
    def __init__(
        self,
        provider: Optional[str] = None,
        voice: Optional[str] = None,
        rate: str = "+0%",
    ) -> None:
        self._provider = (provider or get_tts_provider() or "edge_tts").lower()
        self._voice = voice or get_tts_voice()
        self._rate = rate
        self._kitten_model = None

        if self._provider == "kittentts":
            self._ensure_kitten()

    def _ensure_kitten(self):
        if self._kitten_model is None:
            from kittentts import KittenTTS as KittenModel

            self._kitten_model = KittenModel(KITTEN_MODEL)

    async def _synthesize_edge_async(self, text: str, mp3_path: str) -> None:
        import edge_tts

        voice = self._voice or "zh-TW-HsiaoChenNeural"
        if not any(v["id"] == voice for v in EDGE_TTS_VOICES) and "-" not in voice:
            voice = "en-US-AriaNeural"
        communicate = edge_tts.Communicate(text, voice=voice, rate=self._rate)
        await communicate.save(mp3_path)

    def _synthesize_single_chunk(self, text: str, wav_path: str) -> None:
        if self._provider == "kittentts":
            import soundfile as sf

            self._ensure_kitten()
            voice = self._voice if self._voice in {v["id"] for v in KITTEN_TTS_VOICES} else "Jasper"
            audio = self._kitten_model.generate(text, voice=voice)
            sf.write(wav_path, audio, KITTEN_SAMPLE_RATE)
            return

        # edge_tts with automatic retry for long-form reliability
        last_err: Optional[Exception] = None
        for attempt in range(3):
            mp3_tmp = f"{wav_path}.{attempt}.mp3"
            try:
                asyncio.run(self._synthesize_edge_async(text, mp3_tmp))
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-i",
                        mp3_tmp,
                        "-ar",
                        "24000",
                        "-ac",
                        "1",
                        wav_path,
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return
            except Exception as e:
                last_err = e
                time.sleep(1.5 * (attempt + 1))
            finally:
                if os.path.exists(mp3_tmp):
                    os.remove(mp3_tmp)
        raise RuntimeError(f"Edge TTS 語音合成失敗（已重試 3 次）：{last_err}")

    def synthesize(
        self,
        text: str,
        output_file: str = os.path.join(ROOT_DIR, ".mp", "audio.wav"),
        progress_cb: Optional[Callable[[int, int], None]] = None,
        cancel_check: Optional[Callable[[], None]] = None,
    ) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
        cjk_ratio = len(re.findall(r"[\u4e00-\u9fff\u3040-\u30ff]", text)) / max(1, len(text))
        max_chars = 420 if cjk_ratio > 0.25 else 900
        if self._provider == "kittentts":
            max_chars = min(max_chars, 350)

        chunks = split_tts_chunks(text, max_chars=max_chars)
        if not chunks:
            raise ValueError("旁白腳本為空，無法合成語音。")

        if len(chunks) == 1:
            if cancel_check:
                cancel_check()
            self._synthesize_single_chunk(chunks[0], output_file)
            if progress_cb:
                progress_cb(1, 1)
            return output_file

        # Multi-chunk synthesis for long-form (up to 60 minutes)
        with tempfile.TemporaryDirectory(prefix="mpv2_tts_") as tmpdir:
            chunk_wavs: List[str] = []
            for idx, chunk_text in enumerate(chunks):
                if cancel_check:
                    cancel_check()
                part_wav = os.path.join(tmpdir, f"chunk_{idx:04d}.wav")
                self._synthesize_single_chunk(chunk_text, part_wav)
                chunk_wavs.append(part_wav)
                if progress_cb:
                    progress_cb(idx + 1, len(chunks))

            list_file = os.path.join(tmpdir, "concat_audio.txt")
            with open(list_file, "w", encoding="utf-8") as f:
                for p in chunk_wavs:
                    f.write(f"file '{p}'\n")

            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    list_file,
                    "-ar",
                    "24000",
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    output_file,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        return output_file
