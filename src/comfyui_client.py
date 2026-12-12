import copy
import json
import random
import time
import uuid
from typing import Any, Dict, Optional, Tuple

import requests


ASPECT_DIMENSIONS: Dict[str, Tuple[int, int]] = {
    "9:16": (768, 1344),
    "16:9": (1344, 768),
    "1:1": (1024, 1024),
    "4:5": (896, 1120),
}

SD15_ASPECT_DIMENSIONS: Dict[str, Tuple[int, int]] = {
    "9:16": (512, 896),
    "16:9": (896, 512),
    "1:1": (512, 512),
    "4:5": (512, 640),
}


def build_qwen_image_2_1_workflow(
    prompt: str,
    negative_prompt: str = "low quality, blurry, watermark, text, logo, bad anatomy, extra digits, extra limbs",
    width: int = 768,
    height: int = 1344,
    steps: int = 8,
    cfg: float = 1.0,
    seed: Optional[int] = None,
    unet_name: str = "qwen_image_2.1_int8_convrot.safetensors",
    clip_name: str = "qwen3vl_8b_int8_convrot.safetensors",
    vae_name: str = "qwen_image_2.1_vae_bf16.safetensors",
) -> Dict[str, Any]:
    if seed is None or seed < 0:
        seed = random.randint(1, 2**31 - 1)
    return {
        "62": {
            "inputs": {
                "clip_name": clip_name,
                "type": "lumina2",
                "device": "default",
            },
            "class_type": "CLIPLoader",
        },
        "63": {
            "inputs": {"vae_name": vae_name},
            "class_type": "VAELoader",
        },
        "66": {
            "inputs": {
                "unet_name": unet_name,
                "weight_dtype": "default",
            },
            "class_type": "UNETLoader",
        },
        "69": {
            "inputs": {
                "shift": 3.0,
                "sampling": "flow",
                "model": ["66", 0],
            },
            "class_type": "ModelSamplingAuraFlow",
        },
        "67": {
            "inputs": {"text": prompt, "clip": ["62", 0]},
            "class_type": "CLIPTextEncode",
        },
        "71": {
            "inputs": {"text": negative_prompt, "clip": ["62", 0]},
            "class_type": "CLIPTextEncode",
        },
        "68": {
            "inputs": {"width": int(width), "height": int(height), "batch_size": 1},
            "class_type": "EmptySD3LatentImage",
        },
        "70": {
            "inputs": {
                "seed": int(seed),
                "steps": int(steps),
                "cfg": float(cfg),
                "sampler_name": "res_multistep",
                "scheduler": "simple",
                "denoise": 1.0,
                "model": ["69", 0],
                "positive": ["67", 0],
                "negative": ["71", 0],
                "latent_image": ["68", 0],
            },
            "class_type": "KSampler",
        },
        "65": {
            "inputs": {"samples": ["70", 0], "vae": ["63", 0]},
            "class_type": "VAEDecode",
        },
        "9": {
            "inputs": {"filename_prefix": "mpv2", "images": ["65", 0]},
            "class_type": "SaveImage",
        },
    }


def build_sd15_workflow(
    prompt: str,
    negative_prompt: str = "low quality, blurry, watermark, text, logo, bad anatomy, extra limbs",
    width: int = 512,
    height: int = 896,
    steps: int = 20,
    cfg: float = 7.0,
    seed: Optional[int] = None,
    checkpoint: str = "v1-5-pruned-emaonly-fp16.safetensors",
) -> Dict[str, Any]:
    if seed is None or seed < 0:
        seed = random.randint(1, 2**31 - 1)
    return {
        "4": {
            "inputs": {"ckpt_name": checkpoint},
            "class_type": "CheckpointLoaderSimple",
        },
        "5": {
            "inputs": {"width": int(width), "height": int(height), "batch_size": 1},
            "class_type": "EmptyLatentImage",
        },
        "6": {
            "inputs": {"text": prompt, "clip": ["4", 1]},
            "class_type": "CLIPTextEncode",
        },
        "7": {
            "inputs": {"text": negative_prompt, "clip": ["4", 1]},
            "class_type": "CLIPTextEncode",
        },
        "3": {
            "inputs": {
                "seed": int(seed),
                "steps": int(steps),
                "cfg": float(cfg),
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": 1.0,
                "model": ["4", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0],
            },
            "class_type": "KSampler",
        },
        "8": {
            "inputs": {"samples": ["3", 0], "vae": ["4", 2]},
            "class_type": "VAEDecode",
        },
        "9": {
            "inputs": {"filename_prefix": "mpv2_sd15", "images": ["8", 0]},
            "class_type": "SaveImage",
        },
    }


def _substitute_placeholders(obj: Any, replacements: Dict[str, Any]) -> Any:
    if isinstance(obj, dict):
        return {k: _substitute_placeholders(v, replacements) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_substitute_placeholders(v, replacements) for v in obj]
    if isinstance(obj, str):
        if obj in replacements:
            return replacements[obj]
        result = obj
        for k, v in replacements.items():
            if k in result:
                result = result.replace(k, str(v))
        return result
    return obj


class ComfyUIClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8188", timeout: int = 300) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def health_check(self) -> Dict[str, Any]:
        try:
            r = requests.get(f"{self.base_url}/system_stats", timeout=5)
            r.raise_for_status()
            data = r.json()
            devices = data.get("devices", [])
            gpu_name = devices[0].get("name", "Unknown") if devices else "CPU"
            vram_free_gb = round(devices[0].get("vram_free", 0) / (1024**3), 1) if devices else 0
            vram_total_gb = round(devices[0].get("vram_total", 0) / (1024**3), 1) if devices else 0
            return {
                "ok": True,
                "url": self.base_url,
                "version": data.get("system", {}).get("comfyui_version", ""),
                "gpu": gpu_name,
                "vram_free_gb": vram_free_gb,
                "vram_total_gb": vram_total_gb,
            }
        except Exception as e:
            return {"ok": False, "url": self.base_url, "error": str(e)}

    def queue_prompt(self, workflow: Dict[str, Any]) -> str:
        client_id = str(uuid.uuid4())
        resp = requests.post(
            f"{self.base_url}/prompt",
            json={"prompt": workflow, "client_id": client_id},
            timeout=30,
        )
        if not resp.ok:
            raise RuntimeError(f"ComfyUI /prompt failed ({resp.status_code}): {resp.text[:500]}")
        data = resp.json()
        if data.get("node_errors"):
            raise RuntimeError(f"ComfyUI node errors: {json.dumps(data['node_errors'])}")
        prompt_id = data.get("prompt_id")
        if not prompt_id:
            raise RuntimeError(f"ComfyUI did not return prompt_id: {data}")
        return prompt_id

    def wait_for_image(self, prompt_id: str) -> bytes:
        deadline = time.time() + self.timeout
        while time.time() < deadline:
            r = requests.get(f"{self.base_url}/history/{prompt_id}", timeout=15)
            r.raise_for_status()
            history = r.json()
            if prompt_id in history:
                entry = history[prompt_id]
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI execution error: {status}")
                outputs = entry.get("outputs", {})
                for node_out in outputs.values():
                    images = node_out.get("images") or []
                    if images:
                        img_meta = images[0]
                        params = {
                            "filename": img_meta["filename"],
                            "subfolder": img_meta.get("subfolder", ""),
                            "type": img_meta.get("type", "output"),
                        }
                        img_resp = requests.get(f"{self.base_url}/view", params=params, timeout=60)
                        img_resp.raise_for_status()
                        return img_resp.content
                if status.get("completed"):
                    raise RuntimeError("ComfyUI job completed without producing any image outputs.")
            time.sleep(1.0)
        raise TimeoutError(f"ComfyUI prompt {prompt_id} timed out after {self.timeout}s")

    def generate_image(
        self,
        prompt: str,
        preset: str = "qwen_image_2_1",
        aspect_ratio: str = "9:16",
        negative_prompt: str = "low quality, blurry, watermark, text, logo, bad anatomy, extra limbs",
        steps: Optional[int] = None,
        cfg: Optional[float] = None,
        seed: Optional[int] = None,
        custom_workflow_json: str = "",
    ) -> bytes:
        if seed is None or seed < 0:
            seed = random.randint(1, 2**31 - 1)

        if preset == "custom" and custom_workflow_json.strip():
            raw = json.loads(custom_workflow_json)
            w, h = ASPECT_DIMENSIONS.get(aspect_ratio, (768, 1344))
            workflow = _substitute_placeholders(
                copy.deepcopy(raw),
                {
                    "{{PROMPT}}": prompt,
                    "{{NEGATIVE_PROMPT}}": negative_prompt,
                    "{{WIDTH}}": w,
                    "{{HEIGHT}}": h,
                    "{{SEED}}": int(seed),
                    "{{STEPS}}": int(steps or 8),
                    "{{CFG}}": float(cfg if cfg is not None else 1.0),
                },
            )
        elif preset == "sd15":
            w, h = SD15_ASPECT_DIMENSIONS.get(aspect_ratio, (512, 896))
            workflow = build_sd15_workflow(
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=w,
                height=h,
                steps=int(steps or 20),
                cfg=float(cfg if cfg is not None else 7.0),
                seed=seed,
            )
        else:
            w, h = ASPECT_DIMENSIONS.get(aspect_ratio, (768, 1344))
            workflow = build_qwen_image_2_1_workflow(
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=w,
                height=h,
                steps=int(steps or 8),
                cfg=float(cfg if cfg is not None else 1.0),
                seed=seed,
            )

        prompt_id = self.queue_prompt(workflow)
        return self.wait_for_image(prompt_id)
