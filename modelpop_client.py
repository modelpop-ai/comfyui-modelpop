"""HTTP client, dynamic catalog discovery & payload builders for ModelPop AI ComfyUI nodes."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import requests
from PIL import Image

DEFAULT_BASE_URL = "https://modelpop.dev"
CLIENT_VERSION = "1.0.0"

SUCCESS_STATUSES = frozenset({"completed", "succeeded", "success", "done"})
FAILURE_STATUSES = frozenset({"failed", "fail", "failure", "error", "expired", "cancelled", "canceled"})

ASYNC_MIDJOURNEY_MODELS = frozenset(
    {
        "midjourney-imagine",
        "midjourney-imagine-fast",
        "midjourney-imagine-economy",
    }
)

DEFAULT_IMAGE_MODELS = [
    "gpt-image-2.6-flare",
    "gpt-image-2.6-sunburst",
    "gpt-image-2.5-sunburst",
    "nano-banana-2.1",
    "nano-banana-pro",
    "nano-banana-3",
    "Seedream5.5",
    "Seedream5.0pro",
]

DEFAULT_VIDEO_MODELS = [
    "seedance-2.5-flash",
    "seedance-2.5-flash-cn",
    "seedance-2.5-cn",
    "seedance-2.5",
    "seedance-2.0-fast",
    "seedance-2.0-mini",
    "seedance-2.0",
    "MiniMax-H3",
    "MiniMax-H3-Max",
    "wan3.0-video",
    "wan3.0-video-prime",
    "happywan",
    "grok-imagine-video-1.5",
]

DEFAULT_MIDJOURNEY_MODELS = [
    "midjourney-imagine-v8.2",
    "midjourney-imagine-v7",
    "midjourney-imagine",
]

# Validated 64-aligned Seedream WxH pixel matrix (respects 1.5K/2K billing tiers and max pixel ceiling).
SEEDREAM_SIZES_BY_RESOLUTION: dict[str, dict[str, str]] = {
    "1K": {
        "1:1": "1024x1024",
        "16:9": "1344x768",
        "9:16": "768x1344",
        "4:3": "1152x896",
        "3:4": "896x1152",
        "3:2": "1248x832",
        "2:3": "832x1248",
    },
    "1.5K": {
        "1:1": "1536x1536",
        "16:9": "2048x1152",
        "9:16": "1152x2048",
        "4:3": "1792x1344",
        "3:4": "1344x1792",
        "3:2": "1872x1248",
        "2:3": "1248x1872",
    },
    "2K": {
        "1:1": "2048x2048",
        "16:9": "2560x1440",
        "9:16": "1440x2560",
        "4:3": "2304x1728",
        "3:4": "1728x2304",
        "3:2": "2496x1664",
        "2:3": "1664x2496",
    },
}

_WAN_RE = re.compile(r"wan[.-]?[23]")
_CATALOG_CACHE: dict[str, Any] = {
    "fetched_at": 0.0,
    "failed_at": 0.0,
    "video": None,
    "image": None,
    "midjourney": None,
}
_CATALOG_TTL_SECONDS = 300.0
_CATALOG_FAIL_COOLDOWN_SECONDS = 60.0


def resolve_api_key(api_key: str = "") -> str:
    key = (api_key or "").strip() or (os.environ.get("MODELPOP_API_KEY") or "").strip()
    if not key:
        raise ValueError(
            "ModelPop API key is required. Pass api_key in the node or set MODELPOP_API_KEY "
            "(create a key at https://modelpop.dev — starts from $5 prepaid, $0/mo)."
        )
    return key


def resolve_base_url(base_url: str = "") -> str:
    url = (base_url or "").strip() or (os.environ.get("MODELPOP_BASE_URL") or DEFAULT_BASE_URL).strip()
    return url.rstrip("/")


def resolve_model_id(selected_model: str, custom_model_id: str = "") -> str:
    custom = (custom_model_id or "").strip()
    if custom:
        return custom
    chosen = (selected_model or "").strip()
    if not chosen:
        raise ValueError("A model ID must be selected or provided in custom_model_id.")
    return chosen


def build_headers(api_key: str = "", *, require_auth: bool = True, json_body: bool = True) -> dict[str, str]:
    headers = {
        "Accept": "application/json",
        "User-Agent": f"comfyui-modelpop/{CLIENT_VERSION}",
    }
    if json_body:
        headers["Content-Type"] = "application/json"
    if require_auth:
        headers["Authorization"] = f"Bearer {resolve_api_key(api_key)}"
    return headers


def extract_error_detail(payload: Any) -> str:
    """Extract a readable API error message from JSON responses or nested error objects."""
    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict):
            code = str(err.get("code") or "").strip()
            msg = str(err.get("message") or "").strip()
            if code and msg:
                return f"{code}: {msg}"
            if msg:
                return msg
            if code:
                return code
        elif isinstance(err, str) and err.strip():
            return err.strip()
        for key in ("fail_reason", "message", "detail"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        nested = payload.get("data")
        if isinstance(nested, dict):
            nested_msg = extract_error_detail(nested)
            if nested_msg:
                return nested_msg
    return ""


def raise_for_api_error(resp: requests.Response, context: str) -> None:
    """Raise RuntimeError with the backend's actual error message when status >= 400."""
    status = getattr(resp, "status_code", 200)
    if isinstance(status, int) and status < 400:
        return
    detail = ""
    try:
        detail = extract_error_detail(resp.json())
    except Exception:
        detail = ""
    if not detail:
        raw_text = str(getattr(resp, "text", "") or "").strip()
        detail = raw_text[:400] if raw_text else f"HTTP {status}"
    raise RuntimeError(f"ModelPop {context} failed (HTTP {status}): {detail}")


def fetch_live_catalog(base_url: str = "", timeout: float = 4.0) -> list[dict[str, Any]]:
    """Fetch live enabled models from public GET /api/pricing (no auth required)."""
    root = resolve_base_url(base_url)
    resp = requests.get(
        f"{root}/api/pricing",
        headers=build_headers(require_auth=False, json_body=False),
        timeout=timeout,
    )
    raise_for_api_error(resp, "catalog lookup")
    payload = resp.json()
    rows = payload.get("data") if isinstance(payload, dict) else []
    return rows if isinstance(rows, list) else []


def _classify_model_modality(row: dict[str, Any]) -> str:
    name = str(row.get("model_name") or "").strip().lower()
    endpoints = [str(e).lower() for e in (row.get("supported_endpoint_types") or [])]
    if "midjourney" in name:
        return "midjourney"
    if any("video" in ep for ep in endpoints) or any(
        tok in name for tok in ("seedance", "artsdance", "minimax-h3", "happywan", "wan3", "wan-3", "video", "sora", "veo")
    ):
        return "video"
    if any("image" in ep for ep in endpoints) or any(
        tok in name for tok in ("gpt-image", "nano-banana", "seedream", "flux", "imagen")
    ):
        return "image"
    return "text"


def get_dynamic_model_choices(kind: str, base_url: str = "") -> list[str]:
    """Return live /api/pricing models merged with curated defaults (60s failure cooldown offline)."""
    defaults_map = {
        "image": DEFAULT_IMAGE_MODELS,
        "video": DEFAULT_VIDEO_MODELS,
        "midjourney": DEFAULT_MIDJOURNEY_MODELS,
    }
    defaults = list(defaults_map.get(kind, []))
    now = time.time()
    if _CATALOG_CACHE.get(kind) and (now - float(_CATALOG_CACHE.get("fetched_at", 0.0))) < _CATALOG_TTL_SECONDS:
        return list(_CATALOG_CACHE[kind])
    if (now - float(_CATALOG_CACHE.get("failed_at", 0.0))) < _CATALOG_FAIL_COOLDOWN_SECONDS:
        return defaults

    try:
        rows = fetch_live_catalog(base_url=base_url, timeout=3.0)
        grouped: dict[str, list[str]] = {"image": [], "video": [], "midjourney": []}
        for row in rows:
            if not isinstance(row, dict):
                continue
            model_name = str(row.get("model_name") or "").strip()
            if not model_name:
                continue
            bucket = _classify_model_modality(row)
            if bucket in grouped and model_name not in grouped[bucket]:
                grouped[bucket].append(model_name)
        for bucket_name, base_list in defaults_map.items():
            merged = list(base_list)
            for m in grouped[bucket_name]:
                if m not in merged:
                    merged.append(m)
            _CATALOG_CACHE[bucket_name] = merged
        _CATALOG_CACHE["fetched_at"] = now
        _CATALOG_CACHE["failed_at"] = 0.0
        return list(_CATALOG_CACHE[kind])
    except Exception:
        _CATALOG_CACHE["failed_at"] = now
        return defaults


def default_video_resolution(model: str) -> str:
    lower = (model or "").strip().lower()
    if "minimax-h3" in lower:
        return "768P"
    if lower == "happywan" or _WAN_RE.search(lower):
        return "720P"
    return "720p"


def resolve_seedream_size(resolution: str = "2K", aspect_ratio: str = "auto") -> str:
    """Resolve an exact valid Seedream size string (WxH or 1K/1.5K/2K preset)."""
    norm_res = (resolution or "").strip().upper()
    if not norm_res or norm_res == "AUTO":
        norm_res = "2K"
    elif norm_res == "4K":
        # Seedream 5.5 / 5.0 Pro max output ceiling is 2K (4,624,220 px).
        norm_res = "2K"
    elif norm_res not in SEEDREAM_SIZES_BY_RESOLUTION:
        norm_res = "2K"

    ar = (aspect_ratio or "").strip()
    if not ar or ar.lower() == "auto":
        return norm_res
    return SEEDREAM_SIZES_BY_RESOLUTION[norm_res].get(ar, norm_res)


def _encode_bytes_as_png(raw_bytes: bytes) -> bytes:
    """Normalize arbitrary image bytes (PNG/JPEG/WebP) into valid PNG bytes."""
    pil = Image.open(io.BytesIO(raw_bytes))
    mode = "RGBA" if pil.mode in ("RGBA", "LA") else "RGB"
    buf = io.BytesIO()
    pil.convert(mode).save(buf, format="PNG")
    return buf.getvalue()


def resolve_reference_to_png_bytes(item: bytes | str, timeout: int = 60) -> bytes:
    """Convert raw bytes, data:image/... URI, or http(s) URL into valid PNG bytes for multipart uploads."""
    if isinstance(item, (bytes, bytearray)):
        return bytes(item)
    text = str(item or "").strip()
    if text.startswith("data:image/"):
        if "," not in text:
            raise ValueError("Invalid data:image URI (missing comma separator).")
        _, b64_part = text.split(",", 1)
        return _encode_bytes_as_png(base64.b64decode(b64_part))
    if text.startswith("http://") or text.startswith("https://"):
        dl = requests.get(text, timeout=timeout)
        raise_for_api_error(dl, "reference image download")
        return _encode_bytes_as_png(dl.content)
    raise ValueError(f"Unsupported reference image value: {text[:80]}")


def comfy_image_to_png_bytes(image_tensor: Any, max_images: int = 14) -> list[bytes]:
    """Convert a ComfyUI IMAGE tensor/ndarray (B, H, W, C) float32 [0..1] to raw PNG bytes."""
    if image_tensor is None or max_images <= 0:
        return []
    arr = image_tensor
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, ..., None]
    elif arr.ndim == 3:
        arr = arr[None, ...]
    if arr.ndim != 4:
        raise ValueError(f"Expected IMAGE tensor with shape (B, H, W, C), got {arr.shape}")

    pngs: list[bytes] = []
    for idx in range(min(arr.shape[0], max_images)):
        frame = np.clip(arr[idx] * 255.0, 0, 255).astype(np.uint8)
        channels = frame.shape[-1]
        if channels == 1:
            frame = np.repeat(frame, 3, axis=-1)
            pil = Image.fromarray(frame, mode="RGB")
        elif channels == 4:
            pil = Image.fromarray(frame, mode="RGBA")
        else:
            pil = Image.fromarray(frame[..., :3], mode="RGB")
        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        pngs.append(buf.getvalue())
    return pngs


def comfy_image_to_data_uris(image_tensor: Any, max_images: int = 9) -> list[str]:
    """Convert a ComfyUI IMAGE tensor/ndarray to PNG data URIs."""
    return [
        f"data:image/png;base64,{base64.b64encode(raw).decode('ascii')}"
        for raw in comfy_image_to_png_bytes(image_tensor, max_images=max_images)
    ]


def parse_url_lines(raw: str, limit: int = 14) -> list[str]:
    out: list[str] = []
    for line in (raw or "").splitlines():
        item = line.strip()
        if item.startswith("http://") or item.startswith("https://") or item.startswith("data:image/"):
            out.append(item)
            if len(out) >= limit:
                break
    return out


def build_video_payload(
    *,
    model: str,
    prompt: str,
    duration: int = 5,
    resolution: str = "auto",
    aspect_ratio: str = "auto",
    generate_audio: bool = True,
    first_frame: str = "",
    last_frame: str = "",
    reference_images: list[str] | None = None,
) -> dict[str, Any]:
    """Build exact per-family POST /v1/videos payload matching live ModelPop API schemas."""
    clean_model = (model or "").strip()
    clean_prompt = (prompt or "").strip()
    if not clean_model or not clean_prompt:
        raise ValueError("Both 'model' and 'prompt' are required.")

    lower = clean_model.lower()
    is_seedance = "seedance" in lower or "artsdance" in lower
    is_happywan = "happywan" in lower
    is_minimax_h3 = "minimax-h3" in lower
    is_wan3 = bool(_WAN_RE.search(lower))
    is_grok = "grok" in lower

    res = (resolution or "").strip()
    if not res or res.lower() == "auto":
        res = default_video_resolution(clean_model)

    ratio = (aspect_ratio or "").strip()
    if ratio.lower() == "auto":
        ratio = ""

    img_url = (first_frame or "").strip()
    last_url = (last_frame or "").strip()
    refs = [str(u).strip() for u in (reference_images or []) if str(u).strip()]

    body: dict[str, Any] = {
        "model": clean_model,
        "prompt": clean_prompt,
    }

    if is_seedance:
        if duration > 0 or duration == -1:
            body["duration"] = int(duration)
            body["seconds"] = str(int(duration))
        meta: dict[str, Any] = {}
        norm_res = res.lower()
        body["resolution"] = norm_res
        meta["resolution"] = norm_res
        effective_ratio = "adaptive" if ((img_url or last_url) and not ratio) else ratio
        if effective_ratio:
            body["aspect_ratio"] = effective_ratio
            meta["ratio"] = effective_ratio
        body["generate_audio"] = bool(generate_audio)
        meta["generate_audio"] = bool(generate_audio)

        # Always emit metadata.content whenever ANY image input is supplied (including single first_frame),
        # because Seedance builders read metadata.content / images rather than standalone input_reference.
        if img_url or last_url or refs:
            content: list[dict[str, Any]] = []
            if img_url:
                body["input_reference"] = img_url
                content.append({"type": "image_url", "image_url": {"url": img_url}, "role": "first_frame"})
            if last_url:
                content.append({"type": "image_url", "image_url": {"url": last_url}, "role": "last_frame"})
            for u in refs:
                content.append({"type": "image_url", "image_url": {"url": u}, "role": "reference_image"})
            meta["content"] = content
        if meta:
            body["metadata"] = meta
        return body

    if is_happywan:
        for candidate in [img_url, last_url, *refs]:
            if candidate.startswith("data:"):
                raise ValueError(
                    "HappyWan (happywan) requires public https:// image URLs for first_frame, last_frame, "
                    "and reference_images (inline ComfyUI IMAGE base64 data URIs are not accepted by happywan). "
                    "Pass public https:// URLs in the URL fields, or switch to seedance-2.5 / MiniMax-H3 / wan3.0-video."
                )
        if duration != 0:
            body["duration"] = int(duration)  # supports -1 (smart auto) and 2..45
            body["seconds"] = str(int(duration))
        body["resolution"] = res.upper()
        if ratio:
            body["ratio"] = ratio
        body["audio"] = bool(generate_audio)
        body["output_format"] = "mp4"
        if img_url:
            body["first_frame"] = img_url
        if last_url:
            body["last_frame"] = last_url
        if refs:
            body["reference_images"] = refs
        return body

    if is_minimax_h3:
        if duration > 0:
            body["duration"] = int(duration)
            body["seconds"] = str(int(duration))
        body["resolution"] = res.upper()
        meta: dict[str, Any] = {}
        if ratio:
            body["ratio"] = ratio
            # MiniMax-H3 reads aspect ratio from metadata.ratio (top-level req.ratio alone is ignored).
            meta["ratio"] = ratio
        if img_url and not last_url and not refs:
            body["input_reference"] = img_url
        elif img_url or last_url or refs:
            # Never send input_reference alongside metadata.content on MiniMax-H3/H3-Max (prevents
            # duplicating the first frame), and strictly cap combined frames + references to 9 images.
            content = []
            if img_url:
                content.append({"type": "image_url", "image_url": {"url": img_url}, "role": "first_frame"})
            if last_url and len(content) < 9:
                content.append({"type": "image_url", "image_url": {"url": last_url}, "role": "last_frame"})
            remaining = max(0, 9 - len(content))
            for u in refs[:remaining]:
                content.append({"type": "image_url", "image_url": {"url": u}, "role": "reference_image"})
            meta["content"] = content
        if meta:
            body["metadata"] = meta
        return body

    if is_wan3:
        if (img_url or last_url) and refs:
            raise ValueError(
                "Wan 3.0 does not allow combining first_frame/last_frame with reference_images in one request. "
                "Use either first_frame (+ optional last_frame) OR reference_images."
            )
        if last_url and not img_url:
            raise ValueError("Wan 3.0 requires first_frame whenever last_frame is provided.")
        if duration != 0:
            body["duration"] = int(duration)  # supports -1 (smart duration) and 2..30
            body["seconds"] = str(int(duration))
        body["resolution"] = res.upper()
        if ratio:
            body["ratio"] = ratio
        body["audio"] = bool(generate_audio)
        if img_url and not last_url and not refs:
            body["input_reference"] = img_url
        elif img_url or refs:
            all_imgs: list[str] = []
            media: list[dict[str, str]] = []
            if img_url:
                all_imgs.append(img_url)
                media.append({"type": "first_frame", "url": img_url})
            if last_url:
                all_imgs.append(last_url)
                media.append({"type": "last_frame", "url": last_url})
            for u in refs[:10]:
                all_imgs.append(u)
                media.append({"type": "reference_image", "url": u})
            body["images"] = all_imgs
            body["metadata"] = {"input": {"media": media}}
        return body

    if is_grok:
        norm_res = res.lower()
        if duration > 0:
            body["duration"] = int(duration)
            body["seconds"] = str(int(duration))
        body["resolution"] = norm_res
        if ratio and ratio.lower() != "adaptive":
            body["aspect_ratio"] = ratio
        body["generate_audio"] = bool(generate_audio)

        # Avoid duplicating image #1 across input_reference + images/reference_images.
        if refs:
            if norm_res == "1080p":
                raise ValueError("Grok Imagine Video reference-to-video supports 480p or 720p (not 1080p).")
            ref_list = [u for u in [img_url, last_url, *refs] if u]
            body["reference_images"] = ref_list
        elif img_url and last_url:
            body["image"] = img_url
            body["last_frame"] = last_url
        elif img_url:
            body["image"] = img_url
        elif last_url:
            body["last_frame"] = last_url
        return body

    # Universal fallback for future new video models (never duplicate image #1)
    if duration > 0:
        body["duration"] = int(duration)
        body["seconds"] = str(int(duration))
    body["resolution"] = res
    if ratio:
        body["aspect_ratio"] = ratio
    body["generate_audio"] = bool(generate_audio)
    all_imgs = [u for u in [img_url, last_url, *refs] if u]
    if len(all_imgs) == 1:
        body["input_reference"] = all_imgs[0]
    elif len(all_imgs) > 1:
        body["images"] = all_imgs
    return body


def build_image_payload(
    *,
    model: str,
    prompt: str,
    resolution: str = "2K",
    aspect_ratio: str = "auto",
    n: int = 1,
    reference_images: list[str] | None = None,
    has_binary_images: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Build exact per-family image or Midjourney payload."""
    clean_model = (model or "").strip()
    clean_prompt = (prompt or "").strip()
    if not clean_model or not clean_prompt:
        raise ValueError("Both 'model' and 'prompt' are required.")

    lower = clean_model.lower()
    refs = [str(u).strip() for u in (reference_images or []) if str(u).strip()]
    has_refs = bool(refs) or bool(has_binary_images)

    if lower == "midjourney-imagine-v7":
        bad_flags = [
            flag
            for flag in ("--hd", "--cref", "--stop")
            if re.search(rf"(?:^|\s){re.escape(flag)}(?:\s|$)", clean_prompt, re.IGNORECASE)
        ]
        if bad_flags:
            raise ValueError(
                f"midjourney-imagine-v7 does not support {', '.join(bad_flags)} (upstream returns HTTP 400 at $0 charge). "
                "Remove unsupported flags or switch to midjourney-imagine-v8.2 for --hd 2K."
            )

    is_async_mj = lower in ASYNC_MIDJOURNEY_MODELS
    is_sync_mj = lower.startswith("midjourney-imagine-") and not is_async_mj
    is_mj = is_async_mj or is_sync_mj
    is_seedream = "seedream" in lower
    is_unified_clarity = lower.startswith("gpt-image-2") or lower.startswith("nano-banana")

    if is_async_mj and has_refs:
        raise ValueError(
            f"Async {clean_model} (/generations) does not support reference images. "
            "Switch model to midjourney-imagine-v8.2 for reference-image / --sref editing."
        )

    if is_seedream and int(n) != 1:
        raise ValueError(f"{clean_model} requires n=1 (multi-image batches are not supported via n>1).")

    if is_async_mj:
        endpoint = "/generations"
    elif not is_mj and has_refs:
        endpoint = "/v1/images/edits"
    else:
        endpoint = "/v1/images/generations"

    body: dict[str, Any] = {
        "model": clean_model,
        "prompt": clean_prompt,
    }

    if is_seedream:
        body["size"] = resolve_seedream_size(resolution, aspect_ratio)
        body["n"] = 1
    elif not is_mj:
        if resolution and resolution.lower() != "auto":
            body["resolution"] = resolution
            if has_refs and is_unified_clarity:
                # Multipart /v1/images/edits passes explicit clarity fields directly to image routes.
                body["imageSize"] = resolution
                body["quality"] = resolution
        if aspect_ratio and aspect_ratio.lower() != "auto":
            body["aspect_ratio"] = aspect_ratio
        if int(n) > 0:
            body["n"] = int(n)
    elif is_async_mj:
        body["n"] = 1

    if not has_binary_images and refs:
        if is_seedream:
            # Seedream always reads the `image` field (string for 1 image, array for 2+ images).
            body["image"] = refs[0] if len(refs) == 1 else refs
        elif len(refs) == 1:
            body["image"] = refs[0]
        else:
            body["images"] = refs

    return endpoint, body


def extract_video_url(payload: dict[str, Any]) -> str:
    """Extract a playable video URL across /v1/videos and nested vendor payloads."""
    for key in ("url", "video_url", "output_url"):
        val = payload.get(key)
        if isinstance(val, str) and val.startswith("http"):
            return val
    for nested_key in ("video", "output", "result", "data", "file"):
        nested = payload.get(nested_key)
        if isinstance(nested, dict):
            found = extract_video_url(nested)
            if found:
                return found
        elif isinstance(nested, list):
            for item in nested:
                if isinstance(item, dict):
                    found = extract_video_url(item)
                    if found:
                        return found
                elif isinstance(item, str) and item.startswith("http"):
                    return item
    content = payload.get("content")
    if isinstance(content, dict):
        return extract_video_url(content)
    return ""


def _extract_image_entries(resp_json: dict[str, Any]) -> list[dict[str, Any]]:
    data = resp_json.get("data")
    if isinstance(data, list) and data:
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        nested = _extract_image_entries(data)
        if nested:
            return nested
    for key in ("images", "output", "results"):
        val = resp_json.get(key)
        if isinstance(val, list) and val:
            entries = []
            for item in val:
                if isinstance(item, dict):
                    entries.append(item)
                elif isinstance(item, str) and item.startswith("http"):
                    entries.append({"url": item})
            if entries:
                return entries
    for key in ("image_url", "url", "output_url"):
        val = resp_json.get(key)
        if isinstance(val, str) and val.startswith("http"):
            return [{"url": val}]
    return []


def decode_images_to_numpy(resp_json: dict[str, Any], timeout: int = 120) -> tuple[np.ndarray, list[str]]:
    """Convert ModelPop image response (url or b64_json) to (B, H, W, 3) float32 array."""
    items = _extract_image_entries(resp_json)
    if not items:
        raise RuntimeError(f"ModelPop returned no image data: {json.dumps(resp_json)[:400]}")

    arrays: list[np.ndarray] = []
    urls: list[str] = []
    for item in items:
        raw_bytes: bytes | None = None
        img_url = str(item.get("url") or item.get("image_url") or "").strip()
        if img_url:
            urls.append(img_url)
        b64_data = str(item.get("b64_json") or "").strip()
        if b64_data:
            raw_bytes = base64.b64decode(b64_data)
        elif img_url:
            dl = requests.get(img_url, timeout=timeout)
            raise_for_api_error(dl, "image download")
            raw_bytes = dl.content
        if not raw_bytes:
            continue
        pil = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        arr = np.asarray(pil, dtype=np.float32) / 255.0
        arrays.append(arr)

    if not arrays:
        raise RuntimeError("Failed to decode any images from ModelPop response.")

    target_h, target_w = arrays[0].shape[:2]
    normalized = []
    for arr in arrays:
        if arr.shape[:2] != (target_h, target_w):
            pil = Image.fromarray((arr * 255.0).clip(0, 255).astype(np.uint8)).resize((target_w, target_h))
            arr = np.asarray(pil, dtype=np.float32) / 255.0
        normalized.append(arr)

    return np.stack(normalized, axis=0), urls


def to_comfy_image_tensor(np_batch: np.ndarray) -> Any:
    """Wrap (B, H, W, 3) float32 ndarray in torch.Tensor when torch is installed (ComfyUI runtime)."""
    try:
        import torch  # type: ignore

        return torch.from_numpy(np_batch)
    except ImportError:
        return np_batch


def download_video_file(
    *,
    video_url: str,
    task_id: str,
    api_key: str,
    base_url: str,
    output_dir: str,
    prefix: str,
    timeout: int = 180,
) -> tuple[str, str]:
    """Download video MP4 from direct URL or fall back to authenticated GET /v1/videos/{task_id}/content."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    safe_id = "".join(ch for ch in (task_id or str(int(time.time()))) if ch.isalnum() or ch in ("-", "_"))[:48]
    filename = out_path / f"{prefix}_{safe_id}.mp4"
    root = resolve_base_url(base_url)

    def _stream_to_file(url: str, headers: dict[str, str] | None = None) -> None:
        with requests.get(url, headers=headers, stream=True, allow_redirects=True, timeout=timeout) as resp:
            raise_for_api_error(resp, "video download")
            with filename.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        fh.write(chunk)

    if video_url:
        try:
            _stream_to_file(video_url)
            return video_url, str(filename)
        except Exception:
            if not task_id:
                raise

    if task_id:
        content_url = f"{root}/v1/videos/{quote(task_id, safe='')}/content"
        _stream_to_file(content_url, headers=build_headers(api_key, json_body=False))
        return video_url or content_url, str(filename)

    return "", ""


def generate_images(
    *,
    api_key: str,
    model: str,
    prompt: str,
    resolution: str = "2K",
    aspect_ratio: str = "auto",
    n: int = 1,
    reference_images: list[str] | None = None,
    reference_image_bytes: list[bytes] | None = None,
    base_url: str = "",
    poll_interval: int = 6,
    timeout: int = 600,
) -> tuple[Any, list[str], str, dict[str, Any]]:
    """Submit image or Midjourney generation (sync /v1/images/generations, multipart /v1/images/edits, or async /generations)."""
    bin_imgs = list(reference_image_bytes or [])
    merged_refs = list(reference_images or [])
    lower = (model or "").strip().lower()
    is_mj = lower in ASYNC_MIDJOURNEY_MODELS or lower.startswith("midjourney-imagine-")
    is_seedream = "seedream" in lower
    # Standard OpenAI-compatible image edit routes expect multipart PNG uploads for BOTH
    # wired ComfyUI tensors and pasted URLs; Seedream natively supports JSON URL edits.
    use_multipart = (not is_mj) and (bool(bin_imgs) or (bool(merged_refs) and not is_seedream))

    if bin_imgs and not use_multipart:
        merged_refs.extend(
            f"data:image/png;base64,{base64.b64encode(raw).decode('ascii')}" for raw in bin_imgs
        )

    endpoint, payload = build_image_payload(
        model=model,
        prompt=prompt,
        resolution=resolution,
        aspect_ratio=aspect_ratio,
        n=n,
        reference_images=merged_refs,
        has_binary_images=use_multipart,
    )
    root = resolve_base_url(base_url)
    req_timeout = 600 if "midjourney" in lower else 180

    if use_multipart:
        form_data = {k: str(v) for k, v in payload.items()}
        all_pngs: list[bytes] = [resolve_reference_to_png_bytes(b) for b in bin_imgs]
        for ref in merged_refs:
            all_pngs.append(resolve_reference_to_png_bytes(ref))
        field_name = "image[]" if len(all_pngs) > 1 and "seedream" not in lower else "image"
        files = [(field_name, (f"reference_{idx + 1}.png", content, "image/png")) for idx, content in enumerate(all_pngs)]
        resp = requests.post(
            f"{root}{endpoint}",
            headers=build_headers(api_key, json_body=False),
            data=form_data,
            files=files,
            timeout=req_timeout,
        )
    else:
        resp = requests.post(
            f"{root}{endpoint}",
            headers=build_headers(api_key),
            json=payload,
            timeout=req_timeout,
        )
    raise_for_api_error(resp, f"image request ({model})")
    data = resp.json()

    task_id = str(data.get("task_id") or data.get("id") or "").strip()
    if endpoint == "/generations" and not _extract_image_entries(data) and task_id:
        poll_url = f"{root}/generations/{quote(task_id, safe='')}"
        deadline = time.time() + timeout
        while time.time() < deadline:
            poll = requests.get(poll_url, headers=build_headers(api_key, json_body=False), timeout=30)
            raise_for_api_error(poll, f"generation poll ({task_id})")
            data = poll.json()
            status = str(data.get("status") or data.get("state") or "").strip().lower()
            if status in SUCCESS_STATUSES or _extract_image_entries(data):
                err_detail = extract_error_detail(data)
                if err_detail and not _extract_image_entries(data):
                    raise RuntimeError(f"ModelPop generation task {task_id} blocked/failed: {err_detail}")
                break
            if status in FAILURE_STATUSES:
                err_detail = extract_error_detail(data) or json.dumps(data)[:500]
                raise RuntimeError(
                    f"ModelPop image task {task_id} failed (no charge for failed generations — $0 automatically refunded): "
                    f"{err_detail}"
                )
            time.sleep(max(2, int(poll_interval)))
        else:
            raise TimeoutError(f"Timed out after {timeout}s waiting for ModelPop generation task {task_id}.")

    np_batch, urls = decode_images_to_numpy(data, timeout=180)
    return to_comfy_image_tensor(np_batch), urls, task_id, data


def submit_and_poll_video(
    *,
    api_key: str,
    payload: dict[str, Any],
    base_url: str = "",
    poll_interval: int = 5,
    timeout: int = 600,
) -> tuple[str, str, dict[str, Any]]:
    """Submit unified POST /v1/videos and poll GET /v1/videos/{task_id} until terminal status."""
    root = resolve_base_url(base_url)
    headers = build_headers(api_key)
    resp = requests.post(f"{root}/v1/videos", headers=headers, json=payload, timeout=60)
    raise_for_api_error(resp, f"video submit ({payload.get('model', 'unknown')})")
    submitted = resp.json()

    task_id = str(
        submitted.get("id")
        or submitted.get("task_id")
        or submitted.get("request_id")
        or ""
    ).strip()
    if not task_id:
        direct_url = extract_video_url(submitted)
        return direct_url, "", submitted

    deadline = time.time() + timeout
    poll_url = f"{root}/v1/videos/{quote(task_id, safe='')}"
    while time.time() < deadline:
        poll = requests.get(poll_url, headers=build_headers(api_key, json_body=False), timeout=30)
        raise_for_api_error(poll, f"video poll ({task_id})")
        body = poll.json()
        status = str(body.get("status") or body.get("state") or "").strip().lower()
        if status in SUCCESS_STATUSES:
            direct_url = extract_video_url(body)
            err_detail = extract_error_detail(body)
            if err_detail and not direct_url:
                # Some providers report status="completed" with error={code:"moderation_blocked"} and no video URL.
                raise RuntimeError(f"ModelPop video task {task_id} did not return video output: {err_detail}")
            return direct_url, task_id, body
        if status in FAILURE_STATUSES:
            err_detail = extract_error_detail(body) or json.dumps(body)[:500]
            raise RuntimeError(
                f"ModelPop video task {task_id} failed (no charge for failed generations — $0 automatically refunded): "
                f"{err_detail}"
            )
        time.sleep(max(2, int(poll_interval)))

    raise TimeoutError(f"Timed out after {timeout}s waiting for ModelPop video task {task_id}.")
