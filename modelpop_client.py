"""HTTP client, dynamic catalog discovery & payload builders for ModelPop AI ComfyUI nodes."""

from __future__ import annotations

import base64
import io
import ipaddress
import json
import math
import os
import re
import socket
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import quote, urljoin, urlsplit

import numpy as np
import requests
from PIL import Image

DEFAULT_BASE_URL = "https://modelpop.dev"
ALLOWED_SERVICE_DOMAIN = "modelpop.dev"
CLIENT_VERSION = "1.0.4"
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_MAX_REDIRECTS = 5

SUCCESS_STATUSES = frozenset({"completed", "succeeded", "success", "done"})
FAILURE_STATUSES = frozenset({"failed", "fail", "failure", "error", "expired", "cancelled", "canceled"})
TRANSIENT_HTTP_CODES = frozenset({429, 500, 502, 503, 504})
ASYNC_QUEUE_VIDEO_MODELS = frozenset(
    {
        "muse-video-2",
        "seedance-2.6",
        "seedance-2.6-flash",
        "kling-4.5-preview",
    }
)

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
    "muse-video-2",
    "seedance-2.6",
    "seedance-2.6-flash",
    "kling-4.5-preview",
    "magi-2",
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
    "midjourney-imagine-v9",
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


def _is_allowed_service_hostname(hostname: str) -> bool:
    host = (hostname or "").strip().lower().rstrip(".")
    if not host:
        return False
    return host == ALLOWED_SERVICE_DOMAIN or host.endswith(f".{ALLOWED_SERVICE_DOMAIN}")


def _assert_global_dns(hostname: str, port: int = 443) -> None:
    """Reject hostnames resolving to loopback, private, link-local, or non-global IPs."""
    try:
        # Reject raw IP literals unconditionally (service hosts must be *.modelpop.dev domain names)
        ipaddress.ip_address(hostname)
        raise ValueError(f"Direct IP addresses are not allowed for ModelPop requests: {hostname}")
    except ValueError as exc:
        if "Direct IP addresses are not allowed" in str(exc):
            raise

    try:
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        if os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"):
            return
        raise ValueError(f"Failed to resolve ModelPop host '{hostname}': {exc}") from exc

    if not infos:
        raise ValueError(f"ModelPop host '{hostname}' did not resolve to any IP address.")
    for info in infos:
        ip_str = info[4][0]
        ip_obj = ipaddress.ip_address(ip_str)
        if not ip_obj.is_global:
            raise ValueError(
                f"Blocked non-global IP '{ip_str}' resolved for host '{hostname}' (SSRF protection)."
            )


def validate_service_url(raw_url: str) -> str:
    """Validate that a URL uses HTTPS on ModelPop's own hosts with no credentials or non-global IPs."""
    text = str(raw_url or "").strip()
    if not text:
        raise ValueError("URL cannot be empty.")
    parsed = urlsplit(text)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"Only https:// URLs on {ALLOWED_SERVICE_DOMAIN} are allowed (got scheme '{parsed.scheme}').")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Embedded credentials in URLs are not allowed.")
    host = (parsed.hostname or "").strip().lower()
    if not _is_allowed_service_hostname(host):
        raise ValueError(
            f"Untrusted host '{host}': only {ALLOWED_SERVICE_DOMAIN} and *.{ALLOWED_SERVICE_DOMAIN} are allowed."
        )
    if parsed.port not in (None, 443):
        raise ValueError(f"Non-standard port '{parsed.port}' is not allowed for ModelPop requests.")
    _assert_global_dns(host, 443)
    return text


def is_allowed_service_url(raw_url: str) -> bool:
    try:
        validate_service_url(raw_url)
        return True
    except ValueError:
        return False


def resolve_base_url() -> str:
    """Resolve the API root strictly from the operator's MODELPOP_BASE_URL env var on modelpop.dev hosts."""
    raw = (os.environ.get("MODELPOP_BASE_URL") or DEFAULT_BASE_URL).strip()
    validated = validate_service_url(raw)
    parsed = urlsplit(validated)
    if parsed.query or parsed.fragment:
        raise ValueError("MODELPOP_BASE_URL must not contain query parameters or URL fragments.")
    return validated.rstrip("/")


def _safe_service_request(
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    json_body: Any = None,
    data: Any = None,
    files: Any = None,
    timeout: float = 60.0,
    stream: bool = False,
) -> requests.Response:
    """Execute an HTTPS request strictly to ModelPop's own hosts, validating every redirect hop."""
    current_url = validate_service_url(url)
    current_method = method.upper()
    req_headers = dict(headers or {})
    req_json = json_body
    req_data = data
    req_files = files
    initial_host = (urlsplit(current_url).hostname or "").strip().lower()

    for _ in range(_MAX_REDIRECTS + 1):
        resp = requests.request(
            current_method,
            current_url,
            headers=req_headers,
            json=req_json,
            data=req_data,
            files=req_files,
            timeout=timeout,
            stream=stream,
            allow_redirects=False,
        )
        status = getattr(resp, "status_code", 200)
        location = (getattr(resp, "headers", None) or {}).get("Location") or (getattr(resp, "headers", None) or {}).get("location")
        if status in _REDIRECT_STATUSES and location:
            if hasattr(resp, "close"):
                resp.close()
            next_url = validate_service_url(urljoin(current_url, str(location)))
            next_host = (urlsplit(next_url).hostname or "").strip().lower()
            if next_host != initial_host:
                for key in list(req_headers.keys()):
                    if key.lower() == "authorization":
                        req_headers.pop(key, None)
            if status == 303 or (status in (301, 302) and current_method == "POST"):
                current_method = "GET"
                req_json = None
                req_data = None
                req_files = None
            current_url = next_url
            continue
        return resp

    raise RuntimeError(f"Too many redirects (>{_MAX_REDIRECTS}) while requesting {url}.")


def sanitize_filename_component(raw: str, fallback: str, max_len: int = 40) -> str:
    """Return a strictly safe single-component ASCII filename stem (no path separators or dots)."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(raw or "")).strip("_-")[:max_len]
    return cleaned or fallback


def resolve_safe_output_path(output_dir: str, prefix: str, task_id: str) -> Path:
    """Build a sanitized MP4 path guaranteed to stay strictly inside output_dir."""
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    safe_prefix = sanitize_filename_component(prefix.lower(), "modelpop_video", max_len=40)
    safe_id = sanitize_filename_component(task_id or str(int(time.time())), str(int(time.time())), max_len=48)
    leaf = f"{safe_prefix}_{safe_id}.mp4"
    if Path(leaf).name != leaf or "/" in leaf or "\\" in leaf or ".." in leaf:
        raise ValueError(f"Unsafe output filename generated: {leaf}")
    candidate = out_root / leaf
    if candidate.is_symlink():
        raise ValueError(f"Refusing to write to symlink target: {candidate}")
    resolved = candidate.resolve()
    if resolved.parent != out_root or not resolved.is_relative_to(out_root):
        raise ValueError(f"Resolved output path escapes output directory: {resolved}")
    return resolved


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


def fetch_live_catalog(timeout: float = 4.0) -> list[dict[str, Any]]:
    """Fetch live enabled models from public GET /api/pricing (no auth required)."""
    root = resolve_base_url()
    resp = _safe_service_request(
        "GET",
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
        tok in name for tok in ("kling", "magi-2", "magi", "seedance", "minimax-h3", "happywan", "wan3", "wan-3", "video", "sora", "veo")
    ):
        return "video"
    if any("image" in ep for ep in endpoints) or any(
        tok in name for tok in ("gpt-image", "nano-banana", "seedream", "flux", "imagen")
    ):
        return "image"
    return "text"


def get_dynamic_model_choices(kind: str) -> list[str]:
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
        rows = fetch_live_catalog(timeout=3.0)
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
    if "muse-video-2" in lower:
        return "720P"
    if "kling-4.5" in lower or "kling4.5" in lower:
        return "1080P"
    if lower == "magi-2" or lower.startswith("magi-"):
        return "1080P"
    if "minimax-h3" in lower:
        return "768P"
    if lower == "happywan" or _WAN_RE.search(lower):
        return "720P"
    return "720p"


def default_video_timeout(model: str) -> int:
    """Return production-aligned poll timeout: 1260s (21 min) for async render queues, 600s otherwise."""
    lower = (model or "").strip().lower()
    if lower in ASYNC_QUEUE_VIDEO_MODELS or "kling-4.5" in lower or "kling4.5" in lower:
        return 1260
    return 600


def default_video_poll_interval(model: str) -> int:
    """Return recommended poll interval: 12s for 5-15 min async render queues, 5s otherwise."""
    lower = (model or "").strip().lower()
    if lower in ASYNC_QUEUE_VIDEO_MODELS or "kling-4.5" in lower or "kling4.5" in lower:
        return 12
    return 5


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


def resolve_reference_to_png_bytes(item: bytes | str) -> bytes:
    """Convert raw bytes or inline data:image/... URI into valid PNG bytes (never fetches remote URLs)."""
    if isinstance(item, (bytes, bytearray)):
        return bytes(item)
    text = str(item or "").strip()
    if text.startswith("data:image/"):
        if "," not in text:
            raise ValueError("Invalid data:image URI (missing comma separator).")
        _, b64_part = text.split(",", 1)
        return _encode_bytes_as_png(base64.b64decode(b64_part))
    raise ValueError(
        "Server-side fetching of arbitrary reference image URLs is disabled for SSRF protection. "
        "Wire ComfyUI IMAGE tensors directly into reference_image or pass inline data:image/ URIs."
    )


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
        if item.startswith("https://") or item.startswith("data:image/"):
            out.append(item)
            if len(out) >= limit:
                break
    return out


def parse_https_url_lines(raw: str, limit: int = 10) -> list[str]:
    """Parse deduplicated public https:// URLs (never accepts http:// or inline data: URIs)."""
    out: list[str] = []
    seen: set[str] = set()
    for line in (raw or "").splitlines():
        item = line.strip()
        if item.lower().startswith("https://") and item not in seen:
            seen.add(item)
            out.append(item)
            if len(out) >= limit:
                break
    return out


def _dedupe_urls(items: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in items:
        clean = str(raw or "").strip()
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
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
    reference_videos: list[str] | None = None,
    reference_audios: list[str] | None = None,
) -> dict[str, Any]:
    """Build exact per-family POST /v1/videos payload matching live ModelPop API schemas."""
    clean_model = (model or "").strip()
    clean_prompt = (prompt or "").strip()
    if not clean_model or not clean_prompt:
        raise ValueError("Both 'model' and 'prompt' are required.")

    lower = clean_model.lower()
    is_muse2 = "muse-video-2" in lower
    is_seedance26 = lower in ("seedance-2.6", "seedance-2.6-flash")
    is_kling45 = "kling-4.5" in lower or "kling4.5" in lower
    is_magi = lower == "magi-2" or lower.startswith("magi-")
    is_seedance = (not is_seedance26) and ("seedance" in lower)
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
    vids = _dedupe_urls(list(reference_videos or []))
    auds = _dedupe_urls(list(reference_audios or []))

    body: dict[str, Any] = {
        "model": clean_model,
        "prompt": clean_prompt,
    }

    if is_muse2:
        if isinstance(duration, bool) or not isinstance(duration, int) or duration < 4 or duration > 30:
            raise ValueError(
                f"Meta Muse Video 2.0 ({clean_model}) requires an integer duration between 4 and 30 seconds "
                f"(got {duration!r}; auto/-1 is not supported)."
            )
        if res.upper() != "720P":
            raise ValueError(
                f"Meta Muse Video 2.0 ({clean_model}) supports 720P resolution only (got {res!r}; rejected at $0)."
            )
        if ratio and ratio.lower() != "adaptive":
            allowed_muse_ratios = ("16:9", "9:16", "1:1", "4:3", "3:4", "21:9")
            if ratio not in allowed_muse_ratios:
                raise ValueError(
                    f"Meta Muse Video 2.0 ({clean_model}) supports aspect ratios {', '.join(allowed_muse_ratios)} "
                    f"only (got {ratio!r}; 9:21 is not supported)."
                )
        if last_url and not img_url:
            raise ValueError("Meta Muse Video 2.0 requires first_frame whenever last_frame is provided.")
        unique_refs = _dedupe_urls(refs)
        for candidate in [img_url, last_url, *unique_refs, *vids, *auds]:
            if candidate and not candidate.lower().startswith("https://"):
                raise ValueError(
                    "Meta Muse Video 2.0 requires public https:// media URLs (inline ComfyUI IMAGE base64 data URIs "
                    "and non-HTTPS URLs are not accepted directly on /v1/videos). Pass public https:// URLs in the URL fields."
                )
        if len(unique_refs) > 20:
            raise ValueError(f"Meta Muse Video 2.0 supports at most 20 reference images (got {len(unique_refs)}).")
        if len(vids) > 5:
            raise ValueError(f"Meta Muse Video 2.0 supports at most 5 reference videos (got {len(vids)}).")
        if len(auds) > 5:
            raise ValueError(f"Meta Muse Video 2.0 supports at most 5 reference audios (got {len(auds)}).")
        body["duration"] = duration
        body["seconds"] = str(duration)
        body["resolution"] = "720P"
        if ratio and ratio.lower() != "adaptive":
            body["aspect_ratio"] = ratio
        # First+last frame interpolation requires synchronized native audio.
        body["generate_audio"] = True if last_url else bool(generate_audio)
        if img_url:
            body["first_frame"] = img_url
        if last_url:
            body["last_frame"] = last_url
        if unique_refs:
            body["images"] = unique_refs
        if vids:
            body["videos"] = vids
        if auds:
            body["audios"] = auds
        return body

    if is_seedance26:
        is_flash = lower == "seedance-2.6-flash"
        max_imgs = 10 if is_flash else 30
        max_vids = 5 if is_flash else 10
        max_auds = 5 if is_flash else 10
        if isinstance(duration, bool) or not isinstance(duration, int) or duration < 4 or duration > 30:
            raise ValueError(
                f"{clean_model} requires an integer duration between 4 and 30 seconds "
                f"(got {duration!r}; auto/-1 is not supported)."
            )
        if generate_audio is False:
            raise ValueError(
                f"{clean_model} always generates native 44.1kHz stereo audio (generate_audio=false is not supported)."
            )
        norm_res = res.lower()
        allowed_res = ("720p", "1080p") if is_flash else ("720p", "1080p", "4k")
        if norm_res not in allowed_res:
            raise ValueError(
                f"{clean_model} supports {'/'.join(allowed_res)} only (got {res!r}; rejected at $0)."
            )
        if last_url and not img_url:
            raise ValueError(f"{clean_model} requires first_frame whenever last_frame is provided.")
        if last_url and (refs or vids):
            raise ValueError(
                f"{clean_model} does not allow mixing first_frame/last_frame with reference_images or reference_videos."
            )
        for candidate in [img_url, last_url, *refs, *vids, *auds]:
            if candidate and not candidate.lower().startswith("https://"):
                raise ValueError(
                    f"{clean_model} requires public https:// media URLs (inline ComfyUI IMAGE base64 data URIs "
                    "and non-HTTPS URLs are not accepted directly on /v1/videos). Pass public https:// URLs in the URL fields."
                )
        if len(vids) > max_vids:
            raise ValueError(f"{clean_model} supports at most {max_vids} reference videos (got {len(vids)}).")
        if len(auds) > max_auds:
            raise ValueError(f"{clean_model} supports at most {max_auds} reference audios (got {len(auds)}).")
        body["duration"] = duration
        body["seconds"] = str(duration)
        body["resolution"] = norm_res
        if ratio:
            body["aspect_ratio"] = ratio
        if last_url:
            body["first_frame"] = img_url
            body["last_frame"] = last_url
        elif img_url or refs:
            all_imgs = _dedupe_urls([img_url, *refs])
            if len(all_imgs) > max_imgs:
                raise ValueError(f"{clean_model} supports at most {max_imgs} reference images (got {len(all_imgs)}).")
            body["images"] = all_imgs
        if vids:
            body["videos"] = vids
        if auds:
            body["audios"] = auds
        return body

    if is_kling45:
        if len(clean_prompt) > 2500:
            raise ValueError(
                f"Kling 4.5 Preview ({clean_model}) prompt must be at most 2500 characters (got {len(clean_prompt)})."
            )
        if isinstance(duration, bool) or not isinstance(duration, int) or duration < 4 or duration > 45:
            raise ValueError(
                f"Kling 4.5 Preview ({clean_model}) requires an integer duration between 4 and 45 seconds (got {duration!r})."
            )
        if generate_audio is False:
            raise ValueError(
                "Kling 4.5 Preview always generates native 44.1kHz stereo audio (generate_audio=false is not supported)."
            )
        if vids or auds:
            raise ValueError(
                "Kling 4.5 Preview supports text, start frame, and start/end frame images only "
                "(reference audio/video is not supported)."
            )
        if res.upper() != "1080P":
            raise ValueError(
                f"Kling 4.5 Preview ({clean_model}) supports 1080P resolution only (got {res!r}; rejected at $0)."
            )
        if last_url and not img_url:
            raise ValueError("Kling 4.5 Preview requires start_image_url (first_frame) whenever last_frame is provided.")
        for candidate in [img_url, last_url, *refs]:
            if candidate and not candidate.lower().startswith("https://"):
                raise ValueError(
                    "Kling 4.5 Preview requires public https:// image URLs (inline ComfyUI IMAGE base64 data URIs "
                    "and non-HTTPS URLs are not accepted directly on /v1/videos). Pass public https:// URLs in the URL fields."
                )
        start_img = img_url
        end_img = last_url
        for u in refs:
            if u == start_img or u == end_img:
                continue
            if not start_img:
                start_img = u
            elif not end_img:
                end_img = u
            else:
                raise ValueError("Kling 4.5 Preview supports at most 2 images (start frame + end frame).")
        body["duration"] = duration
        body["seconds"] = str(duration)
        body["resolution"] = "1080P"
        if ratio and ratio.lower() != "adaptive":
            body["aspect_ratio"] = ratio
        if start_img:
            body["start_image_url"] = start_img
        if end_img:
            body["end_image_url"] = end_img
        return body

    if is_magi:
        if isinstance(duration, bool) or not isinstance(duration, int) or duration < 4 or duration > 30:
            raise ValueError(
                f"Sand AI Magi-2 ({clean_model}) requires an integer duration between 4 and 30 seconds "
                f"(got {duration!r}; fractional durations and duration=-1 smart auto are not supported by magi-2)."
            )
        dur = duration
        for candidate in [img_url, last_url, *refs, *vids, *auds]:
            if candidate and not candidate.lower().startswith("https://"):
                raise ValueError(
                    "Sand AI Magi-2 (magi-2) requires public https:// media URLs (inline ComfyUI IMAGE base64 "
                    "data URIs and non-HTTPS URLs are not accepted directly on /v1/videos). Pass public https:// URLs in the URL fields."
                )
        if len(vids) > 5:
            raise ValueError(f"Sand AI Magi-2 (magi-2) supports at most 5 reference videos (got {len(vids)}).")
        if len(auds) > 5:
            raise ValueError(f"Sand AI Magi-2 (magi-2) supports at most 5 reference audios (got {len(auds)}).")
        body["duration"] = dur
        body["seconds"] = str(dur)
        body["resolution"] = "1080P"
        if ratio and ratio.lower() != "adaptive":
            body["ratio"] = ratio
        body["generate_audio"] = bool(generate_audio)
        magi_images: list[dict[str, str]] = []
        if img_url:
            magi_images.append({"url": img_url, "role": "first_frame"})
        if last_url and len(magi_images) < 10:
            magi_images.append({"url": last_url, "role": "last_frame"})
        for u in refs[: max(0, 10 - len(magi_images))]:
            magi_images.append({"url": u, "role": "reference_image"})
        if magi_images:
            body["images"] = magi_images
        if vids:
            body["videos"] = vids
        if auds:
            body["audios"] = auds
        return body

    if is_seedance:
        max_dur = 12 if ("1.5" in lower or "1.0" in lower) else (15 if "2.0" in lower else 30)
        if isinstance(duration, bool) or not isinstance(duration, int) or (duration != -1 and (duration < 4 or duration > max_dur)):
            raise ValueError(
                f"{clean_model} requires an integer duration between 4 and {max_dur} seconds (or -1 for auto; got {duration!r})."
            )
        if last_url and not img_url:
            raise ValueError(f"{clean_model} requires first_frame whenever last_frame is provided.")
        for candidate in [*vids, *auds]:
            if candidate and not candidate.lower().startswith("https://"):
                raise ValueError(f"{clean_model} requires public https:// reference video/audio URLs.")
        if last_url and (vids or auds):
            raise ValueError(f"{clean_model} does not allow mixing first_frame/last_frame with reference videos or audios.")
        if len(vids) > 3:
            raise ValueError(f"{clean_model} supports at most 3 reference videos (got {len(vids)}).")
        if len(auds) > 3:
            raise ValueError(f"{clean_model} supports at most 3 reference audios (got {len(auds)}).")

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

        # Never emit input_reference alongside metadata.content or multi-image arrays:
        # relay_utils overwrites images=[input_reference] and Ark prepends images ahead of metadata.content.
        if last_url:
            content: list[dict[str, Any]] = [
                {"type": "image_url", "image_url": {"url": img_url}, "role": "first_frame"},
                {"type": "image_url", "image_url": {"url": last_url}, "role": "last_frame"},
            ]
            seen_frames = {img_url, last_url}
            for u in _dedupe_urls(refs):
                if u not in seen_frames:
                    content.append({"type": "image_url", "image_url": {"url": u}, "role": "reference_image"})
            meta["content"] = content
        elif img_url or refs:
            all_imgs = _dedupe_urls([img_url, *refs])
            if len(all_imgs) == 1:
                body["input_reference"] = all_imgs[0]
                body["images"] = all_imgs
            elif len(all_imgs) > 1:
                body["images"] = all_imgs

        if vids:
            body["videos"] = vids
        if auds:
            body["audio_urls"] = auds
            aud_items = [{"type": "audio_url", "audio_url": {"url": u}, "role": "reference_audio"} for u in auds]
            existing_content = meta.get("content")
            meta["content"] = [*existing_content, *aud_items] if isinstance(existing_content, list) else aud_items
        if meta:
            body["metadata"] = meta
        return body

    if is_happywan:
        if isinstance(duration, bool) or not isinstance(duration, int) or duration < 4 or duration > 45:
            raise ValueError(
                f"HappyWan ({clean_model}) requires an integer duration between 4 and 45 seconds "
                f"(got {duration!r}; auto/-1 is not supported)."
            )
        norm_res = res.upper()
        if norm_res not in ("480P", "720P", "1080P"):
            raise ValueError(
                f"HappyWan ({clean_model}) supports 480P, 720P, or 1080P resolution only (got {res!r}; rejected at $0)."
            )
        if last_url and not img_url:
            raise ValueError("HappyWan (happywan) requires first_frame whenever last_frame is provided.")
        unique_refs = _dedupe_urls(refs)
        for candidate in [img_url, last_url, *unique_refs, *vids, *auds]:
            if candidate and not candidate.lower().startswith("https://"):
                raise ValueError(
                    "HappyWan (happywan) requires public https:// media URLs for first_frame, last_frame, "
                    "reference_images, reference_videos, and reference_audios (inline ComfyUI IMAGE base64 data URIs "
                    "and non-HTTPS URLs are not accepted by happywan). Pass public https:// URLs in the URL fields."
                )
        frame_urls = {u for u in (img_url, last_url) if u}
        if frame_urls:
            if vids or auds:
                raise ValueError(
                    "HappyWan (happywan) cannot mix first_frame/last_frame with reference_videos or reference_audios."
                )
            extra_refs = [u for u in unique_refs if u not in frame_urls]
            if extra_refs:
                raise ValueError(
                    "HappyWan (happywan) cannot mix first_frame/last_frame with different reference_images URLs. "
                    "Use either first_frame (+ optional last_frame) OR reference_images."
                )
        elif len(unique_refs) > 50:
            raise ValueError(f"HappyWan (happywan) supports at most 50 reference images (got {len(unique_refs)}).")
        body["duration"] = int(duration)
        body["seconds"] = str(int(duration))
        body["resolution"] = norm_res
        if ratio:
            body["ratio"] = ratio
        body["audio"] = bool(generate_audio)
        body["output_format"] = "mp4"
        if img_url:
            body["first_frame"] = img_url
        if last_url:
            body["last_frame"] = last_url
        if not frame_urls:
            if unique_refs:
                body["reference_images"] = unique_refs
            if vids:
                body["videos"] = vids
            if auds:
                body["audios"] = auds
        return body

    if is_minimax_h3:
        is_h3_max = "h3-max" in lower or "h3_max" in lower
        max_dur = 30 if is_h3_max else 15
        if isinstance(duration, bool) or not isinstance(duration, int) or duration < 4 or duration > max_dur:
            raise ValueError(
                f"{clean_model} requires an integer duration between 4 and {max_dur} seconds (got {duration!r})."
            )
        norm_res = res.upper()
        allowed_h3_res = ("768P", "1080P", "2K", "4K") if is_h3_max else ("768P", "1080P", "2K")
        if norm_res not in allowed_h3_res:
            hint = " (use MiniMax-H3-Max for 4K)" if not is_h3_max and norm_res == "4K" else ""
            raise ValueError(
                f"{clean_model} supports {', '.join(allowed_h3_res)} resolution only{hint} (got {res!r}; rejected at $0)."
            )
        for candidate in [*vids, *auds]:
            if candidate and not candidate.lower().startswith("https://"):
                raise ValueError(f"{clean_model} requires public https:// reference video/audio URLs.")
        if not is_h3_max and vids:
            raise ValueError(
                "MiniMax-H3 does not support reference_videos (use MiniMax-H3-Max for reference video input)."
            )
        body["duration"] = int(duration)
        body["seconds"] = str(int(duration))
        body["resolution"] = norm_res
        meta: dict[str, Any] = {}
        if ratio:
            body["ratio"] = ratio
            # MiniMax-H3 reads aspect ratio from metadata.ratio (top-level req.ratio alone is ignored).
            meta["ratio"] = ratio
        if img_url and not last_url and not refs and not vids and not auds:
            body["input_reference"] = img_url
        elif img_url or last_url or refs or vids or auds:
            # Never send input_reference alongside metadata.content on MiniMax-H3/H3-Max (prevents
            # duplicating the first frame), and strictly cap combined frames + references to 9 images.
            content = []
            img_count = 0
            if img_url:
                content.append({"type": "image_url", "image_url": {"url": img_url}, "role": "first_frame"})
                img_count += 1
            if last_url and img_count < 9:
                content.append({"type": "image_url", "image_url": {"url": last_url}, "role": "last_frame"})
                img_count += 1
            for u in _dedupe_urls(refs):
                if img_count >= 9:
                    break
                content.append({"type": "image_url", "image_url": {"url": u}, "role": "reference_image"})
                img_count += 1
            for u in vids:
                content.append({"type": "video_url", "video_url": {"url": u}})
            for u in auds:
                content.append({"type": "audio_url", "audio_url": {"url": u}, "role": "reference_audio"})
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


def inspect_mj_flag(text: str, names: tuple[str, ...]) -> tuple[bool, bool]:
    """Scan whitespace/comma/semicolon-separated Midjourney tokens (last flag wins)."""
    present = False
    active = False
    for tok in re.split(r"[\s,;]+", text or ""):
        low = tok.lower()
        for name in names:
            prefix = f"--{name}"
            if low == prefix:
                present = True
                active = True
            elif low.startswith(prefix + "="):
                present = True
                active = low[len(prefix) + 1 :].strip() not in ("false", "0", "no", "off")
    return present, active


def has_active_mj_flag(text: str, names: tuple[str, ...]) -> bool:
    return inspect_mj_flag(text, names)[1]


def _infer_mj_aspect_ratio_from_size(width: int, height: int) -> str:
    if width <= 0 or height <= 0 or width == height:
        return ""
    ratio = width / height
    for label, target in (
        ("16:9", 16 / 9),
        ("9:16", 9 / 16),
        ("21:9", 21 / 9),
        ("9:21", 9 / 21),
        ("3:2", 3 / 2),
        ("2:3", 2 / 3),
        ("4:3", 4 / 3),
        ("3:4", 3 / 4),
        ("5:4", 5 / 4),
        ("4:5", 4 / 5),
    ):
        if abs(ratio - target) / target <= 0.025:
            return label
    g = math.gcd(width, height) or 1
    return f"{width // g}:{height // g}"


def build_image_payload(
    *,
    model: str,
    prompt: str,
    resolution: str | None = None,
    aspect_ratio: str = "auto",
    size: str = "",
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

    is_async_mj = lower in ASYNC_MIDJOURNEY_MODELS
    is_sync_mj = lower.startswith("midjourney-imagine-") and not is_async_mj
    is_mj = is_async_mj or is_sync_mj
    is_seedream = "seedream" in lower
    is_unified_clarity = lower.startswith("gpt-image-2") or lower.startswith("nano-banana")

    eff_resolution = ("auto" if is_mj else "2K") if resolution is None else resolution
    norm_res = (eff_resolution or "").strip().upper()
    clean_size = (size or "").strip()
    size_m = re.match(r"^\s*(\d{3,5})\s*[xX*×]\s*(\d{3,5})\s*$", clean_size)
    size_w = int(size_m.group(1)) if size_m else 0
    size_h = int(size_m.group(2)) if size_m else 0
    size_max_side = max(size_w, size_h)

    if is_sync_mj and int(n) not in (1, 4):
        raise ValueError(
            f"{clean_model} returns 4 standalone PNGs per call (n={n} rejected pre-flight at $0; use n=1 or n=4)."
        )

    if lower == "midjourney-imagine-v7":
        bad_flags: list[str] = []
        if has_active_mj_flag(clean_prompt, ("hd",)):
            bad_flags.append("--hd")
        if has_active_mj_flag(clean_prompt, ("4k", "uhd")):
            bad_flags.append("--4k")
        for flag in ("--cref", "--stop"):
            if re.search(rf"(?:^|[\s,;]){re.escape(flag)}(?:=[^\s,;]+)?(?:$|[\s,;])", clean_prompt, re.IGNORECASE):
                bad_flags.append(flag)
        if norm_res in ("2K", "4K") and "--hd" not in bad_flags:
            bad_flags.append(f"--hd (resolution={norm_res})")
        if size_max_side >= 1800 and "--hd" not in bad_flags:
            bad_flags.append(f"--hd (size={clean_size})")
        if bad_flags:
            raise ValueError(
                f"midjourney-imagine-v7 does not support {', '.join(bad_flags)} (upstream returns HTTP 400 at $0 charge). "
                "Remove unsupported flags or switch to midjourney-imagine-v9 or midjourney-imagine-v8.2 for --hd 2K."
            )

    if lower in ("midjourney-imagine-v9", "midjourney-imagine-v8.2"):
        if (
            norm_res == "4K"
            or has_active_mj_flag(clean_prompt, ("4k", "uhd"))
            or "4k" in clean_size.lower()
            or "uhd" in clean_size.lower()
            or size_max_side >= 3200
        ):
            raise ValueError(
                f"{clean_model} supports 1K (default) and 2K (--hd) only; 4K (>=3200px) output is not supported (rejected at $0)."
            )
        hd_present, hd_active = inspect_mj_flag(clean_prompt, ("hd",))
        if norm_res == "1K" and (size_max_side >= 1800 or hd_active):
            raise ValueError(f"{clean_model} has conflicting resolution (1K) and 2K/--hd parameters.")
        if (norm_res == "2K" or (1800 <= size_max_side < 3200)) and hd_present and not hd_active:
            raise ValueError(f"{clean_model} has conflicting resolution/size (2K) and disabled --hd flag.")

    if is_sync_mj:
        max_mj_refs = 4
        if len(refs) > max_mj_refs:
            raise ValueError(f"{clean_model} supports at most {max_mj_refs} reference image(s) (got {len(refs)}).")

    if is_async_mj and has_refs:
        raise ValueError(
            f"Async {clean_model} (/generations) does not support reference images. "
            "Switch model to midjourney-imagine-v9 or midjourney-imagine-v8.2 for reference-image / --sref editing."
        )

    if is_seedream and int(n) != 1:
        raise ValueError(f"{clean_model} requires n=1 (multi-image batches are not supported via n>1).")

    if is_async_mj:
        endpoint = "/generations"
    elif not is_mj and has_refs:
        endpoint = "/v1/images/edits"
    else:
        endpoint = "/v1/images/generations"

    effective_prompt = clean_prompt
    if is_mj:
        eff_ar = (
            aspect_ratio.strip()
            if aspect_ratio and aspect_ratio.strip().lower() != "auto"
            else _infer_mj_aspect_ratio_from_size(size_w, size_h)
        )
        if eff_ar and not re.search(r"(?:^|[\s,;])--(?:ar|aspect)(?:=[^\s,;]+)?(?:$|[\s,;])", effective_prompt, re.IGNORECASE):
            effective_prompt = f"{effective_prompt} --ar {eff_ar}"
        if (
            is_sync_mj
            and lower != "midjourney-imagine-v7"
            and (norm_res == "2K" or (1800 <= size_max_side < 3200))
            and not has_active_mj_flag(effective_prompt, ("hd",))
        ):
            effective_prompt = f"{effective_prompt} --hd"

    body: dict[str, Any] = {
        "model": clean_model,
        "prompt": effective_prompt,
    }

    if is_seedream:
        body["size"] = resolve_seedream_size(eff_resolution, aspect_ratio)
        body["n"] = 1
        body["response_format"] = "b64_json"
    elif not is_mj:
        body["response_format"] = "b64_json"
        if eff_resolution and eff_resolution.lower() != "auto":
            body["resolution"] = eff_resolution
            if has_refs and is_unified_clarity:
                # Multipart /v1/images/edits passes explicit clarity fields directly to image routes.
                body["imageSize"] = eff_resolution
                body["quality"] = eff_resolution
        if aspect_ratio and aspect_ratio.lower() != "auto":
            body["aspect_ratio"] = aspect_ratio
        if int(n) > 0:
            body["n"] = int(n)
    elif is_async_mj:
        body["n"] = 1
    else:
        body["response_format"] = "b64_json"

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


def decode_images_to_numpy(
    resp_json: dict[str, Any],
    timeout: int = 120,
    *,
    task_id: str = "",
    api_key: str = "",
) -> tuple[np.ndarray, list[str]]:
    """Convert ModelPop image response (b64_json or verified ModelPop HTTPS proxy/host) to (B, H, W, 3) float32 array."""
    items = _extract_image_entries(resp_json)
    if not items:
        raise RuntimeError(f"ModelPop returned no image data: {json.dumps(resp_json)[:400]}")

    arrays: list[np.ndarray] = []
    urls: list[str] = []
    proxy_fetched = False
    for item in items:
        raw_bytes: bytes | None = None
        img_url = str(item.get("url") or item.get("image_url") or "").strip()
        if img_url:
            urls.append(img_url)
        b64_data = str(item.get("b64_json") or "").strip()
        if b64_data:
            raw_bytes = base64.b64decode(b64_data)
        elif img_url and is_allowed_service_url(img_url):
            # Download strictly over HTTPS from ModelPop's own hosts with every redirect hop validated.
            dl = _safe_service_request("GET", img_url, timeout=timeout)
            raise_for_api_error(dl, "image download")
            raw_bytes = dl.content
        elif task_id and api_key and not proxy_fetched:
            # Async image tasks (e.g. /generations) stream via ModelPop's own authenticated artifact proxy.
            proxy_url = f"{resolve_base_url()}/v1/tasks/{quote(task_id, safe='')}/artifacts/image/content"
            dl = _safe_service_request(
                "GET",
                proxy_url,
                headers=build_headers(api_key, json_body=False),
                timeout=timeout,
            )
            raise_for_api_error(dl, f"task image download ({task_id})")
            raw_bytes = dl.content
            proxy_fetched = True
        elif img_url:
            # Reject untrusted external image hosts without making any outbound request (SSRF protection).
            validate_service_url(img_url)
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
    output_dir: str,
    prefix: str,
    timeout: int = 180,
) -> tuple[str, str]:
    """Download video MP4 strictly over HTTPS from ModelPop's own hosts into a sanitized output path."""
    filename = resolve_safe_output_path(output_dir, prefix, task_id)
    root = resolve_base_url()

    def _stream_to_file(url: str, headers: dict[str, str] | None = None) -> None:
        resp = _safe_service_request("GET", url, headers=headers, stream=True, timeout=timeout)
        try:
            raise_for_api_error(resp, "video download")
            with filename.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        fh.write(chunk)
        finally:
            if hasattr(resp, "close"):
                resp.close()

    if video_url and is_allowed_service_url(video_url):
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

    if video_url:
        raise ValueError(
            f"Refusing to download video from non-{ALLOWED_SERVICE_DOMAIN} host without a ModelPop task_id."
        )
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
    poll_interval: int = 6,
    timeout: int = 600,
) -> tuple[Any, list[str], str, dict[str, Any]]:
    """Submit image or Midjourney generation strictly to ModelPop's own HTTPS API root."""
    bin_imgs = list(reference_image_bytes or [])
    raw_refs = [str(u).strip() for u in (reference_images or []) if str(u).strip()]
    inline_data_refs = [u for u in raw_refs if u.startswith("data:image/")]
    remote_url_refs = [u for u in raw_refs if not u.startswith("data:image/")]

    lower = (model or "").strip().lower()
    is_mj = lower in ASYNC_MIDJOURNEY_MODELS or lower.startswith("midjourney-imagine-")
    is_seedream = "seedream" in lower

    # Never fetch remote reference URLs from the ComfyUI server (SSRF protection).
    # Multipart uploads are used ONLY for in-memory ComfyUI IMAGE tensors and inline data:image/ URIs.
    has_local_media = bool(bin_imgs) or bool(inline_data_refs)
    if has_local_media and remote_url_refs and not is_mj:
        raise ValueError(
            "Do not mix wired ComfyUI IMAGE tensors with remote reference_image_urls in one edit request "
            "(server-side fetching of arbitrary URLs is disabled). Wire all references as ComfyUI IMAGE tensors "
            "or pass only https:// URLs."
        )
    use_multipart = (not is_mj) and has_local_media

    merged_refs = list(raw_refs)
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
    root = resolve_base_url()
    req_timeout = 600 if "midjourney" in lower else 180
    idem_key = f"comfyui-img-{uuid.uuid4().hex}"

    if use_multipart:
        form_data = {k: str(v) for k, v in payload.items()}
        all_pngs: list[bytes] = [resolve_reference_to_png_bytes(b) for b in bin_imgs]
        for ref in inline_data_refs:
            all_pngs.append(resolve_reference_to_png_bytes(ref))
        field_name = "image[]" if len(all_pngs) > 1 and not is_seedream else "image"
        files = [(field_name, (f"reference_{idx + 1}.png", content, "image/png")) for idx, content in enumerate(all_pngs)]
        post_headers = build_headers(api_key, json_body=False)
        post_headers["Idempotency-Key"] = idem_key
        resp = _safe_service_request(
            "POST",
            f"{root}{endpoint}",
            headers=post_headers,
            data=form_data,
            files=files,
            timeout=req_timeout,
        )
    else:
        post_headers = build_headers(api_key)
        post_headers["Idempotency-Key"] = idem_key
        resp = _safe_service_request(
            "POST",
            f"{root}{endpoint}",
            headers=post_headers,
            json_body=payload,
            timeout=req_timeout,
        )
    raise_for_api_error(resp, f"image request ({model})")
    data = resp.json()

    task_id = str(data.get("task_id") or data.get("id") or "").strip()
    if endpoint == "/generations" and not _extract_image_entries(data) and task_id:
        poll_url = f"{root}/generations/{quote(task_id, safe='')}"
        deadline = time.time() + timeout
        while time.time() < deadline:
            poll = _safe_service_request(
                "GET",
                poll_url,
                headers=build_headers(api_key, json_body=False),
                timeout=30,
            )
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

    np_batch, urls = decode_images_to_numpy(data, timeout=180, task_id=task_id, api_key=api_key)
    return to_comfy_image_tensor(np_batch), urls, task_id, data


def submit_and_poll_video(
    *,
    api_key: str,
    payload: dict[str, Any],
    poll_interval: int | None = None,
    timeout: int | None = None,
    idempotency_key: str = "",
) -> tuple[str, str, dict[str, Any]]:
    """Submit unified POST /v1/videos with Idempotency-Key and poll GET /v1/videos/{task_id} with transient retry."""
    root = resolve_base_url()
    model_id = str(payload.get("model") or "unknown")
    effective_timeout = int(timeout) if (timeout is not None and int(timeout) > 0) else default_video_timeout(model_id)
    effective_poll_interval = (
        max(2, int(poll_interval)) if (poll_interval is not None and int(poll_interval) > 0) else default_video_poll_interval(model_id)
    )
    idem_key = (idempotency_key or "").strip() or f"comfyui-vid-{uuid.uuid4().hex}"
    headers = build_headers(api_key)
    headers["Idempotency-Key"] = idem_key

    submitted: dict[str, Any] | None = None
    last_submit_exc: Exception | None = None
    for attempt in range(3):
        try:
            resp = _safe_service_request("POST", f"{root}/v1/videos", headers=headers, json_body=payload, timeout=60)
        except requests.RequestException as exc:
            last_submit_exc = exc
            if attempt < 2:
                time.sleep(min(5, 2 ** attempt))
                continue
            raise RuntimeError(f"ModelPop video submit ({model_id}) failed after retries: {exc}") from exc

        status_code = getattr(resp, "status_code", 200)
        if isinstance(status_code, int) and status_code in TRANSIENT_HTTP_CODES and attempt < 2:
            time.sleep(min(5, 2 ** attempt))
            continue
        raise_for_api_error(resp, f"video submit ({model_id})")
        try:
            parsed = resp.json()
            if not isinstance(parsed, dict):
                raise ValueError(f"Expected JSON object from /v1/videos, got {type(parsed).__name__}")
            submitted = parsed
            break
        except ValueError as exc:
            last_submit_exc = exc
            if attempt < 2:
                time.sleep(min(5, 2 ** attempt))
                continue
            raise RuntimeError(f"ModelPop video submit ({model_id}) returned invalid JSON after retries: {exc}") from exc

    if submitted is None:
        raise RuntimeError(f"ModelPop video submit ({model_id}) failed: {last_submit_exc}")

    task_id = str(
        submitted.get("id")
        or submitted.get("task_id")
        or submitted.get("request_id")
        or ""
    ).strip()
    if not task_id:
        direct_url = extract_video_url(submitted)
        return direct_url, "", submitted

    deadline = time.time() + effective_timeout
    poll_url = f"{root}/v1/videos/{quote(task_id, safe='')}"
    consecutive_transient_errors = 0
    while time.time() < deadline:
        try:
            poll = _safe_service_request(
                "GET",
                poll_url,
                headers=build_headers(api_key, json_body=False),
                timeout=30,
            )
        except requests.RequestException as exc:
            consecutive_transient_errors += 1
            if consecutive_transient_errors >= 10:
                raise RuntimeError(
                    f"ModelPop video poll ({task_id}) failed after {consecutive_transient_errors} consecutive network errors: {exc}"
                ) from exc
            time.sleep(effective_poll_interval)
            continue

        poll_status = getattr(poll, "status_code", 200)
        if isinstance(poll_status, int) and poll_status in TRANSIENT_HTTP_CODES:
            consecutive_transient_errors += 1
            if consecutive_transient_errors >= 10:
                raise_for_api_error(poll, f"video poll ({task_id})")
            time.sleep(effective_poll_interval)
            continue
        raise_for_api_error(poll, f"video poll ({task_id})")
        try:
            body = poll.json()
            if not isinstance(body, dict):
                raise ValueError(f"Non-object poll payload: {type(body).__name__}")
            consecutive_transient_errors = 0
        except ValueError as exc:
            consecutive_transient_errors += 1
            if consecutive_transient_errors >= 10:
                raise RuntimeError(
                    f"ModelPop video poll ({task_id}) returned invalid JSON {consecutive_transient_errors} times: {exc}"
                ) from exc
            time.sleep(effective_poll_interval)
            continue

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
        time.sleep(effective_poll_interval)

    raise TimeoutError(f"Timed out after {effective_timeout}s waiting for ModelPop video task {task_id}.")
