"""ComfyUI custom node definitions for ModelPop AI (Dynamic Catalog Edition)."""

from __future__ import annotations

import json
import os
import re
from typing import Any
from urllib.parse import quote

from .modelpop_client import (
    build_video_payload,
    comfy_image_to_data_uris,
    comfy_image_to_png_bytes,
    download_video_file,
    fetch_live_catalog,
    generate_images,
    get_dynamic_model_choices,
    has_active_mj_flag,
    parse_https_url_lines,
    parse_url_lines,
    resolve_base_url,
    resolve_model_id,
    sanitize_filename_component,
    submit_and_poll_video,
)


def _default_output_dir() -> str:
    try:
        import folder_paths  # type: ignore

        base_output = folder_paths.get_output_directory()
        if hasattr(folder_paths, "get_save_image_path"):
            full_output_folder, _, _, _, _ = folder_paths.get_save_image_path("modelpop", base_output)
            return full_output_folder
        return base_output
    except ImportError:
        return os.path.join(os.getcwd(), "output")


class ModelPopVideoNode:
    """Unified dynamic video node covering every live ModelPop video model + custom_model_id override."""

    CATEGORY = "ModelPop AI/Video"
    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("video_url", "local_video_path", "task_id", "metadata_json")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        video_models = get_dynamic_model_choices("video")
        return {
            "required": {
                "model": (video_models, {"default": video_models[0]}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "resolution": (["auto", "480p", "720p", "768P", "1080p", "2K", "4k"], {"default": "auto"}),
                # Supports -1 (smart auto duration on Seedance / Wan 3.0) and 4..45 seconds
                "duration": ("INT", {"default": 5, "min": -1, "max": 45}),
                "aspect_ratio": (["auto", "16:9", "9:16", "1:1", "4:3", "3:4", "21:9", "adaptive"], {"default": "auto"}),
                "generate_audio": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "first_frame_image": ("IMAGE",),
                "last_frame_image": ("IMAGE",),
                "reference_images": ("IMAGE",),
                "custom_model_id": ("STRING", {"default": "", "multiline": False}),
                "first_frame_url": ("STRING", {"default": "", "multiline": False}),
                "last_frame_url": ("STRING", {"default": "", "multiline": False}),
                "reference_image_urls": ("STRING", {"multiline": True, "default": ""}),
                "api_key": ("STRING", {"default": "", "multiline": False}),
                "download_to_output": ("BOOLEAN", {"default": True}),
                # Appended strictly after existing optional widgets to preserve positional widgets_values in saved JSONs
                "reference_video_urls": ("STRING", {"multiline": True, "default": ""}),
                "reference_audio_urls": ("STRING", {"multiline": True, "default": ""}),
                "timeout_seconds": ("INT", {"default": 0, "min": 0, "max": 3600}),
            },
        }

    def run(
        self,
        model: str,
        prompt: str,
        resolution: str = "auto",
        duration: int = 5,
        aspect_ratio: str = "auto",
        generate_audio: bool = True,
        first_frame_image: Any = None,
        last_frame_image: Any = None,
        reference_images: Any = None,
        custom_model_id: str = "",
        first_frame_url: str = "",
        last_frame_url: str = "",
        reference_image_urls: str = "",
        api_key: str = "",
        download_to_output: bool = True,
        reference_video_urls: str = "",
        reference_audio_urls: str = "",
        timeout_seconds: int = 0,
    ) -> tuple[str, str, str, str]:
        effective_model = resolve_model_id(model, custom_model_id)

        first_candidates = parse_url_lines(first_frame_url, limit=1)
        first_uri = first_candidates[0] if first_candidates else ""
        if not first_uri and first_frame_image is not None:
            uris = comfy_image_to_data_uris(first_frame_image, max_images=1)
            first_uri = uris[0] if uris else ""

        last_candidates = parse_url_lines(last_frame_url, limit=1)
        last_uri = last_candidates[0] if last_candidates else ""
        if not last_uri and last_frame_image is not None:
            uris = comfy_image_to_data_uris(last_frame_image, max_images=1)
            last_uri = uris[0] if uris else ""

        refs = parse_url_lines(reference_image_urls, limit=50)
        remaining_tensor_slots = max(0, 14 - len(refs))
        if reference_images is not None and remaining_tensor_slots > 0:
            refs.extend(comfy_image_to_data_uris(reference_images, max_images=remaining_tensor_slots))

        ref_videos = parse_https_url_lines(reference_video_urls, limit=15)
        ref_audios = parse_https_url_lines(reference_audio_urls, limit=15)

        payload = build_video_payload(
            model=effective_model,
            prompt=prompt,
            duration=duration,
            resolution=resolution,
            aspect_ratio=aspect_ratio,
            generate_audio=generate_audio,
            first_frame=first_uri,
            last_frame=last_uri,
            reference_images=refs,
            reference_videos=ref_videos,
            reference_audios=ref_audios,
        )

        video_url, task_id, raw = submit_and_poll_video(
            api_key=api_key,
            payload=payload,
            timeout=timeout_seconds if timeout_seconds and int(timeout_seconds) > 0 else None,
        )

        local_path = ""
        final_url = video_url or (
            f"{resolve_base_url()}/v1/videos/{quote(task_id, safe='')}/content" if task_id else ""
        )
        if download_to_output and (video_url or task_id):
            final_url, local_path = download_video_file(
                video_url=video_url,
                task_id=task_id,
                api_key=api_key,
                output_dir=_default_output_dir(),
                prefix=sanitize_filename_component(effective_model.lower(), "modelpop_video"),
            )

        return final_url, local_path, task_id, json.dumps(raw)


class ModelPopImageNode:
    """Dynamic image generation & reference-image editing node (GPT Image 2.6, Nano Banana, Seedream & future models)."""

    CATEGORY = "ModelPop AI/Image"
    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "image_urls_json", "metadata_json")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        image_models = get_dynamic_model_choices("image")
        return {
            "required": {
                "model": (image_models, {"default": image_models[0]}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "resolution": (["1K", "1.5K", "2K", "4K", "auto"], {"default": "2K"}),
                "n": ("INT", {"default": 1, "min": 1, "max": 4}),
            },
            "optional": {
                "reference_image": ("IMAGE",),
                "custom_model_id": ("STRING", {"default": "", "multiline": False}),
                "reference_image_urls": ("STRING", {"multiline": True, "default": ""}),
                "aspect_ratio": (["auto", "1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3"], {"default": "auto"}),
                "api_key": ("STRING", {"default": "", "multiline": False}),
            },
        }

    def run(
        self,
        model: str,
        prompt: str,
        resolution: str = "2K",
        n: int = 1,
        reference_image: Any = None,
        custom_model_id: str = "",
        reference_image_urls: str = "",
        aspect_ratio: str = "auto",
        api_key: str = "",
    ) -> tuple[Any, str, str]:
        effective_model = resolve_model_id(model, custom_model_id)
        refs = parse_url_lines(reference_image_urls, limit=14)
        remaining_slots = 14 - len(refs)
        bin_imgs = (
            comfy_image_to_png_bytes(reference_image, max_images=remaining_slots)
            if reference_image is not None and remaining_slots > 0
            else []
        )

        tensor, urls, _, raw = generate_images(
            api_key=api_key,
            model=effective_model,
            prompt=prompt,
            resolution=resolution,
            aspect_ratio=aspect_ratio,
            n=n,
            reference_images=refs,
            reference_image_bytes=bin_imgs,
        )
        return tensor, json.dumps(urls), json.dumps(raw)


class ModelPopMidjourneyNode:
    """Midjourney REST API without Discord: V9 (4 pre-split PNGs/call, --thinking/$0, --hd 2K), V8.2, V7 (1K), and async 4-image grid ($0.045)."""

    CATEGORY = "ModelPop AI/Image"
    RETURN_TYPES = ("IMAGE", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("images", "image_urls_json", "task_id", "metadata_json")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        mj_models = get_dynamic_model_choices("midjourney")
        return {
            "required": {
                "model": (mj_models, {"default": mj_models[0]}),
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "Minimalist Scandinavian architectural studio in golden morning light --ar 16:9",
                    },
                ),
                "hd_2k_v8_2_only": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "reference_image": ("IMAGE",),
                "custom_model_id": ("STRING", {"default": "", "multiline": False}),
                "reference_image_url": ("STRING", {"default": "", "multiline": True}),
                "api_key": ("STRING", {"default": "", "multiline": False}),
            },
        }

    def run(
        self,
        model: str,
        prompt: str,
        hd_2k_v8_2_only: bool = False,
        reference_image: Any = None,
        custom_model_id: str = "",
        reference_image_url: str = "",
        api_key: str = "",
    ) -> tuple[Any, str, str, str]:
        effective_model = resolve_model_id(model, custom_model_id)
        final_prompt = (prompt or "").strip()
        if (
            hd_2k_v8_2_only
            and effective_model.lower() in {"midjourney-imagine-v9", "midjourney-imagine-v8.2"}
            and not has_active_mj_flag(final_prompt, ("hd",))
        ):
            final_prompt = f"{final_prompt} --hd"

        max_mj_refs = 1 if effective_model.lower() == "midjourney-imagine-v7" else 4
        refs = parse_url_lines(reference_image_url, limit=max_mj_refs)
        if not refs and reference_image is not None:
            refs = comfy_image_to_data_uris(reference_image, max_images=max_mj_refs)

        tensor, urls, task_id, raw = generate_images(
            api_key=api_key,
            model=effective_model,
            prompt=final_prompt,
            resolution="auto",
            aspect_ratio="auto",
            n=4 if effective_model.lower().startswith("midjourney-imagine-") else 1,
            reference_images=refs,
        )
        return tensor, json.dumps(urls), task_id, json.dumps(raw)


class ModelPopListModelsNode:
    """Zero-auth live catalog discovery node backed by GET https://modelpop.dev/api/pricing."""

    CATEGORY = "ModelPop AI/Utility"
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("models_json", "model_ids_text")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "modality": (["all", "video", "image", "midjourney", "text"], {"default": "all"}),
            },
            "optional": {
                "search_query": ("STRING", {"default": "", "multiline": False}),
            },
        }

    def run(
        self,
        modality: str = "all",
        search_query: str = "",
    ) -> tuple[str, str]:
        from .modelpop_client import _classify_model_modality

        rows = fetch_live_catalog(timeout=15.0)
        q = (search_query or "").strip().lower()
        filtered = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            name = str(row.get("model_name") or "").strip()
            if not name:
                continue
            kind = _classify_model_modality(row)
            if modality != "all" and kind != modality:
                continue
            if q and q not in name.lower():
                continue
            filtered.append(
                {
                    "model": name,
                    "modality": kind,
                    "endpoints": row.get("supported_endpoint_types") or [],
                    "billing_expr": row.get("billing_expr") or "",
                }
            )
        ids_text = "\n".join(item["model"] for item in filtered)
        return json.dumps(filtered, indent=2), ids_text


NODE_CLASS_MAPPINGS = {
    "ModelPopVideoNode": ModelPopVideoNode,
    "ModelPopImageNode": ModelPopImageNode,
    "ModelPopMidjourneyNode": ModelPopMidjourneyNode,
    "ModelPopListModelsNode": ModelPopListModelsNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ModelPopVideoNode": "ModelPop Video (Unified — All Live Models)",
    "ModelPopImageNode": "ModelPop Image & Edit (GPT Image 2.6 / Nano Banana / Seedream)",
    "ModelPopMidjourneyNode": "ModelPop Midjourney REST (No Discord — V9 / V8.2 / V7 / Grid)",
    "ModelPopListModelsNode": "ModelPop Live Catalog & Pricing",
}
