"""Strict per-family API contract unit tests for comfyui-modelpop."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import os
import socket
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import requests
from PIL import Image

PKG_DIR = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "comfyui_modelpop", PKG_DIR / "__init__.py", submodule_search_locations=[str(PKG_DIR)]
)
mod = importlib.util.module_from_spec(spec)
sys.modules["comfyui_modelpop"] = mod
assert spec.loader is not None
spec.loader.exec_module(mod)
client = sys.modules["comfyui_modelpop.modelpop_client"]


def _fake_public_dns(host: str, port: int, *args, **kwargs):
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("104.21.0.1", port))]


def _sample_png_bytes(fmt: str = "PNG") -> bytes:
    img = Image.new("RGB", (8, 6), color=(12, 128, 240))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _sample_png_b64() -> str:
    return base64.b64encode(_sample_png_bytes("PNG")).decode("ascii")


def _sample_comfy_image(batch: int = 1, channels: int = 3) -> np.ndarray:
    return np.full((batch, 6, 8, channels), 0.5, dtype=np.float32)


def _ok_resp(payload: dict) -> MagicMock:
    resp = MagicMock()
    resp.status_code = 200
    resp.headers = {}
    resp.json.return_value = payload
    resp.text = ""
    return resp


class TestComfyUIBackendContracts(unittest.TestCase):
    def test_node_mappings_and_dynamic_inputs(self) -> None:
        self.assertEqual(len(mod.NODE_CLASS_MAPPINGS), 4)
        self.assertEqual(set(mod.NODE_CLASS_MAPPINGS.keys()), set(mod.NODE_DISPLAY_NAME_MAPPINGS.keys()))

        video_inputs = mod.NODE_CLASS_MAPPINGS["ModelPopVideoNode"].INPUT_TYPES()
        self.assertEqual(video_inputs["required"]["duration"][1]["min"], -1)
        self.assertIn("custom_model_id", video_inputs["optional"])
        self.assertIn("first_frame_image", video_inputs["optional"])
        self.assertIn("last_frame_image", video_inputs["optional"])
        self.assertIn("reference_images", video_inputs["optional"])
        self.assertIn("reference_video_urls", video_inputs["optional"])
        self.assertIn("reference_audio_urls", video_inputs["optional"])
        self.assertIn("timeout_seconds", video_inputs["optional"])
        # Backwards-compatibility invariant: newly added widgets MUST come strictly after download_to_output
        opt_keys = list(video_inputs["optional"].keys())
        self.assertLess(opt_keys.index("download_to_output"), opt_keys.index("reference_video_urls"))
        self.assertLess(opt_keys.index("reference_video_urls"), opt_keys.index("reference_audio_urls"))
        self.assertLess(opt_keys.index("reference_audio_urls"), opt_keys.index("timeout_seconds"))

        image_inputs = mod.NODE_CLASS_MAPPINGS["ModelPopImageNode"].INPUT_TYPES()
        self.assertIn("1.5K", image_inputs["required"]["resolution"][0])
        self.assertIn("reference_image", image_inputs["optional"])
        self.assertIn("custom_model_id", image_inputs["optional"])

    @patch("comfyui_modelpop.modelpop_client.fetch_live_catalog")
    def test_dynamic_catalog_discovers_future_models(self, mock_fetch: MagicMock) -> None:
        client._CATALOG_CACHE["fetched_at"] = 0.0
        client._CATALOG_CACHE["failed_at"] = 0.0
        client._CATALOG_CACHE["video"] = None
        client._CATALOG_CACHE["image"] = None
        client._CATALOG_CACHE["midjourney"] = None
        mock_fetch.return_value = [
            {"model_name": "seedance-3.0-ultra", "supported_endpoint_types": ["openai-video"]},
            {"model_name": "nano-banana-4", "supported_endpoint_types": ["image-generation"]},
        ]
        videos = client.get_dynamic_model_choices("video")
        images = client.get_dynamic_model_choices("image")
        self.assertIn("seedance-3.0-ultra", videos)
        self.assertIn("seedance-2.5-flash-cn", videos)
        self.assertIn("nano-banana-4", images)

    @patch("comfyui_modelpop.modelpop_client.fetch_live_catalog")
    def test_catalog_failure_cooldown_prevents_repeated_startup_timeouts(self, mock_fetch: MagicMock) -> None:
        client._CATALOG_CACHE["fetched_at"] = 0.0
        client._CATALOG_CACHE["failed_at"] = 0.0
        client._CATALOG_CACHE["video"] = None
        client._CATALOG_CACHE["image"] = None
        client._CATALOG_CACHE["midjourney"] = None
        mock_fetch.side_effect = TimeoutError("offline")

        v = client.get_dynamic_model_choices("video")
        i = client.get_dynamic_model_choices("image")
        m = client.get_dynamic_model_choices("midjourney")
        self.assertTrue(len(v) > 0 and len(i) > 0 and len(m) > 0)
        self.assertEqual(mock_fetch.call_count, 1)

    def test_seedance_no_duplicate_input_reference_and_duration_guards(self) -> None:
        # 1) Single first_frame emits input_reference + images WITHOUT duplicating into metadata.content
        single = client.build_video_payload(
            model="seedance-2.5-cn",
            prompt="espresso macro",
            duration=5,
            resolution="720p",
            aspect_ratio="auto",
            first_frame="https://example.com/start.png",
        )
        self.assertEqual(single["aspect_ratio"], "adaptive")
        self.assertEqual(single["metadata"]["ratio"], "adaptive")
        self.assertEqual(single["input_reference"], "https://example.com/start.png")
        self.assertEqual(single["images"], ["https://example.com/start.png"])
        self.assertNotIn("content", single["metadata"])

        # 2) Multi-reference emits images[] WITHOUT input_reference or metadata.content (avoids single-image truncation)
        multi = client.build_video_payload(
            model="seedance-2.5",
            prompt="multi character scene",
            duration=5,
            resolution="720p",
            reference_images=["https://example.com/r1.png", "https://example.com/r2.png"],
        )
        self.assertNotIn("input_reference", multi)
        self.assertEqual(multi["images"], ["https://example.com/r1.png", "https://example.com/r2.png"])
        self.assertNotIn("content", multi["metadata"])

        # 3) Two-frame tensor wire + smart duration -1 emits metadata.content WITHOUT input_reference or images
        uris = client.comfy_image_to_data_uris(_sample_comfy_image(2), max_images=2)
        both = client.build_video_payload(
            model="seedance-2.5-cn",
            prompt="espresso macro",
            duration=-1,
            resolution="4K",
            aspect_ratio="auto",
            first_frame=uris[0],
            last_frame=uris[1],
        )
        self.assertEqual(both["duration"], -1)
        self.assertEqual(both["resolution"], "4k")
        self.assertNotIn("input_reference", both)
        self.assertNotIn("images", both)
        self.assertEqual(both["metadata"]["content"][0]["role"], "first_frame")
        self.assertEqual(both["metadata"]["content"][1]["role"], "last_frame")

        # 4) Duration lower bound >= 4s (allowing -1 auto) & per-model upper bounds
        for bad_dur in (-2, 0, 1, 2, 3, 31, True):
            with self.assertRaises(ValueError):
                client.build_video_payload(model="seedance-2.5", prompt="bad dur", duration=bad_dur)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            client.build_video_payload(model="seedance-2.0", prompt="too long", duration=16)
        with self.assertRaises(ValueError):
            client.build_video_payload(model="seedance-2.5", prompt="orphan", duration=5, last_frame="https://example.com/e.png")

    def test_grok_video_frame_and_reference_modes_never_duplicate_first_image(self) -> None:
        # 1) Single first frame -> image only
        single = client.build_video_payload(
            model="grok-imagine-video-1.5",
            prompt="misty forest lake",
            duration=5,
            resolution="720P",
            aspect_ratio="9:16",
            first_frame="https://example.com/start.png",
        )
        self.assertEqual(single["aspect_ratio"], "9:16")
        self.assertEqual(single["resolution"], "720p")
        self.assertEqual(single["image"], "https://example.com/start.png")
        self.assertNotIn("input_reference", single)
        self.assertNotIn("reference_images", single)
        self.assertNotIn("image_url", single)

        # 2) First + last frame -> image + last_frame (no input_reference / reference_images)
        frames = client.build_video_payload(
            model="grok-imagine-video-1.5",
            prompt="transition",
            duration=5,
            resolution="720p",
            aspect_ratio="16:9",
            first_frame="https://example.com/a.png",
            last_frame="https://example.com/b.png",
        )
        self.assertEqual(frames["image"], "https://example.com/a.png")
        self.assertEqual(frames["last_frame"], "https://example.com/b.png")
        self.assertNotIn("input_reference", frames)
        self.assertNotIn("reference_images", frames)

        # 3) Reference images -> reference_images ONLY (never also input_reference or image)
        refs = client.build_video_payload(
            model="grok-imagine-video-1.5",
            prompt="character walk",
            duration=5,
            resolution="720p",
            reference_images=["https://example.com/r1.png", "https://example.com/r2.png"],
        )
        self.assertEqual(refs["reference_images"], ["https://example.com/r1.png", "https://example.com/r2.png"])
        self.assertNotIn("input_reference", refs)
        self.assertNotIn("image", refs)

        # 4) Reference-to-video at 1080p must fail pre-flight (only 480p / 720p supported)
        with self.assertRaises(ValueError):
            client.build_video_payload(
                model="grok-imagine-video-1.5",
                prompt="character walk",
                resolution="1080p",
                reference_images=["https://example.com/r1.png"],
            )

        # 5) "adaptive" aspect_ratio is omitted on Grok (xAI rejects "adaptive")
        adaptive = client.build_video_payload(
            model="grok-imagine-video-1.5",
            prompt="character walk",
            duration=5,
            resolution="720p",
            aspect_ratio="adaptive",
        )
        self.assertNotIn("aspect_ratio", adaptive)

    def test_wan3_legal_modes_minus_one_duration_and_illegal_combo_guards(self) -> None:
        # 1) Legal first_frame + last_frame with duration=-1 smart auto
        frames = client.build_video_payload(
            model="wan3.0-video-prime",
            prompt="ocean cliff",
            duration=-1,
            resolution="1080p",
            aspect_ratio="16:9",
            first_frame="https://example.com/f1.png",
            last_frame="https://example.com/f2.png",
        )
        self.assertNotIn("first_frame", frames)
        self.assertEqual(frames["duration"], -1)
        self.assertEqual(frames["seconds"], "-1")
        self.assertEqual(frames["resolution"], "1080P")
        self.assertEqual(
            frames["metadata"]["input"]["media"],
            [
                {"type": "first_frame", "url": "https://example.com/f1.png"},
                {"type": "last_frame", "url": "https://example.com/f2.png"},
            ],
        )

        # 2) Legal multi-reference images ONLY
        refs = client.build_video_payload(
            model="wan3.0-video",
            prompt="ocean cliff",
            duration=5,
            resolution="720p",
            aspect_ratio="16:9",
            reference_images=["https://example.com/r1.png", "https://example.com/r2.png"],
        )
        self.assertNotIn("first_frame", refs)
        self.assertEqual(
            refs["metadata"]["input"]["media"],
            [
                {"type": "reference_image", "url": "https://example.com/r1.png"},
                {"type": "reference_image", "url": "https://example.com/r2.png"},
            ],
        )

        # 3) Illegal frames + reference_images mix must be rejected pre-flight
        with self.assertRaises(ValueError):
            client.build_video_payload(
                model="wan3.0-video",
                prompt="mix",
                first_frame="https://example.com/f1.png",
                reference_images=["https://example.com/r1.png"],
            )

        # 4) Illegal orphan last_frame without first_frame must be rejected pre-flight
        with self.assertRaises(ValueError):
            client.build_video_payload(
                model="wan3.0-video",
                prompt="orphan",
                last_frame="https://example.com/f2.png",
            )

    def test_happywan_4_to_45s_and_frame_reference_mix_guards(self) -> None:
        # 1) Valid 4..45s first+last frame (repeating same frame URL in reference_images is normalized cleanly)
        payload = client.build_video_payload(
            model="happywan",
            prompt="kyoto alley rain",
            duration=4,
            resolution="720p",
            aspect_ratio="16:9",
            generate_audio=True,
            first_frame="https://example.com/start.png",
            last_frame="https://example.com/end.png",
            reference_images=["https://example.com/start.png"],
        )
        self.assertEqual(payload["duration"], 4)
        self.assertEqual(payload["seconds"], "4")
        self.assertEqual(payload["resolution"], "720P")
        self.assertEqual(payload["first_frame"], "https://example.com/start.png")
        self.assertEqual(payload["last_frame"], "https://example.com/end.png")
        self.assertNotIn("reference_images", payload)

        # 2) Valid 45s reference_images + reference_videos + reference_audios (without frames)
        ref_payload = client.build_video_payload(
            model="happywan",
            prompt="character montage",
            duration=45,
            resolution="1080p",
            reference_images=["https://example.com/r1.png", "https://example.com/r2.png"],
            reference_videos=["https://example.com/v1.mp4"],
            reference_audios=["https://example.com/a1.mp3"],
        )
        self.assertEqual(ref_payload["duration"], 45)
        self.assertEqual(ref_payload["reference_images"], ["https://example.com/r1.png", "https://example.com/r2.png"])
        self.assertEqual(ref_payload["videos"], ["https://example.com/v1.mp4"])
        self.assertEqual(ref_payload["audios"], ["https://example.com/a1.mp3"])

        # 3) Rejects duration outside 4..45 (incl. -1, 0, 2, 3, 46, bool) & invalid resolution
        for bad_dur in (-1, 0, 2, 3, 46, True):
            with self.assertRaises(ValueError):
                client.build_video_payload(model="happywan", prompt="test", duration=bad_dur)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            client.build_video_payload(model="happywan", prompt="test", duration=5, resolution="4K")

        # 4) Rejects mixing first_frame/last_frame with DIFFERENT reference_images URLs or reference videos/audios
        with self.assertRaises(ValueError):
            client.build_video_payload(
                model="happywan",
                prompt="mix",
                duration=5,
                first_frame="https://example.com/start.png",
                reference_images=["https://example.com/different.png"],
            )
        with self.assertRaises(ValueError):
            client.build_video_payload(
                model="happywan",
                prompt="mix flf",
                duration=5,
                first_frame="https://example.com/start.png",
                last_frame="https://example.com/end.png",
                reference_images=["https://example.com/start.png", "https://example.com/other.png"],
            )
        with self.assertRaises(ValueError):
            client.build_video_payload(
                model="happywan",
                prompt="mix vid",
                duration=5,
                first_frame="https://example.com/start.png",
                reference_videos=["https://example.com/v1.mp4"],
            )
        with self.assertRaises(ValueError):
            client.build_video_payload(
                model="happywan",
                prompt="orphan",
                duration=5,
                last_frame="https://example.com/end.png",
            )

        # 5) Rejects inline data: URIs and non-HTTPS URLs
        for bad_url in ("data:image/png;base64,AAAA", "http://example.com/start.png"):
            with self.assertRaises(ValueError):
                client.build_video_payload(model="happywan", prompt="test", duration=5, first_frame=bad_url)

    def test_magi2_native_audio_1080p_and_guards(self) -> None:
        self.assertEqual(client._classify_model_modality({"model_name": "magi-2"}), "video")
        self.assertEqual(client.default_video_resolution("magi-2"), "1080P")
        payload = client.build_video_payload(
            model="magi-2",
            prompt="rainy tokyo ramen chef",
            duration=6,
            resolution="auto",
            aspect_ratio="16:9",
            generate_audio=True,
            first_frame="https://example.com/start.png",
            last_frame="https://example.com/end.png",
            reference_images=["https://example.com/ref1.png"],
        )
        self.assertEqual(payload["model"], "magi-2")
        self.assertEqual(payload["duration"], 6)
        self.assertEqual(payload["seconds"], "6")
        self.assertEqual(payload["resolution"], "1080P")
        self.assertEqual(payload["ratio"], "16:9")
        self.assertTrue(payload["generate_audio"])
        self.assertEqual(
            payload["images"],
            [
                {"url": "https://example.com/start.png", "role": "first_frame"},
                {"url": "https://example.com/end.png", "role": "last_frame"},
                {"url": "https://example.com/ref1.png", "role": "reference_image"},
            ],
        )
        for bad_dur in (-1, 3, 31, 5.5):
            with self.assertRaises(ValueError):
                client.build_video_payload(model="magi-2", prompt="test", duration=bad_dur)  # type: ignore[arg-type]
        for bad_url in ("data:image/png;base64,AAAA", "DATA:image/png;base64,AAAA", "http://example.com/start.png"):
            with self.assertRaises(ValueError):
                client.build_video_payload(
                    model="magi-2",
                    prompt="test",
                    duration=6,
                    first_frame=bad_url,
                )
        # Magi-2 multimodal video/audio refs (deduplicated, max 5 each, https-only)
        magi_multi = client.build_video_payload(
            model="magi-2",
            prompt="follow reference camera",
            duration=8,
            reference_videos=["https://example.com/v1.mp4", "https://example.com/v1.mp4", "https://example.com/v2.mp4"],
            reference_audios=["https://example.com/a1.mp3"],
        )
        self.assertEqual(magi_multi["videos"], ["https://example.com/v1.mp4", "https://example.com/v2.mp4"])
        self.assertEqual(magi_multi["audios"], ["https://example.com/a1.mp3"])
        with self.assertRaises(ValueError):
            client.build_video_payload(
                model="magi-2",
                prompt="too many vids",
                duration=5,
                reference_videos=[f"https://example.com/v{i}.mp4" for i in range(6)],
            )
        with self.assertRaises(ValueError):
            client.build_video_payload(
                model="magi-2",
                prompt="http audio",
                duration=5,
                reference_audios=["http://example.com/a1.mp3"],
            )

    def test_seedance26_and_flash_contracts_and_guards(self) -> None:
        self.assertEqual(client._classify_model_modality({"model_name": "seedance-2.6"}), "video")
        self.assertEqual(client.default_video_resolution("seedance-2.6"), "720p")
        self.assertEqual(client.default_video_timeout("seedance-2.6"), 1260)
        self.assertEqual(client.default_video_timeout("seedance-2.6-flash"), 1260)
        self.assertEqual(client.default_video_poll_interval("seedance-2.6"), 12)
        self.assertEqual(client.default_video_timeout("seedance-2.5"), 600)

        # 1) Flagship 4K + first/last frame + audio ref
        fl = client.build_video_payload(
            model="seedance-2.6",
            prompt="ocean sunrise",
            duration=6,
            resolution="4K",
            aspect_ratio="16:9",
            first_frame="https://example.com/s1.png",
            last_frame="https://example.com/s2.png",
            reference_audios=["https://example.com/a1.mp3"],
        )
        self.assertEqual(fl["resolution"], "4k")
        self.assertEqual(fl["duration"], 6)
        self.assertEqual(fl["seconds"], "6")
        self.assertEqual(fl["first_frame"], "https://example.com/s1.png")
        self.assertEqual(fl["last_frame"], "https://example.com/s2.png")
        self.assertEqual(fl["audios"], ["https://example.com/a1.mp3"])
        self.assertNotIn("metadata", fl)
        self.assertNotIn("input_reference", fl)

        # 2) Single first_frame normalizes to images[] (matches MCP v1.1.10) + Omni-Ref videos/audios
        omni = client.build_video_payload(
            model="seedance-2.6",
            prompt="follow @Video1 camera orbit",
            duration=5,
            resolution="auto",
            aspect_ratio="16:9",
            first_frame="https://example.com/char.png",
            reference_images=["https://example.com/char.png", "https://example.com/prop.png"],
            reference_videos=["https://example.com/v1.mp4"],
            reference_audios=["https://example.com/a1.mp3"],
        )
        self.assertEqual(omni["resolution"], "720p")
        self.assertEqual(omni["images"], ["https://example.com/char.png", "https://example.com/prop.png"])
        self.assertEqual(omni["videos"], ["https://example.com/v1.mp4"])
        self.assertEqual(omni["audios"], ["https://example.com/a1.mp3"])
        self.assertNotIn("first_frame", omni)

        # 3) Flash rejects 4k and enforces 10 img / 5 vid / 5 aud caps
        with self.assertRaises(ValueError):
            client.build_video_payload(model="seedance-2.6-flash", prompt="test", duration=5, resolution="4k")
        with self.assertRaises(ValueError):
            client.build_video_payload(
                model="seedance-2.6-flash",
                prompt="test",
                duration=5,
                reference_videos=[f"https://example.com/v{i}.mp4" for i in range(6)],
            )
        with self.assertRaises(ValueError):
            client.build_video_payload(
                model="seedance-2.6-flash",
                prompt="test",
                duration=5,
                reference_images=[f"https://example.com/i{i}.png" for i in range(11)],
            )

        # 4) Rejects -1/out-of-range/bool duration, generate_audio=False, orphan last_frame, frame+ref/video mix, data:/http://
        for bad_dur in (-1, 3, 31, True, 5.5):
            with self.assertRaises(ValueError):
                client.build_video_payload(model="seedance-2.6", prompt="x", duration=bad_dur)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            client.build_video_payload(model="seedance-2.6", prompt="x", duration=5, generate_audio=False)
        with self.assertRaises(ValueError):
            client.build_video_payload(model="seedance-2.6", prompt="x", duration=5, last_frame="https://example.com/e.png")
        with self.assertRaises(ValueError):
            client.build_video_payload(
                model="seedance-2.6",
                prompt="x",
                duration=5,
                first_frame="https://example.com/s.png",
                last_frame="https://example.com/e.png",
                reference_videos=["https://example.com/v.mp4"],
            )
        with self.assertRaises(ValueError):
            client.build_video_payload(
                model="seedance-2.6",
                prompt="x",
                duration=5,
                first_frame="data:image/png;base64,AAAA",
            )

    def test_kling45_preview_contracts_and_guards(self) -> None:
        self.assertEqual(client._classify_model_modality({"model_name": "kling-4.5-preview"}), "video")
        self.assertEqual(client.default_video_resolution("kling-4.5-preview"), "1080P")
        self.assertEqual(client.default_video_timeout("kling-4.5-preview"), 1260)

        payload = client.build_video_payload(
            model="kling-4.5-preview",
            prompt="continuous 45s steadicam courtyard walk",
            duration=45,
            resolution="auto",
            aspect_ratio="16:9",
            first_frame="https://example.com/start.png",
            last_frame="https://example.com/end.png",
        )
        self.assertEqual(payload["model"], "kling-4.5-preview")
        self.assertEqual(payload["resolution"], "1080P")
        self.assertEqual(payload["duration"], 45)
        self.assertEqual(payload["seconds"], "45")
        self.assertEqual(payload["start_image_url"], "https://example.com/start.png")
        self.assertEqual(payload["end_image_url"], "https://example.com/end.png")
        self.assertNotIn("first_frame", payload)

        # Rejects non-1080P, bad durations, >2500 prompt, generate_audio=False, ref video/audio, >2 images, orphan last_frame
        for bad_res in ("480p", "720p", "4k"):
            with self.assertRaises(ValueError):
                client.build_video_payload(model="kling-4.5-preview", prompt="test", duration=5, resolution=bad_res)
        for bad_dur in (-1, 3, 46, False):
            with self.assertRaises(ValueError):
                client.build_video_payload(model="kling-4.5-preview", prompt="test", duration=bad_dur)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            client.build_video_payload(model="kling-4.5-preview", prompt="a" * 2501, duration=5)
        with self.assertRaises(ValueError):
            client.build_video_payload(model="kling-4.5-preview", prompt="test", duration=5, generate_audio=False)
        with self.assertRaises(ValueError):
            client.build_video_payload(
                model="kling-4.5-preview",
                prompt="test",
                duration=5,
                reference_videos=["https://example.com/v1.mp4"],
            )
        with self.assertRaises(ValueError):
            client.build_video_payload(
                model="kling-4.5-preview",
                prompt="test",
                duration=5,
                reference_images=["https://example.com/1.png", "https://example.com/2.png", "https://example.com/3.png"],
            )
        with self.assertRaises(ValueError):
            client.build_video_payload(
                model="kling-4.5-preview",
                prompt="test",
                duration=5,
                last_frame="https://example.com/end.png",
            )

    @patch("comfyui_modelpop.modelpop_client.time.sleep", return_value=None)
    @patch("comfyui_modelpop.modelpop_client.socket.getaddrinfo", side_effect=_fake_public_dns)
    @patch("comfyui_modelpop.modelpop_client.requests.request")
    def test_video_idempotency_key_transient_retries_and_explicit_timeout(
        self, mock_req: MagicMock, _mock_dns: MagicMock, _mock_sleep: MagicMock
    ) -> None:
        # 1) Submit recovers from transient HTTP 503 reusing the EXACT same Idempotency-Key,
        #    and poll survives transient HTTP 502 + ConnectionError + non-JSON before succeeding.
        resp_503 = MagicMock(status_code=503, headers={}, text="temporarily unavailable")
        resp_502 = MagicMock(status_code=502, headers={}, text="bad gateway")
        resp_bad_json = MagicMock(status_code=200, headers={}, text="<html>502</html>")
        resp_bad_json.json.side_effect = ValueError("not json")
        mock_req.side_effect = [
            resp_503,
            _ok_resp({"id": "vid_retry_1"}),
            resp_502,
            requests.ConnectionError("transient reset"),
            resp_bad_json,
            _ok_resp({"id": "vid_retry_1", "status": "completed", "video_url": "https://modelpop.dev/v1/media/o/ok.mp4"}),
        ]
        url, task_id, _ = client.submit_and_poll_video(
            api_key="sk-test",
            payload={"model": "seedance-2.6", "prompt": "retry test"},
            poll_interval=2,
            timeout=120,
        )
        self.assertEqual(task_id, "vid_retry_1")
        self.assertEqual(url, "https://modelpop.dev/v1/media/o/ok.mp4")
        idem_1 = mock_req.call_args_list[0].kwargs["headers"].get("Idempotency-Key")
        idem_2 = mock_req.call_args_list[1].kwargs["headers"].get("Idempotency-Key")
        self.assertTrue(idem_1 and idem_1 == idem_2)

        # 2) Explicit TimeoutError when deadline expires (never silent success!)
        mock_req.reset_mock()
        mock_req.side_effect = [_ok_resp({"id": "vid_slow_1"})]
        with patch("comfyui_modelpop.modelpop_client.time.time", side_effect=[100.0, 200.0]):
            with self.assertRaises(TimeoutError):
                client.submit_and_poll_video(
                    api_key="sk-test",
                    payload={"model": "kling-4.5-preview", "prompt": "slow test"},
                    timeout=10,
                )

        # 3) SSRF security ValueError during submit/poll aborts IMMEDIATELY (zero retries!)
        mock_req.reset_mock()
        redir_evil = MagicMock(status_code=302, headers={"Location": "http://127.0.0.1:8188/prompt"})
        mock_req.side_effect = [redir_evil]
        with self.assertRaises(ValueError):
            client.submit_and_poll_video(
                api_key="sk-test",
                payload={"model": "seedance-2.6", "prompt": "ssrf test"},
            )
        self.assertEqual(mock_req.call_count, 1)

    def test_bundled_comfyui_workflows_valid_json_and_payload_contracts(self) -> None:
        workflow_dir = PKG_DIR / "workflows"
        json_files = sorted(workflow_dir.glob("*.json"))
        self.assertGreaterEqual(len(json_files), 4)
        for wf_path in json_files:
            wf = json.loads(wf_path.read_text(encoding="utf-8"))
            self.assertIn("nodes", wf, f"Missing nodes in {wf_path.name}")
            for node in wf["nodes"]:
                node_type = node.get("type")
                wv = node.get("widgets_values") or []
                if node_type == "ModelPopVideoNode":
                    self.assertGreaterEqual(len(wv), 12, f"{wf_path.name} missing required ModelPopVideoNode widgets")
                    payload = client.build_video_payload(
                        model=wv[0],
                        prompt=wv[1],
                        resolution=wv[2],
                        duration=wv[3],
                        aspect_ratio=wv[4],
                        generate_audio=wv[5],
                        first_frame=wv[7] if len(wv) > 7 else "",
                        last_frame=wv[8] if len(wv) > 8 else "",
                        reference_images=client.parse_url_lines(wv[9], limit=50) if len(wv) > 9 else [],
                        reference_videos=client.parse_https_url_lines(wv[12], limit=15) if len(wv) > 12 else [],
                        reference_audios=client.parse_https_url_lines(wv[13], limit=15) if len(wv) > 13 else [],
                    )
                    self.assertEqual(payload["model"], wv[0])
                elif node_type == "ModelPopImageNode":
                    self.assertGreaterEqual(len(wv), 7, f"{wf_path.name} missing required ModelPopImageNode widgets")
                    ep, payload = client.build_image_payload(
                        model=wv[0],
                        prompt=wv[1],
                        resolution=wv[2],
                        n=wv[3],
                        aspect_ratio=wv[6],
                    )
                    self.assertEqual(ep, "/v1/images/generations")
                    self.assertEqual(payload["model"], wv[0])

    def test_minimax_h3_no_duplicate_first_frame_and_total_9_cap(self) -> None:
        refs = [f"https://example.com/ref-{i}.png" for i in range(9)]
        payload = client.build_video_payload(
            model="MiniMax-H3-Max",
            prompt="sailboat",
            duration=6,
            resolution="1080p",
            aspect_ratio="16:9",
            first_frame="https://example.com/start.png",
            last_frame="https://example.com/end.png",
            reference_images=refs,
        )
        self.assertNotIn("input_reference", payload)
        self.assertEqual(payload["metadata"]["ratio"], "16:9")
        self.assertEqual(len(payload["metadata"]["content"]), 9)
        self.assertEqual(payload["metadata"]["content"][0]["role"], "first_frame")
        self.assertEqual(payload["metadata"]["content"][1]["role"], "last_frame")

        single = client.build_video_payload(
            model="MiniMax-H3",
            prompt="sailboat",
            duration=6,
            aspect_ratio="9:16",
            first_frame="https://example.com/start.png",
        )
        self.assertEqual(single["input_reference"], "https://example.com/start.png")
        self.assertEqual(single["metadata"]["ratio"], "9:16")
        self.assertNotIn("content", single["metadata"])

        # MiniMax-H3 disables 4K, rejects <4s / >15s / -1, and rejects reference_videos
        with self.assertRaises(ValueError):
            client.build_video_payload(model="MiniMax-H3", prompt="4k blocked", duration=5, resolution="4K")
        for bad_dur in (-1, 0, 1, 2, 3, 16, True):
            with self.assertRaises(ValueError):
                client.build_video_payload(model="MiniMax-H3", prompt="bad dur", duration=bad_dur)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            client.build_video_payload(
                model="MiniMax-H3",
                prompt="no v2v",
                duration=5,
                reference_videos=["https://example.com/v1.mp4"],
            )

        # MiniMax-H3-Max allows 4K, 4..30s, and reference_videos/audios
        h3_max_4k = client.build_video_payload(
            model="MiniMax-H3-Max",
            prompt="4k ok",
            duration=30,
            resolution="4K",
            reference_videos=["https://example.com/v1.mp4"],
            reference_audios=["https://example.com/a1.mp3"],
        )
        self.assertEqual(h3_max_4k["resolution"], "4K")
        self.assertEqual(h3_max_4k["duration"], 30)
        self.assertEqual(h3_max_4k["metadata"]["content"][0]["type"], "video_url")
        self.assertEqual(h3_max_4k["metadata"]["content"][1]["type"], "audio_url")
        for bad_max_dur in (-1, 3, 31):
            with self.assertRaises(ValueError):
                client.build_video_payload(model="MiniMax-H3-Max", prompt="bad dur", duration=bad_max_dur)

    def test_seedream_uses_size_and_image_array_and_enforces_n_equals_1(self) -> None:
        # 1) Text-to-image maps 1K + 16:9 -> 1344x768 in `size` (no ignored resolution/aspect_ratio)
        ep1, body1 = client.build_image_payload(
            model="Seedream5.5",
            prompt="minimalist ceramic",
            resolution="1K",
            aspect_ratio="16:9",
            n=1,
        )
        self.assertEqual(ep1, "/v1/images/generations")
        self.assertEqual(body1["size"], "1344x768")
        self.assertNotIn("resolution", body1)
        self.assertNotIn("aspect_ratio", body1)

        # 2) Multi-URL edit uses `image` array (NOT `images`) on /v1/images/edits
        ep2, body2 = client.build_image_payload(
            model="Seedream5.0pro",
            prompt="merge styles",
            resolution="2K",
            aspect_ratio="auto",
            n=1,
            reference_images=["https://example.com/1.png", "https://example.com/2.png"],
        )
        self.assertEqual(ep2, "/v1/images/edits")
        self.assertEqual(body2["size"], "2K")
        self.assertEqual(body2["image"], ["https://example.com/1.png", "https://example.com/2.png"])
        self.assertNotIn("images", body2)

        # 3) n > 1 rejected pre-flight
        with self.assertRaises(ValueError):
            client.build_image_payload(model="Seedream5.5", prompt="x", n=2)

    @patch("comfyui_modelpop.modelpop_client.socket.getaddrinfo", side_effect=_fake_public_dns)
    @patch("comfyui_modelpop.modelpop_client.requests.request")
    def test_multipart_image_edit_sends_clarity_fields_and_converts_data_uri_to_png(
        self, mock_req: MagicMock, _mock_dns: MagicMock
    ) -> None:
        mock_req.return_value = _ok_resp({"data": [{"b64_json": _sample_png_b64()}]})

        # Mix wired 1-channel tensor + inline JPEG data:image URI (zero server-side remote fetch!)
        data_uri = f"data:image/jpeg;base64,{base64.b64encode(_sample_png_bytes('JPEG')).decode('ascii')}"
        node = mod.NODE_CLASS_MAPPINGS["ModelPopImageNode"]()
        tensor, _, _ = node.run(
            model="nano-banana-3",
            prompt="misty mountains",
            resolution="4K",
            reference_image=_sample_comfy_image(1, channels=1),
            reference_image_urls=data_uri,
            api_key="sk-test",
        )
        self.assertEqual(tuple(tensor.shape), (1, 6, 8, 3))
        self.assertEqual(mock_req.call_args.args[0], "POST")
        self.assertTrue(mock_req.call_args.args[1].endswith("/v1/images/edits"))
        self.assertFalse(mock_req.call_args.kwargs["allow_redirects"])

        # Must include resolution + imageSize + quality + response_format=b64_json on /edits
        form_data = mock_req.call_args.kwargs["data"]
        self.assertEqual(form_data["resolution"], "4K")
        self.assertEqual(form_data["imageSize"], "4K")
        self.assertEqual(form_data["quality"], "4K")
        self.assertEqual(form_data["response_format"], "b64_json")

        # Both parts must be normalized PNG bytes under image[]
        files = mock_req.call_args.kwargs["files"]
        self.assertEqual(len(files), 2)
        for field_name, (fname, raw_bytes, mime) in files:
            self.assertEqual(field_name, "image[]")
            self.assertTrue(fname.endswith(".png"))
            self.assertEqual(mime, "image/png")
            self.assertTrue(raw_bytes.startswith(b"\x89PNG"))

        # Mixing wired IMAGE + remote https:// URL is rejected (never SSRF-fetches remote URLs)
        with self.assertRaises(ValueError):
            node.run(
                model="nano-banana-3",
                prompt="mix",
                reference_image=_sample_comfy_image(1),
                reference_image_urls="https://example.com/photo.jpg",
                api_key="sk-test",
            )

        # URL-only edit on Seedream5.5 stays native JSON on /v1/images/edits (no server-side fetch)
        mock_req.reset_mock()
        node.run(
            model="Seedream5.5",
            prompt="ceramic glaze",
            resolution="1.5K",
            aspect_ratio="16:9",
            reference_image_urls="https://example.com/photo.jpg",
            api_key="sk-test",
        )
        self.assertTrue(mock_req.call_args.args[1].endswith("/v1/images/edits"))
        self.assertIn("json", mock_req.call_args.kwargs)
        self.assertEqual(mock_req.call_args.kwargs["json"]["size"], "2048x1152")
        self.assertEqual(mock_req.call_args.kwargs["json"]["image"], "https://example.com/photo.jpg")
        self.assertEqual(mock_req.call_args.kwargs["json"]["response_format"], "b64_json")

    def test_14_image_cap_no_off_by_one_and_single_channel_tensor(self) -> None:
        # 1-channel tensor must convert cleanly without ValueError
        pngs = client.comfy_image_to_png_bytes(_sample_comfy_image(1, channels=1), max_images=1)
        self.assertEqual(len(pngs), 1)
        self.assertTrue(pngs[0].startswith(b"\x89PNG"))

        # When 14 URLs are already supplied, remaining slots = 0 (never appends a 15th image)
        urls_14 = "\n".join(f"https://example.com/{i}.png" for i in range(14))
        with patch("comfyui_modelpop.nodes.generate_images") as mock_gen:
            mock_gen.return_value = (_sample_comfy_image(1), [], "", {})
            node = mod.NODE_CLASS_MAPPINGS["ModelPopImageNode"]()
            node.run(
                model="nano-banana-3",
                prompt="cap test",
                reference_image=_sample_comfy_image(2),
                reference_image_urls=urls_14,
                api_key="sk-test",
            )
            self.assertEqual(len(mock_gen.call_args.kwargs["reference_images"]), 14)
            self.assertEqual(len(mock_gen.call_args.kwargs["reference_image_bytes"]), 0)

    @patch("comfyui_modelpop.modelpop_client.socket.getaddrinfo", side_effect=_fake_public_dns)
    @patch("comfyui_modelpop.modelpop_client.requests.request")
    def test_video_poller_moderation_blocked_completed_and_api_error_detail(
        self, mock_req: MagicMock, _mock_dns: MagicMock
    ) -> None:
        # 1) API HTTP 400 surfaces actual backend error.message
        bad_resp = MagicMock()
        bad_resp.status_code = 400
        bad_resp.headers = {}
        bad_resp.json.return_value = {"error": {"code": "insufficient_balance", "message": "Please top up USD credits"}}
        bad_resp.text = ""
        mock_req.return_value = bad_resp
        with self.assertRaises(RuntimeError) as ctx_err:
            client.submit_and_poll_video(api_key="sk-test", payload={"model": "seedance-2.5", "prompt": "x"})
        self.assertIn("insufficient_balance: Please top up USD credits", str(ctx_err.exception))

        # 2) status="completed" + error={code:"moderation_blocked"} with no URL must fail cleanly (not 404 /content)
        mock_req.side_effect = [
            _ok_resp({"id": "grok_mod_1"}),
            _ok_resp(
                {
                    "id": "grok_mod_1",
                    "status": "completed",
                    "error": {"code": "moderation_blocked", "message": "The generated video was blocked by content moderation."},
                }
            ),
        ]
        with self.assertRaises(RuntimeError) as ctx_mod:
            client.submit_and_poll_video(api_key="sk-test", payload={"model": "grok-imagine-video-1.5", "prompt": "x"})
        self.assertIn("moderation_blocked", str(ctx_mod.exception))

    @patch("comfyui_modelpop.modelpop_client.socket.getaddrinfo", side_effect=_fake_public_dns)
    @patch("comfyui_modelpop.modelpop_client.requests.request")
    def test_video_poller_done_status_and_content_fallback_download(
        self, mock_req: MagicMock, _mock_dns: MagicMock
    ) -> None:
        submit_resp = _ok_resp({"id": "vid/999"})
        poll_resp = _ok_resp({"id": "vid/999", "status": "done"})

        content_resp = MagicMock()
        content_resp.status_code = 200
        content_resp.headers = {}
        content_resp.iter_content.return_value = [b"\x00\x00\x00\x18ftypmp42"]
        mock_req.side_effect = [submit_resp, poll_resp, content_resp]

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("comfyui_modelpop.nodes._default_output_dir", return_value=tmpdir):
                node = mod.NODE_CLASS_MAPPINGS["ModelPopVideoNode"]()
                url, local_path, task_id, _ = node.run(
                    model="seedance-2.5-flash",
                    custom_model_id="seedance-3.0-preview",
                    prompt="future model test",
                    api_key="sk-test",
                    download_to_output=True,
                )
            self.assertEqual(task_id, "vid/999")
            self.assertTrue(url.endswith("/v1/videos/vid%2F999/content"))
            self.assertTrue(Path(local_path).exists())
            self.assertEqual(Path(local_path).resolve().parent, Path(tmpdir).resolve())
            self.assertTrue(mock_req.call_args_list[2].args[1].endswith("/v1/videos/vid%2F999/content"))

    @patch("comfyui_modelpop.modelpop_client.socket.getaddrinfo", side_effect=_fake_public_dns)
    @patch("comfyui_modelpop.modelpop_client.requests.request")
    def test_midjourney_async_variants_reject_refs_and_v7_flag_guard(
        self, mock_req: MagicMock, _mock_dns: MagicMock
    ) -> None:
        with self.assertRaises(ValueError):
            client.build_image_payload(model="midjourney-imagine-v7", prompt="cabin --stop 80")

        for async_model in ("midjourney-imagine", "midjourney-imagine-fast", "midjourney-imagine-economy"):
            with self.assertRaises(ValueError):
                client.build_image_payload(
                    model=async_model,
                    prompt="studio",
                    reference_images=["https://example.com/ref.png"],
                )
            ep, _ = client.build_image_payload(model=async_model, prompt="studio")
            self.assertEqual(ep, "/generations")

        mock_req.side_effect = [
            _ok_resp({"task_id": "mj_77"}),
            _ok_resp({"status": "done", "data": [{"b64_json": _sample_png_b64()}]}),
        ]

        node = mod.NODE_CLASS_MAPPINGS["ModelPopMidjourneyNode"]()
        tensor, _, task_id, _ = node.run(
            model="midjourney-imagine",
            prompt="minimalist studio --ar 16:9",
            api_key="sk-test",
        )
        self.assertEqual(tuple(tensor.shape), (1, 6, 8, 3))
        self.assertEqual(task_id, "mj_77")
        self.assertTrue(mock_req.call_args_list[0].args[1].endswith("/generations"))
        self.assertTrue(mock_req.call_args_list[1].args[1].endswith("/generations/mj_77"))

    @patch("comfyui_modelpop.modelpop_client.socket.getaddrinfo", side_effect=_fake_public_dns)
    @patch("comfyui_modelpop.modelpop_client.requests.request")
    def test_midjourney_v9_sync_hd_toggle_and_single_ref(
        self, mock_req: MagicMock, _mock_dns: MagicMock
    ) -> None:
        mock_req.return_value = _ok_resp({"data": [{"b64_json": _sample_png_b64()}]})
        node = mod.NODE_CLASS_MAPPINGS["ModelPopMidjourneyNode"]()
        tensor, _, _, _ = node.run(
            model="midjourney-imagine-v9",
            prompt="alpine studio --thinking",
            hd_2k_v8_2_only=True,
            reference_image_url="https://example.com/ref.png",
            api_key="sk-test",
        )
        self.assertEqual(tuple(tensor.shape), (1, 6, 8, 3))
        self.assertTrue(mock_req.call_args.args[1].endswith("/v1/images/generations"))
        sent_body = mock_req.call_args.kwargs["json"]
        self.assertEqual(sent_body["model"], "midjourney-imagine-v9")
        self.assertIn("--hd", sent_body["prompt"])
        self.assertEqual(sent_body["image"], "https://example.com/ref.png")

        # Multi-ref (up to 4 URLs) + --hd=false overridden when hd_2k_v8_2_only=True + --4k=false allowed
        mock_req.reset_mock()
        node.run(
            model="midjourney-imagine-v9",
            prompt="alpine studio --4k=false --hd=false",
            hd_2k_v8_2_only=True,
            reference_image_url="https://example.com/r1.png\nhttps://example.com/r2.png",
            api_key="sk-test",
        )
        sent_multi = mock_req.call_args.kwargs["json"]
        self.assertTrue(sent_multi["prompt"].endswith("--hd"))
        self.assertEqual(sent_multi["images"], ["https://example.com/r1.png", "https://example.com/r2.png"])

    def test_security_no_base_url_widget_and_env_host_locked_to_modelpop(self) -> None:
        # 1) No ComfyUI node may expose a user-controlled base_url widget
        for name, node_cls in mod.NODE_CLASS_MAPPINGS.items():
            inputs = node_cls.INPUT_TYPES()
            self.assertNotIn("base_url", inputs.get("required", {}), f"{name} must not expose base_url")
            self.assertNotIn("base_url", inputs.get("optional", {}), f"{name} must not expose base_url")

        # 2) Non-HTTPS, untrusted hosts, IP literals, credentials, non-443 ports, query/fragment all rejected
        bad_urls = [
            "http://modelpop.dev",
            "https://evil.example.com",
            "https://modelpop.dev.evil.com",
            "https://127.0.0.1",
            "https://169.254.169.254",
            "https://user:pass@modelpop.dev",
            "https://modelpop.dev:8443",
            "https://modelpop.dev?x=1",
            "https://modelpop.dev#frag",
        ]
        with patch("comfyui_modelpop.modelpop_client.socket.getaddrinfo", side_effect=_fake_public_dns):
            for bad in bad_urls:
                with patch.dict(os.environ, {"MODELPOP_BASE_URL": bad}, clear=False):
                    with self.assertRaises(ValueError, msg=f"Must reject {bad}"):
                        client.resolve_base_url()

            # Valid subdomain over HTTPS with public IP works
            with patch.dict(os.environ, {"MODELPOP_BASE_URL": "https://api.modelpop.dev/"}, clear=False):
                self.assertEqual(client.resolve_base_url(), "https://api.modelpop.dev")

        # 3) DNS rebinding / /etc/hosts pointing modelpop.dev to loopback or private IP must be blocked
        for priv_ip in ("127.0.0.1", "10.0.0.5", "169.254.169.254", "::1"):
            fake_priv = lambda h, p, *a, ip=priv_ip, **kw: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, p))]
            with patch("comfyui_modelpop.modelpop_client.socket.getaddrinfo", side_effect=fake_priv):
                with self.assertRaises(ValueError, msg=f"Must block non-global IP {priv_ip}"):
                    client.validate_service_url("https://modelpop.dev/v1/videos")

    @patch("comfyui_modelpop.modelpop_client.socket.getaddrinfo", side_effect=_fake_public_dns)
    @patch("comfyui_modelpop.modelpop_client.requests.request")
    def test_security_redirect_blocks_ssrf_and_strips_auth_across_subdomains(
        self, mock_req: MagicMock, _mock_dns: MagicMock
    ) -> None:
        # 1) Redirect to localhost or external attacker host must fail immediately (never followed)
        redir_evil = MagicMock()
        redir_evil.status_code = 302
        redir_evil.headers = {"Location": "http://127.0.0.1:8188/prompt"}
        mock_req.return_value = redir_evil
        with self.assertRaises(ValueError):
            client._safe_service_request(
                "GET",
                "https://modelpop.dev/v1/videos/vid_1/content",
                headers={"Authorization": "Bearer sk-secret"},
            )
        self.assertEqual(mock_req.call_count, 1)

        # 2) Redirect to another *.modelpop.dev subdomain is validated AND strips Authorization header
        mock_req.reset_mock()
        redir_cdn = MagicMock()
        redir_cdn.status_code = 302
        redir_cdn.headers = {"Location": "https://cdn.modelpop.dev/media/vid_1.mp4"}
        final_ok = _ok_resp({})
        mock_req.side_effect = [redir_cdn, final_ok]
        resp = client._safe_service_request(
            "GET",
            "https://modelpop.dev/v1/videos/vid_1/content",
            headers={"Authorization": "Bearer sk-secret"},
        )
        self.assertIs(resp, final_ok)
        self.assertEqual(mock_req.call_count, 2)
        second_headers = mock_req.call_args_list[1].kwargs["headers"]
        self.assertNotIn("Authorization", second_headers)

    @patch("comfyui_modelpop.modelpop_client.socket.getaddrinfo", side_effect=_fake_public_dns)
    @patch("comfyui_modelpop.modelpop_client.requests.request")
    def test_security_media_downloads_block_untrusted_hosts_and_reference_fetches(
        self, mock_req: MagicMock, _mock_dns: MagicMock
    ) -> None:
        # 1) Reference image helper NEVER fetches remote URLs
        with self.assertRaises(ValueError):
            client.resolve_reference_to_png_bytes("https://169.254.169.254/latest/meta-data")
        self.assertEqual(mock_req.call_count, 0)

        # 2) parse_url_lines drops http:// URLs (https:// and data:image/ only)
        parsed = client.parse_url_lines("http://127.0.0.1:8188/a.png\nhttps://example.com/ok.png")
        self.assertEqual(parsed, ["https://example.com/ok.png"])

        # 3) decode_images_to_numpy rejects non-ModelPop URL when b64_json & task_id are absent (zero network call)
        with self.assertRaises(ValueError):
            client.decode_images_to_numpy({"data": [{"url": "https://evil.example.com/leak.png"}]})
        self.assertEqual(mock_req.call_count, 0)

        # 3b) When task_id + api_key are present (async /generations), fetches via modelpop.dev artifact proxy ONLY
        proxy_img = MagicMock()
        proxy_img.status_code = 200
        proxy_img.headers = {}
        proxy_img.content = _sample_png_bytes()
        mock_req.return_value = proxy_img
        arr, urls = client.decode_images_to_numpy(
            {"data": [{"url": "https://untrusted-cdn.example.com/grid.png"}]},
            task_id="mj_task_9",
            api_key="sk-test",
        )
        self.assertEqual(arr.shape, (1, 6, 8, 3))
        self.assertEqual(urls, ["https://untrusted-cdn.example.com/grid.png"])
        self.assertEqual(mock_req.call_count, 1)
        self.assertEqual(
            mock_req.call_args.args[1],
            "https://modelpop.dev/v1/tasks/mj_task_9/artifacts/image/content",
        )
        mock_req.reset_mock()

        # 4) download_video_file ignores untrusted external video_url and fetches ONLY from modelpop.dev /content
        content_resp = MagicMock()
        content_resp.status_code = 200
        content_resp.headers = {}
        content_resp.iter_content.return_value = [b"\x00\x00\x00\x18ftypmp42"]
        mock_req.return_value = content_resp
        with tempfile.TemporaryDirectory() as tmpdir:
            _, path_str = client.download_video_file(
                video_url="https://169.254.169.254/internal.mp4",
                task_id="vid_safe_1",
                api_key="sk-test",
                output_dir=tmpdir,
                prefix="seedance",
            )
            self.assertTrue(Path(path_str).exists())
        self.assertEqual(mock_req.call_count, 1)
        self.assertEqual(mock_req.call_args.args[1], "https://modelpop.dev/v1/videos/vid_safe_1/content")

    def test_security_video_filename_sanitizes_path_traversal_and_absolute_custom_model_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_root = Path(tmpdir).resolve()
            malicious_prefixes = [
                "/tmp/pwn",
                "/etc/cron.d/evil",
                r"C:\Windows\System32\evil",
                "../../../outside",
                "..\\..\\outside",
                "foo/bar/../../baz",
            ]
            for bad_prefix in malicious_prefixes:
                target = client.resolve_safe_output_path(tmpdir, bad_prefix, "../../task/123")
                self.assertEqual(target.parent, out_root, f"Path escaped output dir for {bad_prefix}: {target}")
                self.assertTrue(target.is_relative_to(out_root))
                self.assertNotIn("/", target.name)
                self.assertNotIn("\\", target.name)
                self.assertNotIn("..", target.name)

    def test_muse_video_2_payload_multimodal_and_guards(self) -> None:
        self.assertEqual(client.default_video_resolution("muse-video-2"), "720P")
        self.assertEqual(client.default_video_timeout("muse-video-2"), 1260)
        body = client.build_video_payload(
            model="muse-video-2",
            prompt="Misty cedar coast sunrise dolly shot",
            duration=6,
            resolution="auto",
            aspect_ratio="16:9",
            generate_audio=True,
            first_frame="https://example.com/start.png",
            last_frame="https://example.com/end.png",
            reference_images=["https://example.com/r1.png", "https://example.com/r2.png"],
            reference_videos=["https://example.com/v1.mp4"],
            reference_audios=["https://example.com/a1.mp3"],
        )
        self.assertEqual(
            body,
            {
                "model": "muse-video-2",
                "prompt": "Misty cedar coast sunrise dolly shot",
                "duration": 6,
                "seconds": "6",
                "resolution": "720P",
                "aspect_ratio": "16:9",
                "generate_audio": True,
                "first_frame": "https://example.com/start.png",
                "last_frame": "https://example.com/end.png",
                "images": ["https://example.com/r1.png", "https://example.com/r2.png"],
                "videos": ["https://example.com/v1.mp4"],
                "audios": ["https://example.com/a1.mp3"],
            },
        )
        for bad_dur in (-1, 3, 31, True):
            with self.assertRaises(ValueError):
                client.build_video_payload(model="muse-video-2", prompt="x", duration=bad_dur)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            client.build_video_payload(model="muse-video-2", prompt="x", duration=5, resolution="1080P")
        with self.assertRaises(ValueError):
            client.build_video_payload(model="muse-video-2", prompt="x", duration=5, last_frame="https://example.com/e.png")
        with self.assertRaises(ValueError):
            client.build_video_payload(model="muse-video-2", prompt="x", duration=5, reference_videos=["http://example.com/v.mp4"])
        with self.assertRaises(ValueError):
            client.build_video_payload(
                model="muse-video-2",
                prompt="x",
                duration=5,
                reference_images=[f"https://example.com/{i}.png" for i in range(21)],
            )
        with self.assertRaises(ValueError):
            client.build_video_payload(
                model="muse-video-2",
                prompt="x",
                duration=5,
                reference_videos=[f"https://example.com/{i}.mp4" for i in range(6)],
            )
        with self.assertRaises(ValueError):
            client.build_video_payload(
                model="muse-video-2",
                prompt="x",
                duration=5,
                reference_audios=[f"https://example.com/{i}.mp3" for i in range(6)],
            )

        # Muse Video 2.0 rejects 9:21 & unsupported ratios, and locks generate_audio=True on first+last frame
        for bad_ratio in ("9:21", "32:9"):
            with self.assertRaises(ValueError):
                client.build_video_payload(model="muse-video-2", prompt="x", duration=5, aspect_ratio=bad_ratio)
        flf_locked = client.build_video_payload(
            model="muse-video-2",
            prompt="transition",
            duration=5,
            aspect_ratio="21:9",
            generate_audio=False,
            first_frame="https://example.com/start.png",
            last_frame="https://example.com/end.png",
        )
        self.assertTrue(flf_locked["generate_audio"])
        t2v_silent = client.build_video_payload(
            model="muse-video-2",
            prompt="silent clip",
            duration=5,
            generate_audio=False,
        )
        self.assertFalse(t2v_silent["generate_audio"])

        ep_v9_n4, body_v9_n4 = client.build_image_payload(
            model="midjourney-imagine-v9",
            prompt="test v9 4-img",
            n=4,
            reference_images=["https://example.com/1.png", "https://example.com/2.png"],
        )
        self.assertEqual(ep_v9_n4, "/v1/images/generations")
        self.assertEqual(body_v9_n4["images"], ["https://example.com/1.png", "https://example.com/2.png"])
        for bad_n in (2, 3, 5):
            with self.assertRaises(ValueError):
                client.build_image_payload(
                    model="midjourney-imagine-v9",
                    prompt="test v9",
                    n=bad_n,
                )
        with self.assertRaises(ValueError):
            client.build_image_payload(
                model="midjourney-imagine-v9",
                prompt="test v9 refs",
                n=4,
                reference_images=[f"https://example.com/{i}.png" for i in range(5)],
            )
        # Token-aware flag & clarity conflict guards across V9 / V8.2 / V7
        ep_v7_ok, body_v7_ok = client.build_image_payload(
            model="midjourney-imagine-v7",
            prompt="cabin",
            reference_images=["https://example.com/1.png", "https://example.com/2.png"],
        )
        self.assertEqual(ep_v7_ok, "/v1/images/generations")
        self.assertEqual(body_v7_ok["prompt"], "cabin")
        self.assertEqual(body_v7_ok["images"], ["https://example.com/1.png", "https://example.com/2.png"])
        ep_v9_false4k, _ = client.build_image_payload(model="midjourney-imagine-v9", prompt="cabin --4k=false")
        self.assertEqual(ep_v9_false4k, "/v1/images/generations")
        _, body_v9_wide = client.build_image_payload(model="midjourney-imagine-v9", prompt="cabin", size="2752x1536")
        self.assertEqual(body_v9_wide["prompt"], "cabin --ar 16:9 --hd")
        for bad_call in (
            {"model": "midjourney-imagine-v9", "prompt": "cabin --4k=false --4k"},
            {"model": "midjourney-imagine-v9", "prompt": "cabin", "resolution": "4K"},
            {"model": "midjourney-imagine-v9", "prompt": "cabin", "size": "3200x1800"},
            {"model": "midjourney-imagine-v9", "prompt": "cabin --hd", "resolution": "1K"},
            {"model": "midjourney-imagine-v9", "prompt": "cabin --hd=false", "resolution": "2K"},
            {"model": "midjourney-imagine-v9", "prompt": "cabin --hd=false", "size": "2752x1536"},
            {"model": "midjourney-imagine-v8.2", "prompt": "cabin", "n": 2},
            {"model": "midjourney-imagine-v8.2", "prompt": "cabin", "resolution": "4K"},
            {"model": "midjourney-imagine-v8.2", "prompt": "cabin --4k"},
            {"model": "midjourney-imagine-v8.2", "prompt": "cabin", "size": "3200x1800"},
            {"model": "midjourney-imagine-v7", "prompt": "cabin", "resolution": "2K"},
            {"model": "midjourney-imagine-v7", "prompt": "cabin", "resolution": "4K"},
            {"model": "midjourney-imagine-v7", "prompt": "cabin", "size": "2048x2048"},
            {"model": "midjourney-imagine-v7", "prompt": "cabin --hd=true"},
        ):
            with self.assertRaises(ValueError):
                client.build_image_payload(**bad_call)


if __name__ == "__main__":
    unittest.main()
