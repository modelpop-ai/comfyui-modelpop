"""Strict per-family API contract unit tests for comfyui-modelpop."""

from __future__ import annotations

import base64
import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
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

    def test_seedance_single_first_frame_always_writes_metadata_content(self) -> None:
        # Critical: even with ONLY 1 first_frame (no last_frame / refs), metadata.content must include it.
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
        self.assertEqual(
            single["metadata"]["content"],
            [{"type": "image_url", "image_url": {"url": "https://example.com/start.png"}, "role": "first_frame"}],
        )

        # Two-frame tensor wire + smart duration -1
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
        self.assertEqual(both["metadata"]["content"][0]["role"], "first_frame")
        self.assertEqual(both["metadata"]["content"][1]["role"], "last_frame")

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

    def test_happywan_supports_minus_one_duration_and_rejects_inline_data_uri(self) -> None:
        payload = client.build_video_payload(
            model="happywan",
            prompt="kyoto alley rain",
            duration=-1,
            resolution="720p",
            aspect_ratio="16:9",
            generate_audio=True,
            first_frame="https://example.com/start.png",
            last_frame="https://example.com/end.png",
        )
        self.assertEqual(payload["duration"], -1)
        self.assertEqual(payload["seconds"], "-1")
        self.assertEqual(payload["resolution"], "720P")
        self.assertEqual(payload["first_frame"], "https://example.com/start.png")
        self.assertEqual(payload["last_frame"], "https://example.com/end.png")

        with self.assertRaises(ValueError):
            client.build_video_payload(
                model="happywan",
                prompt="test",
                duration=5,
                first_frame="data:image/png;base64,AAAA",
            )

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

    @patch("comfyui_modelpop.modelpop_client.requests.get")
    @patch("comfyui_modelpop.modelpop_client.requests.post")
    def test_multipart_image_edit_sends_clarity_fields_and_converts_jpeg_and_data_uri_to_png(
        self, mock_post: MagicMock, mock_get: MagicMock
    ) -> None:
        mock_post.return_value = _ok_resp({"data": [{"b64_json": _sample_png_b64()}]})
        jpeg_resp = MagicMock()
        jpeg_resp.status_code = 200
        jpeg_resp.content = _sample_png_bytes("JPEG")
        mock_get.return_value = jpeg_resp

        # Mix wired 1-channel tensor + JPEG URL + data:image URI
        data_uri = f"data:image/jpeg;base64,{base64.b64encode(_sample_png_bytes('JPEG')).decode('ascii')}"
        node = mod.NODE_CLASS_MAPPINGS["ModelPopImageNode"]()
        tensor, _, _ = node.run(
            model="nano-banana-3",
            prompt="misty mountains",
            resolution="4K",
            reference_image=_sample_comfy_image(1, channels=1),
            reference_image_urls=f"https://example.com/photo.jpg\n{data_uri}",
            api_key="sk-test",
        )
        self.assertEqual(tuple(tensor.shape), (1, 6, 8, 3))
        self.assertTrue(mock_post.call_args.args[0].endswith("/v1/images/edits"))

        # Must include resolution + imageSize + quality for unified clarity models on /edits
        form_data = mock_post.call_args.kwargs["data"]
        self.assertEqual(form_data["resolution"], "4K")
        self.assertEqual(form_data["imageSize"], "4K")
        self.assertEqual(form_data["quality"], "4K")

        # All 3 parts must be normalized PNG bytes under image[]
        files = mock_post.call_args.kwargs["files"]
        self.assertEqual(len(files), 3)
        for field_name, (fname, raw_bytes, mime) in files:
            self.assertEqual(field_name, "image[]")
            self.assertTrue(fname.endswith(".png"))
            self.assertEqual(mime, "image/png")
            self.assertTrue(raw_bytes.startswith(b"\x89PNG"))

        # URL-only edit on OpenAI-compatible image model (gpt-image-2.6-flare) also uploads multipart PNG
        mock_post.reset_mock()
        node.run(
            model="gpt-image-2.6-flare",
            prompt="sunset lighting",
            resolution="2K",
            reference_image_urls="https://example.com/photo.jpg",
            api_key="sk-test",
        )
        self.assertTrue(mock_post.call_args.args[0].endswith("/v1/images/edits"))
        self.assertIn("files", mock_post.call_args.kwargs)
        self.assertEqual(mock_post.call_args.kwargs["data"]["imageSize"], "2K")
        self.assertEqual(mock_post.call_args.kwargs["files"][0][0], "image")

        # URL-only edit on Seedream5.5 stays native JSON on /v1/images/edits
        mock_post.reset_mock()
        node.run(
            model="Seedream5.5",
            prompt="ceramic glaze",
            resolution="1.5K",
            aspect_ratio="16:9",
            reference_image_urls="https://example.com/photo.jpg",
            api_key="sk-test",
        )
        self.assertTrue(mock_post.call_args.args[0].endswith("/v1/images/edits"))
        self.assertIn("json", mock_post.call_args.kwargs)
        self.assertEqual(mock_post.call_args.kwargs["json"]["size"], "2048x1152")
        self.assertEqual(mock_post.call_args.kwargs["json"]["image"], "https://example.com/photo.jpg")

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

    @patch("comfyui_modelpop.modelpop_client.requests.get")
    @patch("comfyui_modelpop.modelpop_client.requests.post")
    def test_video_poller_moderation_blocked_completed_and_api_error_detail(
        self, mock_post: MagicMock, mock_get: MagicMock
    ) -> None:
        # 1) API HTTP 400 surfaces actual backend error.message
        bad_resp = MagicMock()
        bad_resp.status_code = 400
        bad_resp.json.return_value = {"error": {"code": "insufficient_balance", "message": "Please top up USD credits"}}
        bad_resp.text = ""
        mock_post.return_value = bad_resp
        with self.assertRaises(RuntimeError) as ctx_err:
            client.submit_and_poll_video(api_key="sk-test", payload={"model": "seedance-2.5", "prompt": "x"})
        self.assertIn("insufficient_balance: Please top up USD credits", str(ctx_err.exception))

        # 2) status="completed" + error={code:"moderation_blocked"} with no URL must fail cleanly (not 404 /content)
        mock_post.return_value = _ok_resp({"id": "grok_mod_1"})
        mock_get.return_value = _ok_resp(
            {
                "id": "grok_mod_1",
                "status": "completed",
                "error": {"code": "moderation_blocked", "message": "The generated video was blocked by content moderation."},
            }
        )
        with self.assertRaises(RuntimeError) as ctx_mod:
            client.submit_and_poll_video(api_key="sk-test", payload={"model": "grok-imagine-video-1.5", "prompt": "x"})
        self.assertIn("moderation_blocked", str(ctx_mod.exception))

    @patch("comfyui_modelpop.modelpop_client.requests.get")
    @patch("comfyui_modelpop.modelpop_client.requests.post")
    def test_video_poller_done_status_and_content_fallback_download(
        self, mock_post: MagicMock, mock_get: MagicMock
    ) -> None:
        mock_post.return_value = _ok_resp({"id": "vid/999"})
        poll_resp = _ok_resp({"id": "vid/999", "status": "done"})

        content_resp = MagicMock()
        content_resp.status_code = 200
        content_resp.iter_content.return_value = [b"\x00\x00\x00\x18ftypmp42"]
        content_resp.__enter__.return_value = content_resp
        content_resp.__exit__.return_value = None
        mock_get.side_effect = [poll_resp, content_resp]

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
            self.assertTrue(mock_get.call_args_list[1].args[0].endswith("/v1/videos/vid%2F999/content"))

    @patch("comfyui_modelpop.modelpop_client.requests.get")
    @patch("comfyui_modelpop.modelpop_client.requests.post")
    def test_midjourney_async_variants_reject_refs_and_v7_flag_guard(
        self, mock_post: MagicMock, mock_get: MagicMock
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

        mock_post.return_value = _ok_resp({"task_id": "mj_77"})
        mock_get.return_value = _ok_resp({"status": "done", "data": [{"b64_json": _sample_png_b64()}]})

        node = mod.NODE_CLASS_MAPPINGS["ModelPopMidjourneyNode"]()
        tensor, _, task_id, _ = node.run(
            model="midjourney-imagine",
            prompt="minimalist studio --ar 16:9",
            api_key="sk-test",
        )
        self.assertEqual(tuple(tensor.shape), (1, 6, 8, 3))
        self.assertEqual(task_id, "mj_77")
        self.assertTrue(mock_post.call_args.args[0].endswith("/generations"))
        self.assertTrue(mock_get.call_args.args[0].endswith("/generations/mj_77"))


if __name__ == "__main__":
    unittest.main()
