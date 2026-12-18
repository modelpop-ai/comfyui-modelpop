# Ready-to-Drag ComfyUI Workflows (`comfyui-modelpop`)

Drop either JSON directly onto your **ComfyUI** canvas after installing `comfyui-modelpop` and setting `MODELPOP_API_KEY` (or pasting your key into each node's optional `api_key` field).

| Workflow JSON | Pipeline | Live Cost (`2026-12-18`) | Input Notes |
| :--- | :--- | :---: | :--- |
| [`nano_banana_3_to_minimax_h3_i2v.json`](./nano_banana_3_to_minimax_h3_i2v.json) | `ModelPopImageNode` (`nano-banana-3` 2K) → `SaveImage` + `ModelPopVideoNode` (`MiniMax-H3` 1080P, 6s) | **`$0.313`** (`$0.019` + `$0.294`) | Uses native ComfyUI `IMAGE` tensor wiring directly from image node to `first_frame_image` (`seedance-2.5-flash` & `wan3.0-video` also accept wired `IMAGE` tensors). |
| [`magi_2_1080p_stereo_audio.json`](./magi_2_1080p_stereo_audio.json) | `ModelPopVideoNode` (`magi-2`, 1080P native stereo audio, 6s, `16:9`) | **`$0.432`** (`$0.072/s` × 6s) | Integer duration `4–30s`. For image-to-video / reference guidance on `magi-2` (or `happywan` `2–45s`), pass public `https://` URLs into `first_frame_url` / `reference_image_urls` rather than inline `IMAGE` tensors. |

## Prompt Templates & Live API Specs

- **Sand AI Magi-2 Prompts & Specs:** https://modelpop.dev/prompts/model/magi-2
- **MiniMax-H3 Prompts & Specs:** https://modelpop.dev/prompts/model/minimax-h3
- **Nano Banana 3 & Pro Prompts:** https://modelpop.dev/prompts/model/nano-banana
- **HappyWan (Wan 4, 2–45s) Prompts:** https://modelpop.dev/prompts/model/happywan
- **30-Day Public `$0` Failure Refund Proof:** https://modelpop.dev/api/public/reliability
