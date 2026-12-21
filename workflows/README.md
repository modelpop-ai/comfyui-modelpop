# Ready-to-Drag ComfyUI Workflows (`comfyui-modelpop`)

Install **`ModelPop AI Multimodal API Nodes`** (`comfyui-modelpop`) with 1 click inside **ComfyUI Manager**, set `MODELPOP_API_KEY` (or paste your key into each node's optional `api_key` field), and drag any JSON below straight onto your ComfyUI canvas.

| Workflow JSON | Pipeline | Live Cost (`2026-12-21`) | Input & Queue Notes |
| :--- | :--- | :---: | :--- |
| [`seedance_2_6_4k_omni_ref.json`](./seedance_2_6_4k_omni_ref.json) | `ModelPopVideoNode` (`seedance-2.6`, native `4K`, 5s, `16:9`, native stereo audio) | **`$3.595`** (`$0.719/s` × 5s · **-29%** vs BytePlus) | Integer `4–30s`; optional public `https://` URLs for `first_frame_url`/`last_frame_url`, up to 30 `reference_image_urls`, 10 `reference_video_urls` (`@Video1`, flat `$1.29/s` at 4K), & 10 `reference_audio_urls` (`$0` audio fee). **Cost-optimized async queue:** ~5 min typical, 8–15 min peak/4K (auto 21-min timeout, `$0` on failure). |
| [`kling_4_5_1080p_long_take.json`](./kling_4_5_1080p_long_take.json) | `ModelPopVideoNode` (`kling-4.5-preview`, native `1080P`, 10s continuous take — supports `4–45s`) | **`$1.49`** (`$0.149/s` × 10s · **-24%–39%** vs Official) | Native `1080P` only, integer `4–45s`, mandatory stereo audio, prompt `<= 2,500` chars, optional `https://` `first_frame_url`/`last_frame_url` (no ref video/audio). **Cost-optimized async queue:** ~5 min typical, 8–15 min peak/long takes (auto 21-min timeout, `$0` on failure). |
| [`nano_banana_3_to_minimax_h3_i2v.json`](./nano_banana_3_to_minimax_h3_i2v.json) | `ModelPopImageNode` (`nano-banana-3` 2K) → `SaveImage` + `ModelPopVideoNode` (`MiniMax-H3` 1080P, 6s) | **`$0.313`** (`$0.019` + `$0.294`) | Fast route using native ComfyUI `IMAGE` tensor wiring directly from image node to `first_frame_image` (`seedance-2.5-flash` & `wan3.0-video` also accept wired `IMAGE` tensors). |
| [`magi_2_1080p_stereo_audio.json`](./magi_2_1080p_stereo_audio.json) | `ModelPopVideoNode` (`magi-2`, 1080P native stereo audio, 6s, `16:9`) | **`$0.432`** (`$0.072/s` × 6s · **-28%** vs fal.ai) | Fast multi-tier route, integer `4–30s`. Pass public `https://` URLs in `first_frame_url` / `reference_image_urls` (≤10) / `reference_video_urls` (≤5) / `reference_audio_urls` (≤5). |

## Prompt Templates & Live API Specs

- **Seedance 2.6 vs Kling 4.5 Pricing & Batch-Queue Guide:** https://modelpop.dev/blog/seedance-2-6-vs-kling-4-5-api-pricing-guide-2026
- **Sand AI Magi-2 Prompts & Specs:** https://modelpop.dev/prompts/model/magi-2
- **MiniMax-H3 Prompts & Specs:** https://modelpop.dev/prompts/model/minimax-h3
- **Nano Banana 3 & Pro Prompts:** https://modelpop.dev/prompts/model/nano-banana
- **HappyWan (Wan 4, 2–45s) Prompts:** https://modelpop.dev/prompts/model/happywan
- **30-Day Public `$0` Failure Refund Proof:** https://modelpop.dev/api/public/reliability
