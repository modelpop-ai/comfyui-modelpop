# ModelPop AI (ModelPopAI) — Official ComfyUI Custom Nodes (`comfyui-modelpop`)

> **Official Website:** [ModelPop AI (ModelPopAI)](https://modelpop.dev/) · **Officially Registered in ComfyUI Manager** (`ModelPop AI Multimodal API Nodes` · `id: comfyui-modelpop`): Open **ComfyUI Manager → Install Custom Nodes**, search **`ModelPop`**, and click **Install**!

Run **every live ModelPop AI Video & Image model** — including **`midjourney-imagine-v9`** (sync 4 pre-split zero-watermark PNGs/call, `$0.049/img × 4 = $0.196` 1K incl. `--thinking` / `$0.075/img × 4 = $0.300` 2K `--hd`), **`muse-video-2`** (Meta Muse Video 2.0 `$0.032/s`, `-60%` vs Meta official, 20 imgs/5 videos/5 audios `$0` extra, 2-tier redundancy), **`seedance-2.6`** (native 4K + full Omni-Reference), **`kling-4.5-preview`** (4–45s 1080P continuous takes), **`magi-2`**, **`nano-banana-3`** (native 4K), **`MiniMax-H3`**, **`happywan`**, **`gpt-image-2.6`**, and **`midjourney-imagine-v8.2`** — inside **ComfyUI** behind **one pay-as-you-go API key** (`$5` minimum prepaid USD via Waffo Pancake MoR — Visa, Mastercard, AMEX, Apple Pay, Google Pay, Alipay, WeChat Pay & 18 global/local wallets · `$0/month` subscription, `0%` top-up fee, **automatic `$0` refunds on failed jobs**, native **`Idempotency-Key`** 24h retry protection; consumed API credits are non-refundable while remaining unused prepaid balance is refundable within 14 calendar days).

- **Live Dynamic Catalog:** Nodes automatically fetch newly launched models from `https://modelpop.dev/api/pricing` and include a **`custom_model_id`** override input — so Day-1 launches work immediately without waiting for a plugin update.
- **Native ComfyUI `IMAGE` Wiring & Public HTTPS Media Guidance:**
  - **Image Editing (`ModelPop Image & Edit`):** Connect `LoadImage` or any ComfyUI `IMAGE` node directly to `reference_image` — uploaded natively as binary PNG multipart to `POST /v1/images/edits` (no base64 bloat).
  - **Video & Omni-Reference (`ModelPop Video`):** Pass **public `https://` URLs** in `first_frame_url`, `last_frame_url`, `reference_image_urls`, `reference_video_urls` (`@Video1`), and `reference_audio_urls` — **required** for `muse-video-2`, `seedance-2.6`, `seedance-2.6-flash`, `kling-4.5-preview`, `magi-2`, and `happywan`. Wired ComfyUI `IMAGE` tensors work on `seedance-2.5`, `MiniMax-H3`, `wan3.0-video`, and `grok-imagine-video-1.5`.
- **Transparent Async Production Queue & Auto 21-Minute Timeout (`v1.0.4`):** `muse-video-2`, `seedance-2.6`, `seedance-2.6-flash`, and `kling-4.5-preview` run on a **cost-optimized async production render queue** (**~2–6 min for Muse Video 2.0; ~5 min typical, 8–15 min peak / 4K / 15–45s takes for Seedance 2.6 & Kling 4.5**) in exchange for **24%–60% savings** below official rates. `ModelPopVideoNode` automatically uses a **21-minute (`1260s`) timeout**, **12s poll interval**, **`Idempotency-Key`** submission header, and transient `429/5xx`/network retry protection so long renders never fail on brief hiccups. For fast real-time drafts, switch the dropdown to `happywan` (`$0.028/s`), `MiniMax-H3` (`$0.037/s`), or `magi-2` (`$0.072/s`).
- **SSRF & Path-Traversal Hardening:** API traffic and media downloads are locked strictly to `https://modelpop.dev` (`*.modelpop.dev`) via `MODELPOP_BASE_URL`, validating every redirect hop, stripping `Authorization` across subdomains, never fetching arbitrary remote URLs from the ComfyUI server, and locking MP4 downloads strictly inside ComfyUI's output directory.
- **Live Pricing & 30-Day `$0` Failure Refund Proof:** [modelpop.dev/pricing](https://modelpop.dev/pricing) · [modelpop.dev/api/public/reliability](https://modelpop.dev/api/public/reliability)

---

## Installation

### Option 1: 1-Click via Official ComfyUI Manager (Recommended)
1. Open **ComfyUI** → click **Manager** → **Install Custom Nodes**.
2. Search for **`ModelPop`** (or **`comfyui-modelpop`**) and install **`ModelPop AI Multimodal API Nodes`**.
3. Restart ComfyUI and set `MODELPOP_API_KEY="sk-your-key"` (or paste it into the optional `api_key` input on any node). Create a key at [ModelPop AI (ModelPopAI)](https://modelpop.dev/).

### Option 2: Manual `git clone`
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/modelpop-ai/comfyui-modelpop.git
cd comfyui-modelpop
pip install -r requirements.txt
```

Search the node menu for **`ModelPop`** (`ModelPop AI/Video`, `ModelPop AI/Image`, `ModelPop AI/Utility`).

---

## Included ComfyUI Nodes (4 Dynamic Nodes)

| Node | Capabilities | Highlights (Live ModelPop USD Pricing) |
| :--- | :--- | :--- |
| **ModelPop Video (Unified)** | Dynamically lists all live video models + `custom_model_id`, `IMAGE` wires + `https://` `first_frame_url` / `last_frame_url` / `reference_image_urls` (up to 20 on Muse 2 / 30 on S2.6 / 50 images or 70 total assets on HappyWan) / `reference_video_urls` / `reference_audio_urls`, auto `1260s` timeout for async queues + `Idempotency-Key` | **`muse-video-2`** **`720P $0.032/s`** (`-60%` vs Meta / `-20%` vs fal, 20 img / 5 vid / 5 aud `$0` extra, `4–30s`) · **`seedance-2.6`** `720p $0.189/s` · `1080p $0.429/s` · **`4K $0.719/s`** (`-25%–31%`; flat ref-video `$0.319/$0.699/$1.29/s`, `4–30s`) · **`seedance-2.6-flash`** `$0.119/$0.269/s` (`-26%–33%`) · **`kling-4.5-preview`** **`1080P $0.149/s`** (`4–45s`, `-24%–39%`) · `magi-2` `$0.072/s` (`1080P`, 10 img / 5 vid / 5 aud) · `MiniMax-H3` `$0.037–$0.061/s` (9 free ref imgs) · `happywan` `$0.028–$0.112/s` (`4–45s`) · `grok-imagine-video-1.5` `$0.029–$0.049/s` · `seedance-2.5-cn` `~$0.62/s` native 4K |
| **ModelPop Image & Edit** | Dynamically lists all live image models + `custom_model_id`, text-to-image + wired ComfyUI `IMAGE` binary multipart & URL editing (`1K`/`1.5K`/`2K`/`4K`, exact Seedream `WxH` sizing & `n=1` guard) | `gpt-image-2.6-flare` `$0.011` (1K/2K) · `$0.015` (4K) · `sunburst` `$0.012` · **`nano-banana-3`** **`$0.019`** (1K/2K) · **`$0.024`** (native 4K, `-79%` vs Google) · `nano-banana-2.1` `$0.018` · `nano-banana-pro` `$0.024–$0.0295` · `Seedream5.5` `$0.017` (≤1.5K) / `$0.029` (2K; 1K–2K only) |
| **ModelPop Midjourney REST** | Sync V9 (#1 default: 4 pre-split PNGs/call, `--thinking`/`--q 2` `$0`, `--hd` native 2K, up to 4 ref imgs), V8.2 (4 images, `--hd` native 2K), V7 (1K, pre-flight guards unsupported `--hd`/`--cref`/`--stop` at `$0`), and async 4-image grid (`POST /generations` + auto-poll) — zero Discord bots | Sync `midjourney-imagine-v9` **`$0.049/img × 4 = $0.196/call`** (1K) / **`$0.075/img × 4 = $0.300/call`** (`--hd` 2K) · Async `midjourney-imagine` `$0.045/grid` · Sync `midjourney-imagine-v8.2` `$0.18/call` (1K) / `$0.224/call` (`--hd` 2K) |
| **ModelPop Live Catalog** | Zero-auth live `GET /api/pricing` lookup (`all` / `video` / `image` / `midjourney` / `text`) | Discover new model IDs & live pricing expressions directly on canvas |

---

## Ready-to-Drag ComfyUI Workflows

Drag any JSON from [`workflows/`](./workflows/README.md) straight onto your ComfyUI canvas:

- **[`workflows/seedance_2_6_4k_omni_ref.json`](./workflows/seedance_2_6_4k_omni_ref.json)** — **`seedance-2.6`** native 4K (`$0.719/s` = **`$3.595`/5s**, `-29%` vs BytePlus; optional `https://` `reference_video_urls` / `reference_audio_urls`; 5–15m async queue, auto 21-min timeout).
- **[`workflows/kling_4_5_1080p_long_take.json`](./workflows/kling_4_5_1080p_long_take.json)** — **`kling-4.5-preview`** native 1080P continuous take (`4–45s`, `$0.149/s` = **`$1.49`/10s**, `-24%–39%` vs official; 5–15m async queue, auto 21-min timeout).
- **[`workflows/nano_banana_3_to_minimax_h3_i2v.json`](./workflows/nano_banana_3_to_minimax_h3_i2v.json)** — Wired `Nano Banana 3` (2K `$0.019`) → `SaveImage` + `MiniMax-H3` (1080P 6s `$0.294`) = **`$0.313` total** using native ComfyUI `IMAGE` tensor wiring.
- **[`workflows/magi_2_1080p_stereo_audio.json`](./workflows/magi_2_1080p_stereo_audio.json)** — One-node Sand AI `magi-2` (`1080P` native stereo audio, 6s = **`$0.432`** at `$0.072/s`, `4–30s` integer; up to 10 images / 5 videos / 5 audios via `https://`).

---

## Audited Pricing, SDKs & Engineering Guides

- [Seedance 2.6 vs Kling 4.5 Preview API Pricing & Batch-Queue Guide (2026)](https://modelpop.dev/blog/seedance-2-6-vs-kling-4-5-api-pricing-guide-2026)
- [Standalone Zero-Dependency SDKs (MIT)](https://github.com/modelpop-ai): [`seedance-2-6-api`](https://github.com/modelpop-ai/seedance-2-6-api) · [`kling-4-5-api`](https://github.com/modelpop-ai/kling-4-5-api) · [`magi-2-api`](https://github.com/modelpop-ai/magi-2-api) · [`happywan-api`](https://github.com/modelpop-ai/happywan-api) · [`nano-banana-3-api`](https://github.com/modelpop-ai/nano-banana-3-api) · [`midjourney-rest-api`](https://github.com/modelpop-ai/midjourney-rest-api)
- [Cheapest AI Video Generation API (2026)](https://modelpop.dev/blog/cheapest-ai-video-generation-api-2026) · [Nano Banana 3 API Pricing Guide](https://modelpop.dev/blog/nano-banana-3-api-pricing-comparison-guide-2026) · [MiniMax-H3 Guide](https://modelpop.dev/blog/how-to-use-minimax-h3-api) · [Midjourney V8.2 REST Guide](https://modelpop.dev/blog/midjourney-v8-2-vs-v7-rest-api-without-discord-2026)
- [Daily Open-Source Multimodal API Pricing Tracker (GitHub & Hugging Face)](https://github.com/modelpop-ai/benchmarks)
- [Official Agent Skills (`npx skills add modelpop-ai/skills`, `v1.2.3` · skills-hub.ai Grade A 100/100)](https://github.com/modelpop-ai/skills) · [Web AI Studio](https://modelpop.dev/studio) · [Remote HTTP MCP (`https://modelpop.dev/mcp`, `v1.1.12`)](https://github.com/modelpop-ai/modelpop-mcp-server) · [Official n8n Node (`n8n-nodes-modelpop@1.0.7`)](https://github.com/modelpop-ai/n8n-nodes-modelpop)
- [110 Verified Prompts & 13 Model API Spec Hubs (`Accept: text/markdown`)](https://modelpop.dev/prompts): [Seedance 2.6](https://modelpop.dev/prompts/model/seedance-2.6) · [Kling 4.5](https://modelpop.dev/prompts/model/kling-4.5) · [Magi-2](https://modelpop.dev/prompts/model/magi-2) · [HappyWan](https://modelpop.dev/prompts/model/happywan) · [Nano Banana 3/Pro](https://modelpop.dev/prompts/model/nano-banana) · [Seedance 2.5](https://modelpop.dev/prompts/model/seedance-2.5) · [MiniMax-H3](https://modelpop.dev/prompts/model/minimax-h3) · [GPT Image 2.6](https://modelpop.dev/prompts/model/gpt-image-2.6) · [Seedream 5.5](https://modelpop.dev/prompts/model/seedream-5.5) · [Midjourney REST](https://modelpop.dev/prompts/model/midjourney)

## License

MIT
