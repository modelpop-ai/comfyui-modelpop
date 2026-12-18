# ModelPop AI — Official ComfyUI Custom Nodes (`comfyui-modelpop`)

Run **every live ModelPop AI Video & Image model** inside **ComfyUI** behind **one pay-as-you-go API key** (`$5` minimum prepaid USD via Card, Apple Pay, Google Pay, or Alipay · `$0/month` subscription, `0%` top-up fee, **no charge for failed generations**, and native **`Idempotency-Key`** 24h retry protection on media POSTs).

- **Live Dynamic Catalog:** Nodes automatically fetch newly added models from `https://modelpop.dev/api/pricing` and include a **`custom_model_id`** override input — so Day-1 launches (such as future Seedance / Wan / MiniMax releases) work immediately without waiting for a plugin update.
- **Native ComfyUI `IMAGE` Wiring & Public URL Guidance:**
  - **Image Editing (`ModelPop Image & Edit`):** Connect `LoadImage` or any ComfyUI `IMAGE` node directly to `reference_image` — uploaded natively as binary PNG multipart to `POST /v1/images/edits` (no base64 bloat).
  - **Image-to-Video (`ModelPop Video`):** Passing **public `https://` URLs** in `first_frame_url` / `last_frame_url` / `reference_image_urls` is recommended so requests hit the fastest primary routes across every video model (**required** for `happywan`). Wired ComfyUI `IMAGE` tensors work for routes supporting inline base64 data URIs.
- **Unified `/v1/videos` + `/content` Downloads & SSRF/Path Hardening:** API traffic and media downloads are restricted strictly to `https://modelpop.dev` (`*.modelpop.dev`) via the operator's environment (`MODELPOP_BASE_URL`), validating every redirect hop and never fetching arbitrary user URLs from the ComfyUI server; downloaded video paths are sanitized and locked inside ComfyUI's output directory.
- **Live Pricing & 30-Day `$0` Failure Refund Proof:** [modelpop.dev/pricing](https://modelpop.dev/pricing) · [modelpop.dev/api/public/reliability](https://modelpop.dev/api/public/reliability)

---

## Included ComfyUI Nodes (4 Dynamic Nodes)

| Node | Capabilities | Highlights (Live ModelPop USD Pricing) |
| :--- | :--- | :--- |
| **ModelPop Video (Unified)** | Dynamically lists all live video models + `custom_model_id`, `IMAGE` wires (`first_frame` / `last_frame` / `reference_images`), `duration` `-1..45s` (`-1` smart auto on HappyWan / Wan 3.0 / Seedance), unified `POST /v1/videos` + `/content` fallback | `magi-2` `$0.072/s` (`1080P` native audio, `4–30s`) · `MiniMax-H3` `$0.037–$0.061/s` (`4–30s`, up to 9 free ref imgs) · `seedance-2.5-flash` `~$0.119/s` · `seedance-2.5-cn` `~$0.156/s` & **`~$0.62/s` native 4K** · `grok-imagine-video-1.5` `$0.029–$0.049/s` (`480p/720p` refs) · `wan3.0-video` `$0.058/s` · `happywan` `$0.028–$0.112/s` (`2–45s` or `-1` auto) |
| **ModelPop Image & Edit** | Dynamically lists all live image models + `custom_model_id`, text-to-image + wired ComfyUI `IMAGE` & URL editing (`1K`/`1.5K`/`2K`/`4K`, exact Seedream `WxH` sizing & `n=1` guard) | `gpt-image-2.6-flare` `$0.011` (1K/2K) · `$0.015` (4K) · `sunburst` `$0.012` · `nano-banana-2.1` `$0.018` · `nano-banana-pro` `$0.024–$0.0295` · `nano-banana-3` `$0.019/$0.024` · `Seedream5.5` `$0.017` (≤1.5K) / `$0.029` (2K; 1K–2K only) |
| **ModelPop Midjourney REST** | Sync V8.2 (`--hd` native 2K), V7 (1K, pre-flight guards unsupported `--hd`/`--cref`/`--stop` at `$0`), and async 4-image grid (`POST /generations` + auto-poll) — zero Discord bots | Async `midjourney-imagine` `$0.045/grid` · Sync `midjourney-imagine-v8.2` `$0.18/call` (1K) / `$0.224/call` (`--hd` 2K) |
| **ModelPop Live Catalog** | Zero-auth live `GET /api/pricing` lookup (`all` / `video` / `image` / `midjourney` / `text`) | Discover new model IDs & live pricing expressions directly on canvas |

---

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/modelpop-ai/comfyui-modelpop.git
cd comfyui-modelpop
pip install -r requirements.txt
```

Restart ComfyUI and search for **`ModelPop`** (`ModelPop AI/Video`, `ModelPop AI/Image`, `ModelPop AI/Utility`).
Set `MODELPOP_API_KEY="sk-your-key"` in your environment (or paste it into the optional `api_key` input on any node). Create a key at [https://modelpop.dev](https://modelpop.dev).

---

## Ready-to-Drag ComfyUI Workflows

Drag either JSON from [`workflows/`](./workflows/README.md) straight onto your ComfyUI canvas:

- **[`workflows/nano_banana_3_to_minimax_h3_i2v.json`](./workflows/nano_banana_3_to_minimax_h3_i2v.json)** — Wired `Nano Banana 3` (2K `$0.019`) → `SaveImage` + `MiniMax-H3` (1080P 6s `$0.294`) = **`$0.313` total** using native ComfyUI `IMAGE` tensor wiring.
- **[`workflows/magi_2_1080p_stereo_audio.json`](./workflows/magi_2_1080p_stereo_audio.json)** — One-node Sand AI `magi-2` (`1080P` native stereo audio, 6s = **`$0.432`** at `$0.072/s`, `4–30s` integer; optional public `https://` `first_frame_url` / `reference_image_urls`).

---

## Audited Pricing & Engineering Guides

- [Cheapest AI Video Generation API (2026) — Seedance 2.5, MiniMax-H3, Wan 3.0 & Grok 1.5](https://modelpop.dev/blog/cheapest-ai-video-generation-api-2026)
- [MiniMax-H3 & H3-Max Video API Guide ($0.037–$0.061/s, 9 Free Reference Images)](https://modelpop.dev/blog/how-to-use-minimax-h3-api)
- [GPT Image 2.6 API Guide (Flare $0.011 & Sunburst $0.012)](https://modelpop.dev/blog/how-to-use-gpt-image-2-6-api)
- [Midjourney V8.2 vs V7 REST API Without Discord (2026)](https://modelpop.dev/blog/midjourney-v8-2-vs-v7-rest-api-without-discord-2026)
- [Daily Open-Source Multimodal API Pricing Tracker (GitHub & Hugging Face)](https://github.com/modelpop-ai/benchmarks)
- [Official Agent Skills for Claude Code, Cursor & Codex (`npx skills add modelpop-ai/skills`)](https://github.com/modelpop-ai/skills)
- [Official Hosted Remote HTTP MCP (`https://modelpop.dev/mcp`) & Local MCP Server](https://github.com/modelpop-ai/modelpop-mcp-server)
- [Official n8n Community Node (`n8n-nodes-modelpop`)](https://github.com/modelpop-ai/n8n-nodes-modelpop)
- [103 Verified Prompts & Model API Spec Hubs (`Accept: text/markdown`)](https://modelpop.dev/prompts): [Magi-2](https://modelpop.dev/prompts/model/magi-2) · [HappyWan](https://modelpop.dev/prompts/model/happywan) · [Nano Banana 3/Pro](https://modelpop.dev/prompts/model/nano-banana) · [Seedance 2.5](https://modelpop.dev/prompts/model/seedance-2.5) · [MiniMax-H3](https://modelpop.dev/prompts/model/minimax-h3) · [GPT Image 2.6](https://modelpop.dev/prompts/model/gpt-image-2.6) · [Seedream 5.5](https://modelpop.dev/prompts/model/seedream-5.5) · [Midjourney REST](https://modelpop.dev/prompts/model/midjourney)

## License

MIT
