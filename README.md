# tongflow-router-toapis

Official [TongFlow](https://github.com/tong-io/tongflow) plugin for [ToAPIs](https://toapis.com) — one API key in front of GPT-5.x, Claude, Gemini, DeepSeek, Qwen, GLM, Kimi, MiniMax for text; GPT Image 2, Seedream, Gemini Image, Flux, Grok for images; Sora 2, Veo 3.1, Seedance 2, Kling, MiniMax H3, Wan, HappyHorse, Vidu for video — behind an OpenAI-compatible chat route plus unified async image / video routes.

## Capabilities

Implements these ABI slots (runs locally as a Python process, no GPU). Every slot has a per-node **model picker**:

| Area | Slots | Default model | Route |
| --- | --- | --- | --- |
| Text | `gen-text`, `split-text`, `combine-text` | `gpt-5.6-terra` | `POST /v1/chat/completions` (SSE) |
| Vision | `image-describe`, `image-gen-text` | `gpt-5.5` | chat, `image_url` data URI |
| Image | `image-gen` | `gpt-image-2` | `POST /v1/images/generations` → poll `GET /v1/images/generations/{id}` |
| Image | `image-edit`, `image-fusion` | `gpt-image-2` | same route with `image_urls` (inputs uploaded via `POST /v1/uploads/images` first) |
| Video | `text-gen-video`, `image-gen-video` | `sora-2-vvip` | `POST /v1/videos/generations` → poll `GET /v1/videos/generations/{id}` |
| Video | `images-gen-video` | `seedance-2` | same route, `reference_images` + `image_with_roles` |
| Video | `image-image-gen-video` (first + last frame) | `seedance-2` | same route, `image_with_roles` first_frame / last_frame (Veo: `image_urls` + `generation_type: frame`) |
| Video | `refs-gen-video`, `video-image-gen-video-mix` | `seedance-2` | same route, `image_with_roles` + `video_with_roles` (reference audio is not supported — ToAPIs has no audio upload) |
| Video | `video-edit` | `happyhorse-1.1` | same route, `action: video-edit` + uploaded source clip |

### Live model list

The dropdown shows a curated shortlist (`TONGFLOW_SLOT_MODELS`, first entry = default) **plus** whatever your key can currently use according to `GET /v1/models?type=all`. That list needs the bearer token, so `TONGFLOW_MODEL_CATALOG` sets `authEnv: "TOAPIS_API_KEY"` and the TongFlow app fetches it server-side (`/api/plugins/model-catalog`, 10-min cache, refreshed on open) with the key from Settings; the browser never sees the key. Records are filtered per slot on `supported_endpoint_types`: `openai` (minus image / video models) → text and vision slots, `image-generation` → image slots, `openai-video` minus `image-generation` → video slots (ToAPIs tags image models with `openai-video` too). The plugin accepts any id from that list at run time, so a dropdown pick always works. No TTS / transcription / video-understanding slots — ToAPIs does not offer those routes.

Known gateway quirks (as of 2026-08): chat is always requested with `stream: true` and the SSE is aggregated, because the non-streaming path for GPT-5.x intermittently returns an empty stream (the plugin also retries an empty answer twice); Claude models do **not** receive image parts through ToAPIs, so they are kept out of the vision shortlist; a submit that times out at the edge (HTTP 524) is recovered by polling the `client_business_id` the plugin attaches to every task.

Image size is mapped to the closest supported ratio (`size`, e.g. `16:9`) and, for the `gpt-image-*` family, a `resolution` tier (`1k` ≤ 1536 px, `2k` ≤ 2688 px, else `4k`). Video requests pass `duration` (rounded seconds, default `5`) and `aspect_ratio` (closest of `16:9`, `9:16`, `1:1`, `4:3`, `3:4`, `21:9`); each model accepts a different set (Sora 2: 4/8/12 s, 16:9 or 9:16; Veo 3.1: 4/6/8 s; Seedance 2: 4–15 s …) and ToAPIs returns a clear 4xx for unsupported values. Generation routes take URLs only, so input images / videos are uploaded to ToAPIs (`/v1/uploads/*`, 10 MB image / 50 MB video limits) before the task is submitted; result URLs expire after 24 h, so the plugin downloads them immediately.

## Credentials

Add in TongFlow **Settings** (gear icon, top-right):

| Key | Required | Notes |
| --- | --- | --- |
| `TOAPIS_API_KEY` | ✅ | Create one in the [ToAPIs console](https://toapis.com/console/token). |
| `TOAPIS_BASE_URL` | optional | Override the default `https://toapis.com/v1`. |
| `TOAPIS_POLL_TIMEOUT_S` | optional | Max seconds to wait for an async image / video task (default `900`). |

Values are stored locally and take effect without a restart.

## Smoke test

```bash
cd plugins/tongflow-router-toapis
echo '{"nodeSlot":"gen-text","model":"gpt-5.6-terra","prompt":{"text":"Say hi in five words."}}' \
  | TOAPIS_API_KEY=sk-... PYTHONPATH=../../sdk python entry.py
```

Plugin logs go to stderr; stdout is the single ABI JSON response.
