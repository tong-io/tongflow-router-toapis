"""TongFlow plugin for ToAPIs (https://toapis.com) — one key in front of GPT,
Claude, Gemini, DeepSeek, Qwen, GPT Image 2, Seedream, Flux, Sora 2, Veo 3.1,
Kling, Seedance, MiniMax, HappyHorse and more. Routes used:

- ``POST /v1/chat/completions``            text and vision (OpenAI-compatible)
- ``POST /v1/images/generations``          text / reference image(s) → image (async task)
- ``GET  /v1/images/generations/{id}``     poll an image task
- ``POST /v1/videos/generations``          text / image(s) / video → video (async task)
- ``GET  /v1/videos/generations/{id}``     poll a video task
- ``POST /v1/uploads/images|videos``       host local assets (generation routes take URLs only)

Model choice is per node: ``TONGFLOW_SLOT_MODELS`` is the curated shortlist
(first entry = default) and ``TONGFLOW_MODEL_CATALOG`` lets the canvas extend
each dropdown live from the key's own model list (``GET /v1/models?type=all``,
proxied by the app because it needs the bearer token). At run time any id that
list knows is accepted as well.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import sys
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from tongflow.node_slots import NodeSlots
from tongflow.progress import progress
from tongflow.protocol import Asset, asset
from tongflow.slots import current_params, node_slot


def _adv(name: str, default):
    """Advanced-section override (``TONGFLOW_SLOT_PARAMS``) or the plugin default."""
    v = current_params().get(name)
    if v is None:
        return default
    if isinstance(default, bool):
        return bool(v)
    if isinstance(default, int):
        return int(v)
    if isinstance(default, float):
        return float(v)
    return v

# Per-run knobs offered under the node's collapsed "Advanced" section.
# Pure literal (the platform scanner reads it by AST, never imports this
# module). Values reach the handlers via current_params(); an untouched
# control is absent there and falls back to the plugin default.
TONGFLOW_SLOT_PARAMS = {
    "gen-text": {
        "temperature": {"type": "number", "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.1, "label": "Temperature"},
        "reasoning_effort": {"type": "select", "options": ["default", "minimal", "low", "medium", "high"], "default": "default", "label": "Reasoning effort", "description": "Reasoning models only; default = the model's own."},
    },
    "split-text": {
        "temperature": {"type": "number", "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.1, "label": "Temperature"},
        "reasoning_effort": {"type": "select", "options": ["default", "minimal", "low", "medium", "high"], "default": "default", "label": "Reasoning effort", "description": "Reasoning models only; default = the model's own."},
    },
    "combine-text": {
        "temperature": {"type": "number", "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.1, "label": "Temperature"},
        "reasoning_effort": {"type": "select", "options": ["default", "minimal", "low", "medium", "high"], "default": "default", "label": "Reasoning effort", "description": "Reasoning models only; default = the model's own."},
    },
    "image-describe": {
        "temperature": {"type": "number", "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.1, "label": "Temperature"},
        "reasoning_effort": {"type": "select", "options": ["default", "minimal", "low", "medium", "high"], "default": "default", "label": "Reasoning effort", "description": "Reasoning models only; default = the model's own."},
    },
    "image-gen-text": {
        "temperature": {"type": "number", "default": 1.0, "min": 0.0, "max": 2.0, "step": 0.1, "label": "Temperature"},
        "reasoning_effort": {"type": "select", "options": ["default", "minimal", "low", "medium", "high"], "default": "default", "label": "Reasoning effort", "description": "Reasoning models only; default = the model's own."},
    },
}
from tongflow.models.combine_text import CombineTextInput, CombineTextOutput
from tongflow.models.gen_text import GenTextInput, GenTextOutput
from tongflow.models.image_describe import ImageDescribeInput, ImageDescribeOutput
from tongflow.models.image_edit import ImageEditInput, ImageEditOutput
from tongflow.models.image_fusion import ImageFusionInput, ImageFusionOutput
from tongflow.models.image_gen import ImageGenInput, ImageGenOutput
from tongflow.models.image_gen_text import ImageGenTextInput, ImageGenTextOutput
from tongflow.models.image_gen_video import ImageGenVideoInput, ImageGenVideoOutput
from tongflow.models.image_image_gen_video import ImageImageGenVideoInput, ImageImageGenVideoOutput
from tongflow.models.images_gen_video import ImagesGenVideoInput, ImagesGenVideoOutput
from tongflow.models.refs_gen_video import RefsGenVideoInput, RefsGenVideoOutput
from tongflow.models.split_text import SplitTextInput, SplitTextOutput
from tongflow.models.text_gen_video import TextGenVideoInput, TextGenVideoOutput
from tongflow.models.video_edit import VideoEditInput, VideoEditOutput
from tongflow.models.video_image_gen_video_mix import (
    VideoImageGenVideoMixInput,
    VideoImageGenVideoMixOutput,
)

# ── Per-node model picker ───────────────────────────────────────────────────
# Pure dict literal read by the platform scanner via AST (no variable
# references — the text list is repeated verbatim on purpose). First entry per
# slot = default. This is only the curated shortlist; TONGFLOW_MODEL_CATALOG
# below extends each dropdown from the key's live model list, and
# _active_model() accepts any id that list exposes.
TONGFLOW_SLOT_MODELS = {
    "gen-text": ["gpt-5.6-terra", "gpt-5.6-sol", "claude-sonnet-4-6", "claude-sonnet-5", "gemini-3.1-pro-preview-official", "gemini-3-flash-official", "deepseek-v3.2", "qwen3.5-plus", "glm-5", "kimi-k2.5", "MiniMax-M2.5"],
    "split-text": ["gpt-5.6-terra", "gpt-5.6-sol", "claude-sonnet-4-6", "claude-sonnet-5", "gemini-3.1-pro-preview-official", "gemini-3-flash-official", "deepseek-v3.2", "qwen3.5-plus", "glm-5", "kimi-k2.5", "MiniMax-M2.5"],
    "combine-text": ["gpt-5.6-terra", "gpt-5.6-sol", "claude-sonnet-4-6", "claude-sonnet-5", "gemini-3.1-pro-preview-official", "gemini-3-flash-official", "deepseek-v3.2", "qwen3.5-plus", "glm-5", "kimi-k2.5", "MiniMax-M2.5"],
    "image-describe": ["gpt-5.5", "gemini-3-flash-official", "gemini-3.1-pro-preview-official", "gpt-5.6-terra", "gpt-5.4"],
    "image-gen-text": ["gpt-5.5", "gemini-3-flash-official", "gemini-3.1-pro-preview-official", "gpt-5.6-terra", "gpt-5.4"],
    "image-gen": ["gpt-image-2", "gpt-image-2-vip", "doubao-seedream-5-0", "doubao-seedream-5-0-pro", "gemini-3-pro-image-preview", "flux-2-pro", "flux-2-flex", "grok-imagine-1.0"],
    "image-edit": ["gpt-image-2", "gpt-image-2-vip", "doubao-seedream-5-0", "gemini-3-pro-image-preview", "flux-kontext-pro", "flux-kontext-max", "grok-imagine-1.0-edit"],
    "image-fusion": ["gpt-image-2", "gpt-image-2-vip", "doubao-seedream-5-0", "gemini-3-pro-image-preview"],
    "text-gen-video": ["sora-2-vvip", "veo3.1-fast", "veo3.1-quality", "seedance-2", "seedance-2-fast", "kling-v3", "kling-3.0-turbo", "MiniMax-H3", "wan2.6", "happyhorse-1.1", "viduq3"],
    "image-gen-video": ["sora-2-vvip", "veo3.1-fast", "veo3.1-quality", "seedance-2", "seedance-2-fast", "kling-v3", "kling-3.0-turbo", "MiniMax-H3", "wan2.6", "happyhorse-1.1", "viduq3", "grok-video-1.5"],
    "images-gen-video": ["seedance-2", "seedance-2-fast", "MiniMax-H3", "kling-v3", "happyhorse-1.1", "viduq3"],
    "image-image-gen-video": ["seedance-2", "seedance-2-fast", "MiniMax-H3", "kling-v3", "veo3.1-fast", "veo3.1-quality", "viduq3"],
    "refs-gen-video": ["seedance-2", "seedance-2-fast", "MiniMax-H3", "kling-v3-omni"],
    "video-image-gen-video-mix": ["seedance-2", "seedance-2-fast", "MiniMax-H3", "kling-v3-omni"],
    "video-edit": ["happyhorse-1.1"],
}

# Live catalog for the canvas dropdowns. ToAPIs' model list is per-key and
# needs the bearer token, so `authEnv` makes the app proxy the fetch
# server-side (GET /api/plugins/model-catalog) instead of the browser calling
# ToAPIs directly. A record matches a slot when every token is a substring of
# the named field (arrays are JSON-serialized first; a "!" token must be
# absent). `supported_endpoint_types` values: "openai" (chat), "anthropic",
# "gemini", "image-generation", "openai-video" — the last is also set on image
# models, hence the negation for video slots.
TONGFLOW_MODEL_CATALOG = {
    "url": "https://toapis.com/v1/models?type=all",
    "authEnv": "TOAPIS_API_KEY",
    "items": "data",
    "id": "id",
    "slots": {
        "gen-text": {"supported_endpoint_types": ["openai", "!image-generation", "!openai-video"]},
        "split-text": {"supported_endpoint_types": ["openai", "!image-generation", "!openai-video"]},
        "combine-text": {"supported_endpoint_types": ["openai", "!image-generation", "!openai-video"]},
        "image-describe": {"supported_endpoint_types": ["openai", "!image-generation", "!openai-video"]},
        "image-gen-text": {"supported_endpoint_types": ["openai", "!image-generation", "!openai-video"]},
        "image-gen": {"supported_endpoint_types": "image-generation"},
        "image-edit": {"supported_endpoint_types": "image-generation"},
        "image-fusion": {"supported_endpoint_types": "image-generation"},
        "text-gen-video": {"supported_endpoint_types": ["openai-video", "!image-generation"]},
        "image-gen-video": {"supported_endpoint_types": ["openai-video", "!image-generation"]},
        "images-gen-video": {"supported_endpoint_types": ["openai-video", "!image-generation"]},
        "image-image-gen-video": {"supported_endpoint_types": ["openai-video", "!image-generation"]},
        "refs-gen-video": {"supported_endpoint_types": ["openai-video", "!image-generation"]},
        "video-image-gen-video-mix": {"supported_endpoint_types": ["openai-video", "!image-generation"]},
    },
}

# Plugin logs go to stderr — stdout is reserved for the ABI JSON response.
logging.basicConfig(
    level=os.environ.get("TONGFLOW_PLUGIN_LOG_LEVEL", "INFO").upper(),
    stream=sys.stderr,
    format="[toapis] %(levelname)s %(message)s",
)
log = logging.getLogger("tongflow.plugins.toapis")

DEFAULT_BASE_URL = "https://toapis.com/v1"
DEFAULT_POLL_TIMEOUT_S = 900.0
# ToAPIs asks for ≥5–10 s between polls and honours Retry-After on 429.
POLL_INITIAL_DELAY_S = 5.0
POLL_INTERVAL_S = 8.0
DEFAULT_IMAGE_RATIO = "1:1"
DEFAULT_VIDEO_RATIO = "16:9"
DEFAULT_VIDEO_SECONDS = 5
# Aspect ratios the image route accepts (gpt-image-2's list — the widest one).
IMAGE_RATIOS = ["1:1", "3:2", "2:3", "4:3", "3:4", "5:4", "4:5", "16:9", "9:16", "2:1", "1:2", "21:9", "9:21"]
VIDEO_RATIOS = ["16:9", "9:16", "1:1", "4:3", "3:4", "21:9"]
# Longest edge → gpt-image resolution tier (1k / 2k / 4k).
GPT_IMAGE_TIERS = [(1536, "1k"), (2688, "2k")]

# Model chosen on the node; set by main() from the request envelope. Empty →
# each slot's default (first entry in TONGFLOW_SLOT_MODELS).
_REQUEST_MODEL: str = ""


def _env(name: str) -> str:
    return (os.environ.get(name) or "").strip()


def _require_api_key() -> str:
    api_key = _env("TOAPIS_API_KEY")
    if not api_key:
        raise RuntimeError(
            "TOAPIS_API_KEY is not set. Create one at https://toapis.com/console/token "
            "and add it in TongFlow Settings."
        )
    return api_key


def _base_url() -> str:
    return (_env("TOAPIS_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")


def _poll_timeout() -> float:
    raw = _env("TOAPIS_POLL_TIMEOUT_S")
    try:
        return float(raw) if raw else DEFAULT_POLL_TIMEOUT_S
    except ValueError:
        return DEFAULT_POLL_TIMEOUT_S


# ── HTTP helpers ───────────────────────────────────────────────────────────


def _headers(content_type: Optional[str] = None) -> Dict[str, str]:
    headers = {"Authorization": f"Bearer {_require_api_key()}"}
    if content_type:
        headers["Content-Type"] = content_type
    return headers


class _HttpStatus(RuntimeError):
    def __init__(self, code: int, body: str, retry_after: Optional[float]):
        super().__init__(f"HTTP {code} from ToAPIs: {body[:500]}")
        self.code = code
        self.retry_after = retry_after


def _http(
    method: str,
    url: str,
    *,
    body: bytes | None = None,
    content_type: Optional[str] = None,
    timeout: float = 300,
) -> Tuple[bytes, str]:
    """Raw request; returns (body, content-type). HTTP errors surface the body."""
    log.info("%s %s", method, url)
    req = Request(url, data=body, headers=_headers(content_type), method=method)
    try:
        resp = urlopen(req, timeout=timeout)  # noqa: S310
    except HTTPError as e:
        err_body = ""
        try:
            err_body = e.read().decode("utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass
        log.error("HTTP %s on %s\nresponse body: %s", e.code, url, err_body[:2000])
        retry_after: Optional[float] = None
        try:
            raw_ra = e.headers.get("Retry-After") if e.headers else None
            retry_after = float(raw_ra) if raw_ra else None
        except ValueError:
            retry_after = None
        raise _HttpStatus(e.code, err_body or str(e.reason), retry_after) from e
    except URLError as e:
        raise RuntimeError(f"Network error contacting ToAPIs: {e.reason}") from e
    except TimeoutError as e:
        raise RuntimeError(f"ToAPIs request timed out after {timeout:.0f}s") from e
    return resp.read(), resp.headers.get_content_type() or ""


def _parse_json(raw: bytes) -> Dict[str, Any]:
    text = raw.decode("utf-8", errors="replace")
    obj = json.loads(text) if text.strip() else {}
    if not isinstance(obj, dict):
        raise RuntimeError(f"Unexpected non-object response: {text[:200]}")
    return obj


def _json_request(
    method: str, url: str, body: Dict[str, Any] | None = None, timeout: float = 300
) -> Dict[str, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    raw, _ = _http(method, url, body=data, content_type="application/json" if data else None, timeout=timeout)
    return _parse_json(raw)


def _multipart(
    fields: Dict[str, str], files: List[Tuple[str, str, str, bytes]]
) -> Tuple[bytes, str]:
    boundary = "----tongflow" + os.urandom(16).hex()
    line = boundary.encode()
    parts: List[bytes] = []
    for name, value in fields.items():
        parts.append(b"--" + line)
        parts.append(f'Content-Disposition: form-data; name="{name}"'.encode())
        parts.append(b"")
        parts.append(value.encode("utf-8"))
    for field, filename, mime, content in files:
        parts.append(b"--" + line)
        parts.append(
            f'Content-Disposition: form-data; name="{field}"; filename="{filename}"'.encode()
        )
        parts.append(f"Content-Type: {mime}".encode())
        parts.append(b"")
        parts.append(content)
    parts.append(b"--" + line + b"--")
    parts.append(b"")
    return b"\r\n".join(parts), f"multipart/form-data; boundary={boundary}"


def _download(url: str) -> Tuple[bytes, str]:
    try:
        resp = urlopen(url, timeout=600)  # noqa: S310
    except HTTPError as e:
        raise RuntimeError(f"HTTP {e.code} downloading result: {e.reason}") from e
    except URLError as e:
        raise RuntimeError(f"Network error downloading result: {e.reason}") from e
    return resp.read(), resp.headers.get_content_type() or ""


def _asset_bytes(a: Asset) -> bytes:
    return base64.b64decode(a.bytesBase64)


def _data_url(a: Asset, *, default_mime: str) -> str:
    mime = (a.mime or default_mime).strip() or default_mime
    return f"data:{mime};base64,{a.bytesBase64}"


# ── Model resolution (shortlist + the key's own model list) ────────────────

_KEY_MODELS: set[str] | None = None


def _key_model_ids() -> set[str]:
    """Ids the current key may use (the catalog URL, any slot); empty on failure."""
    global _KEY_MODELS
    if _KEY_MODELS is None:
        ids: set[str] = set()
        try:
            obj = _json_request("GET", str(TONGFLOW_MODEL_CATALOG["url"]), timeout=30)
            for rec in obj.get("data") or []:
                mid = rec.get("id") if isinstance(rec, dict) else None
                if isinstance(mid, str) and mid.strip():
                    ids.add(mid.strip())
        except RuntimeError as e:
            log.warning("could not list ToAPIs models: %s", e)
        _KEY_MODELS = ids
    return _KEY_MODELS


def _active_model(slot: str) -> str:
    models = TONGFLOW_SLOT_MODELS[slot]
    if not _REQUEST_MODEL:
        return models[0]
    if _REQUEST_MODEL in models or _REQUEST_MODEL in _key_model_ids():
        return _REQUEST_MODEL
    raise RuntimeError(
        f"unknown model {_REQUEST_MODEL!r} for {slot} (not in the shortlist and not "
        f"in this key's ToAPIs model list)"
    )


# ── Uploads (generation routes accept URLs only, never inline base64) ──────


def _upload(kind: str, a: Asset, *, default_mime: str, default_ext: str) -> str:
    mime = (a.mime or default_mime).strip() or default_mime
    name = (a.filename or "").strip() or f"{kind}.{default_ext}"
    body, ctype = _multipart({"purpose": "generation"}, [("file", name, mime, _asset_bytes(a))])
    raw, _ = _http("POST", f"{_base_url()}/uploads/{kind}s", body=body, content_type=ctype, timeout=600)
    obj = _parse_json(raw)
    data = obj.get("data")
    url = data.get("url") if isinstance(data, dict) else None
    if not isinstance(url, str) or not url.startswith("http"):
        raise RuntimeError(f"ToAPIs {kind} upload returned no url: {str(obj)[:300]}")
    log.info("uploaded %s → %s", kind, url)
    return url


def _upload_image(a: Asset) -> str:
    return _upload("image", a, default_mime="image/png", default_ext="png")


def _upload_video(a: Asset) -> str:
    return _upload("video", a, default_mime="video/mp4", default_ext="mp4")


# ── Async tasks (image + video share one shape) ────────────────────────────


# Gateway-side timeouts on a submit (Cloudflare 524 / 502 / 504, or our own
# socket timeout). The task may still have been created upstream, so we poll
# by the client_business_id we attached instead of giving up.
_SUBMIT_TIMEOUT_CODES = {502, 504, 524}


def _submit_task(route: str, body: Dict[str, Any], label: str) -> str:
    """POST a generation task; return the id to poll with. Every submit carries
    a `client_business_id` so a gateway timeout can be recovered by polling."""
    business_id = f"tongflow-{uuid.uuid4().hex}"
    body = {**body, "client_business_id": business_id}
    try:
        obj = _json_request("POST", _base_url() + route, body, timeout=300)
    except _HttpStatus as e:
        if e.code not in _SUBMIT_TIMEOUT_CODES:
            raise
        log.warning("%s submit timed out at the gateway (HTTP %d); polling by %s", label, e.code, business_id)
        return business_id
    except RuntimeError as e:
        if "timed out" not in str(e).lower():
            raise
        log.warning("%s submit timed out (%s); polling by %s", label, e, business_id)
        return business_id
    task_id = obj.get("id") or obj.get("task_id")
    if not isinstance(task_id, str) or not task_id:
        raise RuntimeError(f"ToAPIs {label} submit returned no id: {str(obj)[:300]}")
    log.info("submitted %s task %s", label, task_id)
    return task_id


def _poll_task(route: str, task_id: str, label: str) -> str:
    """Poll ``GET {route}/{task_id}`` until completed; return the first result URL."""
    deadline = time.monotonic() + _poll_timeout()
    grace_until = time.monotonic() + 60.0
    delay = POLL_INITIAL_DELAY_S
    while True:
        time.sleep(delay)
        delay = POLL_INTERVAL_S
        try:
            obj = _json_request("GET", f"{_base_url()}{route}/{task_id}", timeout=60)
        except _HttpStatus as e:
            if e.code == 404 and task_id.startswith("tongflow-") and time.monotonic() < grace_until:
                # Recovering from a timed-out submit: give the gateway a moment
                # to register the task under our client_business_id.
                log.info("task %s not visible yet; retrying", task_id)
                continue
            if e.code == 429:
                delay = max(POLL_INTERVAL_S, e.retry_after or POLL_INTERVAL_S)
                log.warning("rate limited polling %s; retrying in %.0fs", task_id, delay)
                if time.monotonic() >= deadline:
                    raise
                continue
            raise
        status = str(obj.get("status") or "").lower()
        if status == "completed":
            result = obj.get("result")
            data = result.get("data") if isinstance(result, dict) else None
            entry = data[0] if isinstance(data, list) and data and isinstance(data[0], dict) else {}
            url = entry.get("url") or obj.get("url")
            if isinstance(url, str) and url.startswith("http"):
                return url
            raise RuntimeError(f"ToAPIs {label} {task_id} completed without a url: {str(obj)[:300]}")
        if status in ("failed", "error", "cancelled"):
            err = obj.get("error")
            msg = err.get("message") if isinstance(err, dict) else (err or obj.get("fail_reason"))
            raise RuntimeError(f"ToAPIs {label} {task_id} {status}: {msg or 'unknown error'}")
        pct = obj.get("progress")
        progress(
            f"ToAPIs {label} {status or 'queued'}",
            percent=float(pct) if isinstance(pct, (int, float)) else None,
        )
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"ToAPIs {label} {task_id} did not finish within {int(_poll_timeout())}s "
                f"(last status: {status or 'unknown'})"
            )


def _ratio(width: Optional[int], height: Optional[int], choices: List[str], default: str) -> str:
    """Snap a pixel size to the closest supported ``W:H`` ratio string."""
    if not width or not height:
        return default
    target = width / height
    best, best_err = default, float("inf")
    for r in choices:
        w, h = r.split(":")
        err = abs(int(w) / int(h) - target)
        if err < best_err:
            best, best_err = r, err
    return best


def _gpt_image_resolution(width: Optional[int], height: Optional[int]) -> Optional[str]:
    if not width or not height:
        return None
    edge = max(width, height)
    for limit, tier in GPT_IMAGE_TIERS:
        if edge <= limit:
            return tier
    return "4k"


# ── Chat completions (text + vision) ───────────────────────────────────────


def _sse_text(raw: str) -> str:
    """Concatenate `choices[0].delta.content` over an SSE chat stream."""
    out: List[str] = []
    for line in raw.splitlines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            chunk = json.loads(payload)
        except ValueError:
            continue
        choices = chunk.get("choices") if isinstance(chunk, dict) else None
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            continue
        delta = choices[0].get("delta") or choices[0].get("message") or {}
        piece = delta.get("content") if isinstance(delta, dict) else None
        if isinstance(piece, str):
            out.append(piece)
    return "".join(out)


CHAT_EMPTY_RETRIES = 2


def _chat(slot: str, messages: List[Dict[str, Any]], **params: Any) -> str:
    # Always stream: ToAPIs' non-streaming path for the GPT-5.x family
    # intermittently returns an empty event stream (no choices, zero completion
    # tokens) while the same request streams fine.
    body: Dict[str, Any] = {"model": _active_model(slot), "messages": messages, "stream": True}
    for key, val in params.items():
        if val is not None:
            body[key] = val
    adv = current_params()
    if adv.get("temperature") is not None:
        body.setdefault("temperature", float(adv["temperature"]))
    if adv.get("reasoning_effort"):
        body["reasoning_effort"] = str(adv["reasoning_effort"])
    # Retry the rare empty answer; it succeeds on the next try.
    last = ""
    for attempt in range(CHAT_EMPTY_RETRIES + 1):
        content = _chat_once(body)
        if content.strip():
            return content
        last = content
        log.warning("empty completion from ToAPIs (attempt %d/%d)", attempt + 1, CHAT_EMPTY_RETRIES + 1)
    raise RuntimeError(f"Empty completion from ToAPIs after {CHAT_EMPTY_RETRIES + 1} attempts: {last[:300]}")


def _chat_once(body: Dict[str, Any]) -> str:
    raw, ctype = _http(
        "POST",
        _base_url() + "/chat/completions",
        body=json.dumps(body).encode("utf-8"),
        content_type="application/json",
    )
    text = raw.decode("utf-8", errors="replace")
    # Accept a plain JSON completion too, in case a model ignores `stream`.
    if ctype == "text/event-stream" or text.lstrip().startswith("data:"):
        content: Any = _sse_text(text)
    else:
        obj = json.loads(text) if text.strip() else {}
        choices = obj.get("choices") or [] if isinstance(obj, dict) else []
        content = ""
        if choices and isinstance(choices[0], dict):
            content = (choices[0].get("message") or {}).get("content")
        if isinstance(content, list):
            # Some gateways return content parts; keep the text ones.
            content = "".join(
                str(p.get("text") or "") for p in content if isinstance(p, dict)
            )
    return content if isinstance(content, str) else ""


def _text_and_image_parts(text: str, images: List[Asset]) -> List[Dict[str, Any]]:
    # The chat route documents data-URI image_url parts, unlike the generation routes.
    parts: List[Dict[str, Any]] = [{"type": "text", "text": text}]
    for img in images:
        parts.append({"type": "image_url", "image_url": {"url": _data_url(img, default_mime="image/png")}})
    return parts


def _messages(system: Optional[str], user_content: Any) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = []
    if system and system.strip():
        messages.append({"role": "system", "content": system.strip()})
    messages.append({"role": "user", "content": user_content})
    return messages


# ── Text slots ─────────────────────────────────────────────────────────────


@node_slot(NodeSlots.GEN_TEXT)
def gen_text(input: GenTextInput) -> GenTextOutput:
    text = (input.text or "").strip()
    if not text:
        return GenTextOutput(success=False, error="Missing input text")
    return GenTextOutput(success=True, text=_chat("gen-text", _messages(input.userPrompt, text)))


def _parse_split_texts(raw: str) -> List[str]:
    s = raw.strip()
    if s.startswith("```"):
        s = s.strip("`")
        if "\n" in s:
            _, _, s = s.partition("\n")
        s = s.strip()
        if s.endswith("```"):
            s = s[:-3].strip()
    obj = json.loads(s)
    items = obj if isinstance(obj, list) else (obj.get("texts") if isinstance(obj, dict) else None)
    if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
        raise ValueError("LLM did not return a JSON array of strings")
    cleaned = [x.strip() for x in items if x.strip()]
    if not cleaned:
        raise ValueError("LLM returned an empty split")
    return cleaned


@node_slot(NodeSlots.SPLIT_TEXT)
def split_text(input: SplitTextInput) -> SplitTextOutput:
    instruction = (input.userPrompt or "").strip() or "Split into natural, coherent segments."
    user_message = (
        "Split the following text into multiple segments according to this instruction:\n"
        f"{instruction}\n\n"
        "Return ONLY a JSON array of strings — no prose, no markdown, no keys, no code fences. "
        "Each array element is one segment. Preserve the original wording; do not summarize.\n\n"
        f"TEXT:\n{input.text}"
    )
    raw = _chat("split-text", [{"role": "user", "content": user_message}])
    try:
        texts = _parse_split_texts(raw)
    except (ValueError, json.JSONDecodeError) as e:
        return SplitTextOutput(success=False, error=str(e))
    return SplitTextOutput(success=True, texts=texts)


@node_slot(NodeSlots.COMBINE_TEXT)
def combine_text(input: CombineTextInput) -> CombineTextOutput:
    segments = [s for s in (input.texts or []) if isinstance(s, str) and s.strip()]
    if not segments:
        return CombineTextOutput(success=False, error="combine-text requires input texts")
    instruction = (input.userPrompt or "").strip() or "Merge the following segments into one coherent text."
    joined = "\n\n".join(f"[{i + 1}] {s}" for i, s in enumerate(segments))
    user_message = (
        f"{instruction}\n\n"
        "Return ONLY the merged text — no prose, no numbering, no markdown.\n\n"
        f"SEGMENTS:\n{joined}"
    )
    return CombineTextOutput(success=True, text=_chat("combine-text", [{"role": "user", "content": user_message}]))


# ── Vision slots ───────────────────────────────────────────────────────────


@node_slot(NodeSlots.IMAGE_DESCRIBE)
def image_describe(input: ImageDescribeInput) -> ImageDescribeOutput:
    instruction = (
        (input.userPrompt or "").strip()
        or (input.text or "").strip()
        or "Describe this image in detail."
    )
    content = _text_and_image_parts(instruction, [input.image])
    return ImageDescribeOutput(success=True, text=_chat("image-describe", _messages(None, content)))


@node_slot(NodeSlots.IMAGE_GEN_TEXT)
def image_gen_text(input: ImageGenTextInput) -> ImageGenTextOutput:
    text = (input.text or "").strip()
    if not text:
        return ImageGenTextOutput(success=False, error="Missing input text")
    images = [input.image] if input.image is not None else []
    answer = _chat(
        "image-gen-text",
        _messages(input.system, _text_and_image_parts(text, images)),
        temperature=input.temperature,
        top_p=input.top_p,
        max_tokens=input.max_new_tokens,
    )
    return ImageGenTextOutput(success=True, text=answer)


# ── Images (unified async route; reference images go in as uploaded URLs) ──


def _generate_image(
    slot: str,
    prompt: str,
    images: List[Asset],
    width: Optional[int],
    height: Optional[int],
) -> Asset:
    model = _active_model(slot)
    body: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "n": 1,
        "size": _ratio(width, height, IMAGE_RATIOS, DEFAULT_IMAGE_RATIO),
        "response_format": "url",
    }
    # Only the gpt-image family documents a top-level resolution tier.
    if model.startswith("gpt-image"):
        tier = _gpt_image_resolution(width, height)
        if tier:
            body["resolution"] = tier
    if images:
        body["image_urls"] = [_upload_image(img) for img in images]
    task_id = _submit_task("/images/generations", body, "image")
    url = _poll_task("/images/generations", task_id, "image")
    content, mime = _download(url)
    return asset(content, mime=mime if mime.startswith("image/") else "image/png")


@node_slot(NodeSlots.IMAGE_GEN)
def image_gen(input: ImageGenInput) -> ImageGenOutput:
    text = (input.text or "").strip()
    if not text:
        return ImageGenOutput(success=False, error="Missing text prompt")
    return ImageGenOutput(success=True, image=_generate_image("image-gen", text, [], input.width, input.height))


@node_slot(NodeSlots.IMAGE_EDIT)
def image_edit(input: ImageEditInput) -> ImageEditOutput:
    text = (input.text or "").strip()
    if not text:
        return ImageEditOutput(success=False, error="Missing text prompt")
    image = _generate_image("image-edit", text, [input.image], input.width, input.height)
    return ImageEditOutput(success=True, image=image)


@node_slot(NodeSlots.IMAGE_FUSION)
def image_fusion(input: ImageFusionInput) -> ImageFusionOutput:
    text = (input.text or "").strip()
    if not text:
        return ImageFusionOutput(success=False, error="Missing text prompt")
    images = list(input.images or [])
    if not images:
        return ImageFusionOutput(success=False, error="image-fusion requires at least one input image")
    image = _generate_image("image-fusion", text, images, input.width, input.height)
    return ImageFusionOutput(success=True, image=image)


# ── Videos (unified async route) ───────────────────────────────────────────


def _seconds(duration: Optional[float]) -> int:
    if not duration or duration <= 0:
        return DEFAULT_VIDEO_SECONDS
    return max(1, int(round(duration)))


def _submit_video(body: Dict[str, Any]) -> Asset:
    task_id = _submit_task("/videos/generations", body, "video")
    url = _poll_task("/videos/generations", task_id, "video")
    content, mime = _download(url)
    return asset(content, mime=mime if mime.startswith("video/") else "video/mp4")


def _generate_video(
    slot: str,
    prompt: str,
    duration: Optional[float],
    width: Optional[int],
    height: Optional[int],
    images: List[Asset],
) -> Asset:
    body: Dict[str, Any] = {
        "model": _active_model(slot),
        "prompt": prompt,
        "duration": _seconds(duration),
        "aspect_ratio": _ratio(width, height, VIDEO_RATIOS, DEFAULT_VIDEO_RATIO),
    }
    if images:
        urls = [_upload_image(img) for img in images]
        if len(urls) == 1:
            # Single image = first frame on every model.
            body["image_urls"] = urls
        else:
            # Several images = reference images; `image_with_roles` is the
            # role-explicit form Seedance / MiniMax / Kling / Vidu document,
            # `reference_images` the flat one (HappyHorse, Kling, gpt-style).
            body["reference_images"] = urls
            body["image_with_roles"] = [{"url": u, "role": "reference_image"} for u in urls]
            if str(body["model"]).startswith("happyhorse"):
                # HappyHorse only infers image-to-video; references need the explicit action.
                body["action"] = "reference-to-video"
    return _submit_video(body)


@node_slot(NodeSlots.TEXT_GEN_VIDEO)
def text_gen_video(input: TextGenVideoInput) -> TextGenVideoOutput:
    text = (input.text or "").strip()
    if not text:
        return TextGenVideoOutput(success=False, error="Missing text prompt")
    video = _generate_video("text-gen-video", text, input.duration, input.width, input.height, [])
    return TextGenVideoOutput(success=True, video=video)


@node_slot(NodeSlots.IMAGE_GEN_VIDEO)
def image_gen_video(input: ImageGenVideoInput) -> ImageGenVideoOutput:
    text = (input.text or "").strip()
    if not text:
        return ImageGenVideoOutput(success=False, error="Missing text prompt")
    video = _generate_video(
        "image-gen-video", text, input.duration, input.width, input.height, [input.image]
    )
    return ImageGenVideoOutput(success=True, video=video)


@node_slot(NodeSlots.IMAGES_GEN_VIDEO)
def images_gen_video(input: ImagesGenVideoInput) -> ImagesGenVideoOutput:
    text = (input.text or "").strip()
    if not text:
        return ImagesGenVideoOutput(success=False, error="Missing text prompt")
    images = list(input.images or [])
    if not images:
        return ImagesGenVideoOutput(success=False, error="images-gen-video requires at least one input image")
    video = _generate_video(
        "images-gen-video", text, input.duration, input.width, input.height, images
    )
    return ImagesGenVideoOutput(success=True, video=video)


def _roles_video(
    slot: str,
    prompt: str,
    duration: Optional[float],
    width: Optional[int],
    height: Optional[int],
    *,
    first: Optional[Asset] = None,
    last: Optional[Asset] = None,
    ref_images: Optional[List[Asset]] = None,
    ref_videos: Optional[List[Asset]] = None,
) -> Asset:
    """Role-explicit submit (`image_with_roles` / `video_with_roles`) for
    first/last-frame and multimodal-reference generation."""
    model = _active_model(slot)
    body: Dict[str, Any] = {
        "model": model,
        "prompt": prompt,
        "duration": _seconds(duration),
        "aspect_ratio": _ratio(width, height, VIDEO_RATIOS, DEFAULT_VIDEO_RATIO),
    }
    image_roles: List[Dict[str, str]] = []
    if first is not None:
        image_roles.append({"url": _upload_image(first), "role": "first_frame"})
    if last is not None:
        image_roles.append({"url": _upload_image(last), "role": "last_frame"})
    for img in ref_images or []:
        image_roles.append({"url": _upload_image(img), "role": "reference_image"})
    if image_roles:
        body["image_with_roles"] = image_roles
        # Veo's frame mode takes the frames as a plain ordered list instead.
        if model.startswith("veo") and first is not None and last is not None:
            body["image_urls"] = [r["url"] for r in image_roles if r["role"] in ("first_frame", "last_frame")]
            body["metadata"] = {"generation_type": "frame"}
    if ref_videos:
        body["video_with_roles"] = [
            {"url": _upload_video(v), "role": "reference_video"} for v in ref_videos
        ]
    return _submit_video(body)


@node_slot(NodeSlots.IMAGE_IMAGE_GEN_VIDEO)
def image_image_gen_video(input: ImageImageGenVideoInput) -> ImageImageGenVideoOutput:
    text = (input.text or "").strip()
    if not text:
        return ImageImageGenVideoOutput(success=False, error="Missing text prompt")
    video = _roles_video(
        "image-image-gen-video", text, input.duration, input.width, input.height,
        first=input.image, last=input.end_image,
    )
    return ImageImageGenVideoOutput(success=True, video=video)


@node_slot(NodeSlots.REFS_GEN_VIDEO)
def refs_gen_video(input: RefsGenVideoInput) -> RefsGenVideoOutput:
    text = (input.text or "").strip()
    if not text:
        return RefsGenVideoOutput(success=False, error="Missing text prompt")
    images = list(input.images or [])
    videos = list(input.videos or [])
    if input.audios:
        # ToAPIs documents image and video uploads only; reference audio needs a
        # public URL we cannot produce from inline bytes.
        return RefsGenVideoOutput(success=False, error="ToAPIs has no audio upload route; connect images and/or videos only")
    if not images and not videos:
        return RefsGenVideoOutput(success=False, error="refs-gen-video requires at least one reference image or video")
    video = _roles_video(
        "refs-gen-video", text, input.duration, input.width, input.height,
        ref_images=images, ref_videos=videos,
    )
    return RefsGenVideoOutput(success=True, video=video)


@node_slot(NodeSlots.VIDEO_IMAGE_GEN_VIDEO_MIX)
def video_image_gen_video_mix(input: VideoImageGenVideoMixInput) -> VideoImageGenVideoMixOutput:
    text = (input.text or "").strip()
    if not text:
        return VideoImageGenVideoMixOutput(success=False, error="Missing text prompt")
    video = _roles_video(
        "video-image-gen-video-mix", text, None, None, None,
        ref_images=[input.image], ref_videos=[input.video],
    )
    return VideoImageGenVideoMixOutput(success=True, video=video)


@node_slot(NodeSlots.VIDEO_EDIT)
def video_edit(input: VideoEditInput) -> VideoEditOutput:
    text = (input.text or "").strip()
    if not text:
        return VideoEditOutput(success=False, error="Missing text prompt")
    # HappyHorse's `action: video-edit` takes the source clip as a hosted URL.
    body: Dict[str, Any] = {
        "model": _active_model("video-edit"),
        "action": "video-edit",
        "prompt": text,
        "url": _upload_video(input.video),
        "audio_setting": "origin",
    }
    return VideoEditOutput(success=True, video=_submit_video(body))


# Runtime dispatcher. The @node_slot wrapper accepts a raw dict here (it
# deep-constructs the typed BaseModel internally) and dumps the BaseModel
# return to a dict. `Any` reflects the I/O boundary, not the plugin contract.
_SLOT_HANDLERS: Dict[str, Any] = {
    NodeSlots.GEN_TEXT: gen_text,
    NodeSlots.SPLIT_TEXT: split_text,
    NodeSlots.COMBINE_TEXT: combine_text,
    NodeSlots.IMAGE_DESCRIBE: image_describe,
    NodeSlots.IMAGE_GEN_TEXT: image_gen_text,
    NodeSlots.IMAGE_GEN: image_gen,
    NodeSlots.IMAGE_EDIT: image_edit,
    NodeSlots.IMAGE_FUSION: image_fusion,
    NodeSlots.TEXT_GEN_VIDEO: text_gen_video,
    NodeSlots.IMAGE_GEN_VIDEO: image_gen_video,
    NodeSlots.IMAGES_GEN_VIDEO: images_gen_video,
    NodeSlots.IMAGE_IMAGE_GEN_VIDEO: image_image_gen_video,
    NodeSlots.REFS_GEN_VIDEO: refs_gen_video,
    NodeSlots.VIDEO_IMAGE_GEN_VIDEO_MIX: video_image_gen_video_mix,
    NodeSlots.VIDEO_EDIT: video_edit,
}


def _write(out: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(out, ensure_ascii=False))
    sys.stdout.flush()


def main() -> int:
    global _REQUEST_MODEL
    try:
        if set(TONGFLOW_SLOT_MODELS) != {str(s) for s in _SLOT_HANDLERS}:
            raise RuntimeError("TONGFLOW_SLOT_MODELS drifted from _SLOT_HANDLERS — keep them in sync")
        raw = sys.stdin.read()
        req = json.loads(raw) if raw.strip() else {}
        if not isinstance(req, dict):
            req = {}
        prompt = req.get("prompt")
        if not isinstance(prompt, dict):
            prompt = {}
        slot = str(req.get("nodeSlot") or "")
        _REQUEST_MODEL = str(req.get("model") or "").strip()

        handler = _SLOT_HANDLERS.get(slot)
        if handler is None:
            raise RuntimeError(f"unsupported nodeSlot: {slot!r}")
        out = handler(prompt)
    except Exception as e:  # noqa: BLE001 — surfaced as ABI failure
        _write({"success": False, "error": str(e)})
        return 1

    _write(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
