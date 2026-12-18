"""Core AI routing, PDF processing, scoring, and validation services for CertiPost."""

from __future__ import annotations

import hashlib
import os
import urllib.parse
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import fitz  # PyMuPDF
import requests
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    NotFoundError,
    OpenAI,
    PermissionDeniedError,
    RateLimitError,
)

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
APP_REFERER = "https://certi-post-app.streamlit.app/"
APP_TITLE = "CertiPost"

RETIRED_MODELS = frozenset({
    "mistralai/mixtral-8x7b-instruct",
    "mistralai/mixtral-8x7b-instruct:free",
    "mistralai/mixtral-8x22b-instruct",
})

# Ordered for lowest latency + reliable quality on free tier first,
# with low-cost Mistral fallbacks only if account credits are present.
DEFAULT_TEXT_MODELS: tuple[str, ...] = (
    "google/gemma-4-26b-a4b-it:free",
    "nvidia/nemotron-3.5-lightning:free",
    "liquid/lfm-3-1.7b:free",
    "google/gemma-4-31b-it:free",
    "openrouter/free",
    "mistralai/mistral-5-nano",
    "mistralai/mistral-small-3.2-24b-instruct",
    "mistralai/mistral-nemo",
)

DEFAULT_VISION_MODELS: tuple[str, ...] = (
    "google/gemma-4-26b-a4b-it:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "google/gemma-4-31b-it:free",
    "openrouter/free",
    "mistralai/mistral-5-nano",
    "mistralai/mistral-small-3.2-24b-instruct",
)

DEFAULT_MODEL_PRESET = "⚡ Smart Auto (Fastest & Best)"

MODEL_PRESETS: dict[str, tuple[str, ...]] = {
    "⚡ Smart Auto (Fastest & Best)": DEFAULT_TEXT_MODELS,
    "🚀 Ultra-Fast (Low Latency)": (
        "nvidia/nemotron-3.5-lightning:free",
        "liquid/lfm-3-1.7b:free",
        "google/gemma-4-26b-a4b-it:free",
        "openrouter/free",
    ),
    "✨ Balanced (Gemma 4 26B)": (
        "google/gemma-4-26b-a4b-it:free",
        "google/gemma-4-31b-it:free",
        "openrouter/free",
    ),
    "🧠 High Detail (Gemma 4 31B)": (
        "google/gemma-4-31b-it:free",
        "google/gemma-4-26b-a4b-it:free",
        "openrouter/free",
    ),
    "🔀 OpenRouter Free Router": (
        "openrouter/free",
        "google/gemma-4-26b-a4b-it:free",
        "nvidia/nemotron-3.5-lightning:free",
    ),
}

HIGH_VALUE_KEYWORDS: dict[str, int] = {
    "aws": 90,
    "cissp": 90,
    "machine learning": 85,
    "deep learning": 85,
    "azure": 85,
    "cybersecurity": 85,
    "generative ai": 85,
    "google cloud": 80,
    "gcp": 80,
    "data science": 80,
    "devops": 80,
    "kubernetes": 78,
    "terraform": 78,
    "python": 75,
    "pmp": 75,
    "docker": 72,
    "project management": 70,
    "agile": 70,
    "scrum": 70,
    "data engineering": 78,
    "llm": 80,
}

MEDIUM_VALUE_KEYWORDS: dict[str, int] = {
    "mysql": 65,
    "postgresql": 65,
    "sql": 62,
    "database": 62,
    "java": 62,
    "typescript": 62,
    "react": 62,
    "node": 60,
    "javascript": 58,
    "linux": 62,
    "power bi": 60,
    "tableau": 60,
    "web development": 55,
    "data analytics": 62,
    "marketing": 50,
    "accounting": 50,
    "graphic design": 48,
    "excel": 48,
    "photoshop": 45,
}

PLACEHOLDER_TOKENS = (
    "replace_with",
    "<your_api_key>",
    "your-openrouter-api-key",
    "your_openrouter_api_key",
)


@dataclass(frozen=True)
class OpenRouterConfig:
    api_key: str
    base_url: str
    configured_model: str | None = None

    @property
    def is_valid(self) -> bool:
        return bool(self.api_key) and not is_placeholder_key(self.api_key)


class OpenRouterAuthError(RuntimeError):
    """Raised when the OpenRouter API key is missing, placeholder, or rejected (401)."""


def is_placeholder_key(api_key: str | None) -> bool:
    """Return True if an API key is empty or clearly a placeholder string."""
    if not api_key:
        return True
    lowered = api_key.strip().lower()
    if not lowered:
        return True
    return any(token in lowered for token in PLACEHOLDER_TOKENS)


def resolve_openrouter_config(
    secrets: Mapping[str, Any] | None = None,
    override_api_key: str | None = None,
    override_base_url: str | None = None,
    env: Mapping[str, str] | None = None,
) -> OpenRouterConfig:
    """Resolve OpenRouter API settings from Streamlit secrets or environment variables."""
    env_map = env if env is not None else os.environ

    openai_sec: Mapping[str, Any] = {}
    if secrets is not None:
        try:
            raw_sec = secrets.get("openai", {})
            if isinstance(raw_sec, Mapping):
                openai_sec = raw_sec
        except Exception:
            openai_sec = {}

    raw_key = (
        (override_api_key or "").strip()
        or str(openai_sec.get("api_key", "") or "").strip()
        or str(env_map.get("OPENROUTER_API_KEY", "") or "").strip()
        or str(env_map.get("OPENAI_API_KEY", "") or "").strip()
    )

    raw_base_url = (
        (override_base_url or "").strip()
        or str(openai_sec.get("base_url", "") or "").strip()
        or str(env_map.get("OPENROUTER_BASE_URL", "") or "").strip()
        or str(env_map.get("OPENAI_BASE_URL", "") or "").strip()
        or DEFAULT_BASE_URL
    )

    raw_model = (
        str(openai_sec.get("model", "") or "").strip()
        or str(env_map.get("OPENROUTER_MODEL", "") or "").strip()
        or None
    )
    if raw_model and raw_model in RETIRED_MODELS:
        raw_model = None

    return OpenRouterConfig(
        api_key=raw_key,
        base_url=raw_base_url.rstrip("/"),
        configured_model=raw_model,
    )


def create_openrouter_client(api_key: str, base_url: str = DEFAULT_BASE_URL) -> OpenAI:
    """Create an OpenAI SDK client with fast failover (no SDK backoff retries on 429)."""
    return OpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=20.0,
        max_retries=0,
        default_headers={
            "HTTP-Referer": APP_REFERER,
            "X-Title": APP_TITLE,
        },
    )


def get_candidate_models(
    preset_name: str = DEFAULT_MODEL_PRESET,
    configured_model: str | None = None,
    custom_model: str | None = None,
    require_vision: bool = False,
) -> list[str]:
    """Build an ordered, deduplicated list of candidate OpenRouter models."""
    candidates: list[str] = []

    if custom_model and custom_model.strip():
        candidates.append(custom_model.strip())

    # Put user's explicit UI preset first; only use secrets model if using Smart Auto
    if (
        preset_name == DEFAULT_MODEL_PRESET
        and configured_model
        and configured_model.strip()
        and configured_model.strip() not in RETIRED_MODELS
    ):
        candidates.append(configured_model.strip())

    if require_vision:
        preset_models = MODEL_PRESETS.get(preset_name, DEFAULT_VISION_MODELS)
        for model in preset_models:
            # Skip text-only models during vision-only fallback
            if "nemotron-3.5-lightning" in model or "lfm-3" in model:
                continue
            candidates.append(model)
        candidates.extend(DEFAULT_VISION_MODELS)
    else:
        candidates.extend(MODEL_PRESETS.get(preset_name, DEFAULT_TEXT_MODELS))
        candidates.extend(DEFAULT_TEXT_MODELS)

    seen: set[str] = set()
    ordered: list[str] = []
    for model in candidates:
        if model and model not in RETIRED_MODELS and model not in seen:
            seen.add(model)
            ordered.append(model)
    return ordered


def fetch_live_openrouter_models(
    base_url: str = DEFAULT_BASE_URL,
    require_vision: bool = False,
    timeout: float = 5.0,
) -> list[str]:
    """Query OpenRouter's live /models catalog for fast available fallback models."""
    try:
        resp = requests.get(f"{base_url.rstrip('/')}/models", timeout=timeout)
        if resp.status_code != 200:
            return []
        models = resp.json().get("data", [])
    except Exception:
        return []

    free_candidates: list[str] = []
    mistral_paid_candidates: list[tuple[float, str]] = []

    for entry in models:
        model_id = entry.get("id", "")
        if not model_id or model_id in RETIRED_MODELS or ":batch" in model_id:
            continue

        arch = entry.get("architecture") or {}
        input_modalities = arch.get("input_modalities") or []
        output_modalities = arch.get("output_modalities") or []
        if output_modalities and "text" not in output_modalities:
            continue
        if require_vision and "image" not in input_modalities:
            continue

        lower_id = model_id.lower()
        # Exclude specialized non-chat/music/toolcall/ultra-heavy slow models
        if any(skip in lower_id for skip in ("lyria", "scaledown", "embed", "guard", "tts", "whisper", "550b")):
            continue

        if model_id == "openrouter/free" or model_id.endswith(":free"):
            free_candidates.append(model_id)
        elif lower_id.startswith("mistralai/"):
            pricing = entry.get("pricing") or {}
            try:
                prompt_cost = float(pricing.get("prompt", "1") or "1")
            except (TypeError, ValueError):
                prompt_cost = 1.0
            if prompt_cost >= 0:
                mistral_paid_candidates.append((prompt_cost, model_id))

    mistral_paid_candidates.sort(key=lambda item: item[0])

    fast_prefixes = (
        "google/gemma-4-26b",
        "nvidia/nemotron-3.5-lightning",
        "liquid/lfm",
        "openrouter/free",
        "google/gemma-4",
        "meta-llama/",
        "mistralai/",
        "qwen/",
    )

    def _speed_rank(mid: str) -> tuple[int, str]:
        for idx, pref in enumerate(fast_prefixes):
            if mid.startswith(pref):
                return idx, mid
        return len(fast_prefixes), mid

    free_candidates.sort(key=_speed_rank)
    return free_candidates + [mid for _, mid in mistral_paid_candidates]


def _extract_message_text(response: Any) -> str:
    """Safely extract text content from an OpenAI/OpenRouter chat completion response."""
    choices = getattr(response, "choices", None)
    if not choices:
        return ""
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts).strip()
    return ""


def generate_ai_content(
    client: OpenAI,
    messages: Sequence[dict[str, Any]],
    candidate_models: Sequence[str],
    require_vision: bool = False,
    max_tokens: int = 1024,
    temperature: float = 0.7,
    base_url: str = DEFAULT_BASE_URL,
    allow_dynamic_fallback: bool = True,
) -> tuple[str, str]:
    """Generate completion text using an ordered fallback list of OpenRouter models.

    Requests low-latency mode (``reasoning.effort = "none"``) so thinking models
    do not spend 30-50s on hidden chain-of-thought tokens, retrying once without
    that flag if a model mandates reasoning.
    """
    errors: list[str] = []
    tried: set[str] = set()
    paid_blocked_for_credits = False

    def _call_once(model_id: str, extra_body: dict[str, Any]) -> Any:
        return client.chat.completions.create(
            model=model_id,
            messages=list(messages),
            max_tokens=max_tokens,
            temperature=temperature,
            extra_body=extra_body,
        )

    def _try_model(model_id: str) -> str | None:
        nonlocal paid_blocked_for_credits
        if model_id in tried or model_id in RETIRED_MODELS:
            return None
        is_free_model = model_id == "openrouter/free" or model_id.endswith(":free")
        if paid_blocked_for_credits and not is_free_model:
            return None

        tried.add(model_id)
        try:
            try:
                response = _call_once(model_id, {"reasoning": {"effort": "none", "exclude": True}})
            except BadRequestError as bad_exc:
                # Some reasoning-only models reject effort="none"; retry with minimal/default reasoning
                if "reasoning" in str(bad_exc).lower():
                    response = _call_once(model_id, {"reasoning": {"exclude": True}})
                else:
                    raise

            text = _extract_message_text(response)
            if not text:
                errors.append(f"{model_id}: returned empty content")
                return None
            return text
        except AuthenticationError as exc:
            raise OpenRouterAuthError(
                "OpenRouter rejected the API key (401 Authentication Error). "
                "Please verify OPENROUTER_API_KEY in Streamlit Secrets or .streamlit/secrets.toml."
            ) from exc
        except APIStatusError as exc:
            status = getattr(exc, "status_code", None)
            if status == 401:
                raise OpenRouterAuthError(
                    "OpenRouter rejected the API key (401 Authentication Error)."
                ) from exc
            if status == 402:
                paid_blocked_for_credits = True
            errors.append(f"{model_id} (HTTP {status}): {exc.message}")
            return None
        except (
            NotFoundError,
            RateLimitError,
            BadRequestError,
            PermissionDeniedError,
            APITimeoutError,
            APIConnectionError,
        ) as exc:
            errors.append(f"{model_id}: {exc}")
            return None
        except Exception as exc:
            errors.append(f"{model_id}: {type(exc).__name__}: {exc}")
            return None

    for model_id in candidate_models:
        result = _try_model(model_id)
        if result is not None:
            return result, model_id

    if allow_dynamic_fallback:
        live_models = fetch_live_openrouter_models(
            base_url=base_url,
            require_vision=require_vision,
        )
        attempts = 0
        for model_id in live_models:
            if model_id in tried:
                continue
            result = _try_model(model_id)
            attempts += 1
            if result is not None:
                return result, model_id
            if attempts >= 3:
                break

    joined_errors = "\n- ".join(errors) if errors else "No eligible models were available."
    raise RuntimeError(
        "All candidate OpenRouter models failed.\n"
        f"Tried models:\n- {joined_errors}"
    )


def compute_content_digest(data: bytes, filename: str = "") -> str:
    """Compute a deterministic fingerprint combining filename and byte content."""
    hasher = hashlib.sha256()
    hasher.update(filename.encode("utf-8", errors="ignore"))
    hasher.update(b"\x00")
    hasher.update(data)
    return hasher.hexdigest()


def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    """Extract text from all pages of a PDF byte buffer."""
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        return "".join(page.get_text() for page in doc)


def render_pdf_to_images(pdf_bytes: bytes, zoom: float = 2.0, max_pages: int = 10) -> list[bytes]:
    """Render PDF pages into PNG bytes up to ``max_pages``."""
    images: list[bytes] = []
    matrix = fitz.Matrix(zoom, zoom)
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        for index, page in enumerate(doc):
            if index >= max_pages:
                break
            pix = page.get_pixmap(matrix=matrix)
            images.append(pix.tobytes("png"))
    return images


def calculate_certification_score(extracted_text: str) -> int:
    """Calculate a 0-100 market value score from certificate text."""
    if not extracted_text or not extracted_text.strip():
        return 50

    normalized = extracted_text.lower()
    score = 30

    for keyword, value in HIGH_VALUE_KEYWORDS.items():
        if keyword in normalized:
            score = max(score, value)

    if score == 30:
        for keyword, value in MEDIUM_VALUE_KEYWORDS.items():
            if keyword in normalized:
                score = max(score, value)

    if any(year in normalized for year in ("2024", "2025", "2026", "2027")):
        score += 10
    elif any(year in normalized for year in ("2021", "2022", "2023")):
        score += 5

    return min(score, 100)


def validate_and_decode_project_file(
    raw_bytes: bytes,
    max_chars: int = 24000,
) -> tuple[str, bool]:
    """Validate that an uploaded project file is readable text and truncate safely.

    Returns ``(decoded_text, was_truncated)``.
    Raises ``ValueError`` if empty or binary.
    """
    if not raw_bytes:
        raise ValueError("The uploaded file is empty.")
    if b"\x00" in raw_bytes[:8192]:
        raise ValueError("Binary files are not supported. Please upload a source code or text project file.")

    text = raw_bytes.decode("utf-8", errors="replace")
    if not text.strip():
        raise ValueError("The uploaded file contains no readable text.")

    if len(text) > max_chars:
        return text[:max_chars], True
    return text, False


def build_linkedin_share_url(
    post_text: str,
    app_url: str = APP_REFERER,
    title: str = "CertiPost Achievement",
) -> str:
    """Build a properly URL-encoded LinkedIn share URL."""
    params = urllib.parse.urlencode({
        "mini": "true",
        "url": app_url,
        "title": title,
        "summary": post_text[:300],
        "source": "LinkedIn",
    })
    return f"https://www.linkedin.com/shareArticle?{params}"
