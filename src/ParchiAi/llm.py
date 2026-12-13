"""OWNER: A — recorded OpenAI-compatible chat and local embeddings."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import httpx

from ParchiAi.config import ROOT, load_pricing

RECORDINGS_DIR = ROOT / "out" / "recordings"


class OfflineCallError(RuntimeError):
    """Raised when a network call is attempted with OFFLINE=1."""


class MissingRecordingError(RuntimeError):
    """Raised when replay mode has no matching request recording."""


@dataclass
class ChatResponse:
    content: str
    usage: dict[str, Any]
    model: str
    token_source: str
    replayed: bool = False


def _canonical_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _estimate_tokens(messages: Iterable[dict[str, Any]]) -> int:
    """Estimate prompt tokens; provider usage remains authoritative when present."""
    text = "\n".join(str(message.get("content", "")) for message in messages)
    try:
        import tiktoken  # type: ignore[import-not-found]

        return len(tiktoken.get_encoding("cl100k_base").encode(text))
    except (ImportError, ValueError, KeyError):
        # Conservative, explicitly flagged fallback when tiktoken is unavailable.
        return max(1, math.ceil(len(text.encode("utf-8")) / 4))


def _model_name(model_ref: str | dict[str, Any] | None) -> str:
    if isinstance(model_ref, dict):
        configured = model_ref.get("model")
        if configured and str(configured).upper() != "TBD":
            return str(configured)
        model_ref = str(model_ref.get("ref") or "")
    if model_ref and model_ref not in {"small", "large"}:
        try:
            pricing = load_pricing(enforce=False)
            models = pricing.get("models", {})
            if model_ref not in models:
                return str(model_ref)
            alias = str(model_ref)
            visited: set[str] = set()
            while alias in models and isinstance(models[alias], dict) and "ref" in models[alias]:
                if alias in visited:
                    return ""
                visited.add(alias)
                alias = str(models[alias]["ref"])
            configured_model = models.get(alias, {}).get("model")
            if configured_model and str(configured_model).upper() != "TBD":
                return str(configured_model)
            env_key = "LARGE_MODEL" if alias == "large" else f"{alias.upper()}_MODEL"
            return os.getenv(env_key, "")
        except (OSError, ValueError):
            return ""
    env_name = "SMALL_MODEL" if model_ref == "small" else "LARGE_MODEL"
    configured = os.getenv(env_name)
    if configured:
        return configured
    try:
        pricing = load_pricing(enforce=False)
        model = pricing.get("models", {}).get(str(model_ref or "large"), {})
        configured_model = model.get("model") if isinstance(model, dict) else None
        if configured_model and str(configured_model).upper() != "TBD":
            return str(configured_model)
        return ""
    except (OSError, ValueError):
        return ""


def _model_config(model_ref: str | dict[str, Any] | None) -> tuple[str, dict[str, Any]]:
    """Resolve a model alias to provider settings without requiring credentials."""
    if isinstance(model_ref, dict):
        config = dict(model_ref)
        ref = str(config.get("ref") or "large")
        provider_override = os.getenv("PARCHIAI_PROVIDER", "").casefold()
        if provider_override == "groq" and not config.get("provider"):
            model = _provider_model_name(ref, config)
            config.update({"provider": "groq", "model": model})
            return model, config
        return str(config.get("model") or config.get("ref") or ""), config
    ref = str(model_ref or "large")
    provider_override = os.getenv("PARCHIAI_PROVIDER", "").casefold()
    if provider_override == "groq":
        model = _provider_model_name(ref)
        return model, {"provider": "groq", "model": model}
    try:
        models = load_pricing(enforce=False).get("models", {})
        key = ref
        visited: set[str] = set()
        while key in models and isinstance(models[key], dict) and models[key].get("ref"):
            if key in visited:
                raise ValueError(f"Cyclic model reference in pricing: {ref}")
            visited.add(key)
            key = str(models[key]["ref"])
        details = models.get(key, {})
        config = dict(details) if isinstance(details, dict) else {}
        provider = str(config.get("provider") or "").casefold()
        if provider == "groq":
            model = _provider_model_name(ref, config)
            config.update({"provider": "groq", "model": model})
            return model, config
        configured_model = config.get("model")
        if configured_model and str(configured_model).upper() != "TBD":
            return str(configured_model), config
        if ref not in {"small", "large", "baseline_mid", "baseline_frontier", "judge"}:
            config.setdefault("model", ref)
            return ref, config
        return str(os.getenv(f"{key.upper()}_MODEL", "")), config
    except (OSError, ValueError):
        return (ref if ref not in {"small", "large", "baseline_mid",
                                  "baseline_frontier", "judge"} else ""), {}


def _provider_model_name(
    model_ref: str,
    config: dict[str, Any] | None = None,
) -> str:
    """Resolve a Groq model ID from local environment settings."""
    alias = model_ref.casefold()
    if alias in {"small", "optimized", "haiku"}:
        env_names = ("GROQ_SMALL_MODEL", "GROQ_MODEL")
    elif alias in {"frontier", "baseline_frontier", "opus"}:
        env_names = (
            "GROQ_FRONTIER_MODEL",
            "GROQ_LARGE_MODEL",
            "GROQ_MODEL",
        )
    else:
        env_names = ("GROQ_LARGE_MODEL", "GROQ_MODEL")
    configured = next((os.getenv(name, "").strip() for name in env_names if os.getenv(name, "").strip()), "")
    if configured:
        return configured
    model = (config or {}).get("model")
    config_provider = str((config or {}).get("provider") or "").casefold()
    if model and config_provider == "groq" and str(model).upper() != "TBD":
        return str(model)
    return ""


def _normalize_usage(
    provider: str,
    usage: Any,
    messages: list[dict[str, Any]],
    content: str,
) -> tuple[dict[str, Any], str]:
    """Normalize provider usage while retaining legacy prompt/completion aliases."""
    usage = usage if isinstance(usage, dict) else {}
    if provider == "anthropic":
        uncached = usage.get("input_tokens")
        cache_read = usage.get("cache_read_input_tokens", 0)
        cache_write = usage.get("cache_creation_input_tokens", 0)
        output = usage.get("output_tokens")
        complete = uncached is not None and output is not None
        cached = int(cache_read or 0)
        total_input = int(uncached or 0) + cached + int(cache_write or 0)
    elif provider == "gemini":
        total_input = usage.get("promptTokenCount")
        output = int(usage.get("candidatesTokenCount", 0) or 0) + int(
            usage.get("thoughtsTokenCount", 0) or 0
        )
        cached = int(usage.get("cachedContentTokenCount", 0) or 0)
        complete = total_input is not None and usage.get("candidatesTokenCount") is not None
    else:
        total_input = usage.get("prompt_tokens", usage.get("input_tokens"))
        output = usage.get("completion_tokens", usage.get("output_tokens"))
        details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
        cached = int(details.get("cached_tokens", details.get("cache_read_input_tokens", 0)) or 0)
        complete = total_input is not None and output is not None
    if not complete:
        total_input = _estimate_tokens(messages)
        output = _estimate_tokens([{"content": content}])
        cached = 0
        source = "estimated"
    else:
        total_input, output = int(total_input or 0), int(output or 0)
        source = "provider"
    return ({
        "input_tokens": total_input,
        "output_tokens": output,
        "cached_input_tokens": cached,
        "prompt_tokens": total_input,
        "completion_tokens": output,
        "provider_usage": usage,
    }, source)


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(part.get("text", "")) for part in content
            if isinstance(part, dict) and part.get("type", "text") == "text"
        )
    return str(content or "")


def _record_path(request_hash: str) -> Path:
    return RECORDINGS_DIR / f"{request_hash}.json"


def _read_recording(request_hash: str) -> dict[str, Any] | None:
    path = _record_path(request_hash)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _write_recording(request_hash: str, record: dict[str, Any]) -> None:
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    path = _record_path(request_hash)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


class LLMClient:
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        recordings_dir: str | Path = RECORDINGS_DIR,
        timeout: float = 60.0,
        max_retries: int = 3,
        backoff_seconds: float = 0.5,
        transport: httpx.BaseTransport | None = None,
        provider: str | None = None,
    ):
        self.base_url = base_url.rstrip("/") if base_url else ""
        self.api_key = api_key
        self.provider = provider
        self.recordings_dir = Path(recordings_dir)
        self.timeout = timeout
        self.max_retries = max(1, max_retries)
        self.backoff_seconds = max(0.0, backoff_seconds)
        self.transport = transport

    def chat(
        self,
        messages: list[dict[str, Any]],
        model: str | dict[str, Any] | None = None,
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        **parameters: Any,
    ) -> ChatResponse:
        model_name, model_config = _model_config(model)
        if not model_name:
            raise ValueError("A model name is required (set SMALL_MODEL/LARGE_MODEL or pass model=)")
        provider = str(model_config.get("provider") or self.provider or "").casefold()
        if not provider:
            provider = (
                "anthropic" if model_name.startswith("claude-") else
                "gemini" if model_name.startswith("gemini-") else "openai"
            )
        payload: dict[str, Any] = {
            "provider": provider,
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        payload.update(parameters)
        if model_config.get("reasoning"):
            payload["reasoning"] = model_config["reasoning"]
        request_hash = _canonical_hash(payload)

        replay = os.getenv("REPLAY") == "1"
        if replay:
            record = self._load_recording(request_hash)
            if record is None:
                raise MissingRecordingError(f"No recording for request {request_hash}")
            return self._response_from_record(record, replayed=True)

        if os.getenv("OFFLINE") == "1":
            raise OfflineCallError("OFFLINE=1: network LLM requests are disabled")
        response_json = self._post_with_retries(payload)
        content, raw_usage = self._parse_response(provider, response_json)
        usage, token_source = _normalize_usage(provider, raw_usage, messages, content)
        record = {
            "request_hash": request_hash,
            "request": payload,
            "response": {"content": content, "model": response_json.get("model", model_name)},
            "usage": usage,
            "token_source": token_source,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
        }
        self._save_recording(request_hash, record)
        return self._response_from_record(record, replayed=False)

    def _provider_auth(self, provider: str) -> tuple[str, str, dict[str, str]]:
        defaults = {
            "openai": (os.getenv("OPENAI_BASE_URL", ""), os.getenv("OPENAI_API_KEY", "")),
            "groq": (
                os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
                os.getenv("GROQ_API_KEY", ""),
            ),
            "anthropic": (
                os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1"),
                os.getenv("ANTHROPIC_API_KEY", ""),
            ),
            "gemini": (
                os.getenv(
                    "GEMINI_BASE_URL",
                    "https://generativelanguage.googleapis.com/v1beta",
                ),
                os.getenv("GEMINI_API_KEY", ""),
            ),
        }
        if provider not in defaults:
            raise ValueError(f"Unsupported LLM provider {provider!r}")
        base_url, env_key = defaults[provider]
        base_url = self.base_url or base_url
        api_key = self.api_key if self.api_key is not None else env_key
        env_names = {
            "openai": ("OPENAI_BASE_URL", "OPENAI_API_KEY"),
            "groq": ("GROQ_BASE_URL", "GROQ_API_KEY"),
            "anthropic": ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY"),
            "gemini": ("GEMINI_BASE_URL", "GEMINI_API_KEY"),
        }
        if not base_url:
            raise ValueError(f"{env_names[provider][0]} must be configured for live model calls")
        if not api_key:
            raise ValueError(f"{env_names[provider][1]} must be configured for live model calls")
        headers = {"Content-Type": "application/json"}
        if provider in {"openai", "groq"}:
            headers["Authorization"] = f"Bearer {api_key}"
        elif provider == "anthropic":
            headers.update({"x-api-key": api_key, "anthropic-version": "2026-10-21"})
        return base_url.rstrip("/"), api_key, headers

    @staticmethod
    def _provider_request(payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        provider, messages = payload["provider"], payload["messages"]
        if provider == "anthropic":
            system = "\n\n".join(
                str(item.get("content", "")) for item in messages
                if item.get("role") == "system"
            )
            body: dict[str, Any] = {
                "model": payload["model"],
                "messages": [
                    {"role": item.get("role", "user"), "content": item.get("content", "")}
                    for item in messages if item.get("role") != "system"
                ],
                "max_tokens": payload.get("max_tokens", 1024),
            }
            if system:
                body["system"] = system
            if "temperature" in payload:
                body["temperature"] = payload["temperature"]
            reasoning = payload.get("reasoning") or {}
            if reasoning.get("effort"):
                body["output_config"] = {"effort": reasoning["effort"]}
            if reasoning.get("thinking"):
                body["thinking"] = reasoning["thinking"]
            return "/messages", body
        if provider == "gemini":
            system = "\n\n".join(
                str(item.get("content", "")) for item in messages
                if item.get("role") == "system"
            )
            contents = [
                {
                    "role": "model" if item.get("role") == "assistant" else "user",
                    "parts": [{"text": str(item.get("content", ""))}],
                }
                for item in messages if item.get("role") != "system"
            ]
            generation: dict[str, Any] = {"temperature": payload.get("temperature", 0.0)}
            if payload.get("max_tokens") is not None:
                generation["maxOutputTokens"] = payload["max_tokens"]
            reasoning = payload.get("reasoning") or {}
            if reasoning.get("thinkingLevel"):
                generation["thinkingConfig"] = {"thinkingLevel": reasoning["thinkingLevel"]}
            body = {"contents": contents, "generationConfig": generation}
            if system:
                body["systemInstruction"] = {"parts": [{"text": system}]}
            return f"/models/{payload['model']}:generateContent", body
        body = {
            key: value for key, value in payload.items()
            if key not in {"provider", "reasoning"}
        }
        if payload.get("reasoning"):
            body["reasoning"] = payload["reasoning"]
        return "/chat/completions", body

    @staticmethod
    def _parse_response(provider: str, response: dict[str, Any]) -> tuple[str, Any]:
        if provider == "anthropic":
            return _message_text(response.get("content", [])), response.get("usage")
        if provider == "gemini":
            candidates = response.get("candidates") or []
            if not candidates:
                raise ValueError("Gemini response contained no candidates")
            content = candidates[0].get("content", {}).get("parts", [])
            return _message_text(content), response.get("usageMetadata")
        choices = response.get("choices") or []
        if not choices:
            raise ValueError("Chat API response contained no choices")
        return _message_text(choices[0].get("message", {}).get("content", "")), response.get("usage")

    def _post_with_retries(self, payload: dict[str, Any]) -> dict[str, Any]:
        provider = payload["provider"]
        base_url, api_key, headers = self._provider_auth(provider)
        path, body = self._provider_request(payload)
        url = f"{base_url}{path}"
        params = {"key": api_key} if provider == "gemini" else None
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
                    response = client.post(url, headers=headers, json=body, params=params)
                if response.status_code == 429 or response.status_code >= 500:
                    response.raise_for_status()
                response.raise_for_status()
                return response.json()
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as error:
                last_error = error
                retryable = not isinstance(error, httpx.HTTPStatusError) or (
                    error.response.status_code == 429 or error.response.status_code >= 500
                )
                if not retryable or attempt + 1 >= self.max_retries:
                    break
                time.sleep(self.backoff_seconds * (2 ** attempt))
        assert last_error is not None
        raise last_error

    def _load_recording(self, request_hash: str) -> dict[str, Any] | None:
        path = self.recordings_dir / f"{request_hash}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def _save_recording(self, request_hash: str, record: dict[str, Any]) -> None:
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        path = self.recordings_dir / f"{request_hash}.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
        temporary.replace(path)

    @staticmethod
    def _response_from_record(record: dict[str, Any], *, replayed: bool) -> ChatResponse:
        usage = dict(record.get("usage") or {})
        # Upgrade earlier recordings to the normalized usage contract on read.
        if "input_tokens" not in usage and "prompt_tokens" in usage:
            usage["input_tokens"] = usage["prompt_tokens"]
        if "output_tokens" not in usage and "completion_tokens" in usage:
            usage["output_tokens"] = usage["completion_tokens"]
        usage.setdefault("cached_input_tokens", 0)
        return ChatResponse(
            content=str(record["response"]["content"]),
            usage=usage,
            model=str(record["response"].get("model", "")),
            token_source=str(record.get("token_source", "estimated")),
            replayed=replayed,
        )

    def embed(self, texts: list[str], model: str | None = None) -> list[list[float]]:
        """Generate local embeddings; sentence-transformers is preferred when installed."""
        backend = os.getenv("PARCHIAI_EMBEDDING_BACKEND", "sentence-transformers")
        if backend == "hash":
            return [_hashed_embedding(text) for text in texts]
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            # Keep the offline fixture/demo path usable in lightweight installations.
            return [_hashed_embedding(text) for text in texts]
        model_name = model or os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
        encoder = _load_sentence_transformer(model_name)
        return encoder.encode(texts, normalize_embeddings=True).tolist()


@lru_cache(maxsize=4)
def _load_sentence_transformer(model_name: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        model_name,
        model_kwargs={"local_files_only": os.getenv("OFFLINE") == "1"},
    )


def warm_embedding_model(model: str | None = None) -> dict[str, Any]:
    """Explicit startup hook; a loaded encoder is cached for this process."""
    if os.getenv("PARCHIAI_EMBEDDING_BACKEND") == "hash":
        return {"loaded": False, "backend": "deterministic-hash"}
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        return {"loaded": False, "backend": "deterministic-hash-fallback"}
    model_name = model or os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    _load_sentence_transformer(model_name)
    return {"loaded": True, "backend": "sentence-transformers", "model": model_name}


_STOP_WORDS = {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for",
        "from", "how", "i", "in", "is", "it", "me", "my", "of", "on", "or",
        "the", "this", "to", "what", "when", "which", "with", "should", "using",
}


def _normalized_terms(text: str) -> list[str]:
    terms: list[str] = []
    for raw in re.findall(r"[\w₹]+", text.casefold()):
        if raw in _STOP_WORDS:
            continue
        term = raw
        if term in {"commute", "commuting", "commuted"}:
            term = "commute"
        elif term.startswith("reimburs"):
            term = "reimburse"
        elif len(term) > 5 and term.endswith("ies"):
            term = term[:-3] + "y"
        elif len(term) > 5 and term.endswith("ing"):
            term = term[:-3]
            if len(term) > 2 and term[-1] == term[-2]:
                term = term[:-1]
        elif len(term) > 4 and term.endswith("es"):
            term = term[:-2]
        elif len(term) > 3 and term.endswith("s"):
            term = term[:-1]
        terms.append(term)
    return terms


def _hashed_embedding(text: str, dimensions: int = 384) -> list[float]:
    """Deterministic local fallback for fixture-only/offline environments."""
    vector = [0.0] * dimensions
    terms = _normalized_terms(text)
    for term in terms:
        digest = hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest, "big") % dimensions
        vector[index] += 1.0
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def chat(*args, **kwargs) -> ChatResponse:
    """Convenience function using the process-wide default client."""
    return _default_client.chat(*args, **kwargs)


def embed(texts: list[str], model: str | None = None) -> list[list[float]]:
    return _default_client.embed(texts, model=model)


_default_client = LLMClient()


class FakeLLM:
    """Deterministic test double that never accesses the network."""

    def __init__(self, answers: dict[str, str] | None = None):
        self.answers = answers or {}
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages, model=None, **kwargs) -> ChatResponse:
        request = {"messages": messages, "model": model, **kwargs}
        self.calls.append(request)
        prompt = "\n".join(str(item.get("content", "")) for item in messages)
        content = self.answers.get(prompt, next(iter(self.answers.values()), "Fake answer."))
        return ChatResponse(
            content=content,
            usage={
                "input_tokens": _estimate_tokens(messages),
                "output_tokens": _estimate_tokens([{"content": content}]),
                "cached_input_tokens": 0,
                "prompt_tokens": _estimate_tokens(messages),
                "completion_tokens": _estimate_tokens([{"content": content}]),
            },
            model=str(model or "fake"),
            token_source="estimated",
        )

    def embed(self, texts, model=None):
        return [_hashed_embedding(text) for text in texts]
