"""Call the model. Local runs use AI Studio. A kit run uses the kit gateway."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import http.client
import json
import os
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path

import certifi

import constants

_ENV = Path(__file__).resolve().parent / ".env"
_GEMINI = "https://generativelanguage.googleapis.com/v1beta/models"
_RETRY_CODES = {408, 429, 500, 502, 503, 504}
_EMPTY_REPLIES = {
    "the model returned an empty reply",
    "the model returned no reply",
    "the gateway returned no reply",
}


class ModelError(Exception):
    """The model call failed."""


class ModelClient:
    """One client for the whole task. Reads the key from the environment."""

    def __init__(self) -> None:
        load_env()
        self.gateway = os.environ.get("MODEL_BASE_URL", "").strip()
        self.name = os.environ.get("MODEL_NAME", "").strip() or constants.LOCAL_MODEL
        self._seen: dict[str, tuple[str, int]] = {}

    async def complete(
        self,
        system: str,
        user: str,
        image: bytes | None = None,
        allowed: tuple[str, ...] = (),
        effort: str = "low",
    ) -> tuple[str, int, int, int]:
        """Return reply text, input tokens, output tokens, and cached input tokens."""
        # The answer file is long prose. A JSON schema collapses it to a stub.
        plain = tuple(allowed) == ("ANSWER",)
        key = _call_key(self.name, system, user, image, allowed, effort)
        hit = self._seen.get(key)
        if hit is not None:
            text, incoming = hit
            print("model cache hit", flush=True)
            return text, 0, 0, incoming
        if self._uses_studio():
            result = await asyncio.to_thread(
                self._studio, system, user, image, allowed, plain
            )
        else:
            result = await asyncio.to_thread(
                self._gateway, system, user, image, allowed, effort
            )
        text, incoming, _outgoing, _cached = result
        self._seen[key] = (text, incoming)
        return result

    def _uses_studio(self) -> bool:
        """AI Studio, including the kit's OpenAI-style URL for the same host."""
        if not self.gateway:
            return True
        return "generativelanguage.googleapis.com" in self.gateway

    def _studio(
        self,
        system: str,
        user: str,
        image: bytes | None,
        allowed: tuple[str, ...],
        plain: bool = False,
    ) -> tuple[str, int, int, int]:
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not key:
            raise ModelError("GEMINI_API_KEY is not set")
        parts: list[dict] = [{"text": user}]
        if image:
            parts.append({
                "inlineData": {
                    "mimeType": "image/png",
                    "data": base64.b64encode(image).decode("ascii"),
                }
            })
        url = f"{_GEMINI}/{self.name}:generateContent"
        headers = {"x-goog-api-key": key}
        def fetch() -> tuple[str, int, int, int]:
            body = _post(
                url,
                _studio_payload(system, parts, allowed, plain),
                headers,
            )
            usage = body.get("usageMetadata") or {}
            return (
                _gemini_text(body),
                int(usage.get("promptTokenCount") or 0),
                int(usage.get("candidatesTokenCount") or 0),
                int(usage.get("cachedContentTokenCount") or 0),
            )

        return _retry_empty(fetch)

    def _gateway(
        self,
        system: str,
        user: str,
        image: bytes | None,
        _allowed: tuple[str, ...],
        effort: str,
    ) -> tuple[str, int, int, int]:
        key = os.environ.get("MODEL_API_KEY", "").strip()
        if not key:
            key = os.environ.get("OPENAI_API_KEY", "").strip()
        if not key:
            raise ModelError("MODEL_API_KEY is not set")
        claude = "claude" in self.name.lower()
        content: list[dict] = [_text_part(user, claude)]
        if image:
            encoded = base64.b64encode(image).decode("ascii")
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{encoded}"},
            })
        url = self.gateway.rstrip("/") + "/chat/completions"
        payload = _gateway_payload(self.name, system, content, claude)
        headers = {"Authorization": f"Bearer {key}"}

        def fetch() -> tuple[str, int, int, int]:
            body = _post(url, payload, headers)
            choices = body.get("choices") or []
            if not choices:
                raise ModelError("the gateway returned no reply")
            message = choices[0].get("message") or {}
            usage = body.get("usage") or {}
            details = usage.get("prompt_tokens_details") or {}
            return (
                str(message.get("content") or ""),
                int(usage.get("prompt_tokens") or 0),
                int(usage.get("completion_tokens") or 0),
                int(details.get("cached_tokens") or 0),
            )

        return _retry_empty(fetch)


def load_env() -> None:
    """Fill empty variables from .env. Values already set by the kit stay."""
    if not _ENV.is_file():
        return
    for line in _ENV.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#") or "=" not in text:
            continue
        name, value = text.split("=", 1)
        os.environ.setdefault(name.strip(), value.strip())


def _schema(allowed: tuple[str, ...]) -> dict:
    """The reply is one action. A plan cannot be the whole reply."""
    names = list(allowed) or ["PRIOR"]
    properties: dict = {
        "action": {"type": "STRING", "enum": names},
        "body": {"type": "STRING"},
    }
    required = ["action", "body"]
    if "FACT" in names or "EDIT" in names:
        properties["key"] = {"type": "STRING"}
        properties["links"] = {
            "type": "ARRAY",
            "items": {"type": "STRING"},
        }
    if "MAP" in names:
        item = {
            "type": "OBJECT",
            "properties": {
                "key": {"type": "STRING"},
                "body": {"type": "STRING"},
                "links": {
                    "type": "ARRAY",
                    "items": {"type": "STRING"},
                },
            },
            "required": ["key", "body"],
        }
        properties["add"] = {"type": "ARRAY", "items": item}
        properties["edit"] = {"type": "ARRAY", "items": item}
    if "ANSWER" in names:
        properties["path"] = {"type": "STRING"}
    if names == ["MAP"]:
        required = ["action", "add", "edit"]
    elif names == ["FACT"] or names == ["EDIT"]:
        required.append("key")
    if names == ["ANSWER"]:
        required.append("path")
    return {
        "type": "OBJECT",
        "properties": properties,
        "required": required,
    }


def _call_key(
    name: str,
    system: str,
    user: str,
    image: bytes | None,
    allowed: tuple[str, ...],
    effort: str,
) -> str:
    """Same prompt in this task is not sent again."""
    image_mark = hashlib.sha256(image).hexdigest() if image else ""
    raw = json.dumps(
        [name, system, user, image_mark, list(allowed), effort],
        ensure_ascii=False,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _text_part(text: str, claude: bool) -> dict:
    """Claude caches only a prefix that is marked. Other models cache it themselves."""
    part = {"type": "text", "text": text}
    if claude:
        part["cache_control"] = {"type": "ephemeral"}
    return part


def _studio_payload(
    system: str,
    parts: list[dict],
    allowed: tuple[str, ...],
    plain: bool = False,
) -> dict:
    config: dict = {"temperature": 0.2}
    if not plain:
        config["responseMimeType"] = "application/json"
        config["responseSchema"] = _schema(allowed)
    return {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": config,
    }


def _gateway_payload(
    name: str,
    system: str,
    content: list[dict],
    claude: bool,
) -> dict:
    system_content: str | list[dict] = system
    if claude:
        system_content = [_text_part(system, True)]
    payload: dict = {
        "model": name,
        "messages": [
            {"role": "system", "content": system_content},
            {"role": "user", "content": content},
        ],
    }
    # Claude Opus 5.5 rejects temperature.
    if not claude:
        payload["temperature"] = 0.2
    return payload


def _retry_empty(fetch) -> tuple[str, int, int, int]:
    """Call until the reply has text. An empty body is tried again."""
    wait = constants.MODEL_RETRY_WAIT_SEC
    attempts = constants.MODEL_RETRY_ATTEMPTS
    last = "the model returned an empty reply"
    for attempt in range(1, attempts + 1):
        try:
            text, incoming, outgoing, cached = fetch()
        except ModelError as exc:
            last = str(exc)
            if last not in _EMPTY_REPLIES or attempt >= attempts:
                raise
        else:
            if str(text).strip():
                return text, incoming, outgoing, cached
            last = "the model returned an empty reply"
            if attempt >= attempts:
                break
        print(f"model retry {attempt} in {wait}s", flush=True)
        time.sleep(wait)
        wait = min(wait * 2, constants.MODEL_RETRY_WAIT_MAX_SEC)
    raise ModelError(last)


def _gemini_text(body: dict) -> str:
    candidates = body.get("candidates") or []
    if not candidates:
        error = body.get("error") or {}
        raise ModelError(str(error.get("message") or "the model returned no reply"))
    parts = (candidates[0].get("content") or {}).get("parts") or []
    text = "\n".join(
        part.get("text", "")
        for part in parts
        if part.get("text") and not part.get("thought")
    )
    if not text.strip():
        reason = candidates[0].get("finishReason") or ""
        print(f"model empty reply finish={reason}", flush=True)
        raise ModelError("the model returned an empty reply")
    return text


def _post(url: str, payload: dict, headers: dict[str, str]) -> dict:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    context = ssl.create_default_context(cafile=certifi.where())
    wait = constants.MODEL_RETRY_WAIT_SEC
    attempts = constants.MODEL_RETRY_ATTEMPTS
    last = "the model call failed"
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(
                request,
                timeout=600,
                context=context,
            ) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            last = f"model HTTP {exc.code}: {detail}"
            retry = exc.code in _RETRY_CODES and attempt < attempts
        except (
            urllib.error.URLError,
            TimeoutError,
            ConnectionError,
            http.client.IncompleteRead,
        ) as exc:
            # RemoteDisconnected is a ConnectionError. A closed reply retries.
            last = f"model call failed: {exc}"
            retry = attempt < attempts
        if not retry:
            raise ModelError(last)
        print(f"model retry {attempt} in {wait}s", flush=True)
        time.sleep(wait)
        wait = min(wait * 2, constants.MODEL_RETRY_WAIT_MAX_SEC)
    raise ModelError(last)
