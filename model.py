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


_CONTINUE = (
    "Your reply stopped at the model's size limit. Continue from the exact"
    " character where it stopped. Do not repeat anything already written."
    " Do not add an opening line, a note, or a code fence."
)


class ModelError(Exception):
    """The model call failed."""


class _Spent(ModelError):
    """The reply reached the model's size limit before any text."""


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
        mode: str = "",
    ) -> tuple[str, int, int, int]:
        """Return reply text, input tokens, output tokens, and cached input tokens.

        `mode` is look, think, or write. It sets how much of the reply the
        model may spend on private thinking.
        """
        # The answer file is long prose. A JSON schema collapses it to a stub.
        plain = tuple(allowed) == ("ANSWER",)
        if mode not in constants.THINK_BUDGETS:
            mode = "write" if plain else "look"
        key = _call_key(self.name, system, user, image, allowed, effort)
        hit = self._seen.get(key)
        if hit is not None:
            text, incoming = hit
            print("model cache hit", flush=True)
            return text, 0, 0, incoming
        if self._uses_studio():
            result = await asyncio.to_thread(
                self._studio, system, user, image, allowed, plain, mode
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
        mode: str = "look",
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
        budgets = constants.THINK_BUDGETS[mode]

        def ask(pieces: list[str], level: int):
            contents: list[dict] = [{"role": "user", "parts": parts}]
            if pieces:
                contents.append(
                    {"role": "model", "parts": [{"text": "".join(pieces)}]}
                )
                contents.append({"role": "user", "parts": [{"text": _CONTINUE}]})
            try:
                body = _post(
                    url,
                    _studio_payload(
                        system, contents, allowed, plain, budgets[level]
                    ),
                    headers,
                )
            except ModelError as exc:
                if budgets[level] and "HTTP 400" in str(exc):
                    # The model does not take this setting. Try the next one.
                    print(f"model refused thinking setting {level}", flush=True)
                    raise _Spent(str(exc)) from exc
                raise
            usage = body.get("usageMetadata") or {}
            text, cut = _gemini_text(body)
            return (
                text,
                cut,
                int(usage.get("promptTokenCount") or 0),
                int(usage.get("candidatesTokenCount") or 0)
                + int(usage.get("thoughtsTokenCount") or 0),
                int(usage.get("cachedContentTokenCount") or 0),
            )

        return _converse(ask, len(budgets), plain)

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
        headers = {"Authorization": f"Bearer {key}"}
        plain = tuple(_allowed) == ("ANSWER",)

        def ask(pieces: list[str], level: int):
            payload = _gateway_payload(self.name, system, content, claude)
            if pieces:
                payload["messages"].append(
                    {"role": "assistant", "content": "".join(pieces)}
                )
                payload["messages"].append({"role": "user", "content": _CONTINUE})
            if level and not claude:
                payload["reasoning_effort"] = "low"
            try:
                body = _post(url, payload, headers)
            except ModelError as exc:
                if "reasoning_effort" not in payload or "HTTP 400" not in str(exc):
                    raise
                # This gateway does not take the setting. Send without it.
                payload.pop("reasoning_effort")
                body = _post(url, payload, headers)
            choices = body.get("choices") or []
            if not choices:
                raise ModelError("the gateway returned no reply")
            message = choices[0].get("message") or {}
            text = str(message.get("content") or "")
            cut = choices[0].get("finish_reason") == "length"
            if not text.strip() and cut:
                print("model empty reply finish=length", flush=True)
                raise _Spent("the model reached its size limit before any text")
            usage = body.get("usage") or {}
            details = usage.get("prompt_tokens_details") or {}
            return (
                text,
                cut,
                int(usage.get("prompt_tokens") or 0),
                int(usage.get("completion_tokens") or 0),
                int(details.get("cached_tokens") or 0),
            )

        return _converse(ask, 2, plain)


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
    thinking: dict | None = None,
) -> dict:
    """`thinking` bounds private thinking so the reply text has room."""
    config: dict = {"temperature": 0.2}
    if thinking:
        config["thinkingConfig"] = dict(thinking)
    if not plain:
        config["responseMimeType"] = "application/json"
        config["responseSchema"] = _schema(allowed)
    return {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": parts,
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


def _converse(ask, levels: int, joined: bool) -> tuple[str, int, int, int]:
    """Get one whole reply within the model's size limit.

    A reply that reaches the limit before any text is asked again with less
    thinking, never with the same request. A written reply cut at the limit
    is continued and the parts are joined.
    """
    pieces: list[str] = []
    totals = [0, 0, 0]
    parts = constants.MAX_ANSWER_PARTS if joined else 1
    start = 0
    for _ in range(parts):
        got = None
        for level in range(start, levels):
            try:
                got = _retry_empty(lambda: ask(pieces, level))
                # Later parts start at the level that produced text.
                start = level
                break
            except _Spent:
                print(f"model size limit reached, thinking level {level}", flush=True)
        if got is None:
            if pieces:
                break
            raise ModelError("the model reached its size limit before any text")
        text, cut, incoming, outgoing, cached = got
        totals[0] += incoming
        totals[1] += outgoing
        totals[2] += cached
        pieces.append(text)
        if not cut:
            break
        if joined:
            print(f"model reply cut at the size limit, part {len(pieces)}", flush=True)
    return "".join(pieces), totals[0], totals[1], totals[2]


def _retry_empty(fetch):
    """Call until the reply has text. An empty body is tried again."""
    wait = constants.MODEL_RETRY_WAIT_SEC
    attempts = constants.MODEL_RETRY_ATTEMPTS
    last = "the model returned an empty reply"
    for attempt in range(1, attempts + 1):
        try:
            result = fetch()
        except ModelError as exc:
            last = str(exc)
            if last not in _EMPTY_REPLIES or attempt >= attempts:
                raise
        else:
            if str(result[0]).strip():
                return result
            last = "the model returned an empty reply"
            if attempt >= attempts:
                break
        print(f"model retry {attempt} in {wait}s", flush=True)
        time.sleep(wait)
        wait = min(wait * 2, constants.MODEL_RETRY_WAIT_MAX_SEC)
    raise ModelError(last)


def _gemini_text(body: dict) -> tuple[str, bool]:
    """The reply text, and whether the model's size limit cut it."""
    candidates = body.get("candidates") or []
    if not candidates:
        error = body.get("error") or {}
        raise ModelError(str(error.get("message") or "the model returned no reply"))
    parts = (candidates[0].get("content") or {}).get("parts") or []
    reason = candidates[0].get("finishReason") or ""
    text = "\n".join(
        part.get("text", "")
        for part in parts
        if part.get("text") and not part.get("thought")
    )
    if not text.strip():
        print(f"model empty reply finish={reason}", flush=True)
        if reason == "MAX_TOKENS":
            raise _Spent("the model reached its size limit before any text")
        raise ModelError("the model returned an empty reply")
    return text, reason == "MAX_TOKENS"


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
                timeout=constants.MODEL_CALL_TIMEOUT_SEC,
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
