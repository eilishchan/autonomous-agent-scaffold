"""LLM provider adapters with retry and fallback support."""

from __future__ import annotations
import json
import time
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional
import urllib.request
import urllib.error


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class ChatResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    message: dict = field(default_factory=dict)
    stream: Iterator[str] | None = None
    full_content: str = ""


class BaseProvider:
    """Base class for LLM providers."""

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> ChatResponse:
        raise NotImplementedError

    def chat_stream(self, messages: list[dict], tools: list[dict] | None = None) -> ChatResponse:
        return self.chat(messages, tools)


class OpenAIProvider(BaseProvider):
    """OpenAI-compatible provider with retry and fallback.

    Args:
        api_key: API key for authentication
        base_url: API base URL (default: OpenAI)
        model: Model name
        max_retries: Maximum retry attempts
        fallback: Optional fallback provider
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4",
        max_retries: int = 3,
        fallback: BaseProvider | None = None,
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_retries = max_retries
        self.fallback = fallback

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> ChatResponse:
        payload = {"model": self.model, "messages": messages}
        if tools:
            payload["tools"] = tools

        for attempt in range(self.max_retries):
            try:
                return self._request(payload)
            except Exception as e:
                if attempt == self.max_retries - 1:
                    if self.fallback:
                        return self.fallback.chat(messages, tools)
                    raise
                time.sleep(2 ** attempt)

    def _request(self, payload: dict) -> ChatResponse:
        data = json.dumps(payload).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=data,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            result = json.loads(resp.read())

        choice = result["choices"][0]
        msg = choice["message"]
        tool_calls = []
        if msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                fn = tc["function"]
                tool_calls.append(ToolCall(
                    id=tc["id"],
                    name=fn["name"],
                    arguments=json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"],
                ))
        return ChatResponse(
            content=msg.get("content", "") or "",
            tool_calls=tool_calls,
            message=msg,
        )


class AnthropicProvider(BaseProvider):
    """Anthropic-compatible provider with retry and fallback."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.anthropic.com",
        model: str = "claude-sonnet-4-20250514",
        max_retries: int = 3,
        fallback: BaseProvider | None = None,
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_retries = max_retries
        self.fallback = fallback

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> ChatResponse:
        payload = {
            "model": self.model,
            "max_tokens": 4096,
            "messages": self._convert_messages(messages),
        }
        if tools:
            payload["tools"] = self._convert_tools(tools)

        for attempt in range(self.max_retries):
            try:
                return self._request(payload)
            except Exception as e:
                if attempt == self.max_retries - 1:
                    if self.fallback:
                        return self.fallback.chat(messages, tools)
                    raise
                time.sleep(2 ** attempt)

    def _request(self, payload: dict) -> ChatResponse:
        data = json.dumps(payload).encode()
        req = urllib.request.Request(
            f"{self.base_url}/v1/messages",
            data=data,
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            result = json.loads(resp.read())

        content = ""
        tool_calls = []
        for block in result.get("content", []):
            if block["type"] == "text":
                content += block["text"]
            elif block["type"] == "tool_use":
                tool_calls.append(ToolCall(
                    id=block["id"],
                    name=block["name"],
                    arguments=block["input"],
                ))
        return ChatResponse(content=content, tool_calls=tool_calls)

    def _convert_messages(self, messages: list[dict]) -> list[dict]:
        converted = []
        for msg in messages:
            if msg["role"] == "system":
                continue  # Anthropic handles system separately
            converted.append({"role": msg["role"], "content": msg.get("content", "")})
        return converted

    def _convert_tools(self, tools: list[dict]) -> list[dict]:
        return [
            {"name": t["function"]["name"], "description": t["function"]["description"],
             "input_schema": t["function"]["parameters"]}
            for t in tools
        ]
