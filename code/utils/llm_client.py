from __future__ import annotations

import json
import os
import random
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List


class LLMTruncationError(RuntimeError):
    def __init__(self, message: str, partial_text: str, metadata: Dict[str, Any]):
        super().__init__(message)
        self.partial_text = partial_text
        self.metadata = metadata


@dataclass
class OpenAICompatibleClient:
    api_base: str
    api_key: str
    model: str
    temperature: float | None = 0.0
    max_tokens: int = 16384
    thinking: str = "disabled"
    reasoning_effort: str = "high"
    extra_body: Dict[str, Any] = field(default_factory=dict)
    last_response_metadata: Dict[str, Any] | None = None
    request_retries: int = 4
    request_timeout: float = 120.0
    backoff_base: float = 1.0
    backoff_max: float = 20.0
    backoff_jitter: float = 0.25
    truncation_retries: int = 1
    truncation_token_growth: float = 2.0

    @classmethod
    def from_env(cls) -> "OpenAICompatibleClient":
        api_base = os.environ.get("MED_HL_API_BASE", "").rstrip("/")
        api_key = os.environ.get("MED_HL_API_KEY", "")
        model = os.environ.get("MED_HL_MODEL", "")
        thinking = os.environ.get("MED_HL_THINKING", "disabled").strip().lower()
        temperature = None if thinking == "enabled" else float(os.environ.get("MED_HL_TEMPERATURE", "0"))
        max_tokens = int(os.environ.get("MED_HL_MAX_TOKENS", "16384"))
        reasoning_effort = os.environ.get("MED_HL_REASONING_EFFORT", "high").strip().lower()
        request_retries = int(os.environ.get("MED_HL_REQUEST_RETRIES", "4"))
        request_timeout = float(os.environ.get("MED_HL_REQUEST_TIMEOUT", "120"))
        truncation_retries = int(os.environ.get("MED_HL_TRUNCATION_RETRIES", "1"))
        missing = [
            name
            for name, value in {
                "MED_HL_API_BASE": api_base,
                "MED_HL_API_KEY": api_key,
                "MED_HL_MODEL": model,
            }.items()
            if not value
        ]
        if missing:
            raise RuntimeError(f"Missing environment variables: {', '.join(missing)}")
        return cls(
            api_base=api_base,
            api_key=api_key,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            thinking=thinking,
            reasoning_effort=reasoning_effort,
            request_retries=request_retries,
            request_timeout=request_timeout,
            truncation_retries=truncation_retries,
        )

    def _build_payload(self, messages: List[Dict[str, str]], max_tokens: int | None = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens if max_tokens is not None else self.max_tokens,
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        payload.update(self.extra_body)
        return payload

    def _retry_delay(self, attempt: int, retry_after: str | None = None) -> float:
        if retry_after:
            try:
                return min(float(retry_after), self.backoff_max)
            except ValueError:
                pass
        delay = min(self.backoff_base * (2 ** attempt), self.backoff_max)
        return delay + random.uniform(0, self.backoff_jitter)

    @staticmethod
    def _is_retryable_http(status: int) -> bool:
        return status in {408, 409, 429} or 500 <= status <= 599

    def _post_payload(self, url: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        attempts = max(1, self.request_retries)
        for attempt in range(attempts):
            try:
                request = urllib.request.Request(
                    url,
                    data=data,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(request, timeout=self.request_timeout) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                should_retry = self._is_retryable_http(exc.code) and attempt < attempts - 1
                if not should_retry:
                    raise RuntimeError(f"LLM request failed: HTTP {exc.code}: {detail}") from exc
                time.sleep(self._retry_delay(attempt, exc.headers.get("Retry-After")))
            except (urllib.error.URLError, ConnectionResetError, TimeoutError, OSError) as exc:
                if attempt >= attempts - 1:
                    raise RuntimeError(f"LLM request failed after {attempts} attempts: {exc}") from exc
                time.sleep(self._retry_delay(attempt))
        raise RuntimeError("LLM request failed without a response")

    def _metadata_from_response(self, body: Dict[str, Any], choice: Dict[str, Any], max_tokens: int) -> Dict[str, Any]:
        message = choice.get("message", {})
        reasoning_content = message.get("reasoning_content") or ""
        return {
            "model": body.get("model", self.model),
            "finish_reason": choice.get("finish_reason", ""),
            "usage": body.get("usage", {}),
            "request_parameters": {
                "thinking": self.thinking,
                "reasoning_effort": self.reasoning_effort if self.thinking == "enabled" else "",
                "max_tokens": max_tokens,
                "temperature": self.temperature if self.thinking == "disabled" else None,
                "extra_body": dict(self.extra_body),
            },
            "reasoning_content_chars": len(reasoning_content),
        }

    def chat(self, messages: List[Dict[str, str]]) -> str:
        if self.thinking not in {"enabled", "disabled"}:
            raise ValueError("thinking must be either 'enabled' or 'disabled'")
        if self.reasoning_effort not in {"high", "max"}:
            raise ValueError("reasoning_effort must be either 'high' or 'max'")
        url = f"{self.api_base}/chat/completions"
        max_tokens = self.max_tokens
        for truncation_attempt in range(max(0, self.truncation_retries) + 1):
            payload = self._build_payload(messages, max_tokens=max_tokens)
            body = self._post_payload(url, payload)
            choice = body["choices"][0]
            message = choice.get("message", {})
            content = message.get("content", "") or ""
            metadata = self._metadata_from_response(body, choice, max_tokens)
            metadata["truncated"] = choice.get("finish_reason") == "length"
            metadata["truncation_attempt"] = truncation_attempt
            self.last_response_metadata = metadata
            if choice.get("finish_reason") != "length":
                return content
            if truncation_attempt >= max(0, self.truncation_retries):
                raise LLMTruncationError(
                    f"LLM response truncated after {truncation_attempt + 1} attempt(s)",
                    partial_text=content,
                    metadata=metadata,
                )
            max_tokens = max(max_tokens + 128, int(max_tokens * self.truncation_token_growth))
            time.sleep(self._retry_delay(truncation_attempt))
        return ""
