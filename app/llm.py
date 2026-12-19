from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, RateLimitError


class LLMError(Exception):
    def __init__(self, code: str, message: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


@dataclass
class ToolCallRequest:
    id: str
    name: str
    arguments_raw: str


@dataclass
class LLMResponse:
    content: str | None
    tool_calls: list[ToolCallRequest]
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    elapsed_ms: float
    raw_assistant_message: dict[str, Any]


class LLMClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_s: float = 20.0,
        base_url: str | None = None,
    ) -> None:
        self._model = model
        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_s,
            max_retries=0,  # Ретраї та політика збоїв — у assistant.py
        )

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float = 0.2,
    ) -> LLMResponse:
        started = time.perf_counter()
        try:
            resp = await self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                temperature=temperature,
            )
        except APITimeoutError as exc:
            raise LLMError("llm_timeout", "Час очікування відповіді моделі вичерпано.", retryable=True) from exc
        except RateLimitError as exc:
            raise LLMError("llm_rate_limit", "Перевищено ліміт запитів до моделі.", retryable=True) from exc
        except APIConnectionError as exc:
            raise LLMError("llm_connection", "Помилка зʼєднання з сервісом моделі.", retryable=True) from exc
        except APIStatusError as exc:
            retryable = exc.status_code >= 500
            raise LLMError(
                f"llm_http_{exc.status_code}",
                f"Помилка API моделі (HTTP {exc.status_code}).",
                retryable=retryable,
            ) from exc

        elapsed_ms = (time.perf_counter() - started) * 1000
        choice = resp.choices[0]
        msg = choice.message

        tool_calls: list[ToolCallRequest] = []
        serialized_calls: list[dict[str, Any]] = []
        if msg.tool_calls:
            for tc in msg.tool_calls:
                args_str = tc.function.arguments or "{}"
                tool_calls.append(
                    ToolCallRequest(
                        id=tc.id,
                        name=tc.function.name,
                        arguments_raw=args_str,
                    )
                )
                serialized_calls.append(
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": args_str},
                    }
                )

        usage = resp.usage
        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0
        total_tokens = usage.total_tokens if usage else (prompt_tokens + completion_tokens)

        raw_msg: dict[str, Any] = {"role": "assistant", "content": msg.content}
        if serialized_calls:
            raw_msg["tool_calls"] = serialized_calls

        return LLMResponse(
            content=msg.content,
            tool_calls=tool_calls,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            elapsed_ms=elapsed_ms,
            raw_assistant_message=raw_msg,
        )


def safe_json_loads(raw: str) -> tuple[bool, dict[str, Any] | None, str | None]:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        return False, None, f"Невалідний JSON у аргументах: {exc.msg}"
    if not isinstance(parsed, dict):
        return False, None, "Аргументи інструменту мають бути JSON-обʼєктом."
    return True, parsed, None