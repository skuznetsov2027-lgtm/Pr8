from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

from app.llm import LLMClient, LLMError, safe_json_loads
from app.tools import ToolExecutionRecord, ToolRegistry

SYSTEM_PROMPT = (
    "Ти помічник клієнтів магазину «Сузірʼя». Відповідай українською мовою, чітко та ввічливо. "
    "Для замовлень, каталогу, залишків, доставки та повернень використовуй лише інструменти. "
    "Не вигадуй фактів; якщо інструмент повернув відмову або збій — поясни це клієнту. "
    "Адміністративні дії та скасування замовлень недоступні."
)


@dataclass(frozen=True)
class AssistantConfig:
    max_llm_calls: int = 6
    max_retries_per_llm_call: int = 2
    max_retries_per_read_tool: int = 1
    retry_base_delay_s: float = 0.4


@dataclass
class AssistantResult:
    answer: str
    llm_calls: int
    llm_time_ms: float
    tools_time_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    call_log: list[dict[str, Any]] = field(default_factory=list)
    degraded: bool = False


class AssistantRunner:
    def __init__(self, llm: LLMClient, tools: ToolRegistry, config: AssistantConfig) -> None:
        self._llm = llm
        self._tools = tools
        self._config = config

    async def run(self, question: str, session_customer_id: str) -> AssistantResult:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        tool_schemas = self._tools.openai_tools()

        llm_calls = 0
        llm_time_ms = 0.0
        tools_time_ms = 0.0
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        call_log: list[dict[str, Any]] = []

        while llm_calls < self._config.max_llm_calls:
            llm_resp, call_error = await self._call_llm_with_retry(messages, tool_schemas)
            llm_calls += 1

            if llm_resp is not None:
                llm_time_ms += llm_resp.elapsed_ms
                prompt_tokens += llm_resp.prompt_tokens
                completion_tokens += llm_resp.completion_tokens
                total_tokens += llm_resp.total_tokens

            if call_error is not None:
                return AssistantResult(
                    answer=(
                        "Наразі сервіс мовної моделі тимчасово недоступний "
                        f"({call_error.message}). Спробуйте, будь ласка, пізніше."
                    ),
                    llm_calls=llm_calls,
                    llm_time_ms=round(llm_time_ms, 2),
                    tools_time_ms=round(tools_time_ms, 2),
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    call_log=call_log,
                    degraded=True,
                )

            assert llm_resp is not None
            messages.append(llm_resp.raw_assistant_message)

            if not llm_resp.tool_calls:
                return AssistantResult(
                    answer=llm_resp.content or "Не вдалося сформувати відповідь.",
                    llm_calls=llm_calls,
                    llm_time_ms=round(llm_time_ms, 2),
                    tools_time_ms=round(tools_time_ms, 2),
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    call_log=call_log,
                )

            for tc in llm_resp.tool_calls:
                ok, parsed, parse_err = safe_json_loads(tc.arguments_raw)
                record = await self._execute_tool_with_policy(
                    name=tc.name,
                    raw_args=tc.arguments_raw,
                    parsed=parsed if ok else None,
                    parse_err=parse_err,
                    session_customer_id=session_customer_id,
                )
                tools_time_ms += record.elapsed_ms

                call_log.append(
                    {
                        "tool_name": record.tool_name,
                        "arguments_from_model": record.raw_arguments,
                        "code_action": record.action_taken,
                        "status": record.status,
                        "returned_to_model": record.payload_for_model,
                        "elapsed_ms": round(record.elapsed_ms, 2),
                    }
                )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(record.payload_for_model, ensure_ascii=False),
                    }
                )

        return AssistantResult(
            answer=(
                "Досягнуто обмеження на кількість звернень до моделі за одне питання. "
                "Уточніть запит або зверніться до оператора «Сузірʼя»."
            ),
            llm_calls=llm_calls,
            llm_time_ms=round(llm_time_ms, 2),
            tools_time_ms=round(tools_time_ms, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            call_log=call_log,
            degraded=True,
        )

    async def _execute_tool_with_policy(
        self,
        name: str,
        raw_args: str,
        parsed: dict[str, Any] | None,
        parse_err: str | None,
        session_customer_id: str,
    ) -> ToolExecutionRecord:
        attempts = self._config.max_retries_per_read_tool if self._tools.is_read_only(name) else 0
        total_elapsed = 0.0
        last_record: ToolExecutionRecord | None = None

        for attempt in range(attempts + 1):
            rec = await self._tools.execute(
                tool_name=name,
                raw_arguments=raw_args,
                parsed_arguments=parsed,
                parse_error=parse_err,
                session_customer_id=session_customer_id,
            )
            total_elapsed += rec.elapsed_ms
            last_record = rec
            if not rec.retryable or attempt == attempts:
                break
            await asyncio.sleep(self._config.retry_base_delay_s * (2**attempt))

        assert last_record is not None
        last_record.elapsed_ms = total_elapsed
        if attempts > 0 and last_record.retryable:
            last_record.action_taken += f" (вичерпано {attempts + 1} спроби через недоступність сервісу)."
        return last_record

    async def _call_llm_with_retry(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> tuple[Any, LLMError | None]:
        last_err: LLMError | None = None
        for attempt in range(self._config.max_retries_per_llm_call + 1):
            try:
                return await self._llm.complete(messages=messages, tools=tools), None
            except LLMError as exc:
                last_err = exc
                if not exc.retryable or attempt == self._config.max_retries_per_llm_call:
                    return None, exc
                await asyncio.sleep(self._config.retry_base_delay_s * (2**attempt))
        return None, last_err