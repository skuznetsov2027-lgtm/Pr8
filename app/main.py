from __future__ import annotations

import asyncio
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from app.assistant import AssistantConfig, AssistantRunner
from app.llm import LLMClient
from app.tools import ToolRegistry
from shop import service as shop_service

BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

app = FastAPI(title="Сузірʼя — Помічник клієнта (ПР8)")

_api_key = os.getenv("OPENAI_API_KEY", "").strip()
_tool_registry = ToolRegistry(shop_service)
_llm_client = LLMClient(
    api_key=_api_key or "missing-key",
    model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
    timeout_s=float(os.getenv("LLM_TIMEOUT_S", "20.0")),
    base_url=os.getenv("LLM_BASE_URL") or None,
)
_runner = AssistantRunner(
    llm=_llm_client,
    tools=_tool_registry,
    config=AssistantConfig(
        max_llm_calls=int(os.getenv("MAX_LLM_CALLS", "6")),
        max_retries_per_llm_call=int(os.getenv("LLM_MAX_RETRIES", "2")),
        max_retries_per_read_tool=int(os.getenv("SHOP_READ_RETRIES", "1")),
    ),
)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    customers = await asyncio.to_thread(shop_service.list_customers)
    selected = request.headers.get("X-Customer-Id") or os.getenv("DEMO_CUSTOMER_ID")
    if not selected and customers:
        selected = customers[0]["customer_id"]
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "customers": customers,
            "selected_customer_id": selected,
        },
    )


@app.post("/api/chat")
async def chat(req: ChatRequest, request: Request) -> dict:
    if not os.getenv("OPENAI_API_KEY", "").strip():
        raise HTTPException(status_code=503, detail="Не налаштовано OPENAI_API_KEY.")

    customers = await asyncio.to_thread(shop_service.list_customers)
    fallback_id = customers[0]["customer_id"] if customers else ""
    session_customer_id = request.headers.get("X-Customer-Id") or os.getenv("DEMO_CUSTOMER_ID") or fallback_id

    result = await _runner.run(question=req.question, session_customer_id=session_customer_id)
    return {
        "customer_id": session_customer_id,
        "answer": result.answer,
        "metrics": {
            "llm_calls": result.llm_calls,
            "llm_time_ms": result.llm_time_ms,
            "tools_time_ms": result.tools_time_ms,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "total_tokens": result.total_tokens,
        },
        "call_log": result.call_log,
        "degraded": result.degraded,
    }


@app.post("/api/reset")
async def reset_shop_state() -> dict:
    await asyncio.to_thread(shop_service.reset)
    customers = await asyncio.to_thread(shop_service.list_customers)
    return {
        "status": "reset",
        "customers_count": len(customers),
    }