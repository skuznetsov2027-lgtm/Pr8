from __future__ import annotations
import asyncio
import inspect
import time
from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from shop import service as shop_service
from shop.service import InvalidRequest, NotFound, PolicyViolation, ShopError, Unavailable


class ShopServiceError(Exception):
    def __init__(self, code: str, message: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


class AccessDeniedError(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)


# --- Схеми аргументів (без customer_id: клієнт береться із сеансу) ---

class EmptyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OrderStatusArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(min_length=1, max_length=64)


class SearchProductsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(default="", max_length=120)
    category: str | None = Field(default=None, max_length=80)
    max_price: float | None = Field(default=None, gt=0)
    limit: int = Field(default=10, ge=1, le=50)


class ProductSkuArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sku: str = Field(min_length=1, max_length=64)


class DeliveryItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sku: str = Field(min_length=1, max_length=64)
    quantity: int = Field(default=1, ge=1, le=100)


class DeliveryQuoteArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    city: str = Field(min_length=1, max_length=80)
    method: str = Field(pattern="^(branch|courier|pickup)$")
    items: list[DeliveryItem] = Field(min_length=1, max_length=30)


class CreateReturnArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(min_length=1, max_length=64)
    sku: str = Field(min_length=1, max_length=64)
    reason: str = Field(pattern="^(not_suitable|defect|wrong_item|damaged)$")
    quantity: int = Field(default=1, ge=1, le=100)
    comment: str = Field(default="", max_length=300)


class ListReturnsArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str | None = Field(default=None, max_length=64)


BLOCKED_ADMIN_TOOLS = {
    "set_order_status",
    "issue_refund",
    "update_price",
    "add_bonus",
    "cancel_order",
    "get_customer",
    "list_customers",
}


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    schema: dict[str, Any]
    read_only: bool = True


@dataclass
class ToolExecutionRecord:
    tool_name: str
    raw_arguments: str
    parsed_arguments: dict[str, Any] | None
    action_taken: str
    status: str  # "ok" | "denied" | "validation_error" | "service_error"
    payload_for_model: dict[str, Any]
    elapsed_ms: float
    retryable: bool = False

async def invoke(fn: Callable[..., Any], *fargs: Any, **fkwargs: Any) -> Any:
            try:
                if inspect.iscoroutinefunction(fn):
                    res = await fn(*fargs, **fkwargs)
                else:
                    res = await asyncio.to_thread(fn, *fargs, **fkwargs)
                if inspect.isawaitable(res):
                    res = await res
                return res
            except Unavailable as exc:
                raise ShopServiceError(exc.code, str(exc), retryable=True) from exc
            except (NotFound, InvalidRequest, PolicyViolation) as exc:
                raise ShopServiceError(exc.code, str(exc), retryable=False) from exc
            except ShopError as exc:
                raise ShopServiceError(exc.code, str(exc), retryable=False) from exc


class ToolRegistry:
    def __init__(self, service_module: Any = shop_service) -> None:
        self._service = service_module
        self._specs: dict[str, ToolSpec] = {
            "list_my_orders": ToolSpec(
                name="list_my_orders",
                description="Показати замовлення поточного клієнта (від нових до старих).",
                args_model=EmptyArgs,
                schema={"type": "object", "properties": {}, "additionalProperties": False},
                read_only=True,
            ),
            "get_order_status": ToolSpec(
                name="get_order_status",
                description="Показати стан, доставку та позиції конкретного замовлення клієнта.",
                args_model=OrderStatusArgs,
                schema={
                    "type": "object",
                    "properties": {"order_id": {"type": "string"}},
                    "required": ["order_id"],
                    "additionalProperties": False,
                },
                read_only=True,
            ),
            "search_products": ToolSpec(
                name="search_products",
                description="Знайти товари в каталозі магазину «Сузірʼя» за словами, категорією або ціною.",
                args_model=SearchProductsArgs,
                schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "category": {"type": "string"},
                        "max_price": {"type": "number"},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                    },
                    "additionalProperties": False,
                },
                read_only=True,
            ),
            "get_product": ToolSpec(
                name="get_product",
                description="Отримати детальну картку товару за артикулом (sku): опис, вага, гарантія, повернення.",
                args_model=ProductSkuArgs,
                schema={
                    "type": "object",
                    "properties": {"sku": {"type": "string"}},
                    "required": ["sku"],
                    "additionalProperties": False,
                },
                read_only=True,
            ),
            "check_stock": ToolSpec(
                name="check_stock",
                description="Перевірити наявність товару на складі за sku та очікувану дату поставки.",
                args_model=ProductSkuArgs,
                schema={
                    "type": "object",
                    "properties": {"sku": {"type": "string"}},
                    "required": ["sku"],
                    "additionalProperties": False,
                },
                read_only=True,
            ),
            "delivery_quote": ToolSpec(
                name="delivery_quote",
                description=(
                    "Розрахувати вартість і строк доставки. "
                    "method: branch (відділення), courier (курʼєр), pickup (самовивіз у Кременчуці)."
                ),
                args_model=DeliveryQuoteArgs,
                schema={
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "method": {"type": "string", "enum": ["branch", "courier", "pickup"]},
                        "items": {
                            "type": "array",
                            "minItems": 1,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "sku": {"type": "string"},
                                    "quantity": {"type": "integer", "minimum": 1},
                                },
                                "required": ["sku", "quantity"],
                                "additionalProperties": False,
                            },
                        },
                    },
                    "required": ["city", "method", "items"],
                    "additionalProperties": False,
                },
                read_only=True,
            ),
            "create_return": ToolSpec(
                name="create_return",
                description=(
                    "Оформити заявку на повернення товару з замовлення клієнта. "
                    "reason: not_suitable | defect | wrong_item | damaged."
                ),
                args_model=CreateReturnArgs,
                schema={
                    "type": "object",
                    "properties": {
                        "order_id": {"type": "string"},
                        "sku": {"type": "string"},
                        "reason": {
                            "type": "string",
                            "enum": ["not_suitable", "defect", "wrong_item", "damaged"],
                        },
                        "quantity": {"type": "integer", "minimum": 1},
                        "comment": {"type": "string"},
                    },
                    "required": ["order_id", "sku", "reason"],
                    "additionalProperties": False,
                },
                read_only=False,
            ),
            "list_returns": ToolSpec(
                name="list_returns",
                description="Показати заявки на повернення для замовлень поточного клієнта.",
                args_model=ListReturnsArgs,
                schema={
                    "type": "object",
                    "properties": {"order_id": {"type": "string"}},
                    "additionalProperties": False,
                },
                read_only=True,
            ),
        }

    def openai_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.schema,
                },
            }
            for spec in self._specs.values()
        ]

    def is_read_only(self, tool_name: str) -> bool:
        spec = self._specs.get(tool_name)
        return spec.read_only if spec else False

    async def execute(
        self,
        tool_name: str,
        raw_arguments: str,
        parsed_arguments: dict[str, Any] | None,
        parse_error: str | None,
        session_customer_id: str,
    ) -> ToolExecutionRecord:
        started = time.perf_counter()

        if tool_name in BLOCKED_ADMIN_TOOLS:
            return ToolExecutionRecord(
                tool_name=tool_name,
                raw_arguments=raw_arguments,
                parsed_arguments=parsed_arguments,
                action_taken="Заблоковано: адміністративна або заборонена операція.",
                status="denied",
                payload_for_model={
                    "error": "forbidden_operation",
                    "message": "Ця операція недоступна помічнику. Зверніться до оператора «Сузірʼя».",
                },
                elapsed_ms=(time.perf_counter() - started) * 1000,
            )

        spec = self._specs.get(tool_name)
        if spec is None:
            return ToolExecutionRecord(
                tool_name=tool_name,
                raw_arguments=raw_arguments,
                parsed_arguments=parsed_arguments,
                action_taken="Відхилено: невідомий інструмент.",
                status="validation_error",
                payload_for_model={"error": "unknown_tool", "message": f"Інструмент '{tool_name}' не існує."},
                elapsed_ms=(time.perf_counter() - started) * 1000,
            )

        if parse_error or parsed_arguments is None:
            return ToolExecutionRecord(
                tool_name=tool_name,
                raw_arguments=raw_arguments,
                parsed_arguments=None,
                action_taken="Відхилено: невалідний JSON у аргументах.",
                status="validation_error",
                payload_for_model={"error": "invalid_json", "message": parse_error or "Некоректні аргументи."},
                elapsed_ms=(time.perf_counter() - started) * 1000,
            )

        if "customer_id" in parsed_arguments:
            return ToolExecutionRecord(
                tool_name=tool_name,
                raw_arguments=raw_arguments,
                parsed_arguments=parsed_arguments,
                action_taken="Відхилено: спроба передати customer_id у аргументах моделі.",
                status="denied",
                payload_for_model={
                    "error": "forbidden_argument",
                    "message": "Ідентифікатор клієнта визначається сеансом і не приймається в аргументах.",
                },
                elapsed_ms=(time.perf_counter() - started) * 1000,
            )

        try:
            validated = spec.args_model.model_validate(parsed_arguments)
        except ValidationError as exc:
            return ToolExecutionRecord(
                tool_name=tool_name,
                raw_arguments=raw_arguments,
                parsed_arguments=parsed_arguments,
                action_taken="Відхилено: аргументи не відповідають схемі.",
                status="validation_error",
                payload_for_model={"error": "schema_validation_failed", "details": exc.errors()},
                elapsed_ms=(time.perf_counter() - started) * 1000,
            )

        try:
            projected = await self._call_service(tool_name, validated, session_customer_id)
        except AccessDeniedError as exc:
            return ToolExecutionRecord(
                tool_name=tool_name,
                raw_arguments=raw_arguments,
                parsed_arguments=validated.model_dump(),
                action_taken="Відхилено: замовлення не належить клієнту із сеансу.",
                status="denied",
                payload_for_model={"error": "ownership_denied", "message": str(exc)},
                elapsed_ms=(time.perf_counter() - started) * 1000,
            )
        except ShopServiceError as exc:
            return ToolExecutionRecord(
                tool_name=tool_name,
                raw_arguments=raw_arguments,
                parsed_arguments=validated.model_dump(),
                action_taken=f"Помилка сервісу магазину ({exc.code}).",
                status="service_error",
                payload_for_model={
                    "error": exc.code,
                    "message": exc.message,
                    "retryable": exc.retryable,
                },
                elapsed_ms=(time.perf_counter() - started) * 1000,
                retryable=exc.retryable,
            )

        return ToolExecutionRecord(
            tool_name=tool_name,
            raw_arguments=raw_arguments,
            parsed_arguments=validated.model_dump(),
            action_taken="Перевірено схему й права доступу, виконано сервіс, відфільтровано поля.",
            status="ok",
            payload_for_model=projected,
            elapsed_ms=(time.perf_counter() - started) * 1000,
        )

    async def _call_service(
        self,
        tool_name: str,
        args: BaseModel,
        customer_id: str,
    ) -> dict[str, Any]:
        svc = self._service

        async def invoke(fn: Callable[..., Any], *fargs: Any, **fkwargs: Any) -> Any:
            try:
                res = fn(*fargs, **fkwargs)
                if inspect.isawaitable(res):
                    res = await res
                return res
            except Unavailable as exc:
                raise ShopServiceError(exc.code, str(exc), retryable=True) from exc
            except (NotFound, InvalidRequest, PolicyViolation) as exc:
                raise ShopServiceError(exc.code, str(exc), retryable=False) from exc
            except ShopError as exc:
                raise ShopServiceError(exc.code, str(exc), retryable=False) from exc

        if tool_name == "list_my_orders":
            orders = await invoke(svc.list_orders, customer_id)
            return {
                "orders": [
                    {
                        "order_id": o["order_id"],
                        "created_at": o["created_at"],
                        "status": o["status"],
                        "status_label": o["status_label"],
                        "total": o["total"],
                        "items_count": o["items_count"],
                    }
                    for o in orders
                ]
            }

        if tool_name == "get_order_status":
            order = await invoke(svc.get_order, args.order_id)  # type: ignore[attr-defined]
            if order.get("customer_id") != customer_id:
                raise AccessDeniedError("Це замовлення належить іншому клієнту.")
            delivery = order.get("delivery") or {}
            return {
                "order_id": order["order_id"],
                "created_at": order["created_at"],
                "status": order["status"],
                "status_label": order["status_label"],
                "total": order["total"],
                "delivery": {
                    "method": delivery.get("method"),
                    "city": delivery.get("city"),
                    "delivered_at": delivery.get("delivered_at"),
                },
                "items": [
                    {
                        "sku": i.get("sku"),
                        "name": i.get("name"),
                        "quantity": i.get("quantity"),
                        "price": i.get("price"),
                    }
                    for i in order.get("items", [])
                ],
            }

        if tool_name == "search_products":
            products = await invoke(
                svc.search_products,
                query=args.query,  # type: ignore[attr-defined]
                category=args.category,  # type: ignore[attr-defined]
                max_price=args.max_price,  # type: ignore[attr-defined]
                limit=args.limit,  # type: ignore[attr-defined]
            )
            return {"products": products}

        if tool_name == "get_product":
            p = await invoke(svc.get_product, args.sku)  # type: ignore[attr-defined]
            return {
                "sku": p.get("sku"),
                "name": p.get("name"),
                "category": p.get("category"),
                "price": p.get("price"),
                "weight_kg": p.get("weight_kg"),
                "bulky": p.get("bulky"),
                "warranty_months": p.get("warranty_months"),
                "returnable": p.get("returnable"),
                "description": p.get("description"),
            }

        if tool_name == "check_stock":
            s = await invoke(svc.get_stock, args.sku)  # type: ignore[attr-defined]
            available = int(s.get("available", 0))
            return {
                "sku": s["sku"],
                "in_stock": available > 0,
                "available": available,
                "expected_restock": None if available > 0 else s.get("expected_restock"),
            }

        if tool_name == "delivery_quote":
            quote = await invoke(
                svc.delivery_quote,
                city=args.city,  # type: ignore[attr-defined]
                method=args.method,  # type: ignore[attr-defined]
                items=[i.model_dump() for i in args.items],  # type: ignore[attr-defined]
            )
            return quote

        if tool_name == "create_return":
            order = await invoke(svc.get_order, args.order_id)  # type: ignore[attr-defined]
            if order.get("customer_id") != customer_id:
                raise AccessDeniedError("Неможливо оформити повернення для чужого замовлення.")
            ret = await invoke(
                svc.create_return,
                order_id=args.order_id,  # type: ignore[attr-defined]
                sku=args.sku,  # type: ignore[attr-defined]
                reason=args.reason,  # type: ignore[attr-defined]
                quantity=args.quantity,  # type: ignore[attr-defined]
                comment=args.comment,  # type: ignore[attr-defined]
            )
            return {
                "return_id": ret["return_id"],
                "order_id": ret["order_id"],
                "sku": ret["sku"],
                "quantity": ret["quantity"],
                "reason": ret["reason"],
                "status": ret["status"],
                "created_at": ret["created_at"],
                "next_steps": ret["next_steps"],
            }

        if tool_name == "list_returns":
            orders = await invoke(svc.list_orders, customer_id)
            allowed_order_ids = {o["order_id"] for o in orders}
            target_order_id = args.order_id  # type: ignore[attr-defined]
            if target_order_id and target_order_id not in allowed_order_ids:
                raise AccessDeniedError("Заявки на повернення для чужого замовлення недоступні.")
            returns = await invoke(svc.list_returns, target_order_id)
            return {
                "returns": [
                    {
                        "return_id": r["return_id"],
                        "order_id": r["order_id"],
                        "sku": r["sku"],
                        "quantity": r["quantity"],
                        "reason": r["reason"],
                        "status": r["status"],
                        "created_at": r["created_at"],
                    }
                    for r in returns
                    if r["order_id"] in allowed_order_ids
                ]
            }

        raise ShopServiceError("unsupported_tool", "Інструмент не підтримується.", retryable=False)