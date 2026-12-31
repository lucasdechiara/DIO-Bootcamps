"""Definição de ferramentas (JSON Schema), registro e executor seguro."""

from __future__ import annotations

import inspect
import json
from typing import Any, Callable

from src import metrics

ToolCallable = Callable[..., Any]

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_total_revenue",
            "description": (
                "Calcula a receita total em reais (R$) considerando apenas pedidos concluídos. "
                "Aceita filtro opcional por categoria."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "Nome opcional da categoria para filtrar (ex.: Eletrônicos).",
                    }
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_total_orders",
            "description": (
                "Retorna a quantidade total de pedidos concluídos. "
                "Aceita filtro opcional por categoria."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "Nome opcional da categoria para filtrar.",
                    }
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_average_ticket",
            "description": (
                "Calcula o ticket médio em reais (receita total / pedidos concluídos). "
                "Aceita filtro opcional por categoria."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "Nome opcional da categoria para filtrar.",
                    }
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_unique_customers",
            "description": (
                "Conta a quantidade de clientes únicos com pedidos concluídos. "
                "Aceita filtro opcional por categoria."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "Nome opcional da categoria para filtrar.",
                    }
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_cancellation_rate",
            "description": (
                "Calcula a taxa de cancelamento em percentual (%), medindo pedidos cancelados "
                "sobre o total de pedidos válidos. Aceita filtro opcional por categoria."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "Nome opcional da categoria para filtrar.",
                    }
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_average_revenue_per_customer",
            "description": (
                "Calcula a receita média por cliente único em reais (R$), considerando apenas "
                "pedidos concluídos. Aceita filtro opcional por categoria."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "Nome opcional da categoria para filtrar.",
                    }
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_metrics_by_period",
            "description": (
                "Retorna todas as métricas principais (receita, pedidos, ticket médio, "
                "clientes únicos, taxa de cancelamento e receita média por cliente) "
                "em um intervalo de datas inclusivo YYYY-MM-DD, com filtro opcional por categoria."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "start_date": {
                        "type": "string",
                        "description": "Data inicial no formato YYYY-MM-DD (ex.: 2025-07-01).",
                    },
                    "end_date": {
                        "type": "string",
                        "description": "Data final no formato YYYY-MM-DD (ex.: 2025-09-30).",
                    },
                    "category": {
                        "type": "string",
                        "description": "Nome opcional da categoria para filtrar.",
                    },
                },
                "required": ["start_date", "end_date"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_monthly_revenue",
            "description": (
                "Retorna a série mensal de receita e quantidade de pedidos concluídos. "
                "Aceita filtro opcional por categoria."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "description": "Nome opcional da categoria para filtrar.",
                    }
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_top_cities",
            "description": (
                "Retorna o ranking das cidades com maior receita (apenas pedidos concluídos). "
                "Por padrão retorna as Top 5 cidades."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "description": "Quantidade máxima de cidades no ranking (padrão: 5).",
                        "default": 5,
                        "minimum": 1,
                    },
                    "category": {
                        "type": "string",
                        "description": "Nome opcional da categoria para filtrar.",
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_available_categories",
            "description": "Lista todas as categorias de produtos disponíveis na base de vendas.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_date_bounds",
            "description": (
                "Retorna as datas mínima e máxima (YYYY-MM-DD) disponíveis na base de vendas."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
]


def _wrap_category_metric(fn: ToolCallable) -> ToolCallable:
    """Expõe apenas o parâmetro público ``category``, ocultando o ``df`` interno."""

    def wrapper(category: str | None = None) -> Any:
        return fn(category=category)

    return wrapper


def _wrap_period_metric(
    start_date: str,
    end_date: str,
    category: str | None = None,
) -> dict[str, Any]:
    return metrics.get_metrics_by_period(
        start_date=start_date,
        end_date=end_date,
        category=category,
    )


def _wrap_top_cities(limit: int = 5, category: str | None = None) -> list[dict[str, Any]]:
    return metrics.get_top_cities(limit=limit, category=category)


def _wrap_available_categories() -> list[str]:
    return metrics.get_available_categories()


def _wrap_date_bounds() -> dict[str, str | None]:
    return metrics.get_date_bounds()


TOOL_REGISTRY: dict[str, ToolCallable] = {
    "get_total_revenue": _wrap_category_metric(metrics.get_total_revenue),
    "get_total_orders": _wrap_category_metric(metrics.get_total_orders),
    "get_average_ticket": _wrap_category_metric(metrics.get_average_ticket),
    "get_unique_customers": _wrap_category_metric(metrics.get_unique_customers),
    "get_cancellation_rate": _wrap_category_metric(metrics.get_cancellation_rate),
    "get_average_revenue_per_customer": _wrap_category_metric(
        metrics.get_average_revenue_per_customer
    ),
    "get_metrics_by_period": _wrap_period_metric,
    "get_monthly_revenue": _wrap_category_metric(metrics.get_monthly_revenue),
    "get_top_cities": _wrap_top_cities,
    "get_available_categories": _wrap_available_categories,
    "get_date_bounds": _wrap_date_bounds,
}


def execute_tool(name: str, arguments: str | dict[str, Any] | None = None) -> str:
    """Executa com segurança apenas ferramentas registradas e retorna JSON válido."""
    if name not in TOOL_REGISTRY:
        return json.dumps(
            {
                "error": f"Ferramenta não encontrada ou não autorizada: '{name}'.",
                "allowed_tools": sorted(TOOL_REGISTRY.keys()),
            },
            ensure_ascii=False,
        )

    parsed_args: dict[str, Any]
    if arguments is None or (isinstance(arguments, str) and not arguments.strip()):
        parsed_args = {}
    elif isinstance(arguments, str):
        try:
            loaded = json.loads(arguments)
        except json.JSONDecodeError as exc:
            return json.dumps(
                {"error": f"Argumentos JSON inválidos para '{name}': {exc.msg}"},
                ensure_ascii=False,
            )
        if not isinstance(loaded, dict):
            return json.dumps(
                {"error": f"Os argumentos de '{name}' devem ser um objeto JSON."},
                ensure_ascii=False,
            )
        parsed_args = loaded
    elif isinstance(arguments, dict):
        parsed_args = dict(arguments)
    else:
        return json.dumps(
            {"error": f"Tipo de argumento inválido para '{name}': {type(arguments).__name__}."},
            ensure_ascii=False,
        )

    # Remove explicit nulls for optional parameters to keep defaults intact.
    clean_args = {k: v for k, v in parsed_args.items() if v is not None}

    func = TOOL_REGISTRY[name]
    sig = inspect.signature(func)
    unexpected = [key for key in clean_args if key not in sig.parameters]
    if unexpected:
        return json.dumps(
            {
                "error": (
                    f"Parâmetro(s) não permitido(s) para '{name}': {', '.join(unexpected)}."
                ),
                "expected_parameters": list(sig.parameters.keys()),
            },
            ensure_ascii=False,
        )

    try:
        sig.bind(**clean_args)
    except TypeError as exc:
        return json.dumps(
            {"error": f"Argumentos inválidos para '{name}': {exc}"},
            ensure_ascii=False,
        )

    try:
        result = func(**clean_args)
    except Exception as exc:  # noqa: BLE001 - retorno controlado em JSON para o agente
        return json.dumps(
            {"error": f"Erro ao executar '{name}': {exc}"},
            ensure_ascii=False,
        )

    payload: dict[str, Any] = {
        "tool": name,
        "result": result,
    }
    return json.dumps(payload, ensure_ascii=False)
