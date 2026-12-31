"""Funções puras de métricas e agregações (fonte única de verdade).

Regra de negócio:
- Todas as métricas financeiras e de volume consideram apenas pedidos com
  ``status == "concluido"``.
- A taxa de cancelamento mede pedidos ``"cancelado"`` sobre o total de pedidos
  válidos (``concluido + cancelado``).
- Todas as funções retornam apenas tipos nativos Python para serialização JSON
  segura nas ferramentas do agente.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from src.config import CANCELLED_STATUS, COMPLETED_STATUS
from src.data_prep import load_clean_data


def _get_df(df: pd.DataFrame | None) -> pd.DataFrame:
    """Usa o DataFrame recebido ou carrega o CSV limpo oficial."""
    return load_clean_data() if df is None else df


def _filter_by_category(df: pd.DataFrame, category: str | None) -> pd.DataFrame:
    """Filtra por categoria de forma insensível a maiúsculas/minúsculas."""
    if category is None:
        return df
    cleaned = category.strip()
    if not cleaned or cleaned.lower() == "todas":
        return df
    mask = df["categoria"].astype(str).str.strip().str.lower() == cleaned.lower()
    return df.loc[mask]


def _get_valid_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Seleciona pedidos válidos (concluídos ou cancelados)."""
    valid_statuses = {COMPLETED_STATUS, CANCELLED_STATUS}
    return df.loc[df["status"].isin(valid_statuses)]


def _get_completed_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Seleciona apenas pedidos concluídos."""
    return df.loc[df["status"] == COMPLETED_STATUS]


def _parse_iso_date(date_str: str) -> datetime:
    """Valida e converte uma data estritamente no formato YYYY-MM-DD."""
    if not isinstance(date_str, str):
        raise ValueError("A data deve ser uma string no formato YYYY-MM-DD.")
    cleaned = date_str.strip()
    return datetime.strptime(cleaned, "%Y-%m-%d")


def get_available_categories(df: pd.DataFrame | None = None) -> list[str]:
    """Retorna a lista ordenada de categorias disponíveis no dataset."""
    data = _get_df(df)
    categories = sorted(data["categoria"].dropna().astype(str).unique().tolist())
    return [str(cat) for cat in categories]


def get_date_bounds(df: pd.DataFrame | None = None) -> dict[str, str | None]:
    """Retorna as datas mínima e máxima disponíveis no dataset (YYYY-MM-DD)."""
    data = _get_df(df)
    if data.empty or data["data"].dropna().empty:
        return {"min_date": None, "max_date": None}
    min_dt = pd.to_datetime(data["data"]).min()
    max_dt = pd.to_datetime(data["data"]).max()
    return {
        "min_date": min_dt.strftime("%Y-%m-%d"),
        "max_date": max_dt.strftime("%Y-%m-%d"),
    }


def get_total_revenue(
    category: str | None = None,
    df: pd.DataFrame | None = None,
) -> float:
    """Calcula a receita total considerando apenas pedidos concluídos."""
    data = _filter_by_category(_get_df(df), category)
    completed = _get_completed_orders(data)
    if completed.empty:
        return 0.0
    return round(float(completed["receita"].sum()), 2)


def get_total_orders(
    category: str | None = None,
    df: pd.DataFrame | None = None,
) -> int:
    """Retorna a quantidade de pedidos concluídos."""
    data = _filter_by_category(_get_df(df), category)
    completed = _get_completed_orders(data)
    return int(completed["pedido_id"].nunique())


def get_average_ticket(
    category: str | None = None,
    df: pd.DataFrame | None = None,
) -> float:
    """Calcula o ticket médio (receita total / pedidos concluídos)."""
    total_orders = get_total_orders(category=category, df=df)
    if total_orders == 0:
        return 0.0
    total_revenue = get_total_revenue(category=category, df=df)
    return round(float(total_revenue / total_orders), 2)


def get_unique_customers(
    category: str | None = None,
    df: pd.DataFrame | None = None,
) -> int:
    """Retorna a quantidade de clientes únicos com pedidos concluídos."""
    data = _filter_by_category(_get_df(df), category)
    completed = _get_completed_orders(data)
    return int(completed["cliente_id"].nunique())


def get_cancellation_rate(
    category: str | None = None,
    df: pd.DataFrame | None = None,
) -> float:
    """Calcula a taxa de cancelamento em % sobre o total de pedidos válidos."""
    data = _filter_by_category(_get_df(df), category)
    valid = _get_valid_orders(data)
    total_valid = int(valid["pedido_id"].nunique())
    if total_valid == 0:
        return 0.0
    cancelled = int(valid.loc[valid["status"] == CANCELLED_STATUS, "pedido_id"].nunique())
    return round(float((cancelled / total_valid) * 100.0), 2)


def get_average_revenue_per_customer(
    category: str | None = None,
    df: pd.DataFrame | None = None,
) -> float:
    """Calcula a receita média por cliente único considerando pedidos concluídos."""
    unique_customers = get_unique_customers(category=category, df=df)
    if unique_customers == 0:
        return 0.0
    total_revenue = get_total_revenue(category=category, df=df)
    return round(float(total_revenue / unique_customers), 2)


def get_metrics_by_period(
    start_date: str,
    end_date: str,
    category: str | None = None,
    df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Calcula todas as métricas principais dentro de um intervalo de datas inclusivo.

    Valida formato ``YYYY-MM-DD``, ordem das datas e existência de registros.
    Retorna erro estruturado legível caso o intervalo seja inválido ou vazio.
    """
    try:
        start_dt = _parse_iso_date(start_date)
    except ValueError:
        return {
            "error": (
                f"Data inicial inválida: '{start_date}'. "
                "Use o formato YYYY-MM-DD (ex.: 2025-07-01)."
            ),
            "start_date": start_date,
            "end_date": end_date,
            "category": category,
        }

    try:
        end_dt = _parse_iso_date(end_date)
    except ValueError:
        return {
            "error": (
                f"Data final inválida: '{end_date}'. "
                "Use o formato YYYY-MM-DD (ex.: 2025-09-30)."
            ),
            "start_date": start_date,
            "end_date": end_date,
            "category": category,
        }

    if start_dt > end_dt:
        return {
            "error": (
                f"Intervalo inválido: a data inicial ({start_date.strip()}) é posterior "
                f"à data final ({end_date.strip()})."
            ),
            "start_date": start_date.strip(),
            "end_date": end_date.strip(),
            "category": category,
        }

    base_df = _get_df(df)
    available_categories = get_available_categories(df=base_df)
    date_bounds = get_date_bounds(df=base_df)

    # Valida categoria explícita antes de filtrar.
    normalized_category_label = "Todas"
    if category is not None and category.strip() and category.strip().lower() != "todas":
        matched = [
            cat for cat in available_categories if cat.lower() == category.strip().lower()
        ]
        if not matched:
            return {
                "error": (
                    f"Categoria não encontrada: '{category}'. "
                    f"Categorias disponíveis: {', '.join(available_categories)}."
                ),
                "available_categories": available_categories,
                "start_date": start_dt.strftime("%Y-%m-%d"),
                "end_date": end_dt.strftime("%Y-%m-%d"),
            }
        normalized_category_label = matched[0]
        base_df = _filter_by_category(base_df, normalized_category_label)

    period_mask = (pd.to_datetime(base_df["data"]) >= start_dt) & (
        pd.to_datetime(base_df["data"]) <= end_dt
    )
    filtered = base_df.loc[period_mask]

    if filtered.empty:
        return {
            "error": (
                f"Nenhum registro encontrado entre {start_dt.strftime('%Y-%m-%d')} e "
                f"{end_dt.strftime('%Y-%m-%d')} para a categoria '{normalized_category_label}'."
            ),
            "start_date": start_dt.strftime("%Y-%m-%d"),
            "end_date": end_dt.strftime("%Y-%m-%d"),
            "category": normalized_category_label,
            "available_date_bounds": date_bounds,
        }

    valid = _get_valid_orders(filtered)
    cancelled_orders = int(
        valid.loc[valid["status"] == CANCELLED_STATUS, "pedido_id"].nunique()
    )
    total_valid_orders = int(valid["pedido_id"].nunique())

    return {
        "start_date": start_dt.strftime("%Y-%m-%d"),
        "end_date": end_dt.strftime("%Y-%m-%d"),
        "category": normalized_category_label,
        "total_revenue": get_total_revenue(df=filtered),
        "total_orders": get_total_orders(df=filtered),
        "average_ticket": get_average_ticket(df=filtered),
        "unique_customers": get_unique_customers(df=filtered),
        "cancellation_rate": get_cancellation_rate(df=filtered),
        "average_revenue_per_customer": get_average_revenue_per_customer(df=filtered),
        "total_valid_orders": total_valid_orders,
        "cancelled_orders": cancelled_orders,
    }


def get_monthly_revenue(
    category: str | None = None,
    df: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """Retorna a série mensal de receita e pedidos (apenas pedidos concluídos)."""
    data = _filter_by_category(_get_df(df), category)
    completed = _get_completed_orders(data).copy()
    if completed.empty:
        return []

    completed["mes"] = pd.to_datetime(completed["data"]).dt.strftime("%Y-%m")
    grouped = (
        completed.groupby("mes", as_index=False)
        .agg(receita=("receita", "sum"), pedidos=("pedido_id", "nunique"))
        .sort_values("mes", ascending=True)
    )

    return [
        {
            "mes": str(row["mes"]),
            "receita": round(float(row["receita"]), 2),
            "pedidos": int(row["pedidos"]),
        }
        for row in grouped.to_dict(orient="records")
    ]


def get_top_cities(
    limit: int = 5,
    category: str | None = None,
    df: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """Retorna o ranking das cidades com maior receita (apenas pedidos concluídos)."""
    safe_limit = max(1, int(limit))
    data = _filter_by_category(_get_df(df), category)
    completed = _get_completed_orders(data)
    if completed.empty:
        return []

    grouped = (
        completed.groupby("cidade", as_index=False)
        .agg(receita=("receita", "sum"), pedidos=("pedido_id", "nunique"))
        .sort_values(by=["receita", "cidade"], ascending=[False, True])
        .head(safe_limit)
    )

    return [
        {
            "cidade": str(row["cidade"]),
            "receita": round(float(row["receita"]), 2),
            "pedidos": int(row["pedidos"]),
        }
        for row in grouped.to_dict(orient="records")
    ]
