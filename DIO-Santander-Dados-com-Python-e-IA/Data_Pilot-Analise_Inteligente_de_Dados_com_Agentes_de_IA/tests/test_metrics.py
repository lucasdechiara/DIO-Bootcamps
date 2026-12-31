"""Testes unitários e de consistência do projeto Data Pilot."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.config import PROCESSED_DATA_PATH
from src.data_prep import load_clean_data, prepare_sales_data
from src.metrics import (
    get_available_categories,
    get_average_revenue_per_customer,
    get_average_ticket,
    get_cancellation_rate,
    get_date_bounds,
    get_metrics_by_period,
    get_monthly_revenue,
    get_top_cities,
    get_total_orders,
    get_total_revenue,
    get_unique_customers,
)
from src.tools import TOOL_REGISTRY, TOOLS_SCHEMA, execute_tool


@pytest.fixture
def synthetic_clean_df() -> pd.DataFrame:
    """Base sintética pequena com resultados conhecidos para validação exata."""
    return pd.DataFrame(
        [
            {
                "pedido_id": "P1",
                "data": pd.Timestamp("2025-01-10"),
                "produto": "Notebook",
                "categoria": "Eletrônicos",
                "cliente_id": "C1",
                "cidade": "São Paulo",
                "canal": "site",
                "quantidade": 2,
                "preco_unitario": 100.00,
                "status": "concluido",
                "receita": 200.00,
            },
            {
                "pedido_id": "P2",
                "data": pd.Timestamp("2025-01-20"),
                "produto": "Mouse",
                "categoria": "Acessórios",
                "cliente_id": "C1",
                "cidade": "Rio de Janeiro",
                "canal": "app",
                "quantidade": 1,
                "preco_unitario": 50.00,
                "status": "concluido",
                "receita": 50.00,
            },
            {
                "pedido_id": "P3",
                "data": pd.Timestamp("2025-02-05"),
                "produto": "Teclado",
                "categoria": "Acessórios",
                "cliente_id": "C2",
                "cidade": "São Paulo",
                "canal": "loja física",
                "quantidade": 3,
                "preco_unitario": 50.00,
                "status": "concluido",
                "receita": 150.00,
            },
            {
                "pedido_id": "P4",
                "data": pd.Timestamp("2025-02-12"),
                "produto": "Headset",
                "categoria": "Acessórios",
                "cliente_id": "C3",
                "cidade": "Curitiba",
                "canal": "marketplace",
                "quantidade": 1,
                "preco_unitario": 999.00,
                "status": "cancelado",
                "receita": 999.00,
            },
        ]
    )


def test_prepare_and_load_csv_semicolon_comma(tmp_path: Path) -> None:
    """Valida limpeza, normalização, remoção de duplicados/nulos e leitura (; e ,)."""
    raw_file = tmp_path / "raw_sales.csv"
    clean_file = tmp_path / "sales_clean.csv"

    raw_csv = "\n".join(
        [
            "pedido_id,data,produto,categoria,cliente_id,cidade,canal,quantidade,preco_unitario,status",
            "PED-1,2025-03-01,Mouse,Acessórios,C1,São Paulo,site,2,100.50,CONCLUIDO",
            "PED-1,2025-03-01,Mouse,Acessórios,C1,São Paulo,site,2,100.50,CONCLUIDO",
            "PED-2,2025-03-02,Cadeira,Móveis,C2,Curitiba,app,1,250.25,Cancelado",
            "PED-3,2025-03-03,Teclado,Acessórios,C3,Recife,site,3,80.00,Concluído",
            "PED-4,,Monitor,Eletrônicos,C4,Manaus,site,1,900.00,concluido",
            "PED-5,2025-03-05,Webcam,Acessórios,C5,Brasília,site,1,150.00,concluido",
            "PED-5,2025-03-06,Webcam,Acessórios,C5,Brasília,site,2,150.00,concluido",
        ]
    )
    raw_file.write_text(raw_csv, encoding="utf-8")

    clean_df, report = prepare_sales_data(raw_path=raw_file, processed_path=clean_file)

    assert clean_file.exists()
    raw_clean_text = clean_file.read_text(encoding="utf-8")
    assert ";" in raw_clean_text
    assert "100,5" in raw_clean_text or "100,50" in raw_clean_text
    assert "201,0" in raw_clean_text or "201,00" in raw_clean_text

    assert report["raw_rows"] == 7
    assert report["null_or_invalid_rows_removed"] == 1
    assert report["duplicate_rows_removed"] == 1
    assert report["duplicate_order_ids_removed"] == 1
    assert report["clean_rows"] == 4
    assert report["status_distribution"] == {"cancelado": 1, "concluido": 3}

    reloaded = load_clean_data(processed_path=clean_file)
    assert pd.api.types.is_datetime64_any_dtype(reloaded["data"])
    assert len(reloaded) == len(clean_df) == 4
    assert set(reloaded["status"].unique()) == {"concluido", "cancelado"}
    assert reloaded.loc[reloaded["pedido_id"] == "PED-1", "receita"].iloc[0] == 201.00
    assert reloaded.loc[reloaded["pedido_id"] == "PED-3", "receita"].iloc[0] == 240.00


def test_metrics_on_synthetic_data(synthetic_clean_df: pd.DataFrame) -> None:
    """Confere cálculo exato e tipos nativos Python sobre base sintética."""
    revenue = get_total_revenue(df=synthetic_clean_df)
    orders = get_total_orders(df=synthetic_clean_df)
    ticket = get_average_ticket(df=synthetic_clean_df)
    customers = get_unique_customers(df=synthetic_clean_df)
    cancel_rate = get_cancellation_rate(df=synthetic_clean_df)
    rev_per_customer = get_average_revenue_per_customer(df=synthetic_clean_df)

    assert revenue == 400.00 and type(revenue) is float
    assert orders == 3 and type(orders) is int
    assert ticket == 133.33 and type(ticket) is float
    assert customers == 2 and type(customers) is int
    assert cancel_rate == 25.00 and type(cancel_rate) is float
    assert rev_per_customer == 200.00 and type(rev_per_customer) is float

    # Filtro por categoria Acessórios (P2=50, P3=150 concluídos; P4 cancelado)
    assert get_total_revenue(category="Acessórios", df=synthetic_clean_df) == 200.00
    assert get_total_orders(category="Acessórios", df=synthetic_clean_df) == 2
    assert get_average_ticket(category="Acessórios", df=synthetic_clean_df) == 100.00
    assert get_unique_customers(category="Acessórios", df=synthetic_clean_df) == 2
    assert get_cancellation_rate(category="Acessórios", df=synthetic_clean_df) == 33.33
    assert get_average_revenue_per_customer(category="Acessórios", df=synthetic_clean_df) == 100.00

    # Séries
    monthly = get_monthly_revenue(df=synthetic_clean_df)
    assert monthly == [
        {"mes": "2025-01", "receita": 250.0, "pedidos": 2},
        {"mes": "2025-02", "receita": 150.0, "pedidos": 1},
    ]

    top_cities = get_top_cities(limit=5, df=synthetic_clean_df)
    assert top_cities == [
        {"cidade": "São Paulo", "receita": 350.0, "pedidos": 2},
        {"cidade": "Rio de Janeiro", "receita": 50.0, "pedidos": 1},
    ]

    assert get_available_categories(df=synthetic_clean_df) == ["Acessórios", "Eletrônicos"]
    assert get_date_bounds(df=synthetic_clean_df) == {
        "min_date": "2025-01-10",
        "max_date": "2025-02-12",
    }


def test_metrics_by_period_validation(synthetic_clean_df: pd.DataFrame) -> None:
    """Valida retorno correto e erros estruturados em get_metrics_by_period."""
    jan = get_metrics_by_period("2025-01-01", "2025-01-31", df=synthetic_clean_df)
    assert "error" not in jan
    assert jan["total_revenue"] == 250.00
    assert jan["total_orders"] == 2
    assert jan["cancellation_rate"] == 0.0

    bad_start = get_metrics_by_period("01/01/2025", "2025-01-31", df=synthetic_clean_df)
    assert "error" in bad_start

    bad_end = get_metrics_by_period("2025-01-01", "2025-13-40", df=synthetic_clean_df)
    assert "error" in bad_end

    inverted = get_metrics_by_period("2025-02-20", "2025-01-01", df=synthetic_clean_df)
    assert "error" in inverted

    empty = get_metrics_by_period("2024-01-01", "2024-01-31", df=synthetic_clean_df)
    assert "error" in empty

    unknown_cat = get_metrics_by_period(
        "2025-01-01", "2025-02-28", category="Inexistente", df=synthetic_clean_df
    )
    assert "error" in unknown_cat
    assert "available_categories" in unknown_cat


def test_real_processed_dataset_consistency() -> None:
    """Garante consistência entre todas as métricas sobre o sales_clean.csv real."""
    assert PROCESSED_DATA_PATH.exists(), "Execute 'python -m src.data_prep' antes dos testes."
    df = load_clean_data(PROCESSED_DATA_PATH)

    assert len(df) > 0
    assert set(df["status"].unique()).issubset({"concluido", "cancelado"})

    revenue = get_total_revenue(df=df)
    orders = get_total_orders(df=df)
    ticket = get_average_ticket(df=df)
    customers = get_unique_customers(df=df)
    rev_per_customer = get_average_revenue_per_customer(df=df)
    cancel_rate = get_cancellation_rate(df=df)

    assert orders > 0
    assert customers > 0
    assert 0.0 <= cancel_rate <= 100.0
    assert ticket == round(revenue / orders, 2)
    assert rev_per_customer == round(revenue / customers, 2)

    monthly = get_monthly_revenue(df=df)
    assert round(sum(item["receita"] for item in monthly), 2) == revenue
    assert sum(item["pedidos"] for item in monthly) == orders

    top_cities = get_top_cities(limit=5, df=df)
    assert 1 <= len(top_cities) <= 5
    revenues_desc = [item["receita"] for item in top_cities]
    assert revenues_desc == sorted(revenues_desc, reverse=True)

    bounds = get_date_bounds(df=df)
    full_period = get_metrics_by_period(bounds["min_date"], bounds["max_date"], df=df)
    assert "error" not in full_period
    assert full_period["total_revenue"] == revenue
    assert full_period["total_orders"] == orders
    assert full_period["cancellation_rate"] == cancel_rate
    assert full_period["average_revenue_per_customer"] == rev_per_customer


def test_execute_tool_security_and_schema_alignment() -> None:
    """Garante que apenas ferramentas registradas executem e que schemas batam com o registro."""
    schema_names = {entry["function"]["name"] for entry in TOOLS_SCHEMA}
    assert schema_names == set(TOOL_REGISTRY.keys())

    # Ferramenta inexistente
    unknown = json.loads(execute_tool("drop_database", {}))
    assert "error" in unknown

    # Parâmetro inesperado/não autorizado (ex.: tentativa de injetar df)
    bad_param = json.loads(execute_tool("get_total_revenue", {"df": "fake"}))
    assert "error" in bad_param

    # JSON malformado
    bad_json = json.loads(execute_tool("get_total_revenue", "{invalid"))
    assert "error" in bad_json

    # Chamada válida
    valid = json.loads(execute_tool("get_top_cities", json.dumps({"limit": 5})))
    assert valid["tool"] == "get_top_cities"
    assert isinstance(valid["result"], list)
    assert len(valid["result"]) == 5
