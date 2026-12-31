"""Preparação, padronização, gravação e leitura do dataset de vendas.

Critérios de padronização da coluna ``status``:
- Remove espaços extras, converte para minúsculas e remove acentos.
- Mapeia variações de conclusão (``concluido``, ``concluído``, ``concluidos``,
  ``finalizado``, ``completo``) para ``"concluido"``.
- Mapeia variações de cancelamento (``cancelado``, ``cancelados``) para
  ``"cancelado"``.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    CANCELLED_STATUS,
    CLEAN_CSV_DECIMAL,
    CLEAN_CSV_SEP,
    COMPLETED_STATUS,
    CSV_ENCODING,
    PROCESSED_DATA_PATH,
    RAW_CSV_DECIMAL,
    RAW_CSV_SEP,
    RAW_DATA_PATH,
)

logger = logging.getLogger(__name__)

EXPECTED_COLUMNS: tuple[str, ...] = (
    "pedido_id",
    "data",
    "produto",
    "categoria",
    "cliente_id",
    "cidade",
    "canal",
    "quantidade",
    "preco_unitario",
    "status",
)

TEXT_COLUMNS: tuple[str, ...] = (
    "pedido_id",
    "produto",
    "categoria",
    "cliente_id",
    "cidade",
    "canal",
    "status",
)

CRITICAL_COLUMNS: tuple[str, ...] = (
    "pedido_id",
    "data",
    "categoria",
    "cliente_id",
    "cidade",
    "quantidade",
    "preco_unitario",
    "status",
)

_STATUS_MAP: dict[str, str] = {
    "concluido": COMPLETED_STATUS,
    "concluidos": COMPLETED_STATUS,
    "finalizado": COMPLETED_STATUS,
    "completo": COMPLETED_STATUS,
    "cancelado": CANCELLED_STATUS,
    "cancelados": CANCELLED_STATUS,
}


def _strip_accents(text: str) -> str:
    """Remove acentos mantendo apenas caracteres ASCII base."""
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def _normalize_whitespace(value: Any) -> Any:
    """Remove espaços nas pontas e colapsa múltiplos espaços internos."""
    if pd.isna(value):
        return value
    return re.sub(r"\s+", " ", str(value).strip())


def normalize_status(value: Any) -> str | None:
    """Padroniza o status do pedido para valores canônicos em minúsculas."""
    if pd.isna(value):
        return None
    cleaned = _strip_accents(str(value).strip().lower())
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        return None
    return _STATUS_MAP.get(cleaned, cleaned)


def clean_sales_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Limpa e padroniza o DataFrame bruto de vendas.

    Retorna uma tupla ``(df_limpo, relatorio_qualidade)``.
    """
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Colunas obrigatórias ausentes no arquivo bruto: {', '.join(missing_cols)}"
        )

    cleaned = df.copy()
    raw_rows = int(len(cleaned))
    null_cells_found = int(cleaned[list(EXPECTED_COLUMNS)].isna().sum().sum())

    # Normaliza espaços em branco em todas as colunas textuais.
    for col in TEXT_COLUMNS:
        cleaned[col] = cleaned[col].map(_normalize_whitespace)
        cleaned[col] = cleaned[col].replace({"": pd.NA})

    # Conversão de tipos.
    cleaned["data"] = pd.to_datetime(cleaned["data"], errors="coerce")
    cleaned["quantidade"] = pd.to_numeric(cleaned["quantidade"], errors="coerce")
    cleaned["preco_unitario"] = pd.to_numeric(cleaned["preco_unitario"], errors="coerce")
    cleaned["status"] = cleaned["status"].map(normalize_status)

    # Remove linhas com nulos em colunas críticas ou valores numéricos inválidos.
    rows_before_null_drop = len(cleaned)
    cleaned = cleaned.dropna(subset=list(CRITICAL_COLUMNS))
    cleaned = cleaned[(cleaned["quantidade"] > 0) & (cleaned["preco_unitario"] >= 0)]
    null_or_invalid_rows_removed = int(rows_before_null_drop - len(cleaned))

    # Remove duplicados exatos e IDs de pedido repetidos (mantendo a primeira ocorrência).
    rows_before_exact_dup = len(cleaned)
    cleaned = cleaned.drop_duplicates(keep="first")
    duplicate_rows_removed = int(rows_before_exact_dup - len(cleaned))

    rows_before_id_dup = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=["pedido_id"], keep="first")
    duplicate_order_ids_removed = int(rows_before_id_dup - len(cleaned))

    # Ajusta tipos finais e cria/recalcula a coluna receita.
    cleaned["quantidade"] = cleaned["quantidade"].astype(int)
    cleaned["preco_unitario"] = cleaned["preco_unitario"].astype(float).round(2)
    cleaned["receita"] = (cleaned["quantidade"] * cleaned["preco_unitario"]).round(2)

    ordered_cols = [*EXPECTED_COLUMNS, "receita"]
    cleaned = (
        cleaned[ordered_cols]
        .sort_values(by=["data", "pedido_id"], ascending=[True, True])
        .reset_index(drop=True)
    )

    status_counts = {
        str(k): int(v) for k, v in cleaned["status"].value_counts().sort_index().items()
    }

    report: dict[str, Any] = {
        "raw_rows": raw_rows,
        "null_cells_found": null_cells_found,
        "null_or_invalid_rows_removed": null_or_invalid_rows_removed,
        "duplicate_rows_removed": duplicate_rows_removed,
        "duplicate_order_ids_removed": duplicate_order_ids_removed,
        "clean_rows": int(len(cleaned)),
        "status_distribution": status_counts,
    }
    return cleaned, report


def prepare_sales_data(
    raw_path: Path = RAW_DATA_PATH,
    processed_path: Path = PROCESSED_DATA_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Lê o CSV bruto, aplica limpeza e salva o CSV limpo com sep=';' e decimal=','."""
    raw_path = Path(raw_path)
    processed_path = Path(processed_path)

    if not raw_path.exists():
        raise FileNotFoundError(
            f"Arquivo bruto não encontrado em: {raw_path}. "
            "Verifique se sales.csv está em data/raw/sales.csv."
        )

    raw_df = pd.read_csv(
        raw_path,
        sep=RAW_CSV_SEP,
        decimal=RAW_CSV_DECIMAL,
        encoding=CSV_ENCODING,
    )

    clean_df, report = clean_sales_data(raw_df)

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    to_save = clean_df.copy()
    to_save["data"] = to_save["data"].dt.strftime("%Y-%m-%d")

    to_save.to_csv(
        processed_path,
        sep=CLEAN_CSV_SEP,
        decimal=CLEAN_CSV_DECIMAL,
        index=False,
        encoding=CSV_ENCODING,
    )

    logger.info("Base limpa gerada em %s (%d linhas).", processed_path, len(clean_df))
    return clean_df, report


def load_clean_data(
    processed_path: Path = PROCESSED_DATA_PATH,
    auto_generate: bool = False,
) -> pd.DataFrame:
    """Lê o arquivo limpo usando obrigatoriamente sep=';', decimal=',' e parse de datas."""
    processed_path = Path(processed_path)

    if not processed_path.exists():
        if auto_generate:
            prepare_sales_data(processed_path=processed_path)
        else:
            raise FileNotFoundError(
                f"Arquivo processado não encontrado em: {processed_path}. "
                "Execute 'python -m src.data_prep' para gerá-lo."
            )

    df = pd.read_csv(
        processed_path,
        sep=CLEAN_CSV_SEP,
        decimal=CLEAN_CSV_DECIMAL,
        encoding=CSV_ENCODING,
        parse_dates=["data"],
    )

    df["quantidade"] = df["quantidade"].astype(int)
    df["preco_unitario"] = df["preco_unitario"].astype(float)
    df["receita"] = df["receita"].astype(float)
    df["status"] = df["status"].astype(str)
    return df


def main() -> None:
    """Executa a preparação de dados pela linha de comando."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    _, report = prepare_sales_data()
    print("Preparação concluída com sucesso!")
    print(f"- Arquivo bruto: {RAW_DATA_PATH}")
    print(f"- Arquivo limpo: {PROCESSED_DATA_PATH} (sep=';', decimal=',', encoding='utf-8')")
    print(f"- Linhas brutas: {report['raw_rows']}")
    print(f"- Células nulas encontradas: {report['null_cells_found']}")
    print(f"- Linhas removidas (nulos/inválidos): {report['null_or_invalid_rows_removed']}")
    print(f"- Duplicados exatos removidos: {report['duplicate_rows_removed']}")
    print(f"- IDs de pedido duplicados removidos: {report['duplicate_order_ids_removed']}")
    print(f"- Linhas válidas finais: {report['clean_rows']}")
    print(f"- Distribuição de status padronizada: {report['status_distribution']}")


if __name__ == "__main__":
    main()
