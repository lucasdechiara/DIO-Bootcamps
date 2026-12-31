"""Configurações centrais do projeto Data Pilot."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_PATH: Path = DATA_DIR / "raw" / "sales.csv"
PROCESSED_DATA_PATH: Path = DATA_DIR / "processed" / "sales_clean.csv"
ENV_PATH: Path = BASE_DIR / ".env"

# Carrega variáveis locais do arquivo .env (sem sobrescrever variáveis já definidas no ambiente).
load_dotenv(dotenv_path=ENV_PATH, override=False)

# Configurações do OpenRouter (API compatível com SDK openai).
OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MODEL: str = "openrouter/free"
PLACEHOLDER_API_KEYS: frozenset[str] = frozenset(
    {
        "",
        "sua_chave_openrouter_aqui",
        "your_openrouter_api_key_here",
        "sk-or-v1-...",
    }
)

# Padrões de persistência do CSV limpo (compatível com Excel/pt-BR).
RAW_CSV_SEP: str = ","
RAW_CSV_DECIMAL: str = "."
CLEAN_CSV_SEP: str = ";"
CLEAN_CSV_DECIMAL: str = ","
CSV_ENCODING: str = "utf-8"

# Valores canônicos da coluna status após padronização.
COMPLETED_STATUS: str = "concluido"
CANCELLED_STATUS: str = "cancelado"


def get_openrouter_api_key() -> str:
    """Retorna a chave OpenRouter configurada no ambiente/.env."""
    return os.getenv("OPENROUTER_API_KEY", "").strip()


def get_openrouter_model() -> str:
    """Retorna o modelo OpenRouter configurado ou o padrão gratuito."""
    model = os.getenv("OPENROUTER_MODEL", "").strip()
    return model or DEFAULT_OPENROUTER_MODEL


def is_api_key_configured() -> bool:
    """Indica se há uma chave OpenRouter real configurada."""
    key = get_openrouter_api_key()
    return bool(key) and key.lower() not in PLACEHOLDER_API_KEYS
