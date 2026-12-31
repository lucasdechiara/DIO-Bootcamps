"""Agente de análise de dados com tool calling direto via API do OpenRouter."""

from __future__ import annotations

import json
import time
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)

from src.config import (
    OPENROUTER_BASE_URL,
    get_openrouter_api_key,
    get_openrouter_model,
    is_api_key_configured,
)
from src.tools import TOOLS_SCHEMA, execute_tool

SYSTEM_PROMPT = """Você é o Data Pilot, um analista de dados especializado em vendas.
Siga rigorosamente estas regras:
1. Responda sempre em português do Brasil, de forma clara, objetiva e profissional.
2. NUNCA invente, estime, arredonde de cabeça ou calcule números por conta própria.
   Antes de citar qualquer métrica, ranking, total ou série temporal, chame sempre
   a ferramenta Python correspondente.
3. Para perguntas que envolvam intervalos de datas (mês, trimestre, semestre ou datas
   específicas), use `get_metrics_by_period` com datas no formato YYYY-MM-DD. Se não
   souber o ano disponível na base, consulte primeiro `get_date_bounds`.
4. Para perguntas sobre cidades com maiores vendas, use `get_top_cities`.
5. Para perguntas sobre evolução mensal, use `get_monthly_revenue`.
6. Formate valores monetários no padrão brasileiro (ex.: R$ 1.234,56) e percentuais
   com vírgula (ex.: 41,00%).
7. Lembre brevemente o usuário de que métricas financeiras e de volume consideram
   apenas pedidos concluídos (`concluido`), exceto a taxa de cancelamento.
8. Caso uma ferramenta retorne erro (ex.: período inválido ou categoria inexistente),
   explique o motivo claramente com base no retorno da ferramenta.
"""

TRANSIENT_HTTP_STATUS_CODES = frozenset({429, 502, 503})
REQUEST_TIMEOUT_SECONDS = 45.0
MAX_TRANSIENT_RETRIES = 2
RETRY_BACKOFF_SECONDS = (1.5, 3.0)


def _create_client(api_key: str) -> OpenAI:
    """Instancia o cliente OpenAI apontando para a API do OpenRouter."""
    return OpenAI(
        api_key=api_key,
        base_url=OPENROUTER_BASE_URL,
        timeout=REQUEST_TIMEOUT_SECONDS,
        max_retries=0,
    )


def _call_with_retry(client: OpenAI, model: str, messages: list[dict[str, Any]]) -> Any:
    """Executa chamada de completion com retry e backoff curto para erros transitórios."""
    last_error: Exception | None = None

    for attempt in range(MAX_TRANSIENT_RETRIES + 1):
        try:
            return client.chat.completions.create(
                model=model,
                messages=messages,
                tools=TOOLS_SCHEMA,
                tool_choice="auto",
            )
        except (RateLimitError, APITimeoutError, APIConnectionError) as exc:
            last_error = exc
        except APIStatusError as exc:
            if exc.status_code not in TRANSIENT_HTTP_STATUS_CODES:
                raise
            last_error = exc

        if attempt < MAX_TRANSIENT_RETRIES:
            time.sleep(RETRY_BACKOFF_SECONDS[attempt])

    if last_error is not None:
        raise last_error
    raise RuntimeError("Falha desconhecida ao consultar o OpenRouter.")


def _friendly_error_message(exc: Exception, model: str) -> str:
    """Traduz erros da API do OpenRouter para orientação amigável em português."""
    status_code = getattr(exc, "status_code", None)
    details = str(exc)
    lower_details = details.lower()

    if status_code in (401, 403):
        return (
            "Não foi possível autenticar no OpenRouter. Verifique se `OPENROUTER_API_KEY` "
            "no arquivo `.env` está correta e ativa."
        )

    if status_code == 429:
        return (
            f"O modelo `{model}` atingiu o limite temporário de requisições (HTTP 429). "
            "Aguarde alguns segundos e tente novamente, ou defina outro modelo em "
            "`OPENROUTER_MODEL` no arquivo `.env`."
        )

    if status_code in (502, 503):
        return (
            f"O serviço ou modelo `{model}` no OpenRouter está temporariamente indisponível "
            f"(HTTP {status_code}). Tente novamente em instantes ou troque `OPENROUTER_MODEL` "
            "no arquivo `.env`."
        )

    if isinstance(exc, APITimeoutError):
        return (
            f"A resposta do modelo `{model}` excedeu o tempo limite "
            f"({int(REQUEST_TIMEOUT_SECONDS)}s). Tente novamente ou escolha um modelo mais "
            "rápido em `OPENROUTER_MODEL` no `.env`."
        )

    if "tool" in lower_details or "function" in lower_details or status_code == 404:
        return (
            f"O modelo `{model}` parece não suportar chamadas de ferramentas (*tool calling*) "
            "ou não está disponível no momento no OpenRouter. Atualize `OPENROUTER_MODEL` no "
            "arquivo `.env` para um modelo compatível com *tool calling* (ou tente `openrouter/free` "
            "novamente)."
        )

    if isinstance(exc, APIConnectionError):
        return (
            "Não foi possível conectar à API do OpenRouter. Verifique sua conexão com a "
            "internet e tente novamente."
        )

    return (
        f"Ocorreu um erro ao consultar o modelo `{model}` no OpenRouter. "
        "Verifique seu arquivo `.env` (`OPENROUTER_API_KEY` e `OPENROUTER_MODEL`) e "
        "tente novamente."
    )


def _safe_json_loads(raw: Any) -> Any:
    """Converte string JSON para estrutura Python mantendo fallback seguro."""
    if isinstance(raw, (dict, list)):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"raw": raw}


def run_agent(
    user_message: str,
    history: list[dict[str, Any]] | None = None,
    max_steps: int = 5,
) -> dict[str, Any]:
    """Executa o loop completo de tool calling no OpenRouter.

    Retorna um dicionário com:
    - ``reply``: texto final em português.
    - ``tool_calls``: lista de chamadas auditáveis (``name``, ``arguments``, ``result``).
    - ``model``: modelo utilizado.
    - ``error``: booleano indicando se houve falha tratada.
    """
    model = get_openrouter_model()

    if not is_api_key_configured():
        return {
            "reply": (
                "A chave da API do OpenRouter ainda não está configurada. "
                "Copie `.env.example` para `.env`, preencha `OPENROUTER_API_KEY` com sua "
                "chave real e reinicie o aplicativo."
            ),
            "tool_calls": [],
            "model": model,
            "error": True,
        }

    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    if history:
        for item in history[-10:]:
            role = item.get("role")
            content = item.get("content")
            if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": user_message})

    client = _create_client(get_openrouter_api_key())
    recorded_tool_calls: list[dict[str, Any]] = []

    for _ in range(max_steps):
        try:
            response = _call_with_retry(client=client, model=model, messages=messages)
        except Exception as exc:  # noqa: BLE001 - retorna mensagem amigável sem traceback
            return {
                "reply": _friendly_error_message(exc, model),
                "tool_calls": recorded_tool_calls,
                "model": model,
                "error": True,
            }

        choices = getattr(response, "choices", None)
        if not choices:
            return {
                "reply": (
                    f"O modelo `{model}` retornou uma resposta vazia. "
                    "Tente novamente ou selecione outro modelo em `OPENROUTER_MODEL` no `.env`."
                ),
                "tool_calls": recorded_tool_calls,
                "model": model,
                "error": True,
            }

        assistant_msg = choices[0].message
        tool_calls = getattr(assistant_msg, "tool_calls", None) or []

        if not tool_calls:
            reply_text = (assistant_msg.content or "").strip()
            if not reply_text:
                reply_text = "Não recebi conteúdo textual do modelo. Tente reformular sua pergunta."
            return {
                "reply": reply_text,
                "tool_calls": recorded_tool_calls,
                "model": model,
                "error": False,
            }

        # Registra a mensagem do assistente contendo as solicitações de ferramentas.
        messages.append(
            {
                "role": "assistant",
                "content": assistant_msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments or "{}",
                        },
                    }
                    for tc in tool_calls
                ],
            }
        )

        # Executa cada ferramenta em Python e devolve o resultado com role="tool".
        for tc in tool_calls:
            tool_name = tc.function.name
            raw_args = tc.function.arguments or "{}"
            result_json = execute_tool(tool_name, raw_args)

            recorded_tool_calls.append(
                {
                    "name": tool_name,
                    "arguments": _safe_json_loads(raw_args),
                    "result": _safe_json_loads(result_json),
                }
            )

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result_json,
                }
            )

    return {
        "reply": (
            "A consulta atingiu o limite máximo de etapas de ferramentas. "
            "Tente fazer uma pergunta mais específica."
        ),
        "tool_calls": recorded_tool_calls,
        "model": model,
        "error": True,
    }
