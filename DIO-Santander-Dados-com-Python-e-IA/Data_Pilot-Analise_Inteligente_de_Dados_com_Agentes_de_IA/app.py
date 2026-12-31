"""Interface Streamlit do projeto Data Pilot — Análise Inteligente de Dados."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.agent import run_agent
from src.config import get_openrouter_model, is_api_key_configured
from src.data_prep import load_clean_data
from src.metrics import (
    get_available_categories,
    get_average_revenue_per_customer,
    get_average_ticket,
    get_cancellation_rate,
    get_date_bounds,
    get_monthly_revenue,
    get_top_cities,
    get_total_orders,
    get_total_revenue,
    get_unique_customers,
)

st.set_page_config(
    page_title="Data Pilot — Análise Inteligente de Dados",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

MONTH_LABELS_PT: dict[str, str] = {
    "01": "Jan",
    "02": "Fev",
    "03": "Mar",
    "04": "Abr",
    "05": "Mai",
    "06": "Jun",
    "07": "Jul",
    "08": "Ago",
    "09": "Set",
    "10": "Out",
    "11": "Nov",
    "12": "Dez",
}

EXAMPLE_QUESTIONS: tuple[str, ...] = (
    "Qual foi a receita total e o ticket médio?",
    "Qual foi o desempenho entre 2025-07-01 e 2025-09-30?",
    "Quais são as Top 5 cidades que mais vendem?",
    "Qual a taxa de cancelamento e a receita média por cliente na categoria Eletrônicos?",
)


def format_brl(value: float) -> str:
    """Formata valor numérico no padrão monetário brasileiro (R$ 1.234,56)."""
    formatted = f"{value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"R$ {formatted}"


def format_int_br(value: int) -> str:
    """Formata inteiro com separador de milhar brasileiro."""
    return f"{int(value):,}".replace(",", ".")


def format_percent_br(value: float) -> str:
    """Formata percentual com vírgula no padrão brasileiro."""
    return f"{value:,.2f}%".replace(",", "X").replace(".", ",").replace("X", ".")


def format_month_label(ym: str) -> str:
    """Converte 'YYYY-MM' em rótulo curto em português (ex.: 'Jan/2025')."""
    year, month = ym.split("-")
    return f"{MONTH_LABELS_PT.get(month, month)}/{year}"


@st.cache_data(show_spinner="Carregando base de vendas tratada...")
def get_sales_data() -> pd.DataFrame:
    """Carrega o CSV limpo oficial com cache (gera automaticamente se ausente)."""
    return load_clean_data(auto_generate=True)


def render_monthly_revenue_chart(monthly_data: list[dict[str, object]]) -> None:
    """Renderiza o gráfico interativo Plotly de receita mensal."""
    st.subheader("Receita por Mês")
    if not monthly_data:
        st.info("Sem pedidos concluídos para exibir a evolução mensal.")
        return

    labels = [format_month_label(str(row["mes"])) for row in monthly_data]
    revenues = [float(row["receita"]) for row in monthly_data]
    orders = [int(row["pedidos"]) for row in monthly_data]
    formatted_revenues = [format_brl(val) for val in revenues]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=revenues,
                text=formatted_revenues,
                textposition="outside",
                marker_color="#1F6FEB",
                customdata=list(zip(formatted_revenues, orders)),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Receita: %{customdata[0]}<br>"
                    "Pedidos concluídos: %{customdata[1]}"
                    "<extra></extra>"
                ),
            )
        ]
    )
    fig.update_layout(
        height=400,
        margin=dict(l=20, r=20, t=35, b=20),
        yaxis_title="Receita (R$)",
        xaxis_title="Mês",
        yaxis=dict(tickprefix="R$ ", separatethousands=True),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        uniformtext_minsize=8,
        uniformtext_mode="hide",
    )
    st.plotly_chart(fig, use_container_width=True)


def render_top_cities_chart(cities_data: list[dict[str, object]]) -> None:
    """Renderiza o gráfico horizontal Plotly das Top 5 cidades que mais vendem."""
    st.subheader("Top 5 Cidades que Mais Vendem")
    if not cities_data:
        st.info("Sem pedidos concluídos para exibir o ranking de cidades.")
        return

    # Inverte a ordem para que a cidade líder apareça no topo das barras horizontais.
    ordered = list(reversed(cities_data))
    cities = [str(row["cidade"]) for row in ordered]
    revenues = [float(row["receita"]) for row in ordered]
    orders = [int(row["pedidos"]) for row in ordered]
    formatted_revenues = [format_brl(val) for val in revenues]

    fig = go.Figure(
        data=[
            go.Bar(
                x=revenues,
                y=cities,
                orientation="h",
                text=formatted_revenues,
                textposition="outside",
                marker_color="#0E8A6D",
                customdata=list(zip(formatted_revenues, orders)),
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Receita: %{customdata[0]}<br>"
                    "Pedidos concluídos: %{customdata[1]}"
                    "<extra></extra>"
                ),
            )
        ]
    )
    max_revenue = max(revenues) if revenues else 0.0
    fig.update_layout(
        height=400,
        margin=dict(l=20, r=60, t=35, b=20),
        xaxis_title="Receita (R$)",
        yaxis_title="",
        xaxis=dict(
            tickprefix="R$ ",
            separatethousands=True,
            range=[0, max_revenue * 1.25] if max_revenue > 0 else None,
        ),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, use_container_width=True)


def render_sales_dashboard(df: pd.DataFrame) -> None:
    """Renderiza o menu 'Painel de Vendas'."""
    st.title("Painel de Vendas")
    st.caption(
        "Visão executiva calculada diretamente em Python a partir de `data/processed/sales_clean.csv`."
    )

    categories = get_available_categories(df=df)
    selected_category = st.selectbox(
        "Filtrar por categoria",
        options=["Todas", *categories],
        index=0,
    )
    category_filter = None if selected_category == "Todas" else selected_category

    total_revenue = get_total_revenue(category=category_filter, df=df)
    total_orders = get_total_orders(category=category_filter, df=df)
    average_ticket = get_average_ticket(category=category_filter, df=df)
    unique_customers = get_unique_customers(category=category_filter, df=df)
    cancellation_rate = get_cancellation_rate(category=category_filter, df=df)
    avg_rev_per_customer = get_average_revenue_per_customer(
        category=category_filter, df=df
    )

    row1 = st.columns(3)
    row1[0].metric("Receita Total", format_brl(total_revenue))
    row1[1].metric("Pedidos Concluídos", format_int_br(total_orders))
    row1[2].metric("Ticket Médio", format_brl(average_ticket))

    row2 = st.columns(3)
    row2[0].metric("Clientes Únicos", format_int_br(unique_customers))
    row2[1].metric(
        "Taxa de Cancelamento",
        format_percent_br(cancellation_rate),
        help="Percentual de pedidos cancelados sobre o total de pedidos válidos.",
    )
    row2[2].metric(
        "Receita Média por Cliente",
        format_brl(avg_rev_per_customer),
        help="Evolução: receita total dividida por clientes únicos (pedidos concluídos).",
    )

    st.divider()

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        monthly_data = get_monthly_revenue(category=category_filter, df=df)
        render_monthly_revenue_chart(monthly_data)
    with chart_col2:
        top_cities = get_top_cities(limit=5, category=category_filter, df=df)
        render_top_cities_chart(top_cities)

    bounds = get_date_bounds(df=df)
    st.caption(
        f"Período disponível: {bounds['min_date']} a {bounds['max_date']} · "
        f"Categoria selecionada: {selected_category} · "
        "Métricas financeiras e de volume consideram apenas pedidos concluídos."
    )


def _render_tool_calls_expander(tool_calls: list[dict[str, object]]) -> None:
    """Exibe expander auditável com as ferramentas Python chamadas pelo agente."""
    if not tool_calls:
        return
    with st.expander("Ver ferramenta consultada e dados calculados"):
        for idx, call in enumerate(tool_calls, start=1):
            st.markdown(f"**Chamada {idx}: `{call.get('name', '')}`**")
            st.caption("Parâmetros enviados:")
            st.json(call.get("arguments", {}))
            st.caption("Retorno JSON bruto:")
            st.json(call.get("result", {}))
            if idx < len(tool_calls):
                st.divider()


def render_chat_page() -> None:
    """Renderiza o menu 'Conversa com os Dados'."""
    st.title("Conversa com os Dados")
    st.caption(
        "Pergunte em linguagem natural. O agente consulta funções Python auditáveis via "
        "tool calling no OpenRouter — os números nunca são inventados pela IA."
    )

    if not is_api_key_configured():
        st.warning(
            "Chave `OPENROUTER_API_KEY` não configurada no arquivo `.env`. "
            "Copie `.env.example` para `.env`, insira sua chave do OpenRouter e reinicie "
            "o app para conversar com o agente. O menu **Painel de Vendas** funciona normalmente "
            "sem chave de API."
        )
    else:
        st.caption(f"Modelo ativo via OpenRouter: `{get_openrouter_model()}`")

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    st.markdown("**Exemplos rápidos:**")
    example_cols = st.columns(2)
    for idx, question in enumerate(EXAMPLE_QUESTIONS):
        col = example_cols[idx % 2]
        if col.button(question, key=f"example_btn_{idx}", use_container_width=True):
            st.session_state["pending_prompt"] = question
            st.rerun()

    if st.session_state["messages"]:
        if st.button("Limpar conversa", key="clear_chat_btn"):
            st.session_state["messages"] = []
            st.rerun()

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_tool_calls_expander(msg.get("tool_calls", []))

    typed_prompt = st.chat_input("Faça uma pergunta sobre as vendas...")
    pending_prompt = st.session_state.pop("pending_prompt", None)
    active_prompt = typed_prompt or pending_prompt

    if active_prompt:
        prior_history = list(st.session_state["messages"])

        st.session_state["messages"].append({"role": "user", "content": active_prompt})
        with st.chat_message("user"):
            st.markdown(active_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Consultando dados e elaborando resposta..."):
                agent_response = run_agent(active_prompt, history=prior_history)

            reply_text = str(agent_response.get("reply", ""))
            tool_calls = list(agent_response.get("tool_calls", []))

            st.markdown(reply_text)
            _render_tool_calls_expander(tool_calls)

        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": reply_text,
                "tool_calls": tool_calls,
            }
        )


def main() -> None:
    """Ponto de entrada da interface Streamlit."""
    df = get_sales_data()
    bounds = get_date_bounds(df=df)

    with st.sidebar:
        st.title("🧭 Data Pilot")
        st.caption("Análise Inteligente de Dados com Agentes de IA")
        st.divider()

        selected_menu = st.radio(
            "Navegação",
            options=["Painel de Vendas", "Conversa com os Dados"],
            index=0,
        )

        st.divider()
        st.caption(
            f"**Base atual:** `{len(df)}` pedidos válidos\n\n"
            f"**Período:** {bounds['min_date']} a {bounds['max_date']}\n\n"
            "Métricas financeiras e de volume consideram apenas pedidos concluídos; "
            "a taxa de cancelamento usa pedidos cancelados sobre o total válido."
        )

    if selected_menu == "Painel de Vendas":
        render_sales_dashboard(df)
    else:
        render_chat_page()


if __name__ == "__main__":
    main()
