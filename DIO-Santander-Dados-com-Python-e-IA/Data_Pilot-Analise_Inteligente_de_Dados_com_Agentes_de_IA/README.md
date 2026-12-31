# Data Pilot — Análise Inteligente de Dados com Agentes de IA

Projeto desenvolvido para o desafio do bootcamp **DIO — Santander — Dados com Python e IA**.

O **Data Pilot** combina um painel analítico interativo em **Streamlit + Plotly** com um agente conversacional baseado em **tool calling direto na API do OpenRouter** (sem frameworks de agentes como LangChain ou CrewAI). O princípio central é simples e auditável: **a IA nunca inventa ou calcula números por conta própria** — toda resposta numérica é obtida chamando funções Python puras sobre a mesma base limpa que alimenta o painel.

---

## Origem dos Dados

O dataset original [`data/raw/sales.csv`](data/raw/sales.csv) faz parte da base do desafio **DIO Santander Dados com Python e IA** e contém **500 registros de pedidos** de vendas no período de **2025-01-01 a 2025-12-31**, distribuídos em 5 categorias, 12 cidades, 4 canais de venda e 99 clientes únicos.

Colunas originais:

- `pedido_id`, `data`, `produto`, `categoria`, `cliente_id`, `cidade`, `canal`, `quantidade`, `preco_unitario`, `status`

Durante a preparação ([`src/data_prep.py`](src/data_prep.py)):

- A coluna `data` é convertida para `datetime`.
- A coluna `status` é padronizada (remoção de espaços extras, minúsculas e normalização de acentos) para os valores canônicos `concluido` e `cancelado`.
- Duplicados exatos, `pedido_id` repetidos e registros com campos críticos nulos/inválidos são removidos com relatório de qualidade.
- A coluna `receita` (`quantidade * preco_unitario`, arredondada para 2 casas decimais) é criada/recalculada.
- A base tratada é salva em [`data/processed/sales_clean.csv`](data/processed/sales_clean.csv) usando obrigatoriamente `sep=";"`, `decimal=","` e `encoding="utf-8"`.

> **Regra de negócio:** todas as métricas financeiras e de volume consideram **apenas pedidos concluídos (`concluido`)**, exceto a **taxa de cancelamento**, que mede pedidos `cancelado` sobre o total de pedidos válidos (`concluido + cancelado`).

---

## Arquitetura em Camadas

```text
data/raw/sales.csv
        │
        ▼
src/data_prep.py        → Limpeza, padronização e gravação (; e ,) em data/processed/sales_clean.csv
        │
        ▼
src/metrics.py          → Funções puras de métricas e agregações (fonte única de verdade)
        │
   ┌────┴──────────────────────┐
   ▼                           ▼
app.py (Painel de Vendas)   src/tools.py → Schemas JSON + registro + executor seguro
                               │
                               ▼
                            src/agent.py → Loop de tool calling via OpenRouter (SDK openai)
                               │
                               ▼
                            app.py (Conversa com os Dados + expander auditável)
```

### Estrutura de Pastas

```text
Data_Pilot-Analise_Inteligente_de_Dados_com_Agentes_de_IA/
├── .env.example                 # Modelo de variáveis de ambiente (sem credenciais)
├── requirements.txt             # Dependências mínimas do projeto
├── README.md                    # Documentação completa
├── app.py                       # Interface Streamlit com 2 menus
├── data/
│   ├── raw/
│   │   └── sales.csv            # Dataset original
│   └── processed/
│       └── sales_clean.csv      # Dataset limpo (sep=";", decimal=",")
├── src/
│   ├── __init__.py
│   ├── config.py                # Caminhos (pathlib), .env e configurações OpenRouter
│   ├── data_prep.py             # Pipeline de limpeza, gravação e leitura (; e ,)
│   ├── metrics.py               # Métricas e agregações em tipos nativos Python
│   ├── tools.py                 # Schemas JSON, registro e executor seguro
│   └── agent.py                 # Agente com tool calling direto no OpenRouter
├── tests/
│   └── test_metrics.py          # Testes pytest de limpeza, métricas e segurança
└── images/
    └── README.md                # Orientações para salvar capturas de tela do app
```

---

## Como Executar Localmente

### 1. Criar o ambiente virtual `.venv` dentro da pasta do projeto

**Windows (PowerShell):**

```powershell
cd C:\Users\lucas\OneDrive\Documentos\GitHub\DIO-Bootcamps\DIO-Santander-Dados-com-Python-e-IA\Data_Pilot-Analise_Inteligente_de_Dados_com_Agentes_de_IA
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
cd DIO-Santander-Dados-com-Python-e-IA/Data_Pilot-Analise_Inteligente_de_Dados_com_Agentes_de_IA
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Instalar as dependências

```bash
pip install -r requirements.txt
```

### 3. Configurar o arquivo `.env`

**Windows (PowerShell):**

```powershell
Copy-Item .env.example .env
```

**Linux / macOS:**

```bash
cp .env.example .env
```

Edite `.env` e informe sua chave real do OpenRouter:

```env
OPENROUTER_API_KEY=sua_chave_openrouter_aqui
OPENROUTER_MODEL=openrouter/free
```

> O menu **Painel de Vendas** funciona normalmente mesmo sem chave de API configurada. A chave é necessária apenas para o menu **Conversa com os Dados**.

### 4. Gerar a base limpa (`sales_clean.csv`)

```bash
python -m src.data_prep
```

### 5. Executar os testes automatizados

```bash
pytest
```

### 6. Iniciar a aplicação Streamlit

```bash
streamlit run app.py
```

---

## Ferramentas Expostas ao Agente (`src/tools.py`)

Todas as funções abaixo retornam exclusivamente tipos nativos Python e são executadas pelo `execute_tool()` com validação estrita de nome e parâmetros.

| Ferramenta | Descrição | Parâmetros |
| --- | --- | --- |
| `get_total_revenue` | Receita total (R$) considerando apenas pedidos concluídos. | `category` *(opcional)* |
| `get_total_orders` | Quantidade de pedidos concluídos. | `category` *(opcional)* |
| `get_average_ticket` | Ticket médio (receita total / pedidos concluídos). | `category` *(opcional)* |
| `get_unique_customers` | Quantidade de clientes únicos com pedidos concluídos. | `category` *(opcional)* |
| `get_cancellation_rate` | Taxa de cancelamento (%) sobre o total de pedidos válidos. | `category` *(opcional)* |
| `get_average_revenue_per_customer` | Receita média por cliente único (R$) em pedidos concluídos. | `category` *(opcional)* |
| `get_metrics_by_period` | Todas as métricas principais em um intervalo de datas inclusivo (`YYYY-MM-DD`). | `start_date`, `end_date`, `category` *(opcional)* |
| `get_monthly_revenue` | Série mensal de receita e quantidade de pedidos concluídos. | `category` *(opcional)* |
| `get_top_cities` | Ranking das cidades com maior receita (padrão: Top 5). | `limit` *(opcional, padrão 5)*, `category` *(opcional)* |
| `get_available_categories` | Lista ordenada de categorias disponíveis na base. | *(nenhum)* |
| `get_date_bounds` | Datas mínima e máxima (`YYYY-MM-DD`) disponíveis na base. | *(nenhum)* |

---

## Evoluções em Relação ao Repositório Base do Expert

Além de reproduzir integralmente o fluxo analítico e de *tool calling*, esta versão inclui evoluções pensadas para uso real e apresentação de portfólio:

1. **Nova métrica — Receita Média por Cliente (`get_average_revenue_per_customer`)**: exibida como card no painel e disponível como ferramenta para o agente.
2. **Novo gráfico — Top 5 Cidades que Mais Vendem (`get_top_cities`)**: gráfico horizontal interativo em Plotly com rótulos em reais e função parametrizada (`limit` e `category`).
3. **Nova ferramenta parametrizada por período (`get_metrics_by_period`)**: aceita `start_date`, `end_date` (`YYYY-MM-DD`) e `category` opcional, validando formato de datas, intervalos invertidos, períodos sem registros e categorias inexistentes.
4. **Transparência auditável no chat**: cada resposta do agente inclui um expander *"Ver ferramenta consultada e dados calculados"* mostrando o nome da função Python chamada, os parâmetros enviados e o retorno JSON bruto.
5. **Resiliência na API do OpenRouter**: timeout configurado (45s), retry com backoff curto para erros transitórios (HTTP 429, 502 e 503) e mensagens amigáveis quando `.env` não está configurado ou o modelo gratuito não suporta *tool calling*.
6. **Qualidade e testes automatizados (`tests/test_metrics.py`)**: suíte `pytest` validando gravação/leitura com `sep=";"` e `decimal=","`, cálculos exatos em base sintética, consistência contra `sales_clean.csv`, validação de períodos e segurança de `execute_tool`.

---

## Capturas de Tela

A pasta [`images/`](images/README.md) está pronta para receber os prints da aplicação em execução (Painel de Vendas e Conversa com os Dados com o expander de auditoria aberto). Consulte [`images/README.md`](images/README.md) para os nomes sugeridos.
