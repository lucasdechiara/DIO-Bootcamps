# DIO — Santander: Dados com Python e IA

Consolidação dos desafios práticos desenvolvidos durante o bootcamp **Santander — Dados com Python e IA**, na plataforma da DIO.

## Desafios

| Desafio | Foco Principal | Principais Tecnologias | Link |
| :--- | :--- | :--- | :---: |
| **Detecção de Anomalias em Transações** | Machine Learning em dados desbalanceados e interpretabilidade (XAI) | Python, Scikit-Learn, LightGBM, XGBoost, SHAP | [Acessar projeto](./Desafio-Deteccao_de_Anomalias_em_Transacoes_em_Python/) |
| **Data Pilot** | Dashboard interativo com agente de IA via *tool calling* | Python, Pandas, Streamlit, Plotly, OpenRouter | [Acessar projeto](./Data_Pilot-Analise_Inteligente_de_Dados_com_Agentes_de_IA/) |

---

## Visão Geral dos Projetos

### 1. Detecção de Anomalias em Transações em Python

* **Pasta:** [`Desafio-Deteccao_de_Anomalias_em_Transacoes_em_Python/`](./Desafio-Deteccao_de_Anomalias_em_Transacoes_em_Python/)
* **Documentação completa:** [README do desafio](./Desafio-Deteccao_de_Anomalias_em_Transacoes_em_Python/README.md) · [Notebook principal](./Desafio-Deteccao_de_Anomalias_em_Transacoes_em_Python/Notebooks/deteccao_fraude_cartao_credito.ipynb)

**Descrição:** Desenvolvimento de um pipeline de detecção de fraudes em transações de cartão de crédito (`creditcard.csv`), lidando com forte desbalanceamento de classes e foco em métricas adequadas para anomalias.

**O que foi feito:**
* Análise exploratória da distribuição de classes e valores (`Amount`), com boas práticas de prevenção a vazamento de dados (*anti-leakage*).
* Comparação de modelos em uma tabela com 20 cenários envolvendo Regressão Logística, Random Forest, XGBoost, Isolation Forest e LightGBM, combinando estratégias de reamostragem e ajuste de hiperparâmetros com `GridSearchCV`.
* Seleção do **LightGBM regularizado** como modelo campeão (**PR-AUC = 0,8289**, **F1 = 0,8306** no limiar `0,5` e **F1 = 0,8555** após ajuste do limiar para `0,801`), superando os demais modelos — incluindo a variante com `is_unbalance` (PR-AUC = 0,0120).
* Interpretabilidade com **SHAP** (*beeswarm*, importância global e gráficos *waterfall* para Verdadeiro Positivo e Falso Positivo), destacando `V14`, `V4`, `V12`, `V8` e `V11` como principais atributos.
* Registro completo de gráficos em `Imagens/` e comparação com a solução de referência do Expert.

---

### 2. Data Pilot — Análise Inteligente de Dados com Agentes de IA

* **Pasta:** [`Data_Pilot-Analise_Inteligente_de_Dados_com_Agentes_de_IA/`](./Data_Pilot-Analise_Inteligente_de_Dados_com_Agentes_de_IA/)
* **Documentação completa:** [README do desafio](./Data_Pilot-Analise_Inteligente_de_Dados_com_Agentes_de_IA/README.md)

**Descrição:** Aplicação analítica de vendas com dois modos — painel executivo e chat em linguagem natural conectado ao OpenRouter (`openrouter/free`) — estruturada em camadas e **sem framework de agentes**. Princípio central: **o Python calcula, a IA apenas explica**.

**O que foi feito:**
* Pipeline de limpeza e padronização em Pandas (`sales.csv` → `data/processed/sales_clean.csv`, salvo e lido com `;` e `,`), consolidando **500 pedidos válidos** no período de **2025-01-01 a 2025-12-31**.
* Cálculo auditável de métricas sobre pedidos concluídos (exceto taxa de cancelamento): Receita Total (**R$ 653.416,96**), **295** pedidos concluídos, Ticket Médio (**R$ 2.214,97**), **94** clientes únicos, Taxa de Cancelamento (**41,00%**) e **Receita Média por Cliente** (**R$ 6.951,24**, nova métrica adicionada em relação ao Expert).
* Interface em **Streamlit** com gráficos interativos em **Plotly**: filtro por categoria, evolução de **Receita por Mês** e ranking **Top 5 Cidades que Mais Vendem** (novo gráfico adicionado).
* Agente conversacional via *tool calling* direto na API do OpenRouter, incluindo ferramentas como `get_top_cities` e a nova consulta parametrizada por intervalo de datas `get_metrics_by_period`, com painel expansível no chat exibindo a ferramenta acionada, os parâmetros enviados e o JSON bruto retornado.
* Evidências visuais comprovando a consistência exata entre os valores do painel e as respostas do agente.

---

## Estrutura da Pasta

```text
DIO-Santander-Dados-com-Python-e-IA/
├── README.md
├── Data_Pilot-Analise_Inteligente_de_Dados_com_Agentes_de_IA/
└── Desafio-Deteccao_de_Anomalias_em_Transacoes_em_Python/
