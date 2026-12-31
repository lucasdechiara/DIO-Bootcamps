# Detecção de Fraude em Cartão de Crédito com Machine Learning e SHAP

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Pipeline-F7931E?logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-Champion-9ACD32)
![XGBoost](https://img.shields.io/badge/XGBoost-Model-1f77b4)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-ff69b4)
![Google Colab](https://img.shields.io/badge/Google%20Colab-Notebook-F9AB00?logo=googlecolab&logoColor=white)

Projeto desenvolvido no bootcamp **Trilha Santander - Dados com Python e IA (DIO)**, implementando um pipeline completo em Python (Google Colab) para detectar transações fraudulentas em cartão de crédito — da coleta direta via URL pública à explicabilidade com **SHAP**, com foco em **prevenção de vazamento de dados (*data leakage*)** e avaliação adequada a desbalanceamento severo.

---

## 1. O Problema e por que o Desbalanceamento Muda a Avaliação

A base pública contém transações reais de cartão de crédito com `Time` (segundos decorridos desde a primeira transação), `Amount` (valor monetário), variáveis `V1` a `V28` (anonimizadas por PCA) e `Class` (`0` para normal e `1` para fraude).

O desafio central é o **desbalanceamento extremo**: cerca de **99,8%** das transações são legítimas e apenas **~0,17%** são fraude. Um modelo trivial que responde "não é fraude" para todas as transações atingiria mais de 99,8% de acurácia sem detectar uma única fraude.

Por isso, a acurácia é descartada como métrica principal e a avaliação passa a focar na **classe de fraude**:

* **Recall:** fração das fraudes reais capturadas pelo modelo (reduz prejuízo financeiro direto).
* **Precisão:** fração dos alertas emitidos que eram realmente fraude (reduz bloqueios indevidos de clientes legítimos).
* **F1-Score:** média harmônica entre Recall e Precisão.
* **PR-AUC (Average Precision):** resume o trade-off entre Precisão e Recall sem ser mascarada pelo volume massivo de negativos verdadeiros — muito mais informativa que a ROC-AUC nesse cenário.

![Distribuição de classes e log1p(Amount)](Imagens/01_exploracao_classes_amount.png)

---

## 2. Preparação dos Dados e Decisões Anti-Leakage

* **Carga direta pela URL (sem CSV no repositório):** o dataset é lido diretamente de `https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv` no Colab, evitando versionar um arquivo acima do limite de 100 MB do GitHub.
* **Remoção de duplicatas antes do split:** linhas exatamente duplicadas são removidas *antes* do `train_test_split` para impedir que uma mesma transação apareça simultaneamente em treino e teste.
* **Transformação monetária (`np.log1p`):** `Amount_log = np.log1p(Amount)` reduz a assimetria à direita dos valores das transações.
* **Engenharia de atributos temporais estritamente passados (sem *look-ahead*):**
  * `hour_sin` e `hour_cos`: codificação cíclica da hora do dia derivada de `Time`.
  * `time_diff`: intervalo em segundos desde a transação imediatamente anterior (`diff()`).
  * `tx_count_10m` e `amt_mean_10m`: contagem e valor médio de transações nos últimos 10 minutos usando janela móvel com `closed="left"`, garantindo que apenas registros **anteriores** entrem no cálculo (sem incluir a transação atual nem futuras).
* **Remoção das colunas brutas `Time` e `Amount`:** após derivar `Amount_log` e os atributos temporais, evita-se redundância na padronização.
* **Divisão estratificada (80/20):** `train_test_split(..., stratify=y, random_state=42)` preserva a proporção de fraudes em treino e teste (95 fraudes no conjunto de teste).
* **Padronização e reamostragem encapsuladas em `Pipeline`:**
  * `StandardScaler()` fica dentro de `sklearn.pipeline.Pipeline`, aprendendo média e desvio padrão exclusivamente no treino (e dentro de cada *fold* de validação cruzada).
  * Nos cenários com `RandomUnderSampler` e `SMOTE`, utilizou-se `imblearn.pipeline.Pipeline` (`ImbPipeline`), impedindo que a reamostragem contamine os dados de validação ou teste.
* **Eficiência e reprodutibilidade no `GridSearchCV`:** uso de `n_jobs=1` no `GridSearchCV` combinado a `n_jobs=-1` no estimador para eliminar disputa de CPU no Colab, além de busca em dois estágios no Random Forest (`max_samples=0.5` e `n_estimators=100` na busca, seguido de *refit* final em 100% do treino com 250 árvores).

---

## 3. Comparação entre os Modelos

No conjunto de teste estratificado (**95 fraudes reais**), a comparação consolidada de todos os algoritmos, técnicas de balanceamento, buscas de hiperparâmetros e ajustes de limiar produziu o ranking abaixo (ordenado por **PR-AUC**, **F1** e **Recall** na classe de fraude):

| Modelo                              |   Limiar |   Recall (Fraude) |   Precisão (Fraude) |   F1 (Fraude) |   PR-AUC (AP) |   ROC-AUC |
|:------------------------------------|---------:|------------------:|--------------------:|--------------:|--------------:|----------:|
| LightGBM (regularizado) (F1-ótimo)  |    0.801 |            0.7789 |              0.9487 |        0.8555 |        0.8289 |    0.9774 |
| LightGBM (regularizado)             |    0.500 |            0.8000 |              0.8636 |        0.8306 |        0.8289 |    0.9774 |
| LightGBM (regularizado) (Prec>=50%) |    0.084 |            0.8421 |              0.5000 |        0.6275 |        0.8289 |    0.9774 |
| Random Forest (Balanced)            |    0.500 |            0.7053 |              0.9853 |        0.8221 |        0.8038 |    0.9339 |
| RF + SMOTE (F1-ótimo)               |    0.680 |            0.7368 |              0.9722 |        0.8383 |        0.8012 |    0.9754 |
| RF + SMOTE                          |    0.500 |            0.7474 |              0.8987 |        0.8161 |        0.8012 |    0.9754 |
| RF + SMOTE (Prec>=50%)              |    0.120 |            0.8211 |              0.5032 |        0.6240 |        0.8012 |    0.9754 |
| XGB + SMOTE                         |    0.500 |            0.8211 |              0.5652 |        0.6695 |        0.7958 |    0.9724 |
| XGBoost (scale_pos_weight)          |    0.500 |            0.7895 |              0.7979 |        0.7937 |        0.7902 |    0.9759 |
| RF GridSearchCV (t=0.5)             |    0.500 |            0.7474 |              0.8554 |        0.7978 |        0.7689 |    0.9716 |
| RF GridSearchCV (t=0.3)             |    0.300 |            0.8105 |              0.4583 |        0.5856 |        0.7689 |    0.9716 |
| XGB GridSearchCV (F1-ótimo)         |    0.979 |            0.7474 |              0.8554 |        0.7978 |        0.7194 |    0.9758 |
| XGB GridSearchCV (Prec>=50%)        |    0.860 |            0.7895 |              0.5000 |        0.6122 |        0.7194 |    0.9758 |
| XGB GridSearchCV (t=0.5)            |    0.500 |            0.8526 |              0.1623 |        0.2727 |        0.7194 |    0.9758 |
| XGB GridSearchCV (t=0.3)            |    0.300 |            0.8526 |              0.0765 |        0.1404 |        0.7194 |    0.9758 |
| RF + RandomUnderSampler             |    0.500 |            0.8737 |              0.0762 |        0.1402 |        0.6941 |    0.9702 |
| XGB + RandomUnderSampler            |    0.500 |            0.8526 |              0.0492 |        0.0929 |        0.6832 |    0.9787 |
| LogReg (Baseline Balanced)          |    0.500 |            0.8737 |              0.0533 |        0.1005 |        0.6830 |    0.9704 |
| Isolation Forest (Anomalia)         |    0.000 |            0.2632 |              0.2427 |        0.2525 |        0.1421 |    0.9387 |
| LightGBM (is_unbalance)             |    0.500 |            0.8632 |              0.0135 |        0.0266 |        0.0120 |    0.8833 |

![Curvas ROC e Precisão-Recall dos modelos base e extras](Imagens/02_curvas_roc_pr_modelos_base.png)

### 3.1 Leitura Executiva dos Resultados (base: 95 fraudes no teste)

| Modelo / Cenário | Limiar | Fraudes capturadas | Fraudes perdidas | Falsos positivos | F1 | PR-AUC |
|:---|---:|---:|---:|---:|---:|---:|
| **LightGBM (regularizado) — F1-ótimo** | **0.801** | **74 / 95** | 21 | **4** | **0.8555** | **0.8289** |
| LightGBM (regularizado) — padrão | 0.500 | 76 / 95 | 19 | 12 | 0.8306 | 0.8289 |
| LightGBM (regularizado) — Prec >= 50% | 0.084 | 80 / 95 | 15 | 80 | 0.6275 | 0.8289 |
| RF + SMOTE — F1-ótimo | 0.680 | 70 / 95 | 25 | 2 | 0.8383 | 0.8012 |
| Random Forest (Balanced) | 0.500 | 67 / 95 | 28 | 1 | 0.8221 | 0.8038 |
| XGBoost (`scale_pos_weight`) | 0.500 | 75 / 95 | 20 | 19 | 0.7937 | 0.7902 |
| LogReg (Baseline Balanced) | 0.500 | 83 / 95 | 12 | ~1.474 | 0.1005 | 0.6830 |
| XGB + RandomUnderSampler | 0.500 | 81 / 95 | 14 | ~1.567 | 0.0929 | 0.6832 |
| LightGBM (`is_unbalance`) | 0.500 | 82 / 95 | 13 | ~5.992 | 0.0266 | 0.0120 |

* **A prova prática de que a ROC-AUC engana:** o `XGB + RandomUnderSampler` atingiu a maior ROC-AUC do experimento (`0.9787`), mas exigiu cerca de **1.567 falsos positivos** para capturar 81 fraudes (`F1 = 0.0929`). Em contraste, o `LightGBM (regularizado)` (`ROC-AUC = 0.9774`) liderou em **PR-AUC (`0.8289`)** e **F1 (`0.8555`)** com apenas **4 falsos positivos** no limiar `0.801`.
* **Peso de classe e SMOTE superaram o undersampling:** descartar quase toda a classe majoritária no `RandomUnderSampler` preservou recall alto (~85%–87%), porém destruiu a precisão (~4,9%–7,6%). Já `Random Forest (Balanced)` atingiu a maior precisão geral (`98,53%`, apenas 1 falso positivo) e `RF + SMOTE (t=0.680)` chegou a `F1 = 0.8383` (70/95 fraudes, 2 FP).
* **Armadilha de `refit="recall"` no `GridSearchCV`:** otimizar apenas recall puro na validação cruzada selecionou modelos excessivamente agressivos — no XGBoost, a PR-AUC caiu de `0.7902` para `0.7194` e as probabilidades saturaram perto de `1.0`, obrigando o limiar F1-ótimo a subir para `0.979` apenas para recuperar equilíbrio (`F1 = 0.7978`).
* **Supervisionado vs. não supervisionado:** o `Isolation Forest` obteve `F1 = 0.2525` (`PR-AUC = 0.1421`), confirmando que métodos supervisionados são muito mais precisos quando existe histórico rotulado de fraudes.

### 3.2 Estudo de Caso: Duas Configurações do LightGBM

Ambas as configurações foram mantidas no notebook para documentar o contraste entre um *boosting leaf-wise* sem restrições estruturais com peso cheio e um **pacote de ajustes** voltado à regularização e estabilidade de calibração:

| Parâmetro | `LightGBM (is_unbalance)` | `LightGBM (regularizado)` |
|:---|:---|:---|
| `n_estimators` | `300` | `300` |
| `learning_rate` | `0.05` | `0.03` |
| Peso da classe | `is_unbalance=True` (peso cheio `neg/pos`) | `scale_pos_weight=sqrt(neg/pos)` |
| `max_depth` | `-1` (padrão, sem limite) | `5` |
| `num_leaves` | `31` (padrão) | `15` |
| `min_child_samples` | `20` (padrão) | `50` |
| `subsample` / `subsample_freq` | `1.0` / `0` (padrão) | `0.8` / `1` |
| `colsample_bytree` | `1.0` (padrão) | `0.8` |
| `reg_lambda` (L2) | `0.0` (padrão) | `10.0` |
| **Resultado em `t=0.500`** | **PR-AUC `0.0120` · F1 `0.0266` · ~5.992 FP** | **PR-AUC `0.8289` · F1 `0.8306` · 12 FP** |

Como diversos parâmetros foram alterados em conjunto, o salto de `PR-AUC 0.0120 → 0.8289` e a queda de falsos positivos de **~5.992 para 12** no mesmo limiar `0.500` (**-99,80%**) — e para **4** no limiar `0.801` (**-99,93%**) — devem ser interpretados como o efeito combinado do **pacote de ajustes**, e não atribuídos isoladamente a um único hiperparâmetro. Isolar cada componente em um estudo de ablação está listado nos próximos passos.

---

## 4. Limiar de Decisão Escolhido e Explicabilidade com SHAP

### 4.1 Limiar de Decisão

O modelo selecionado como campeão foi o **`LightGBM (regularizado)`** com limiar **`0.801`** (ponto F1-ótimo):

* **Perfil equilibrado (`t = 0.801`):** captura **74 / 95** fraudes (`Recall = 0.7789`), gera apenas **4 falsos positivos** (`Precisão = 0.9487`) e atinge o maior **F1 (`0.8555`)** do projeto.
* **Custo marginal entre perfis de negócio:**
  * Reduzir de `0.801` → `0.500` captura **+2 fraudes** (`74 → 76`) por **+8 falsos positivos** (`4 → 12`, razão de **4 alertas extras por fraude adicional** — viável quando há autenticação de baixo atrito via app/SMS).
  * Reduzir de `0.500` → `0.084` (`Prec >= 50%`) captura **+4 fraudes** (`76 → 80`) por **+68 falsos positivos** (`12 → 80`, razão de **17 alertas extras por fraude**).

![Trade-off de limiar e Matriz de Confusão do LightGBM regularizado](Imagens/03_limiar_matriz_confusao_lgbm.png)

### 4.2 O que o SHAP Mostrou

A explicabilidade foi gerada com `shap.TreeExplainer` sobre uma amostra estratificada do conjunto de teste (todas as 95 fraudes + 1.000 transações normais), utilizando gráficos estáticos compatíveis com renderização direta no GitHub.

![SHAP Beeswarm - impacto global das variáveis no LightGBM regularizado](Imagens/04_shap_beeswarm_lgbm.png)
![SHAP Bar - importância média absoluta no LightGBM regularizado](Imagens/05_shap_bar_lgbm.png)

As cinco variáveis com maior impacto médio absoluto (`mean(|SHAP value|)` em *log-odds*) na amostra estratificada foram:

1. **`V14`** (`+0.98`): maior preditor global do modelo; valores **baixos** (pontos azuis) formam um agrupamento isolado à direita (~`+6` a `+8`), empurrando fortemente a predição para **fraude**, enquanto valores altos concentram-se próximos ou à esquerda de zero.
2. **`V4`** (`+0.75`): relação positiva bem definida; valores **altos** (vermelho) elevam o risco de fraude (chegando a cerca de `+3`), enquanto valores baixos puxam o score para transação normal (até cerca de `-1.6`).
3. **`V12`** (`+0.41`): valores **baixos** (azul) se deslocam para a direita (até ~`+2`), aumentando o risco de fraude, ao passo que valores altos permanecem majoritariamente na faixa negativa ou próxima de zero.
4. **`V8`** (`+0.32`): valores **baixos** (azul) empurram moderadamente para fraude (até ~`+1`), e valores altos empurram para normal (até ~`-1`).
5. **`V11`** (`+0.27`): valores **altos** (vermelho) empurram para fraude (até ~`+0.9`), enquanto valores baixos puxam para normal (até ~`-1`).

Logo abaixo aparece **`V10`** (`+0.25`), também com valores baixos elevando o risco de fraude (até ~`+1.8`) e altos reduzindo-o (até ~`-1.5`). A única variável não anonimizada no Top 14 foi **`Amount_log`** (`+0.15`, 14ª posição), com impacto individual modesto e mais concentrado em torno de zero. Nenhuma das 5 variáveis temporais (`hour_sin`, `hour_cos`, `time_diff`, `tx_count_10m` e `amt_mean_10m`) entrou individualmente no Top 14, mas o bloco agregado das outras 20 variáveis (`Sum of 20 other features`) soma `+1.83` de impacto médio absoluto — mostrando que, embora as componentes PCA liderem o poder discriminativo, os sinais complementares continuam pesando em conjunto.


#### Análise Local (Waterfall)

Para auditar decisões individuais, foram gerados gráficos `waterfall` para um **Verdadeiro Positivo** (fraude corretamente sinalizada) e um **Falso Positivo** (transação legítima que ultrapassou o limiar `0.801`):

![SHAP Waterfall - Verdadeiro Positivo](Imagens/06_shap_waterfall_vp.png)

* **Verdadeiro Positivo (`prob = 0.998` | log-odds `-8.504 → 6.126`):** a classificação foi fortemente dominada por `V14` (`+7.29`, valor padronizado `-4.493`), reforçada por `V4` (`+1.73`, `2.823`), `V12` (`+1.68`, `-2.922`) e `V10` (`+1.62`, `-2.581`). Também somaram a favor de fraude `V7` (`+0.59`), `V17` (`+0.55`), `V11` (`+0.39`), `V16` (`+0.31`), `V3` (`+0.28`), `V21` (`+0.28`) e as demais 23 variáveis agregadas (`+0.22`). A única contribuição negativa relevante no gráfico foi `V8` (`-0.31`, valor padronizado `1.19`), em linha com o padrão global do *beeswarm*.

![SHAP Waterfall - Falso Positivo](Imagens/07_shap_waterfall_fp.png)



* **Falso Positivo (`prob = 0.995` | log-odds `-8.504 → 5.358`):** impulsionado principalmente por `V14` (`+7.34`, z=`-7.449`), `V12` (`+1.58`, z=`-7.159`), `V4` (`+1.51`, z=`2.685`), `V10` (`+1.51`, z=`-5.236`); atuaram em sentido contrário `V28` (`-0.54`, z=`2.599`), `V8` (`-0.39`, z=`1.440`).

---

## 5. O que Mudou em Relação à Versão Base (Expert)

* **Tratamento de desbalanceamento sem vazamento:** inclusão de cenários com `RandomUnderSampler` e `SMOTE` dentro de `imblearn.pipeline.Pipeline` (`ImbPipeline`), comparando recall, precisão, F1 e PR-AUC contra `class_weight` e `scale_pos_weight`.
* **Random Forest e XGBoost em `Pipeline` com `GridSearchCV` multimétrico:** padronização acoplada ao modelo e registro simultâneo de `recall`, `precision`, `f1` e `average_precision` na validação cruzada, evidenciando empiricamente o risco de otimizar `refit="recall"` de forma isolada.
* **Otimização de execução no Colab:** correção do paralelismo aninhado (`n_jobs=1` no `GridSearchCV`, `n_jobs=-1` no modelo) e busca em dois estágios no Random Forest.
* **Engenharia de atributos temporais:** criação de `hour_sin`, `hour_cos`, `time_diff`, `tx_count_10m` e `amt_mean_10m` com janela móvel estritamente passada (`closed="left"`).
* **Modelos adicionais:** comparação com `LightGBM` (duas configurações: `is_unbalance` vs. `regularizado`) e `Isolation Forest` (detecção de anomalias não supervisionada).
* **Prevenção de vazamento por duplicatas e explicabilidade estática:** remoção de duplicatas exatas *antes* do split, ajuste fino de limiar aplicado ao campeão real (`LightGBM (regularizado)`) e gráficos SHAP estáticos (`beeswarm`, `bar`, `waterfall`) renderizáveis diretamente no GitHub.
* **Deduplicação e reprodutibilidade da tabela final:** Célula 9 blindada com `.drop_duplicates(subset=["Modelo", "Limiar"], keep="last")` e geração automática em Markdown.

---

## 6. Limitações Conhecidas e Próximos Passos

* **Calibração do limiar no conjunto de teste:** os limiares `F1-ótimo` e `Prec>=50%` foram extraídos da curva Precisão-Recall do conjunto de teste para análise didática do trade-off; em produção, o limiar deve ser calibrado em um conjunto de validação separado ou via predições *out-of-fold*.
* **Estudo de ablação do LightGBM:** isolar o impacto individual de `scale_pos_weight=sqrt(neg/pos)` versus limite estrutural (`max_depth`/`num_leaves`/`min_child_samples`) versus regularização L2 (`reg_lambda`) e taxa de aprendizado.
* **Validação temporal:** comparar o split aleatório estratificado com um split ordenado por `Time` (treino nos primeiros 80% do período e teste nos últimos 20%) para simular melhor o cenário de *concept drift* em produção.
* **Critério de seleção no `GridSearchCV`:** substituir `refit="recall"` por `refit="average_precision"` para preservar a calibração probabilística na escolha de hiperparâmetros.
* **Integração com Agentes de IA (`DataPilot`):** serializar o pipeline campeão e o limiar escolhido com `joblib` para consumo em uma ferramenta de classificação e explicação de risco.

---

## 7. Estrutura do Repositório e Como Executar

```text
deteccao-fraude-cartao-credito/
├── Imagens/                                    # Gráficos exportados do notebook para o README
├── Notebooks/
│   └── deteccao_fraude_cartao_credito.ipynb   # Notebook completo com saídas salvas
├── .gitignore                                 # Ignora arquivos *.csv e checkpoints
└── README.md
```

### Como reproduzir no Google Colab
1. Abra `notebooks/deteccao_fraude_cartao_credito.ipynb` no Google Colab.
2. Execute **Ambiente de execução → Reiniciar sessão e executar tudo**.
3. O dataset será baixado automaticamente da URL pública (`creditcard.csv`), sem necessidade de upload manual.
