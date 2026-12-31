# Mega da Virada 2026: análise estatística da Mega-Sena

Baixa o histórico completo da Mega-Sena, testa se há padrões nos sorteios, faz backtest temporal de um ensemble de
modelos e gera jogos para a Mega da Virada 2026, com relatório em PDF.

## Veredito

**O modelo não supera o acaso de forma estatisticamente comprovada.**

| Backtest 2022–2026 (654 concursos) | Ensemble | Acaso |
|---|---|---|
| Acertos por jogo (top-6) | 0,633 | 0,600 |
| z / p bicaudal | +1,20 / 0,230 | — |
| Jogos com 3 acertos | 6 | 6,5 |
| Quadras ou mais | 0 | 0,3 |

Cada jogo de 6 dezenas tem 1 chance em 50.063.860 de acertar a sena. Os jogos gerados são os de maior *score* no
modelo, não previsões. Aposte apenas o que pode perder.

## Resultados publicados

Base até o concurso **#3094 (03/12/2026)**.

- [Relatório completo em PDF](resultados/Relatorio_Mega_da_Virada_2026.pdf)
- [Saída textual da análise](resultados/relatorio.txt)
- [Ranking, jogos e backtest em JSON](resultados/resultado.json)

**8 dezenas-chave:** 10 · 46 · 11 · 58 · 53 · 35 · 34 · 38
**Jogo de maior score:** 05 10 11 35 46 53

## Como executar

Requisitos: Python 3 (testado com 3.15.3) e, para o PDF, Windows (usa as fontes Segoe UI de `C:/Windows/Fonts`).
`fetch.py` e `analise.py` não dependem do Windows.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt

.\.venv\Scripts\python fetch.py      # atualiza data/megasena.json (só baixa concursos novos)
.\.venv\Scripts\python analise.py    # análise, backtest e jogos (~2,5 min)
.\.venv\Scripts\python gerar_pdf.py  # figuras e PDF
```

No Linux ou macOS, troque `.\.venv\Scripts\python` por `.venv/bin/python`.

Os dados já estão no repositório: para reproduzir os resultados publicados, **pule o `fetch.py`**. A semente é fixa
(2026) e, com as versões de `requirements.txt`, `resultado.json` sai idêntico.

`analise.py` aceita dois argumentos opcionais: o caminho do JSON de dados e um limite de concursos (modo de teste).

```powershell
.\.venv\Scripts\python analise.py data/megasena.json 3000
```

As saídas em `resultados/` são sobrescritas a cada execução.

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `fetch.py` | Download incremental pela API pública de resultados da Caixa |
| `analise.py` | Estatística descritiva, features, backtest, ensemble e geração de jogos |
| `gerar_pdf.py` | Figuras e relatório em PDF, a partir das saídas de `analise.py` |
| `data/megasena.json` | Histórico de sorteios |
| `resultados/` | Relatórios, JSON e figuras |

Formato de cada registro em `data/megasena.json`:

| Campo | Significado |
|---|---|
| `concurso` | Número do concurso |
| `data` | Data da apuração (`dd/mm/aaaa`) |
| `dezenas` | As 6 dezenas em ordem crescente |
| `ordem` | Dezenas na ordem do sorteio, quando a API informa |
| `especial` | `indicadorConcursoEspecial` da API |
| `ganhadores6` | Número de ganhadores da sena |

## Metodologia

1. **Análise exploratória:** frequência, atraso, co-ocorrência de pares e trios, soma, paridade, sequências, viés por
   período e comportamento nas Megas da Virada.
2. **Features sem vazamento:** 20 variáveis por dezena e concurso, calculadas só com concursos anteriores.
3. **Componentes do ensemble:** regressão logística (frequência e atraso), regressão logística (co-ocorrência),
   Random Forest, gradient boosting com peso nas Viradas e nos anos recentes, frequência nas Viradas e frequência em
   janela longa.
4. **Backtest temporal:** testes em 2022, 2023, 2024, 2025 e 2026, treinando apenas com anos anteriores. Os pesos do
   ensemble são escolhidos pela AUC nos 2 anos anteriores a cada teste.
5. **Modelo final:** treinado com todo o histórico; os pesos são a média de 6 vetores (5 do backtest e 1 de
   2025–2026).
6. **Jogos:** as 593.775 combinações de 6 entre as 30 dezenas mais bem ranqueadas. Os 10 jogos principais têm soma
   entre os percentis 5 e 95 do histórico, não são todos pares nem todos ímpares e compartilham no máximo 4 dezenas
   entre si.

## O que os dados mostram

- Soma, paridade, faixas, sequências, repetição e pares se comportam como um sorteio aleatório.
- O único desvio é na frequência por dezena de 2018 em diante (χ², p = 0,003). Pode ser um viés leve ou flutuação.
- As 17 Megas da Virada não têm padrão detectável.
- Random Forest e gradient boosting não superaram heurísticas simples de frequência.

## Limitações

- **Janela longa é pós-hoc.** O componente `FREQ_LONGA` foi incluído depois de olhar os dados por período. O backtest
  do ensemble e desse componente é, por isso, otimista.
- **Comparações múltiplas.** O melhor resultado (z ≈ 2,2) surgiu entre várias janelas e componentes testados e não é
  significativo depois da correção.
- **Parte do texto do PDF é fixa.** `gerar_pdf.py` calcula as tabelas, mas várias frases e rótulos (por exemplo,
  "3.094 concursos", "654 jogos" e a análise da dezena 10) estão escritos no código. Após atualizar a base, revise o
  texto antes de usar o PDF.
- **Alvo fixo.** O modelo trata o próximo concurso como a Mega da Virada, e os anos do backtest (2022–2026) e os
  títulos estão fixos no código. Depois do sorteio de 31/12/2026, é preciso ajustar `analise.py` e `gerar_pdf.py`.

## Fonte dos dados

API pública de resultados da Caixa (`servicebus2.caixa.gov.br/portaldeloterias/api/megasena`). Projeto independente,
sem vínculo com a Caixa.
