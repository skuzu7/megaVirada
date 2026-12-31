<p align="center">
  <a href="resultados/Relatorio_Mega_da_Virada_2026.pdf">
    <img src="docs/img/capa.png" alt="Tentei prever a Mega da Virada com Machine Learning. Spoiler: não dá." width="100%">
  </a>
</p>

<h1 align="center">Tentei prever a Mega da Virada com Machine Learning</h1>

<p align="center"><b>3.094 sorteios, 6 modelos, 593.775 jogos avaliados. Resultado: empate com o acaso.</b></p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3-257de0" alt="Python 3">
  <img src="https://img.shields.io/badge/backtest-empata%20com%20o%20acaso-f47230" alt="Backtest empata com o acaso">
  <img src="https://img.shields.io/badge/reprodut%C3%ADvel-seed%202026-00b894" alt="Reproduzível, seed 2026">
  <a href="LICENSE"><img src="https://img.shields.io/badge/licen%C3%A7a-MIT-6a4ce2" alt="Licença MIT"></a>
</p>

<p align="center">
  <a href="#mitos-testados">Mitos testados</a> ·
  <a href="#palpite-registrado-antes-do-sorteio">Palpite</a> ·
  <a href="#rode-você-mesmo">Rode você mesmo</a> ·
  <a href="#desafio-bata-o-acaso">Desafio</a> ·
  <a href="resultados/Relatorio_Mega_da_Virada_2026.pdf">Relatório em PDF</a>
</p>

## O resultado em um gráfico

Em 654 sorteios que o modelo não viu no treino, ele acertou **0,633 dezena por jogo**. Quem chuta acerta 0,600.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/apostadores-dark.png">
  <img src="docs/img/apostadores-light.png" alt="Distribuição exata dos apostadores aleatórios: 12,1% empatam ou superam o modelo" width="100%">
</picture>

A diferença não é estatisticamente significativa (z = +1,20; p bicaudal = 0,23). Nenhuma quadra em 654 jogos.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/backtest-dark.png">
  <img src="docs/img/backtest-light.png" alt="Backtest de 2022 a 2026: só 2023 ficou fora da faixa do acaso" width="100%">
</picture>

## O volante de 30 anos

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/volante-dark.png">
  <img src="docs/img/volante-light.png" alt="Volante com a frequência de cada dezena: 10 é a mais sorteada e 26 a menos" width="100%">
</picture>

A **10** saiu 365 vezes e a **26**, 250. A frequência não é perfeitamente uniforme (p = 0,017), e o desvio se
concentra de 2018 para cá. Pode ser um viés físico leve ou flutuação, e não bastou para vencer o acaso com segurança.

## Mitos testados

| "Todo mundo sabe que..." | O que os dados mostram |
|---|---|
| Número atrasado está para sair | O atraso teve peso praticamente zero no modelo |
| Número quente continua saindo | Nas janelas de 50 a 500 sorteios, nada foge do acaso (p ≥ 0,52) |
| Sequência (23, 24) quase não sai | 42% dos sorteios têm pelo menos uma |
| Meio par, meio ímpar dá mais chance | 3+3 aparece mais porque há mais jogos assim; cada jogo tem a mesma chance |
| Existem duplas que se atraem | A dupla campeã saiu 43 vezes; o acaso sozinho produz uma de 45, em média |
| Número não repete no sorteio seguinte | Repetem 0,58 dezena em média; o acaso prevê 0,60 |
| A Virada tem dezenas favoritas | São só 17 sorteios, compatíveis com o acaso (p = 0,91) |
| Uma IA consegue prever | Random Forest ficou em 0,589, abaixo do acaso |

**O que você pode controlar é com quantas pessoas divide o prêmio.** Na Virada de 2018, com todas as dezenas até 33,
52 apostas dividiram a sena.

## Palpite registrado antes do sorteio

Gerado com a base até o concurso #3094 (03/12/2026) e publicado antes do sorteio de 31/12/2026. O histórico de commits
serve de comprovante.

**Jogo de maior score:** `05 · 10 · 11 · 35 · 46 · 53`

**8 dezenas-chave:** `10 · 46 · 11 · 58 · 53 · 35 · 34 · 38`

<details>
<summary><b>Ver os 10 jogos</b></summary>

| Jogo | Dezenas |
|---|---|
| J01 | 05 10 11 35 46 53 |
| J02 | 10 11 37 46 53 58 |
| J03 | 10 11 38 46 53 56 |
| J04 | 05 10 11 37 46 56 |
| J05 | 10 11 30 35 37 46 |
| J06 | 05 10 37 38 46 53 |
| J07 | 10 11 34 36 46 53 |
| J08 | 05 10 46 53 56 58 |
| J09 | 05 10 11 34 46 58 |
| J10 | 05 10 11 34 37 53 |

</details>

**Placar:** aguardando o sorteio.

> [!WARNING]
> Cada jogo de 6 dezenas tem **1 chance em 50.063.860**. São os jogos de maior *score* no modelo, não previsões.
> Aposte apenas o que pode perder.

## Como o modelo funciona

```mermaid
flowchart TD
    A[API da Caixa] --> B[(3.094 sorteios)]
    B --> C["20 features por dezena<br/>só com o passado"]
    C --> D[6 modelos]
    D --> E["Backtest 2022-2026<br/>654 sorteios"]
    D --> F[Ensemble]
    F --> G["593.775 combinações<br/>10 jogos"]
    E --> H{Supera o acaso?}
    H -->|p = 0,23| I[Não comprovado]
```

<details>
<summary><b>Metodologia completa</b></summary>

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

</details>

## Rode você mesmo

Requisitos: Python 3 (testado com 3.15.3). O PDF exige Windows (fontes Segoe UI).

```powershell
git clone https://github.com/skuzu7/megaVirada
cd megaVirada
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt

.\.venv\Scripts\python analise.py         # análise, backtest e jogos (~2,5 min)
.\.venv\Scripts\python gerar_pdf.py       # relatório em PDF
.\.venv\Scripts\python gerar_graficos.py  # gráficos deste README
```

No Linux ou macOS, troque `.\.venv\Scripts\python` por `.venv/bin/python`.

A semente é fixa (2026): com os dados do repositório e as versões de `requirements.txt`, `resultado.json` sai
idêntico. Para buscar sorteios novos, rode antes `fetch.py`. As saídas em `resultados/` são sobrescritas.

<details>
<summary><b>Estrutura e formato dos dados</b></summary>

| Caminho | Conteúdo |
|---|---|
| `fetch.py` | Download incremental pela API pública de resultados da Caixa |
| `analise.py` | Estatística descritiva, features, backtest, ensemble e geração de jogos |
| `gerar_pdf.py` | Relatório em PDF, a partir das saídas de `analise.py` |
| `gerar_graficos.py` | Gráficos do README em `docs/img/` |
| `data/megasena.json` | Histórico de sorteios |
| `resultados/` | Relatórios, JSON e figuras do PDF |

Cada registro de `data/megasena.json` tem `concurso`, `data` (`dd/mm/aaaa`), `dezenas` (ordem crescente), `ordem`
(ordem do sorteio, quando a API informa), `especial` (`indicadorConcursoEspecial`) e `ganhadores6`.

`analise.py` aceita dois argumentos opcionais: o caminho do JSON e um limite de concursos (modo de teste), por
exemplo `analise.py data/megasena.json 3000`.

</details>

## Desafio: bata o acaso

Tem uma superstição, uma planilha ou um modelo melhor? Coloque à prova.

1. Faça um fork e adicione o seu componente em `fit_models`, no `analise.py`, com o nome na lista `COMP`.
2. Use **somente dados anteriores** ao concurso previsto.
3. Rode o backtest e abra um Pull Request com a média de acertos, o z e **quantas variações você testou**.

Também dá para só [abrir uma issue](https://github.com/skuzu7/megaVirada/issues) com o mito que você quer ver testado.

## Limitações

- **Janela longa é pós-hoc.** O componente `FREQ_LONGA` foi incluído depois de olhar os dados por período. O backtest
  do ensemble e desse componente é, por isso, otimista.
- **Comparações múltiplas.** O melhor resultado (z ≈ 2,2) surgiu entre várias janelas e componentes testados e não é
  significativo depois da correção.
- **Parte do texto é fixa.** Várias frases de `gerar_pdf.py` e deste README estão escritas à mão. Após atualizar a
  base, revise o texto.
- **Alvo fixo.** O modelo trata o próximo concurso como a Mega da Virada, e os anos do backtest (2022–2026) estão
  fixos no código. Depois do sorteio de 31/12/2026, é preciso ajustar `analise.py` e `gerar_pdf.py`.

## Licença e fonte

Código sob [licença MIT](LICENSE). Dados da API pública de resultados da Caixa
(`servicebus2.caixa.gov.br/portaldeloterias/api/megasena`). Projeto independente, sem vínculo com a Caixa.

---

<p align="center">
  <b>Curtiu? Deixe uma ⭐ e mande para quem jura que tem um número da sorte.</b><br>
  <a href="https://api.whatsapp.com/send?text=Tentaram%20prever%20a%20Mega%20da%20Virada%20com%20Machine%20Learning.%20Olha%20o%20que%20deu%3A%20https%3A%2F%2Fgithub.com%2Fskuzu7%2FmegaVirada">WhatsApp</a> ·
  <a href="https://twitter.com/intent/tweet?text=Tentaram%20prever%20a%20Mega%20da%20Virada%20com%20Machine%20Learning.%20Olha%20o%20que%20deu%3A&url=https%3A%2F%2Fgithub.com%2Fskuzu7%2FmegaVirada">X</a> ·
  <a href="https://www.linkedin.com/sharing/share-offsite/?url=https%3A%2F%2Fgithub.com%2Fskuzu7%2FmegaVirada">LinkedIn</a>
</p>
