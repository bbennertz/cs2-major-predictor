# cs2-major-predictor

Previsão dos playoffs do **PGL Major Singapore 2026** de Counter-Strike 2. O modelo encadeia quatro níveis, **round → mapa → série → título**, e cada nível é uma **programação dinâmica exata** sobre o nível de baixo. Os resultados ficam num hub em Streamlit, onde dá para simular cenários ("e se a NAVI eliminar a FUT?").

> Projeto pessoal de ciência de dados. As previsões dos playoffs são gravadas **com horário, antes de cada jogo**, e avaliadas no fim do evento (13/12/2026).

---

## A ideia: uma cadeia de programações dinâmicas

```
P(round | economia, lado, força dos times)
        │  DP sobre (placar × compra de cada time × bônus de derrota), prorrogação em forma fechada
        ▼
P(mapa)
        │  média sobre a distribuição de vetos (modelo de ban/pick por time)
        ▼
P(série)  MD3 / MD5
        │  propagação exata no chaveamento de 8 times (sem Monte Carlo)
        ▼
P(semi), P(final), P(título), P(3º lugar)
```

**Por que DP em vez de "elevar p à 13ª potência"?** Porque os rounds de CS não são independentes: perder agora deixa o time pobre no round seguinte. A DP carrega a **economia** no estado. Na prática:

- Cada time está numa categoria de compra (eco / force / buy / full), aprendida dos dados.
- Há também um contador de bônus de derrota.
- Uma matriz de transição empírica diz como a compra muda após vitória ou derrota.
- A prorrogação (blocos MR3 que se repetem) é resolvida em forma fechada.
- Uma DP completa de mapa leva ~0,06 s.

## O modelo de round: decomposto

As páginas round a round da HLTV ficam atrás de um desafio da Cloudflare. Para os últimos meses, portanto, **não há economia por round**. Em vez de desistir do nível de round, o modelo separa o problema em duas partes:

```
logit P(A vence o round) = econ(lado, compra_A, compra_B)  +  δ(A, B, mapa, lado)
```

- **`econ`**: o efeito da economia, estimado em ~42 mil rounds profissionais com dados de economia (dataset público [`sneakyzero/cs2-pro-round-economy`](https://huggingface.co/datasets/sneakyzero/cs2-pro-round-economy), mar–abr 2026). Exemplo: CT com compra completa contra TR em eco vence **93%** dos rounds, e o pistol fica em **51%**.
- **`δ`**: a força relativa dos times. Combina diferença de Elo (geral e por mapa), Rating 3.0 e KAST recentes dos jogadores e taxas de rounds como CT/TR por mapa (com shrinkage). O ajuste é por máxima verossimilhança nos **placares de cada tempo** (ex.: `7:5; 6:3`, com o lado de cada time), que a página da partida mostra. A DP converte δ na fração esperada de rounds, e é essa fração que se compara aos placares reais.

Todas as variáveis usam **apenas jogos anteriores** à partida prevista, e há testes automatizados contra vazamento de informação.

## Resultados

### Backtest: PGL Major Singapore (Stages 1–3)
Treino só com os 713 mapas anteriores ao Major; previsão dos 188 mapas e 99 séries do Major em ordem cronológica.

| Modelo | Log-loss mapa | Acerto mapa | Log-loss série | Acerto série |
|---|---|---|---|---|
| Moeda (50%) | 0,693 | 50% | 0,693 | 50% |
| Elo puro | 0,689 | 54,3% | 0,684 | 58,6% |
| **Decomposto + DP** | **0,688** | **58,0%** | **0,676** | **60,6%** |

Nos testes fora do período de treino, o modelo decomposto é **significativamente melhor que o Elo puro**:

| Teste | Decomposto | Elo puro | p |
|---|---|---|---|
| Treino até 1/11, teste em 143 mapas | 0,676 | 0,711 | 0,005 |
| Janela móvel, 331 mapas | 0,680 | 0,699 | 0,02 |

**Leitura honesta:** prever mapas entre times de elite fica perto do cara ou coroa. Com 188 mapas, a diferença sobre o Elo no próprio Major não é significativa.

### Comparação de modelos
Mesmos backtests, com intervalos por bootstrap e teste pareado contra o modelo decomposto:

| Modelo | Major (188) | Até nov. (143) | Janela móvel (331) |
|---|---|---|---|
| Elo puro | 0,689 | 0,711 | 0,699 |
| **Decomposto + DP** | 0,688 | **0,676** | **0,680** |
| Regressão logística | 0,689 | 0,688 | 0,688 |
| XGBoost | 0,687 | 0,689 | 0,690 |
| LightGBM | 0,687 | 0,693 | 0,690 |
| Ensemble DP + XGBoost | 0,685 | 0,680 | 0,683 |

Com ~900 mapas, **o modelo estrutural ganha dos modelos de árvore**. O XGBoost vence por 0,002 no Major (p≈0,9) e perde por 0,01–0,02 nos outros testes. O modelo decomposto ainda é o único que entrega a estrutura de round e de placar.

### Veto
O veto é um modelo de escolha sequencial (softmax sobre as preferências de ban/pick de cada time, com peso maior para o recente), avaliado nas 99 séries do Major fora do treino:

| | Modelo | Frequência global | Aleatório |
|---|---|---|---|
| Acerto de cada ban/pick | **58,6%** | 33,5% | 26,5% |
| Log-loss "quais mapas serão jogados" | **0,485** | 0,562 | 0,573 |

Com mapas independentes, P(vencer a MD3) = p₁p₂ + p₁p₃ + p₂p₃ − 2p₁p₂p₃ é **simétrica na ordem dos mapas**. Por isso o hub agrupa os vetos pelo *conjunto* de mapas.

## Achados

- **As categorias de compra "naturais" não são as da HLTV.** Os vales da densidade do gasto caem em ~$4,9k, **~$16k** e ~$26k; a HLTV usa 5k / 10k / 20k. Na previsão, os métodos empatam dentro do erro padrão. Usar 4 categorias em vez do equipamento contínuo custa só 0,004 de log-loss por round (medido com XGBoost).
- **"O momento é a economia."** Ganhar o round anterior não prevê o próximo além da economia (+1,5 p.p., p=0,11).
- **Entre mapas, há indício de momento.** Quem vence o mapa anterior ganha ~+5 p.p. no seguinte (+0,2 no logit, p≈0,02).
- **As variáveis autorregressivas não ajudaram.** Resíduos das previsões anteriores e resultados defasados não melhoraram o log-loss fora da amostra. O Elo, que já acumula os erros passados, capta o que há para captar.

## O hub (Streamlit)

| Página | O que tem |
|---|---|
| **Chaveamento** | P(semi/final/título/3º) de cada time; modo **"E se?"** (força vencedores e a DP recalcula na hora, mostrando a variação de P(título)); linha do tempo das previsões; caminho de cada time; matriz de confrontos |
| **Times** | Elenco com Rating 3.0/KAST/ADR, pool de mapas, tendência de veto, campanha no Major |
| **Simulador de veto** | Conjuntos de mapas mais prováveis; escolha seus 3 (ou 5) mapas e veja P(série) |
| **Ao vivo** | Mapa de calor de P(vencer o mapa \| placar), mais placar e economia atuais → P(mapa) e P(série) |
| **Confronto** | Dois times lado a lado, mapas prováveis pelo modelo de veto, histórico direto |
| **Modelo** | Metodologia, economia, backtest com calibração, achados e placar "previsão × resultado" |

## Como rodar

Requer Python ≥ 3.11.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"      # Linux/macOS: .venv/bin/python

# 1. dados (HLTV, devagar e com cache local; nada de HTML vai para o repositório)
PYTHONPATH=src python -m cs2pred.hltv.collect --start 2026-09-07 --end 2026-12-07
# 2. economia: categorias de compra e matriz de transição (dataset público do Hugging Face)
PYTHONPATH=src python -m cs2pred.economy.run
# 3. modelo de round: ajuste, backtest e artefatos
PYTHONPATH=src python -m cs2pred.model.backtest
PYTHONPATH=src python -m cs2pred.model.veto
PYTHONPATH=src python -m cs2pred.model.benchmark       # comparação com Elo/logística/XGBoost/LightGBM
# 4. previsões (gravadas com horário, nunca sobrescritas) e atualização ao vivo
PYTHONPATH=src python -m cs2pred.predict --trigger "pre-QF"
PYTHONPATH=src python -m cs2pred.live --once
# 5. hub
streamlit run app/Home.py --theme.base dark

python -m pytest                                      # testes
```

Os dados (`data/`) não são versionados: o código baixa e reconstrói tudo. Os esquemas de cada tabela e as interfaces entre módulos estão em [CONTRACTS.md](CONTRACTS.md).

## Estrutura

```
src/cs2pred/
  hltv/       coleta e parsing (cliente com limite de ritmo e cache)
  economy/    categorias de compra, bônus de derrota, matriz de transição
  dp/         DP de mapa, série e chaveamento
  model/      variáveis, modelo de round decomposto, veto, backtest, comparação de modelos
  predict.py  gera as previsões; live.py atualiza durante os playoffs
app/          hub Streamlit
tests/        testes (pytest)
```

## Limitações

- A economia foi estimada com dados de mar–abr 2026 e pode estar defasada por mudanças de patch.
- Não há dados round a round para set–dez 2026; a força dos times vem dos placares de cada tempo.
- Não foi possível descobrir pela base quem começa o veto, então o modelo faz a média entre as duas ordens.
- O modelo não é atualizado durante os playoffs; só os resultados e os vetos reais entram.

## Próximos passos

Em [docs/ROADMAP.md](docs/ROADMAP.md): retreino com dados round a round, avaliação final das previsões e uma versão **explicável**. Ela vai mostrar *por que* o modelo prevê cada resultado e *o que um time poderia mudar*: veto ótimo, política de economia como processo de decisão, escolha de lado.

## Licença

Código sob licença [MIT](LICENSE). Dados da HLTV e do Hugging Face pertencem às respectivas fontes e não são redistribuídos aqui.
