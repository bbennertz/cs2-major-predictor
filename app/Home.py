"""Hub de previsões - CS2 Major Singapore 2026.

Run from the repository root:  .venv/Scripts/streamlit run app/Home.py
"""

import streamlit as st

import data
import ui

st.set_page_config(
    page_title="CS2 Major Singapore 2026 - Hub",
    page_icon=None,
    layout="wide",
)

ui.page_header("CS2 Major Singapore 2026 — Hub de previsões")

st.markdown(
    """
Este hub mostra as probabilidades do modelo para os playoffs do PGL Major Singapore 2026
(quartas em 10–11/12, semifinais em 12/12, disputa de 3º lugar e final em 13/12).

As previsões saem de uma cadeia de modelos, em que cada etapa usa a anterior:

1. **P(round)**: probabilidade de vencer um round, dado lado (CT/T), tipo de compra
   da economia, placar e contexto. Vem de um modelo global treinado em partidas de nível S.
2. **P(mapa)**: programação dinâmica exata sobre o placar e a economia de cada time
   (compras, transições de economia e bônus de derrota), usando o P(round) da etapa 1.
3. **P(série)**: a partir de P(mapa), com o veto. Como o veto ainda não é conhecido,
   a série é média sobre uma distribuição de vetos aprendida do histórico de cada time.
   Quando o veto real sair, ele substitui essa distribuição.
4. **P(título)**: propagação exata pelo chaveamento de 8 times, com os resultados já
   decididos. Cada atualização gera um novo snapshot.
"""
)

hist = data.bracket_history()
latest_ts = data.bracket_generated_at()
latest = data.latest_bracket()

col1, col2, col3 = st.columns(3)
col1.metric("Último snapshot (UTC)", data.format_utc(latest_ts))
col2.metric("Gatilho da última atualização", str(latest["trigger"][0]))
col3.metric("Snapshots registrados", str(hist["generated_at"].n_unique()))

st.divider()
st.markdown(
    """
**Páginas**

- **Chaveamento**: bracket com probabilidades por time, tabela e evolução de P(título).
- **Times**, **Simulador de veto**, **Ao vivo**, **Confronto** e **Modelo**: em construção.
"""
)
st.caption(
    "Fonte: `data/predictions/` (append-only). Probabilidades não são certezas; "
    "a avaliação honesta será feita sobre os snapshots pré-jogo."
)
