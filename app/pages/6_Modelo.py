"""Modelo: a cadeia de modelos, economia, backtest, veto, achados e previsão × resultado ao vivo."""

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

import model_data as md
import ui

st.set_page_config(page_title="Modelo - Hub CS2 Major", layout="wide")

ui.page_header("Modelo")
st.caption("Como as probabilidades são construídas, o que foi testado e o que não funcionou.")

# --- 1. Cadeia ---------------------------------------------------------------------------------------
st.header("1. A cadeia de modelos")
st.graphviz_chart(
    """
    digraph G {
      rankdir=LR; bgcolor="transparent";
      node [shape=box, style="rounded,filled", fillcolor="#1f2937", color="#4FC3F7", fontcolor="#E6EDF3", fontname="Helvetica"];
      edge [color="#90A4AE", fontcolor="#90A4AE", fontname="Helvetica", fontsize=10];
      r [label="P(round)\\nEconomia (4 categorias) + Elo, Rating 3.0, lado"];
      m [label="P(mapa)\\nDP exata: placar × economia × bônus de derrota"];
      s [label="P(série)\\nmapas independentes, média sobre o veto"];
      t [label="P(título)\\nchaveamento de 8 times, propagação exata"];
      r -> m [label="transições de compra T"];
      m -> s [label="conjunto de mapas"];
      s -> t [label="Bo3 / Bo5"];
    }
    """,
    width="stretch",
)
st.markdown(
    "- **P(round)**: logit = efeito da economia (categoria de compra de cada time, lado, pistol) + um deslocamento "
    "por confronto estimado de Elo geral e por mapa, Rating 3.0 e KAST recentes, lado e mapa. Só usa dados anteriores à partida.\n"
    "- **P(mapa)**: programação dinâmica exata sobre (placar, lado, compra de cada time, bônus de derrota); "
    "prorrogação resolvida em forma fechada.\n"
    "- **P(série)**: com mapas independentes, depende só do conjunto de mapas; é a média sobre a distribuição "
    "do modelo de veto (ou o veto real, quando conhecido).\n"
    "- **P(título)**: propagação exata no chaveamento de 8 times, com resultados já decididos fixados."
)

# --- 2. Economia -------------------------------------------------------------------------------------
st.header("2. Economia: categorias de compra")
cat = md.chosen_categorizer()
comp = md.read_csv(md.REPORT_ECON_DIR / "categoriser_comparison.csv")
if cat:
    cuts = ", ".join(f"${c:,.0f}".replace(",", ".") for c in cat.get("cuts", []))
    st.markdown(f"Categorizador escolhido: **KDE, K={cat.get('n_categories', 4)}** "
                f"({' / '.join(cat.get('categories', []))}), cortes de valor de equipamento em {cuts}.")
st.info(
    "**Achado:** o corte natural entre force-buy e compra cheia fica em torno de **US$ 16 mil**, "
    "e não nos 10 mil / 20 mil das faixas da HLTV. O categorizador só usa o valor de equipamento, "
    "porque as páginas da HLTV não têm saldo de dinheiro."
)
if comp is not None and not comp.empty:
    show = comp[["method", "K", "logloss", "brier", "cuts", "delta_vs_const"]].copy()
    show.columns = ["método", "K", "log-loss (round)", "Brier", "cortes", "Δ log-loss vs. sem economia"]
    show = show.sort_values("log-loss (round)")
    st.dataframe(show, hide_index=True, width="stretch", column_config={
        "log-loss (round)": st.column_config.NumberColumn(format="%.4f"),
        "Brier": st.column_config.NumberColumn(format="%.4f"),
        "Δ log-loss vs. sem economia": st.column_config.NumberColumn(format="%.4f"),
    })
    st.caption("Log-loss de P(round) com validação agrupada por mapa (menor é melhor). "
               "K=4 por KDE e GMM 1D ficam praticamente empatados; as faixas da HLTV ficam ligeiramente atrás.")
else:
    st.info("`categoriser_comparison.csv` não encontrado em `data/reports/economy/`.")

imgs = [
    ("equip_hist_kde_winrate", "Histograma de equipamento, densidade (KDE) e taxa de vitória"),
    ("equip_vs_balance_density", "Equipamento × saldo: densidade (só nos dados de demonstração)"),
    ("equip_vs_balance_winrate", "Equipamento × saldo: taxa de vitória"),
]
found = [(k, t) for k, t in imgs if (md.REPORT_ECON_DIR / f"{k}.png").is_file()]
if found:
    tabs = st.tabs([t for _, t in found])
    for tab, (k, t) in zip(tabs, found):
        with tab:
            st.image(str(md.REPORT_ECON_DIR / f"{k}.png"), width="stretch")
            html_path = md.REPORT_ECON_DIR / f"{k}.html"
            if html_path.is_file() and st.toggle("Carregar versão interativa (arquivo grande)", key=f"tg_{k}"):
                components.html(html_path.read_text(encoding="utf-8"), height=650, scrolling=True)
else:
    st.info("Gráficos de economia não encontrados em `data/reports/economy/`.")

# --- 3. Backtest -------------------------------------------------------------------------------------
st.header("3. Backtest nas fases do Major de Singapura")
bt_maps = md.read_parquet(md.MODEL_DIR / "backtest_maps.parquet")
bt_series = md.read_parquet(md.MODEL_DIR / "backtest_series.parquet")
mt = md.metrics_table(bt_maps)
if mt is None:
    st.info("Backtest não encontrado em `data/interim/model/` (backtest_maps.parquet).")
else:
    cfg = {
        "log-loss": st.column_config.NumberColumn(format="%.4f"),
        "Brier": st.column_config.NumberColumn(format="%.4f"),
        "acurácia": st.column_config.NumberColumn(format="percent"),
    }
    st.subheader(f"Por mapa (n = {int(mt['n'].iloc[0])})")
    st.dataframe(mt, hide_index=True, width="stretch", column_config=cfg)
    diff = md.paired_ll_diff(bt_maps)
    if diff:
        st.caption(
            f"Decomposto menos Elo, diferença de log-loss: {diff['mean']:+.4f} "
            f"(IC 95% bootstrap [{diff['lo']:+.4f}, {diff['hi']:+.4f}])."
        )
    st.warning(
        "O sinal por mapa é fraco: log-loss ≈ 0,688 contra 0,693 de uma moeda. "
        f"Com {int(mt['n'].iloc[0])} mapas, as diferenças entre os modelos não são estatisticamente significativas."
    )

    ms = md.metrics_table(bt_series)
    if ms is not None:
        st.subheader(f"Por série (n = {int(ms['n'].iloc[0])}, mapas jogados e ordem real do veto)")
        st.dataframe(ms, hide_index=True, width="stretch", column_config=cfg)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="#90A4AE"),
                             name="perfeita", hoverinfo="skip"))
    for col, label, colour in (("p_base", "Decomposto", ui.PALETTE[0]), ("p_elo", "Elo apenas", ui.PALETTE[1])):
        rel = md.reliability(bt_maps, col)
        if rel is None:
            continue
        fig.add_trace(go.Scatter(
            x=rel["p"], y=rel["obs"], mode="lines+markers", name=label, line=dict(color=colour),
            marker=dict(size=np.clip(rel["n"] / 1.5, 6, 22)), customdata=rel["n"],
            hovertemplate="previsto %{x:.2f}<br>observado %{y:.2f}<br>n=%{customdata}<extra>" + label + "</extra>",
        ))
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=ui.BG_TRANSPARENT, plot_bgcolor=ui.BG_TRANSPARENT,
        height=420, margin=dict(l=10, r=10, t=40, b=10),
        title=dict(text="Calibração por mapa (6 faixas de quantil)", font=dict(size=13)),
        xaxis=dict(title="P prevista (time 1 vence o mapa)", range=[0.25, 0.8], gridcolor=ui.GRID),
        yaxis=dict(title="frequência observada", range=[0.2, 0.95], gridcolor=ui.GRID),
        legend=dict(orientation="h", y=-0.25),
    )
    st.plotly_chart(fig, width="stretch")
    st.caption("Com ~30 mapas por faixa, o erro padrão de cada ponto é de cerca de 9 p.p.; "
               "o desvio em relação à diagonal é compatível com ruído.")

# --- 4. Veto -----------------------------------------------------------------------------------------
st.header("4. Avaliação do modelo de veto")
veto_md = md.read_text(md.REPORT_MODEL_DIR / "veto.md")
held = md.md_section(veto_md, "Held-out evaluation")
veto_eval = md.read_parquet(md.MODEL_DIR / "veto_eval.parquet")
if veto_eval is not None and not veto_eval.empty:
    ve = veto_eval.rename(columns={
        "subset": "subconjunto", "ll_model": "LL modelo", "ll_global": "LL global", "ll_uniform": "LL uniforme",
        "acc_model": "acerto modelo", "acc_global": "acerto global", "acc_uniform": "acerto uniforme"})
    ve["subconjunto"] = ve["subconjunto"].replace({"all choices": "todas as escolhas", "bans": "bans", "picks": "picks"})
    st.dataframe(ve, hide_index=True, width="stretch", column_config={
        c: st.column_config.NumberColumn(format="%.3f") for c in ve.columns if c.startswith("LL")
    } | {c: st.column_config.NumberColumn(format="percent") for c in ve.columns if c.startswith("acerto")})
    st.caption("Log-verossimilhança média por escolha de veto no Major de Singapura (99 séries, parâmetros ajustados "
               "só nas séries anteriores). O modelo acerta ~59% das escolhas contra ~27% de um sorteio uniforme.")
elif held:
    st.markdown(held)
else:
    st.info("Avaliação do veto não encontrada (`veto_eval.parquet` / `veto.md`).")
if veto_md:
    with st.expander("Relatório completo do modelo de veto"):
        st.markdown(veto_md)

# --- 5. Achados --------------------------------------------------------------------------------------
st.header("5. Achados")
st.markdown(
    "- **Features autorregressivas não ajudaram fora da amostra.** Resíduos e lags de resultados recentes "
    "pioraram ou empataram o log-loss em pelo menos um dos dois testes (Major e pré-Major); ficou a variante `base`.\n"
    "- **Momentum dentro do mapa não é significativo além da economia:** ganhar o round anterior vale +1,5 p.p. "
    "(p = 0,11) controlando as categorias de compra e o bônus de derrota; a validação cruzada não melhora, "
    "então não entrou no modelo.\n"
    "- **Efeito do mapa anterior na série é limítrofe:** ganhar o mapa anterior soma cerca de +0,2 logit "
    "(p ≈ 0,02), mas o IC é largo e a variante do modelo decomposto dá p = 0,048.\n"
    "- **Corte natural da economia ≈ US$ 16 mil**, diferente das faixas de 10 mil / 20 mil da HLTV."
)
bt_md = md.read_text(md.REPORT_MODEL_DIR / "backtest.md")
auto = md.md_section(bt_md, "Autoregressive")
if auto:
    with st.expander("Componentes autorregressivos: com / sem"):
        st.markdown(auto)

# --- 6. Previsão x resultado ------------------------------------------------------------------------
st.header("6. Previsão × resultado nos playoffs")
sc = md.scorecard()
if sc.empty:
    st.info(
        "Ainda não há séries decididas no playoff. Assim que o primeiro resultado entrar em "
        "`config/bracket.yaml`, esta seção compara a última previsão anterior à partida com o desfecho."
    )
else:
    nm = md.scorecard_names()
    table = pd.DataFrame({
        "série": sc["slot"],
        "confronto": [f"{nm.get(int(a), a)} x {nm.get(int(b), b)}" for a, b in zip(sc.team_a, sc.team_b)],
        "P(1º time vence)": sc["p_a"],
        "desfecho": np.where(sc["y"] > 0.5, "1º time venceu", "1º time perdeu"),
        "P(vencedor)": np.where(sc["y"] > 0.5, sc["p_a"], 1 - sc["p_a"]),
        "snapshot": sc["generated_at"].dt.strftime("%Y-%m-%d %H:%M UTC"),
    })
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "P(1º time vence)": st.column_config.NumberColumn(format="percent"),
        "P(vencedor)": st.column_config.NumberColumn(format="percent"),
    })
    p = np.clip(sc["p_a"].to_numpy(float), 1e-6, 1 - 1e-6)
    y = sc["y"].to_numpy(float)
    k1, k2, k3 = st.columns(3)
    k1.metric("Séries decididas", len(sc))
    k2.metric("Brier", f"{((p - y) ** 2).mean():.3f}", help="Referência: 0,250 para sempre prever 50%.")
    k3.metric("Log-loss", f"{-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean():.3f}",
              help=f"Referência: {math.log(2):.3f} para sempre prever 50%.")
    hits = int(((p > 0.5) == (y > 0.5)).sum())
    st.caption(f"Favorito do modelo venceu em {hits} de {len(sc)} séries. Amostra muito pequena: "
               "leia como ilustração, não como avaliação.")
