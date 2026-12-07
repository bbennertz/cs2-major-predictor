"""Simulador de veto: conjuntos de mapas prováveis, P(série) por conjunto e conjunto personalizado."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import model_data as md
import team_data as td
import ui

st.set_page_config(page_title="Simulador de veto - Hub CS2 Major", layout="wide")

ui.page_header("Simulador de veto")
st.caption(
    "Com mapas independentes, P(série) depende só do conjunto de mapas jogados (a ordem não importa). "
    "O modelo de veto dá a distribuição de conjuntos; aqui você também monta o seu."
)

teams = td.playoff_teams()
if len(teams) < 2:
    st.info("Times do playoff não encontrados em `config/bracket.yaml`.")
    st.stop()
if not md.model_available():
    st.info(
        "Artefatos do modelo não encontrados em `data/interim/model/` "
        "(round_model.npz/json/history). Rode o treino do modelo para usar este simulador."
    )
    st.stop()
if not md.veto_available():
    st.info("`data/processed/vetoes.parquet` não encontrado: o modelo de veto precisa dele.")
    st.stop()

names = dict(teams)
ids = [t for t, _ in teams]
colours = ui.all_team_colours()
asof = md.asof_today()


def _label(t: int) -> str:
    return names.get(t, f"Time {t}")


c1, c2, c3 = st.columns([2, 2, 1])
by_name = {_label(t): t for t in ids}
team_a = by_name[c1.selectbox("Time A", list(by_name), index=0, key="vs_a")]
team_b = by_name[c2.selectbox("Time B", list(by_name), index=1, key="vs_b")]
best_of = c3.radio("Formato", [3, 5], horizontal=True, format_func=lambda b: f"Bo{b}", key="vs_bo")
if team_a == team_b:
    st.warning("Escolha dois times diferentes.")
    st.stop()
name_a, name_b = _label(team_a), _label(team_b)
col_a = colours.get(name_a, ui.PALETTE[0])
col_b = colours.get(name_b, ui.PALETTE[1])

pm_table = md.p_map_table(team_a, team_b, asof)
sets = md.veto_sets(team_a, team_b, best_of, asof)
if pm_table is None or not sets:
    st.info("Não foi possível calcular as probabilidades do modelo para este confronto.")
    st.stop()
p_avg = {m: v["avg"] for m, v in pm_table.items()}


def _fmt_set(ms) -> str:
    return " · ".join(td.pretty_map(m) for m in ms)


# --- Conjuntos mais prováveis -----------------------------------------------------------------------
rows = []
expected = 0.0
for p, ms in sets:
    ps = md.series_prob_for_maps(p_avg, ms, best_of)
    expected += p * ps
    rows.append({"Conjunto de mapas": _fmt_set(ms), "P(conjunto)": p * 100, f"P({name_a} vence a série)": ps * 100})
top = pd.DataFrame(rows).head(10)

st.subheader("Conjuntos de mapas mais prováveis")
m1, m2 = st.columns(2)
m1.metric(f"P({name_a} vence a série) esperada", f"{expected:.1%}",
          help="Média de P(série | conjunto) sobre a distribuição de veto do modelo (lado inicial médio).")
m2.metric(f"P({name_b} vence a série) esperada", f"{1 - expected:.1%}")
st.dataframe(
    top, hide_index=True, width="stretch",
    column_config={
        "P(conjunto)": st.column_config.ProgressColumn("P(conjunto)", format="%.1f%%", min_value=0,
                                                        max_value=float(top["P(conjunto)"].max()) or 1.0),
        f"P({name_a} vence a série)": st.column_config.NumberColumn(format="%.1f%%"),
    },
)

# --- Conjunto personalizado --------------------------------------------------------------------------
st.subheader("Monte o seu conjunto")
default = list(sets[0][1])
picked = [m.lower() for m in st.multiselect(
    f"Escolha exatamente {best_of} mapas", [td.pretty_map(m) for m in md.MAP_POOL],
    default=[td.pretty_map(m) for m in default], key=f"vs_maps_{best_of}",
)]
if len(picked) != best_of:
    st.info(f"Selecione exatamente {best_of} mapas (agora: {len(picked)}).")
    st.stop()

with st.expander("Lado inicial por mapa (opcional)"):
    st.caption(f"Lado em que {name_a} começa cada mapa. Padrão: média dos dois lados.")
    side_choice: dict[str, str] = {}
    cols = st.columns(len(picked))
    for col, mp in zip(cols, picked):
        side_choice[mp] = col.selectbox(
            td.pretty_map(mp), ["média", "CT", "TR"], key=f"vs_side_{mp}",
        )
side_key = {"média": "avg", "CT": "ct", "TR": "t"}
p_set = {mp: pm_table[mp][side_key[side_choice[mp]]] for mp in picked}

decider = st.selectbox(
    "Mapa decisivo (opcional)", ["Média do modelo"] + [td.pretty_map(m) for m in picked],
    key="vs_decider",
    help="A distribuição de placar da série depende de qual mapa é o decisivo; P(série) não.",
)

p_series = md.series_prob_for_maps(p_set, picked, best_of)
delta_pp = (p_series - expected) * 100

k1, k2, k3 = st.columns(3)
k1.metric(f"P({name_a} vence a série), conjunto escolhido", f"{p_series:.1%}", delta=f"{delta_pp:+.1f} p.p. vs. esperado")
k2.metric("P(série) esperada (veto do modelo)", f"{expected:.1%}")
k3.metric("Efeito do conjunto", f"{delta_pp:+.1f} p.p.")
who = name_a if delta_pp >= 0 else name_b
st.write(f"Esse conjunto de mapas muda P(série) em **{abs(delta_pp):.1f} p.p.** a favor de {who}, "
         "em relação à média sobre o veto do modelo.")

left, right = st.columns(2)
with left:
    fig = go.Figure()
    maps_l = [td.pretty_map(m) for m in picked]
    fig.add_bar(name=name_a, y=maps_l, x=[p_set[m] * 100 for m in picked], orientation="h", marker_color=col_a,
                text=[f"{p_set[m]:.0%}" for m in picked], textposition="inside",
                hovertemplate="%{y}: " + name_a + " vence %{x:.1f}%<extra></extra>")
    fig.add_bar(name=name_b, y=maps_l, x=[(1 - p_set[m]) * 100 for m in picked], orientation="h", marker_color=col_b,
                text=[f"{1 - p_set[m]:.0%}" for m in picked], textposition="inside",
                hovertemplate="%{y}: " + name_b + " vence %{x:.1f}%<extra></extra>")
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=ui.BG_TRANSPARENT, plot_bgcolor=ui.BG_TRANSPARENT, barmode="stack",
        height=120 + 55 * len(picked), margin=dict(l=10, r=10, t=40, b=10),
        title=dict(text="P(vencer cada mapa)", font=dict(size=13)),
        xaxis=dict(range=[0, 100], title="%", gridcolor=ui.GRID), legend=dict(orientation="h", y=-0.25),
        yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig, width="stretch")
with right:
    seqs = md.veto_sequences(team_a, team_b, best_of, asof) or []
    try:
        dist = md.series_scores_for_set(p_set, tuple(picked), best_of,
                                         None if decider == "Média do modelo" else decider.lower(), seqs)
        scores = {f"{a}-{b}": p for (a, b), p in dist.items()}
        st.plotly_chart(ui.score_figure(scores, name_a, name_b, col_a, col_b), width="stretch")
    except Exception:  # noqa: BLE001
        st.info("Não foi possível calcular a distribuição de placar para este conjunto.")

st.caption(
    "P(mapa) vem do modelo de rounds + programação dinâmica sobre placar × economia, com lado inicial médio "
    "(ou o lado escolhido). Distribuição de conjuntos: modelo de veto treinado no histórico de bans e picks."
)
