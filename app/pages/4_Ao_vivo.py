"""Ao vivo / mapa: P(vencer o mapa) por placar × economia, estado ao vivo e contexto da série."""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

import model_data as md
import team_data as td
import ui

st.set_page_config(page_title="Ao vivo - Hub CS2 Major", layout="wide")

ui.page_header("Ao vivo / mapa")

teams = td.playoff_teams()
if len(teams) < 2:
    st.info("Times do playoff não encontrados em `config/bracket.yaml`.")
    st.stop()
if not md.model_available():
    st.info(
        "Artefatos do modelo não encontrados em `data/interim/model/` "
        "(round_model.npz/json/history). Rode o treino do modelo para usar esta página."
    )
    st.stop()

names = dict(teams)
ids = [t for t, _ in teams]
colours = ui.all_team_colours()
asof = md.asof_today()


def _label(t: int) -> str:
    return names.get(t, f"Time {t}")


c1, c2, c3, c4 = st.columns([2, 2, 1.5, 1.5])
by_name = {_label(t): t for t in ids}
team_a = by_name[c1.selectbox("Time A", list(by_name), index=0, key="lv_a")]
team_b = by_name[c2.selectbox("Time B", list(by_name), index=1, key="lv_b")]
map_name = c3.selectbox("Mapa", [td.pretty_map(m) for m in md.MAP_POOL], key="lv_map").lower()
start = c4.radio("Time A começa de", ["CT", "TR"], horizontal=True, key="lv_side")
if team_a == team_b:
    st.warning("Escolha dois times diferentes.")
    st.stop()
name_a, name_b = _label(team_a), _label(team_b)
col_a = colours.get(name_a, ui.PALETTE[0])
col_b = colours.get(name_b, ui.PALETTE[1])
a_start = "ct" if start == "CT" else "t"

tables = md.live_tables(team_a, team_b, map_name, a_start, asof)
if tables is None:
    st.info("Não foi possível calcular as tabelas do modelo para este confronto.")
    st.stop()
score_tbl, dist_tbl = tables

# --- Estado ao vivo -------------------------------------------------------------------------------
st.subheader("Estado do mapa")
s1, s2, s3, s4, s5 = st.columns(5)
sa = int(s1.number_input(f"Placar {name_a}", 0, 12, 6, key="lv_sa"))
sb = int(s2.number_input(f"Placar {name_b}", 0, 12, 4, key="lv_sb"))
is_ot = sa >= 12 and sb >= 12
pistol = (sa + sb) in (0, 12) and not is_ot
BUYS = ["eco", "force", "buy", "full"]
if pistol:
    s3.selectbox(f"Compra {name_a}", ["pistol"], key="lv_ba_p", disabled=True)
    s4.selectbox(f"Compra {name_b}", ["pistol"], key="lv_bb_p", disabled=True)
    buy_a = buy_b = "pistol"
else:
    buy_a = BUYS.index(s3.selectbox(f"Compra {name_a}", BUYS, index=3, key="lv_ba"))
    buy_b = BUYS.index(s4.selectbox(f"Compra {name_b}", BUYS, index=3, key="lv_bb"))
lb_cols = st.columns(2)
lb_a = int(lb_cols[0].slider(f"Bônus de derrota {name_a} (nível)", 0, 4, 1, key="lv_lba"))
lb_b = int(lb_cols[1].slider(f"Bônus de derrota {name_b} (nível)", 0, 4, 1, key="lv_lbb"))

round_num = sa + sb + 1
if is_ot:
    st.caption("Prorrogação: a economia é reiniciada a cada bloco, então compra e bônus não influenciam.")
elif pistol:
    st.caption(f"Round {round_num} é pistol: compra fixa.")

p_map_live = md.live_map_prob(team_a, team_b, map_name, a_start, asof, (sa, sb, buy_a, buy_b, lb_a, lb_b))
if p_map_live is None:
    st.warning("Estado inválido para o modelo (placar/economia inconsistentes).")
    st.stop()

big1, big2 = st.columns([1, 1])
with big1:
    st.markdown(
        f"<div style='font-size:3.2rem;font-weight:700;color:{col_a};line-height:1.1'>{p_map_live:.1%}</div>"
        f"<div style='opacity:.75'>P({name_a} vence o mapa) · {name_a} {sa} × {sb} {name_b} · round {round_num if not is_ot else 'OT'}</div>",
        unsafe_allow_html=True,
    )
    st.progress(float(min(max(p_map_live, 0.0), 1.0)))

# --- Contexto da série -----------------------------------------------------------------------------
with big2:
    bo = st.radio("Formato da série", [3, 5], horizontal=True, format_func=lambda b: f"Bo{b}", key="lv_bo")
    need = bo // 2 + 1
    w1, w2 = st.columns(2)
    wa = int(w1.number_input(f"Mapas vencidos {name_a}", 0, need - 1, 0, key=f"lv_wa_{bo}"))
    wb = int(w2.number_input(f"Mapas vencidos {name_b}", 0, need - 1, 0, key=f"lv_wb_{bo}"))
    pm = md.p_map_table(team_a, team_b, asof) or {}
    play = md.play_probs(team_a, team_b, bo, asof) or {}
    if pm:
        wts = np.array([play.get(m, 1.0) for m in pm])
        wts = wts / wts.sum() if wts.sum() > 0 else np.full(len(pm), 1 / len(pm))
        p_future = float(sum(w * pm[m]["avg"] for w, m in zip(wts, pm)))
    else:
        p_future = 0.5
    p_ser = md.live_series_prob(p_future, p_map_live, bo, wa, wb)
    if p_ser is None:
        st.warning("Contagem de mapas inconsistente.")
    else:
        st.metric(f"P({name_a} vence a série)", f"{p_ser:.1%}",
                  help="Mapa atual com a probabilidade ao vivo; mapas seguintes pela média do modelo (ponderada por P(jogado)).")
        st.caption(f"Série Bo{bo}: {name_a} {wa} × {wb} {name_b}, mapa atual {td.pretty_map(map_name)}.")

st.caption("Probabilidade calculada por programação dinâmica sobre placar × economia.")

# --- Heatmap ----------------------------------------------------------------------------------------
st.subheader("P(Time A vence o mapa) por placar")
z = np.full((13, 13), np.nan)
for r in score_tbl.itertuples():
    if r.score_a <= 12 and r.score_b <= 12 and r.p_reach > 1e-4:
        z[r.score_a, r.score_b] = r.p_win_a
text = [["" if np.isnan(v) else f"{v * 100:.0f}" for v in row] for row in z]
fig = go.Figure(go.Heatmap(
    z=z, x=list(range(13)), y=list(range(13)), zmin=0, zmax=1,
    colorscale=[[0, col_b], [0.5, "#2b2f36"], [1, col_a]],
    text=text, texttemplate="%{text}", textfont=dict(size=11),
    colorbar=dict(title=f"P({name_a})", tickformat=".0%"),
    hovertemplate=f"{name_a} %{{y}} × %{{x}} {name_b}<br>P({name_a} vence)=%{{z:.1%}}<extra></extra>",
))
fig.add_trace(go.Scatter(x=[sb], y=[sa], mode="markers", showlegend=False, hoverinfo="skip",
                         marker=dict(symbol="square-open", size=34, color="#FFFFFF", line=dict(width=3))))
fig.update_layout(
    template="plotly_dark", paper_bgcolor=ui.BG_TRANSPARENT, plot_bgcolor=ui.BG_TRANSPARENT,
    height=560, margin=dict(l=10, r=10, t=30, b=10),
    xaxis=dict(title=f"Rounds de {name_b}", dtick=1, constrain="domain"),
    yaxis=dict(title=f"Rounds de {name_a}", dtick=1, scaleanchor="x", autorange=True),
)
st.plotly_chart(fig, width="stretch")
st.caption("Placares regulamentares 0..12; células inalcançáveis (probabilidade de passar por ali ≈ 0) ficam vazias. "
           "Cada célula marginaliza a economia pela distribuição de estados alcançados. Quadrado branco: placar atual.")

# --- Placar final -----------------------------------------------------------------------------------
st.subheader("Distribuição do placar final (desde o início do mapa)")
d = dist_tbl.copy()
order_b = [f"{x}-13" for x in range(12)]
order_a = [f"13-{x}" for x in range(11, -1, -1)]
prob = {r.outcome + ("" if r.outcome != "OT" else f" ({r.winner})"): float(r.prob) for r in d.itertuples()}
labels = order_b + ["OT (B)", "OT (A)"] + order_a
fig2 = go.Figure(go.Bar(
    x=labels, y=[prob.get(k, 0.0) * 100 for k in labels],
    marker_color=[col_b if (k in order_b or k == "OT (B)") else col_a for k in labels],
    hovertemplate="%{x}: %{y:.1f}%<extra></extra>",
))
fig2.update_layout(
    template="plotly_dark", paper_bgcolor=ui.BG_TRANSPARENT, plot_bgcolor=ui.BG_TRANSPARENT,
    height=320, margin=dict(l=10, r=10, t=30, b=10),
    yaxis=dict(title="%", gridcolor=ui.GRID), xaxis=dict(type="category", title=f"{name_a} – {name_b}"),
)
st.plotly_chart(fig2, width="stretch")
st.caption(f"{name_a} em {col_a}, {name_b} em {col_b}. 'OT' agrega todas as prorrogações. "
           "Probabilidade calculada por programação dinâmica sobre placar × economia.")
