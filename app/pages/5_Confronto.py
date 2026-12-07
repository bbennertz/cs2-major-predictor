"""Confronto: dois times lado a lado (radar, mapa a mapa, confrontos diretos e mapas prováveis)."""

import plotly.graph_objects as go
import polars as pl
import streamlit as st

import team_data as td
import ui

st.set_page_config(page_title="Confronto - Hub CS2 Major", layout="wide")

ui.page_header("Confronto")

if not td.data_available():
    st.info(
        "Dados processados não encontrados em `data/processed/` (matches, maps, "
        "player_map_stats, vetoes). Rode a coleta do HLTV para ver esta página."
    )
    st.stop()

matches = td.load_matches()
maps = td.load_maps()
players = td.load_player_stats()
vetoes = td.load_vetoes()
asof = td.utc_now()
since = td.window_start(asof)
pool = td.map_names(maps)

names = {**dict(td.playoff_teams()), **td.team_names(matches)}
playoff = [t for t, _ in td.playoff_teams()]
all_ids = sorted(td.team_ids(matches), key=lambda t: names.get(t, str(t)).lower())
options = [t for t in playoff if t in all_ids] or all_ids
if len(options) < 2:
    st.info("São necessários pelo menos dois times nos dados para comparar.")
    st.stop()


def _label(t: int) -> str:
    return names.get(t, f"Time {t}")


c1, c2 = st.columns(2)
team_a = c1.selectbox("Time A", options=all_ids, index=all_ids.index(options[0]),
                      format_func=_label, key="conf_a")
team_b = c2.selectbox("Time B", options=all_ids, index=all_ids.index(options[1]),
                      format_func=_label, key="conf_b")
if team_a == team_b:
    st.warning("Escolha dois times diferentes.")
    st.stop()

# --- Lado a lado -----------------------------------------------------------------------------------
profiles = {t: td.team_profile(matches, maps, players, t, asof) for t in set(options) | {team_a, team_b}}
norm = td.normalize_profiles(profiles)


def _fmt(v, pct=False, digits=2):
    if v is None:
        return "-"
    return f"{v:.0%}" if pct else f"{v:.{digits}f}"


left, right = st.columns(2)
for col, t in ((left, team_a), (right, team_b)):
    p = profiles[t]
    s = td.team_series(matches, t)
    f = td.form_results(s)
    with col:
        st.subheader(_label(t))
        m1, m2 = st.columns(2)
        m1.metric("Rating 3.0 (15 mapas)", _fmt(p["rating"]))
        m2.metric("KAST (15 mapas)", _fmt(p["kast"], pct=True))
        m3, m4 = st.columns(2)
        m3.metric("ADR (15 mapas)", _fmt(p["adr"], digits=1))
        m4.metric("Vitória em mapas (3 meses)", _fmt(p["map_win_rate"], pct=True))
        st.caption(f"Forma: {sum(f)}-{len(f) - sum(f)} nas últimas {len(f)} séries.")

# --- Radar ----------------------------------------------------------------------------------------
axes = list(td.RADAR_AXES)
labels = [td.RADAR_AXES[a] for a in axes]
fig = go.Figure()
for i, t in enumerate((team_a, team_b)):
    r = [norm[t][a] for a in axes]
    raw = [_fmt(profiles[t][a], pct=a in ("kast", "map_win_rate", "form"),
                digits=1 if a == "adr" else 2) for a in axes]
    fig.add_trace(go.Scatterpolar(
        r=r + [r[0]], theta=labels + [labels[0]], fill="toself", name=_label(t),
        line=dict(color=ui.PALETTE[i]), opacity=0.8,
        customdata=raw + [raw[0]],
        hovertemplate="%{theta}: %{customdata}<extra>" + _label(t) + "</extra>",
    ))
fig.update_layout(
    height=420, margin=dict(l=40, r=40, t=30, b=30), paper_bgcolor=ui.BG_TRANSPARENT,
    font=dict(color="#E6EDF3"),
    polar=dict(radialaxis=dict(visible=True, range=[0, 1], showticklabels=False,
                               gridcolor=ui.GRID),
               angularaxis=dict(gridcolor=ui.GRID)),
    legend=dict(orientation="h", y=-0.1),
)
st.plotly_chart(fig, width="stretch")
st.caption("Cada eixo é normalizado entre os times da comparação (0 = o mais fraco, "
           "1 = o mais forte). Os valores reais aparecem ao passar o mouse.")

# --- Mapa a mapa ----------------------------------------------------------------------------------
st.subheader("Mapa a mapa (últimos 3 meses)")
pa = td.map_pool(maps, team_a, pool, since)
pb = td.map_pool(maps, team_b, pool, since)
if pa["played"].sum() + pb["played"].sum() == 0:
    st.caption("Nenhum mapa jogado pelos dois times nos últimos 3 meses.")
else:
    table = pa.select(
        pl.col("mapa").alias("Mapa"),
        pl.col("played").alias(f"{_label(team_a)}: jogados"),
        (pl.col("win_rate") * 100).round(0).alias(f"{_label(team_a)}: vitória (%)"),
    ).join(
        pb.select(
            pl.col("mapa").alias("Mapa"),
            pl.col("played").alias(f"{_label(team_b)}: jogados"),
            (pl.col("win_rate") * 100).round(0).alias(f"{_label(team_b)}: vitória (%)"),
        ),
        on="Mapa", how="left",
    )
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption(f"Mapas com no máximo {td.RARE_MAP_MAX} jogos de um time são pouco representativos.")

# --- Mapas prováveis (heurística) ---------------------------------------------------------------
st.subheader("Mapas prováveis")
prof_a = td.veto_profile(vetoes, matches, team_a, asof, pool)
prof_b = td.veto_profile(vetoes, matches, team_b, asof, pool)
try:  # the veto model (sequential choice, fitted on ban/pick history)
    from cs2pred.model.veto import map_play_probabilities, map_set_distribution

    probs = map_play_probabilities(int(team_a), int(team_b), 3, asof)
    likely = sorted(probs.items(), key=lambda kv: -kv[1])
    st.markdown(" · ".join(f"**{td.pretty_map(m)}** ({p:.0%})" for m, p in likely))
    st.caption("Modelo de veto: probabilidade de cada mapa estar na série numa MD3 (média entre quem começa o veto).")
    sets = map_set_distribution(int(team_a), int(team_b), 3, asof)
    st.dataframe(
        pl.DataFrame([{"Mapas da série": " + ".join(td.pretty_map(x) for x in maps),
                       "Prob.": f"{p:.1%}"} for p, maps in sets[:6]]),
        hide_index=True, width="stretch",
    )
    st.caption("A ordem dos mapas não muda P(vencer a série) quando os mapas são independentes, "
               "por isso as sequências são agrupadas pelo conjunto de mapas.")
except Exception:  # model artefacts missing → fall back to the heuristic
    likely = td.likely_maps(prof_a, prof_b, pool, k=3)
    st.markdown(" · ".join(f"**{td.pretty_map(m)}** ({p:.0%})" for m, p in likely))
    st.caption("Heurística (modelo de veto indisponível): chance de que nenhum dos dois times bana o mapa.")
for t, p in ((team_a, prof_a), (team_b, prof_b)):
    s = td.veto_summary(p)
    if s:
        st.caption(f"{_label(t)}: {s}.")

# --- Confrontos diretos ----------------------------------------------------------------------------
st.subheader("Confrontos diretos")
h2h = td.head_to_head(td.team_series(matches, team_a), team_b)
if h2h.is_empty():
    st.caption("Nenhum confronto direto nos dados.")
else:
    wins_a = int(h2h["won"].sum() or 0)
    st.markdown(f"**{_label(team_a)}** venceu **{wins_a}** de **{h2h.height}** confrontos diretos.")
    st.dataframe(
        pl.DataFrame([
            {"Data": d.strftime("%d/%m/%Y"), "Evento": ev, "Fase": stage or "-",
             "Placar": f"{tm}-{om}", "Vencedor": _label(team_a) if won else _label(team_b)}
            for d, ev, stage, tm, om, won in h2h.select(
                "date", "event_name", "stage", "team_maps", "opp_maps", "won").rows()
        ]),
        hide_index=True, width="stretch",
    )
