"""Chaveamento interativo: E se?, linha do tempo, detalhe do confronto, caminho do time,
matriz de confrontos e evolução de P(título)."""

import pandas as pd
import streamlit as st

import bracket_tools as bt
import data
import ui

st.set_page_config(page_title="Chaveamento - Hub CS2 Major", layout="wide")

ui.page_header("Chaveamento")

hist = data.bracket_history()
names = data.team_names()
colours = ui.all_team_colours()
cfg = data.bracket_config()
slots = [m.id for m in cfg.matches]
spec = {m.id: m for m in cfg.matches}


def nm(t: int) -> str:
    return names.get(int(t), f"Time {t}")


def col(t: int) -> str:
    return colours.get(nm(t), "#90A4AE")


# --- Linha do tempo ---------------------------------------------------------------------------
snaps = data.snapshot_options()
latest_ts = snaps[-1][0]
if len(snaps) > 1:
    labels = {f"{data.format_utc(ts)} · {tr}": ts for ts, tr in snaps}
    chosen = st.select_slider(
        "Linha do tempo: snapshot do modelo", options=list(labels),
        value=list(labels)[-1], key="tl_ts",
    )
    sel_ts = labels[chosen]
else:
    sel_ts = latest_ts
is_latest = sel_ts == latest_ts
snap = data.bracket_at(sel_ts)
st.caption(f"Snapshot exibido: {data.format_utc(sel_ts)} · gatilho: {dict(snaps)[sel_ts]}"
           + ("" if is_latest else " (histórico: resultados oficiais não aplicados)"))

locked = data.locked_results() if is_latest else {}
index = data.pairwise_index(sel_ts)
p_series = data.series_prob_fn(index)
if data.bracket_source() == "real" and data.pairwise_source() == "mock":
    st.warning("Ainda não há `pairwise_*.parquet` real: o modo \"E se?\" usa uma matriz de "
               "confrontos de exemplo e é apenas ilustrativo.")

# --- Estado do "E se?" ------------------------------------------------------------------------
MODEL = "modelo"


def _reset() -> None:
    for s in slots:
        st.session_state[f"wi_{s}"] = MODEL
    st.session_state.pop("pair_sel", None)


forced_raw = {}
for s in slots:
    v = st.session_state.get(f"wi_{s}", MODEL)
    if v not in (None, MODEL):
        forced_raw[s] = int(v)
clean, sup = bt.analyse(cfg, forced_raw, locked)

try:
    base = bt.scenario(cfg, p_series, {}, locked)
    sc = bt.scenario(cfg, p_series, clean, locked)
except ValueError as exc:  # inconsistent official results in bracket.yaml
    st.error(f"Não foi possível recalcular a chave: {exc}")
    st.stop()
delta = bt.delta_champion(sc, base)
any_forced = bool(clean)

# --- Métricas (top 3 do cenário) --------------------------------------------------------------
top3 = sorted(sc.probs.items(), key=lambda kv: -kv[1]["p_champion"])[:3]
for c, (t, r) in zip(st.columns(3), top3):
    c.metric(f"Favorito ao título: {nm(t)}", f"{r['p_champion']:.1%}",
             delta=f"{delta[t]:+.1f} p.p." if any_forced else None)

# --- Seleção por clique / estado compartilhado ------------------------------------------------
team_options = [nm(t) for t, _ in sorted(base.probs.items(), key=lambda kv: -kv[1]["p_champion"])]
if st.session_state.get("team_sel") not in team_options:
    st.session_state["team_sel"] = team_options[0]
if st.session_state.get("match_sel") not in slots:
    st.session_state["match_sel"] = slots[0]

tab_chave, tab_time, tab_matriz, tab_evo = st.tabs(
    ["Chave e E se?", "Caminho do time", "Matriz de confrontos", "Evolução"]
)

with tab_chave:
    col_fig, col_ctl = st.columns([3, 2])

    with col_ctl:
        st.subheader("E se?")
        st.caption("Force o vencedor de cada confronto e veja a chave recalculada na hora. "
                   "As semis, a final e o 3º lugar oferecem só os times que ainda podem chegar lá.")
        st.button("Resetar", on_click=_reset, key="wi_reset")
        for m in cfg.matches:
            s = m.id
            sp = sup[s]
            if s in locked:
                st.markdown(f"**{s}**: {nm(locked[s])} (resultado oficial)")
                continue
            cands = list(dict.fromkeys(sp.sa + sp.sb))
            if s.startswith("QF"):
                label = f"{s}: {nm(sp.sa[0])} vs {nm(sp.sb[0])}"
            else:
                label = f"{s}: vencedor"
            opts = [MODEL, *cands]
            if st.session_state.get(f"wi_{s}") not in opts:
                st.session_state[f"wi_{s}"] = MODEL
            st.segmented_control(
                label, opts, key=f"wi_{s}",
                format_func=lambda o: "Modelo" if o == MODEL else nm(o),
            )

        # (re)compute with the widget values of this run
        forced = {s: int(st.session_state[f"wi_{s}"]) for s in slots
                  if st.session_state.get(f"wi_{s}") not in (None, MODEL)}
        if forced != forced_raw:
            clean, sup = bt.analyse(cfg, forced, locked)
            sc = bt.scenario(cfg, p_series, clean, locked)
            delta = bt.delta_champion(sc, base)
            any_forced = bool(clean)
        st.plotly_chart(
            ui.delta_figure([(nm(t), v) for t, v in delta.items()]),
            width="stretch", key="delta_chart",
        )

    team_sel_id = next((t for t in base.probs if nm(t) == st.session_state["team_sel"]), None)
    with col_fig:
        fig = ui.bracket_figure(
            cfg, sc.probs, base.probs, sc.dists, sc.results, locked, names, colours,
            highlight=team_sel_id if st.session_state.get("hl_on", True) else None,
            selected=st.session_state["match_sel"],
        )
        event = st.plotly_chart(fig, width="stretch", key="bracket_chart",
                                on_select="rerun", selection_mode="points")
        st.caption("Clique num card para detalhar o confronto (quartas: também escolhe o time "
                   "para o caminho destacado). Se o clique não responder, use o seletor abaixo.")

    # Click -> match/team selection (applied once per new click).
    pts = []
    try:
        pts = list(event.selection.points)
    except Exception:  # noqa: BLE001
        pts = []
    if pts:
        cd = pts[-1].get("customdata")
        cd = cd[0] if isinstance(cd, (list, tuple)) and cd else cd
        if isinstance(cd, str) and cd != st.session_state.get("_last_click"):
            st.session_state["_last_click"] = cd
            slot_c, _, tid = cd.partition("|")
            if slot_c in slots:
                st.session_state["match_sel"] = slot_c
                if tid.isdigit() and int(tid) in base.probs:
                    st.session_state["team_sel"] = nm(int(tid))
                st.rerun()
    else:
        st.session_state["_last_click"] = None

    # --- Tabela ---
    st.subheader("Probabilidades por time" + (" (cenário E se?)" if any_forced else ""))
    rows = []
    for t, r in sc.probs.items():
        rows.append({
            "Time": nm(t), "P(semifinal)": 100 * r["p_sf"], "P(final)": 100 * r["p_final"],
            "P(título)": 100 * r["p_champion"], "P(3º lugar)": 100 * r["p_third"],
            "Δ título (p.p.)": delta[t],
        })
    table = pd.DataFrame(rows).sort_values("Δ título (p.p.)" if any_forced else "P(título)",
                                           ascending=False)
    styled = table.style.map(
        lambda v: "color: #81C784" if v > 0.005 else ("color: #E57373" if v < -0.005 else ""),
        subset=["Δ título (p.p.)"],
    )
    pb = {c: st.column_config.ProgressColumn(c, format="%.1f%%", min_value=0, max_value=100)
          for c in ("P(semifinal)", "P(final)", "P(título)", "P(3º lugar)")}
    st.dataframe(
        styled, hide_index=True, width="stretch",
        column_config={"Time": st.column_config.TextColumn("Time"), **pb,
                       "Δ título (p.p.)": st.column_config.NumberColumn(
                           "Δ título (p.p.)", format="%+.2f")},
    )
    st.caption("Clique nos cabeçalhos para ordenar. Com um cenário ativo a tabela vem ordenada "
               "pela variação de P(título) em relação ao modelo.")

    # --- Detalhe do confronto ---
    st.subheader("Detalhe do confronto")
    st.selectbox(
        "Confronto", slots, key="match_sel",
        format_func=lambda s: (f"{s}: {nm(spec[s].a)} vs {nm(spec[s].b)}" if s.startswith("QF")
                               else f"{s} ({bt.STAGE_LABEL[spec[s].stage]})"),
    )
    slot = st.session_state["match_sel"]
    dist = sc.dists[slot]
    pairs = bt.match_pairs(dist)
    pair_opts = [(a, b) for a, b, _ in pairs]
    joint = {(a, b): p for a, b, p in pairs}
    if st.session_state.get("pair_sel") not in pair_opts:
        st.session_state["pair_sel"] = pair_opts[0] if pair_opts else None
    if len(pair_opts) > 1:
        st.selectbox("Confronto possível", pair_opts, key="pair_sel",
                     format_func=lambda p: f"{nm(p[0])} vs {nm(p[1])} ({joint[p]:.0%})")
    pair = st.session_state.get("pair_sel")
    if pair is None:
        st.info("Este confronto já está definido por um resultado.")
    else:
        a, b = pair
        bo = spec[slot].best_of
        row = index.get((a, b, bo))
        if row is None:
            st.info("Sem dados de pairwise para este confronto.")
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric(f"P({nm(a)} vence a série)", f"{row['p_a']:.1%}")
            m2.metric(f"P({nm(b)} vence a série)", f"{1 - row['p_a']:.1%}")
            m3.metric("Chance deste confronto ocorrer", f"{joint[pair]:.0%}")
            c1, c2 = st.columns(2)
            if row["scores"]:
                c1.plotly_chart(ui.score_figure(row["scores"], nm(a), nm(b), col(a), col(b)),
                                width="stretch", key="score_chart")
            else:
                c1.info("Distribuição de placares indisponível.")
            if row["maps"]:
                c2.plotly_chart(ui.maps_figure(row["maps"], nm(a), nm(b), col(a)),
                                width="stretch", key="maps_chart")
                note = " Mapas de exemplo (mock)." if data.pairwise_source() == "mock" else ""
                c2.caption(f"Bo{bo}. P(mapa jogado) soma o número esperado de mapas da série."
                           + note)

with tab_time:
    st.selectbox("Time", team_options, key="team_sel")
    st.checkbox("Destacar o caminho na chave", value=True, key="hl_on")
    team = next(t for t in base.probs if nm(t) == st.session_state["team_sel"])
    r = sc.probs[team]
    for c, (lbl, k) in zip(st.columns(4), [("P(semifinal)", "p_sf"), ("P(final)", "p_final"),
                                            ("P(título)", "p_champion"), ("P(3º lugar)", "p_third")]):
        c.metric(lbl, f"{r[k]:.1%}")
    st.markdown("**Adversários prováveis por rodada**")
    path = bt.team_path(cfg, sc, p_series, team)
    for step in path:
        opp = ", ".join(f"{nm(u)} {p:.0%}" for u, p in step["opponents"][:5] if p > 0.0005)
        st.markdown(
            f"- **{bt.STAGE_LABEL[step['stage']].capitalize()} ({step['slot']}, Bo{step['best_of']})**: "
            f"chega com {step['p_in']:.0%}; deve enfrentar: {opp}. "
            f"P(vencer, se chegar) = {step['p_win']:.0%}"
            + (" (já decidido)" if step["decided"] else "")
        )
    st.markdown("**Chance de título condicional**")
    cond = bt.conditional_title(cfg, p_series, sc, team)
    if cond:
        for c, x in zip(st.columns(len(cond)), cond):
            c.metric(f"P(título | vence {bt.STAGE_LABEL[x['stage']]})", f"{x['p_title']:.1%}")
    else:
        st.caption("Todos os confrontos deste time já estão decididos.")

with tab_matriz:
    bo_label = st.segmented_control("Formato da série", ["Bo3", "Bo5"], default="Bo3",
                                    key="matrix_bo") or "Bo3"
    bo = 5 if bo_label == "Bo5" else 3
    order = [t for t, _ in sorted(base.probs.items(), key=lambda kv: -kv[1]["p_champion"])]
    z = [[None if a == b else p_series(a, b, bo) for b in order] for a in order]
    st.plotly_chart(ui.matrix_figure([nm(t) for t in order], z, bo), width="stretch",
                    key="matrix_chart")
    st.caption(f"Cada célula é P(time da linha vence o da coluna) numa série Bo{bo}, "
               "do snapshot selecionado.")

with tab_evo:
    st.subheader("Evolução de P(título) por snapshot")
    st.caption("Cada linha é um time. As linhas verticais marcam os snapshots e o gatilho que "
               "causou a atualização; o snapshot selecionado na linha do tempo está em dourado.")
    st.plotly_chart(ui.evolution_figure(hist, colours, sel_ts), width="stretch", key="evo_chart")
