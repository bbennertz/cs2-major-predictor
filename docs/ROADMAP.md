# Roadmap

## v1: PGL Major Singapore 2026 (until 2026-12-13)
Chain round → map → series → title, timestamped predictions, Streamlit hub. See CLAUDE.md.

## v1.1: after the playoffs
- Fetch the `/stats/matches` pages (round history + economy, Sep–Dec) through the user's Chrome. Retrain the round model on round-level data and compare it with the decomposed model.
- End-of-Major evaluation: Brier/log-loss of the timestamped predictions, calibration, comparison with the Elo baseline.

## v2: "Confiável": why the model predicts this, what matters, what a team can change

The decomposed model is additive in the logit, `logit P(round) = econ(side, buy_a, buy_b) + Σ β_k·Δx_k`, so its explanations are exact and need no SHAP approximation.

### 1. Why this prediction? (local explanation)
- **Waterfall per match.** Each feature's contribution to P(map) and P(series), e.g. "Vitality × 1win: +9 p.p. map Elo, +4 p.p. Rating 3.0, −2 p.p. recent form…". Compute it by setting each Δx_k to zero, rerunning the map DP, and reporting the change in P(map). Order the features (Shapley-style averaging over orderings, cheap with ~8 features) so the bars add up exactly to the final probability.
- **Series breakdown.** How much of P(series) comes from the veto (which maps) and how much from strength on each map.
- **Title breakdown.** Sensitivity of P(title) to each upcoming series (∂P(title)/∂P(series)), i.e. which match decides the most.

### 2. What matters? (global explanation)
- β·σ(x) importances with bootstrap intervals, plus the backtest ablation (log-loss with and without each feature, including the autoregressive features and the momentum tests).
- **Readable findings**: "economy explains X% of the round", the natural ~$16k buy cut, whether within-map momentum exists beyond economy.

### 3. What can the team do differently? (actionable counterfactuals)
Separate **levers the team controls** from things it doesn't (Elo, form).
- **Optimal veto**: given the opponent's veto model, which bans and picks maximise P(series). E.g. "If FURIA bans Nuke instead of Anubis, P(series) goes from 44% to 49%". Exact search over the veto tree, because the pool has 7 maps.
- **Map-pool priority**: which map, if the team improved by +X rounds/30 on it, would raise P(title) the most.
- **Economy policy (MDP)**: the economy DP becomes a decision process in which the team chooses its buy category, and value iteration gives the optimal policy (force or save after losing the pistol, by loss bonus and score). Compare it with the policy the teams actually play (empirical from sneakyzero / round data in v1.1). Plain-language output: "forcing at 0-1 with loss bonus 1 is worth +2.1 p.p. of map win probability".
- **Side choice**: the value of starting CT vs T on each map (e.g. in the decider).

### 4. Trust (uncertainty and track record)
- Intervals on P(map)/P(series)/P(title) from a parameter bootstrap (β, Elo) propagated through the DP.
- Public track record on the hub: calibration curve and a "predicted × actual" scoreboard, updated after each match.
- Model card: data, period, known limitations (economy learned from Mar–Apr 2026, no round-level data Sep–Dec in v1, starter of the veto unknown).
- Hub page "Por que o modelo acha isso?" bringing together waterfall, levers and uncertainty.
