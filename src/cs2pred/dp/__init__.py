"""Dynamic-programming engine: map (economy-aware), series and bracket probabilities."""

from .bracket_dp import (
    BracketConfig,
    MatchSpec,
    bracket_probs,
    load_bracket_yaml,
    simulate_bracket,
    standard_bracket,
)
from .map_dp import (
    MapSolver,
    MapState,
    RoundCtx,
    map_score_table,
    map_state_table,
    map_win_prob,
    map_win_prob_from,
    score_distribution,
    static_transition,
)
from .series_dp import series_score_distribution, series_win_prob

__all__ = [
    "BracketConfig", "MatchSpec", "bracket_probs", "load_bracket_yaml", "simulate_bracket",
    "standard_bracket", "MapSolver", "MapState", "RoundCtx", "map_score_table", "map_state_table",
    "map_win_prob", "map_win_prob_from", "score_distribution", "static_transition",
    "series_score_distribution", "series_win_prob",
]
