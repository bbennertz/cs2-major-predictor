import polars as pl

from cs2pred.demos import transforms as T
from cs2pred.demos.source import parse_match_page


def _fixture():
    rounds = pl.DataFrame({
        "round_num": [0, 1, 2], "start_tick": [10, 100, 200], "freeze_end_tick": [20, 150, 250],
        "winner_side": ["ct", "ct", "t"], "is_knife_round": [True, False, False],
    })
    players = pl.DataFrame({
        "steamid": [1, 2, 3, 4], "name": list("abcd"),
        "team_clan_name": ["A", "A", "B", "B"],
    })
    def snap(tick, money, eq):
        return pl.DataFrame({
            "tick": [tick] * 4, "steamid": [1, 2, 3, 4], "side": ["ct", "ct", "t", "t"],
            "money": money, "equipment_value": eq,
        })
    s0 = pl.concat([snap(100, [800] * 4, [0] * 4), snap(200, [3000, 3000, 2000, 2000], [0] * 4)])
    s1 = pl.concat([snap(150, [200] * 4, [650] * 4), snap(250, [100, 100, 50, 50], [4000, 4000, 3000, 3000])])
    eco = pl.DataFrame({"round_num": [1, 1, 2], "side": ["ct", "t", "ct"], "equipment_value": [2600, 2600, 16000],
                        "buy_type": ["pistol", "pistol", "full"], "n_players": [5, 5, 5]})
    return rounds, eco, s0, s1, players


def test_build_demo_rounds():
    rounds, eco, s0, s1, players = _fixture()
    df = T.build_demo_rounds(rounds, eco, s0, s1, players, 7, "mirage")
    assert df.columns == T.ROUND_COLS
    assert set(df["round_num"]) == {1, 2}  # knife round dropped
    r1 = df.filter(pl.col("round_num") == 1)
    ct = r1.filter(pl.col("side") == "ct").row(0, named=True)
    assert ct["team_name"] == "A" and ct["money_start"] == 1600 and ct["spend"] == 1200
    assert ct["equip_value"] == 2600 and ct["buy_type_awpy"] == "pistol" and ct["won"]
    # round 2: no economy row for t -> falls back to snapshot equipment sum
    t2 = df.filter((pl.col("round_num") == 2) & (pl.col("side") == "t")).row(0, named=True)
    assert t2["equip_value"] == 6000 and t2["buy_type_awpy"] == "unknown" and t2["won"]
    assert T.validate_rounds(df, 2) == []
    assert T.validate_rounds(df, 3)


def test_won_complementary():
    rounds, eco, s0, s1, players = _fixture()
    df = T.build_demo_rounds(rounds, eco, s0, s1, players, 7, "mirage")
    assert df.group_by("round_num").agg(pl.col("won").sum())["won"].to_list() == [1, 1]


def test_norm_side_numeric_and_str():
    df = pl.DataFrame({"s": [2, 3, 5]}).with_columns(T.norm_side(pl.col("s")).alias("o"))
    assert df["o"].to_list() == ["t", "ct", None]


def test_player_stats_kast_scaling():
    players = pl.DataFrame({"steamid": [1, 0], "name": ["a", "bot"], "team_clan_name": ["A", None]})
    stats = pl.DataFrame({"steamid": [1, 0], "name": ["a", "bot"], "kills": [20, 1], "deaths": [10, 1],
                          "adr": [80.5, 1.0], "kast": [75.0, 50.0]})
    df = T.build_player_stats(stats, players, 7, "mirage")
    assert df.height == 1 and abs(df["kast"][0] - 0.75) < 1e-6 and df["team_name"][0] == "A"


def test_parse_match_page():
    html = (
        '<div class="timeAndEvent"><div class="time" data-time-format="HH:mm" data-unix="1796559600000">13:20</div>'
        '<div class="teamName">MOUZ</div><div class="teamName">Spirit</div>'
        '<div class="mapname">Ancient</div><div class="results-team-score">13</div>x<div class="results-team-score">9</div>'
        '<div class="mapname">TBA</div><div class="results-team-score">-</div><div class="results-team-score">-</div>'
        '<a data-demo-link="/download/demo/114520">'
    )
    mi = parse_match_page(html, 1, "/matches/1/x", "stage3")
    assert mi.demo_id == 114520 and mi.maps == [("ancient", 13, 9)] and mi.team1 == "MOUZ"
    assert mi.stage == "stage3"
