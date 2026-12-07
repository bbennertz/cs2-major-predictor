import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
import yaml

from cs2pred import live, predict as P
from cs2pred.dp.bracket_dp import load_bracket_yaml

REAL = Path(__file__).resolve().parents[1] / "config" / "bracket.yaml"
POOL = ["ancient", "anubis", "cache", "dust2", "inferno", "mirage", "nuke"]


def fake_p_map(a, b, m):
    # antisymmetric-ish: strength by team id, small map effect; NOT enforcing p(b,a)=1-p(a,b) itself
    return min(0.9, max(0.1, 0.5 + (a - b) / 40000.0 + 0.01 * POOL.index(m) * (1 if a > b else -1)))


def fake_veto(a, b, bo):
    need = bo - 1  # Bo3 -> 2 picks + decider = 3 maps ; Bo5 -> 5 maps
    n = 3 if bo == 3 else 5
    seqs = [POOL[i:i + n] for i in range(0, 3)]
    return [(1 / len(seqs), s) for s in seqs]


@pytest.fixture
def bracket(tmp_path):
    p = tmp_path / "bracket.yaml"
    shutil.copy(REAL, p)
    return p


def _pairwise(bracket):
    cfg = load_bracket_yaml(bracket)
    return cfg, P.compute_pairwise([int(t) for t in cfg.teams()], fake_p_map, fake_veto, POOL, "now", "v")


def test_pairwise_invariants(bracket):
    cfg, pw = _pairwise(bracket)
    assert len(pw) == 8 * 7 * 2
    P.check_pairwise(pw)
    b3 = pw[pw.best_of == 3]
    assert ((b3.p_2_0 + b3.p_2_1) - b3.p_a).abs().max() < 1e-9
    assert (b3.p_2_0 + b3.p_2_1 + b3.p_1_2 + b3.p_0_2 - 1).abs().max() < 1e-9
    r = pw.iloc[0]
    assert len(json.loads(r.maps_json)) == len(POOL)
    assert abs(sum(json.loads(pw[pw.best_of == 5].iloc[0].score_json).values()) - 1) < 1e-9


def test_bracket_sums_and_results(bracket):
    cfg, pw = _pairwise(bracket)
    br = P.compute_bracket(cfg, pw, "now", "v", "t")
    sums = P.check_bracket_sums(br)
    assert sums["p_sf"] == pytest.approx(4)
    live.write_result(bracket, "QF1", 5995)
    cfg2 = load_bracket_yaml(bracket)
    br2 = P.compute_bracket(cfg2, pw, "now", "v", "t")
    P.check_bracket_sums(br2)
    assert br2.set_index("team").loc[5995, "p_sf"] == pytest.approx(1.0)
    assert br2.set_index("team").loc[4411, "p_sf"] == pytest.approx(0.0)
    s = P.compute_series(cfg2, P.load_match_ids(bracket), fake_p_map, fake_veto, POOL, "now", "v")
    assert "QF1" not in set(s.slot) and {"QF2", "QF3", "QF4"} <= set(s.slot)


def test_series_real_veto_and_progress(bracket):
    cfg = load_bracket_yaml(bracket)
    live_info = {"QF1": dict(veto_maps=["mirage", "nuke", "ancient"], maps_won_a=1, maps_won_b=0, played_maps=["mirage"])}
    s = P.compute_series(cfg, P.load_match_ids(bracket), fake_p_map, fake_veto, POOL, "now", "v", live_info)
    r = s[s.slot == "QF1"].iloc[0]
    assert r.veto_source == "real" and r.maps_won_a == 1
    base = P.compute_series(cfg, P.load_match_ids(bracket), fake_p_map, fake_veto, POOL, "now", "v")
    assert r.p_a > base[base.slot == "QF1"].iloc[0].p_a - 0.2  # being 1-0 up cannot be much worse


def test_append_only(tmp_path, bracket):
    kw = dict(bracket_path=bracket, out_dir=tmp_path / "pred", funcs=(fake_p_map, fake_veto, POOL))
    r1 = P.run("first", **kw)
    r2 = P.run("second", **kw)
    files = sorted((tmp_path / "pred").glob("*.parquet"))
    assert len(files) == 6 and len(set(f.name.split("_")[1] for f in files)) == 2
    before = {f: f.read_bytes() for f in files}
    ts = r1["ts"]
    with pytest.raises(FileExistsError):
        P.write_snapshot({"pairwise": r1["pairwise"], "bracket": r1["bracket"], "series": r1["series"]}, ts, tmp_path / "pred")
    assert all(f.read_bytes() == b for f, b in before.items())
    assert not list((tmp_path / "pred").glob(".*tmp"))
    assert pd.read_parquet(r2["files"][1]).trigger.iloc[0] == "second"
    assert r1["ts"] != r2["ts"]


def test_dry_run_writes_nothing(tmp_path, bracket):
    P.run("x", dry_run=True, bracket_path=bracket, out_dir=tmp_path / "pred", funcs=(fake_p_map, fake_veto, POOL))
    assert not (tmp_path / "pred").exists()


def test_write_result_preserves_other_keys(bracket):
    before = yaml.safe_load(bracket.read_text(encoding="utf-8"))
    text0 = bracket.read_text(encoding="utf-8")
    assert live.write_result(bracket, "QF2", 4608)
    assert not live.write_result(bracket, "QF2", 4608)
    assert live.write_result(bracket, "QF1", 5995)
    text1 = bracket.read_text(encoding="utf-8")
    assert text1.startswith(text0.rstrip("\n"))  # comments / everything before untouched
    after = yaml.safe_load(text1)
    assert after["results"] == {"QF2": 4608, "QF1": 5995}
    after.pop("results"); before.pop("results", None)
    assert after == before
    assert text1.splitlines()[0].startswith("# PGL Major")


def test_write_result_replaces_existing_empty_flow(tmp_path):
    p = tmp_path / "b.yaml"
    p.write_text("# c\nevent_id: 1\nresults: {}  # fill\nafter: 2\n", encoding="utf-8")
    live.write_result(p, "QF1", 7)
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    assert d == {"event_id": 1, "results": {"QF1": 7}, "after": 2}
    assert p.read_text(encoding="utf-8").startswith("# c\n")


def test_live_pass_triggers_once(tmp_path, bracket):
    calls = []

    def fake_run(trigger, live=None, bracket_path=None, **kw):
        calls.append((trigger, live))
        return {"files": []}

    def fake_fetch(client, mid, refresh=True):
        if mid == 2400789:
            return dict(ok=True, status="over", team1_id=5995, team2_id=4411, maps_won_1=2, maps_won_2=1,
                        veto_maps=["a", "b", "c"], best_of=3, played_maps=["a", "b", "c"], map_scores=[])
        return dict(ok=True, status="upcoming", team1_id=13286, team2_id=4608, maps_won_1=0, maps_won_2=0,
                    veto_maps=None, best_of=3, played_maps=[], map_scores=[])

    st = tmp_path / "state.json"
    out = live.one_pass(client=object(), bracket_path=bracket, state_path=st, run_predict=fake_run, fetch=fake_fetch)
    assert len(calls) == 1 and "QF1 final: G2 2-1" in calls[0][0] and "veto QF1 publicado" in calls[0][0]
    assert yaml.safe_load(bracket.read_text(encoding="utf-8"))["results"] == {"QF1": 5995}
    out2 = live.one_pass(client=object(), bracket_path=bracket, state_path=st, run_predict=fake_run, fetch=fake_fetch)
    assert out2["triggers"] == [] and len(calls) == 1
