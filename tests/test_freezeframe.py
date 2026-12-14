import numpy as np

from freezeframe import aim_model as am
from freezeframe import level_ner, telemetry


def test_aim_net_beats_no_lead_baseline():
    X, Y = am.make_dataset(n_traj=120, seed=1)
    p = am.train(X, Y, epochs=8, verbose=False)
    assert am.mse(p, X, Y) < 0.6 * float((Y ** 2).mean())


def test_text_to_level():
    cfg = level_ner.to_level(level_ner.rule_tag("5 enemies with shotguns in the pillar hall, fast"))
    assert cfg == {"count": 5, "weapons": ["shotgun"], "arena": "pillars", "mods": ["fast"]}


def test_ner_dataset_is_bio_tagged():
    ex = level_ner.make_dataset(5)[0]
    assert len(ex["tokens"]) == len(ex["ner_tags"]) and max(ex["ner_tags"]) < len(level_ner.LABELS)


def test_telemetry_summary_and_heatmap():
    df = telemetry.synth_runs(n_runs=5)
    s = telemetry.summary(df)
    assert len(s) == 5 and (s["bullet_time_x"] >= 1).all()
    assert np.isclose(telemetry.heatmap(df).max(), 1)


def test_commander_falls_back_offline(monkeypatch):
    from freezeframe import agent
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False); monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    state = {"you": [{"id": 0}], "enemies": [{"id": 3}, {"id": 4}]}
    for team in ("claude", "gpt"):
        d = agent.commander(team, state)
        assert d["tactic"] in agent.TACTICS and d["source"] == "offline stand-in"
    assert agent.commander("claude", state)["tactic"] == "hold_cover"      # outnumbered -> cover


def test_parse_llm_reply():
    from freezeframe.agent import _parse
    assert _parse('Sure! {"tactic":"flank_left","target":2,"line":"gg"}') == {"tactic": "flank_left", "target": 2, "line": "gg"}
