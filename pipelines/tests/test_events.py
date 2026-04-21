from pipelines.events import Interaction, iter_json_lines


def test_interaction_round_trip():
    ev = Interaction(
        user_id="u1",
        video_id="v42",
        category="music",
        action="finish",
        ts_ms=1_700_000_000_000,
        session_id="s1",
    )
    raw = ev.to_json()
    got = Interaction.from_json(raw)
    assert got == ev
    assert got.label > 0


def test_iter_json_lines_skips_malformed():
    raw = [
        b'{"user_id":"u1","video_id":"v1","action":"like","ts_ms":1,"session_id":"s"}',
        b"not-json",
        b"",
        b'{"user_id":"u2","video_id":"v2","action":"skip","ts_ms":2,"session_id":"s"}',
    ]
    out = list(iter_json_lines(raw))
    assert len(out) == 2
    assert out[0].action == "like"
    assert out[1].action == "skip"
