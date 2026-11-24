from rsi_asr.pipeline.loop import RSILoop
from rsi_asr.utils.parallel import run_sharded


class _Loop(RSILoop):
    def __init__(self, out):  # only what prune needs
        self.out = out


def _names(d):
    return sorted(x.name for x in d.iterdir())


def test_only_the_latest_round_is_kept(tmp_path):
    for t in (1, 2, 3, 4):
        (tmp_path / "rounds" / f"round_{t:02d}").mkdir(parents=True)
        (tmp_path / "models" / f"round_{t:02d}" / "final").mkdir(parents=True)
        (tmp_path / "eval" / f"round_{t:02d}").mkdir(parents=True)
    (tmp_path / "eval" / "round_00").mkdir()
    # round 4 was started before an interruption but state.json still records round 3
    _Loop(tmp_path).prune(3)
    for sub in ("rounds", "models"):
        assert _names(tmp_path / sub) == ["round_03", "round_04"]
    assert _names(tmp_path / "eval") == ["round_00", "round_03", "round_04"]  # the original model's predictions stay
    _Loop(tmp_path).prune(4)
    for sub in ("rounds", "models"):
        assert _names(tmp_path / sub) == ["round_04"]
    assert _names(tmp_path / "eval") == ["round_00", "round_04"]


def test_shards_are_removed_after_merging(tmp_path):
    rows = [{"id": str(i)} for i in range(5)]
    cmd = lambda inp, out: ["cp", str(inp), str(out)]  # noqa: E731
    out = run_sharded(cmd, rows, tmp_path / "w", num_gpus=2)
    assert list(out) == [r["id"] for r in rows]
    assert _names(tmp_path / "w") == ["merged.jsonl"]


def test_summary_compares_with_the_original_model_plus_dictionary(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from rsi_asr.pipeline import evaluate

    test = [{"id": str(i), "text": "cleared to land runway two seven"} for i in range(20)]
    hyp = {"original": "cleared to land run way two seven", "dict": "cleared to land runway to seven",
           "final": "cleared to land runway two seven"}

    def fake(model, with_dictionary):
        if model == "orig":
            return hyp["dict"] if with_dictionary else hyp["original"]
        return hyp["final"]

    monkeypatch.setattr(evaluate, "transcribe", lambda c, s, m, rows, d: [
        {"id": r["id"], "text": fake(m, False)} for r in rows])
    monkeypatch.setattr(evaluate, "transcribe_with_dictionary", lambda c, s, rt, dic, m, rows, d: [
        {"id": r["id"], "text": fake(m, True)} for r in rows])
    loop = _Loop(tmp_path)
    loop.cfg = SimpleNamespace(model=SimpleNamespace(path="orig"), data=SimpleNamespace(normalizer="basic"))
    loop.state = {"final_round": 3, "stop_reason": "max_rounds=3", "model": "final"}
    loop.test, loop.domain, loop.scorer, loop.dictionary, loop._retriever = test, None, None, None, object()
    out = loop.summarize()
    assert out["original + dictionary"]["wer"] == 1 / 6 and out["RSI-ASR"]["wer"] == 0
    assert out["RSI-ASR vs original + dictionary"]["wer_relative_change"] == -1
    assert json.loads((tmp_path / "summary.json").read_text())["final_round"] == 3
