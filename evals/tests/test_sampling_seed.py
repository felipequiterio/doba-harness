"""Eval 010 runs are seeded per run index: run r of every condition samples with base + r."""

from __future__ import annotations

import json

from lib import run as runlib
from lib import run_strategies as R


def test_run_seed():
    assert R.run_seed(None, 2) is None
    assert [R.run_seed(1000, r) for r in range(3)] == [1000, 1001, 1002]


def _main(tmp_path, monkeypatch, *extra):
    monkeypatch.setattr(runlib, "_make_run_dir", lambda cfg, rid: tmp_path)
    R.main(["--config", "010-strategies/config_v5.yaml", "--suites", "assistant", "--strategies", "react",
            "--problems", "asst-v5-01", "--n-runs", "2", "--stub", "--no-logs", *extra])
    recs = [json.loads(line) for line in (tmp_path / "runs.jsonl").read_text().splitlines()]
    (tmp_path / "runs.jsonl").unlink()
    return [r["sampling_seed"] for r in recs]


def test_the_config_seed_is_recorded_per_run_and_can_be_overridden_or_turned_off(tmp_path, monkeypatch):
    base = runlib._load_config(__import__("pathlib").Path("010-strategies/config_v5.yaml"))["sampling_seed"]
    assert _main(tmp_path, monkeypatch) == [base, base + 1]
    assert _main(tmp_path, monkeypatch, "--sampling-seed", "7") == [7, 8]
    assert _main(tmp_path, monkeypatch, "--sampling-seed", "off") == [None, None]
