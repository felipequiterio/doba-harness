"""Eval 010's fake assistant world: tools, golden solutions, and the stubs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lib import assistant_world as W
from lib import run_strategies as R
from harness.toolplan import ToolPlanConfig

TASKS = json.loads(Path("datasets/assistant/v1.json").read_text())


def test_dataset_shape():
    assert len(TASKS) == 30 and len({t["id"] for t in TASKS}) == 30
    assert sum(t["observe"] for t in TASKS) == 17
    for t in TASKS:
        assert t["expect"] and "golden" in t


@pytest.mark.parametrize("task", TASKS, ids=[t["id"] for t in TASKS])
def test_golden_passes_and_doing_nothing_fails(task):
    w = W.new_world()
    reg = W.registry(w)
    for name, args in task["golden"]["calls"]:
        reg.call(name, args)
    ok, failed = W.check(task, w, task["golden"]["answer"])
    assert ok, failed
    assert not W.check(task, W.new_world(), "")[0]


def test_tools_validate_and_record_writes():
    w = W.new_world()
    reg = W.registry(w)
    assert not reg.call("create_event", {"title": "x", "date": "11/11", "start": "9", "end": "10"}).ok
    assert not reg.call("send_email", {"to": "Ana", "subject": "s", "body": "b"}).ok
    assert reg.call("send_email", {"to": "a@x.com, b@x.com", "subject": "s", "body": "b"}).ok
    assert w["outbox"][0]["to"] == ["a@x.com", "b@x.com"] and [n for n, _ in w["_writes"]] == ["send_email"]
    assert reg.call("get_weather", {"city": "rio", "date": "2026-11-11"}).value["condition"] == "rain"
    assert reg.call("find_contact", {"name": "sao"}).value == []
    assert W.new_world()["outbox"] == []                      # fresh copy per run


@pytest.mark.parametrize("strategy", ["plan", "react", "plan_react", "plan_think"])
def test_assistant_stub_solves_every_task(strategy):
    for task in TASKS:
        rec, _ = R.run_assistant(R.assistant_stub(task), task, strategy, tcfg=ToolPlanConfig(),
                                 max_rounds=10, react_max_tokens=512)
        assert rec["answer_correct"], (task["id"], rec["failed_checks"])


# --- the held-out set (v2): written blind to the v1 failures ---------------------

HELDOUT = json.loads(Path("datasets/assistant/v2-heldout.json").read_text())


def test_heldout_shape():
    assert len(HELDOUT) == 30 and len({t["id"] for t in HELDOUT}) == 30
    assert not {t["request"] for t in HELDOUT} & {t["request"] for t in TASKS}


@pytest.mark.parametrize("task", HELDOUT, ids=[t["id"] for t in HELDOUT])
def test_heldout_golden_passes_grounded_and_doing_nothing_fails(task):
    from harness.grounding import Grounding
    w = W.new_world(task.get("world_patch"))
    reg = W.registry(w)
    g = Grounding.from_texts([task["request"]])
    for name, args in task["golden"]["calls"]:
        assert reg.call(name, args, grounding=g).ok, (name, args)
    ok, failed = W.check(task, w, task["golden"]["answer"])
    assert ok, failed
    assert not W.check(task, W.new_world(task.get("world_patch")), "")[0]


# --- the second held-out set (v3): written blind to the v1/v2 results ----------

V3 = json.loads(Path("datasets/assistant/v3-heldout.json").read_text())


def test_v3_shape():
    assert len(V3) == 30 and len({t["id"] for t in V3}) == 30
    assert not {t["request"] for t in V3} & ({t["request"] for t in TASKS} | {t["request"] for t in HELDOUT})


@pytest.mark.parametrize("task", V3, ids=[t["id"] for t in V3])
def test_v3_golden_passes_grounded_and_doing_nothing_fails(task):
    test_heldout_golden_passes_grounded_and_doing_nothing_fails(task)


# --- the third held-out set (v4): written blind to the v1/v2/v3 results -------

V4 = json.loads(Path("datasets/assistant/v4-heldout.json").read_text())


def test_v4_shape():
    assert len(V4) == 30 and len({t["id"] for t in V4}) == 30
    earlier = {t["request"] for t in TASKS} | {t["request"] for t in HELDOUT} | {t["request"] for t in V3}
    assert not {t["request"] for t in V4} & earlier


@pytest.mark.parametrize("task", V4, ids=[t["id"] for t in V4])
def test_v4_golden_passes_grounded_and_doing_nothing_fails(task):
    test_heldout_golden_passes_grounded_and_doing_nothing_fails(task)



# --- the fourth held-out set (v5): written blind to the v1-v4 results ---------

V5 = json.loads(Path("datasets/assistant/v5-heldout.json").read_text())


def test_v5_shape():
    from collections import Counter
    assert len(V5) == 30 and len({t["id"] for t in V5}) == 30
    assert [t["id"] for t in V5] == [f"asst-v5-{i:02d}" for i in range(1, 31)]
    assert Counter(t["kind"] for t in V5) == Counter(t["kind"] for t in V4)
    assert sum(t["observe"] for t in V5) == sum(t["observe"] for t in V4) == 17
    earlier = ({t["request"] for t in TASKS} | {t["request"] for t in HELDOUT} | {t["request"] for t in V3}
               | {t["request"] for t in V4})
    assert not {t["request"] for t in V5} & earlier
    for t in V5:
        assert t["expect"] and "golden" in t


@pytest.mark.parametrize("task", V5, ids=[t["id"] for t in V5])
def test_v5_golden_passes_grounded_and_doing_nothing_fails(task):
    test_heldout_golden_passes_grounded_and_doing_nothing_fails(task)


# --- the fifth held-out set (v6): written blind to the v1-v5 results ----------
# Leans on names/titles that match more than one contact, event, note or task.

V6 = json.loads(Path("datasets/assistant/v6-heldout.json").read_text())


def test_v6_shape():
    from collections import Counter
    assert len(V6) == 30 and len({t["id"] for t in V6}) == 30
    assert [t["id"] for t in V6] == [f"asst-v6-{i:02d}" for i in range(1, 31)]
    assert Counter(t["kind"] for t in V6) == Counter(t["kind"] for t in V4)
    assert sum(t["observe"] for t in V6) == sum(t["observe"] for t in V4) == 17
    earlier = ({t["request"] for t in TASKS} | {t["request"] for t in HELDOUT} | {t["request"] for t in V3}
               | {t["request"] for t in V4} | {t["request"] for t in V5})
    assert not {t["request"] for t in V6} & earlier
    for t in V6:
        assert t["expect"] and "golden" in t


@pytest.mark.parametrize("task", V6, ids=[t["id"] for t in V6])
def test_v6_golden_passes_grounded_and_doing_nothing_fails(task):
    test_heldout_golden_passes_grounded_and_doing_nothing_fails(task)


# --- the sixth held-out set (v7): written blind to the v1-v6 results ----------
# Again names/titles that match more than one contact, event, note or task.

V7 = json.loads(Path("datasets/assistant/v7-heldout.json").read_text())


def test_v7_shape():
    from collections import Counter
    assert len(V7) == 30 and len({t["id"] for t in V7}) == 30
    assert [t["id"] for t in V7] == [f"asst-v7-{i:02d}" for i in range(1, 31)]
    assert Counter(t["kind"] for t in V7) == Counter(t["kind"] for t in V4)
    assert sum(t["observe"] for t in V7) == sum(t["observe"] for t in V4) == 17
    earlier = ({t["request"] for t in TASKS} | {t["request"] for t in HELDOUT} | {t["request"] for t in V3}
               | {t["request"] for t in V4} | {t["request"] for t in V5} | {t["request"] for t in V6})
    assert not {t["request"] for t in V7} & earlier
    for t in V7:
        assert t["expect"] and "golden" in t


@pytest.mark.parametrize("task", V7, ids=[t["id"] for t in V7])
def test_v7_golden_passes_grounded_and_doing_nothing_fails(task):
    test_heldout_golden_passes_grounded_and_doing_nothing_fails(task)


def test_move_event_keeps_the_duration_when_only_the_start_changes():
    # v4-04: "joga pra meia hora mais tarde" with only `start` shrank 09:00-10:00 to 09:30-10:00.
    w = W.new_world()
    reg = W.registry(w)
    ev = next(e for e in w["events"] if e["start"] == "09:00" and e["end"] == "10:00")
    assert reg.call("move_event", {"event_id": ev["id"], "start": "09:30"}).value["end"] == "10:30"
    assert reg.call("move_event", {"event_id": ev["id"], "start": "11:00", "end": "11:15"}).value["end"] == "11:15"
    assert reg.call("move_event", {"event_id": ev["id"], "date": "2026-11-12"}).value["start"] == "11:00"
