"""Eval 011: the tau-bench user's stop marker (lib.run_taubench.HarnessUser). Skipped without tau_bench."""

from __future__ import annotations

import importlib.util

from harness import ScriptedModel

HAVE_TAU = importlib.util.find_spec("tau_bench") is not None


def test_a_stop_glued_to_a_yes_waits_one_turn():
    if not HAVE_TAU:            # runs under tau-bench's venv only
        return
    from lib.run_taubench import STOP, HarnessUser
    u = HarnessUser(ScriptedModel(["Hi, I want to cancel an order.", f"Yes.\n{STOP}", f"Yes, I confirm.{STOP}",
                                   f"Thanks!\n{STOP}"]))
    assert u.reset("cancel #W1") == "Hi, I want to cancel an order."
    assert u.step("Cancel #W1, ok?") == "Yes."
    assert u.step("Sorry, once more: cancel #W1?") == "Yes, I confirm."
    assert u.step("Done.") == f"Thanks!\n{STOP}"
    assert u.stops_deferred == 2
