"""harness.confirm: writes need the user's latest message to be a yes."""

from __future__ import annotations

from types import SimpleNamespace

from harness import ConfirmGate
from harness.confirm import is_yes, write_prefixes

CANCEL = SimpleNamespace(name="cancel_pending_order")
LOOKUP = SimpleNamespace(name="get_order_details")


def gate():
    return ConfirmGate(write_prefixes(("cancel_", "modify_")))


def test_a_write_waits_for_a_yes():
    g = gate()
    assert g.check(LOOKUP, {}) is None
    assert "not confirmed" in g.check(CANCEL, {"order_id": "#W1"})
    g.user_said("Yes, please proceed.")
    assert g.check(CANCEL, {"order_id": "#W1"}) is None


def test_a_yes_covers_every_write_of_the_turn():
    # "Yes, cancel both": v1 (one yes, one write) refused the second one.
    g = gate()
    g.user_said("Yes, I confirm both cancellations.")
    for oid in ("#W1", "#W2"):
        assert g.check(CANCEL, {"order_id": oid}) is None
        g.observe(CANCEL, {"order_id": oid}, True, "{...}")
    assert g.check(CANCEL, {"order_id": "#W3"}) is None


def test_the_yes_lapses_with_the_next_user_message():
    g = gate()
    g.user_said("Yes.")
    g.user_said("Actually, what is my balance?")
    assert g.check(CANCEL, {"order_id": "#W1"}) is not None
    g.user_said("No, don't cancel it.")
    assert g.check(CANCEL, {"order_id": "#W1"}) is not None


def test_is_yes():
    assert is_yes("Yes, that's correct. Please proceed.")
    assert is_yes("Sounds good, go ahead")
    assert not is_yes("No, wait.")
    assert not is_yes("What is the refund amount?")
