"""The calendar note: weekdays resolved by the harness, not the model."""

from datetime import date

from harness.dates import calendar_note


def test_this_week_and_next_week_are_separate_lines():
    s = calendar_note(date(2026, 11, 10), time="09:00")
    head, this, nxt, rule = s.split("\n")
    assert head == "Today is Tuesday (terça) 2026-11-10, 09:00."
    assert this.startswith("This week: terça (Tuesday) = 2026-11-10 (today), quarta (Wednesday) = 2026-11-11 (tomorrow)")
    assert this.endswith("domingo (Sunday) = 2026-11-15.") and this.count("sexta") == 1
    assert nxt.startswith("Next week (semana que vem): segunda (Monday) = 2026-11-16,")
    assert "quinta (Thursday) = 2026-11-19" in nxt and nxt.endswith("domingo (Sunday) = 2026-11-22.")
    assert nxt.count("sexta") == 1 and "sexta (Friday) = 2026-11-20" in nxt
    assert "dia 19" in rule


def test_sunday_has_a_one_day_week():
    s = calendar_note(date(2026, 11, 15))
    lines = s.split("\n")
    assert lines[1] == "This week: domingo (Sunday) = 2026-11-15 (today)."
    assert lines[2].startswith("Next week (semana que vem): segunda (Monday) = 2026-11-16 (tomorrow)")


def test_more_weeks():
    s = calendar_note(date(2026, 11, 10), weeks=3)
    assert "\nIn 2 weeks: segunda (Monday) = 2026-11-23" in s
