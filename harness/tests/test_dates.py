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


# --- date_calc -------------------------------------------------------------------

import pytest

from harness import ToolRegistry, date_calc, date_tool
from harness.dates import DateCalcError


@pytest.mark.parametrize("expr,out", [
    ("2026-11-18 + 2w", "2026-12-02 (quarta / Wednesday)"),
    ("2026-11-18 + 14 dias", "2026-12-02 (quarta / Wednesday)"),
    ("2026-11-10 + 3", "2026-11-13 (sexta / Friday)"),
    ("2026-11-10 - 1d", "2026-11-09 (segunda / Monday)"),
    ("2026-12-04 - 2026-11-10", "24 days"),
    ("2026-11-24 - 2026-11-10", "14 days (2 weeks)"),
    ("2026-11-17 - 2026-11-10", "7 days (1 week)"),
    ("2026-11-11 - 2026-11-10", "1 day"),
    ("18:40 + 1h35", "20:15"),
    ("18:40 + 1:35", "20:15"),
    ("23:30 + 90min", "01:00 (+1 day)"),
    ("14:00 - 11:00", "3h00 (180 min, 3.00 h)"),
    ("(10:30 - 09:00) + (16:15 - 14:00)", "3h45 (225 min, 3.75 h)"),
    ("2h + 45 min", "2h45 (165 min, 2.75 h)"),
    ("180 * 2 / 12 * 6.29", "188.7"),
    ("10 - 2 * 3", "4"),
    ("09:00 + 3 * 30min", "10:30"),
    ("2 * 14d", "28 days (4 weeks)"),
    ("1h30 / 30min", "3"),
])
def test_date_calc(expr, out):
    assert date_calc(expr) == out


@pytest.mark.parametrize("expr,msg", [
    ("2026-11-10 + 18:00", "cannot add a clock to a date"),
    ("2026-02-30 + 1d", "not a real date"),
    ("next friday", "cannot read"),
    ("18:40 +", "ends too early"),
    ("(18:40 + 1h", r"missing \)"),
    ("", "empty"),
    ("2026-11-13 + 30min", "a date has no time of day"),
    ("180km * 2", "write plain numbers"),
    ("18:00 * 2", "cannot multiply a clock"),
    ("1 / 0", "division by zero"),
])
def test_date_calc_errors_are_readable(expr, msg):
    with pytest.raises(DateCalcError, match="(?i)" + msg):
        date_calc(expr)


def test_date_tool_through_the_registry():
    reg = ToolRegistry()
    reg.register(date_tool())
    assert reg.call("date_calc", {"expr": "2026-11-18 + 2w"}).value.startswith("2026-12-02")
    bad = reg.call("date_calc", {"expr": "amanhã + 1"})
    assert not bad.ok and "cannot read" in bad.error
