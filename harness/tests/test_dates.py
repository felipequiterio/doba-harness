"""The calendar note: weekdays resolved by the harness, not the model."""

from datetime import date

from harness.dates import calendar_note


def test_calendar_note_maps_each_weekday_once():
    s = calendar_note(date(2026, 11, 10), time="09:00")
    assert s.startswith("Today is Tuesday (terça) 2026-11-10, 09:00. This week ends on Sunday 2026-11-15.")
    assert "quarta (Wednesday) = 2026-11-11 (tomorrow)" in s
    assert "sexta (Friday) = 2026-11-13;" in s and s.count("sexta") == 1
    assert "segunda (Monday) = 2026-11-16 (next week)" in s
    assert "terça (Tuesday) = 2026-11-17 (next week)." in s


def test_sunday_starts_next_week_tomorrow():
    s = calendar_note(date(2026, 11, 15), days=2)
    assert "segunda (Monday) = 2026-11-16 (tomorrow, next week)" in s
