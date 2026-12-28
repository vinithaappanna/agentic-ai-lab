import datetime as dt

import pytest

from agentlab.policy import date_within

AS_OF = dt.date(2026, 12, 28)


def test_date_within_is_inclusive_at_both_ends():
    rule = date_within("service_date", AS_OF, 30)
    assert rule("adjust", {"service_date": "2026-12-28"})
    assert rule("adjust", {"service_date": "2026-11-28"})
    assert not rule("adjust", {"service_date": "2026-11-27"})
    assert not rule("adjust", {"service_date": "2026-12-29"})


def test_date_within_denies_missing_or_malformed_values():
    rule = date_within("service_date", AS_OF, 30)
    for value in (None, "", "20261228", "2026-12-32", "2026-12-28T00:00", AS_OF):
        assert not rule("adjust", {"service_date": value})
    assert not rule("adjust", {})
    assert date_within("service_date", AS_OF, 30, tools=("adjust",))("lookup", {})


def test_date_within_rejects_bad_configuration():
    for as_of, days in ((dt.datetime(2026, 12, 28), 1), ("2026-12-28", 1), (AS_OF, -1), (AS_OF, True)):
        with pytest.raises(ValueError):
            date_within("service_date", as_of, days)
