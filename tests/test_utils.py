"""Tests for kvdbclient.utils"""

import datetime

import pytz
import pytest

from kvdbclient.base import SimpleClient
from kvdbclient.utils import (
    get_max_time,
    get_min_time,
    get_valid_timestamp,
    get_compatible_time_stamp,
    to_micros,
)


class TestTimeFunctions:
    def test_get_max_time(self):
        t = get_max_time()
        assert isinstance(t, datetime.datetime)
        assert t.year == 9999

    def test_get_min_time(self):
        t = get_min_time()
        assert isinstance(t, datetime.datetime)
        assert t.year == 2000


class TestGetValidTimestamp:
    def test_none_returns_utc_now(self):
        before = datetime.datetime.now(datetime.timezone.utc)
        result = get_valid_timestamp(None)
        after = datetime.datetime.now(datetime.timezone.utc)
        assert result.tzinfo is not None
        # get_valid_timestamp rounds down to millisecond precision,
        # so result may be slightly before `before`
        tolerance = datetime.timedelta(milliseconds=1)
        assert before - tolerance <= result <= after

    def test_naive_gets_localized(self):
        naive = datetime.datetime(2023, 6, 15, 12, 0, 0)
        result = get_valid_timestamp(naive)
        assert result.tzinfo is not None

    def test_aware_passthrough(self):
        aware = datetime.datetime(2023, 6, 15, 12, 0, 0, tzinfo=pytz.UTC)
        result = get_valid_timestamp(aware)
        assert result.tzinfo is not None


@pytest.mark.parametrize(
    "rounding",
    [get_compatible_time_stamp, SimpleClient.get_compatible_timestamp],
    ids=["function", "client"],
)
class TestCompatibleTimestamp:
    def test_round_down(self, rounding):
        ts = datetime.datetime(2023, 6, 15, 12, 0, 0, 1500)
        assert rounding(ts, round_up=False).microsecond == 1000

    def test_round_up(self, rounding):
        ts = datetime.datetime(2023, 6, 15, 12, 0, 0, 1500)
        assert rounding(ts, round_up=True).microsecond == 2000

    def test_exact_no_change(self, rounding):
        ts = datetime.datetime(2023, 6, 15, 12, 0, 0, 3000)
        assert rounding(ts) == ts


@pytest.mark.parametrize(
    "zone, hour",
    [
        (None, 12),
        (datetime.timezone.utc, 12),
        (datetime.timezone(datetime.timedelta(hours=-5)), 7),
    ],
    ids=["none", "UTC", "five hours behind"],
)
def test_microseconds_count_from_the_epoch_a_naive_time_as_utc(zone, hour):
    moment = datetime.datetime(1970, 1, 2, hour, 0, 0, 7, tzinfo=zone)
    assert to_micros(moment) == 36 * 3600 * 1_000_000 + 7
