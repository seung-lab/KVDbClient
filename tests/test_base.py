# pylint: disable=missing-docstring
import inspect
import threading
import time
from datetime import datetime, timezone

import numpy as np
import pytest

from kvdbclient.base import LegacyRow
from kvdbclient.base import LegacyRows
from kvdbclient.base import SimpleClient
from kvdbclient.base import fan_out
from kvdbclient.base import key_batches
from kvdbclient.rows import Cell
from kvdbclient.rows import NewestCells
from kvdbclient import get_client_class

T1 = datetime(2024, 1, 1, tzinfo=timezone.utc)
T2 = datetime(2025, 1, 1, tzinfo=timezone.utc)


class TestCell:
    def test_equal_by_value_and_timestamp(self):
        assert Cell(b"a", T1) == Cell(b"a", T1)
        assert hash(Cell(b"a", T1)) == hash(Cell(b"a", T1))

    @pytest.mark.parametrize(
        "other",
        [Cell(b"b", T1), Cell(b"a", T2), b"a"],
        ids=["value", "timestamp", "type"],
    )
    def test_differs_by_value_timestamp_or_type(self, other):
        assert Cell(b"a", T1) != other

    def test_is_written_with_both(self):
        assert repr(Cell(b"a", T1)) == f"Cell(value=b'a', timestamp={T1!r})"


class TestLegacyRow:
    def test_groups_cells_by_family_and_qualifier(self):
        row = LegacyRow([("0", b"q", Cell(b"a", T1)), ("0", b"q", Cell(b"b", T2))])
        assert row.cells == {"0": {b"q": [Cell(b"a", T1), Cell(b"b", T2)]}}

    def test_rows_with_the_same_cells_are_equal(self):
        cells = [("0", b"q", Cell(b"a", T1))]
        assert LegacyRow(cells) == LegacyRow(list(cells))

    def test_equal_by_replaces_the_cells_in_comparison(self):
        cells = [("0", b"q", Cell(b"a", T1))]
        assert LegacyRow(cells, equal_by="x") != LegacyRow(cells, equal_by="y")

    def test_never_equals_another_type(self):
        assert LegacyRow([]) != "row"

    def test_equal_rows_stay_distinct_in_a_set(self):
        assert len({LegacyRow([]), LegacyRow([])}) == 2


class TestNewestCells:
    """Laid out, picked and joined, against the same cells in a list."""

    @staticmethod
    def _random(rng, count: int) -> list[tuple[int, int, list[int]]]:
        """Cells of six rows in any order, some holding no id."""
        return [
            (*rng.integers(0, (6, 4)).tolist(), rng.integers(2**63, size=size).tolist())
            for size in rng.integers(0, 4, count)
        ]

    @staticmethod
    def _told(cells: NewestCells) -> list[tuple[int, int, list[int]]]:
        assert [part.dtype for part in cells] == [np.int64] * 3 + [np.uint64]
        assert not cells.values.flags.writeable
        found = zip(cells.row.tolist(), cells.column.tolist(), cells.each())
        return [(row, column, value.tolist()) for row, column, value in found]

    @pytest.mark.parametrize("count", [0, 1, 30])
    def test_picked_cells_come_with_their_own_values(self, count):
        rng = np.random.default_rng(274)
        cells = self._random(rng, count)
        laid = NewestCells.laid(cells)
        assert self._told(laid) == cells
        mask, order = rng.random(count) < 0.5, rng.permutation(count)
        assert self._told(laid.picked(mask)) == [
            one for one, held in zip(cells, mask) if held
        ]
        assert self._told(laid.picked(order)) == [cells[at] for at in order]

    @pytest.mark.parametrize("sizes", [(0,), (0, 0), (30,), (12, 0, 20), (1, 1, 1)])
    def test_joined_parts_are_in_their_rows_order_a_row_s_in_the_parts_own(self, sizes):
        rng = np.random.default_rng(274)
        parts = [self._random(rng, size) for size in sizes]
        joined = NewestCells.joined([NewestCells.laid(part) for part in parts])
        every = [one for part in parts for one in part]
        assert self._told(joined) == sorted(every, key=lambda one: one[0])

    def test_placed_cells_take_their_rows_places_in_a_longer_list(self):
        cells = NewestCells.laid([(0, 1, [5]), (2, 0, [6, 7])])
        placed = cells.placed(np.array([3, 4, 9]))
        assert self._told(placed) == [(3, 1, [5]), (9, 0, [6, 7])]


@pytest.mark.parametrize("name", ["_read_byte_row", "_read_byte_rows"])
@pytest.mark.parametrize("backend", ["bigtable", "hbase"])
def test_a_backend_s_read_takes_what_the_interface_declares(backend, name):
    """`read_nodes` passing its backends an argument the interface does not tell of."""
    declared = inspect.signature(getattr(SimpleClient, name)).parameters
    taken = inspect.signature(getattr(get_client_class(backend), name)).parameters
    assert list(taken) == list(declared)


def test_consume_all_leaves_the_rows_in_place():
    rows = LegacyRows({b"k": LegacyRow([])})
    rows.consume_all()
    assert list(rows.rows) == [b"k"]


def test_key_batches_keep_the_keys_order_and_cut_the_last_short():
    assert key_batches([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]
    assert key_batches([1, 2], 2) == [[1, 2]]
    assert not key_batches([], 2)


class TestFanOut:
    def test_outcomes_come_in_the_order_of_the_calls(self):
        def waits(delay, value):
            time.sleep(delay)
            return value

        calls = [(0.05, "a"), (0.0, "b"), (0.02, "c")]
        outcomes = fan_out(waits, calls, 3)
        assert [outcome.call for outcome in outcomes] == calls
        assert [outcome.result for outcome in outcomes] == ["a", "b", "c"]

    def test_an_error_stays_with_its_call(self):
        def fails_on_two(value):
            if value == 2:
                raise ValueError(value)
            return value

        outcomes = fan_out(fails_on_two, [(1,), (2,), (3,)], 2)
        assert [outcome.ok for outcome in outcomes] == [True, False, True]
        assert isinstance(outcomes[1].error, ValueError)

    def test_no_more_calls_run_at_once_than_its_workers(self):
        lock, flying, most = threading.Lock(), [0], [0]

        def watched():
            with lock:
                flying[0] += 1
                most[0] = max(most[0], flying[0])
            time.sleep(0.01)
            with lock:
                flying[0] -= 1
            return True

        assert all(outcome.ok for outcome in fan_out(watched, [()] * 8, 2))
        assert most[0] <= 2

    def test_no_calls_make_no_outcomes(self):
        assert not fan_out(time.sleep, [], 2)
