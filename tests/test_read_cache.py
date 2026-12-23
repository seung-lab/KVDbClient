# pylint: disable=missing-docstring, redefined-outer-name
import numpy as np
import pytest

from kvdbclient.read_cache import ABSENT
from kvdbclient.read_cache import ReadCache


class CountingLoader:
    """A loader over a fixed table that records the rows of each call."""

    def __init__(self, table):
        self.table = table
        self.calls = []

    def __call__(self, rows):
        self.calls.append(rows.tolist())
        return {row: self.table[row] for row in rows.tolist() if row in self.table}


def refuse(rows):
    raise AssertionError(f"storage was asked for {rows.tolist()}")


class TestStore:
    def test_a_row_is_read_once(self):
        cache, load = ReadCache(), CountingLoader({1: 10})
        for _ in range(3):
            assert cache.rows([1], load) == [10]
        assert load.calls == [[1]]

    def test_an_absent_row_is_asked_once(self):
        cache, load = ReadCache(), CountingLoader({1: 10})
        assert cache.rows([1, 2], load) == [10, ABSENT]
        assert cache.rows([2], refuse) == [ABSENT]
        assert load.calls == [[1, 2]]

    def test_rows_asked_together_cost_one_load_of_the_misses(self):
        cache, load = ReadCache(), CountingLoader({row: row * 2 for row in range(100)})
        cache.rows(np.arange(40), load)
        assert cache.rows(np.arange(100), load) == [row * 2 for row in range(100)]
        assert load.calls == [list(range(40)), list(range(40, 100))]

    def test_answers_come_in_the_order_asked_with_repeats(self):
        cache = ReadCache()
        cache.rows([1, 2], CountingLoader({1: 10, 2: 20}))
        assert cache.rows([2, 1, 2], refuse) == [20, 10, 20]

    def test_a_failed_load_is_not_remembered(self):
        cache, load = ReadCache(), CountingLoader({1: 10})

        def broken(rows):
            raise ConnectionError("storage is away")

        with pytest.raises(ConnectionError):
            cache.rows([1], broken)
        assert cache.rows([1], load) == [10]
        assert load.calls == [[1]]

    def test_a_dropped_row_is_read_again_and_its_neighbours_are_not(self):
        cache, load = ReadCache(), CountingLoader({1: 10, 2: 20})
        cache.rows([1, 2], load)
        cache.drop([1])
        assert cache.rows([1, 2], load) == [10, 20]
        assert load.calls == [[1, 2], [1]]

    def test_clear_forgets_every_row(self):
        cache, load = ReadCache(), CountingLoader({1: 10})
        for _ in range(2):
            cache.rows([1], load)
            cache.clear()
        assert load.calls == [[1]] * 2

    @pytest.mark.parametrize("how", ["dropped", "cleared"])
    def test_a_row_dropped_while_a_load_is_out_is_that_load_s_alone(self, how):
        """The load can have read it before the write it was dropped for."""
        cache, load = ReadCache(), CountingLoader({1: 10, 2: 20, 3: 30})
        cache.rows([3], load)

        def while_out(rows):
            found = load(rows)
            if how == "dropped":
                cache.drop([2, 3])
            else:
                cache.clear()
            load.table = {1: 11, 2: 21, 3: 31}
            return found

        assert cache.rows([1, 2, 3], while_out) == [10, 20, 30]
        kept = 10 if how == "dropped" else 11
        assert cache.rows([1, 2, 3], load) == [kept, 21, 31]

    def test_a_row_two_loads_bring_stays_as_the_first_kept_it(self):
        cache, load = ReadCache(), CountingLoader({1: 10, 2: 20})

        def beside(rows):
            assert cache.rows([1], load) == [10]
            load.table = {1: 11, 2: 21}
            return load(rows)

        assert cache.rows([1, 2], beside) == [10, 21]
        assert cache.rows([1, 2], refuse) == [10, 21]
        assert cache.rows([4], CountingLoader({})) == [ABSENT]

    def test_a_row_is_renewed_only_as_it_was_kept(self):
        cache, first = ReadCache(), object()
        cache.rows([1, 2], CountingLoader({1: first, 2: first}))
        cache.drop([2])
        for row in (1, 2):
            cache.renew(row, first, "whole")
        assert cache.kept([1, 2]) == ["whole", None]

    def test_two_caches_share_nothing(self):
        ReadCache().rows([1], CountingLoader({1: 10}))
        assert ReadCache().rows([1], CountingLoader({})) == [ABSENT]
