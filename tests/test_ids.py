# pylint: disable=missing-docstring, protected-access
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from kvdbclient.attributes import Concurrency
from kvdbclient.base import COUNTER_SHARDS
from kvdbclient.base import OPERATION_COUNT_BITS
from kvdbclient.base import OPERATION_IDS_END
from kvdbclient.base import OPERATION_ROWS

from helpers import T1

CHUNK = np.uint64(1 << 32)


def _segment(node_id) -> int:
    return int(np.uint64(node_id) ^ CHUNK)


class TestNodeIds:
    def test_ids_are_unique(self, client):
        assert client.create_node_id(CHUNK) != client.create_node_id(CHUNK)

    def test_a_batch_holds_distinct_ids(self, client):
        assert len(np.unique(client.create_node_ids(CHUNK, 5))) == 5

    def test_the_max_is_the_last_created(self, client):
        ids = client.create_node_ids(CHUNK, 3)
        assert client.get_max_node_id(CHUNK) == ids.max()

    def test_set_max_on_a_fresh_counter_sets_it(self, client):
        client.set_max_node_id(CHUNK, CHUNK | np.uint64(10))
        assert client.get_max_node_id(CHUNK) == CHUNK | np.uint64(10)

    def test_ids_created_after_set_max_exceed_it(self, client):
        client.set_max_node_id(CHUNK, CHUNK | np.uint64(10))
        assert _segment(client.create_node_id(CHUNK)) > 10

    def test_set_max_adds_to_the_counter(self, client):
        client.create_node_ids(CHUNK, 3)
        client.set_max_node_id(CHUNK, CHUNK | np.uint64(7))
        assert _segment(client.get_max_node_id(CHUNK)) == 10

    def test_root_chunk_ids_are_distinct_and_counted(self, client):
        ids = client.create_node_ids(CHUNK, 5, root_chunk=True)
        assert len(np.unique(ids)) == 5
        assert client.get_max_node_id(CHUNK, root_chunk=True) == ids.max()


@pytest.fixture
def sharded(client, monkeypatch):
    """The client of a table that asks for many rows to count its operations."""
    monkeypatch.setattr(client, "sharded_operation_ids", True)
    return client


def _asked_at_once(client, count: int) -> list[int]:
    """The IDs of `count` new operations, by many askers at once."""
    with ThreadPoolExecutor(16) as pool:
        ids = pool.map(lambda _: client.create_operation_id(), range(count))
        return [int(one) for one in ids]


class TestOperationIds:
    def test_a_fresh_table_s_max_is_zero(self, client):
        assert client.get_max_operation_id() == 0

    def test_one_row_counts_a_table_s_operations(self, client):
        """None is left out, and each is above the one before."""
        assert sorted(_asked_at_once(client, 600)) == list(range(1, 601))
        assert [client.create_operation_id() for _ in range(3)] == [601, 602, 603]
        assert client.operation_counts() == {OPERATION_ROWS[0]: 603}
        assert client.get_max_operation_id() == 603

    def test_every_other_row_counts_those_of_a_table_that_asks_for_it(self, sharded):
        """So that no row is asked by all."""
        ids = _asked_at_once(sharded, 600)
        assert len(set(ids)) == 600
        counts = sharded.operation_counts()
        assert sum(counts.values()) == 600 and OPERATION_ROWS[0] not in counts
        assert len(counts) > 150 and max(counts.values()) < 20
        assert sharded.get_max_operation_id() == max(ids)

    def test_a_table_that_changes_how_it_counts_gives_no_id_again(
        self, client, monkeypatch
    ):
        """Its one row goes on where it stopped."""
        ids = []
        for many in (False, True, False, True):
            monkeypatch.setattr(client, "sharded_operation_ids", many)
            ids.append([int(client.create_operation_id()) for _ in range(20)])
        assert len(set(sum(ids, []))) == 80
        assert ids[0] + ids[2] == list(range(1, 41))

    def test_processes_that_share_numpy_s_randomness_draw_apart(self, sharded):
        """As those a server forks do, for operations and for new roots."""
        operations, roots = [], []
        for _ in range(2):
            np.random.seed(0)
            ids = [int(sharded.create_operation_id()) for _ in range(8)]
            operations.append([one >> OPERATION_COUNT_BITS for one in ids])
            made = [sharded.create_node_id(CHUNK, root_chunk=True) for _ in range(8)]
            roots.append([_segment(one) % COUNTER_SHARDS for one in made])
        assert operations[0] != operations[1] and roots[0] != roots[1]

    def test_no_two_rows_hand_out_one_id_below_every_node_s(self, client):
        """By many askers at once, in rows that hold ids already."""
        rows = [OPERATION_ROWS[number] for number in (0, 1, 2, 255, 256)]
        before = [client._count_operations(row, 3) for row in rows]
        with ThreadPoolExecutor(16) as pool:
            after = pool.map(lambda row: client._count_operations(row, 2), rows * 20)
        ids = np.concatenate([*before, *after]).tolist()
        assert len(set(ids)) == len(ids) == 5 * 43
        # JavaScript holds each exactly, and a node's id opens with its layer.
        assert max(ids) < OPERATION_IDS_END <= 2**53 < 1 << 56

    def test_the_counts_and_the_max_are_over_every_row(self, client):
        first, seventh = OPERATION_ROWS[0], OPERATION_ROWS[7]
        client._count_operations(first, 3)
        highest = client._count_operations(seventh, 2)[-1]
        assert client.operation_counts() == {first: 3, seventh: 2}
        assert client.get_max_operation_id() == highest == (7 << 44) + 2

    def test_a_row_past_its_range_hands_out_none(self, client):
        """The next id would be the next row's."""
        row, counter = OPERATION_ROWS[1], Concurrency.Counter
        end = counter.basetype((1 << OPERATION_COUNT_BITS) - 1)
        client.write([client.mutate_row(row.key, {counter: end}, T1)])
        with pytest.raises(RuntimeError, match="handed out all"):
            client._count_operations(row, 1)
