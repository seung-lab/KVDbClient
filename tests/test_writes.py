# pylint: disable=missing-docstring
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from kvdbclient import attributes
from kvdbclient import exceptions
from kvdbclient.base import RowsAlike
from kvdbclient.base import SharedCell
from kvdbclient.serializers import serialize_uint64

from helpers import CHILD
from helpers import node_ids
from helpers import raise_backend_error
from helpers import write_node
from helpers import write_nodes

NODE = np.uint64(100)
EARLY = datetime(2024, 1, 1, tzinfo=timezone.utc)
LATE = datetime(2024, 1, 2, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    "column, value",
    [
        (CHILD, node_ids(10, 20, 30)),
        (attributes.Connectivity.CrossChunkEdge[3], node_ids([1, 2], [3, 4])),
        (attributes.Connectivity.AtomicCrossChunkEdge[0], node_ids([100, 200], [3, 4])),
        (attributes.Hierarchy.Parent, np.uint64(42)),
        (attributes.OperationLogs.UserID, "alice"),
        (attributes.TableMeta.Meta, {"complex": [1, 2, 3]}),
    ],
    ids=["array", "edges", "compressed_edges", "scalar", "string", "pickle"],
)
def test_a_written_value_reads_back(client, column, value):
    write_node(client, NODE, {column: value})
    np.testing.assert_equal(client.read_node(NODE, properties=column)[0].value, value)


def test_of_two_writes_of_one_cell_at_one_time_the_last_is_read(client):
    """Storage keeps no two cells of a column at one time, which the read cache rests
    on to tell which cells a row lacks."""
    when = datetime(2026, 1, 1, tzinfo=timezone.utc)
    node = np.uint64(275)
    for child in (1, 2):
        write_node(client, node, {CHILD: node_ids(child)}, when)
    [cell] = client.read_node(node, properties=CHILD)
    assert cell.value.tolist() == [2] and cell.timestamp == when


class TestWrite:
    def test_one_write_holds_many_rows(self, client):
        ids = write_nodes(client, range(200, 205))
        data = client.read_nodes(node_ids=ids, properties=CHILD)
        np.testing.assert_array_equal([data[i][0].value[0] for i in ids], ids)

    def test_nothing_to_write_is_a_no_op(self, client):
        client.write([])

    def test_lands_while_the_op_holds_its_roots(self, client):
        root, op = np.uint64(600), np.uint64(1)
        client.lock_root(root, op)
        row = client.mutate_row(serialize_uint64(NODE), {CHILD: node_ids(1)})
        client.write([row], root_ids=[root], operation_id=op)
        np.testing.assert_array_equal(
            client.read_node(NODE, properties=CHILD)[0].value, [1]
        )

    def test_refused_while_another_op_holds_a_root(self, client):
        root = np.uint64(500)
        client.lock_root(root, np.uint64(1))
        row = client.mutate_row(serialize_uint64(NODE), {CHILD: node_ids(1)})
        with pytest.raises(exceptions.LockingError):
            client.write([row], root_ids=[root], operation_id=np.uint64(999))
        assert client.read_node(NODE) == {}


@pytest.mark.parametrize("count", [1, 3, 2500])
def test_rows_alike_are_so_many_rows(client, count):
    """Whether they go out with the others or as requests of their own, one or several."""
    parent, alone = attributes.Hierarchy.Parent, np.uint64(9000)
    cells = {parent: np.uint64(7), CHILD: node_ids(10, 20)}
    alike = np.arange(1, count + 1, dtype=np.uint64)
    row = client.mutate_row(serialize_uint64(alone), cells, LATE)
    client.write([RowsAlike(alike, cells, LATE), row])
    rows = client.read_nodes(node_ids=[*alike, alone], properties=[parent, CHILD])
    assert set(rows) == {*alike.tolist(), 9000}
    for row in rows.values():
        [[one], [other]] = row[parent], row[CHILD]
        assert (int(one.value), one.timestamp) == (7, LATE)
        assert (other.value.tolist(), other.timestamp) == ([10, 20], LATE)


class TestSharedCell:
    """Rows of one array that writers of one time each add to one cell."""

    COLUMN = attributes.Connectivity.FakeEdges
    LATER = LATE + timedelta(milliseconds=1)

    def _shared(self, *pairs) -> SharedCell:
        row_key = serialize_uint64(NODE)
        return SharedCell(row_key, self.COLUMN, node_ids(*pairs), LATE)

    def _held(self, client) -> dict[datetime, list]:
        cells = client.read_node(NODE, properties=self.COLUMN)
        return {cell.timestamp: cell.value.tolist() for cell in cells}

    def test_the_rows_of_each_writer_stay_beside_a_cell_of_another_time(self, client):
        write_node(client, NODE, {self.COLUMN: node_ids([9, 9])}, self.LATER)
        client.write([self._shared([1, 2])])
        client.write([self._shared([3, 4], [5, 6])])
        assert self._held(client) == {
            LATE: [[3, 4], [5, 6], [1, 2]],
            self.LATER: [[9, 9]],
        }

    def test_rows_that_are_there_are_not_added_again(self, client):
        for pairs in ([[1, 2]], [[3, 4]], [[1, 2]], [[3, 4], [5, 6]]):
            client.write([self._shared(*pairs)])
        assert self._held(client) == {LATE: [[5, 6], [3, 4], [1, 2]]}

    def test_many_writers_at_once_lose_no_row(self, client):
        """Whatever the row that a cell opens with is, one of bytes 0xff alone too."""
        pairs = [*([at, at + 230] for at in range(1, 41)), [2**64 - 1, 2**64 - 1]]
        with ThreadPoolExecutor(20) as pool:
            list(pool.map(lambda pair: client.write([self._shared(pair)]), pairs))
        assert sorted(self._held(client)[LATE]) == pairs

    def test_a_cell_may_be_larger_than_a_filter(self, client):
        """Bigtable refuses a filter of over 20 KB."""
        pairs = [[at, at] for at in range(1, 2001)]
        client.write([self._shared(*pairs)])
        client.write([self._shared([1, 2])])
        assert self._held(client) == {LATE: [[1, 2], *pairs]}

    @pytest.mark.parametrize(
        "column",
        [attributes.Hierarchy.Parent, attributes.Connectivity.AtomicCrossChunkEdge[0]],
        ids=["one value", "compressed"],
    )
    def test_a_column_that_packs_its_rows_is_refused(self, client, column):
        with pytest.raises(TypeError, match="does not store rows as they are"):
            client.write([self._shared([1, 2])._replace(column=column)])
        assert client.read_node(NODE) == {}

    def test_is_written_beside_the_other_rows_of_its_write(self, client):
        row = client.mutate_row(serialize_uint64(NODE), {CHILD: node_ids(1)})
        client.write([row, self._shared([1, 2])])
        assert client.read_node(NODE, properties=CHILD)[0].value.tolist() == [1]
        assert self._held(client) == {LATE: [[1, 2]]}

    def test_one_that_cannot_be_written_fails_the_write(self, client, monkeypatch):
        monkeypatch.setattr(client, "_add_to_cell", raise_backend_error)
        with pytest.raises(RuntimeError, match="backend down"):
            client.write([self._shared([1, 2])])


class TestDelete:
    def test_delete_row_removes_it(self, client):
        row_key = write_node(client, NODE, {CHILD: node_ids(10)})
        client.delete_row(row_key)
        assert client.read_node(NODE) == {}

    def test_deleting_an_absent_row_is_a_no_op(self, client):
        client.delete_row(b"nonexistent")

    def test_delete_cells_removes_only_the_listed_rows(self, client):
        gone, kept = write_nodes(client, [100, 200])
        client.delete_cells([], row_keys_to_delete=[serialize_uint64(gone)])
        assert set(client.read_nodes(node_ids=[gone, kept], properties=CHILD)) == {kept}

    def test_delete_cells_removes_only_the_listed_version(self, client):
        write_node(client, NODE, {CHILD: node_ids(1)}, EARLY)
        write_node(client, NODE, {CHILD: node_ids(2)}, LATE)
        client.delete_cells([(serialize_uint64(NODE), CHILD, [LATE])])
        np.testing.assert_array_equal(
            client.read_node(NODE, properties=CHILD)[0].value, [1]
        )
