# pylint: disable=missing-docstring
from datetime import timedelta

import numpy as np
import pytest

from kvdbclient.attributes import OperationLogs
from kvdbclient.base import OPERATION_ROWS

from helpers import LOG_ROOTS
from helpers import LOG_WRITTEN
from helpers import OP_TIME
from helpers import node_ids
from helpers import raise_backend_error
from helpers import write_log
from helpers import write_node


class TestReadLogEntry:
    def test_an_absent_op_reads_empty(self, client):
        assert client.read_log_entry(np.uint64(99999)) == ({}, None)

    def test_reads_newest_values_and_the_op_time(self, client):
        write_log(client, 1)
        record, op_time = client.read_log_entry(np.uint64(1))
        assert record[OperationLogs.UserID] == "alice"
        np.testing.assert_array_equal(record[OperationLogs.RootID], LOG_ROOTS)
        assert op_time == OP_TIME

    def test_an_undated_record_dates_by_its_root_ids_cell(self, client):
        write_log(client, 1, op_time=None)
        assert client.read_log_entry(np.uint64(1))[1] == LOG_WRITTEN


class TestReadLogEntries:
    def test_by_ids_reads_each(self, client):
        write_log(client, 1)
        write_log(client, 2, user="bob")
        assert set(client.read_log_entries(operation_ids=node_ids(1, 2))) == {1, 2}

    def test_absent_ids_read_empty(self, client):
        assert client.read_log_entries(operation_ids=node_ids(99999)) == {}

    def test_without_ids_reads_every_op_of_every_row(self, client):
        ids = [OPERATION_ROWS[number].ids(1, 2) for number in (0, 1, 256)]
        ids = np.concatenate(ids)
        for one in ids:
            write_log(client, one)
        write_node(client, 1 << 56, {OperationLogs.UserID: "a node's row"})
        assert set(client.read_log_entries()) == set(ids)

    @pytest.mark.parametrize("ids", [None, node_ids(1, 2, 3)])
    def test_having_leaves_the_filtering_to_storage(self, client, monkeypatch, ids):
        for op in (1, 2, 3):
            write_log(client, op)
        write_node(client, 2, {OperationLogs.StaleCrossEdges: True}, OP_TIME)
        asked, read_nodes = [], client.read_nodes
        monkeypatch.setattr(
            client, "read_nodes", lambda **kw: asked.append(kw) or read_nodes(**kw)
        )
        client.read_log_entries(operation_ids=ids, having=OperationLogs.StaleCrossEdges)
        # The first read hands storage the column as its one filter, over the ids asked
        # or every id; the second asks, by key, for the rows storage kept and no other.
        filtered, whole = asked
        assert filtered["properties"] == [OperationLogs.StaleCrossEdges]
        assert filtered.get("node_ids") is ids
        assert [int(i) for i in whole["node_ids"]] == [2]
        assert whole["properties"] == OperationLogs.all()

    @pytest.mark.parametrize("ids", [None, node_ids(1)])
    def test_no_read_asks_for_a_counter(self, client, monkeypatch, ids):
        write_log(client, 1)
        monkeypatch.setattr(client, "operation_counts", raise_backend_error)
        assert set(client.read_log_entries(operation_ids=ids)) == {1}

    @pytest.mark.parametrize(
        "asked, kept",
        [
            ({}, {2}),
            ({"start_time": OP_TIME}, {2}),
            ({"end_time": OP_TIME}, set()),
            ({"operation_ids": node_ids(2, 3)}, {2}),
            ({"operation_ids": node_ids(1, 3)}, set()),
        ],
    )
    def test_having_keeps_the_ops_holding_the_column_each_read_whole(
        self, client, asked, kept
    ):
        for op in (1, 2, 3):
            write_log(client, op)
        # The mark carries the op's time, a day after the row's other cells.
        write_node(client, 2, {OperationLogs.StaleCrossEdges: True}, OP_TIME)
        marked = client.read_log_entries(having=OperationLogs.StaleCrossEdges, **asked)
        assert set(marked) == kept
        assert [log[OperationLogs.UserID] for log in marked.values()] == [
            "alice"
        ] * len(kept)


# Operation id -> its edit's milliseconds; op 6 succeeded with none recorded.
DURATIONS = {1: 500, 2: 9_999, 3: 10_000, 4: 30_000, 5: 120_000}


class TestDuration:
    def test_its_digits_sort_as_its_numbers(self):
        cells = [
            OperationLogs.Duration.serialize(np.uint64(ms)) for ms in (9, 10, 1000)
        ]
        assert cells == sorted(cells)
        assert OperationLogs.Duration.deserialize(cells[1]) == 10

    @pytest.mark.parametrize(
        "least, kept", [(10_000, {3, 4, 5}), (10_001, {4, 5}), (0, {1, 2, 3, 4, 5})]
    )
    def test_storage_keeps_the_ops_at_least_that_long_each_read_whole(
        self, client, least, kept
    ):
        for op in range(1, 7):
            write_log(client, op)
            if op in DURATIONS:
                write_node(client, op, {OperationLogs.Duration: DURATIONS[op]}, OP_TIME)
        long = client.read_log_entries(min_duration_ms=least)
        assert set(long) == kept
        for op, log in long.items():
            assert (log[OperationLogs.UserID], log[OperationLogs.Duration]) == (
                "alice",
                DURATIONS[op],
            )

    def test_the_newest_duration_decides(self, client):
        write_log(client, 1)
        write_node(client, 1, {OperationLogs.Duration: 60_000}, OP_TIME)
        write_node(
            client, 1, {OperationLogs.Duration: 50}, OP_TIME + timedelta(seconds=1)
        )
        assert client.read_log_entries(min_duration_ms=10_000) == {}

    def test_a_duration_bound_and_another_column_are_refused_together(self, client):
        with pytest.raises(ValueError, match="not both"):
            client.read_log_entries(
                having=OperationLogs.StaleCrossEdges, min_duration_ms=10_000
            )
