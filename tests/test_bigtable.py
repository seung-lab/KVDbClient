# pylint: disable=missing-docstring
import atexit
import os
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from datetime import timedelta
from datetime import timezone

import numpy as np
import pytest
from google.api_core.exceptions import ServiceUnavailable
from google.cloud.bigtable.column_family import GCRuleIntersection
from google.cloud.bigtable.column_family import MaxAgeGCRule
from google.cloud.bigtable.column_family import MaxVersionsGCRule
from google.cloud.bigtable.data import BigtableDataClient
from google.cloud.bigtable.data import RowMutationEntry
from google.cloud.bigtable_v2.types import MutateRowsRequest
from google.cloud.bigtable_v2.types import MutateRowsResponse
from google.oauth2.credentials import Credentials

from kvdbclient import attributes
from kvdbclient.base import ColumnFamilyConfig
from kvdbclient.base import RowsAlike
from kvdbclient.base import SharedCell
from kvdbclient.bigtable import client as bigtable_client
from kvdbclient.exceptions import KVDBClientError
from kvdbclient.serializers import serialize_uint64

from helpers import CHILD
from helpers import SMALL_BATCH
from helpers import node_ids
from helpers import raise_backend_error
from helpers import write_log
from helpers import write_node
from helpers import write_nodes

pytestmark = pytest.mark.parametrize("backend", ["bigtable"], indirect=True)


@pytest.mark.parametrize("fits", [True, False])
def test_the_message_of_a_bulk_write_is_the_library_s(client, monkeypatch, fits):
    """Built in one step, or by the library where that fails, as it would beside one that
    keeps its mutations another way."""
    when = datetime(2026, 1, 2, tzinfo=timezone.utc)
    cells = {CHILD: node_ids(10, 11), attributes.Hierarchy.Parent: np.uint64(7)}
    entry = client.mutate_row(b"key", cells, time_stamp=when)
    expected = RowMutationEntry(b"key", entry.mutations)._to_pb()
    if not fits:
        monkeypatch.setattr(bigtable_client, "_MUTATION", None)
    assert entry._to_pb() == expected
    client.write([entry, client.mutate_row(b"other", cells, time_stamp=when)])
    assert client._read_byte_rows(row_keys=[b"key"])[b"key"][CHILD][0].timestamp == when


class TestWritesOfSeveralRequests:
    """One too large for a request: its parts are out at once, and each has its outcome."""

    @pytest.fixture(autouse=True)
    def small(self, monkeypatch):
        monkeypatch.setattr(bigtable_client, "BULK_MUTATIONS", 10)

    @pytest.fixture(params=["in turns", "by threads"])
    def parts(self, client, monkeypatch, request) -> list[str]:
        """What becomes of each request `client` sends, in order: `out`, then `done`."""
        if request.param == "by threads":
            monkeypatch.setattr(type(client), "takes_turns", False)
        elif not client.takes_turns:
            pytest.skip("no turns without lanes and greenlet")
        met, send = [], client._table.bulk_mutate_rows

        def noted(entries, **how):
            met.append("out")
            try:
                return send(entries, **how)
            finally:
                met.append("done")

        monkeypatch.setattr(client._table, "bulk_mutate_rows", noted)
        return met

    def test_as_many_are_out_at_once_as_may_be(self, client, parts):
        ids = write_nodes(client, range(1, 96))
        assert client.read_nodes(node_ids=ids, properties=CHILD).keys() == set(ids)
        assert parts.count("out") == parts.count("done") == 10
        if client.takes_turns:
            assert parts[: bigtable_client.BULK_WORKERS] == ["out"] * 8

    def test_one_that_fails_keeps_no_other_back_and_fails_the_write(
        self, client, parts
    ):
        rows = [
            client.mutate_row(serialize_uint64(np.uint64(at)), {CHILD: node_ids(at)})
            for at in range(1, 96)
        ]
        rows[3].mutations[0].family = "no such family"
        with pytest.raises(KVDBClientError, match="Bulk write failed"):
            client.write(rows)
        written = client.read_nodes(node_ids=np.arange(1, 96), properties=CHILD)
        assert set(written) == set(range(1, 96)) - {4}
        assert parts.count("done") == 10


class TestRowsAlike:
    """Many of them go out as one message, tried once; the library writes what is left."""

    COUNT = 150
    CELLS = {attributes.Hierarchy.Parent: np.uint64(7), CHILD: node_ids(10, 20)}
    WHEN = datetime(2026, 1, 2, tzinfo=timezone.utc)

    @pytest.fixture
    def alike(self) -> RowsAlike:
        ids = np.arange(1, self.COUNT + 1, dtype=np.uint64)
        return RowsAlike(ids, self.CELLS, self.WHEN)

    @pytest.fixture
    def left(self, client, monkeypatch) -> list[bytes]:
        """The keys of the rows the library was given to write."""
        left, write = [], client._table.bulk_mutate_rows

        def noted(entries, *, operation_timeout, attempt_timeout):
            assert 0 < attempt_timeout <= operation_timeout
            left.extend(entry.row_key for entry in entries)
            within = {"attempt_timeout": attempt_timeout}
            return write(entries, operation_timeout=operation_timeout, **within)

        monkeypatch.setattr(client._table, "bulk_mutate_rows", noted)
        return left

    def _held(self, client) -> int:
        """How many of the rows are there, each whole."""
        ids = np.arange(1, self.COUNT + 1, dtype=np.uint64)
        rows = client.read_nodes(node_ids=ids, properties=list(self.CELLS))
        for row in rows.values():
            [[one], [other]] = (row[column] for column in self.CELLS)
            assert (int(one.value), other.value.tolist()) == (7, [10, 20])
            assert one.timestamp == other.timestamp == self.WHEN
        return len(rows)

    def test_their_message_is_the_one_of_so_many_rows(self, client):
        keys = [b"%020d" % at for at in (7, 10**19, 2**64 - 1)]
        rows = [client.mutate_row(key, self.CELLS, self.WHEN) for key in keys]
        named = {"table_name": client._table.table_name, "app_profile_id": None}
        entries = [row._to_pb() for row in rows]
        asked = bigtable_client._repeated(client._table, keys, rows[1])
        assert asked == MutateRowsRequest(entries=entries, **named)

    @pytest.mark.parametrize(
        "fails", ["at once", "on its way", "in some rows", "in shape"]
    )
    def test_what_is_not_seen_landed_is_the_library_s_to_write(
        self, client, monkeypatch, alike, left, fails
    ):
        """Whether it landed or not: after a call that is refused, one that ends before
        all answers are in, rows that fail, and in a library that has no such call."""
        calls = client._table.client._gapic_client
        send, some = calls.mutate_rows, range(40, 60)

        def answers(request):
            for answer in send(request=request, timeout=5.0, retry=None):
                told = MutateRowsResponse.to_dict(answer)["entries"]
                if fails == "on its way":
                    yield MutateRowsResponse(entries=told[:100])
                    raise ServiceUnavailable("lost")
                for at in some:
                    told[at]["status"] = {"code": 14, "message": "later"}
                yield MutateRowsResponse(entries=told)

        def asked(request=None, timeout=None, retry=None):
            if left:  # the library's own try
                return send(request=request, timeout=timeout, retry=retry)
            if fails == "at once":
                raise ServiceUnavailable("down")
            return answers(request)

        if fails == "in shape":
            monkeypatch.setattr(bigtable_client, "_repeated", None)
        else:
            monkeypatch.setattr(calls, "mutate_rows", asked)
        client.write([alike])
        keys = [b"%020d" % at for at in range(1, self.COUNT + 1)]
        expected = {"on its way": keys[100:], "in some rows": [keys[at] for at in some]}
        assert left == expected.get(fails, keys)
        assert self._held(client) == self.COUNT

    def test_one_that_can_not_be_written_fails_the_write(self, client, alike, left):
        column = CHILD._replace(family_id="no such family")
        with pytest.raises(KVDBClientError, match="Bulk write failed"):
            client.write([alike._replace(cells={column: node_ids(1)})])
        assert len(left) == self.COUNT

    def test_they_are_cut_as_so_many_rows_are(self, client, monkeypatch, alike, left):
        """By how many mutations a request holds, and by the bytes of their values."""
        sent, make = [], bigtable_client._repeated

        def noted(table, keys, entry):
            sent.append(len(keys))
            return make(table, keys, entry)

        monkeypatch.setattr(bigtable_client, "_repeated", noted)
        monkeypatch.setattr(bigtable_client, "BULK_MUTATIONS", 100)
        client.write([alike])
        size = bigtable_client._bytes(client.mutate_row(b"key", self.CELLS))
        monkeypatch.setattr(bigtable_client, "BULK_BYTES", 30 * size)
        client.write([alike])
        assert sent == [50, 50, 50, *[30] * 5] and left == []
        assert self._held(client) == self.COUNT


@pytest.mark.parametrize("held", [True, False])
def test_a_release_lets_go_of_both_locks_in_one_step(client, monkeypatch, held):
    """Whether the lock that runs out is on the root still, or gone."""
    root, op = np.uint64(100), np.uint64(1)
    write_node(client, root, {CHILD: node_ids(10)})
    assert not held or client.lock_root(root, op)
    assert client.lock_root_indefinitely(root, op)
    asked, ask = [], client._check_and_mutate
    monkeypatch.setattr(
        client, "_check_and_mutate", lambda *a, **kw: asked.append(a) or ask(*a, **kw)
    )
    assert client.release_root(root, op) is True and len(asked) == 1
    assert client.lock_root(root, np.uint64(2))


def test_renewing_a_superseded_root_lock_fails(client):
    root, op = np.uint64(100), np.uint64(1)
    client.lock_root(root, op)
    write_node(client, root, {attributes.Hierarchy.NewParent: node_ids(200)})
    assert client.renew_lock(root, op) is False


def test_a_user_filter_keeps_that_user_s_ops(client):
    write_log(client, 1, user="alice")
    write_log(client, 2, user="bob")
    assert set(client.read_log_entries(user_id="alice")) == {1}


def test_an_empty_column_filter_raises(client):
    write_node(client, 100, {CHILD: node_ids(10)})
    with pytest.raises(ValueError, match="Empty column filter"):
        client.read_nodes(node_ids=[np.uint64(100)], properties=[])


def test_a_shared_cell_whose_answer_is_lost_is_written_once(client, monkeypatch):
    """The write can have landed when storage fails the call, and is asked for again."""
    column = attributes.Connectivity.FakeEdges
    when = datetime(2026, 1, 1, tzinfo=timezone.utc)
    row_key = serialize_uint64(np.uint64(100))
    set_if, failures = client._check_and_mutate, [ServiceUnavailable("no answer")]

    def answer_lost(*asked, **named):
        matched = set_if(*asked, **named)
        if failures:
            raise failures.pop()
        return matched

    monkeypatch.setattr(client, "_check_and_mutate", answer_lost)
    client.write([SharedCell(row_key, column, node_ids([1, 2]), when)])
    (cell,) = client.read_node(np.uint64(100), properties=column)
    assert cell.value.tolist() == [[1, 2]] and not failures


def test_ids_holding_a_value_are_found_by_a_filter_at_the_server(client, monkeypatch):
    """The Bigtable client's own read: the value is matched by the request's filter."""
    flag, invalid = attributes.Hierarchy.Integrity, 1
    write_node(client, 100, {flag: invalid})
    write_node(client, 200, {flag: 2})
    asked = []
    read = client._read

    def filtered(row_keys=None, row_ranges=None, row_filter=None):
        asked.append(row_filter)
        return read(row_keys=row_keys, row_ranges=row_ranges, row_filter=row_filter)

    monkeypatch.setattr(client, "_read", filtered)
    found = client.read_node_ids_holding(np.uint64(100), np.uint64(200), flag, invalid)
    assert found.tolist() == [100]
    assert len(asked) == 1 and asked[0] is not None


def _columns(rows) -> dict[int, dict[bytes, list[tuple[list[int], datetime]]]]:
    """Each row's columns, their cells as values and timestamps, by node id."""
    return {
        int(node): {
            column.key: [(np.asarray(c.value).tolist(), c.timestamp) for c in cells]
            for column, cells in row.items()
        }
        for node, row in rows.items()
    }


def test_a_keyed_read_sent_as_several_requests_returns_what_one_returns(one_table, way):
    """Keys out of order and repeated; the rows come back once each, in key order."""
    del way
    small = one_table(max_row_key_count=SMALL_BATCH)
    ids = write_nodes(small, range(1, 2 * SMALL_BATCH + 4))
    mixed = np.concatenate([ids[::-2], ids[1::2], ids[:3]])
    found = small.read_nodes(node_ids=mixed, properties=CHILD)
    assert list(found) == ids.tolist()
    span = {"start_id": ids[0], "end_id": ids[-1], "end_id_inclusive": True}
    assert _columns(small.read_nodes(node_ids=mixed)) == _columns(
        small.read_nodes(**span)
    )
    assert all(found[i][0].value.tolist() == [i] for i in ids.tolist())


def test_a_new_table_deletes_no_cell_for_its_age(client_no_table):
    client_no_table.create_table({}, "1.0")
    families = client_no_table._admin_table.list_column_families()
    rules = {name: family.gc_rule for name, family in families.items()}
    newest = MaxVersionsGCRule(1)
    assert rules == {"0": None, "1": newest, "2": None, "3": None, "4": None}


def test_a_family_with_both_limits_collects_by_both(client_no_table):
    both = ColumnFamilyConfig("5", max_versions=1, max_age=timedelta(days=1))
    families = [ColumnFamilyConfig("0"), both]
    client_no_table.create_table({}, "1.0", column_families=families)
    rule = client_no_table._admin_table.list_column_families()["5"].gc_rule
    expected = [MaxVersionsGCRule(1), MaxAgeGCRule(timedelta(days=1))]
    assert rule == GCRuleIntersection(expected)


def test_new_limits_take_the_place_of_a_family_s_own(client):
    """And change no other family's. None at all takes its own away."""

    def rules():
        families = client._admin_table.list_column_families()
        return {name: family.gc_rule for name, family in families.items()}

    before = rules()
    client.update_column_family(ColumnFamilyConfig("1", max_age=timedelta(days=30)))
    assert rules() == before | {"1": MaxAgeGCRule(timedelta(days=30))}
    client.update_column_family(ColumnFamilyConfig("1"))
    assert rules() == before | {"1": None}


def test_what_is_past_a_family_s_new_limit_goes(client):
    """By the age each cell has of its own, not from when the limit was set."""
    pairs = attributes.Connectivity.AtomicCrossChunkEdge[2]  # of that family
    links = attributes.Connectivity.CrossChunkEdge[2]  # of another
    value, now = node_ids([1, 2]), datetime.now(timezone.utc)
    for node, days in ((100, 31), (101, 29)):
        when = client.get_compatible_timestamp(now - timedelta(days=days))
        write_node(client, node, {pairs: value, links: value}, when)
    client.update_column_family(ColumnFamilyConfig("3", max_age=timedelta(days=30)))
    until = time.monotonic() + 20
    while pairs in client.read_node(np.uint64(100)) and time.monotonic() < until:
        time.sleep(0.2)
    held = [set(client.read_node(np.uint64(node))) for node in (100, 101)]
    assert held == [{links}, {pairs, links}]


def test_no_client_writes_the_library_s_metrics(backend, monkeypatch):
    """Away from an emulator, where the library starts their writer by itself."""
    monkeypatch.delenv("BIGTABLE_EMULATOR_HOST")
    monkeypatch.setattr(
        BigtableDataClient, "_start_background_channel_refresh", lambda _self: None
    )
    real = backend._replace(
        config=backend.config._replace(CREDENTIALS=Credentials("token"))
    )
    client = real.client(create_table=False)
    assert client._data_client._metrics.handlers == []
    client.close()


def test_close_survives_a_data_client_that_fails_to_close(client, monkeypatch):
    monkeypatch.setattr(client._data_client, "close", raise_backend_error)
    client.close()


#: Builds a client, then leaves a pool thread of its data client waiting a minute on the
#: client's close, as the library's channel refresh waits when no emulator is set.
WAITS_ON_CLOSE = """
import multiprocessing, sys, threading, time
from google.auth.credentials import AnonymousCredentials
from kvdbclient import get_client_class, get_config_class

config = get_config_class("bigtable")(
    PROJECT=sys.argv[1],
    INSTANCE=sys.argv[2],
    ADMIN=True,
    READ_ONLY=False,
    CREDENTIALS=AnonymousCredentials(),
)
client = get_client_class("bigtable")(table_id=sys.argv[3], config=config)
data_client = client._data_client
data_client._channel_refresh_task = data_client._executor.submit(
    data_client._is_closed.wait, 60
)
"""
#: Then has a thread read once the main one has returned.
READS_AFTER_MAIN = """
client.create_table(meta={}, version="1")

def read():
    threading.main_thread().join()
    time.sleep(0.2)
    print(client.read_table_version())

threading.Thread(target=read).start()
"""
#: Then times a forked child that does nothing.
FORKS = """
child = multiprocessing.get_context("fork").Process(target=int)
began = time.monotonic()
child.start()
child.join()
print(time.monotonic() - began)
"""


def _ran(backend, script: str) -> str:
    """What `script` prints in a process of its own, which must end within 20 s."""
    paths = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    command = [sys.executable, "-c", script, backend.config.PROJECT]
    command += [backend.config.INSTANCE, f"t_{uuid.uuid4().hex[:12]}"]
    ended = subprocess.run(
        command, env=paths, timeout=20, check=True, capture_output=True, text=True
    )
    return ended.stdout.strip()


def test_a_thread_that_outlives_the_main_one_keeps_its_client(backend):
    assert _ran(backend, WAITS_ON_CLOSE + READS_AFTER_MAIN) == "1"


def test_a_process_ends_though_a_thread_waits_on_its_client_s_close(backend):
    """And a child it forks does not wait for that client at all."""
    assert float(_ran(backend, WAITS_ON_CLOSE + FORKS)) < 1


def test_without_the_threading_hook_atexit_ends_the_refreshes(client, monkeypatch):
    registered = []
    monkeypatch.delattr(threading, "_register_atexit")
    monkeypatch.setattr(atexit, "register", registered.append)
    bigtable_client._end_channel_refreshes_at_shutdown()
    [end_refreshes] = registered
    assert not client._data_client._is_closed.is_set()
    end_refreshes()
    assert client._data_client._is_closed.is_set()
    client.create_operation_id()
