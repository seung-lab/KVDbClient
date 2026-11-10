# pylint: disable=missing-docstring
import atexit
import os
import subprocess
import sys
import threading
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
from google.oauth2.credentials import Credentials

from kvdbclient import attributes
from kvdbclient.base import ColumnFamilyConfig
from kvdbclient.base import SharedCell
from kvdbclient.bigtable import client as bigtable_client
from kvdbclient.serializers import serialize_uint64

from helpers import CHILD
from helpers import SMALL_BATCH
from helpers import node_ids
from helpers import raise_backend_error
from helpers import write_log
from helpers import write_node
from helpers import write_nodes

pytestmark = pytest.mark.parametrize("backend", ["bigtable"], indirect=True)


def test_renewing_a_superseded_root_lock_fails(client):
    root, op = np.uint64(100), np.uint64(1)
    client.lock_root(root, op)
    write_node(client, root, {attributes.Hierarchy.NewParent: node_ids(200)})
    assert client.renew_lock(root, op) is False


def test_a_user_filter_keeps_that_user_s_ops(client):
    write_log(client, client.create_operation_id(), user="alice")
    write_log(client, client.create_operation_id(), user="bob")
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


def test_reads_without_the_compiled_decoder_return_the_rows_it_returns(
    client, monkeypatch
):
    parent = attributes.Hierarchy.Parent
    write_node(client, 1, {CHILD: node_ids(10, 11), parent: np.uint64(42)})
    write_node(client, 2, {CHILD: node_ids()})
    write_node(client, 3, {parent: np.uint64(43)})

    def read():
        keyed = client.read_nodes(
            node_ids=node_ids(1, 2, 3), properties=[CHILD, parent]
        )
        ranged = client.read_nodes(start_id=np.uint64(1), end_id=np.uint64(4))
        return _columns(keyed), _columns(ranged)

    first = read()
    values = {
        node: {column: [value for value, _ in cells] for column, cells in row.items()}
        for node, row in first[0].items()
    }
    assert values == {
        1: {CHILD.key: [[10, 11]], parent.key: [42]},
        2: {CHILD.key: [[]]},
        3: {parent.key: [43]},
    }
    assert first[1] == first[0]
    monkeypatch.setattr(bigtable_client, "_rows", None)
    assert read() == first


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


def test_a_process_ends_though_a_data_client_thread_waits_on_its_close(backend):
    assert _ran(backend, WAITS_ON_CLOSE) == ""


def test_a_thread_that_outlives_the_main_one_keeps_its_client(backend):
    assert _ran(backend, WAITS_ON_CLOSE + READS_AFTER_MAIN) == "1"


def test_a_forked_child_does_not_wait_for_its_parent_s_clients(backend):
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
