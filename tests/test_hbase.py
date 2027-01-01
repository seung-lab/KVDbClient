# pylint: disable=missing-docstring
from datetime import datetime
from datetime import timedelta
from datetime import timezone

import numpy as np
import pytest
from urllib3.connection import HTTPConnection

from kvdbclient import attributes
from kvdbclient import exceptions
from kvdbclient.attributes import TableMeta
from kvdbclient.base import ColumnFamilyConfig
from kvdbclient.base import SharedCell
from kvdbclient.serializers import serialize_uint64

from helpers import CHILD
from helpers import node_ids
from helpers import write_node

pytestmark = pytest.mark.parametrize("backend", ["hbase"], indirect=True)


def test_requests_one_after_another_share_a_connection(client, monkeypatch):
    """The stand-in server leaves a connection open: with one for each request, a loaded
    machine lets more of them wait than its queue holds, and resets those."""
    made, connect = [], HTTPConnection.connect
    monkeypatch.setattr(
        HTTPConnection, "connect", lambda one: made.append(one) or connect(one)
    )
    assert len({int(client.create_operation_id()) for _ in range(3)}) == 3
    assert made == []


def test_a_shared_cell_is_written_only_while_its_row_s_lock_is_held(
    client, monkeypatch
):
    """Who stands still past the lock's time, between the read and the write, reads again
    what another wrote meanwhile."""
    column, node = attributes.Connectivity.FakeEdges, np.uint64(100)
    row_key, when = serialize_uint64(node), datetime(2026, 1, 1, tzinfo=timezone.utc)
    slow, other = (
        SharedCell(row_key, column, node_ids(pair), when) for pair in ([1, 2], [3, 4])
    )
    read, meanwhile = client._fetch_rows_by_keys, [other]

    def stood_still(*asked, **named):
        found = read(*asked, **named)
        if meanwhile:
            client._delete_column(row_key, attributes.Concurrency.Lock)
            client.write([meanwhile.pop()])
        return found

    monkeypatch.setattr(client, "_fetch_rows_by_keys", stood_still)
    client.write([slow])
    (cell,) = client.read_node(node, properties=column)
    assert cell.value.tolist() == [[1, 2], [3, 4]]


def test_new_limits_change_the_schema_of_their_family_alone(client):
    def families():
        schema = client._session.get(client._table_url("/schema")).json()
        return {one["name"]: one for one in schema["ColumnSchema"]}

    before = families()
    client.update_column_family(ColumnFamilyConfig("3", max_age=timedelta(days=30)))
    assert families() == before | {"3": {"name": "3", "TTL": str(30 * 24 * 3600)}}
    assert len(before) == 5


def test_a_schema_sent_whole_takes_the_other_families_cells(client):
    """As HBase does it: why no family is sent so to a table that is there."""
    write_node(client, 100, {CHILD: node_ids(1)})
    client._send_schema(client._session.put, [ColumnFamilyConfig("3")])
    assert not client.read_node(np.uint64(100))


def test_a_client_that_opens_no_forks_refuses_a_fork_table(client):
    client.write([client.mutate_row(TableMeta.key, {TableMeta.Fork: "{}"})])
    with pytest.raises(exceptions.ForkTableError, match="is a fork"):
        client.read_table_meta()
