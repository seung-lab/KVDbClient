# pylint: disable=missing-docstring
import numpy as np
import pytest
from urllib3.connection import HTTPConnection

pytestmark = pytest.mark.parametrize("backend", ["hbase"], indirect=True)


def test_renewing_an_unheld_root_lock_fails(client):
    assert client.renew_lock(np.uint64(100), np.uint64(1)) is False


def test_requests_one_after_another_share_a_connection(client, monkeypatch):
    """The stand-in server leaves a connection open: with one for each request, a loaded
    machine lets more of them wait than its queue holds, and resets those."""
    made, connect = [], HTTPConnection.connect
    monkeypatch.setattr(
        HTTPConnection, "connect", lambda one: made.append(one) or connect(one)
    )
    assert [int(client.create_operation_id()) for _ in range(3)] == [1, 2, 3]
    assert made == []
