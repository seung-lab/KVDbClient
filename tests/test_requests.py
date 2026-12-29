# pylint: disable=missing-docstring, protected-access, redefined-outer-name
"""What a read of the Bigtable client asks its server for, and how it meets a failure:
through the compiled decoder, and through the library alone."""

import contextvars
import random
import threading
from itertools import chain
from itertools import count
from itertools import repeat

import grpc
import numpy as np
import pytest
from google.api_core.exceptions import DeadlineExceeded
from google.api_core.exceptions import InvalidArgument
from google.cloud.bigtable.data._metrics.data_model import ActiveOperationMetric
from google.cloud.bigtable.data._metrics.data_model import OperationType
from google.cloud.bigtable.data.exceptions import InvalidChunk
from google.cloud.bigtable.data.exceptions import RetryExceptionGroup
from google.cloud.bigtable.data.row_filters import CellsColumnLimitFilter

from kvdbclient import attributes
from kvdbclient.bigtable import client as bigtable_client
from kvdbclient.serializers import serialize_uint64_batch

from local_bigtable import PATIENCE_S
from local_bigtable import LocalBigtable
from local_bigtable import chunk
from local_bigtable import response

CHILD = attributes.Hierarchy.Child
PARENT = attributes.Hierarchy.Parent
rows = bigtable_client._rows


@pytest.fixture(scope="module")
def running():
    server = LocalBigtable()
    yield server
    server.stop()


@pytest.fixture(params=["lanes", "grpc"])
def server(running, request, monkeypatch):
    """The server, its clients asking it over lanes and over gRPC's own channel."""
    if request.param == "grpc":
        monkeypatch.setenv("KVDB_CONNECTION_PER_THREAD", "0")
    else:
        request.getfixturevalue("laned")
    return running


natively = pytest.mark.usefixtures("decoder")


def _keys(size: int) -> list[bytes]:
    return serialize_uint64_batch(np.arange(1, size + 1, dtype=np.uint64))


def _row(key: bytes) -> bytes:
    """A message holding `key`'s row, its one cell a parent of the key's own number."""
    value = PARENT.serialize(np.uint64(int(key)))
    return response(chunk(key, PARENT, value, 1_700_000_000_000_000, commit_row=True))


def _every_row(asked, _context):
    yield from map(_row, asked.keys)


def _intercept(client, server) -> None:
    """Send `client`'s calls through the library's interceptor, as every client's go but
    an emulator's; a read over a lane never does."""
    data_client = client._data_client
    if getattr(data_client, "laned", None) is not None:
        return
    channel = grpc.intercept_channel(
        grpc.insecure_channel(server.host), data_client._metrics_interceptor
    )
    data_client.transport.grpc_channel.swap_channel(channel).close()


def _parents(found) -> dict[bytes, list[int]]:
    """Each row's parents, by key, in the order the read gave the rows."""
    return {
        key: [int(cell.value) for cell in row.cut(None, None, None, False)[PARENT]]
        for key, row in found.items()
    }


@natively
def test_a_native_request_is_the_one_the_library_sends(server, monkeypatch):
    """Its bytes and every header, whatever the filter."""
    client, keys = server.client(monkeypatch), _keys(5)
    for row_filter in (None, CellsColumnLimitFilter(1)):
        server.begin(_every_row)
        client._read(row_keys=keys, row_filter=row_filter)
        client._read_by_library(keys, None, row_filter)
        native, library = server.asked
        assert native == library
        assert native.keys == keys


@natively
@pytest.mark.parametrize(
    "size, most, sent",
    [
        (1, 500, [1]),
        (30, 500, [30]),
        (31, 500, [16, 15]),
        (100, 500, [25] * 4),
        (241, 500, [31] * 7 + [24]),
        (249, 31, [31] * 8 + [1]),
        (100, 20, [20] * 5),
    ],
)
def test_a_keyed_read_goes_out_in_even_requests(server, monkeypatch, size, most, sent):
    assert (rows.LEAST_KEYS, rows.IN_FLIGHT) == (30, 8)
    client, keys = server.client(monkeypatch, max_row_key_count=most), _keys(size)
    server.begin(_every_row)
    found = client._read(row_keys=[*keys[::-2], *keys[-2::-2], *keys[:3]])
    assert sorted((len(asked.keys) for asked in server.asked), reverse=True) == sent
    assert sorted(key for asked in server.asked for key in asked.keys) == keys
    assert list(found) == keys


@pytest.mark.parametrize("way", ["library"], indirect=True)
@pytest.mark.parametrize("size, sent", [(20, [20]), (45, [20, 20, 5])])
def test_the_library_s_way_splits_a_read_only_above_the_most_keys(
    server, way, monkeypatch, size, sent
):
    del way
    client, keys = server.client(monkeypatch, max_row_key_count=20), _keys(size)
    server.begin(_every_row)
    found = client._read(row_keys=keys[::-1])
    assert sorted((len(asked.keys) for asked in server.asked), reverse=True) == sent
    assert list(found) == keys


def test_a_read_of_a_range_is_one_request(server, way, monkeypatch):
    del way
    client = server.client(monkeypatch, max_row_key_count=20)
    server.begin(lambda _asked, _context: map(_row, _keys(45)))
    span = bigtable_client._row_range(b"0", b"9", True)
    found = client._read(row_ranges=[span])
    assert list(found) == _keys(45)
    assert len(server.asked) == 1 and server.asked[0].keys == []


@natively
def test_one_thread_has_a_read_s_requests_open_together_up_to_the_cap(
    server, monkeypatch
):
    """The first `IN_FLIGHT` answer nothing until all of them have arrived."""
    client, keys = server.client(monkeypatch, max_row_key_count=10), _keys(200)
    together, arrived = threading.Barrier(rows.IN_FLIGHT, timeout=PATIENCE_S), count(1)

    def once_all_arrived(asked, context):
        if next(arrived) <= rows.IN_FLIGHT:
            together.wait()
        yield from _every_row(asked, context)

    server.begin(once_all_arrived)
    assert list(client._read(row_keys=keys)) == keys
    assert len(server.asked) == 20
    assert server.most_open == rows.IN_FLIGHT


@natively
def test_a_read_takes_its_oldest_request_first(server, monkeypatch):
    """The first of the `IN_FLIGHT` sent together is answered last, and none goes out after
    them before it is. So threads sharing a connection that opens few streams all go on:
    none waits on a stream that its own later requests hold."""
    client, keys = server.client(monkeypatch, max_row_key_count=10), _keys(200)
    answered, went_out = threading.Semaphore(0), threading.Event()

    def first_answered_last(asked, context):
        place = keys.index(asked.keys[0]) // 10
        if place >= rows.IN_FLIGHT:
            went_out.set()
        if place == 0:
            for _ in range(rows.IN_FLIGHT - 1):
                assert answered.acquire(timeout=PATIENCE_S)
            assert not went_out.wait(0.2)
        yield from _every_row(asked, context)
        answered.release()

    server.begin(first_answered_last)
    assert list(client._read(row_keys=keys)) == keys
    assert len(server.asked) == 20


def test_a_request_that_breaks_resumes_after_the_last_row_it_gave(
    server, way, monkeypatch
):
    """Several of a read's requests break on their first try, before any row, between
    rows, inside one and after the last; no row is lost or given twice."""
    del way
    client, keys = server.client(monkeypatch, max_row_key_count=25), _keys(200)
    tries: dict[bytes, int] = {}

    def breaking(asked, context):
        last = asked.keys[-1]
        tries[last] = tries.get(last, 0) + 1
        after = {25: 0, 75: 10, 125: 24, 150: 25}.get(int(last))
        if after is None or tries[last] > 1:
            yield from _every_row(asked, context)
            return
        yield from map(_row, asked.keys[:after])
        if after == 10:
            yield response(chunk(asked.keys[after], PARENT, b"", 1_700_000_000_000_000))
        context.abort(grpc.StatusCode.UNAVAILABLE, "broke")

    server.begin(breaking)
    found = client._read(row_keys=keys)
    assert _parents(found) == {key: [int(key)] for key in keys}
    assert sum(tries.values()) - len(tries) in (3, 4)
    resumed = [asked.keys for asked in server.asked if len(asked.keys) < 25]
    assert keys[60:75] in resumed and keys[124:125] in resumed


@pytest.mark.parametrize("size", [20, 100])
def test_a_request_failing_for_good_fails_the_read_with_its_own_error(
    server, way, monkeypatch, size
):
    """Alone or among others, the error is the failed request's as the library's retry
    raised it, the channel's error behind it, and no word of the read's other requests.
    """
    del way
    client, keys = server.client(monkeypatch, max_row_key_count=25), _keys(size)

    def failing(asked, context):
        if keys[size * 3 // 5] in asked.keys:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "no such thing")
        yield from _every_row(asked, context)

    server.begin(failing)
    with pytest.raises(InvalidArgument, match="no such thing") as raised:
        client._read(row_keys=keys)
    assert raised.value.__cause__ is None
    assert isinstance(raised.value.__context__, grpc.RpcError)


def test_a_read_out_of_time_raises_every_try_s_error_behind_one(
    server, way, monkeypatch
):
    """Each try breaks before a row; the read ends once the wait for the next would pass
    the table's own time for one."""
    del way
    client = server.client(monkeypatch)
    monkeypatch.setattr(client._table, "default_read_rows_operation_timeout", 5.0)
    waits = chain((0.0, 0.0, 0.0), repeat(6.0))
    monkeypatch.setattr(random, "uniform", lambda *_: next(waits))

    def breaking(_asked, context):
        context.abort(grpc.StatusCode.UNAVAILABLE, "broke")
        yield b""

    server.begin(breaking)
    with pytest.raises(DeadlineExceeded) as raised:
        client._read(row_keys=_keys(1))
    tries = raised.value.__cause__
    assert isinstance(tries, RetryExceptionGroup)
    assert len(tries.exceptions) == len(server.asked) > 1


class _Signs(grpc.AuthMetadataPlugin):
    """Proves who asks, but for the first `failing` times."""

    def __init__(self, failing: int) -> None:
        self.asked, self._failing = 0, failing

    def sign(self):
        self.asked += 1
        if self.asked <= self._failing:
            raise RuntimeError("no token now")
        return (("authorization", "Bearer me"),)

    def __call__(self, _context, callback):
        callback(self.sign(), None)


def test_a_read_nobody_can_prove_who_asks_is_tried_again(server, way, monkeypatch):
    """No token was to be had for a while: the server is asked once there is one."""
    client, keys, signs = server.client(monkeypatch), _keys(3), _Signs(2)
    data_client = client._data_client
    if getattr(data_client, "laned", None) is not None:
        data_client.laned._sign = signs.sign
    elif way == "library":
        pytest.skip("its calls stay on the channel its client was made with")
    else:
        channel = grpc.secure_channel(
            server.host,
            grpc.composite_channel_credentials(
                grpc.local_channel_credentials(), grpc.metadata_call_credentials(signs)
            ),
        )
        data_client.transport.grpc_channel.swap_channel(channel).close()
    server.begin(_every_row)
    assert list(client._read(row_keys=keys)) == keys
    assert (signs.asked, len(server.asked)) == (3, 1)


def test_a_stream_the_server_broke_is_read_again(server, way, monkeypatch):
    """It comes as an internal error, which no other of its kind is tried again for."""
    del way
    client, keys = server.client(monkeypatch), _keys(3)

    def broken_once(asked, context):
        if len(server.asked) == 1:
            context.abort(grpc.StatusCode.INTERNAL, "Received RST_STREAM, error 2")
        yield from _every_row(asked, context)

    server.begin(broken_once)
    assert list(client._read(row_keys=keys)) == keys
    assert len(server.asked) == 2


def _memory(array: np.ndarray) -> object:
    """The object whose memory `array` lies in: the end of its chain of bases."""
    held = array
    while getattr(held, "base", None) is not None:
        held = held.base
    return held


@natively
def test_only_rows_read_whole_share_their_request_s_memory(server, monkeypatch):
    """An array of any other read holds its own bytes alone, so a caller keeping one array
    keeps no other row's."""
    ids = np.arange(4, dtype=np.uint64)
    server.begin(
        lambda asked, _context: (
            response(
                chunk(key, CHILD, ids.tobytes(), 1_700_000_000_000, commit_row=True)
            )
            for key in asked.keys
        )
    )
    client, nodes = server.client(monkeypatch), np.arange(1, 6, dtype=np.uint64)
    read = client.read_nodes(node_ids=nodes, properties=CHILD)
    apart = [cell.value for (cell,) in read.values()]
    assert [len(_memory(array)) for array in apart] == [ids.nbytes] * 5
    whole = client.read_nodes(node_ids=nodes, whole=True)
    cuts = [row.cut({CHILD}, None, None, False) for row in whole.values()]
    shared = [cell.value for cut in cuts for cell in cut[CHILD]]
    assert len({id(_memory(array)) for array in shared}) == 1
    assert [array.tolist() for array in shared + apart] == [ids.tolist()] * 10


@natively
@pytest.mark.parametrize("beside", [False, True])
def test_a_read_that_fails_ends_its_other_requests(server, monkeypatch, beside):
    """The first request fails while the rest wait: each of them is cancelled, `beside` an
    operation of the library left unfinished in the read's context too, for which its
    interceptor hands out calls that cannot be."""
    client, keys = server.client(monkeypatch, max_row_key_count=25), _keys(200)
    _intercept(client, server)
    arrived = threading.Barrier(rows.IN_FLIGHT, timeout=PATIENCE_S)
    ended = threading.Semaphore(0)

    def first_fails(asked, context):
        first = keys[0] in asked.keys
        over = threading.Event()
        context.add_callback(over.set)
        arrived.wait()
        if first:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "the first failed")
        if over.wait(PATIENCE_S):
            ended.release()
        yield from ()

    server.begin(first_fails)
    around = contextvars.copy_context()
    if beside:
        around.run(ActiveOperationMetric, OperationType.READ_ROWS)
    with pytest.raises(InvalidArgument, match="the first failed"):
        around.run(client._read, row_keys=keys)
    for _ in range(rows.IN_FLIGHT - 1):
        assert ended.acquire(timeout=PATIENCE_S)


@natively
def test_a_message_the_decoder_refuses_ends_the_read_and_its_request(
    server, monkeypatch
):
    client, keys = server.client(monkeypatch), _keys(2)
    over = threading.Event()

    def damaged(_asked, context):
        context.add_callback(over.set)
        yield _row(keys[0])
        yield _row(keys[1])[:-3]
        over.wait(PATIENCE_S)

    server.begin(damaged)
    monkeypatch.setattr(rows, "PART", 0)
    with pytest.raises(InvalidChunk, match="truncated"):
        client._read(row_keys=keys)
    assert over.wait(PATIENCE_S)


def test_a_read_on_a_closed_channel_raises_what_the_library_raises(
    server, monkeypatch, way
):
    """Its channel intercepted, so that gRPC's own error comes where the first response
    would."""
    del way
    client = server.client(monkeypatch)
    _intercept(client, server)
    client.close()
    with pytest.raises(ValueError, match="Channel closed"):
        client._read(row_keys=_keys(1))


@natively
def test_a_read_failing_on_the_library_s_class_in_its_retry_turns_the_decoder_off(
    server, monkeypatch, caplog
):
    """A library whose retry helper is renamed: the native retry meets an AttributeError,
    and that read, and each after it, goes by the library."""
    client, keys = server.client(monkeypatch), _keys(3)
    tries = count(1)

    def broken_once(asked, context):
        yield from _every_row(asked, context)
        if next(tries) == 2:
            context.abort(grpc.StatusCode.UNAVAILABLE, "a transient error")

    server.begin(broken_once)
    assert list(client._read(row_keys=keys)) == keys
    assert bigtable_client._rows is rows
    monkeypatch.delattr(rows._ReadRowsOperation, "_revise_request_rowset")
    for _ in range(2):
        assert _parents(client._read(row_keys=keys)) == {
            key: [int(key)] for key in keys
        }
    # The read that kept it on, the one that broke, then the library's two.
    assert len(server.asked) == 4
    assert bigtable_client._rows is None
    logged = [r for r in caplog.records if r.name == bigtable_client.__name__]
    assert len(logged) == 1 and isinstance(logged[0].exc_info[1], AttributeError)
