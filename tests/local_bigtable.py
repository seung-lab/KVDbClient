# pylint: disable=missing-docstring, protected-access
"""A Bigtable of one method, `ReadRows`, served in this process, whose answers a test writes
message by message: what the emulator cannot be made to send, or to be asked."""

import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Callable
from typing import Iterable
from typing import NamedTuple

import grpc
from google.auth.credentials import AnonymousCredentials
from google.cloud.bigtable_v2.types import ReadRowsRequest
from google.cloud.bigtable_v2.types import ReadRowsResponse

from kvdbclient.bigtable import BigTableConfig
from kvdbclient.bigtable import client as bigtable_client

_CHUNK = ReadRowsResponse.CellChunk.pb()
_RESPONSE = ReadRowsResponse.pb()
#: Longer than any answer here takes; a test waiting on it has failed.
PATIENCE_S = 10


def chunk(
    key=b"",
    column=None,
    value=b"",
    ts=0,
    family=None,
    qualifier=None,
    value_size=0,
    reset_row=False,
    commit_row=False,
    labels=(),
):
    """A CellChunk; `column` gives its family and qualifier unless they are given."""
    if column is not None:
        family = column.family_id if family is None else family
        qualifier = column.key if qualifier is None else qualifier
    out = _CHUNK(
        row_key=key,
        value=value,
        timestamp_micros=ts,
        value_size=value_size,
        reset_row=reset_row,
        commit_row=commit_row,
        labels=list(labels),
    )
    if family is not None:
        out.family_name.SetInParent()
        out.family_name.value = family
    if qualifier is not None:
        out.qualifier.SetInParent()
        out.qualifier.value = qualifier
    return out


def response(*chunks, scanned=b"") -> bytes:
    """One `ReadRowsResponse` as a server sends it."""
    return _RESPONSE(
        chunks=list(chunks), last_scanned_row_key=scanned
    ).SerializeToString()


class Asked(NamedTuple):
    """One request as the server met it: its bytes and its headers."""

    data: bytes
    headers: tuple[tuple[str, str | bytes], ...]

    @property
    def keys(self) -> list[bytes]:
        return list(ReadRowsRequest.deserialize(self.data).rows.row_keys)


#: Answers one request: its messages, one at a time; a status ends it when it aborts.
Answer = Callable[[Asked, grpc.ServicerContext], Iterable[bytes]]


class LocalBigtable:
    """The server, and what it was asked: `answer` gives each request's messages."""

    def __init__(self) -> None:
        self.answer: Answer = lambda asked, context: ()
        self.asked: list[Asked] = []
        self.most_open = 0
        self._open = 0
        self._lock = threading.Lock()
        self._server = grpc.server(ThreadPoolExecutor(max_workers=64))
        handler = grpc.unary_stream_rpc_method_handler(self._read_rows)
        self._server.add_generic_rpc_handlers(
            (
                grpc.method_handlers_generic_handler(
                    "google.bigtable.v2.Bigtable", {"ReadRows": handler}
                ),
            )
        )
        self.host = f"localhost:{self._server.add_insecure_port('localhost:0')}"
        self._server.start()

    def _read_rows(self, data: bytes, context: grpc.ServicerContext):
        asked = Asked(data, tuple(sorted(context.invocation_metadata())))
        with self._lock:
            self.asked.append(asked)
            self._open += 1
            self.most_open = max(self.most_open, self._open)
        try:
            yield from self.answer(asked, context)
        finally:
            with self._lock:
                self._open -= 1

    def begin(self, answer: Answer) -> None:
        """Answer by `answer` from here on, with nothing asked yet."""
        self.answer, self.asked, self.most_open = answer, [], 0

    def stop(self) -> None:
        self._server.stop(grace=None)

    def client(self, monkeypatch, max_row_key_count=500) -> bigtable_client.Client:
        """A client of this server."""
        monkeypatch.setenv("BIGTABLE_EMULATOR_HOST", self.host)
        config = BigTableConfig(
            PROJECT="p",
            INSTANCE="i",
            CREDENTIALS=AnonymousCredentials(),
            MAX_ROW_KEY_COUNT=max_row_key_count,
        )
        return bigtable_client.Client("t", config=config)
