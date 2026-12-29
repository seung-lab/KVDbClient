"""
Reads sent by the calling thread, several requests at once, whose replies the compiled
decoder parses, off the GIL, into rows that build a cell only when one is asked.

A read is tried again by the rules of Google's Bigtable library, through helpers of
its own. Importing this module raises ImportError when the decoder is not built, or the
library lacks one of them; the client then reads through the library alone.
"""

import contextvars
import functools
import os
import struct
import typing

import google.cloud.bigtable
import grpc
import zstandard as zstd
from google.api_core import exceptions
from google.api_core import gapic_v1
from google.api_core import retry
from google.cloud.bigtable.data import BigtableDataClient
from google.cloud.bigtable.data import ReadRowsQuery
from google.cloud.bigtable.data._helpers import TABLE_DEFAULT
from google.cloud.bigtable.data._helpers import _attempt_timeout_generator
from google.cloud.bigtable.data._helpers import _get_retryable_errors
from google.cloud.bigtable.data._helpers import _get_timeouts
from google.cloud.bigtable.data._helpers import _retry_exception_factory
from google.cloud.bigtable.data._helpers import _rst_stream_aware_predicate
from google.cloud.bigtable.data._sync_autogen._read_rows import _ReadRowsOperation
from google.cloud.bigtable.data.exceptions import InvalidChunk
from google.cloud.bigtable.data.exceptions import _RowSetComplete
from google.cloud.bigtable_v2.types import ReadRowsRequest
from google.cloud.bigtable_v2.types import RowSet

from .. import overlap
from .. import attributes
from ..base import key_batches
from ..rows import Cell
from ..utils import from_micros
from . import channel
from .rowdecode import _rowdecode

if _rowdecode is None:
    raise ImportError("the decoder is not built")
if not hasattr(_ReadRowsOperation, "_revise_request_rowset"):
    raise ImportError("the library no longer trims a request it sends again")
if not hasattr(zstd, "BufferWithSegmentsCollection"):
    raise ImportError("this zstandard backend decompresses no batch of frames")

_METHOD = "/google.bigtable.v2.Bigtable/ReadRows"
#: Storage serves one request's rows one after another, so a keyed read goes out as
#: requests of `LEAST_KEYS` keys or more, up to `IN_FLIGHT` of them at once.
LEAST_KEYS = 30
IN_FLIGHT = 8

# zstandard 0.25.0's multi_decompress_to_buffer frees its output twice when the frames
# it has read are all empty as it ends or needs more room: one that is not comes first.
_PAD = zstd.ZstdCompressor().compress(b"\0")
_PAD_FRAMES = zstd.BufferWithSegments(_PAD, struct.pack("=QQ", 0, len(_PAD)))

#: Over a lane, an answer's rows are taken in once so many bytes of them are there.
PART = 2**20

#: The library's own files, where an error from one of its helpers is raised.
_LIBRARY = os.path.dirname(google.cloud.bigtable.__file__) + os.sep

_REQUEST, _ROW_SET = ReadRowsRequest.pb(), RowSet.pb()

Rows = typing.Iterable[tuple[bytes, _rowdecode.Row]]


class _Column(typing.NamedTuple):
    """How the compiled decoder reads a column's values, in the order it takes them."""

    attribute: attributes._Attribute
    read: typing.Callable[[bytes], typing.Any]
    frame: bytes | None
    over: typing.Callable | None
    stride: int
    single: bool

    @classmethod
    @functools.cache
    def of(cls, family: str, qualifier: bytes) -> "_Column":
        """The column's arrays laid over the memory of every row read with it."""
        attribute = attributes.from_key(family, qualifier)
        read, frame, layout = attribute.serializer.reader()
        return cls(attribute, read, frame, *(layout or (None, 0, False)))

    @classmethod
    @functools.cache
    def apart(cls, family: str, qualifier: bytes) -> "_Column":
        """The column's every value in memory of its own, so one kept holds no other."""
        return cls.of(family, qualifier)._replace(over=None)


def _contents(values: bytes, segments: bytes) -> typing.Sequence:
    """Each zstd frame's content, a frame an (offset, length) in `segments` of `values`:
    all in one call, or one by one as `deserialize` does when one cannot be read so."""
    frames = zstd.BufferWithSegmentsCollection(
        _PAD_FRAMES, zstd.BufferWithSegments(values, segments)
    )
    try:
        contents = zstd.ZstdDecompressor().multi_decompress_to_buffer(frames)
    except (zstd.ZstdError, ValueError):
        return [
            zstd.ZstdDecompressor().decompressobj().decompress(values[at : at + size])
            for at, size in struct.iter_unpack("=QQ", segments)
        ]
    return list(contents)[1:]


def _as_the_library(error: Exception) -> Exception:
    """The error the library's own read raises for `error`, met while a call is read."""
    if not isinstance(error, grpc.RpcError):
        return error
    raised = exceptions.from_grpc_error(error)
    # As `raise raised from error` leaves it: the library's retry clears the cause alone.
    raised.__cause__ = raised.__context__ = error
    return raised


class _Tries(typing.NamedTuple):
    """How long a read may take, how long each attempt of it, in seconds, and which of
    its errors are tried again."""

    timeout: float
    attempt_timeout: float
    retried: typing.Callable[[Exception], bool]

    @classmethod
    def of(cls, table) -> "_Tries":
        """Those `Table.read_rows_stream` gives a read of `table` by default."""
        default = TABLE_DEFAULT.READ_ROWS
        retried = _rst_stream_aware_predicate(*_get_retryable_errors(default, table))
        return cls(*_get_timeouts(default, default, table), retried)


class _How(typing.NamedTuple):
    """What the requests of one read share: how each is sent, and its rows are read."""

    client: BigtableDataClient
    metadata: channel.Metadata
    tries: _Tries
    column_of: typing.Callable
    versions: int

    def send(self, body: bytes, timeout: float) -> grpc.Call:
        """The call of the request `body`, sent as the library sends it with its responses
        left as bytes. The library's own call would wait here for the first of them."""
        how = {"timeout": timeout, "metadata": self.metadata}
        laned = getattr(self.client, "laned", None)
        if laned is not None:
            return laned.stream(_METHOD, body, **how, least=PART)
        send = self.client.transport.grpc_channel.unary_stream(
            _METHOD, request_serializer=None, response_deserializer=None
        )
        # In an empty context: with one of the library's operations unfinished in this one,
        # its interceptor would give back a generator, which nothing can cancel.
        return contextvars.Context().run(send, body, **how)

    def rows(self, carry: _rowdecode.Carry) -> Rows:
        """The rows `carry` holds, each by its key."""
        how = (self.column_of, _contents, Cell, from_micros, self.versions)
        return zip(*carry.take(*how))


class NativeRows:
    """
    One request, `body`, tried again as the library tries its own read, whose attempts take
    each response as bytes for the compiled decoder and yield their rows together. Its first
    attempt can be sent ahead, by `send`. The request holds no row limit.
    """

    __slots__ = ("_body", "_how", "_attempt_timeouts", "_last", "_call", "_ahead")

    def __init__(self, body: bytes, how: _How) -> None:
        self._body, self._how = body, how
        self._attempt_timeouts = _attempt_timeout_generator(
            how.tries.attempt_timeout, how.tries.timeout
        )
        #: The last row's key given, or passed over by the server.
        self._last: bytes | None = None
        #: The latest attempt's call, and whether no attempt has taken it yet.
        self._call: grpc.Call | None = None
        self._ahead = False

    def send(self) -> None:
        """Send the first attempt's request now; the read takes its responses later."""
        self._call, self._ahead = self._sent(), True

    def cancel(self) -> None:
        """End the latest request, a no-op once its responses were all taken."""
        if self._call is not None:
            self._call.cancel()

    def batches(self) -> typing.Iterable[Rows]:
        """Each attempt's rows, the waits between attempts and the error of a read that
        fails for good those of the library's own read."""
        return retry.retry_target_stream(
            self._attempt,
            self._how.tries.retried,
            retry.exponential_sleep_generator(0.01, 60, multiplier=2),
            self._how.tries.timeout,
            exception_factory=_retry_exception_factory,
        )

    def _attempt(self) -> typing.Iterator[Rows]:
        """The rows of the request from after the last given on, sent now if not ahead."""
        if self._ahead:
            self._ahead = False
            return self._rows()
        if self._last is not None:
            request = ReadRowsRequest.deserialize(self._body)
            try:
                request.rows = _ReadRowsOperation._revise_request_rowset(
                    row_set=request.rows, last_seen_row_key=self._last
                )
            except _RowSetComplete:
                return iter(())
            self._body = ReadRowsRequest.serialize(request)
        self._call = self._sent()
        return self._rows()

    def _sent(self) -> grpc.Call:
        return self._how.send(self._body, next(self._attempt_timeouts))

    def _rows(self) -> typing.Iterator[Rows]:
        """
        The attempt's rows, in one batch once it ends. A failure is raised after the rows
        committed before it, the last key kept, so a retry resumes after the last of them.
        """
        carry = _rowdecode.Carry(self._last)
        failed = None
        try:
            for response in self._call:
                try:
                    carry.feed(response)
                except ValueError as error:
                    raise InvalidChunk(str(error)) from error
            if carry.open:
                raise InvalidChunk("premature end of stream")
        except Exception as error:  # pylint: disable=broad-except
            failed = _as_the_library(error)
        rows = self._how.rows(carry)
        self._last = carry.last
        yield rows
        if failed is not None:
            raise failed


class _Itself:
    """A filter, told from another by which it is and not by what it holds."""

    __slots__ = ("filter",)

    def __init__(self, row_filter) -> None:
        self.filter = row_filter

    def __eq__(self, other) -> bool:
        return self.filter is other.filter

    def __hash__(self) -> int:
        return id(self.filter)


@functools.lru_cache(maxsize=1024)
def _alike(table_name: str, app_profile_id: str, asked: _Itself) -> tuple[bytes, bytes]:
    """What every request of a table with a filter holds before its keys, and after."""
    kept = None if asked.filter is None else asked.filter._to_pb()
    kept = kept if kept is None else type(kept).pb(kept)
    ending = _REQUEST(app_profile_id=app_profile_id, filter=kept)
    return (
        _REQUEST(table_name=table_name).SerializeToString(),
        ending.SerializeToString(),
    )


@functools.lru_cache(maxsize=1024)
def _metadata(info, table_name: str, app_profile_id: str) -> channel.Metadata:
    """What the library tells of itself, `info`, and of whom a request is for."""
    route = {"table_name": table_name, "app_profile_id": app_profile_id}
    return (
        gapic_v1.routing_header.to_grpc_metadata(route),
        info.to_grpc_metadata(),
    )


def _requests(table, keys, ranges, row_filter, most: int) -> list[bytes]:
    """
    The requests one read goes out as: its `ranges` in one, or its keys, each once and
    ascending, cut evenly into at most `IN_FLIGHT` requests of `LEAST_KEYS` keys or more,
    or into more, each of `most` keys, where that would pass `most`.
    """
    if ranges:
        asked = ReadRowsQuery(row_ranges=ranges, row_filter=row_filter)
        return [ReadRowsRequest.serialize(asked._to_pb(table))]
    keys = sorted(set(keys))
    count = min(IN_FLIGHT, -(-len(keys) // LEAST_KEYS))
    size = min(-(-len(keys) // count), most)
    before, after = _alike(table.table_name, table.app_profile_id, _Itself(row_filter))
    return [
        before + _REQUEST(rows=_ROW_SET(row_keys=run)).SerializeToString() + after
        for run in key_batches(keys, size)
    ]


def read(
    table, keys, ranges, row_filter, most: int, whole: bool, versions: int | None
) -> dict[bytes, _rowdecode.Row]:
    """
    The rows of `keys`, or of `ranges`, by key, ascending, under the timeouts and the
    retryable errors `Table.read_rows_stream` gives a read by default. The calling thread
    sends up to `IN_FLIGHT` requests, gives what `overlap` runs beside it a turn, and takes
    their rows in order, sending the next as one ends; a request may carry `most` keys.
    The arrays of `whole` rows, kept to be cut again and dropped together, share one buffer
    a request; any other row's own their memory.
    `versions` is how many of each column's newest cells `row_filter` keeps, None for
    every one, so a row's cut tells when it lacks one it needs.
    """
    named = (table.table_name, table.app_profile_id or "")
    how = _How(
        table.client,
        _metadata(table.client.client_info, *named),
        _Tries.of(table),
        column_of=_Column.of if whole else _Column.apart,
        versions=versions or 0,
    )
    requests = [
        NativeRows(body, how)
        for body in _requests(table, keys, ranges, row_filter, most)
    ]
    found: dict[bytes, _rowdecode.Row] = {}
    try:
        for request in requests[:IN_FLIGHT]:
            request.send()
        overlap.sent()
        for at, request in enumerate(requests, start=IN_FLIGHT):
            for rows in request.batches():
                found.update(rows)
            if at < len(requests):
                requests[at].send()
    finally:
        for request in requests:
            request.cancel()
    return found


def broke(error: BaseException) -> bool:
    """
    Whether `error`, one caught, came from the library's helpers as this module uses
    them: raised here or in the library, not in a column's reader.
    """
    frame = error.__traceback__
    while frame.tb_next is not None:
        frame = frame.tb_next
    where = frame.tb_frame.f_code.co_filename
    return where == __file__ or where.startswith(_LIBRARY)
