"""
Google's Bigtable library over `lanes`: a gRPC channel each of whose calls goes over the
connection of the thread that makes it, and the data client that asks through one.

Only the channel is another: what a request holds, which errors are tried again and what
is raised at last are the library's own.
"""

import base64
import logging
import math
import time
import typing
import urllib.parse

import google.auth.credentials
import grpc
from google.auth.transport import requests as auth_requests
from google.auth.transport.grpc import AuthMetadataPlugin
from google.cloud.bigtable.data import BigtableDataClient
from google.cloud.bigtable_v2.services.bigtable.transports import BigtableGrpcTransport
from google.cloud.bigtable_v2.types import MutateRowsResponse

from .. import lanes
from .. import overlap
from ..lanes import _http2

_LOG = logging.getLogger(__name__)
#: More bytes than any answer has: a wait for so many is one for the call's end.
ALL = 2**62
_CODES = {code.value[0]: code for code in grpc.StatusCode}
#: The code of an answer that names none, by its HTTP status, and of a call that the host
#: reset, by its HTTP/2 error, as gRPC gives them.
_BY_HTTP = {
    400: grpc.StatusCode.INTERNAL,
    401: grpc.StatusCode.UNAUTHENTICATED,
    403: grpc.StatusCode.PERMISSION_DENIED,
    404: grpc.StatusCode.UNIMPLEMENTED,
    429: grpc.StatusCode.UNAVAILABLE,
    502: grpc.StatusCode.UNAVAILABLE,
    503: grpc.StatusCode.UNAVAILABLE,
    504: grpc.StatusCode.UNAVAILABLE,
}
_BY_RESET = {
    7: grpc.StatusCode.UNAVAILABLE,
    8: grpc.StatusCode.CANCELLED,
    11: grpc.StatusCode.RESOURCE_EXHAUSTED,
    12: grpc.StatusCode.PERMISSION_DENIED,
}

Metadata = typing.Sequence[tuple[str, str | bytes]]


def _sent(name: str, value: str | bytes) -> tuple[str, str | bytes]:
    """A piece of metadata as it goes out: a binary one in base64."""
    if name.endswith("-bin"):
        value = value if isinstance(value, bytes) else value.encode()
        value = base64.b64encode(value).rstrip(b"=")
    return name.lower(), value


def _told(call: "_http2.Call") -> Metadata:
    """The headers and trailers of a call's answer, as gRPC gives them."""
    told = []
    for name, value in call.headers:
        name = name.decode()
        if name.endswith("-bin"):
            told.append((name, base64.b64decode(value + b"=" * (-len(value) % 4))))
        elif not name.startswith(":"):
            told.append((name, value.decode("utf-8", "replace")))
    return tuple(told)


def _ended(call: "_http2.Call") -> tuple[grpc.StatusCode, str]:
    """The code and the words by which gRPC tells how `call` ended."""
    if call.end == _http2.LATE:
        return grpc.StatusCode.DEADLINE_EXCEEDED, "Deadline Exceeded"
    if call.end == _http2.CANCELLED:
        return grpc.StatusCode.CANCELLED, "Locally cancelled by application!"
    if call.end == _http2.UNREACHED:
        return grpc.StatusCode.UNAVAILABLE, f"failed to connect: {call.why}"
    if call.end == _http2.LOST:
        return grpc.StatusCode.UNAVAILABLE, f"connection lost: {call.why}"
    if call.end == _http2.RESET:
        code = _BY_RESET.get(call.error, grpc.StatusCode.INTERNAL)
        return code, f"Received RST_STREAM with error code {call.error}"
    if call.status == 0:
        return grpc.StatusCode.OK, ""
    if call.status > 0:
        said = dict(call.headers).get(b"grpc-message", b"")
        code = _CODES.get(call.status, grpc.StatusCode.UNKNOWN)
        return code, urllib.parse.unquote_to_bytes(said).decode("utf-8", "replace")
    if call.http != 200:
        code = _BY_HTTP.get(call.http, grpc.StatusCode.UNKNOWN)
        return code, f"Received http2 header with status: {call.http}"
    return grpc.StatusCode.UNKNOWN, "No status received"


class _Ended(grpc.Call, grpc.Future):
    """A call that has ended, `call`, as gRPC tells of one, with what it gave."""

    def __init__(
        self,
        code: grpc.StatusCode,
        details: str,
        call: "_http2.Call | None" = None,
        given=None,
    ) -> None:
        super().__init__()
        self._code, self._details = code, details
        self._call, self._given = call, given

    def code(self) -> grpc.StatusCode:
        return self._code

    def details(self) -> str:
        return self._details

    def initial_metadata(self) -> Metadata:
        """None apart: `trailing_metadata` gives all of the answer's."""
        return ()

    def trailing_metadata(self) -> Metadata:
        return () if self._call is None else _told(self._call)

    def is_active(self) -> bool:
        return False

    def time_remaining(self) -> None:
        return None

    def add_callback(self, callback) -> bool:
        return False

    def cancel(self) -> bool:
        return False

    def cancelled(self) -> bool:
        return self._code is grpc.StatusCode.CANCELLED

    def running(self) -> bool:
        return False

    def done(self) -> bool:
        return True

    def result(self, timeout=None):
        return self._given

    def exception(self, timeout=None) -> Exception | None:
        return None

    def traceback(self, timeout=None):
        return None

    def add_done_callback(self, fn) -> None:
        fn(self)


class CallError(_Ended, grpc.RpcError):
    """What a call that failed raises, with gRPC's code and words. It is also the answer
    of one that failed before it was sent, raised by who asks for the first message."""

    def __str__(self) -> str:
        return f"{self._code}: {self._details}"

    def __iter__(self) -> "CallError":
        return self

    def __next__(self) -> typing.NoReturn:
        raise self

    def result(self, timeout=None):
        raise self

    def exception(self, timeout=None) -> Exception:
        return self

    def traceback(self, timeout=None):
        return self.__traceback__


def failure(call: "_http2.Call") -> CallError | None:
    """What `call`, which has ended, failed with; None where its host says it did not."""
    code, details = _ended(call)
    return None if code is grpc.StatusCode.OK else CallError(code, details, call)


def broken(details: str, call: "_http2.Call") -> CallError:
    """What a call whose answer is not what it has to be fails with."""
    return CallError(grpc.StatusCode.INTERNAL, details, call)


def messages(call: "_http2.Call") -> list[bytes]:
    """The messages of `call` that are there and were not given yet."""
    try:
        return call.take()
    except ValueError as error:
        raise broken(str(error), call) from error


class _Stream(grpc.Call):
    """A call whose answer is messages, each given once it is there and with it `least`
    bytes, or the answer's end."""

    def __init__(
        self, lane: "_http2.Lane", call: "_http2.Call", read, until: float, least: int
    ) -> None:
        self._lane, self._call, self._read = lane, call, read
        self._until, self._least = until, least
        self._there: typing.Iterator[bytes] = iter(())

    def __iter__(self) -> "_Stream":
        return self

    def __next__(self):
        message = next(self._there, None)
        if message is None:
            self._lane.wait(self._call, self._least)
            self._there = iter(messages(self._call))
            message = next(self._there, None)
        if message is None:
            failed = failure(self._call)
            if failed is None and self._call.left:
                failed = broken("Truncated message", self._call)
            if failed is not None:
                raise failed
            raise StopIteration
        return message if self._read is None else self._read(message)

    def __del__(self) -> None:
        self._call.cancel()

    def cancel(self) -> bool:
        active = self.is_active()
        self._call.cancel()
        return active

    def is_active(self) -> bool:
        return self._call.end == _http2.FLYING

    def time_remaining(self) -> float | None:
        if math.isinf(self._until):
            return None
        return max(self._until - time.monotonic(), 0.0)

    def add_callback(self, callback) -> bool:
        if self.is_active():
            raise NotImplementedError("a call over a lane runs only while waited for")
        return False

    def _end(self) -> tuple[grpc.StatusCode, str]:
        self._lane.wait(self._call, ALL)
        return _ended(self._call)

    def code(self) -> grpc.StatusCode:
        return self._end()[0]

    def details(self) -> str:
        return self._end()[1]

    def initial_metadata(self) -> Metadata:
        """None apart: `trailing_metadata` gives all of the answer's."""
        return ()

    def trailing_metadata(self) -> Metadata:
        self._end()
        return _told(self._call)


def _bulk_answer(body: bytes) -> MutateRowsResponse:
    """An answer to a bulk write as the library has it, its entries the plain messages
    beneath: the library looks at every part of each, and takes six times as long through
    the wrapper it puts around one."""
    answer = MutateRowsResponse.deserialize(body)
    try:
        # Found there before the message is asked for its field.
        vars(answer)["entries"] = MutateRowsResponse.pb(answer).entries
    except (AttributeError, TypeError):
        pass  # a message that keeps its fields another way is taken as it is
    return answer


#: What reads an answer in place of the library's reader of it.
_READERS = {MutateRowsResponse.deserialize: _bulk_answer}


class _Method:
    """Calls of one method over a channel."""

    def __init__(self, channel: "Channel", name: str, write, read) -> None:
        self._channel, self._name = channel, name
        self._write, self._read = write, read


class _Unary(_Method, grpc.UnaryUnaryMultiCallable):
    """Those whose answer is one message."""

    def __call__(
        self,
        request,
        timeout=None,
        metadata=None,
        credentials=None,
        wait_for_ready=None,
        compression=None,
    ):
        return self.with_call(request, timeout, metadata)[0]

    def with_call(
        self,
        request,
        timeout=None,
        metadata=None,
        credentials=None,
        wait_for_ready=None,
        compression=None,
    ):
        lane = lanes.mine()
        body = request if self._write is None else self._write(request)
        call = self._channel.begin(lane, self._name, body, timeout, metadata)
        try:
            lane.push()
            overlap.sent()
            lane.wait(call, ALL)
        finally:
            call.cancel()
        failed = failure(call)
        if failed is not None:
            raise failed
        given = messages(call)
        if len(given) != 1 or call.left:
            raise broken(f"{len(given)} messages for one", call)
        try:
            answer = given[0] if self._read is None else self._read(given[0])
        except Exception as error:
            raise broken("Exception deserializing response!", call) from error
        return answer, _Ended(grpc.StatusCode.OK, "", call, answer)

    def future(self, *args, **kwargs):
        raise NotImplementedError("a call over a lane runs only while waited for")


class _Unserved(grpc.StreamUnaryMultiCallable, grpc.StreamStreamMultiCallable):
    """Those that take several requests, which no lane sends. The library makes what calls
    each method of Bigtable as it is made itself, so only a call is refused."""

    def __call__(self, *args, **kwargs):
        raise NotImplementedError("a call over a lane sends one request")

    with_call = future = __call__


class _Streaming(_Method, grpc.UnaryStreamMultiCallable):
    """Those whose answer is messages."""

    def __call__(
        self,
        request,
        timeout=None,
        metadata=None,
        credentials=None,
        wait_for_ready=None,
        compression=None,
    ):
        body = request if self._write is None else self._write(request)
        stream = self._channel.stream(self._name, body, timeout, metadata, self._read)
        overlap.sent()
        return stream


class Channel(grpc.Channel):
    """A channel to `origin` over the lanes of the threads that call; `sign` gives the
    headers that prove who asks."""

    def __init__(self, origin: str, sign: typing.Callable[[], Metadata]) -> None:
        self._origin, self._sign = origin, sign
        self._alike = (
            ("content-type", "application/grpc"),
            ("te", "trailers"),
            ("user-agent", f"grpc-python/{grpc.__version__}"),
        )
        self._closed = False

    def _signs(self) -> Metadata:
        """What `sign` gives, asked for each call, as gRPC does: whether a token is still
        good is its maker's to say."""
        try:
            return self._sign()
        except Exception as error:
            why = f"Getting metadata from plugin failed with error: {error}"
            raise CallError(grpc.StatusCode.UNAVAILABLE, why) from error

    def begin(
        self, lane: "_http2.Lane", method: str, body: bytes, timeout, metadata
    ) -> "_http2.Call":
        """A call held ready on `lane`: it goes out when the lane is next pushed."""
        if self._closed:
            raise ValueError("Cannot invoke RPC: Channel closed!")
        given = [_sent(*one) for one in metadata or ()]
        headers = (*self._alike, *given, *self._signs())
        seconds = math.inf if timeout is None else timeout
        return lane.start(self._origin, method, headers, body, seconds, False)

    def stream(
        self, method: str, body: bytes, timeout, metadata, read=None, least: int = 0
    ) -> "_Stream | CallError":
        """A call sent, its answer's messages given as `_Stream` tells, each as `read`
        gives it, or as bytes. One that fails here tells so where its answer is read, as
        gRPC's do."""
        lane = lanes.mine()
        try:
            call = self.begin(lane, method, body, timeout, metadata)
        except CallError as failed:
            return failed
        until = math.inf if timeout is None else time.monotonic() + timeout
        stream = _Stream(lane, call, read, until, least)
        lane.push()
        return stream

    def unary_unary(
        self,
        method,
        request_serializer=None,
        response_deserializer=None,
        _registered_method=False,
    ):
        return _Unary(self, method, request_serializer, response_deserializer)

    def unary_stream(
        self,
        method,
        request_serializer=None,
        response_deserializer=None,
        _registered_method=False,
    ):
        read = _READERS.get(response_deserializer, response_deserializer)
        return _Streaming(self, method, request_serializer, read)

    def stream_unary(self, *args, **kwargs):
        return _Unserved()

    def stream_stream(self, *args, **kwargs):
        return _Unserved()

    def subscribe(self, callback, try_to_connect=False) -> None:
        """Nothing is told: a connection is made when a call needs one."""

    def unsubscribe(self, callback) -> None:
        """As `subscribe`."""

    def close(self) -> None:
        """No call is made any more; the connections are the threads'."""
        self._closed = True

    def __enter__(self) -> "Channel":
        return self

    def __exit__(self, *raised) -> bool:
        self.close()
        return False


class _Asked(typing.NamedTuple):
    """What gRPC tells who signs its calls."""

    service_url: str
    method_name: str = ""


def _signer(host: str, credentials, scopes) -> typing.Callable[[], Metadata]:
    """What signs a call as the library's own channel to `host` does."""
    transport = BigtableGrpcTransport
    plugin = AuthMetadataPlugin(
        google.auth.credentials.with_scopes_if_required(
            credentials, scopes=scopes, default_scopes=transport.AUTH_SCOPES
        ),
        auth_requests.Request(),
        default_host=transport.DEFAULT_HOST,
    )
    asked = _Asked(f"https://{host}/google.bigtable.v2.Bigtable")

    def sign() -> Metadata:
        signed: list[Metadata] = []
        plugin(asked, lambda metadata, error: signed.append(metadata))
        return signed[0]

    return sign


def _channel(
    host: str,
    credentials=None,
    credentials_file=None,
    scopes=None,
    ssl_credentials=None,
    quota_project_id=None,
    options=(),
) -> Channel | None:
    """A channel for what the library would make its own with; None where that asks for
    what this one has no part for, such as a client's certificate."""
    known = {"grpc.max_send_message_length", "grpc.max_receive_message_length"}
    others = (credentials_file, ssl_credentials, quota_project_id)
    if credentials is None or any(one is not None for one in others):
        return None
    if any(name not in known for name, _ in options):
        return None
    host = host.removesuffix(":443")
    return Channel(f"https://{host}", _signer(host, credentials, scopes))


class LanedDataClient(BigtableDataClient):
    """The library's data client over a `Channel`, or over its own where `_channel` gives
    none, or the library is not of the shape this is written for."""

    #: The channel its calls go over; None for the library's own.
    laned: Channel | None = None

    def _build_grpc_channel(self, *args, **kwargs):
        try:
            channel = self._over_lanes(*args, **kwargs)
        except (AttributeError, TypeError) as error:
            _LOG.warning("calls go over the library's own connections: %r", error)
            channel = None
        if channel is None:
            return super()._build_grpc_channel(*args, **kwargs)
        return channel

    def _over_lanes(self, *args, **kwargs) -> grpc.Channel | None:
        if self._emulator_host is not None:
            self.laned = channel = Channel(f"http://{self._emulator_host}", tuple)
        elif (laned := _channel(*args, **kwargs)) is not None:
            channel = grpc.intercept_channel(laned, self._metrics_interceptor)
            self.laned = laned
        else:
            channel = None
        return channel

    def _start_background_channel_refresh(self) -> None:
        """No thread for a lane's connections: one its host ends is replaced when next
        needed."""
        if self.laned is None:
            super()._start_background_channel_refresh()


def data_client(**kwargs) -> BigtableDataClient:
    """The library's data client, over lanes where they are `usable`."""
    return (LanedDataClient if lanes.usable() else BigtableDataClient)(**kwargs)
