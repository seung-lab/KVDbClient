# pylint: disable=missing-docstring, protected-access, redefined-outer-name
"""A channel over lanes beside gRPC's own: what a call gives and how one fails, asked of
the same host."""

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import grpc
import pytest
from google.api_core import exceptions
from google.auth.credentials import AnonymousCredentials
from google.auth.credentials import Credentials
from google.cloud.bigtable.data import BigtableDataClient
from google.cloud.bigtable.data import RowMutationEntry
from google.cloud.bigtable.data import SetCell
from google.cloud.bigtable.data.exceptions import MutationsExceptionGroup
from google.cloud.bigtable_v2.services.bigtable.transports import BigtableGrpcTransport
from google.cloud.bigtable_v2.types import MutateRowsRequest
from google.cloud.bigtable_v2.types import MutateRowsResponse

from kvdbclient import overlap
from kvdbclient.bigtable import channel as channels

from http2_host import OPENING
from http2_host import Host
from http2_host import answer
from http2_host import as_let
from http2_host import data
from http2_host import goaway
from http2_host import headers
from http2_host import message
from http2_host import reset
from http2_host import slowly

pytestmark = pytest.mark.usefixtures("laned")

METHOD = "/a.B/C"


@pytest.fixture(params=["lanes", "grpc"])
def way(request):
    """Makes a channel to a host, over lanes or gRPC's own."""

    def channel(host: Host) -> grpc.Channel:
        if request.param == "lanes":
            return channels.Channel(host.origin, tuple)
        any_size = [("grpc.max_receive_message_length", -1)]
        return grpc.insecure_channel(f"localhost:{host.port}", any_size)

    return channel


def _echo(asked):
    asked.send(answer(asked.stream, asked.body))


def _failures(channel, seconds=5.0) -> list[grpc.RpcError]:
    """What a call for one message, and one for several, fail with."""
    failed = []
    with pytest.raises(grpc.RpcError) as raised:
        channel.unary_unary(METHOD)(b"asked", timeout=seconds)
    failed.append(raised.value)
    with pytest.raises(grpc.RpcError) as raised:
        list(channel.unary_stream(METHOD)(b"asked", timeout=seconds))
    failed.append(raised.value)
    return failed


class TestAnswers:
    def test_one_message(self, way):
        with Host(_echo) as host, way(host) as channel:
            ask = channel.unary_unary(METHOD, str.encode, bytes.decode)
            assert ask("asked", timeout=5.0) == "asked"
            given, call = ask.with_call("asked", timeout=5.0)
            assert (given, call.code()) == ("asked", grpc.StatusCode.OK)

    def test_answers_of_any_size(self, way):
        """More than a host may send before it is told that some was taken: in one message
        or in many."""
        big, some = os.urandom(40_000_000), os.urandom(1_000_000)

        def script(asked):
            as_let(asked, *([big] if asked.body == b"one" else [some] * 40))

        with Host(script) as host, way(host) as channel:
            assert channel.unary_unary(METHOD)(b"one", timeout=20.0) == big
            ask = channel.unary_stream(METHOD)
            assert list(ask(b"one", timeout=20.0)) == [big]
            assert list(ask(b"many", timeout=20.0)) == [some] * 40

    def test_several_messages(self, way):
        with Host(lambda one: one.send(answer(one.stream, b"1", b"", b"3"))) as host:
            with way(host) as channel:
                ask = channel.unary_stream(METHOD, str.encode, bytes.decode)
                call = ask("asked", timeout=5.0)
                assert list(call) == ["1", "", "3"]
                assert call.code() is grpc.StatusCode.OK
                assert not call.is_active()

    def test_messages_come_while_the_call_goes_on(self, way):
        go = threading.Event()

        def script(asked):
            asked.send(headers(asked.stream, OPENING))
            asked.send(data(asked.stream, message(b"1")))
            go.wait(5)
            asked.send(data(asked.stream, message(b"2")))
            asked.send(headers(asked.stream, {"grpc-status": "0"}, end=True))

        with Host(script) as host, way(host) as channel:
            call = channel.unary_stream(METHOD)(b"asked", timeout=5.0)
            assert next(call) == b"1" and call.is_active()
            assert 4.0 < call.time_remaining() <= 5.0
            go.set()
            assert list(call) == [b"2"]

    def test_metadata_goes_both_ways(self, way):
        """Binary metadata is bytes at both ends."""

        def script(asked):
            asked.send(headers(asked.stream, {**OPENING, "early": "a"}))
            asked.send(data(asked.stream, message(b"")))
            ending = {"grpc-status": "0", "late-bin": "AAEC", "late": "b"}
            asked.send(headers(asked.stream, ending, end=True))

        with Host(script) as host, way(host) as channel:
            _, call = channel.unary_unary(METHOD).with_call(b"", timeout=5.0)
            stream = channel.unary_stream(METHOD)(b"")
            assert stream.time_remaining() is None and list(stream) == [b""]
            for one in (call, stream):
                told = {**dict(one.initial_metadata()), **dict(one.trailing_metadata())}
                assert (told["early"], told["late"]) == ("a", "b")
                assert told["late-bin"] == b"\0\1\2" and one.details() == ""

    def test_a_server_reads_the_metadata_a_call_was_sent_with(self, way):
        """One of gRPC's own, as a `Host` reads no header."""
        read = []

        def handle(request, context):
            read.append(dict(context.invocation_metadata()))
            return request

        methods = {"C": grpc.unary_unary_rpc_method_handler(handle)}
        handlers = [grpc.method_handlers_generic_handler("a.B", methods)]
        server = grpc.server(ThreadPoolExecutor(1), handlers)
        port = server.add_insecure_port("localhost:0")
        server.start()
        host = SimpleNamespace(port=port, origin=f"http://localhost:{port}")
        sent = [("plain", "a"), ("some-bin", b"\0\1")]
        try:
            with way(host) as channel:
                ask = channel.unary_unary(METHOD)
                assert ask(b"asked", timeout=5.0, metadata=sent) == b"asked"
        finally:
            server.stop(None).wait()
        assert dict(sent).items() <= read[0].items()

    def test_a_call_that_went_well_is_over(self, way):
        with Host(_echo) as host, way(host) as channel:
            given, call = channel.unary_unary(METHOD).with_call(b"asked")
            told = []
            call.add_done_callback(told.append)
            assert told == [call] and call.done() and call.result() == given == b"asked"
            assert call.exception() is call.traceback() is call.time_remaining() is None
            assert not (call.is_active() or call.running() or call.cancelled())
            assert not (call.cancel() or call.add_callback(told.append))

    def test_a_call_that_nobody_would_wait_for_is_refused(self):
        """A thread of gRPC's carries one of its own; a lane has none."""
        with Host(_echo) as host, channels.Channel(host.origin, tuple) as channel:
            with pytest.raises(NotImplementedError, match="while waited for"):
                channel.unary_unary(METHOD).future(b"asked")
            stream = channel.unary_stream(METHOD)(b"asked")
            with pytest.raises(NotImplementedError, match="while waited for"):
                stream.add_callback(print)
            assert list(stream) == [b"asked"] and not stream.add_callback(print)


class TestOtherThreads:
    """A call is any thread's to read, to give up, or to let go of."""

    @staticmethod
    def _script(asked):
        if asked.body == b"slow":
            slowly(asked, 20, 0.01)
        else:
            _echo(asked)

    def test_one_reads_what_another_asked(self, way):
        with Host(self._script) as host, way(host) as channel:
            stream = channel.unary_stream(METHOD)(b"slow", timeout=5.0)
            given = []
            reader = threading.Thread(target=lambda: given.extend(stream))
            reader.start()
            ask = channel.unary_unary(METHOD)
            for _ in range(50):
                assert ask(b"asked", timeout=5.0) == b"asked"
            reader.join(5)
            assert given == [b"%d" % at for at in range(20)]

    @pytest.mark.parametrize("told", [True, False])
    def test_one_ends_what_another_asked(self, way, told):
        """By its word, or as the last to hold it."""
        with Host(self._script) as host, way(host) as channel:
            held = [channel.unary_stream(METHOD)(b"slow", timeout=5.0)]
            assert next(held[0]) == b"0"
            ender = threading.Thread(
                target=lambda: held[0].cancel() if told else held.clear()
            )
            ender.start()
            ask = channel.unary_unary(METHOD)
            for _ in range(50):
                assert ask(b"asked", timeout=5.0) == b"asked"
            ender.join(5)
            if told:
                with pytest.raises(grpc.RpcError) as raised:
                    list(held[0])
                assert raised.value.code() is grpc.StatusCode.CANCELLED


class TestFailures:
    """Each with the code gRPC gives it, and its words where the host sends some."""

    @pytest.mark.parametrize("status", range(1, 17))
    def test_a_status(self, way, status):
        said = "why%3A 100%25 caf%C3%A9"

        def script(asked):
            asked.send(answer(asked.stream, status=status, said=said))

        with Host(script) as host, way(host) as channel:
            for failed in _failures(channel):
                assert failed.code().value[0] == status
                assert failed.details() == "why: 100% café"

    def test_a_status_after_messages(self, way):
        with Host(lambda one: one.send(answer(one.stream, b"1", status=14))) as host:
            with way(host) as channel:
                call = channel.unary_stream(METHOD)(b"asked", timeout=5.0)
                assert next(call) == b"1"
                with pytest.raises(grpc.RpcError) as raised:
                    next(call)
                assert raised.value.code() is grpc.StatusCode.UNAVAILABLE

    @pytest.mark.parametrize(
        "status, code",
        [
            (400, "INTERNAL"),
            (401, "UNAUTHENTICATED"),
            (403, "PERMISSION_DENIED"),
            (404, "UNIMPLEMENTED"),
            (429, "UNAVAILABLE"),
            (500, "UNKNOWN"),
            (502, "UNAVAILABLE"),
            (503, "UNAVAILABLE"),
            (504, "UNAVAILABLE"),
        ],
    )
    def test_an_answer_of_a_host_before_the_service(self, way, status, code):
        def script(asked):
            asked.send(headers(asked.stream, {":status": str(status)}, end=True))

        with Host(script) as host, way(host) as channel:
            for failed in _failures(channel):
                assert failed.code().name == code
                assert str(status) in failed.details()

    def test_a_page_of_a_host_before_the_service(self):
        """Its status tells. gRPC's own says of a few that the stream was removed."""

        def script(asked):
            page = {":status": "503", "content-type": "text/html"}
            asked.send(headers(asked.stream, page))
            asked.send(data(asked.stream, b"<html>", end=True))

        with Host(script) as host, channels.Channel(host.origin, tuple) as channel:
            for failed in _failures(channel):
                assert failed.code() is grpc.StatusCode.UNAVAILABLE
                assert "503" in failed.details()

    @pytest.mark.parametrize("error", range(14))
    def test_a_reset(self, way, error):
        """The words are what the library reads to try some of them again."""
        with Host(lambda one: one.send(reset(one.stream, error))) as host:
            with way(host) as channel:
                code = {
                    7: "UNAVAILABLE",
                    8: "CANCELLED",
                    11: "RESOURCE_EXHAUSTED",
                    12: "PERMISSION_DENIED",
                }.get(error, "INTERNAL")
                for failed in _failures(channel):
                    assert failed.code().name == code
                    if error != 7:
                        assert "RST_STREAM" in failed.details()

    def test_no_status(self, way):
        def script(asked):
            asked.send(headers(asked.stream, OPENING))
            asked.send(data(asked.stream, message(b"x"), end=True))

        with Host(script) as host, way(host) as channel:
            for failed in _failures(channel):
                assert failed.code() is grpc.StatusCode.UNKNOWN

    def test_a_connection_that_ends(self, way):
        with Host(lambda one: one.close()) as host, way(host) as channel:
            for failed in _failures(channel):
                assert failed.code() is grpc.StatusCode.UNAVAILABLE

    def test_no_time_left(self, way):
        with Host(lambda asked: None) as host, way(host) as channel:
            for failed in _failures(channel, seconds=0.2):
                assert failed.code() is grpc.StatusCode.DEADLINE_EXCEEDED
                assert failed.details() == "Deadline Exceeded"

    def test_no_host(self, way):
        with Host(_echo) as host:
            pass
        with way(host) as channel:
            for failed in _failures(channel):
                assert failed.code() is grpc.StatusCode.UNAVAILABLE

    def test_given_up(self, way):
        with Host(lambda asked: None) as host, way(host) as channel:
            call = channel.unary_stream(METHOD)(b"asked", timeout=5.0)
            call.cancel()
            with pytest.raises(grpc.RpcError) as raised:
                next(call)
            assert raised.value.code() is grpc.StatusCode.CANCELLED

    def test_an_answer_nothing_can_be_made_of(self, way):
        def read(_message):
            raise ValueError("no such message")

        with Host(_echo) as host, way(host) as channel:
            with pytest.raises(grpc.RpcError) as raised:
                channel.unary_unary(METHOD, None, read)(b"asked", timeout=5.0)
            assert raised.value.code() is grpc.StatusCode.INTERNAL

    def test_a_closed_channel(self, way):
        with Host(_echo) as host:
            with way(host) as channel:
                pass
            with pytest.raises(ValueError, match="[Cc]losed"):
                channel.unary_unary(METHOD)(b"asked", timeout=5.0)

    def test_an_answer_cut_short(self):
        """Its status says that it went well, yet a message is missing or half there. A
        channel of gRPC's gives None for it, which says nothing of what the call did."""

        def script(asked):
            asked.send(headers(asked.stream, OPENING))
            if asked.body:
                asked.send(data(asked.stream, message(asked.body)[:-1]))
            asked.send(headers(asked.stream, {"grpc-status": "0"}, end=True))

        with Host(script) as host, channels.Channel(host.origin, tuple) as channel:
            for failed in _failures(channel):
                assert failed.code() is grpc.StatusCode.INTERNAL
            with pytest.raises(grpc.RpcError) as raised:
                channel.unary_unary(METHOD)(b"", timeout=5.0)
            assert raised.value.code() is grpc.StatusCode.INTERNAL
            assert not list(channel.unary_stream(METHOD)(b"", timeout=5.0))

    def test_a_compressed_message(self):
        """No call says that it could read one."""

        def script(asked):
            asked.send(headers(asked.stream, OPENING))
            asked.send(data(asked.stream, b"\1" + message(b"x")[1:]))
            asked.send(headers(asked.stream, {"grpc-status": "0"}, end=True))

        with Host(script) as host, channels.Channel(host.origin, tuple) as channel:
            for failed in _failures(channel):
                assert failed.code() is grpc.StatusCode.INTERNAL
                assert failed.details() == "a compressed message"

    def test_a_failed_call_is_the_error_it_raises(self, way):
        with Host(lambda one: one.send(answer(one.stream, status=5))) as host:
            with way(host) as channel, pytest.raises(grpc.RpcError) as raised:
                channel.unary_unary(METHOD)(b"asked", timeout=5.0)
        error, told = raised.value, []
        error.add_done_callback(told.append)
        assert told == [error] and error.done() and error.exception() is error
        assert error.traceback() is not None
        assert not (error.running() or error.cancelled() or error.cancel())
        with pytest.raises(grpc.RpcError) as raised:
            error.result()
        assert raised.value is error


class TestTheLibrary:
    """What it makes of an error is the same, whichever channel met it."""

    def test_an_error_is_the_one_it_raises(self, way):
        with Host(
            lambda one: one.send(answer(one.stream, status=5, said="no"))
        ) as host:
            with way(host) as channel, pytest.raises(grpc.RpcError) as raised:
                channel.unary_unary(METHOD)(b"asked", timeout=5.0)
        told = exceptions.from_grpc_error(raised.value)
        assert isinstance(told, exceptions.NotFound)
        assert (told.message, told.response) == ("no", raised.value)

    def test_an_interceptor_meets_calls_and_errors(self, way):
        met = []

        class Met(grpc.UnaryUnaryClientInterceptor, grpc.UnaryStreamClientInterceptor):
            def intercept_unary_unary(self, go_on, details, request):
                call = go_on(details, request)
                met.append(call.code())
                return call

            def intercept_unary_stream(self, go_on, details, request):
                return go_on(details, request)

        def script(asked):
            asked.send(answer(asked.stream, b"1", status=0 if asked.body else 8))

        with Host(script) as host, way(host) as channel:
            channel = grpc.intercept_channel(channel, Met())
            assert channel.unary_unary(METHOD)(b"asked", timeout=5.0) == b"1"
            with pytest.raises(grpc.RpcError):
                channel.unary_unary(METHOD)(b"", timeout=5.0)
            assert list(channel.unary_stream(METHOD)(b"asked", timeout=5.0)) == [b"1"]
        assert met == [grpc.StatusCode.OK, grpc.StatusCode.RESOURCE_EXHAUSTED]


def _outcomes(*codes: grpc.StatusCode) -> bytes:
    """The answer to a bulk write of a row for each of `codes`: its code, and its place in
    the write as the words and the detail of one that failed."""
    entries = []
    for at, code in enumerate(codes):
        status = {"code": code.value[0]}
        if code is not grpc.StatusCode.OK:
            status["message"] = f"row {at}"
            status["details"] = [{"type_url": "a/b", "value": b"%d" % at}]
        entries.append({"index": at, "status": status})
    return MutateRowsResponse.serialize({"entries": entries})


class TestBulkWrites:
    OK = grpc.StatusCode.OK
    NEVER = grpc.StatusCode.INVALID_ARGUMENT
    LATER = grpc.StatusCode.UNAVAILABLE

    @pytest.mark.parametrize("laned", [True, False])
    def test_each_row_has_its_own_outcome(self, monkeypatch, laned):
        """One that fails for good is told of by its place, one that can be tried again is
        asked again alone, and none of the others is. Over a lane the library's own call
        is one whose answers come with plain entries."""
        asked, answers = [], [_outcomes(self.OK, self.NEVER, self.LATER)]
        [(library_s, plain)] = channels._READERS.items()
        read = []
        monkeypatch.setitem(
            channels._READERS, library_s, lambda body: read.append(body) or plain(body)
        )

        def script(one):
            asked.append(MutateRowsRequest.deserialize(one.body))
            told = answers.pop() if answers else _outcomes(self.OK)
            one.send(answer(one.stream, told))

        monkeypatch.setenv("KVDB_CONNECTION_PER_THREAD", str(int(laned)))
        how = {"project": "p", "credentials": AnonymousCredentials()}
        rows = [RowMutationEntry(key, SetCell("0", b"q", b"v", 1000)) for key in "abc"]
        with Host(script) as host:
            monkeypatch.setenv("BIGTABLE_EMULATOR_HOST", f"localhost:{host.port}")
            with channels.data_client(**how) as client:
                assert isinstance(client, channels.LanedDataClient) is laned
                with pytest.raises(MutationsExceptionGroup) as raised:
                    client.get_table("i", "t").bulk_mutate_rows(rows)
        [failed] = raised.value.exceptions
        assert failed.index == 1 and failed.entry is rows[1]
        cause = failed.__cause__
        assert (
            isinstance(cause, exceptions.InvalidArgument) and cause.message == "row 1"
        )
        assert [one.value for one in cause.details] == [b"1"]
        keys = [[entry.row_key for entry in one.entries] for one in asked]
        assert keys == [[b"a", b"b", b"c"], [b"c"]]
        assert len(read) == (len(asked) if laned else 0)

    def test_an_answer_is_the_library_s_with_its_entries_plain(self):
        body = _outcomes(self.OK, self.NEVER, self.LATER)
        with Host(lambda one: one.send(answer(one.stream, body))) as host:
            with channels.Channel(host.origin, tuple) as channel:
                ask = channel.unary_stream(METHOD, None, MutateRowsResponse.deserialize)
                [told] = ask(b"asked", timeout=5.0)
        expected = MutateRowsResponse.deserialize(body)
        assert type(told) is MutateRowsResponse and told == expected
        assert MutateRowsResponse.serialize(told) == body
        for one, other in zip(told.entries, expected.entries, strict=True):
            assert type(one) is MutateRowsResponse.Entry.pb()
            assert (one.index, one.status) == (other.index, other.status)

    def test_a_message_that_keeps_its_fields_another_way_is_given_as_it_is(
        self, monkeypatch
    ):
        class Another:
            """The answer of a library whose messages have slots."""

            __slots__ = ("entries",)

            @classmethod
            def deserialize(cls, body):
                one = cls()
                one.entries = [body]
                return one

            @staticmethod
            def pb(one):
                return one

        monkeypatch.setattr(channels, "MutateRowsResponse", Another)
        assert channels._bulk_answer(b"asked").entries == [b"asked"]


class _Counted(Credentials):
    """Credentials that count how often they sign."""

    def __init__(self, error=None):
        super().__init__()
        self.signed, self.error = 0, error

    def before_request(self, request, method, url, headers):
        self.signed += 1
        if self.error is not None:
            raise self.error
        headers.update(authorization=f"Bearer {self.signed}")

    def refresh(self, request):
        raise NotImplementedError


class TestSigning:
    def test_who_asks_is_proved_as_the_library_would(self):
        """Anew for each call, so a token its maker has replaced is never sent again."""
        credentials = _Counted()
        with Host(_echo) as host:
            sign = channels._signer("bigtable.googleapis.com", credentials, None)
            assert list(sign()) == [("authorization", "Bearer 1")]
            with channels.Channel(host.origin, sign) as channel:
                for asked in range(2, 5):
                    channel.unary_unary(METHOD)(b"asked", timeout=5.0)
                    assert credentials.signed == asked
                list(channel.unary_stream(METHOD)(b"asked", timeout=5.0))
                assert credentials.signed == 5

    def test_no_proof_to_be_had_is_unavailable(self):
        """As gRPC has it, so that the library tries again."""
        sign = channels._signer("h", _Counted(RuntimeError("no token")), None)
        with Host(_echo) as host, channels.Channel(host.origin, sign) as channel:
            stream = channel.unary_stream(METHOD)(b"asked", timeout=5.0)
            for failed in (*_failures(channel), stream):
                assert failed.code() is grpc.StatusCode.UNAVAILABLE
                assert "no token" in failed.details()
            with pytest.raises(grpc.RpcError):
                next(stream)
            assert not host.asked


class TestDataClient:
    def _client(self, **kwargs) -> BigtableDataClient:
        credentials = AnonymousCredentials()
        return channels.data_client(project="p", credentials=credentials, **kwargs)

    def test_it_has_no_thread_of_its_own(self, monkeypatch):
        """The library's own holds one for each client, to replace its channel."""
        monkeypatch.delenv("BIGTABLE_EMULATOR_HOST", raising=False)
        before = set(threading.enumerate())
        with self._client(client_options={"api_endpoint": "localhost"}) as client:
            assert isinstance(client.laned, channels.Channel)
            # One that an earlier test left can end meanwhile.
            assert set(threading.enumerate()) <= before

    @pytest.mark.parametrize("kind", ["stream_unary", "stream_stream"])
    def test_a_method_of_several_requests_is_refused_only_when_it_is_called(
        self, monkeypatch, kind
    ):
        """The library makes what calls each of its methods with its client, so one that a
        later release has keeps no client from being made."""
        monkeypatch.delenv("BIGTABLE_EMULATOR_HOST", raising=False)
        later = property(lambda self: getattr(self.grpc_channel, kind)(METHOD))
        monkeypatch.setattr(BigtableGrpcTransport, "ping_and_warm", later)
        with self._client() as client:
            assert isinstance(client.laned, channels.Channel)
            with pytest.raises(NotImplementedError, match="one request"):
                client.transport.ping_and_warm(iter([b"a", b"b"]))

    @pytest.mark.parametrize(
        "name", ["KVDB_CONNECTION_PER_THREAD", "https_proxy", "HTTP_PROXY"]
    )
    def test_the_library_s_own_channel_where_lanes_are_not_to_be_used(
        self, monkeypatch, name
    ):
        monkeypatch.setenv(name, "0" if name.startswith("KVDB") else "http://proxy:1")
        monkeypatch.setenv("BIGTABLE_EMULATOR_HOST", "localhost:1")
        with self._client() as client:
            assert type(client) is BigtableDataClient

    @pytest.mark.parametrize("emulated", [False, True])
    @pytest.mark.parametrize("name", ["_emulator_host", "_metrics_interceptor", None])
    def test_the_library_s_own_channel_where_it_is_of_another_shape(
        self, monkeypatch, caplog, emulated, name
    ):
        """One that keeps another of its own attributes, or asks for a channel with another
        keyword: its client is made all the same, and says so once."""
        if emulated:
            monkeypatch.setenv("BIGTABLE_EMULATOR_HOST", "localhost:1")
        else:
            monkeypatch.delenv("BIGTABLE_EMULATOR_HOST", raising=False)
        if emulated and name != "_emulator_host":
            pytest.skip("the emulator's channel asks for neither")
        over_lanes = channels.LanedDataClient._over_lanes

        class Another:
            """The client as a library without that attribute has it."""

            def __init__(self, client):
                self._client = client

            def __getattr__(self, asked):
                if asked == name:
                    raise AttributeError(asked)
                return getattr(self._client, asked)

        def asked(client, *args, **kwargs):
            unknown = {} if name else {"unknown": 1}
            return over_lanes(Another(client), *args, **kwargs, **unknown)

        monkeypatch.setattr(channels.LanedDataClient, "_over_lanes", asked)
        with self._client() as client:
            assert type(client) is channels.LanedDataClient and client.laned is None
            assert client.get_table("i", "t").table_id == "t"
        logged = [one for one in caplog.records if one.name == channels.__name__]
        assert len(logged) == 1 and (name or "unknown") in logged[0].getMessage()

    @pytest.mark.parametrize(
        "unlike",
        [
            {"credentials": None},
            {"ssl_credentials": object()},
            {"credentials_file": "a"},
            {"quota_project_id": "a"},
            {"options": [("grpc.some_other", 1)]},
        ],
    )
    def test_the_library_s_own_channel_for_what_a_lane_has_no_part_for(self, unlike):
        known = [("grpc.max_send_message_length", -1)]
        asked = {"credentials": AnonymousCredentials(), "options": known, **unlike}
        assert channels._channel("h:443", **asked) is None
        asked = {"credentials": AnonymousCredentials(), "options": known}
        assert channels._channel("h:443", **asked)._origin == "https://h"

    def test_a_client_that_asks_for_that_goes_over_the_library_s_own(self, monkeypatch):
        monkeypatch.delenv("BIGTABLE_EMULATOR_HOST", raising=False)
        monkeypatch.setattr(channels, "_channel", lambda *_, **__: None)
        with self._client() as client:
            assert type(client) is channels.LanedDataClient and client.laned is None


@pytest.mark.skipif(overlap.greenlet is None, reason="no turns without greenlet")
def test_calls_made_in_turns_are_answered_side_by_side():
    """Each gives way once it is out, so none waits for the one before."""
    held = []

    def script(asked):
        held.append(asked)
        if len(held) == 3:
            for one in held:
                _echo(one)

    with Host(script) as host, channels.Channel(host.origin, tuple) as channel:
        ask = channel.unary_unary(METHOD)
        asked = [lambda at=at: ask(b"%d" % at, timeout=5.0) for at in range(3)]
        assert overlap.together(*asked) == [b"0", b"1", b"2"]


def test_a_host_that_goes_costs_no_call():
    """One that says so between two calls, as storage does after an hour."""
    with Host(_echo) as host, channels.Channel(host.origin, tuple) as channel:
        ask = channel.unary_unary(METHOD)
        for at in range(5):
            assert ask(b"asked", timeout=5.0) == b"asked"
            host.links[-1].sendall(goaway(1))
            time.sleep(0.03)
        assert len(host.asked) == 5
        assert len({one.connection for one in host.asked}) == 5
