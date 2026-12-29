"""Calls of `_http2` against a host that misbehaves at each point of one."""

import gc
import math
import os
import random
import select
import signal
import socket
import threading
import time

import pytest

from http2_host import OPENING
from http2_host import Authority
from http2_host import Host
from http2_host import answer
from http2_host import as_let
from http2_host import data
from http2_host import goaway
from http2_host import headers
from http2_host import message
from http2_host import reset
from http2_host import slowly

from kvdbclient.lanes import _http2

pytestmark = pytest.mark.usefixtures("laned")

ALL = 2**62


def _ask(lane, host, body=b"asked", seconds=10.0, whole=True, sent=()):
    """A call of `body` to `host`, sent."""
    call = lane.start(host.origin, "/a/b", sent, body, seconds, whole)
    lane.push()
    return call


def _answered(lane, host, **how):
    """The messages of a call to `host`, which has to end well."""
    call = _ask(lane, host, **how)
    lane.wait(call, ALL)
    assert (call.end, call.status, call.why) == (_http2.ANSWERED, 0, "")
    return call.take()


def _echo(asked):
    asked.send(answer(asked.stream, asked.body))


@pytest.fixture
def lane():
    lane = _http2.Lane(None)
    yield lane
    lane.close()


class TestAnswers:
    def test_messages_come_as_they_were_sent(self, lane):
        """Of a call that asks some, none, and many bytes over many frames."""
        big = os.urandom(3_000_000)
        with Host(lambda one: one.send(answer(one.stream, one.body, b"", big))) as host:
            assert _answered(lane, host, body=b"") == [b"", b"", big]
            assert _answered(lane, host, body=big) == [big, b"", big]
            assert host.asked[1].body == big
            assert lane.opened == 1

    def test_messages_are_given_while_the_call_goes_on(self, lane):
        """A call that is not whole gives each message that is there, and what is not
        taken keeps the host from sending without end."""
        go = threading.Event()

        def script(asked):
            asked.send(headers(asked.stream, OPENING))
            asked.send(data(asked.stream, message(b"one") + message(b"two")[:6]))
            go.wait(10)
            asked.send(data(asked.stream, message(b"two")[6:]))
            asked.send(headers(asked.stream, {"grpc-status": "0"}, end=True))

        with Host(script) as host:
            call = _ask(lane, host, whole=False)
            lane.wait(call, 0)
            assert (call.end, call.take(), call.take()) == (_http2.FLYING, [b"one"], [])
            go.set()
            lane.wait(call, 0)
            assert call.take() == [b"two"]
            lane.wait(call, 0)
            assert (call.end, call.take(), call.left) == (_http2.ANSWERED, [], 0)

    def test_a_wait_for_enough_goes_on_past_the_first_message(self, lane):
        def script(asked):
            asked.send(headers(asked.stream, OPENING))
            for _ in range(5):
                asked.send(data(asked.stream, message(bytes(1000))))
                time.sleep(0.02)
            asked.send(headers(asked.stream, {"grpc-status": "0"}, end=True))

        with Host(script) as host:
            call = _ask(lane, host, whole=False)
            lane.wait(call, 3000)
            assert (call.end, len(call.take())) == (_http2.FLYING, 3)
            lane.wait(call, ALL)
            assert (call.end, len(call.take())) == (_http2.ANSWERED, 2)

    @pytest.mark.parametrize("whole", [False, True])
    def test_a_host_sends_no_more_than_is_taken(self, lane, whole):
        """But of an answer wanted whole, whatever its size."""
        some = os.urandom(1_000_000)
        with Host(lambda asked: as_let(asked, *[some] * 40)) as host:
            call, given = _ask(lane, host, whole=whole), []
            if not whole:
                lane.wait(call, 0)
                began = time.monotonic()
                while time.monotonic() - began < 0.3:
                    lane.wait(call, 0)
                    lane.push()
                assert host.asked[0].room.sent < 17_000_000
            while call.end == _http2.FLYING:
                lane.wait(call, 2_000_000)
                given += call.take()
            assert (given or call.take()) == [some] * 40

    def test_a_get_gives_its_content(self, lane):
        """A plain GET has no body and no gRPC status; its whole answer is a buffer."""
        content = os.urandom(100_000)

        def script(asked):
            assert asked.body is None
            size = {":status": "200", "content-length": str(len(content))}
            asked.send(
                headers(asked.stream, size) + data(asked.stream, content, end=True)
            )

        with Host(script) as host:
            call = _ask(lane, host, body=None)
            with pytest.raises(BufferError, match="not ended"):
                memoryview(call)
            lane.wait(call, ALL)
            assert (call.end, call.http, call.status) == (_http2.ANSWERED, 200, -1)
            assert memoryview(call) == content
            assert (b"content-length", b"100000") in call.headers

    def test_an_answer_being_read_is_not_taken(self, lane):
        with Host(_echo) as host:
            call = _ask(lane, host)
            lane.wait(call, ALL)
            with memoryview(call) as held:
                assert held == message(b"asked")
                with pytest.raises(BufferError, match="being read"):
                    call.take()
            assert call.take() == [b"asked"]

    def test_a_compressed_message_is_refused(self, lane):
        """No compression is offered, so none can be read."""
        squeezed = b"\1" + message(b"x")[1:]

        def script(asked):
            asked.send(headers(asked.stream, OPENING) + data(asked.stream, squeezed))
            asked.send(headers(asked.stream, {"grpc-status": "0"}, end=True))

        with Host(script) as host:
            call = _ask(lane, host)
            lane.wait(call, ALL)
            with pytest.raises(ValueError, match="compressed"):
                call.take()

    def test_the_status_and_its_words_come_with_the_headers(self, lane):
        def script(asked):
            asked.send(answer(asked.stream, status=14, said="a%20b" * 100))

        with Host(script) as host:
            call = _ask(lane, host)
            lane.wait(call, ALL)
            assert (call.end, call.status) == (_http2.ANSWERED, 14)
            assert dict(call.headers)[b"grpc-message"] == b"a%20b" * 100

    def test_a_status_that_is_no_number_is_unknown(self, lane):
        def script(asked):
            asked.send(
                headers(asked.stream, {**OPENING, "grpc-status": "no"}, end=True)
            )

        with Host(script) as host:
            call = _ask(lane, host)
            lane.wait(call, ALL)
            assert (call.end, call.status) == (_http2.ANSWERED, 2)


class TestOneConnection:
    def test_calls_go_side_by_side(self, lane):
        """Whoever waits for one call takes in what comes for the others too."""
        held = []

        def script(asked):
            held.append(asked)
            if len(held) == 3:
                for one in reversed(held):
                    one.send(answer(one.stream, one.body))

        with Host(script) as host:
            calls = [_ask(lane, host, body=b"%d" % at) for at in range(3)]
            lane.wait(calls[2], ALL)
            lane.wait(calls[0], ALL)
            assert [call.take() for call in calls] == [[b"0"], [b"1"], [b"2"]]
            assert lane.opened == len(host.links) == 1

    def test_hosts_have_one_each(self, lane):
        with Host(_echo) as one, Host(_echo) as other:
            calls = [_ask(lane, one, body=b"1"), _ask(lane, other, body=b"2")]
            for call in calls:
                lane.wait(call, ALL)
            assert [call.take() for call in calls] == [[b"1"], [b"2"]]
            assert _answered(lane, one, body=b"3") == [b"3"]
            assert lane.opened == 2

    def test_a_body_waits_for_the_room_its_host_gives(self, lane):
        """The host's window is 65,535 bytes until it says more."""
        body = os.urandom(5_000_000)
        with Host(_echo) as host:
            assert _answered(lane, host, body=body) == [body]


class TestEnds:
    def test_its_time_over_ends_a_call(self, lane):
        """And its connection is used no more unless its host answers a PING since."""

        def script(asked):
            if asked.body != b"never":
                _echo(asked)

        with Host(script) as host:
            assert _answered(lane, host) == [b"asked"]
            for deaf, opened in ((0, 1), (1, 2)):
                host.deaf = deaf
                began = time.monotonic()
                call = _ask(lane, host, body=b"never", seconds=0.3)
                lane.wait(call, ALL)
                assert 0.3 <= time.monotonic() - began < 0.6
                assert (call.end, call.take()) == (_http2.LATE, [])
                time.sleep(0.05)
                assert _answered(lane, host) == [b"asked"]
                assert lane.opened == opened

    def test_a_call_can_be_given_up(self, lane):
        """Before it goes out, while it waits, and, for nothing, once it has ended."""

        def script(asked):
            if asked.body != b"never":
                _echo(asked)

        with Host(script) as host:
            unsent = lane.start(host.origin, "/a/b", (), b"unsent", 10.0, True)
            unsent.cancel()
            waiting = _ask(lane, host, body=b"never")
            waiting.cancel()
            assert unsent.end == waiting.end == _http2.CANCELLED
            assert _answered(lane, host) == [b"asked"]
            done = _ask(lane, host)
            lane.wait(done, ALL)
            done.cancel()
            assert (done.end, done.take()) == (_http2.ANSWERED, [b"asked"])
            assert b"unsent" not in [one.body for one in host.asked]
            assert lane.opened == 1

    def test_a_call_is_given_up_amid_its_body(self, lane):
        """Its host takes no more of it, and later calls go on over the connection."""
        with Host(_echo) as host:
            assert _answered(lane, host) == [b"asked"]
            host.deaf = 1  # the room its host gave so far is all there is
            big = _ask(lane, host, body=bytes(3_000_000))
            big.cancel()
            assert big.end == _http2.CANCELLED
            del big
            host.deaf = 0
            for _ in range(3):
                assert _answered(lane, host) == [b"asked"]
            assert lane.opened == 1

    def test_many_given_up_amid_their_answers_end_no_other(self, lane):
        """Their host goes on sending for a while, thousands of frames in all."""

        def script(asked):
            if asked.body == b"asked":
                _echo(asked)
            else:
                asked.send(b"".join([data(asked.stream, b"")] * 3000))

        with Host(script) as host:
            assert _answered(lane, host) == [b"asked"]
            begun = [_ask(lane, host, body=b"much") for _ in range(3)]
            for call in begun:
                call.cancel()
            for _ in range(20):
                assert _answered(lane, host) == [b"asked"]
            assert lane.opened == 1

    @pytest.mark.parametrize("told", ["given up", "closed"])
    def test_one_that_waits_to_go_out_again_can_end(self, lane, told):
        """Refused by its host, and seen so as another call is begun, it is on no
        connection; what is to go out after it still does."""

        def script(asked):
            if asked.body == b"refused":
                asked.send(reset(asked.stream, 7))
            else:
                _echo(asked)

        with Host(script) as host:
            assert _answered(lane, host) == [b"asked"]
            refused = [_ask(lane, host, body=b"refused") for _ in range(3)]
            time.sleep(0.05)
            begun = lane.start(host.origin, "/a/b", (), b"asked", 5.0, True)
            if told == "closed":
                lane.close()
                assert {call.why for call in refused} == {"the lane was closed"}
                assert begun.end == _http2.CANCELLED
            else:
                for call in refused[1:]:
                    call.cancel()
                lane.wait(begun, ALL)
                assert begun.take() == [b"asked"]
                lane.wait(refused[0], ALL)
                assert (refused[0].end, refused[0].why) == (_http2.LOST, "refused")
                del refused[0]
            assert {call.end for call in refused} == {_http2.CANCELLED}
            del refused, begun
            assert _answered(lane, host) == [b"asked"]

    @pytest.mark.parametrize("error", [0, 1, 2, 8, 11, 13])
    @pytest.mark.parametrize("begun", [False, True])
    def test_a_host_resets_a_call(self, lane, error, begun):
        """Its connection goes on."""

        def script(asked):
            if asked.number > 1:
                _echo(asked)
                return
            if begun:
                asked.send(headers(asked.stream, OPENING))
                asked.send(data(asked.stream, message(b"part")))
            asked.send(reset(asked.stream, error))

        with Host(script) as host:
            call = _ask(lane, host)
            lane.wait(call, ALL)
            assert (call.end, call.error, call.status) == (_http2.RESET, error, -1)
            assert call.take() == ([b"part"] if begun else [])
            assert _answered(lane, host) == [b"asked"]
            assert (lane.opened, len(host.asked)) == (1, 2)

    def test_half_an_answer_is_told(self, lane):
        """An answer that ends inside a message keeps what is left of it to tell."""

        def script(asked):
            asked.send(headers(asked.stream, OPENING))
            asked.send(data(asked.stream, message(b"whole") + message(b"cut")[:7]))
            asked.send(headers(asked.stream, {"grpc-status": "0"}, end=True))

        with Host(script) as host:
            call = _ask(lane, host)
            lane.wait(call, ALL)
            assert (call.take(), call.left) == ([b"whole"], 7)


class TestSentTwice:
    """Only a call the host says it has not acted on goes out again, and once."""

    @pytest.mark.parametrize("how", ["refused", "goaway"])
    def test_one_not_taken_goes_out_again(self, lane, how):
        def script(asked):
            if asked.number > 1:
                _echo(asked)
            elif how == "refused":
                asked.send(reset(asked.stream, 7))
            else:
                asked.send(goaway(asked.stream - 2 if asked.stream > 1 else 0))

        with Host(script) as host:
            assert _answered(lane, host) == [b"asked"]
            assert len(host.asked) == 2
            assert lane.opened == (1 if how == "refused" else 2)

    def test_one_refused_twice_ends(self, lane):
        with Host(lambda asked: asked.send(reset(asked.stream, 7))) as host:
            call = _ask(lane, host)
            lane.wait(call, ALL)
            assert (call.end, call.why) == (_http2.LOST, "refused")
            assert len(host.asked) == 2

    @pytest.mark.parametrize("told", [b"", "half", "goaway"])
    def test_one_the_host_may_have_taken_does_not(self, lane, told):
        """Its connection closed with no word, amid its answer, or after a GOAWAY that
        counts it among those acted on."""

        def script(asked):
            if asked.number > 1:
                _echo(asked)
                return
            if told == "half":
                asked.send(headers(asked.stream, OPENING) + data(asked.stream, b"\0\0"))
            elif told == "goaway":
                asked.send(goaway(asked.stream))
            asked.close()

        with Host(script) as host:
            call = _ask(lane, host)
            lane.wait(call, ALL)
            assert call.end == _http2.LOST
            assert len(host.asked) == 1
            assert _answered(lane, host) == [b"asked"]
            assert (len(host.asked), lane.opened) == (2, 2)

    def test_a_host_that_goes_ends_the_calls_it_has(self, lane):
        """A GOAWAY keeps the calls it names going on their connection, and later ones
        off it."""
        held = []

        def script(asked):
            held.append(asked)
            if asked.number == 1:
                asked.send(goaway(asked.stream))
            elif asked.number == 2:
                _echo(asked)
                _echo(held[0])

        with Host(script) as host:
            first = _ask(lane, host, body=b"first")
            deadline = time.monotonic() + 5
            while not host.asked and time.monotonic() < deadline:
                time.sleep(0.01)
            time.sleep(0.05)
            assert _answered(lane, host, body=b"second") == [b"second"]
            lane.wait(first, ALL)
            assert (first.end, first.take()) == (_http2.ANSWERED, [b"first"])
            assert [one.connection for one in host.asked] == [1, 2]


class TestIdle:
    @pytest.mark.parametrize("word", [False, True])
    def test_a_connection_ended_while_idle_costs_no_call(self, lane, word):
        """With a GOAWAY or with none: it is seen before a call goes out on it."""
        with Host(_echo) as host:
            assert _answered(lane, host) == [b"asked"]
            if word:
                host.links[0].sendall(goaway(1))
            host.links[0].shutdown(socket.SHUT_RDWR)
            time.sleep(0.05)
            assert _answered(lane, host) == [b"asked"]
            assert (len(host.asked), lane.opened) == (2, 2)

    def test_one_not_heard_for_long_has_to_answer(self):
        """One that answers no PING in two seconds is replaced, at no call's cost."""
        lane = _http2.Lane(None, 0.0)
        with Host(_echo) as host:
            assert _answered(lane, host) == [b"asked"]
            time.sleep(0.01)
            assert (_answered(lane, host), lane.opened) == ([b"asked"], 1)
            host.deaf = 1
            time.sleep(0.01)
            began = time.monotonic()
            assert (_answered(lane, host), lane.opened) == ([b"asked"], 2)
            assert 1.9 < time.monotonic() - began < 3.0
            lane.close()


class TestUnreached:
    def test_no_host(self, lane):
        with socket.create_server(("127.0.0.1", 0)) as listener:
            port = listener.getsockname()[1]
        call = lane.start(f"http://127.0.0.1:{port}", "/a/b", (), b"", 5.0, True)
        lane.wait(call, ALL)
        assert (call.end, call.why) == (_http2.UNREACHED, "connect: Connection refused")

    def test_no_such_name(self, lane):
        call = lane.start("http://no.such.host.invalid", "/a/b", (), b"", 5.0, True)
        lane.wait(call, ALL)
        assert call.end == _http2.UNREACHED
        assert call.why.startswith("no.such.host.invalid: ")

    def test_a_host_that_answers_no_connection(self, lane):
        """Its queue is full, so the system drops what asks for a connection."""
        with socket.create_server(("127.0.0.1", 0), backlog=0) as listener:
            port = listener.getsockname()[1]
            full = []
            for _ in range(8):
                one = socket.socket()
                one.setblocking(False)
                one.connect_ex(("127.0.0.1", port))
                full.append(one)
            time.sleep(0.05)
            began = time.monotonic()
            call = lane.start(f"http://127.0.0.1:{port}", "/a/b", (), b"", 0.4, True)
            assert time.monotonic() - began < 0.8
            assert (call.end, call.why) == (
                _http2.LATE,
                "connect: Connection timed out",
            )
            for one in full:
                one.close()

    def test_a_host_that_says_nothing(self, lane):
        """No settings, no answer: the call ends with its time."""
        with Host(lambda asked: None, deaf=1) as host:
            call = _ask(lane, host, seconds=0.3)
            lane.wait(call, ALL)
            assert call.end == _http2.LATE

    def test_a_host_that_speaks_another_protocol(self, lane):
        listener = socket.create_server(("127.0.0.1", 0))

        def serve():
            link, _ = listener.accept()
            link.recv(1000)
            link.sendall(b"HTTP/1.1 400 Bad Request\r\n\r\n")
            select.select([link], [], [], 5)
            link.close()

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        port = listener.getsockname()[1]
        call = lane.start(f"http://127.0.0.1:{port}", "/a/b", (), b"", 5.0, True)
        lane.wait(call, ALL)
        assert call.end == _http2.LOST
        listener.close()


class TestTls:
    @pytest.fixture(scope="class")
    def folder(self, tmp_path_factory):
        return tmp_path_factory.mktemp("tls")

    @pytest.fixture(scope="class")
    def authority(self, folder):
        return Authority.of(folder)

    def _end(self, trust, tls):
        lane = _http2.Lane(trust)
        with Host(_echo, tls=tls) as host:
            call = _ask(lane, host, seconds=5.0)
            lane.wait(call, ALL)
            taken = call.take()
            lane.close()
            return call.end, call.why, taken

    def test_a_host_its_authority_vouches_for(self, folder, authority):
        body = os.urandom(2_000_000)
        lane = _http2.Lane(_http2.Trust(authority.path))
        with Host(_echo, tls=authority.tls(folder)) as host:
            assert _answered(lane, host, body=body) == [body]
            host.links[0].shutdown(socket.SHUT_RDWR)
            time.sleep(0.05)
            assert _answered(lane, host) == [b"asked"]
            assert lane.opened == 2
            lane.close()

    def test_no_other_host_is_talked_to(self, folder, authority):
        """One another authority vouches for, one of another name, one that does not
        speak HTTP/2."""
        trust = _http2.Trust(authority.path)
        other = Authority.of(folder).tls(folder)
        end, why, _ = self._end(trust, other)
        assert end == _http2.UNREACHED and "certificate" in why
        end, why, _ = self._end(trust, authority.tls(folder, name="elsewhere"))
        assert end == _http2.UNREACHED and "ostname mismatch" in why
        end, why, _ = self._end(trust, authority.tls(folder, spoken=()))
        assert (end, why) == (_http2.UNREACHED, "the host does not speak HTTP/2")

    def test_a_host_silent_in_the_handshake(self, authority):
        lane = _http2.Lane(_http2.Trust(authority.path))
        with socket.create_server(("127.0.0.1", 0)) as listener:
            port = listener.getsockname()[1]
            began = time.monotonic()
            call = lane.start(f"https://127.0.0.1:{port}", "/a/b", (), b"", 0.3, True)
            assert time.monotonic() - began < 0.7
            assert (call.end, call.why) == (_http2.LATE, "TLS: timed out")

    def test_a_file_with_no_certificate(self, tmp_path):
        with pytest.raises(OSError, match="nothing.pem"):
            _http2.Trust(str(tmp_path / "nothing.pem"))


class TestUse:
    def test_what_a_call_is_made_of_is_checked(self, lane):
        """No header can end early and begin another."""
        good = ("http://localhost:1", "/a/b", (), b"", 1.0, True)
        for at, bad in (
            (0, "ftp://localhost"),
            (0, "http://"),
            (0, "http://[::1"),
            (0, "https://localhost"),
            (1, "/a\r\nb: c"),
            (2, (("a", "b\nc"),)),
            (2, (("a", "b\0c"),)),
            (2, (("a", "b"),) * 41),
            (4, math.nan),
        ):
            with pytest.raises(ValueError):
                lane.start(*good[:at], bad, *good[at + 1 :])
        for at, bad in ((1, 5), (2, 5), (2, ("ab",)), (3, "text"), (4, "1")):
            with pytest.raises(TypeError):
                lane.start(*good[:at], bad, *good[at + 1 :])
        with pytest.raises(TypeError):
            lane.start(*good[:-1])
        with pytest.raises(TypeError):
            _http2.Lane("no trust")
        assert lane.opened == 0

    def test_a_call_of_another_lane(self, lane):
        with Host(lambda asked: None) as host:
            call = _ask(lane, host)
            with pytest.raises(ValueError, match="another lane"):
                _http2.Lane(None).wait(call, ALL)

    def test_a_signal_is_looked_at_while_waiting(self, lane):
        def ring(*_):
            raise KeyboardInterrupt

        before = signal.signal(signal.SIGALRM, ring)
        try:
            with Host(lambda asked: None) as host:
                call = _ask(lane, host, seconds=20.0)
                began = time.monotonic()
                signal.setitimer(signal.ITIMER_REAL, 0.2)
                with pytest.raises(KeyboardInterrupt):
                    lane.wait(call, ALL)
                assert time.monotonic() - began < 1.5
                assert call.end == _http2.FLYING
        finally:
            signal.signal(signal.SIGALRM, before)

    def test_a_closed_lane_ends_its_calls_and_can_be_used_again(self, lane):
        def script(asked):
            if asked.body != b"never":
                _echo(asked)

        with Host(script) as host:
            call = _ask(lane, host, body=b"never")
            lane.close()
            assert (call.end, call.why) == (_http2.CANCELLED, "the lane was closed")
            assert _answered(lane, host) == [b"asked"]


class TestThreads:
    """One thread uses a lane at a time, and another that does too waits its turn."""

    @staticmethod
    def _script(asked):
        if asked.body == b"slow":
            slowly(asked, 30, 0.01)
        elif asked.body != b"never":
            _echo(asked)

    def test_a_call_read_by_one_while_the_other_asks(self, lane):
        """Each has what its own calls gave, whichever of the two took it in."""
        given = []

        def read(call):
            while call.end == _http2.FLYING:
                lane.wait(call, 0)
                given.extend(call.take())

        with Host(self._script) as host:
            reader = threading.Thread(
                target=read, args=(_ask(lane, host, body=b"slow", whole=False),)
            )
            reader.start()
            for at in range(100):
                assert _answered(lane, host, body=b"%d" % at) == [b"%d" % at]
            reader.join(10)
            assert given == [b"%d" % at for at in range(30)]
            assert lane.opened == 1

    def test_no_use_waits_for_an_answer_that_does_not_come(self, lane):
        """The thread that waits for one leaves the lane to the others all the while."""
        with Host(self._script) as host:
            assert _answered(lane, host) == [b"asked"]
            call = _ask(lane, host, body=b"never", seconds=20.0)
            waiter = threading.Thread(target=lane.wait, args=(call, ALL))
            waiter.start()
            time.sleep(0.05)
            began = time.monotonic()
            for use in (lane.push, call.take, lambda: call.left, lambda: call.headers):
                use()
            assert _answered(lane, host) == [b"asked"]
            assert time.monotonic() - began < 2.0
            assert waiter.is_alive()
            call.cancel()
            waiter.join(2.0)
            assert not waiter.is_alive()
            assert call.end == _http2.CANCELLED

    def test_one_is_given_up_while_the_lane_is_used(self, lane):
        """Without a wait, and its host is told by the thread that uses the lane."""
        with Host(self._script) as host:
            calls = [_ask(lane, host, body=b"never", seconds=20.0) for _ in range(2)]
            waiter = threading.Thread(target=lane.wait, args=(calls[0], ALL))
            waiter.start()
            time.sleep(0.05)
            began = time.monotonic()
            calls[1].cancel()
            assert time.monotonic() - began < 0.05
            while calls[1].end == _http2.FLYING and time.monotonic() - began < 2.0:
                time.sleep(0.01)
            assert calls[1].end == _http2.CANCELLED
            assert calls[0].end == _http2.FLYING
            while not host.dropped and time.monotonic() - began < 2.0:
                time.sleep(0.01)
            assert host.dropped == [host.asked[1].stream]
            calls[0].cancel()
            waiter.join(2.0)
            assert calls[0].end == _http2.CANCELLED

    def test_many_at_once(self, lane):
        """Calls made, read, given up and let go of by threads at will."""
        failed = []

        def ask(host, at):
            try:
                for turn in range(60):
                    body = b"%d-%d" % (at, turn)
                    call = _ask(lane, host, body=body, whole=turn % 2 == 0)
                    if turn % 5 == 0:
                        call.cancel()
                        continue
                    lane.wait(call, ALL)
                    if (call.end, call.take()) != (_http2.ANSWERED, [body]):
                        failed.append((body, call.end, call.why))
            except Exception as error:  # pylint: disable=broad-exception-caught
                failed.append(error)

        with Host(self._script) as host:
            threads = [threading.Thread(target=ask, args=(host, at)) for at in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(30)
            assert not failed
            assert not any(thread.is_alive() for thread in threads)
            assert lane.opened == 1


class TestGarbled:
    """Whatever a host sends, each call ends in its time and later ones go on."""

    @pytest.mark.parametrize("seed", range(int(os.environ.get("GARBLED", "12"))))
    def test_answers_changed_and_cut_at_random(self, lane, seed):
        chance = random.Random(seed)

        def script(asked):
            if asked.body == b"whole":
                _echo(asked)
                return
            given = bytearray(
                answer(asked.stream, asked.body, b"", bytes(3000), said="why")
            )
            for _ in range(chance.randrange(4)):
                given[chance.randrange(len(given))] = chance.randrange(256)
            for _ in range(chance.randrange(3)):
                at = chance.randrange(len(given))
                given[at:at] = chance.randbytes(chance.randrange(1, 40))
            end = chance.choice([len(given), chance.randrange(len(given))])
            asked.send(bytes(given[:end]))
            if chance.random() < 0.3:
                asked.close()

        with Host(script) as host:
            for _ in range(25):
                whole = chance.random() < 0.5
                call = _ask(lane, host, seconds=0.05, whole=whole)
                while call.end == _http2.FLYING:
                    lane.wait(call, chance.choice([0, 1000, ALL]))
                    try:
                        call.take()
                    except ValueError:  # a message told to be compressed
                        call.cancel()
                assert all(isinstance(value, bytes) for _, value in call.headers)
                assert isinstance(call.why, str) and call.left >= 0
            time.sleep(0.1)  # what its host did last is on its way still
            assert _answered(lane, host, body=b"whole") == [b"whole"]


class TestKeepsNothing:
    def test_no_file_and_no_memory_is_kept(self):
        """However calls end, and however they are let go of."""

        def script(asked):
            if asked.body == b"close":
                asked.close()
            elif asked.body == b"reset":
                asked.send(reset(asked.stream, 2))
            elif asked.body != b"never":
                asked.send(answer(asked.stream, bytes(10_000)))

        def round_(host):
            lane = _http2.Lane(None)
            for body in (b"a", b"close", b"reset", b"b", b"never"):
                call = _ask(lane, host, body=body)
                if body == b"never":
                    call.cancel()
                lane.wait(call, ALL)
                call.take()
            lane.close()

        with Host(script) as host:
            for _ in range(20):
                round_(host)
            gc.collect()
            files, held = len(os.listdir("/proc/self/fd")), _resident()
            for _ in range(300):
                round_(host)
                host.links.clear()
                host.asked.clear()
            gc.collect()
            assert len(os.listdir("/proc/self/fd")) <= files + 4
            assert _resident() - held < 30_000_000


def _resident() -> int:
    """The memory this process holds, in bytes."""
    with open("/proc/self/statm", encoding="ascii") as told:
        return int(told.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
