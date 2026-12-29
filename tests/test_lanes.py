# pylint: disable=missing-docstring, protected-access, redefined-outer-name
"""Whose lane is whose, among threads and across a fork."""

import ctypes
import gc
import os
import threading

import pytest

from kvdbclient import lanes
from kvdbclient import overlap

from helpers import run_apart
from http2_host import Authority
from http2_host import Host
from http2_host import answer
from http2_host import data
from http2_host import headers
from http2_host import reset
from http2_host import slowly

pytestmark = pytest.mark.usefixtures("laned")


@pytest.fixture(autouse=True)
def anew(monkeypatch):
    """No lane made before the test, and none of its kept after it."""
    monkeypatch.setattr(lanes, "_LANES", None)


def _echo(asked):
    asked.send(answer(asked.stream, asked.body))


def _ask(host) -> bytes:
    lane = lanes.mine()
    call = lane.start(host.origin, "/a/b", (), b"asked", 5.0, True)
    lane.wait(call, 0)
    (given,) = call.take()
    return given


def test_a_thread_keeps_its_lane_and_leaves_it_to_a_later_one():
    """So threads that come and go make no connection each."""
    with Host(_echo) as host:
        met = []

        def ask():
            assert _ask(host) == _ask(host) == b"asked"
            met.append(lanes.mine())

        for _ in range(4):
            thread = threading.Thread(target=ask)
            thread.start()
            thread.join()
        assert len({id(lane) for lane in met}) == 1
        assert lanes.mine() is lanes.mine() is met[0]
        assert len(host.links) == 1


def test_threads_that_run_at_once_have_one_each():
    with Host(_echo) as host:
        together, given = threading.Barrier(6), []

        def ask():
            together.wait(5)
            given.extend(_ask(host) for _ in range(50))
            together.wait(5)

        threads = [threading.Thread(target=ask) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(20)
        assert given == [b"asked"] * 300
        assert len(host.links) == 6


def test_no_more_lanes_are_kept_than_can_be_of_use(monkeypatch):
    """What the threads of a burst leave is closed past so many."""
    monkeypatch.setattr(lanes._Hold.__del__, "__defaults__", (2,))
    together = threading.Barrier(5)

    def hold():
        lanes.mine()
        together.wait(5)

    threads = [threading.Thread(target=hold) for _ in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)
    gc.collect()
    assert len(lanes._LANES._idle) == 2


def test_a_call_that_outlives_its_thread():
    """It goes on, on the lane that a later thread has by then."""

    def script(asked):
        if asked.body == b"slow":
            slowly(asked, 20, 0.01)
        else:
            _echo(asked)

    with Host(script) as host:
        begun, held = [], threading.Event()

        def begin():
            lane = lanes.mine()
            call = lane.start(host.origin, "/a/b", (), b"slow", 5.0, False)
            lane.push()
            begun.extend((lane, call))

        def ask():
            assert lanes.mine() is begun[0]
            begun.extend(_ask(host) for _ in range(50))
            held.set()

        for target in (begin, ask):
            thread = threading.Thread(target=target)
            thread.start()
            if target is begin:
                thread.join()
        lane, call = begun[:2]
        given = []
        while call.end == lanes._http2.FLYING:
            lane.wait(call, 0)
            given.extend(call.take())
        assert given == [b"%d" % at for at in range(20)]
        assert held.wait(5) and begun[2:] == [b"asked"] * 50
        assert len(host.links) == 1


@pytest.mark.filterwarnings("ignore:This process:DeprecationWarning")
def test_a_child_leaves_its_parent_s_calls_alone():
    """It cannot use them, and what it lets go of ends nothing of its parent's."""
    with Host(lambda asked: slowly(asked, 20, 0.02)) as host:
        lane = lanes.mine()
        call = lane.start(host.origin, "/a/b", (), b"asked", 5.0, False)
        lane.wait(call, 0)
        child = os.fork()
        if child == 0:
            ended = 1
            try:
                call.cancel()
                for use in (lambda: lane.wait(call, 0), call.take, lane.close):
                    with pytest.raises(RuntimeError, match="forked"):
                        use()
                del call, lane, use
                gc.collect()
                ended = 0
            finally:
                os._exit(ended)
        assert os.waitpid(child, 0)[1] == 0
        lane.wait(call, 2**62)
        assert (call.end, len(call.take())) == (lanes._http2.ANSWERED, 20)
        assert not host.dropped


@pytest.mark.parametrize("fork", [os.fork, ctypes.PyDLL(None).fork])
@pytest.mark.filterwarnings("ignore:This process:DeprecationWarning")
def test_a_child_asks_over_connections_of_its_own(fork):
    """Its parent's go on, both ways, whatever the child does and once it has ended. A
    server in C forks its workers with none of Python's hooks run."""
    with Host(_echo) as host:
        held = threading.Event()
        other = threading.Thread(target=lambda: (lanes.mine(), held.wait(10)))
        other.start()
        assert _ask(host) == b"asked"
        # A child with none of those hooks run ends by a signal when it frees an ended
        # thread of its parent's: those that earlier tests left are freed here.
        gc.collect()
        child = fork()
        if child == 0:
            ended = 1
            try:
                gc.collect()
                if _ask(host) == b"asked" and lanes.mine().opened == 1:
                    ended = 0
            finally:
                os._exit(ended)
        assert _ask(host) == b"asked"
        assert os.waitpid(child, 0)[1] == 0
        assert _ask(host) == b"asked"
        assert lanes.mine().opened == 1
        assert len(host.links) == 2
        held.set()
        other.join()


def _file(asked, content: bytes, status: int = 200) -> None:
    """Answers a GET with `content`."""
    asked.send(
        headers(asked.stream, {":status": str(status)})
        + data(asked.stream, content, end=True)
    )


class TestGet:
    """Files asked of a host. It reads no path, so it tells them by the order they come
    in, which is the order they were asked in."""

    @staticmethod
    def _get(host, count: int, seconds: float = 5.0) -> list[lanes.Answer]:
        return lanes.get(host.origin, [f"/{at}" for at in range(count)], (), seconds)

    def test_all_are_asked_before_one_is_answered(self):
        """And answered in any order, each answer the one of its path."""

        def script(asked):
            if asked.number == 3:
                for one in reversed(asked.host.asked):
                    _file(one, b"file %d" % one.number, 199 + one.number)

        with Host(script) as host:
            asked = self._get(host, 3)
            assert not any(one.done() for one in asked)
            assert [one.result() for one in asked] == [
                (200, b"file 1"),
                (201, b"file 2"),
                (202, b"file 3"),
            ]
            assert all(one.done() for one in asked)
            assert len(host.links) == 1

    def test_a_wait_for_one_takes_in_the_others(self):
        content = os.urandom(300_000)
        with Host(lambda asked: _file(asked, content)) as host:
            first, last = self._get(host, 2)
            last.wait()
            assert first.done() and last.done()
            assert first.result() == last.result() == (200, content)

    def test_a_missing_file_s_answer_is_its_status(self):
        with Host(lambda asked: _file(asked, b"no such file", 404)) as host:
            (asked,) = self._get(host, 1)
            assert asked.result() == (404, b"no such file")

    def test_an_answer_cut_short_gives_nothing_of_itself(self):
        """Its host broke it off, or it did not come in time."""

        def script(asked):
            asked.send(
                headers(asked.stream, {":status": "200"}) + data(asked.stream, b"half")
            )
            if asked.number == 1:
                asked.send(reset(asked.stream, 2))

        with Host(script) as host:
            broken, late = self._get(host, 2, 0.3)
            for one in (broken, late):
                with pytest.raises(OSError):
                    one.result()
                assert one.done()

    @pytest.mark.skipif(overlap.greenlet is None, reason="no turns without greenlet")
    def test_who_waits_for_a_file_beside_another_keeps_it_from_nothing(self):
        """The file comes only once the other has asked twice more."""

        def script(asked):
            if asked.number in (2, 3):
                _file(asked, b"%d" % asked.number)
            if asked.number == 3:
                _file(asked.host.asked[0], b"1")

        def wait_for(asked):
            overlap.until(asked)
            return [bytes(one.result()[1]) for one in asked]

        with Host(script) as host:
            with overlap.beside(lambda: wait_for(self._get(host, 1))) as beside:
                for number in (b"2", b"3"):
                    assert wait_for(self._get(host, 1)) == [number]
                    overlap.sent()
                assert beside.result() == [b"1"]


@pytest.mark.parametrize(
    "name", ["KVDB_CONNECTION_PER_THREAD", *lanes._PROXIES, "HTTPS_PROXY"]
)
def test_what_turns_lanes_off(monkeypatch, name):
    assert lanes.usable()
    monkeypatch.setenv(name, "0" if name.startswith("KVDB") else "http://proxy:3128")
    assert not lanes.usable()


def test_none_where_they_are_not_built():
    run_apart(
        "import sys; sys.modules['kvdbclient.lanes._http2'] = None;"
        "from kvdbclient.bigtable import client; from kvdbclient import lanes;"
        "assert lanes._http2 is None and not lanes.usable()"
    )


def test_the_authorities_are_those_of_grpc_s_setting(monkeypatch, tmp_path):
    """Where its file names none, calls go by gRPC, which then takes others."""
    authority = Authority.of(tmp_path)
    monkeypatch.setenv("GRPC_DEFAULT_SSL_ROOTS_FILE_PATH", authority.path)
    monkeypatch.setattr(lanes, "_LANES", None)
    assert lanes.usable()
    with Host(_echo, tls=authority.tls(tmp_path)) as host:
        assert _ask(host) == b"asked"
    monkeypatch.setattr(lanes, "_LANES", None)
    monkeypatch.setenv("GRPC_DEFAULT_SSL_ROOTS_FILE_PATH", str(tmp_path / "none.pem"))
    assert not lanes.usable()


def test_the_authorities_are_a_package_s_own(monkeypatch, tmp_path):
    """So none has to be on the machine, nor where OpenSSL was built to look."""
    monkeypatch.delenv("GRPC_DEFAULT_SSL_ROOTS_FILE_PATH", raising=False)
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "none.pem"))
    monkeypatch.setenv("SSL_CERT_DIR", str(tmp_path))
    monkeypatch.setattr(lanes, "_LANES", None)
    assert lanes.usable()
    stranger = Authority.of(tmp_path)
    with Host(_echo, tls=stranger.tls(tmp_path)) as host:
        lane = lanes.mine()
        call = lane.start(host.origin, "/a/b", (), b"asked", 5.0, True)
        lane.wait(call, 0)
        assert call.end == lanes._http2.UNREACHED
