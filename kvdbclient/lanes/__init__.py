"""
Connections to the hosts that calls go to, each thread its own.

The thread that waits for an answer takes it in itself, `_http2`, so no other thread is
woken for it. A lane, a thread's connections, one a host, is the thread's while it runs
and a later thread's afterwards. A process made by `fork` starts with none.

Whoever waits for one call moves all of the thread's on, so what `overlap` runs beside
each other has its calls answered side by side.

`get` asks a host for files this way. A client's own calls are its backend's to make.
"""

import logging
import os
import threading
from collections.abc import Iterable, Sequence

import certifi

try:
    from . import _http2
except ImportError:  # not built
    _http2 = None

_LOG = logging.getLogger(__name__)
#: The lanes kept for later threads; past so many, one whose thread has ended is closed.
_MOST_IDLE = 32
#: What has gRPC and other clients reach a host through a proxy, which a lane does not.
_PROXIES = ("grpc_proxy", "https_proxy", "http_proxy", "all_proxy")


class _Hold:
    """The lane of the thread that holds this, left to a later thread when it ends."""

    __slots__ = ("lane", "_idle")

    def __init__(self, idle: "list[_http2.Lane]", trust: "_http2.Trust") -> None:
        self._idle = idle
        try:
            self.lane = idle.pop()
        except IndexError:
            self.lane = _http2.Lane(trust)

    # `most` is bound here, as a module is emptied before the last lane is let go of.
    def __del__(self, most: int = _MOST_IDLE) -> None:
        if len(self._idle) < most:
            self._idle.append(self.lane)


class _Lanes:
    """The lanes of a process, `pid`: its threads', and those that ended ones left."""

    def __init__(self) -> None:
        self.pid = os.getpid()
        self._trust = _http2.Trust(
            os.environ.get("GRPC_DEFAULT_SSL_ROOTS_FILE_PATH") or certifi.where()
        )
        self._idle: "list[_http2.Lane]" = []
        self._held = threading.local()

    def mine(self) -> "_http2.Lane":
        """The calling thread's."""
        try:
            return self._held.hold.lane
        except AttributeError:
            self._held.hold = _Hold(self._idle, self._trust)
            return self._held.hold.lane


_LANES: _Lanes | None = None


def _lanes() -> _Lanes:
    """This process's, made when first asked for. A child's copies of its parent's are the
    parent's connections; it is told by its number, as a server that forks its workers in
    C runs none of Python's hooks in them. Of two threads that ask first at once each may
    make some: those made last stay."""
    global _LANES  # pylint: disable=global-statement
    lanes = _LANES
    if lanes is None or lanes.pid != os.getpid():
        lanes = _LANES = _Lanes()
    return lanes


def usable() -> bool:
    """Whether calls can go over lanes: they are built, `KVDB_CONNECTION_PER_THREAD` does
    not turn them off, no proxy stands between this machine and the hosts, and there are
    certificates to check a host's by."""
    if _http2 is None or os.environ.get("KVDB_CONNECTION_PER_THREAD") == "0":
        return False
    named = (*_PROXIES, *(name.upper() for name in _PROXIES))
    if any(os.environ.get(name) for name in named):
        return False
    try:
        _lanes()
    except OSError as error:
        _LOG.warning("calls go over gRPC's connections: %s", error)
        return False
    return True


def mine() -> "_http2.Lane":
    """The calling thread's lane, where they are `usable`."""
    return _lanes().mine()


class Answer:
    """The answer to a request sent over a lane: `overlap` waits for one as for the work
    of other threads."""

    __slots__ = ("_lane", "_call")

    def __init__(self, lane: "_http2.Lane", call: "_http2.Call") -> None:
        self._lane, self._call = lane, call

    def done(self) -> bool:
        """Whether its end was taken in, by a wait for this answer or for another."""
        return self._call.end != _http2.FLYING

    def wait(self) -> None:
        """Take in what comes until it is done."""
        self._lane.wait(self._call, 0)

    def result(self) -> tuple[int, memoryview]:
        """Its HTTP status and its content, waited for. Raises OSError for one that did not
        come to its end, of which no part is given."""
        self.wait()
        if self._call.end != _http2.ANSWERED:
            raise OSError(self._call.why or "no answer in time")
        return self._call.http, memoryview(self._call)


def get(
    origin: str,
    paths: Iterable[str],
    headers: Sequence[tuple[str, str]],
    seconds: float,
) -> list[Answer]:
    """The answer to a GET of each of `paths`, all sent to `origin` at once over the calling
    thread's lane, where they are `usable`. An answer has `seconds` to come to its end.
    """
    lane = mine()
    asked = [lane.start(origin, path, headers, None, seconds, True) for path in paths]
    lane.push()
    return [Answer(lane, call) for call in asked]
