# pylint: disable=missing-docstring, protected-access, redefined-outer-name
"""Functions run together, or beside their caller, end as they do alone, their waits for
storage overlapped."""

import contextvars
import threading
import time
from concurrent import futures
from concurrent.futures import Future

import numpy as np
import pytest

from kvdbclient import attributes, overlap
from kvdbclient.serializers import serialize_uint64_batch

from helpers import run_apart
from local_bigtable import PATIENCE_S, LocalBigtable, chunk, response

PARENT = attributes.Hierarchy.Parent


@pytest.fixture(params=["turns", "no greenlet"])
def turns(request, monkeypatch) -> bool:
    """Whether functions take turns: with `greenlet`, or as where it is not installed."""
    if request.param == "no greenlet":
        monkeypatch.setattr(overlap, "greenlet", None)
    return request.param == "turns"


@pytest.fixture
def clock(monkeypatch) -> list[int]:
    """The clock everything reads, moved by hand: its one entry, in seconds."""
    now = [0]
    monkeypatch.setattr(time, "perf_counter", lambda: now[0])
    return now


class _Log(list):
    """What each function did, in order: a read's sending and its rows' taking."""

    def reader(self, name: str, reads: int, ends=None):
        """A function of `reads` reads that returns its name, or raises `ends`."""

        def read_all():
            for at in range(reads):
                self.append(f"{name}{at} sent")
                overlap.sent()
                self.append(f"{name}{at} rows")
            if ends is not None:
                raise ends
            return name

        return read_all


def test_where_greenlet_is_not_installed_functions_run_all_the_same():
    run_apart(
        "import sys; sys.modules['greenlet'] = None;"
        "from kvdbclient import overlap; assert overlap.greenlet is None;"
        "assert overlap.together(int, str) == [0, '']"
    )


#: Functions begun some C calls deep take `~` of a large array, for which numpy looks back
#: up the stack, once their caller's stack has held digits over their first frame.
_LOOKS_BACK = """
import ctypes
import numpy as np
from kvdbclient import overlap

marks, libc = np.zeros(1 << 19, dtype=bool), ctypes.CDLL(None)

def through(calls, function):
    if calls == 0:
        return function()
    return next(map(lambda _: through(calls - 1, function), (0,)))

def looks_back():
    overlap._running().give_way()
    return bool((~(marks | marks)).all())

for deep in range(1, 9):
    for over in range(deep):
        begun = through(deep, lambda: overlap.beside(looks_back))
        through(over, lambda: libc.snprintf(None, 0, b"%.990d", 1))
        assert begun.result()
"""


def test_numpy_s_look_back_stays_within_a_function_beside_another():
    """Where it leaves the function's own frames it takes the digits for an address, and
    the process ends."""
    run_apart(_LOOKS_BACK)


def test_together_gives_each_function_s_own_value_in_order(turns):
    log = _Log()
    functions = [log.reader("a", 3), log.reader("b", 0), log.reader("c", 1)]
    assert overlap.together(*functions) == ["a", "b", "c"]
    assert overlap.together() == []
    if turns:
        assert log[:4] == ["a0 sent", "c0 sent", "a0 rows", "a1 sent"]
        assert log[4] == "c0 rows"
    else:
        assert log == [
            *(f"a{at} {what}" for at in range(3) for what in ("sent", "rows")),
            "c0 sent",
            "c0 rows",
        ]
    assert overlap.begun() == []


def test_one_beside_goes_on_at_each_read_of_its_caller(turns):
    log = _Log()
    beside = overlap.beside(log.reader("w", 3))
    assert log == (["w0 sent"] if turns else [])
    log.reader("me", 1)()
    if turns:
        assert log == ["w0 sent", "me0 sent", "w0 rows", "w1 sent", "me0 rows"]
    assert not beside.done
    assert beside.result() == beside.result() == "w"
    assert beside.done and overlap.begun() == []
    assert sorted(log)[2:] == [
        f"w{at} {what}" for at in range(3) for what in ("rows", "sent")
    ]


def test_an_error_is_raised_where_the_result_is_asked_and_nowhere_else(turns):
    log = _Log()
    beside = overlap.beside(log.reader("w", 1, ends=KeyError("lost")))
    log.reader("me", 3)()
    for _ in range(2):
        with pytest.raises(KeyError, match="lost"):
            beside.result()
    with pytest.raises(KeyError, match="first"):
        overlap.together(
            log.reader("a", 2),
            log.reader("b", 3, ends=KeyError("first")),
            log.reader("c", 1, ends=KeyError("second")),
            log.reader("d", 4),
        )
    assert "d3 rows" in log or not turns
    assert overlap.begun() == []


def test_the_others_take_turns_while_the_result_of_one_is_waited_for(turns):
    log = _Log()
    first, second = overlap.beside(log.reader("a", 3)), overlap.beside(
        log.reader("b", 2)
    )
    assert first.result() == "a"
    if turns:
        assert log == [
            *("a0 sent", "b0 sent", "a0 rows", "a1 sent", "b0 rows", "b1 sent"),
            *("a1 rows", "a2 sent", "b1 rows", "a2 rows"),
        ]
        assert second.done
    assert second.result() == "b" and overlap.begun() == []


def test_a_result_asked_inside_a_function_lets_its_caller_go_on():
    """The function gives way while the one it began waits, as at a wait of its own; the
    turns of what its caller began are the caller's to give."""
    log = _Log()

    def outer():
        with overlap.beside(log.reader("in", 2)) as inner:
            return inner.result()

    beside, other = overlap.beside(log.reader("w", 2)), overlap.beside(outer)
    assert log == ["w0 sent", "in0 sent"]
    log.reader("me", 1)()
    assert log[2:] == [
        *("me0 sent", "w0 rows", "w1 sent", "in0 rows", "in1 sent", "me0 rows"),
    ]
    assert other.result() == "in" and beside.result() == "w"
    assert overlap.begun() == []


class _Answer:
    """An answer that comes to the thread: a wait for it has it, and each of `beside` it."""

    def __init__(self, log: _Log, name: str, *beside: "_Answer") -> None:
        self._log, self._name, self._beside, self.there = log, name, beside, False

    def done(self) -> bool:
        return self.there

    def wait(self) -> None:
        self._log.append(f"{self._name} taken in")
        for one in (self, *self._beside):
            one.there = True


class TestUntil:
    """Waiting for work that other threads do, here futures the test ends itself, and for
    answers that the waiting thread takes in."""

    @staticmethod
    def _waiting(log: _Log, name: str, *tasks: Future):
        def wait():
            log.append(f"{name} waits")
            overlap.until(tasks)
            log.append(f"{name} has it")
            return name

        return wait

    def test_a_function_beside_takes_no_turn_till_all_it_waits_for_is_there(self):
        """One that yields once and then waits outright keeps its caller from sending the
        reads that follow."""
        log, tasks = _Log(), (Future(), Future())
        beside = overlap.beside(self._waiting(log, "w", *tasks))
        log.reader("me", 2)()
        tasks[1].set_result(None)
        log.reader("me", 1)()
        assert log == ["w waits", *_in_turn("me", 2), *_in_turn("me", 1)]
        tasks[0].set_result(None)
        overlap.sent()
        assert log[-1] == "w has it" and beside.result() == "w"

    def test_a_caller_that_waits_gives_turns_till_it_has_what_it_waits_for(self):
        log, task = _Log(), Future()
        beside = overlap.beside(log.reader("w", 4))

        def ends_it():
            log.reader("e", 2)()
            task.set_result(None)

        with overlap.beside(ends_it):
            self._waiting(log, "me", task)()
        assert "w2 sent" in log and "w3 sent" not in log and not beside.done
        assert log[-1] == "me has it" and beside.result() == "w"

    def test_when_each_waits_the_thread_does_too(self, monkeypatch):
        """No turn is given over and over to one that can do nothing with it."""
        log, mine, its = _Log(), Future(), Future()
        waits, wait = [], futures.wait

        def ending(tasks, return_when):
            """Whatever is waited for ends once the thread waits for it: its, then mine."""
            waits.append(set(tasks))
            (its if len(waits) == 1 else mine).set_result(None)
            return wait(tasks, timeout=PATIENCE_S, return_when=return_when)

        monkeypatch.setattr(overlap.futures, "wait", ending)
        beside = overlap.beside(self._waiting(log, "w", its))
        self._waiting(log, "me", mine)()
        assert waits == [{mine, its}, {mine}]
        assert log == ["w waits", "me waits", "w has it", "me has it"]
        assert beside.done

    def test_an_answer_keeps_nobody_from_going_on(self):
        """It is waited for once no function can do anything, and first by who runs."""
        log = _Log()
        mine, its = _Answer(log, "mine"), _Answer(log, "its")
        beside = overlap.beside(self._waiting(log, "w", its))
        log.reader("me", 2)()
        assert log == ["w waits", *_in_turn("me", 2)]
        with overlap.beside(log.reader("r", 1)):
            self._waiting(log, "me", mine)()
        assert log[5:] == [
            *("r0 sent", "me waits", "r0 rows"),
            *("mine taken in", "me has it"),
        ]
        assert beside.result() == "w" and log[-2:] == ["its taken in", "w has it"]

    def test_an_answer_taken_in_with_another_is_not_waited_for(self):
        log = _Log()
        its = _Answer(log, "its")
        beside = overlap.beside(self._waiting(log, "w", its))
        self._waiting(log, "me", _Answer(log, "mine", its), its)()
        assert "its taken in" not in log and beside.result() == "w"

    def test_the_work_of_others_is_waited_for_before_an_answer(self, monkeypatch):
        """The answer keeps meanwhile, and what the work was for goes on at its end."""
        log, task = _Log(), Future()

        def ending(tasks, return_when):
            assert list(tasks) == [task] and return_when == futures.FIRST_COMPLETED
            log.append("work ends")
            task.set_result(None)

        monkeypatch.setattr(overlap.futures, "wait", ending)
        beside = overlap.beside(self._waiting(log, "w", task))
        self._waiting(log, "me", _Answer(log, "mine"))()
        assert beside.done and log == [
            *("w waits", "me waits", "work ends", "w has it"),
            *("mine taken in", "me has it"),
        ]

    def test_a_result_waits_for_what_its_function_waits_for(self, turns):
        log, task = _Log(), Future()
        beside = overlap.beside(self._waiting(log, "w", task))
        assert log == (["w waits"] if turns else [])
        ended = threading.Timer(0.05, task.set_result, [None])
        ended.start()
        assert beside.result() == "w" and log == ["w waits", "w has it"]
        assert overlap.begun() == []

    def test_one_function_s_wait_inside_another_holds_up_neither_s_caller(self):
        """The inner one's result asked by a function itself begun beside a caller."""
        log, task = _Log(), Future()

        def outer():
            with overlap.beside(self._waiting(log, "in", task)) as inner:
                return inner.result()

        beside = overlap.beside(outer)
        log.reader("me", 2)()
        assert log == ["in waits", *_in_turn("me", 2)]
        task.set_result(None)
        assert beside.result() == "in" and overlap.begun() == []

    def test_one_closed_as_it_waits_leaves(self):
        log, task = _Log(), Future()
        with overlap.beside(self._waiting(log, "w", task)):
            pass
        task.set_result(None)
        overlap.sent()
        assert log == ["w waits"] and overlap.begun() == []


def _in_turn(name: str, reads: int) -> list[str]:
    """What `reads` reads of one function leave in a log when no other's come between."""
    return [f"{name}{at} {what}" for at in range(reads) for what in ("sent", "rows")]


def test_it_tells_the_seconds_of_its_own_turns(turns, clock):
    def slow():
        clock[0] += 1
        overlap.sent()
        clock[0] += 2

    beside = overlap.beside(slow)
    clock[0] += 10
    beside.result()
    assert beside.seconds == 3


def test_what_ends_the_program_reaches_whoever_gave_the_turn():
    def interrupted():
        overlap.sent()
        raise KeyboardInterrupt

    beside = overlap.beside(interrupted)
    with pytest.raises(KeyboardInterrupt):
        overlap.sent()
    assert beside.done and overlap.begun() == []
    with pytest.raises(RuntimeError, match="closed before its end"):
        beside.result()


def test_a_function_beside_another_can_run_its_own_together(turns):
    log = _Log()

    def outer():
        inner = overlap.together(log.reader("a", 2), log.reader("b", 3))
        return [*inner, log.reader("o", 1)()]

    beside = overlap.beside(outer)
    if turns:
        assert log == ["a0 sent", "b0 sent"]
    log.reader("me", 9)()
    if turns:
        first = ["me0 sent", "a0 rows", "a1 sent", "b0 rows", "b1 sent", "me0 rows"]
        assert log[2:8] == first
        assert log.index("o0 sent") < log.index("me4 rows") and beside.done
    assert beside.result() == ["a", "b", "o"]
    assert overlap.begun() == []


def test_what_its_caller_began_takes_turns_while_functions_run_together(turns):
    log = _Log()
    beside = overlap.beside(log.reader("w", 2))
    assert overlap.together(log.reader("a", 2), log.reader("b", 3)) == ["a", "b"]
    if turns:
        assert log[:3] == ["w0 sent", "a0 sent", "b0 sent"] and beside.done
        assert log[3:9] == [
            *("a0 rows", "a1 sent", "b0 rows", "b1 sent", "w0 rows", "w1 sent"),
        ]
    assert beside.result() == "w" and overlap.begun() == []


def test_functions_run_together_end_with_the_one_that_runs_them():
    """Each left where it waits would hold its request open, and its thread's place."""
    log = _Log()

    def outer():
        return overlap.together(log.reader("a", 3), log.reader("b", 3))

    with overlap.beside(outer):
        assert len(overlap.begun()) == 3
    assert overlap.begun() == [] and log == ["a0 sent", "b0 sent"]


def test_what_is_lost_to_others_turns_leaves_each_its_own_seconds(clock):
    """What runs beside, its caller, and one begun inside it each time their own code."""
    spent = {}

    def timed(name, *steps):
        def run():
            began = time.perf_counter() - overlap.lost()
            for step in steps:
                step()
            spent[name] = time.perf_counter() - overlap.lost() - began

        return run

    def takes(seconds):
        def step():
            clock[0] += seconds

        return step

    inner = timed("inner", takes(1), overlap.sent, takes(2))
    outer = timed("outer", takes(10), lambda: overlap.together(inner), takes(20))

    def beside_it():
        with overlap.beside(outer) as beside:
            clock[0] += 100
            beside.result()

    timed("me", beside_it)()
    assert spent == {"me": 100, "outer": 30, "inner": 3}


def test_one_closed_before_its_end_stops_where_it_waits(turns):
    """Where functions take no turns, one closed before its result was asked never ran."""
    log = _Log()

    def read():
        try:
            return log.reader("w", 5)()
        finally:
            log.append("left")

    with overlap.beside(read) as beside:
        log.reader("me", 1)()
    if turns:
        assert log == ["w0 sent", "me0 sent", "w0 rows", "w1 sent", "me0 rows", "left"]
    else:
        assert log == ["me0 sent", "me0 rows"]
    assert beside.done and overlap.begun() == []
    log.reader("me", 2)()
    with pytest.raises(RuntimeError, match="closed before its end"):
        beside.result()


def test_a_function_has_its_caller_s_context_and_its_thread_s_turns_alone():
    asked = contextvars.ContextVar("asked", default="nothing")
    asked.set("as the caller")
    log, seen = _Log(), []

    def read():
        seen.append((asked.get(), threading.get_ident()))
        asked.set("the function's own")
        return log.reader("w", 2)()

    beside = overlap.beside(read)
    elsewhere = threading.Thread(target=log.reader("other", 2))
    elsewhere.start()
    elsewhere.join()
    assert "w0 rows" not in log
    assert beside.result() == "w"
    assert seen == [("as the caller", threading.get_ident())]
    assert asked.get() == "as the caller"


# Over a client.


@pytest.fixture(scope="module")
def server():
    server = LocalBigtable()
    yield server
    server.stop()


def _keys(first: int, size: int) -> list[bytes]:
    return serialize_uint64_batch(np.arange(first, first + size, dtype=np.uint64))


def _every_row(asked, _context):
    for key in asked.keys:
        value = PARENT.serialize(np.uint64(int(key)))
        yield response(
            chunk(key, PARENT, value, 1_700_000_000_000_000, commit_row=True)
        )


@pytest.mark.usefixtures("decoder")
def test_reads_of_functions_run_together_are_open_at_once(server, monkeypatch):
    """The server answers a level only once a request of each function has reached it."""
    client, met = server.client(monkeypatch), threading.Barrier(2, timeout=PATIENCE_S)

    def once_both_ask(asked, context):
        met.wait()
        yield from _every_row(asked, context)

    server.begin(once_both_ask)

    def climb(first):
        return [list(client._read(row_keys=_keys(first + at, 2))) for at in range(4)]

    got = overlap.together(lambda: climb(10), lambda: climb(50))
    assert got == [[_keys(first + at, 2) for at in range(4)] for first in (10, 50)]
    assert server.most_open == 2


@pytest.mark.usefixtures("decoder")
def test_a_function_closed_midway_ends_its_open_request(server, monkeypatch):
    client = server.client(monkeypatch)
    begun, over = threading.Event(), threading.Event()

    def never(_asked, context):
        context.add_callback(over.set)
        begun.set()
        over.wait(PATIENCE_S)
        yield from ()

    server.begin(never)
    with overlap.beside(lambda: client._read(row_keys=_keys(1, 2))):
        assert begun.wait(PATIENCE_S)
        assert not over.is_set()
    assert over.wait(PATIENCE_S)


def test_both_ways_of_reading_answer_alike_together(server, way, monkeypatch):
    """Through the library alone nothing overlaps, and nothing else changes."""
    del way
    client = server.client(monkeypatch)
    server.begin(_every_row)
    got = overlap.together(
        *(lambda at=at: list(client._read(row_keys=_keys(at, 70))) for at in (1, 200))
    )
    assert got == [_keys(1, 70), _keys(200, 70)]
