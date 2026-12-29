"""
Functions that read, run so that their waits for storage overlap, all on the calling
thread.

Each such function gives way as soon as it has sent a request, and goes on with the answer
when its turn comes again. `together` takes several in turn until all are done; one begun
`beside` its caller takes a turn each time the caller has sent a request of its own, and
goes to its end when the caller asks its `result`. Any function that reads through a client
can be passed as it is: only what waits knows of the turns, by `sent`, or by `until` when
it waits for work that takes long, other threads' or a host's. A function run this way can
run others the same way: its turns pass on to them, and it gives way while they wait.

Two functions never compute at once, so none needs a lock. One must read nothing that
another writes, and what it reads of storage must not change meanwhile.

Turns need `greenlet`. Without it, and with a backend that sends no request ahead,
`together` runs its functions one after another and one begun `beside` runs when its result
is asked: the same answers with no overlap.
"""

import contextvars
import functools
import threading
import time
import typing
from collections.abc import Callable, Sequence
from concurrent import futures

try:
    import greenlet
except ImportError:
    greenlet = None

#: How many C frames numpy looks back at from an operation on large arrays, to see
#: whether it may write the result into one of them.
_LOOKED_BACK = 10


class Answer(typing.Protocol):
    """What comes to the thread that waits for it, which takes it in itself."""

    def done(self) -> bool:
        """Whether all of it was taken in."""

    def wait(self) -> None:
        """Take in what comes until it is done."""


#: What is waited for: work of other threads, and answers to this one.
Awaited = Sequence[futures.Future | Answer]


class _Thread(threading.local):
    """Of each thread: `begun`'s list, and the seconds its own code gave to turns."""

    def __init__(self) -> None:
        super().__init__()
        self.begun: list[Begun] = []
        self.lost = 0.0


def begun() -> list["Begun"]:
    """What the calling thread began and has not ended, in the order it was begun."""
    return _THREAD.begun


def _me() -> object:
    """The greenlet that runs, None with no `greenlet`."""
    return None if greenlet is None else greenlet.getcurrent()


def _below(function: Callable[[], object], calls: int = _LOOKED_BACK) -> object:
    """
    What `function` returns, called so many calls through C below this one, each a C frame
    at least. Over a greenlet's first frame lies whatever its thread has left there since
    it began, and a look back that meets it can end the process.
    """
    return functools.partial(_below, function, calls - 1)() if calls else function()


def lost() -> float:
    """Seconds in which what runs had no turn, or gave one on. By how much it grew between
    two readings of a clock is what to leave out of the time between them, for the time
    of what runs alone."""
    return (_running() or _THREAD).lost


class Begun:
    """
    A function begun `beside` its caller. As a context manager it is closed at the end: a
    function not done stops where it waits, its open requests cancelled.
    """

    def __init__(self, function: Callable[[], object]) -> None:
        #: Whether the function has ended.
        self.done = False
        #: The seconds the function's turns took of the calling thread.
        self.seconds = 0.0
        #: The seconds since it began in which it had no turn, or gave one on.
        self.lost = 0.0
        #: What it waits for, no turn doing anything till some of it is done.
        self.awaited: Awaited = ()
        self.caller = _me()
        self._function = function
        self._value: object = None
        self._error: Exception | None = RuntimeError("closed before its end")
        self._turns = None
        if greenlet is not None:
            self._turns = greenlet.greenlet(functools.partial(_below, self._run))
            self._turns.gr_context = contextvars.copy_context()
            begun().append(self)
            self.go_on()

    def __enter__(self) -> "Begun":
        return self

    def __exit__(self, *raised) -> None:
        self.close()

    def result(self) -> object:
        """What the function returns, or raises, once it has gone to its end, whatever
        else its caller began taking turns with it."""
        while not self.done:
            _wait_for([self])
        if self._error is not None:
            raise self._error
        return self._value

    def close(self) -> None:
        """End the function where it waits, unless it is done."""
        if self.done:
            return
        if self._turns is None:
            self.done = True
            return
        self._turns.parent = greenlet.getcurrent()
        self._turns.throw(greenlet.GreenletExit)
        self._ended()

    def ready(self) -> bool:
        """Whether a turn would take the function further."""
        waits = self.awaited and not any(task.done() for task in self.awaited)
        return not (self.done or waits)

    def go_on(self) -> None:
        """One turn, unless it is not `ready`: to the sending of its next request, or, with
        no turns, to its end."""
        if not self.ready():
            return
        giver, began = _running() or _THREAD, time.perf_counter()
        try:
            if self._turns is None:
                self._run()
            else:
                self._turns.parent = greenlet.getcurrent()
                self._turns.switch()
        finally:
            took = time.perf_counter() - began
            self.seconds += took
            giver.lost += took
            self._ended()

    def give_way(self, awaited: Awaited = ()) -> None:
        """Called by the function itself: the turn goes back to whoever gave it, till the
        next one, or the next once some of `awaited`, if any, is done."""
        self.awaited, left = awaited, time.perf_counter()
        self._turns.parent.switch()
        self.awaited = ()
        self.lost += time.perf_counter() - left

    def runs(self) -> bool:
        """Whether this function is the one that runs."""
        return self._turns is not None and self._turns is _me()

    def _run(self) -> None:
        try:
            self._value, self._error = self._function(), None
        except Exception as error:  # pylint: disable=broad-exception-caught
            self._error = error
        finally:
            self.done = True

    def _ended(self) -> None:
        if self.done and self in begun():
            begun().remove(self)


_THREAD = _Thread()


def beside(function: Callable[[], object]) -> Begun:
    """`function` begun beside the caller, up to the sending of its first request."""
    return Begun(function)


def together(*functions: Callable[[], object]) -> list[object]:
    """What each of `functions` returns, in order, their waits overlapped. The first to
    raise, in that order, raises here once all have ended."""
    each = []
    try:
        for function in functions:
            each.append(Begun(function))
        while not all(one.done for one in each):
            _wait_for(each)
        return [one.result() for one in each]
    finally:
        for one in each:
            one.close()


def _running() -> Begun | None:
    """The function begun beside another that runs; None when it is none of them."""
    return next((one for one in begun() if one.runs()), None)


def _wait_for(functions: Sequence[Begun], awaited: Awaited = ()) -> None:
    """
    What runs waits for `functions`, or for some of `awaited`: each of them, and each
    other it began, takes a turn. It gives way first when it was begun beside another
    itself, as they all wait. When none can go on, nobody takes a turn before the first
    task that lets one is done.
    """
    me = _me()
    others = [one for one in begun() if one.caller is me and one not in functions]
    each, tasks = [*functions, *others], ()
    if not any(one.ready() for one in each):
        tasks = [*awaited, *(task for one in each for task in one.awaited)]
    if (own := _running()) is not None:
        own.give_way(tasks)
    elif tasks:
        _till_some_is_done(tasks)
    for one in each:
        one.go_on()


def _till_some_is_done(tasks: Awaited) -> None:
    """The thread waits, for other threads' work first, as an answer that has come keeps
    till it is taken in; then for the first answer, which takes in the others beside it.
    """
    others = [task for task in tasks if isinstance(task, futures.Future)]
    if others:
        futures.wait(others, return_when=futures.FIRST_COMPLETED)
    else:
        tasks[0].wait()


def sent() -> None:
    """Told by whatever has sent a request and does not wait for its answer yet: a
    function begun beside another gives the turn back, then each function what runs began
    takes one."""
    if not begun():
        return
    if (own := _running()) is not None:
        own.give_way()
    me = _me()
    for one in [one for one in begun() if one.caller is me]:
        one.go_on()


def until(tasks: Awaited) -> None:
    """Told by whatever waits for `tasks`; returns once all are done. Meanwhile a function
    begun beside another takes no turn, and those what runs began itself take the turns
    they can."""
    while left := [task for task in tasks if not task.done()]:
        _wait_for([], left)
