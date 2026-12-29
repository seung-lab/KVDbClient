# pylint: disable=missing-docstring, protected-access
from datetime import datetime, timedelta, timezone

import pytest

from kvdbclient import attributes
from kvdbclient.base import OPERATION_ROWS
from kvdbclient.fork import safe_time

from helpers import write_log

LOGS = attributes.OperationLogs
LONGEST_EDIT = timedelta(minutes=21)
#: Old enough that every edit before it has logged CREATED, young enough to be searched.
SETTLED = timedelta(minutes=2)
#: The first row that counts operations, the next, and the last.
ROWS = [OPERATION_ROWS[number] for number in (0, 1, 256)]


@pytest.fixture
def row():
    """The row whose op ids the edits of a test carry."""
    return ROWS[1]


#: For a test with edits in the other rows too, whose answer rests on each being read.
by_each_row = pytest.mark.parametrize("row", ROWS, ids=lambda row: f"row_{row.number}")


def _now():
    # Bigtable keeps millisecond timestamps, so test times stay on whole seconds.
    return datetime.now(timezone.utc).replace(microsecond=0)


def _edit(client, row, op_time, status=LOGS.StatusCodes.CREATED):
    """An edit logged at `op_time` under an id that `row` issued; its id."""
    [op_id] = client._count_operations(row, 1)
    write_log(client, op_id, op_time=op_time, status=status)
    return op_id


def _beside(client, row, op_time):
    """An edit finished at `op_time` in each of `ROWS` but `row`."""
    for other in ROWS:
        if other != row:
            _edit(client, other, op_time, LOGS.StatusCodes.SUCCESS)


def _safe(client, requested, wait=False):
    return safe_time.safe_time(client, requested, LONGEST_EDIT, wait=wait)


def _frozen(monkeypatch, now) -> list[float]:
    """Holds safe_time's clock at `now`, each sleep moving it on; the sleeps, in order."""
    clock, sleeps = [now], []

    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += timedelta(seconds=seconds)

    monkeypatch.setattr(safe_time, "get_valid_timestamp", lambda _: clock[0])
    monkeypatch.setattr(safe_time.time, "sleep", sleep)
    return sleeps


@pytest.mark.parametrize(
    "status",
    [
        LOGS.StatusCodes.SUCCESS,
        LOGS.StatusCodes.EXCEPTION,
        LOGS.StatusCodes.WRITE_FAILED,
    ],
    ids=["success", "exception", "write_failed"],
)
def test_with_every_edit_finished_the_request_stands(client, row, status):
    requested = _now() - SETTLED
    _edit(client, row, requested - timedelta(minutes=1), status)
    assert _safe(client, requested) == requested


@pytest.mark.parametrize(
    "status",
    [LOGS.StatusCodes.CREATED, LOGS.StatusCodes.WRITE_STARTED, None],
    ids=["created", "write_started", "no_status"],
)
@by_each_row
def test_it_steps_a_tick_below_an_unfinished_edit(client, row, status):
    requested = _now() - SETTLED
    began = requested - timedelta(minutes=1)
    _edit(client, row, began, status)
    _beside(client, row, requested)
    assert _safe(client, requested) == began - safe_time.TICK


@pytest.mark.parametrize(
    "offset",
    [timedelta(minutes=1), -LONGEST_EDIT - timedelta(minutes=1)],
    ids=["after_the_request", "older_than_the_longest_edit"],
)
def test_an_edit_that_cannot_write_below_the_request_is_ignored(client, row, offset):
    requested = _now() - timedelta(minutes=5)
    _edit(client, row, requested + offset)
    assert _safe(client, requested) == requested


def test_a_request_older_than_the_longest_edit_reads_no_op_log(
    client, row, monkeypatch
):
    requested = _now() - LONGEST_EDIT - timedelta(minutes=1)
    _edit(client, row, requested - timedelta(minutes=1))
    monkeypatch.setattr(client, "read_log_entries", lambda **_: pytest.fail("read"))
    assert _safe(client, requested) == requested


def test_the_walk_runs_from_the_newest_id_past_later_edits_and_id_gaps(
    client, row, monkeypatch
):
    monkeypatch.setattr(safe_time, "PAGE", 2)
    requested = _now() - timedelta(minutes=5)
    began = requested - timedelta(minutes=1)
    _edit(client, row, began)
    for seconds in (10, 20):
        client._count_operations(row, 2)
        later = requested + timedelta(seconds=seconds)
        _edit(client, row, later, LOGS.StatusCodes.SUCCESS)
    assert _safe(client, requested) == began - safe_time.TICK


@by_each_row
def test_an_old_edit_ends_the_walk_of_its_own_row_alone(client, row, monkeypatch):
    monkeypatch.setattr(safe_time, "PAGE", 3)
    requested = _now() - SETTLED
    began = requested - timedelta(minutes=1)
    _edit(client, row, began)
    for _ in range(4):
        _edit(client, row, requested, LOGS.StatusCodes.SUCCESS)
    _beside(client, row, requested - LONGEST_EDIT - timedelta(minutes=5))
    assert _safe(client, requested) == began - safe_time.TICK


def test_each_read_covers_twice_as_many_ids_as_the_one_before(client, row, monkeypatch):
    monkeypatch.setattr(safe_time, "PAGE", 1)
    requested = _now() - SETTLED
    for _ in range(7):
        _edit(client, row, requested, LOGS.StatusCodes.SUCCESS)
    asked, read = [], client.read_log_entries
    monkeypatch.setattr(
        client,
        "read_log_entries",
        lambda **query: asked.append(len(query["operation_ids"])) or read(**query),
    )
    assert _safe(client, requested) == requested
    assert asked == [1, 2, 4]


def test_no_log_below_an_edit_older_than_the_window_is_read(client, row, monkeypatch):
    monkeypatch.setattr(safe_time, "PAGE", 1)
    requested = _now() - SETTLED
    _edit(client, row, requested - timedelta(minutes=1))
    old = requested - LONGEST_EDIT - timedelta(minutes=5)
    _edit(client, row, old, LOGS.StatusCodes.SUCCESS)
    assert _safe(client, requested) == requested


def test_a_request_newer_than_the_settle_steps_back_to_it(client, monkeypatch):
    now = _now()
    _frozen(monkeypatch, now)
    assert _safe(client, now) == now - safe_time.SETTLE


def test_waiting_lets_a_new_request_settle_first(client, monkeypatch):
    now = _now()
    sleeps = _frozen(monkeypatch, now)
    assert _safe(client, now, wait=True) == now
    assert sleeps == [safe_time.SETTLE.total_seconds()]


def test_waiting_lets_a_young_edit_finish_first(client, row, monkeypatch):
    requested = _now() - SETTLED
    began = requested - timedelta(minutes=1)
    op_id = _edit(client, row, began)
    sleeps = []

    def finish(seconds):
        sleeps.append(seconds)
        write_log(client, op_id, op_time=began, status=LOGS.StatusCodes.SUCCESS)

    monkeypatch.setattr(safe_time.time, "sleep", finish)
    assert _safe(client, requested, wait=True) == requested
    assert sleeps == [safe_time.POLL.total_seconds()]
