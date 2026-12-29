"""The newest fork point at or before a request below which no edit still writes."""

import time
import typing
from datetime import datetime, timedelta

import numpy as np

from .. import attributes
from ..base import OperationRow
from ..utils import TICK
from ..utils import get_valid_timestamp

_LOGS = attributes.OperationLogs
#: Statuses after which an edit writes nothing; any other, or none, may still write.
FINISHED = frozenset(
    {
        _LOGS.StatusCodes.SUCCESS.value,
        _LOGS.StatusCodes.EXCEPTION.value,
        _LOGS.StatusCodes.WRITE_FAILED.value,
    }
)
#: How many op ids the first read of the op log covers, over all rows; each read after
#: it covers twice as many as the one before.
PAGE = 1000
#: How long a waiting search sleeps between reads.
POLL = timedelta(seconds=10)
#: The longest an edit takes from its op id to its CREATED log; until then it is unseen.
SETTLE = timedelta(minutes=1)


class Edit(typing.NamedTuple):
    """One logged edit: its op time and newest status."""

    op_time: datetime
    status: typing.Optional[int]

    @property
    def unfinished(self) -> bool:
        return self.status not in FINISHED


def _read(
    client, ids: dict[OperationRow, np.ndarray]
) -> dict[OperationRow, list[Edit]]:
    """The edits logged under each row's op ids `ids`, by one read."""
    fields = [_LOGS.Status, _LOGS.OperationTimeStamp, _LOGS.RootID]
    asked = np.concatenate(list(ids.values()))
    logs = client.read_log_entries(operation_ids=asked, properties=fields)
    return {
        row: [
            Edit(logs[one]["timestamp"], logs[one].get(_LOGS.Status))
            for one in its
            if one in logs
        ]
        for row, its in ids.items()
    }


def _still_writing(client, settled: datetime, floor: datetime) -> list[datetime]:
    """Op times from `floor` to `settled` of edits not yet finished.

    Edits older than `floor` have finished or died. Op logs are read back from the
    newest id of each row that counts them, all rows at once, and an edit older than
    `floor` by `SETTLE` ends its row's walk: every lower id of the row was handed out
    earlier, so its edit began before `floor`.
    """
    if settled < floor:
        return []
    left, page, found = client.operation_counts(), PAGE, []
    while left:
        each = max(1, page // len(left))
        lows = {row: max(1, high - each + 1) for row, high in left.items()}
        edits = _read(client, {row: row.ids(lows[row], left[row]) for row in left})
        found += [
            e.op_time
            for its in edits.values()
            for e in its
            if e.unfinished and floor <= e.op_time <= settled
        ]
        left = {
            row: lows[row] - 1
            for row, its in edits.items()
            if lows[row] > 1 and all(e.op_time >= floor - SETTLE for e in its)
        }
        page *= 2
    return found


def safe_time(
    client, requested: datetime, longest_edit: timedelta, wait: bool = False
) -> datetime:
    """The newest point at or before `requested` below which no edit still writes.

    An edit is unseen until it logs CREATED, so a request newer than `SETTLE` steps
    back to that age, or with `wait` waits until it is that old. Edits older than
    `longest_edit` have finished or died; the point steps a tick below each younger
    one still unfinished, and with `wait` lets those finish first.
    """
    while True:
        now = get_valid_timestamp(None)
        if wait and requested > now - SETTLE:
            time.sleep((requested + SETTLE - now).total_seconds())
            continue
        settled = min(requested, now - SETTLE)
        writing = _still_writing(client, settled, now - longest_edit)
        if not (wait and writing):
            return min([settled, *(t - TICK for t in writing)])
        time.sleep(POLL.total_seconds())
