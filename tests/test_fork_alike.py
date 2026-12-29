# pylint: disable=missing-docstring, redefined-outer-name
"""A fork of a fork answers each read as one plain table would that holds the cells its
chain reads as, through the compiled decoder and through the library alone."""

import itertools
import random
from datetime import datetime, timedelta

import numpy as np
import pytest

from kvdbclient import attributes
from kvdbclient import read_scope
from kvdbclient.exceptions import ForkTableError
from kvdbclient.fork.marker import Hop
from kvdbclient.serializers import serialize_uint64
from kvdbclient.utils import to_micros

from helpers import CHILD
from helpers import FORK_BASE
from helpers import PARENT
from helpers import create_fork
from helpers import fork_marker
from helpers import node_ids

pytestmark = [
    pytest.mark.parametrize("backend", ["bigtable"], indirect=True),
    pytest.mark.usefixtures("way"),
]

USER, DURATION = attributes.OperationLogs.UserID, attributes.OperationLogs.Duration
VALUES = {
    PARENT: lambda rng: np.uint64(rng.randrange(1, 4)),
    CHILD: lambda rng: node_ids(
        *(rng.randrange(2**60) for _ in range(rng.randrange(4)))
    ),
    USER: lambda rng: rng.choice(["alice", "bob"]),
    DURATION: lambda rng: np.uint64(rng.randrange(10)),
}
NODES, SECONDS = range(1, 13), range(10)
#: The second a source is read up to, and the second its fork is.
SOURCE_END, FORK_END = 4, 7
#: Of a read's cells: the second they start at, the one they end at, and whether it counts.
WINDOWS = [
    (None, None, False),
    (None, 3, False),
    (None, 3, True),
    (2, None, False),
    (2, 8, True),
    (5, 9, False),
    (8, None, False),
]


def _at(second: int | None) -> datetime | None:
    return None if second is None else FORK_BASE + timedelta(seconds=second)


def _window(start, end, inclusive) -> dict[str, object]:
    return {
        "start_time": _at(start),
        "end_time": _at(end),
        "end_time_inclusive": inclusive,
    }


def _write(client, cells) -> None:
    client.write(
        [
            client.mutate_row(
                serialize_uint64(np.uint64(node)), {column: value}, _at(at)
            )
            for (node, column, at), value in cells.items()
        ]
    )


def _plain(answer):
    """An answer of any read, or the cut of a row, in values that compare."""
    if isinstance(answer, dict):
        return {str(key): _plain(value) for key, value in answer.items()}
    if isinstance(answer, list):
        return [(np.asarray(cell.value).tolist(), cell.timestamp) for cell in answer]
    return answer


@pytest.fixture(scope="module")
def tables(backend):
    """A fork of a fork, and the plain table it reads as: two in five of all cells, each
    table's own, some at a time another table holds one too. Every test reads the same
    ones, and none writes to them."""
    rng = random.Random(1)
    source, plain = backend.client(), backend.client()
    above = Hop(source._table_id, _at(SOURCE_END))
    fork = create_fork(backend, fork_marker(above))
    second = create_fork(
        backend, fork_marker(Hop(fork._table_id, _at(FORK_END)), above)
    )
    read_as = {}
    for client, end in ((source, SOURCE_END), (fork, FORK_END), (second, max(SECONDS))):
        cells = {
            (node, column, at): make(rng)
            for (column, make), node, at in itertools.product(
                VALUES.items(), NODES, SECONDS
            )
            if rng.random() < 0.4
        }
        _write(client, cells)
        read_as |= {cell: value for cell, value in cells.items() if cell[2] <= end}
    _write(plain, read_as)
    return second, plain


ROWS = {
    "ids": {"node_ids": node_ids(*NODES[::-2])},
    "range": {"start_id": np.uint64(2), "end_id": np.uint64(9)},
}
ONE_BY_VALUE = {
    "a user's rows": {"properties": [USER, PARENT], "user_id": "alice"},
    "from a value on": {
        "properties": DURATION,
        "value_from": DURATION.serialize(np.uint64(5)),
    },
}


@pytest.mark.parametrize("rows", ROWS.values(), ids=ROWS)
@pytest.mark.parametrize(
    "asked",
    [
        {"properties": PARENT},
        {"properties": [PARENT, CHILD]},
        {"properties": None},
        *ONE_BY_VALUE.values(),
    ],
    ids=["one column", "two columns", "every column", *ONE_BY_VALUE],
)
@pytest.mark.parametrize(
    "limit",
    [{}, {"latest": True}, {"versions": 2}],
    ids=["every cell", "the newest", "the newest two"],
)
def test_a_read_of_rows_gives_the_same_cells(tables, rows, asked, limit):
    asks = [{**rows, **asked, **limit, **_window(*window)} for window in WINDOWS]
    ours, theirs = (
        [_plain(table.read_nodes(**ask)) for ask in asks] for table in tables
    )
    assert ours == theirs and any(theirs)


@pytest.mark.parametrize("asked", ONE_BY_VALUE.values(), ids=ONE_BY_VALUE)
def test_a_fork_refuses_whole_rows_by_a_value(tables, asked):
    fork, _ = tables
    with pytest.raises(ForkTableError, match="whole rows by a value"):
        fork.read_nodes(node_ids=node_ids(*NODES), whole=True, **asked)


@pytest.mark.parametrize("read_for", [{}, {"versions": 1}, {"versions": 2}])
def test_a_whole_row_is_cut_the_same_or_tells_that_it_cannot_be(tables, read_for):
    fork, plain = tables
    ask = {"node_ids": node_ids(*NODES), "whole": True}
    ours, theirs = fork.read_nodes(**ask, **read_for), plain.read_nodes(**ask)
    assert list(ours) == list(theirs)
    told = set()
    for (node, row), window, columns, latest in itertools.product(
        ours.items(), WINDOWS, (None, {PARENT}, {CHILD, USER}), (False, True)
    ):
        bounds = [to_micros(_at(second)) for second in window[:2]]
        cut = row.cut(columns, *bounds, latest)
        told.add(cut is None)
        if cut is not None:
            assert _plain(cut) == _plain(theirs[node].cut(columns, *bounds, latest))
    assert told == ({False, True} if read_for else {False})


def test_a_whole_row_of_newest_cells_is_cut_as_a_plain_table_s(tables):
    """A cell the fork replaced is not given back by a cut that ends before the newer."""
    ask = {"node_ids": node_ids(*NODES), "whole": True, "latest": True}
    ours, theirs = (table.read_nodes(**ask) for table in tables)
    assert list(ours) == list(theirs) != []
    for (node, row), window in itertools.product(ours.items(), WINDOWS):
        bounds = [to_micros(_at(second)) for second in window[:2]]
        cut = row.cut(None, *bounds, False)
        assert _plain(cut) == _plain(theirs[node].cut(None, *bounds, False))


@pytest.mark.parametrize("latest", [False, True])
@pytest.mark.parametrize("properties", [PARENT, [PARENT, CHILD], None])
def test_a_read_of_one_row_gives_the_same_cells(tables, properties, latest):
    fork, plain = tables
    for node, window in itertools.product((1, 2, 3, 99), WINDOWS):
        ask = {"properties": properties, "latest": latest, **_window(*window)}
        got = _plain(fork.read_node(np.uint64(node), **ask))
        assert got == _plain(plain.read_node(np.uint64(node), **ask)), (node, window)


def test_ids_holding_a_value_are_judged_by_the_newest_cell_of_either_table(tables):
    span = np.uint64(1), np.uint64(12), PARENT
    ours, theirs = (
        [
            table.read_node_ids_holding(*span, np.uint64(value)).tolist()
            for value in (1, 2, 3)
        ]
        for table in tables
    )
    assert ours == theirs and all(theirs)


def test_through_a_read_cache_the_newest_cells_are_the_same(tables):
    fork, plain = tables
    cached = read_scope.CachedClient(fork)
    ids = node_ids(5, 99, 3, 5, 12, 1)
    for start, end, inclusive in WINDOWS + WINDOWS[::-1]:
        ask = {"end_time": _at(end), "end_time_inclusive": inclusive}
        ours, theirs = (
            [
                part.tolist()
                for part in one.read_newest(ids, {PARENT: 1, CHILD: 0}, **ask)
            ]
            for one in (cached, plain)
        )
        assert ours == theirs and theirs[0]
        rows = {"node_ids": ids, "properties": [CHILD, USER], "start_time": _at(start)}
        assert _plain(cached.read_nodes(**rows, **ask)) == _plain(
            plain.read_nodes(**rows, **ask)
        )
    cached.close()
