# pylint: disable=missing-docstring, protected-access, redefined-outer-name
"""The compiled row decoder reads every stream as the Bigtable library does, and its rows
answer a cut as the library path's do."""

import importlib
import itertools
import logging
import os
import random
import shutil
import subprocess
import sys
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
import zstandard as zstd
from google.cloud.bigtable import data
from google.cloud.bigtable.data._sync_autogen._read_rows import _ReadRowsOperation
from google.cloud.bigtable.data.exceptions import InvalidChunk

from kvdbclient import attributes
from kvdbclient import read_scope
from kvdbclient.bigtable import client as bigtable_client
from kvdbclient.bigtable import rowdecode
from kvdbclient.bigtable.rowdecode import newest_cells
from kvdbclient.rows import Cell
from kvdbclient.rows import WholeRow
from kvdbclient.serializers import Reader
from kvdbclient.utils import from_micros

from helpers import CHILD
from helpers import ROOT
from helpers import node_ids
from helpers import run_apart
from helpers import write_node
from local_bigtable import LocalBigtable
from local_bigtable import chunk
from local_bigtable import response

rows = bigtable_client._rows
native = pytest.mark.usefixtures("decoder")
BIGTABLE = pytest.mark.parametrize("backend", ["bigtable"], indirect=True)
PARENT = attributes.Hierarchy.Parent
USER = attributes.OperationLogs.UserID
META = attributes.TableMeta.Meta
KEYS = [b"a", b"b", b"c", b"d"]
T1, T2 = 1_700_000_000_000_000, 1_700_000_000_123_456


@pytest.fixture(scope="module")
def server():
    server = LocalBigtable()
    yield server
    server.stop()


def cell(key, column, obj, ts=T1, commit=False):
    return chunk(key, column, column.serialize(obj), ts, commit_row=commit)


def split(key, column, raw, pieces, ts=T1):
    """`raw` as a split cell of `pieces` chunks, the last committing its row."""
    cut = np.linspace(0, len(raw), pieces + 1).astype(int)
    out = []
    for k in range(pieces):
        left = int(len(raw) - cut[k + 1])
        out.append(
            chunk(
                key if k == 0 else b"",
                column if k == 0 else None,
                raw[cut[k] : cut[k + 1]],
                ts if k == 0 else 0,
                value_size=left,
                commit_row=k == pieces - 1,
            )
        )
    return out


def _plain(value):
    if isinstance(value, np.ndarray):
        return (
            "ndarray",
            value.dtype.str,
            value.shape,
            value.tobytes(),
            value.flags.writeable,
        )
    return (type(value).__name__, value)


def _cells(cut):
    """A cut's columns in order, each cell as its value and time."""
    return [
        (column, [(_plain(cell.value), cell.timestamp) for cell in cells])
        for column, cells in cut.items()
    ]


def _comparable(found):
    """Rows as keys, columns in order, and cells' values and timestamps."""
    return [
        (key, _cells(row.cut(None, None, None, False))) for key, row in found.items()
    ]


_BIG = np.arange(5000, dtype=np.uint64)
_EMPTY = np.array([], dtype=np.uint64)
_NO_SIZE = zstd.ZstdCompressor(write_content_size=False).compress(_BIG.tobytes())
STREAMS = {
    "rows spanning responses": [
        response(
            cell(b"a", CHILD, _BIG, commit=True), cell(b"b", PARENT, np.uint64(7))
        ),
        response(chunk(b"b", USER, b"alice", T2, commit_row=True)),
    ],
    "a first row spanning responses, its key once": [
        response(cell(b"a", PARENT, np.uint64(7))),
        response(cell(b"", USER, "bob", commit=True)),
        response(cell(b"b", USER, "carol", commit=True)),
    ],
    "split cells": [
        response(*split(b"a", CHILD, CHILD.serialize(_BIG), 3)[:2]),
        response(
            split(b"a", CHILD, CHILD.serialize(_BIG), 3)[2],
            *split(b"b", USER, USER.serialize("a split name"), 4),
        ),
    ],
    "a split cell of a packed column's raw value": [
        response(*split(b"a", CHILD, _BIG.tobytes(), 2)),
    ],
    "reset rows": [
        response(cell(b"a", CHILD, _BIG), chunk(reset_row=True)),
        response(cell(b"a", PARENT, np.uint64(3)), *split(b"", USER, b"x" * 9, 2)[:1]),
        response(chunk(reset_row=True), cell(b"a", USER, "dave", commit=True)),
        response(cell(b"b", USER, "erin", commit=True)),
    ],
    "many families and versions": [
        response(
            cell(b"a", CHILD, _BIG[:10]),
            cell(b"", CHILD, _BIG[10:30], T2),
            chunk(qualifier=PARENT.key, value=PARENT.serialize(np.uint64(5)), ts=T1),
            cell(b"", USER, "frank"),
            cell(b"", META, {"graph": [1, 2]}),
            cell(b"", CHILD, _BIG[:3], commit=True),
            cell(b"c", PARENT, np.uint64(9), commit=True),
        ),
    ],
    "empty values, packed frames all empty": [
        response(cell(b"a", CHILD, _EMPTY), cell(b"", USER, "", commit=True)),
        response(chunk(b"b", CHILD, b"", T1, commit_row=True)),
    ],
    "an empty packed value, then one larger than the two packed": [
        response(cell(b"a", CHILD, _EMPTY, commit=True)),
        response(cell(b"b", CHILD, _BIG, commit=True)),
    ],
    "a packed frame without its size, and a raw value in a packed column": [
        response(
            chunk(b"a", CHILD, _NO_SIZE, T1),
            chunk(b"", CHILD, _BIG[:4].tobytes(), T2),
            cell(b"", CHILD, _BIG, commit=True),
        ),
    ],
    "a frame with bytes or another frame after it": [
        response(
            chunk(b"a", CHILD, _NO_SIZE + b"after", T1),
            chunk(b"", CHILD, CHILD.serialize(_BIG) + CHILD.serialize(_BIG), T2),
            chunk(b"", CHILD, CHILD.serialize(_BIG) + b"after", T2, commit_row=True),
        ),
    ],
    "last scanned keys between rows": [
        response(scanned=b"0"),
        response(cell(b"a", USER, "gina", commit=True)),
        response(scanned=b"b"),
        response(cell(b"c", USER, "hal", commit=True), scanned=b"bb"),
        response(),
    ],
    "labels": [
        response(
            chunk(b"a", USER, b"i", T1, labels=["l1", "l2"], value_size=3),
            chunk(value=b"van", labels=["l1", "l2"], commit_row=True),
        ),
    ],
}
INVALID = {
    "new family without qualifier": [
        response(chunk(b"a", family="0", commit_row=True))
    ],
    "missing family": [response(chunk(b"a", qualifier=b"q", commit_row=True))],
    "first chunk missing its key": [response(cell(b"", USER, "x", commit=True))],
    "reset row with data": [
        response(cell(b"a", USER, "x"), chunk(value=b"v", reset_row=True))
    ],
    "row keys not increasing": [
        response(cell(b"b", USER, "x", commit=True), cell(b"a", USER, "y", commit=True))
    ],
    "a new key before the commit": [
        response(cell(b"a", USER, "x"), cell(b"b", USER, "y", commit=True))
    ],
    "family changed mid cell": [
        response(
            chunk(b"a", USER, b"x", T1, value_size=1),
            chunk(column=CHILD, value=b"y", commit_row=True),
        )
    ],
    "timestamp changed mid cell": [
        response(
            chunk(b"a", USER, b"x", T1, value_size=1),
            chunk(value=b"y", ts=T2, commit_row=True),
        )
    ],
    "labels changed mid cell": [
        response(
            chunk(b"a", USER, b"x", T1, value_size=1, labels=["l1"]),
            chunk(value=b"y", labels=["l2"], commit_row=True),
        )
    ],
    "last scanned out of order": [
        response(cell(b"b", USER, "x", commit=True)),
        response(scanned=b"a"),
    ],
    "premature end of stream": [response(cell(b"a", USER, "x"))],
    "premature end mid cell": [response(chunk(b"a", USER, b"x", T1, value_size=4))],
}


@native
@pytest.mark.parametrize("stream", STREAMS.values(), ids=list(STREAMS))
def test_the_decoder_reads_the_rows_the_library_reads(server, monkeypatch, stream):
    client = server.client(monkeypatch)
    server.begin(lambda _asked, _context: stream)
    expected = _comparable(client._read_by_library(KEYS, None, None))
    assert expected
    assert _comparable(client._read(row_keys=KEYS)) == expected
    assert [asked.keys for asked in server.asked] == [KEYS] * 2


@native
@pytest.mark.parametrize("stream", INVALID.values(), ids=list(INVALID))
def test_an_invalid_stream_raises_on_both_reads(server, monkeypatch, stream):
    client = server.client(monkeypatch)
    server.begin(lambda _asked, _context: stream)
    with pytest.raises(InvalidChunk):
        client._read_by_library(KEYS, None, None)
    with pytest.raises(InvalidChunk):
        client._read(row_keys=KEYS)
    assert len(server.asked) == 2


def _taken(carry, versions=0):
    """The rows `carry` committed since its last take, by key, read for the newest
    `versions` cells of each column, 0 for every one."""
    return dict(
        zip(
            *carry.take(rows._Column.of, rows._contents, Cell, from_micros, versions),
            strict=True,
        )
    )


def _two_rows() -> bytes:
    return response(
        cell(b"a", USER, "x", commit=True), cell(b"b", CHILD, _BIG, commit=True)
    )


@native
def test_a_refused_response_leaves_the_rows_and_the_last_key_before_it():
    carry = rows._rowdecode.Carry()
    carry.feed(response(cell(b"0", USER, "w", commit=True)))
    with pytest.raises(ValueError, match="truncated"):
        carry.feed(_two_rows()[:-3])
    assert carry.last == b"0"
    assert _comparable(_taken(carry)) == [
        (b"0", [(USER, [(("str", "w"), from_micros(T1))])])
    ]
    with pytest.raises(ValueError, match="earlier response"):
        carry.feed(_two_rows())


@native
def test_each_take_gives_the_rows_committed_since_the_last():
    carry = rows._rowdecode.Carry()
    assert _taken(carry) == {}
    carry.feed(_two_rows())
    carry.feed(response(cell(b"c", CHILD, _BIG)))
    first = _taken(carry)
    assert list(first) == [b"a", b"b"] and carry.open and carry.last == b"b"
    carry.feed(response(cell(b"c", USER, "y", commit=True)))
    second = _taken(carry)
    assert list(second) == [b"c"] and not carry.open and carry.last == b"c"
    del carry
    # A row outlives its carry and the rows beside it.
    kept = second.pop(b"c")
    del second
    assert _cells(kept.cut({USER}, None, None, False)) == [
        (USER, [(("str", "y"), from_micros(T1))])
    ]
    assert first[b"b"].cut(None, None, None, False)[CHILD][0].value.tolist() == list(
        range(5000)
    )


@native
def test_every_cut_or_corrupted_response_parses_or_raises_value_error():
    whole = _two_rows()
    parser = rows._rowdecode.Carry
    damaged = [whole[:n] for n in range(len(whole))]
    noise = random.Random(243)
    for _ in range(3000):
        data = bytearray(whole)
        for _ in range(noise.randint(1, 4)):
            data[noise.randrange(len(data))] = noise.randrange(256)
        damaged.append(bytes(data))
    raised = 0
    for data in damaged:
        carry = parser()
        try:
            carry.feed(data)
        except ValueError:
            raised += 1
            with pytest.raises(ValueError, match="earlier response"):
                carry.feed(whole)
            assert _taken(carry) == {}
            continue
        try:  # a damaged column or value may fail its own reader, never the process
            _comparable(_taken(carry))
        except (KeyError, IndexError, ValueError, zstd.ZstdError):
            pass
    assert 0 < raised < len(damaged)


@native
def test_the_carry_starts_from_the_last_key_and_refuses_wrong_arguments():
    parser = rows._rowdecode.Carry
    data = response(cell(b"a", USER, "x", commit=True))
    with pytest.raises(ValueError, match="strictly increasing"):
        parser(b"a").feed(data)
    assert parser().last is None and parser(b"").last == b""
    with pytest.raises(TypeError):
        parser("a")
    carry = parser()
    with pytest.raises(TypeError):
        carry.feed(bytearray(data))
    carry.feed(data)
    with pytest.raises(TypeError):
        carry.take()
    [row] = _taken(carry).values()
    with pytest.raises(TypeError):
        row.cut(None, None, None)
    with pytest.raises(TypeError):
        row.cut(None, "soon", None, False)
    with pytest.raises(TypeError):
        type(row)()


#: One row of every kind of column, several versions each, newest first as storage sends
#: them: an array its serializer packs, a number, a string and a value a caller can change.
_VERSIONS = [T2 + 1000, T2, T1]
_ROW = {
    CHILD: [np.arange(n, dtype=np.uint64) for n in (3, 0, 5)],
    PARENT: [np.uint64(n) for n in (7, 8, 9)],
    USER: ["alice", "", "bob"],
    META: [{"graph": [1]}, {}, {"graph": [2, 3]}],
}


@pytest.fixture(params=["compiled", "library"])
def row(request):
    """`_ROW`, as the compiled decoder holds it and as the library path does."""
    if request.param == "library":
        return WholeRow(
            {
                column: [
                    Cell(column.serialize(value), from_micros(at))
                    for value, at in zip(values, _VERSIONS)
                ]
                for column, values in _ROW.items()
            }
        )
    request.getfixturevalue("decoder")
    cells = [
        cell(b"" if place else b"a", column, value, at)
        for place, (column, (value, at)) in enumerate(
            (column, one)
            for column, values in _ROW.items()
            for one in zip(values, _VERSIONS)
        )
    ]
    cells[-1].commit_row = True
    carry = rows._rowdecode.Carry()
    carry.feed(response(*cells))
    return _taken(carry)[b"a"]


def test_a_cut_gives_the_cells_storage_s_filter_would(row):
    """Every column set, bound and `latest`, each bound at, just before and just after a
    cell's own time: `start` included, `end` not."""
    columns = [None, set(), {CHILD}, {PARENT}, {USER, META}, frozenset(_ROW)]
    bounds = [None, T1 - 1, T1, T1 + 1, T2, T2 + 1000, T2 + 1001]
    for asked, start, end, latest in itertools.product(
        columns, bounds, bounds, [False, True]
    ):
        expected = {}
        for column, values in _ROW.items():
            if asked is None or column in asked:
                inside = [
                    (
                        _plain(column.deserialize(column.serialize(value))),
                        from_micros(at),
                    )
                    for value, at in zip(values, _VERSIONS)
                    if (start is None or at >= start) and (end is None or at < end)
                ]
                if inside:
                    expected[column] = inside[:1] if latest else inside
        assert dict(_cells(row.cut(asked, start, end, latest))) == expected


def _inside(times, start, end, latest):
    """The cells at `times`, newest first, that a cut gives."""
    found = [
        at
        for at in times
        if (start is None or at >= start) and (end is None or at < end)
    ]
    return found[:1] if latest else found


@pytest.mark.parametrize("compiled", [True, False], ids=["compiled", "library"])
def test_a_row_of_newest_cells_tells_exactly_when_one_it_lacks_could_count(
    compiled, request
):
    """Every history of up to five cells, limit, time range and `latest`: the cut is
    the whole history's, or None when some older cell would change it, and then only."""
    if compiled:
        request.getfixturevalue("decoder")
    grid = [T1 + 10 * at for at in range(5)]
    bounds = [None, *grid, *(at + 1 for at in grid)]
    ranges = list(itertools.product(bounds, bounds, [False, True]))
    for size, versions in itertools.product(range(6), [1, 2, 3]):
        for chosen in itertools.combinations(reversed(grid), size):
            held = chosen[:versions]
            stored = [
                Cell(PARENT.serialize(np.uint64(at)), from_micros(at)) for at in held
            ]
            row = WholeRow({PARENT: stored} if held else {}, versions)
            if compiled:
                carry = rows._rowdecode.Carry()
                sent = [cell(b"a", USER, "x", T1)]
                sent += [cell(b"", PARENT, np.uint64(at), at) for at in held]
                sent[-1].commit_row = True
                carry.feed(response(*sent))
                row = _taken(carry, versions)[b"a"]
            for start, end, latest in ranges:
                # Any cell the row lacks is older than all it holds, if it holds enough.
                older = held[-1:] if len(held) == versions else ()
                lacking = [
                    at
                    for oldest in older
                    for at in {T1 - 5, oldest - 1, start or oldest - 1}
                    if at < oldest
                ]
                asked = (start, end, latest)
                could = any(
                    _inside([*held, at], *asked) != _inside(held, *asked)
                    for at in lacking
                )
                answer = row.cut({PARENT}, *asked)
                if could:
                    assert answer is None, (chosen, versions, asked)
                    continue
                want = _inside(chosen, *asked)
                assert answer is not None, (chosen, versions, asked)
                assert [int(one.value) for one in answer.get(PARENT, [])] == want
                assert bool(answer) == bool(want)


@native
def test_a_column_with_enough_cells_leaves_the_others_answering():
    carry = rows._rowdecode.Carry()
    carry.feed(
        response(
            cell(b"a", USER, "x", T1),
            cell(b"", PARENT, np.uint64(2), T2),
            cell(b"", PARENT, np.uint64(1), T1, commit=True),
        )
    )
    row = _taken(carry, 2)[b"a"]
    assert row.cut(None, None, None, False) is None
    assert row.cut({PARENT}, None, None, False) is None
    assert row.cut({PARENT}, T1, None, False).keys() == {PARENT}
    assert row.cut({USER}, None, None, False).keys() == {USER}
    assert row.cut({PARENT, USER}, None, None, True).keys() == {PARENT, USER}


CROSS = attributes.Connectivity.CrossChunkEdge


def _random_rows(rng, versions: int) -> tuple[list, list]:
    """Rows of parents, children and cx edges at random times, some with no cell, compiled
    and as the library path holds them, each read for its newest `versions`."""
    columns = [CHILD, CROSS[2], CROSS[3], CROSS[11], PARENT, USER]
    ours, theirs = [], []
    for size in range(5):
        carry, sent, plain = rows._rowdecode.Carry(), [], []
        for at in range(size * 6):
            stored, key = {}, b"%020d" % at
            for column in columns:
                times = sorted(rng.choice(40, rng.integers(0, 5), replace=False))[::-1]
                values = {
                    PARENT: lambda: np.uint64(rng.integers(1, 2**60)),
                    CHILD: lambda: node_ids(
                        *rng.integers(1, 2**60, rng.integers(0, 4))
                    ),
                    USER: lambda: "someone",
                }
                pairs = rng.integers(1, 2**60, (rng.integers(0, 4), 2), dtype=np.uint64)
                cells = [
                    Cell(
                        column.serialize(values.get(column, lambda: pairs)()),
                        T1 + int(t),
                    )
                    for t in times[: versions or None]
                ]
                if cells:
                    stored[column] = cells
            for column, cells in stored.items():
                sent += [chunk(b"", column, one.value, one.timestamp) for one in cells]
                first = len(sent) - len(cells)
                if sent[first].row_key == b"" and column is next(iter(stored)):
                    sent[first].row_key = key
            if stored:
                sent[-1].commit_row = True
                plain.append(
                    WholeRow(
                        {
                            column: [
                                Cell(c.value, from_micros(c.timestamp)) for c in held
                            ]
                            for column, held in stored.items()
                        },
                        versions or None,
                    )
                )
        if sent:
            carry.feed(response(*sent))
        ours += _taken(carry, versions).values()
        theirs += plain
    return ours, theirs


@native
@pytest.mark.parametrize("built", [True, False], ids=["built", "not built"])
@pytest.mark.parametrize("versions", [0, 1, 2])
def test_the_newest_cells_of_rows_are_those_each_row_s_cut_gives(
    monkeypatch, versions, built
):
    """Rows of several reads in any order, one twice and one absent, at every time and
    column set: compiled, uncompiled, the two mixed and by `cut`, cell by cell, in the
    rows' order and each row's own; the rows that cannot tell are those whose cut cannot.
    The same where the decoder is not built.
    """
    if not built:
        monkeypatch.setattr(rowdecode, "_rowdecode", None)
    rng = np.random.default_rng(274 + versions)
    ours, theirs = _random_rows(rng, versions)
    order = [*rng.permutation(len(ours)), 0]
    ours = [ours[at] for at in order[:7]] + [None] + [ours[at] for at in order[7:]]
    theirs = (
        [theirs[at] for at in order[:7]] + [None] + [theirs[at] for at in order[7:]]
    )
    mixed = [pair[at % 2] for at, pair in enumerate(zip(ours, theirs))]
    numbered = {PARENT: 0, CHILD: 1, CROSS[2]: 2, CROSS[3]: 3, CROSS[11]: 11}
    for asked in (numbered, {PARENT: 0}, {CHILD: 7}, {CROSS[3]: 3, PARENT: 0}, {}):
        for end in (None, T1, T1 + 1, T1 + 13, T1 + 39, T1 + 40):
            expected, unsure = [], []
            for at, row in enumerate(ours):
                held = {} if row is None else row.cut(asked, None, end, True)
                if held is None:
                    unsure.append(at)
                    continue
                for column, [one] in held.items():
                    value = np.asarray(one.value).ravel().tolist()
                    expected.append((at, asked[column], value))
            for given in (ours, theirs, mixed):
                cells, lacking = newest_cells(given, asked, end)
                found = zip(cells.row.tolist(), cells.column.tolist(), cells.each())
                found = [(at, number, value.tolist()) for at, number, value in found]
                assert lacking == unsure
                assert [one for one in found if one[0] not in unsure] == expected
                assert not cells.values.flags.writeable
                assert [part.dtype for part in cells[:3]] == [np.int64] * 3
                assert cells.values.dtype == np.uint64


@native
def test_the_newest_cells_of_a_column_of_no_ids_are_refused():
    carry = rows._rowdecode.Carry()
    carry.feed(response(cell(b"a", USER, "abc", commit=True)))
    with pytest.raises(ValueError, match="not node ids"):
        newest_cells(list(_taken(carry).values()), {USER: 0}, None)
    with pytest.raises(TypeError):
        rows._rowdecode.newest_cells((), {}, None)


@native
def test_a_row_of_another_kind_is_told_apart_from_the_compiled_ones():
    """The places alone left to Python, so one such row costs the others nothing."""
    ours, theirs = _random_rows(np.random.default_rng(274), 0)
    given = [ours[0], theirs[1], None, ours[2], theirs[3]]
    *_, others = rows._rowdecode.newest_cells(given, {PARENT: 0}, None)
    assert others == [1, 4]


@native
@BIGTABLE
def test_a_client_and_its_stand_in_cut_many_rows_by_one_call_of_the_compiled_code(
    client, monkeypatch
):
    """The answers would be the same without it, each row cut by itself in Python."""
    write_node(client, 1, {CHILD: node_ids(10, 11)})
    write_node(client, 2, {CHILD: node_ids(12)})
    compiled, cut = rowdecode._rowdecode, []

    def newest(given, *asked):
        cut.append(len(given))
        return compiled.newest_cells(given, *asked)

    monkeypatch.setattr(rowdecode, "_rowdecode", SimpleNamespace(newest_cells=newest))
    for reader in (client, read_scope.CachedClient(client)):
        cells = reader.read_newest(node_ids(1, 2), {CHILD: 0})
        assert cells.values.tolist() == [10, 11, 12]
    assert cut == [2, 2]


def test_a_change_to_what_a_cut_gave_reaches_no_other_cut(row):
    first = row.cut(None, None, None, False)
    first[META][0].value["graph"].append(9)
    first[USER][0].value = "mallory"
    first[PARENT].clear()
    with pytest.raises(ValueError):
        first[CHILD][0].value[0] = 9
    again = row.cut(None, None, None, False)
    assert again[META][0].value == {"graph": [1]}
    assert again[USER][0].value == "alice"
    assert [cell.value for cell in again[PARENT]] == _ROW[PARENT]
    assert again[CHILD][0].value.tolist() == [0, 1, 2]


@pytest.mark.parametrize(
    "column, stored",
    [
        (CHILD, CHILD.serialize(_BIG)),
        (CHILD, _BIG[:4].tobytes()),
        (attributes.Connectivity.FakeEdges, _BIG[:4].tobytes()),
        (PARENT, PARENT.serialize(np.uint64(7))),
        (USER, USER.serialize("alice")),
        (META, META.serialize({"graph": [1, 2]})),
        (
            attributes.Concurrency.Lock,
            attributes.Concurrency.Lock.serialize(np.uint64(3)),
        ),
    ],
    ids=[
        "frame",
        "raw value of a packed column",
        "pairs",
        "number",
        "string",
        "meta",
        "id",
    ],
)
def test_a_reader_s_parts_return_what_deserialize_returns(column, stored):
    expected = _plain(column.deserialize(stored))
    read, frame, layout = column.serializer.reader()
    content = stored
    if frame is not None and stored.startswith(frame):
        content = zstd.ZstdDecompressor().decompressobj().decompress(stored)
    assert _plain(read(content)) == expected
    if layout is not None:
        # The value as the third of a buffer's, each as long as it is.
        size = len(content) // layout.stride
        laid = layout.over(content * 3)
        value = laid[2 * size] if layout.single else laid[2 * size : 3 * size]
        assert _plain(value) == expected


@BIGTABLE
def test_a_first_read_failing_on_the_library_s_class_turns_the_decoder_off(
    client, decoder, monkeypatch, caplog
):
    write_node(client, 1, {CHILD: node_ids(10, 11)})
    # A library whose private helper takes other arguments.
    monkeypatch.setattr(decoder, "_get_timeouts", divmod)
    with caplog.at_level(logging.WARNING, logger=bigtable_client.__name__):
        reads = [client.read_nodes(node_ids=node_ids(1), properties=CHILD)]
        reads.append(client.read_nodes(node_ids=node_ids(1), properties=CHILD))
    assert [[c.value.tolist() for c in read[1]] for read in reads] == [[[10, 11]]] * 2
    assert bigtable_client._rows is None
    logged = [r for r in caplog.records if r.name == bigtable_client.__name__]
    assert len(logged) == 1


@BIGTABLE
def test_a_read_failing_inside_the_library_s_own_code_turns_the_decoder_off(
    client, decoder, monkeypatch, caplog
):
    write_node(client, 1, {CHILD: node_ids(10, 11)})

    def drifted(*_args, **_kwargs):
        """A library helper meeting a shape it no longer takes, raising in its own code."""
        return _ReadRowsOperation._revise_request_rowset("a drifted row set", b"")

    monkeypatch.setattr(decoder, "_get_timeouts", drifted)
    with caplog.at_level(logging.WARNING, logger=bigtable_client.__name__):
        got = client.read_nodes(node_ids=node_ids(1), properties=CHILD)
    assert [c.value.tolist() for c in got[1]] == [[10, 11]]
    assert bigtable_client._rows is None
    logged = [r for r in caplog.records if r.name == bigtable_client.__name__]
    assert len(logged) == 1
    frame = logged[0].exc_info[1].__traceback__
    while frame.tb_next is not None:
        frame = frame.tb_next
    assert frame.tb_frame.f_code.co_filename.startswith(decoder._LIBRARY)


def _unreadable(_what):
    raise TypeError("an unreadable value")


@BIGTABLE
@pytest.mark.parametrize(
    "reader",
    [_unreadable, lambda _serializer: Reader(_unreadable)],
    ids=["the column's", "a value's"],
)
def test_a_first_read_failing_in_a_column_s_reader_raises_and_keeps_the_decoder(
    client, decoder, monkeypatch, reader
):
    write_node(client, 1, {CHILD: node_ids(10, 11)})
    monkeypatch.setattr(type(CHILD.serializer), "reader", reader)
    for told in (decoder._Column.of, decoder._Column.apart):
        told.__func__.cache_clear()
    with pytest.raises(TypeError, match="an unreadable value"):
        client.read_nodes(node_ids=node_ids(1), properties=CHILD)
    assert bigtable_client._rows is decoder
    for told in (decoder._Column.of, decoder._Column.apart):
        told.__func__.cache_clear()


@native
@pytest.mark.parametrize(
    "library, lacked, said",
    [
        (data._helpers, "_attempt_timeout_generator", "_attempt_timeout_generator"),
        (_ReadRowsOperation, "_revise_request_rowset", "no longer trims a request"),
        (zstd, "BufferWithSegmentsCollection", "decompresses no batch of frames"),
    ],
    ids=["a helper", "a request's trimming", "a batch of frames"],
)
def test_the_reads_do_not_import_without_what_they_take_of_a_library(
    monkeypatch, library, lacked, said
):
    monkeypatch.delattr(library, lacked)
    monkeypatch.delitem(sys.modules, rows.__name__)
    with pytest.raises(ImportError, match=said):
        importlib.import_module(rows.__name__)


@native
def test_a_client_whose_reads_do_not_import_says_so_and_goes_by_the_library():
    assert "reads go by the library's path: ImportError(" in run_apart(
        "from google.cloud.bigtable.data import _helpers;"
        "del _helpers._attempt_timeout_generator;"
        "from kvdbclient.bigtable import client; assert client._rows is None"
    )


def test_a_build_without_a_compiler_installs_without_the_compiled_decoder(tmp_path):
    # The build runs without isolation, on this environment's setuptools_scm.
    pytest.importorskip("setuptools_scm")
    source = tmp_path / "source"
    source.mkdir()
    for name in ("pyproject.toml", "README.md", "LICENSE", "MANIFEST.in"):
        shutil.copy(ROOT / name, source / name)
    for package in ("kvdbclient", "kvdbclient_testing"):
        shutil.copytree(
            ROOT / package,
            source / package,
            ignore=shutil.ignore_patterns("__pycache__", "*.so"),
        )
    env = {**os.environ, "CC": "false", "SETUPTOOLS_SCM_PRETEND_VERSION": "0.0.0"}
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "--no-cache-dir",
            "-q",
            "-w",
            str(tmp_path / "dist"),
            str(source),
        ],
        env=env,
        check=True,
    )
    (wheel,) = (tmp_path / "dist").glob("*.whl")
    with zipfile.ZipFile(wheel) as built:
        names = built.namelist()
        built.extractall(tmp_path / "site")
    assert "kvdbclient/bigtable/rows.py" in names
    assert [name for name in names if name.endswith(".so")] == []
    plain = "from kvdbclient.bigtable import client; assert client._rows is None"
    subprocess.run(
        [sys.executable, "-c", plain],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(tmp_path / "site")},
        check=True,
    )
