"""Each node row read once for one edit run, through a stand-in for the client.

A `CachedClient` holds one cache over a client, for the keyed reads that name their
columns on the thread that made it: the first of a row reads the row's every column, the
newest `_NEWEST` cells of each, and every later one is cut from that read as storage would
cut it, until the stand-in writes the row. A read an older cell could be in reads the row
once more, every cell, and takes from that only what is older than the first read gave, so
the row is one row to every such read of the edit. Such a read with `keep=False` is cut
the same from the rows kept, and reads the rows it lacks with its own arguments, keeping
none, since a partial row kept would answer a later whole read wrongly. Any other read,
and any other thread's, is the client's own, which itself keeps nothing.
"""

import functools
import inspect
import threading
from collections.abc import Callable, Mapping
from typing import NamedTuple, Optional, Protocol

import numpy as np

from . import attributes
from . import basetypes
from .base import RowsAlike
from .id_arrays import unique
from .read_cache import ABSENT, ReadCache
from .rows import NewestCells
from .serializers import node_ids_from_row_keys
from .utils import get_compatible_time_range, to_micros

#: How many of each column's newest cells a row is first read with. Two, so a column
#: written once is known to hold no older cell.
_NEWEST = 2

#: Cells that change outside `write`, so a read naming one is never kept.
_UNKEPT_COLUMNS = frozenset(
    column
    for column in vars(attributes.Concurrency).values()
    if isinstance(column, attributes._Attribute)
)


@functools.cache
def _served_columns() -> frozenset[attributes._Attribute]:
    """Every column kept rows answer a read of: each one the client registers but the
    lock columns, which change outside `write`, so a read naming one goes to storage."""
    return frozenset(attributes._Attribute._attributes.values()) - _UNKEPT_COLUMNS


class _Mutation(Protocol):
    """A row mutation of either backend, as the scope reads it, but for `RowsAlike`."""

    row_key: bytes


class _Row(Protocol):
    """A whole row of either backend, as the scope keeps it: `rows.WholeRow`'s `cut`."""

    def cut(
        self, columns, start, end, latest
    ) -> Optional[dict[attributes._Attribute, list]]:
        """The row's cells in `columns` from `start` until `end`, each the caller's own;
        None when one it lacks could be among them."""


class _ReadTwice(NamedTuple):
    """A row whose first read, of its newest cells, was too few for a later one: every
    cell of `newest`, and of `every`, read since, those older than them alone. So no
    answer changes that `newest` gave, whatever was written between the two."""

    newest: _Row
    every: Optional[_Row]

    def cut(self, columns, start, end, latest) -> dict[attributes._Attribute, list]:
        """`_Row.cut`, a column at a time in the row's own order, never None."""
        order = {} if self.every is None else self.every.cut(columns, None, None, True)
        found = {}
        for column in {**order, **dict.fromkeys(columns)}:
            answer = self.newest.cut((column,), start, end, latest)
            if answer is None:
                answer = self._joined(column, start, end, latest)
            found.update(answer)
        return found

    def _joined(self, column, start, end, latest) -> dict[attributes._Attribute, list]:
        """`cut` for one column whose newest cells are too few."""
        cells = []
        while one := self.newest.cut((column,), start, end, True):
            cells += one[column]
            end = to_micros(cells[-1].timestamp)
        if self.every is not None:
            older = self.every.cut((column,), start, end, latest)
            cells += older.get(column, ())
        return {column: cells} if cells else {}


class _Scope:
    """One edit run's kept rows, held by one `CachedClient` from its making."""

    def __init__(self) -> None:
        #: The thread that made it, the one thread it serves.
        self.owner = threading.get_ident()
        self.cache = ReadCache()
        #: Batches written and not yet read back, from any thread; their row keys are
        #: parsed only when a read follows, so the write that ends an operation costs no
        #: work per row. Only the owner takes them, before each read it serves.
        self._unread: list[list] = []

    def wrote(self, mutations: list[_Mutation]) -> None:
        self._unread.append(mutations)

    def settle(self) -> None:
        """Drops each row written since the last read; its next read fetches it whole."""
        while self._unread:
            keys = []
            for one in self._unread.pop():
                if isinstance(one, RowsAlike):
                    self.cache.drop(one.node_ids.tolist())
                else:
                    keys.append(one.row_key)
            self.cache.drop(node_ids_from_row_keys(keys))


class CachedClient:
    """A stand-in for `client` through one edit run, holding its own read cache.

    Its making thread's keyed reads that name their columns are cut from rows read whole
    once, `write` drops the rows it writes, and any other public method that may change a
    row empties the cache first. Every other attribute is the client's own, and nothing is
    set on the client.
    """

    def __init__(self, client) -> None:
        self._client = client
        self._scope = _Scope()
        for name, wrap in _plan(type(client)):
            setattr(self, name, wrap(client, name, self._scope))

    def __getattr__(self, name: str):
        # Reached only for what the stand-in lacks: the client answers it.
        return getattr(self._client, name)

    def close(self) -> None:
        """Empty the cache; the client stays open, other graph objects sharing it."""
        self._scope.cache.clear()

    def forget(self, node_ids) -> None:
        """Drop the kept rows of `node_ids`, so the next read of each is storage's."""
        self._scope.cache.drop(node_ids)


#: The arguments of a keyed read its cut honours; kept rows answer a read only when
#: every other argument holds its signature's default, one a later client adds too.
_HONOURED = frozenset(
    {
        "node_ids",
        "node_id",
        "properties",
        "start_time",
        "end_time",
        "end_time_inclusive",
        "latest",
        "attr_keys",
        "keep",
    }
)
#: The default of an argument whose signature gives none.
_NO_DEFAULT = object()


def _same(value: object, default: object) -> bool:
    """Whether `value` is the default `default`, the same type and equal."""
    return value is default or (type(value) is type(default) and value == default)


class _Cut(NamedTuple):
    """How one read cuts a kept row, built once for all its rows; its time range in
    microseconds since the epoch, None where open."""

    columns: frozenset[attributes._Attribute]
    single: Optional[attributes._Attribute]
    start: Optional[int]
    end: Optional[int]
    latest: bool
    attr_keys: bool

    def __call__(self, row: _Row) -> object:
        """Kept `row` as storage answers the read, one named column's cells alone; `ABSENT`
        for no cell left, None when a cell the row lacks could be in the answer."""
        kept = row.cut(self.columns, self.start, self.end, self.latest)
        if not kept:
            return None if kept is None else ABSENT
        if self.single is not None:
            return kept[self.single]
        if not self.attr_keys:
            return {column.key: cells for column, cells in kept.items()}
        return kept


class _Ask:
    """One call of a client read: its arguments, named by the read's own signature."""

    __slots__ = ("_arguments", "_rows", "_defaults")

    def __init__(
        self, arguments: dict[str, object], rows: str, defaults: dict[str, object]
    ) -> None:
        self._arguments = arguments
        self._rows = rows
        self._defaults = defaults

    @property
    def rows(self):
        return self._arguments[self._rows]

    @property
    def properties(self):
        return self._arguments["properties"]

    def _columns(self) -> tuple[attributes._Attribute, ...]:
        properties = self.properties
        if isinstance(properties, attributes._Attribute):
            return (properties,)
        return tuple(properties or ())

    def served(self) -> bool:
        """Whether kept rows answer this read: it names its rows and its columns, each one
        a kept row holds, and every argument its cut does not honour holds its default.
        """
        if self.rows is None:
            return False
        columns = self._columns()
        if not columns or not _served_columns().issuperset(columns):
            return False
        return all(
            _same(value, self._defaults.get(name, _NO_DEFAULT))
            for name, value in self._arguments.items()
            if name not in _HONOURED
        )

    def cut(self) -> _Cut:
        """This read's cut of a kept row: its columns, its time range rounded as storage
        rounds it, `latest` and its key form."""
        arguments = self._arguments
        bounds = get_compatible_time_range(
            arguments.get("start_time"),
            arguments.get("end_time"),
            bool(arguments.get("end_time_inclusive")),
        )
        properties = self.properties
        return _Cut(
            columns=frozenset(self._columns()),
            single=(
                properties if isinstance(properties, attributes._Attribute) else None
            ),
            start=to_micros(bounds.start),
            end=to_micros(bounds.end),
            latest=bool(arguments.get("latest")),
            attr_keys=bool(arguments.get("attr_keys", True)),
        )

    def nothing(self) -> object:
        """A single-row read's answer for a row storage holds no asked cell of."""
        return [] if isinstance(self.properties, attributes._Attribute) else {}

    def keeps(self) -> bool:
        """Whether the rows this read lacks are read whole and kept: all but `keep=False`."""
        return bool(self._arguments.get("keep", True))

    def of(self, rows: np.ndarray) -> dict[str, object]:
        """This read's own arguments, asking `rows` in place of its own."""
        return {**self._arguments, self._rows: rows}


def _asker(
    read: Callable, client, rows: str
) -> Callable[[tuple[object, ...], dict[str, object]], _Ask]:
    """Names the arguments of a call of `read`, its signature read once.

    A call the signature would refuse is bound by the signature itself, which raises.
    """
    signature = inspect.signature(read)
    names = list(signature.parameters)[1:]
    defaults = {
        name: parameter.default
        for name, parameter in signature.parameters.items()
        if parameter.default is not parameter.empty
    }

    def ask(args: tuple[object, ...], kwargs: dict[str, object]) -> _Ask:
        arguments = {**defaults, **dict(zip(names, args)), **kwargs}
        if len(arguments) != len(names) or len(args) > len(names):
            signature.bind(client, *args, **kwargs)
        return _Ask(arguments, rows, defaults)

    return ask


def _serving(scope: _Scope) -> Optional[_Scope]:
    """`scope`, if the calling thread made it; any other thread reads storage."""
    return scope if scope.owner == threading.get_ident() else None


def _whole_rows(client) -> Callable[..., Mapping[int, _Row]]:
    """Reads every column of `client`'s rows by one read, the newest `versions` cells of
    each, or every one for None."""
    read = getattr(type(client), "read_nodes")

    def whole(rows: np.ndarray, versions: Optional[int] = _NEWEST):
        return read(client, node_ids=rows, whole=True, versions=versions)

    return whole


def _repeatable(client, name: str, scope: _Scope) -> Callable:
    """`read_nodes` for `client`, served by node ids from `scope`'s kept rows.

    A read kept rows cannot answer is the read itself; the rest come back in ascending
    id, as a keyed read returns them.
    """
    read = getattr(type(client), name)
    ask = _asker(read, client, "node_ids")
    whole = _whole_rows(client)

    def read_nodes(*args, **kwargs):
        if _serving(scope) is None:
            return read(client, *args, **kwargs)
        asked = ask(args, kwargs)
        if not asked.served():
            return read(client, *args, **kwargs)
        ids = unique(np.asarray(asked.rows, dtype=basetypes.NODE_ID))
        return _serve(
            scope, asked, ids, whole, lambda lacking: read(client, **asked.of(lacking))
        )

    return read_nodes


def _repeatable_one(client, name: str, scope: _Scope) -> Callable:
    """`read_node` for `client`, served from `scope`'s kept rows as `read_nodes` is."""
    read = getattr(type(client), name)
    ask = _asker(read, client, "node_id")
    whole = _whole_rows(client)

    def read_node(*args, **kwargs):
        if _serving(scope) is None:
            return read(client, *args, **kwargs)
        asked = ask(args, kwargs)
        if not asked.served():
            return read(client, *args, **kwargs)
        row = int(asked.rows)
        rows = np.array([row], dtype=basetypes.NODE_ID)
        found = _serve(scope, asked, rows, whole)
        return found[row] if row in found else asked.nothing()

    return read_node


def _read_again(
    scope: _Scope,
    ids: np.ndarray,
    rows: list[_Row],
    short: list[int],
    load: Callable[..., Mapping[int, _Row]],
) -> None:
    """Has the rows at the places `short`, each kept with too few cells for a read, read
    once more by one `load`, every cell, and kept so: `rows` is changed in place, the rows
    of `ids` in step."""
    every = load(ids[short], versions=None)
    for at in short:
        newest, rows[at] = rows[at], _ReadTwice(rows[at], every.get(ids[at]))
        scope.cache.renew(ids[at], newest, rows[at])


def _kept_rows(
    scope: _Scope, ids: np.ndarray, keep: bool, load: Callable[..., Mapping[int, _Row]]
) -> tuple[list[object], np.ndarray]:
    """The kept row of each of `ids`, asked in any order and given as often as asked,
    `ABSENT` where storage holds none. The rows not kept yet are read by one `load` first
    and kept; with `keep` false nothing is read, None stands for each one not kept, and
    the mask tells their places, the caller's to read."""
    scope.settle()
    rows = scope.cache.rows(ids, load) if keep else scope.cache.kept(ids)
    return rows, np.array([row is None for row in rows], dtype=bool)


def _repeatable_newest(client, name: str, scope: _Scope) -> Callable:
    """`read_newest` for `client`, cut from `scope`'s kept rows as `read_nodes` is."""
    read = getattr(type(client), name)
    whole = _whole_rows(client)

    def read_newest(
        node_ids, columns, end_time=None, end_time_inclusive=False, keep=True
    ) -> NewestCells:
        if _serving(scope) is None or not _served_columns().issuperset(columns):
            return read(client, node_ids, columns, end_time, end_time_inclusive, keep)
        ids = np.asarray(node_ids, dtype=basetypes.NODE_ID)
        rows, lacking = _kept_rows(scope, ids, keep, whole)
        rows = [None if row is ABSENT else row for row in rows]
        end = get_compatible_time_range(None, end_time, end_time_inclusive).end
        cells, short = client.newest_cells(rows, columns, to_micros(end))
        if short:
            _read_again(scope, ids, rows, short, whole)
            cells, _ = client.newest_cells(rows, columns, to_micros(end))
        if not lacking.any():
            return cells
        own = read(client, ids[lacking], columns, end_time, end_time_inclusive)
        return NewestCells.joined([cells, own.placed(np.flatnonzero(lacking))])

    return read_newest


def _serve(
    scope: _Scope,
    asked: _Ask,
    rows: np.ndarray,
    load: Callable[..., Mapping[int, _Row]],
    own: Optional[Callable[[np.ndarray], Mapping[int, object]]] = None,
) -> dict[int, object]:
    """`asked`'s answer for each of `rows`, unique and ascending, by row in that order.

    Each row is cut from its kept read, the rows not kept read by one `load` first and
    kept; for a read with `keep=False`, by one `own` read with the read's own arguments
    instead, kept nowhere, its answer storage's. The kept rows that hold too few cells to
    tell are read once more, every cell, by one `load`. A row storage holds nothing of, or
    no asked cell of, is left out.
    """
    wholes, lacking = _kept_rows(scope, rows, asked.keeps(), load)
    unkept = own(rows[lacking]) if lacking.any() else {}
    cut = asked.cut()
    answers = [
        (
            unkept.get(row, ABSENT)
            if whole is None
            else whole if whole is ABSENT else cut(whole)
        )
        for row, whole in zip(rows, wholes)
    ]
    short = [at for at, answer in enumerate(answers) if answer is None]
    if short:
        _read_again(scope, rows, wholes, short, load)
        for at in short:
            answers[at] = cut(wholes[at])
    return {row: answer for row, answer in zip(rows, answers) if answer is not ABSENT}


def _dropping(client, name: str, scope: _Scope) -> Callable:
    """`write` for `client`: the node rows it writes leave `scope`, from any thread."""
    write = getattr(type(client), name)

    def write_rows(rows, *args, **kwargs):
        rows = rows if isinstance(rows, list) else list(rows)
        scope.wrote(rows)
        return write(client, rows, *args, **kwargs)

    return write_rows


def _emptying(client, name: str, scope: _Scope) -> Callable:
    """Any other method of `client` that may change a row: it empties `scope` first,
    which then keeps serving."""
    member = inspect.getattr_static(type(client), name)
    method = (
        member.__get__(client, type(client)) if hasattr(member, "__get__") else member
    )

    def empty_then_call(*args, **kwargs):
        scope.cache.clear()
        return method(*args, **kwargs)

    return empty_then_call


#: The client methods a stand-in serves or learns from.
_WRAPPERS = {
    "read_nodes": _repeatable,
    "read_node": _repeatable_one,
    "read_newest": _repeatable_newest,
    "write": _dropping,
}

#: Client methods that change no node row, so a cache keeps what it kept across them:
#: lock cells, which no cache keeps; counter, meta and schema rows, which no read by
#: node id returns; and reads, a cut of rows read before, or a mutation built and not
#: sent. Any public method not listed here or above empties a stand-in's cache when
#: called through it, so a method the cache does not know can cost speed, never a stale
#: answer.
_KEEPS_WHAT_IS_KEPT = frozenset(
    {
        "lock_by_row_key",
        "lock_by_row_key_indefinitely",
        "lock_by_row_key_with_indefinite",
        "lock_root",
        "lock_root_indefinitely",
        "lock_roots",
        "lock_roots_indefinitely",
        "renew_lock",
        "renew_lock_by_row_key",
        "renew_locks",
        "unlock_by_row_key",
        "unlock_indefinitely_locked_by_row_key",
        "unlock_indefinitely_locked_root",
        "unlock_root",
        "release_root",
        "create_node_id",
        "create_node_ids",
        "create_operation_id",
        "set_max_node_id",
        "add_table_version",
        "update_table_meta",
        "create_table",
        "create_column_family",
        "close",
        "config_class",
        "default_client_info",
        "get_compatible_timestamp",
        "get_consolidated_lock_timestamp",
        "get_lock_timestamp",
        "get_max_node_id",
        "get_max_operation_id",
        "mutate_row",
        "newest_cells",
        "operation_counts",
        "read_all_rows",
        "read_log_entries",
        "read_log_entry",
        "read_table_meta",
        "read_table_version",
    }
)


@functools.cache
def _plan(cls: type) -> tuple[tuple[str, Callable], ...]:
    """Each public method of `cls` a stand-in fronts, with its wrapper."""
    plan = []
    for name in dir(cls):
        if name.startswith("_") or name in _KEEPS_WHAT_IS_KEPT:
            continue
        member = inspect.getattr_static(cls, name)
        function = getattr(member, "__func__", member)
        if isinstance(member, property) or isinstance(function, type):
            continue
        if callable(function):
            plan.append((name, _WRAPPERS.get(name, _emptying)))
    return tuple(plan)
