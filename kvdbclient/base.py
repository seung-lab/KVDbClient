import sys
import time
import typing
import logging
from abc import ABC
from abc import abstractmethod
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import partial
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import attributes
from . import exceptions
from . import basetypes
from .serializers import pad_node_id
from .serializers import serialize_key
from .serializers import serialize_uint64
from .serializers import serialize_uint64_batch
from .serializers import deserialize_uint64
from .extensions import RootExtension
from .registry import register_backend
from .utils import from_micros
from .utils import get_compatible_time_stamp

try:
    from . import _rowdecode
except ImportError:  # not built: rows are cut in Python
    _rowdecode = None


@dataclass(frozen=True)
class ColumnFamilyConfig:
    """Backend-agnostic column family definition."""

    family_id: str
    max_versions: typing.Optional[int] = None
    max_age: typing.Optional[timedelta] = None


DEFAULT_COLUMN_FAMILIES = [
    ColumnFamilyConfig("0"),
    ColumnFamilyConfig("1", max_versions=1),
    ColumnFamilyConfig("2"),
    ColumnFamilyConfig("3"),
    ColumnFamilyConfig("4"),
]

# A root chunk counts its ids over this many rows, so concurrent edits rarely share one.
COUNTER_SHARDS = 2**8


def counter_key(chunk_id) -> bytes:
    """The row counting a chunk's ids, unsharded."""
    return serialize_uint64(chunk_id, counter=True)


def counter_shard_key(chunk_id, shard) -> bytes:
    """The row holding one shard of a chunk's sharded id counter."""
    return serialize_key(f"i{pad_node_id(chunk_id)}_{shard}")


def shard_segment_id(value, shard):
    """The segment id that counter `value` in shard row `shard` stands for."""
    return value * np.uint64(COUNTER_SHARDS) + shard


class SharedCell(typing.NamedTuple):
    """
    Rows of an array for the cell of one time that others may write at that time too, such
    as edits of different objects on a row they share: `write` adds them to those the cell
    holds, where a row of `mutate_row` would take its place. The column stores rows of one
    width as they are, and no empty array.
    """

    row_key: bytes
    column: attributes._Attribute
    value: np.ndarray
    time_stamp: datetime

    @property
    def width(self) -> int:
        """The bytes one row takes in storage."""
        _, frame, layout = self.column.serializer.reader()
        if frame is not None or layout is None or layout.single:
            raise TypeError(f"{self.column.key} does not store rows as they are")
        return layout.stride

    def joined(self, held: typing.Optional[bytes]) -> typing.Optional[bytes]:
        """
        What the cell is to hold, `held` being what it holds and None no cell: its rows
        that are not there yet, then `held`. So a cell that opens with the row it opened
        with was not written since, as that row was new to the cell with its last write.
        """
        there = self._rows(held or b"")
        own = dict.fromkeys(self._rows(self.column.serialize(self.value)))
        for row in there:
            own.pop(row, None)
        return b"".join([*own, *there]) if own else held

    def _rows(self, stored: bytes) -> list[bytes]:
        width = self.width
        return [stored[at : at + width] for at in range(0, len(stored), width)]


class CounterRow(typing.NamedTuple):
    """The chunk a counter row counts for, and its shard; None for the unsharded row."""

    chunk_id: np.uint64
    shard: typing.Optional[int]


def counter_row(key: bytes) -> CounterRow:
    """What `counter_key` or `counter_shard_key` built `key` from."""
    chunk, _, shard = key[1:].partition(b"_")
    return CounterRow(np.uint64(int(chunk)), int(shard) if shard else None)


class Cell:
    """One stored value and its timestamp, as every backend's reads give it.

    Compatible with google.cloud.bigtable.row_data.Cell interface.
    """

    __slots__ = ("value", "timestamp")

    def __init__(self, value, timestamp):
        self.value = value
        self.timestamp = timestamp

    def __eq__(self, other):
        if not isinstance(other, Cell):
            return NotImplemented
        return self.value == other.value and self.timestamp == other.timestamp

    def __hash__(self):
        return hash((self.value, self.timestamp))

    def __repr__(self):
        return f"Cell(value={self.value!r}, timestamp={self.timestamp!r})"


class WholeRow:
    """A row's stored cells by column, newest first, every one of them or each column's
    newest `versions`, from which `cut` answers a read; what the compiled decoder's `Row`
    is, for a row read without it."""

    __slots__ = ("_stored", "_versions")

    def __init__(
        self,
        stored: dict[attributes._Attribute, list[Cell]],
        versions: typing.Optional[int] = None,
    ) -> None:
        self._stored = stored
        self._versions = versions

    def cut(
        self,
        columns: typing.Optional[typing.Container[attributes._Attribute]],
        start: typing.Optional[int],
        end: typing.Optional[int],
        latest: bool,
    ) -> typing.Optional[dict[attributes._Attribute, list[Cell]]]:
        """
        The cells in `columns`, in every column for None, from `start` until `end`,
        microseconds since the epoch, None where open; the first, the newest, of each
        column alone with `latest`. Every cell is decoded anew, so none is shared with
        another cut; a column with no cell left is left out. None when the row holds each
        column's newest cells alone and one it lacks could be among them.
        """
        first = None if start is None else from_micros(start)
        last = None if end is None else from_micros(end)
        found = {}
        for column, cells in self._stored.items():
            if columns is not None and column not in columns:
                continue
            inside = [
                cell
                for cell in cells
                if (first is None or cell.timestamp >= first)
                and (last is None or cell.timestamp < last)
            ]
            # A cell the row lacks is older than every one it holds of the column.
            if (
                self._versions is not None
                and len(cells) >= self._versions
                and not (latest and inside)
                and (first is None or first < cells[-1].timestamp)
                and (first is None or last is None or first < last)
            ):
                return None
            if inside:
                found[column] = [
                    Cell(column.deserialize(cell.value), cell.timestamp)
                    for cell in (inside[:1] if latest else inside)
                ]
        return found


class NewestCells(typing.NamedTuple):
    """The newest cell of each asked column of each asked row, for those that hold one,
    as arrays in step, in the order the rows were asked and a row's columns are stored.
    Cells are laid out, picked and joined here alone."""

    #: Each cell's row, by its place among the rows asked.
    row: np.ndarray
    #: Its column, by the number the caller gave it.
    column: np.ndarray
    #: How many of `values` are its value.
    size: np.ndarray
    #: The cells' values end to end, node ids all, which no caller can write.
    values: np.ndarray

    def each(self) -> typing.Iterator[np.ndarray]:
        """Each cell's value, in order, laid over `values`."""
        end = 0
        for size in self.size.tolist():
            start, end = end, end + size
            yield self.values[start:end]

    def picked(self, at: np.ndarray) -> "NewestCells":
        """The cells at `at`, a mask or places in any order, their values with them."""
        starts = np.cumsum(self.size) - self.size
        size, start = self.size[at], starts[at]
        within = np.arange(size.sum()) - np.repeat(np.cumsum(size) - size, size)
        values = self.values[np.repeat(start, size) + within]
        values.flags.writeable = False
        return NewestCells(self.row[at], self.column[at], size, values)

    def placed(self, places: np.ndarray) -> "NewestCells":
        """The cells with each asked row's place in a longer list, given in `places`."""
        return self._replace(row=places[self.row])

    @classmethod
    def of(cls, row: bytes, column: bytes, size: bytes, values: bytes) -> "NewestCells":
        """The arrays laid over the bytes `_rowdecode.newest_cells` gives."""
        width = basetypes.NODE_ID.itemsize
        sizes = np.frombuffer(size, np.int64)
        if (sizes % width).any():
            raise ValueError("a value is not node ids alone")
        return cls(
            np.frombuffer(row, np.int64),
            np.frombuffer(column, np.int64),
            sizes // width,
            np.frombuffer(values, basetypes.NODE_ID),
        )

    @classmethod
    def laid(cls, cells: list[tuple[int, int, object]]) -> "NewestCells":
        """`cells`, each its row's place, its column's number and its value, as given."""
        places = np.array([one[:2] for one in cells], dtype=np.int64).reshape(-1, 2)
        values = [np.asarray(one[2], dtype=basetypes.NODE_ID).ravel() for one in cells]
        sizes = np.array([value.size for value in values], dtype=np.int64)
        laid = np.concatenate([np.empty(0, dtype=basetypes.NODE_ID), *values])
        laid.flags.writeable = False
        return cls(places[:, 0], places[:, 1], sizes, laid)

    @classmethod
    def joined(cls, parts: list["NewestCells"]) -> "NewestCells":
        """The cells of `parts`, one or more, in the order of their rows' places, a row's
        in the parts' order."""
        held = [part for part in parts if part.row.size] or parts[:1]
        cells = held[0] if len(held) == 1 else cls(*map(np.concatenate, zip(*held)))
        if (cells.row[1:] < cells.row[:-1]).any():
            return cells.picked(np.argsort(cells.row, kind="stable"))
        cells.values.flags.writeable = False
        return cells


def _as_ids(node_ids: typing.Collection[int]) -> np.ndarray:
    """`node_ids`, any sized collection of ids, as one array."""
    if isinstance(node_ids, np.ndarray):
        return node_ids.astype(basetypes.NODE_ID, copy=False)
    return np.fromiter(node_ids, dtype=basetypes.NODE_ID, count=len(node_ids))


def _cut_each(
    rows, columns, end, places: typing.Iterable[int]
) -> tuple[list[tuple[int, int, object]], list[int]]:
    """What `newest_cells` gives of the rows at `places`, of any kind, by each one's
    `cut`: the cells as `NewestCells.laid` takes them."""
    found, lacking = [], []
    for at in places:
        held = {} if rows[at] is None else rows[at].cut(columns, None, end, True)
        if held is None:
            lacking.append(at)
            continue
        for column, cells in held.items():
            found.append((at, columns[column], cells[0].value))
    return found, lacking


def newest_cells(rows, columns, end) -> tuple[NewestCells, list[int]]:
    """
    The newest cell before `end`, microseconds since the epoch or None for any time, of
    each of `columns`, a dict of a column of node ids to its number, of each of `rows`,
    None for one storage lacks; and the places of the rows that lack a cell that could be
    among them, whose cells here are not to be used.
    """
    if _rowdecode is None:
        found, lacking = _cut_each(rows, columns, end, range(len(rows)))
        return NewestCells.laid(found), lacking
    *arrays, lacking, others = _rowdecode.newest_cells(rows, columns, end)
    cells = NewestCells.of(*arrays)
    if others:
        found, short = _cut_each(rows, columns, end, others)
        cells = NewestCells.joined([cells, NewestCells.laid(found)])
        lacking = sorted(lacking + short)
    return cells, lacking


def deserialize_cells(column_dict: dict[attributes._Attribute, list]) -> None:
    """Deserializes, in place, each cell value in `column_dict` by its column."""
    for column, cells in column_dict.items():
        for cell in cells:
            cell.value = column.deserialize(cell.value)


def column_view(column_dict: dict[attributes._Attribute, list], columns):
    """`column_dict`, or only its cells in `columns` when that names one column."""
    if isinstance(columns, attributes._Attribute):
        return column_dict.get(columns, [])
    return column_dict


class LegacyRow:
    """A row as legacy readers see it, `.cells` as {family: {qualifier: [Cell, ...]}}.

    Rows compare by `equal_by` when given, else by their cells, and hash by identity.
    """

    __slots__ = ("cells", "_equal_by")

    def __init__(self, cells: typing.Iterable[tuple[str, bytes, Cell]], equal_by=None):
        families = defaultdict(lambda: defaultdict(list))
        for family, qualifier, cell in cells:
            families[family][qualifier].append(cell)
        self.cells = dict(families)
        self._equal_by = self.cells if equal_by is None else equal_by

    def __eq__(self, other):
        if not isinstance(other, LegacyRow):
            return NotImplemented
        return self._equal_by == other._equal_by

    def __hash__(self):
        return id(self)


class LegacyRows:
    """Rows by key, with a legacy `consume_all` that has nothing left to read."""

    __slots__ = ("rows",)

    def __init__(self, rows: dict[bytes, LegacyRow]):
        self.rows = rows

    def consume_all(self):
        pass


# Calls in flight at once while an op takes, renews, releases or dates its root locks.
LOCK_WORKERS = 8


class _Outcome(typing.NamedTuple):
    """One call of a fanned-out method: its arguments, and its result or error."""

    call: typing.Tuple[typing.Any, ...]
    result: typing.Any
    error: typing.Optional[Exception]

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.result)


def _with_future_roots(root_ids, lookup) -> np.ndarray:
    """`root_ids`, read once, each root with future roots from `lookup` replaced by them.

    A root that `lookup` cannot find raises from that lookup.
    """
    expanded = []
    for root_id in root_ids:
        future = lookup(root_id)
        if not future.size:
            expanded.append(root_id)
        else:
            expanded.extend(future)
    return np.unique(expanded)


_LOCK_FAILED = "Failed to lock root {root}: {error}"
_UNLOCK_FAILED = "Failed to unlock root: {error}"


def key_batches(keys: typing.Sequence, size: int) -> list[typing.Sequence]:
    """`keys` in their order, cut into runs of at most `size` keys each."""
    return [keys[at : at + size] for at in range(0, len(keys), size)]


def fan_out(method, calls, workers: int) -> list[_Outcome]:
    """
    Each `method(*call)` on up to `workers` threads, in the order of `calls`; every call
    runs to its outcome, one failing or not, as the lock callers need.
    """
    outcomes = []
    if not calls:
        return outcomes
    with ThreadPoolExecutor(max_workers=min(workers, len(calls))) as executor:
        futures = [executor.submit(method, *call) for call in calls]
        for call, future in zip(calls, futures):
            try:
                outcomes.append(_Outcome(call, future.result(), None))
            except Exception as error:
                outcomes.append(_Outcome(call, None, error))
    return outcomes


def _log_errors(logger: logging.Logger, outcomes: list[_Outcome], message: str) -> None:
    """Logs each failed outcome's error with `message`, which may name the root."""
    for outcome in outcomes:
        if outcome.error is not None:
            logger.error(message.format(root=outcome.call[0], error=outcome.error))


def _lock_each(
    logger: logging.Logger, lock, unlock, root_ids, operation_id
) -> list[_Outcome]:
    """Locks every root with `lock`; if any refuses, releases them all with `unlock`."""
    calls = [(root_id, operation_id) for root_id in root_ids]
    locked = fan_out(lock, calls, LOCK_WORKERS)
    _log_errors(logger, locked, _LOCK_FAILED)
    if not all(outcome.ok for outcome in locked):
        _log_errors(logger, fan_out(unlock, calls, LOCK_WORKERS), _UNLOCK_FAILED)
    return locked


def log_lock_holders(logger: logging.Logger, prefix: str, cells) -> None:
    """Logs at debug the op ids a lock's `cells` hold, after `prefix`."""
    logger.debug(f"{prefix} operation ids: {[cell.value for cell in cells]}")


def _flatten_log(record: dict[attributes._Attribute, list]) -> datetime:
    """Flattens an op-log `record` to its newest values in place; returns its op time."""
    try:
        timestamp = record[attributes.OperationLogs.OperationTimeStamp][0].value
    except KeyError:
        timestamp = record[attributes.OperationLogs.RootID][0].timestamp
    record.update((column, cells[0].value) for column, cells in record.items())
    return timestamp


def _newest(row: dict[attributes._Attribute, list], column):
    """The newest value of `column` in a read `row`, or None when it holds none."""
    cells = row.get(column)
    return cells[0].value if cells else None


class SimpleClient(ABC):
    """
    Abstract class for interacting with backend data store.
    Eg., BigTableClient for using big table as storage, HBaseClient for Apache HBase.
    """

    backend_name = None
    config_class = None
    default_client_info = None
    # Whether this client reads a fork's table through its sources; plain ones refuse it.
    opens_forks = False
    # The open table's fork marker; None for a plain table.
    marker = None
    # Attribute holding backend's data handle, and that handle's read-only calls;
    # upstream of a fork, only those pass.
    DATA_HANDLE = ""
    READ_CALLS: frozenset[str] = frozenset()

    def __init_subclass__(cls, **kwargs):
        """Registers a subclass declaring ``backend_name``; an incomplete one fails."""
        super().__init_subclass__(**kwargs)
        if "backend_name" not in cls.__dict__:
            return
        missing = [
            name
            for name in ("config_class", "default_client_info")
            if getattr(cls, name, None) is None
        ]
        if missing:
            raise TypeError(
                f"backend client {cls.__name__} must define {', '.join(missing)} to register"
            )
        register_backend(cls)

    def _init_common(self, logger_name, table_meta, lock_expiry, max_row_key_count):
        self.logger = logging.getLogger(logger_name)
        self.logger.setLevel(logging.WARNING)
        if not self.logger.handlers:
            sh = logging.StreamHandler(sys.stdout)
            sh.setLevel(logging.WARNING)
            self.logger.addHandler(sh)
        self._table_meta = table_meta
        self._lock_expiry = lock_expiry
        self._version = None
        self._max_row_key_count = max_row_key_count
        self._root_ext = None

    @property
    def root_ext(self):
        if self._root_ext is None:
            self._root_ext = RootExtension(self)
        return self._root_ext

    def close(self):
        """Override in subclasses to release backend resources."""
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def create_table(self, meta, version: str, column_families=None) -> None:
        """Initialize the table and store associated meta."""
        if self._table_exists():
            raise ValueError(f"{self._table_id} already exists.")
        if column_families is None:
            column_families = DEFAULT_COLUMN_FAMILIES
        self._create_storage(column_families)
        self.add_table_version(version)
        self.update_table_meta(meta)

    @abstractmethod
    def _table_exists(self) -> bool:
        """Whether the table's storage exists."""

    @abstractmethod
    def _create_storage(self, column_families) -> None:
        """Create the table's storage with `column_families`."""

    @abstractmethod
    def mutate_row(self, row_key, val_dict, time_stamp=None):
        """Create a row mutation (does not write to storage).

        Returns a backend-specific mutation object consumed by write().
        """

    def write(
        self, rows, root_ids=None, operation_id=None, slow_retry=True, block_size=2000
    ):
        """Write a list of mutated rows in bulk, and beside it each `SharedCell` in it."""
        if root_ids is not None and operation_id is not None:
            if isinstance(root_ids, int):
                root_ids = [root_ids]
            if not self.renew_locks(root_ids, operation_id):
                raise exceptions.LockingError(
                    f"Root lock renewal failed: operation {operation_id}"
                )
        rows = list(rows)
        shared = [row for row in rows if isinstance(row, SharedCell)]
        if not shared:
            self._write_rows(rows, slow_retry=slow_retry, block_size=block_size)
            return
        rows = [row for row in rows if not isinstance(row, SharedCell)]
        calls = [(self._write_rows, rows, slow_retry, block_size)]
        calls += [(self._add_to_cell, cell) for cell in shared]
        for outcome in fan_out(
            lambda write, *asked: write(*asked), calls, LOCK_WORKERS
        ):
            if outcome.error is not None:
                raise outcome.error

    @abstractmethod
    def _write_rows(self, rows, slow_retry=True, block_size=2000):
        """Backend-specific bulk write implementation."""

    @abstractmethod
    def _add_to_cell(self, cell: SharedCell) -> None:
        """Writes `cell`'s rows beside those its cell holds, which stay whoever else
        writes there meanwhile."""

    def _lock_refused(self, row_key: bytes) -> bool:
        """Whether this table refuses a lock on `row_key` before any compare-and-set.

        A plain table never does; a fork refuses rows an inherited op left half-written.
        """
        return False

    def lock_root(self, node_id, operation_id) -> bool:
        """Locks root node with operation_id to prevent race conditions."""
        if self._lock_refused(serialize_uint64(node_id)):
            return False
        return self._lock_root(node_id, operation_id)

    @abstractmethod
    def _lock_root(self, node_id, operation_id) -> bool:
        """The backend's temporal root lock, asked only once the table allows it."""

    def lock_root_indefinitely(
        self, node_id, operation_id, leased: bool = False
    ) -> bool:
        """
        Locks root node with operation_id until it is unlocked; it never expires. With
        `leased`, only while the root's newest `lock_root` lock is operation_id's, expired
        or not: once another took the root, even for a moment, it is refused.
        """
        if self._lock_refused(serialize_uint64(node_id)):
            return False
        return self._lock_root_indefinitely(node_id, operation_id, leased)

    @abstractmethod
    def _lock_root_indefinitely(self, node_id, operation_id, leased: bool) -> bool:
        """The backend's indefinite root lock, asked only once the table allows it."""

    def unlock_root(self, root_id: np.uint64, operation_id: np.uint64):
        """Unlocks root node that is locked with operation_id."""
        return self.unlock_by_row_key(serialize_uint64(root_id), operation_id)

    def unlock_indefinitely_locked_root(
        self, root_id: np.uint64, operation_id: np.uint64
    ):
        """Unlocks root node that is indefinitely locked with operation_id."""
        return self.unlock_indefinitely_locked_by_row_key(
            serialize_uint64(root_id), operation_id
        )

    @abstractmethod
    def renew_lock(self, node_id, operation_id):
        """Renews existing node lock with operation_id for extended time."""

    @abstractmethod
    def lock_by_row_key(self, row_key, operation_id):
        """Lock an arbitrary row key.

        Same temporal-expiry semantics as `lock_root` but with no
        hierarchy or node-id coupling — the caller owns the row-key
        encoding. Returns True if acquired.
        """

    def lock_by_row_key_with_indefinite(self, row_key, operation_id) -> bool:
        """Temporal lock on a row key that also refuses if an indefinite
        lock cell exists on the same row.

        Row-key counterpart to `lock_root` (which unions both columns in
        its filter). Use for locks that will be upgraded to indefinite:
        without this guard, a fresh temporal acquire could silently
        succeed against a row whose indefinite cell was left set by a
        crashed worker.
        """
        if self._lock_refused(row_key):
            return False
        return self._lock_by_row_key_with_indefinite(row_key, operation_id)

    @abstractmethod
    def _lock_by_row_key_with_indefinite(self, row_key, operation_id) -> bool:
        """The backend's guarded temporal lock, asked only once the table allows it."""

    @abstractmethod
    def _put_if_absent(self, row_key: bytes, column, value) -> bool:
        """Writes `value` to `column`, stamped now, if absent; True if written."""

    def lock_by_row_key_indefinitely(self, row_key, operation_id) -> bool:
        """Acquire the indefinite-column cell on a row key. No expiry;
        persists until released or cleared by operator recovery. Row-key
        counterpart to `lock_root_indefinitely`.
        """
        if self._lock_refused(row_key):
            return False
        return self._lock_by_row_key_indefinitely(row_key, operation_id)

    def _lock_by_row_key_indefinitely(self, row_key, operation_id) -> bool:
        """Shared indefinite lock: never expires, so only an absent cell is taken."""
        return self._put_if_absent(
            row_key, attributes.Concurrency.IndefiniteLock, operation_id
        )

    @abstractmethod
    def unlock_by_row_key(self, row_key, operation_id):
        """Release a lock previously acquired via `lock_by_row_key`.

        Deletes the lock cell only if its value still matches
        `operation_id`, so an expired-then-stolen lock can't be released
        out from under the current holder.
        """

    @abstractmethod
    def unlock_indefinitely_locked_by_row_key(self, row_key, operation_id):
        """Release an indefinite row-key lock previously acquired by
        `lock_by_row_key_indefinitely`. Same value-match safety as
        `unlock_by_row_key`.
        """

    @abstractmethod
    def renew_lock_by_row_key(self, row_key, operation_id):
        """Extend the expiry of a lock acquired via `lock_by_row_key`."""

    @staticmethod
    def get_compatible_timestamp(time_stamp, round_up=False):
        """Datetime time stamp compatible with client's services."""
        return get_compatible_time_stamp(time_stamp, round_up=round_up)

    @abstractmethod
    def read_all_rows(self):
        """Read all rows from the table."""

    @abstractmethod
    def create_column_family(self, family_id, gc_rule=None):
        """Create a column family on the table."""

    @abstractmethod
    def delete_cells(self, mutations, row_keys_to_delete=None):
        """Delete specific cell versions and/or entire rows."""

    @abstractmethod
    def delete_row(self, row_key):
        """Delete an entire row."""

    @abstractmethod
    def _read_byte_row(
        self,
        row_key,
        columns=None,
        start_time=None,
        end_time=None,
        end_time_inclusive=False,
        latest: bool = False,
    ):
        """Read a single row (raw bytes, deserialized by column attribute).

        With `latest`, each column holds only its newest cell within the time range.
        """

    @abstractmethod
    def _read_byte_rows(
        self,
        start_key=None,
        end_key=None,
        end_key_inclusive=False,
        row_keys=None,
        columns=None,
        start_time=None,
        end_time=None,
        end_time_inclusive=False,
        user_id=None,
        latest: bool = False,
        value_from=None,
        whole: bool = False,
        versions: typing.Optional[int] = None,
    ):
        """Read multiple rows (raw bytes, deserialized by column attribute).

        With `latest`, each column holds only its newest cell within the time range, with
        `versions` its newest so many; with `value_from`, only cells whose raw value is at
        least those bytes, and only rows left holding a cell. With `whole`, each row is
        one object whose `cut` gives its cells, as `WholeRow.cut` does, or tells that
        `versions` left out one that could be among them.
        """

    @abstractmethod
    def _delete_meta(self):
        """Delete the table meta row."""

    @property
    def table_meta(self):
        return self._table_meta

    def add_table_version(self, version: str, overwrite: bool = False):
        if not overwrite:
            assert self.read_table_version() is None, self.read_table_version()
        self._version = version
        self._write_cell(
            attributes.TableVersion.key, attributes.TableVersion.Version, version
        )

    def read_table_version(self) -> str:
        version = self._read_cell(
            attributes.TableVersion.key, attributes.TableVersion.Version
        )
        if version is not None:
            self._version = version
        return version

    def update_table_meta(self, meta, overwrite: typing.Optional[bool] = False):
        if overwrite:
            self._delete_meta()
        self._table_meta = meta
        self.write([self.mutate_row(attributes.TableMeta.key, self._meta_row(meta))])

    def _meta_row(self, meta) -> dict[attributes._Attribute, typing.Any]:
        """The meta row's values holding `meta`."""
        return {attributes.TableMeta.Meta: meta}

    def read_table_meta(self):
        row = self._read_byte_row(attributes.TableMeta.key)
        marker = _newest(row, attributes.TableMeta.Fork)
        if marker is not None:
            self._open_fork(marker)
        self._table_meta = _newest(row, attributes.TableMeta.Meta)
        return self._table_meta

    def _open_fork(self, marker: str) -> None:
        """Refuses a fork's table: this client cannot read below its fork time."""
        raise exceptions.ForkTableError(
            f"{self._table_id} is a fork; {type(self).__name__} reads only its own table"
        )

    def _write_cell(self, row_key: bytes, column, value) -> None:
        """Writes `value` to `column` of row `row_key`."""
        self.write([self.mutate_row(row_key, {column: value})])

    def _read_cell(self, row_key: bytes, column):
        """The newest value in `column` of row `row_key`, or None when it holds none."""
        return _newest(self._read_byte_row(row_key), column)

    def read_nodes(
        self,
        start_id=None,
        end_id=None,
        end_id_inclusive=False,
        user_id=None,
        node_ids=None,
        properties=None,
        start_time=None,
        end_time=None,
        end_time_inclusive: bool = False,
        fake_edges: bool = False,
        attr_keys: bool = True,
        latest: bool = False,
        value_from: typing.Optional[bytes] = None,
        keep: bool = True,
        whole: bool = False,
        versions: typing.Optional[int] = None,
    ):
        """
        Storage's rows asked. `keep` is a caching stand-in's: with False it reads the rows
        it does not keep without keeping them. A client with no cache ignores it. With
        `whole`, each row is one object, whose `cut` answers any read of its cells, as
        `WholeRow.cut` does; with `versions` beside it, each column's newest so many cells
        alone, and the cut tells when that is too few.
        """
        del keep
        row_keys = None
        if node_ids is not None:
            node_ids = _as_ids(node_ids)
            if len(node_ids) > self._max_row_key_count:
                node_ids = np.sort(node_ids)
            row_keys = serialize_uint64_batch(node_ids, fake_edges=fake_edges)
        rows = self._read_byte_rows(
            start_key=(
                serialize_uint64(start_id, fake_edges=fake_edges)
                if start_id is not None
                else None
            ),
            end_key=(
                serialize_uint64(end_id, fake_edges=fake_edges)
                if end_id is not None
                else None
            ),
            end_key_inclusive=end_id_inclusive,
            row_keys=row_keys,
            columns=properties,
            start_time=start_time,
            end_time=end_time,
            end_time_inclusive=end_time_inclusive,
            user_id=user_id,
            latest=latest,
            value_from=value_from,
            whole=whole,
            versions=versions,
        )
        if row_keys is None:
            ids = [deserialize_uint64(key, fake_edges=fake_edges) for key in rows]
        else:
            asked = dict(zip(row_keys, node_ids))
            ids = [asked[key] for key in rows]
        if attr_keys or whole:
            return dict(zip(ids, rows.values()))
        return {
            node_id: {k.key: v for k, v in data.items()}
            for node_id, data in zip(ids, rows.values())
        }

    def read_newest(
        self,
        node_ids,
        columns: dict[attributes._Attribute, int],
        end_time=None,
        end_time_inclusive: bool = False,
        keep: bool = True,
    ) -> NewestCells:
        """
        The newest cell before `end_time`, or until it with `end_time_inclusive`, of each of
        `columns`, columns of node ids alone, by the number each is given, of each of
        `node_ids`, asked in any order and given as often as asked. `keep` is a caching
        stand-in's, as `read_nodes`' is.
        """
        del keep
        node_ids = _as_ids(node_ids)
        rows = self.read_nodes(
            node_ids=np.unique(node_ids),
            properties=list(columns),
            end_time=end_time,
            end_time_inclusive=end_time_inclusive,
            latest=True,
            whole=True,
        )
        rows = [rows.get(node) for node in node_ids.tolist()]
        return newest_cells(rows, columns, None)[0]

    def read_node(
        self,
        node_id: np.uint64,
        properties=None,
        start_time=None,
        end_time=None,
        end_time_inclusive: bool = False,
        fake_edges: bool = False,
        latest: bool = False,
    ):
        return self._read_byte_row(
            row_key=serialize_uint64(node_id, fake_edges=fake_edges),
            columns=properties,
            start_time=start_time,
            end_time=end_time,
            end_time_inclusive=end_time_inclusive,
            latest=latest,
        )

    def read_node_ids_holding(
        self,
        start_id: np.uint64,
        end_id: np.uint64,
        column: attributes._Attribute,
        value,
    ) -> np.ndarray:
        """
        The ids from `start_id` to `end_id`, both included, of the rows whose newest
        cell of `column` holds exactly `value`, sorted. A backend that filters on a
        value at the server overrides this read of the range, which compares it here.
        """
        rows = self.read_nodes(
            start_id=start_id, end_id=end_id, end_id_inclusive=True, properties=column
        )
        held = [
            node for node, cells in rows.items() if cells and cells[0].value == value
        ]
        return np.sort(np.array(held, dtype=basetypes.NODE_ID))

    def write_nodes(self, nodes, root_ids=None, operation_id=None):
        pass

    def read_log_entry(
        self, operation_id: np.uint64
    ) -> typing.Tuple[typing.Dict, datetime]:
        log_record = self.read_node(
            operation_id, properties=attributes.OperationLogs.all()
        )
        if len(log_record) == 0:
            return {}, None
        return log_record, _flatten_log(log_record)

    def _read_log_rows(self, operation_ids, **filters):
        """The log rows of `operation_ids`, or of every operation id issued when None."""
        if operation_ids is not None:
            return self.read_nodes(node_ids=operation_ids, **filters)
        return self.read_nodes(
            start_id=np.uint64(0),
            end_id=self.get_max_operation_id(),
            end_id_inclusive=True,
            **filters,
        )

    def read_log_entries(
        self,
        operation_ids=None,
        user_id=None,
        properties=None,
        start_time=None,
        end_time=None,
        end_time_inclusive: bool = False,
        having: attributes._Attribute = None,
        min_duration_ms: typing.Optional[int] = None,
    ):
        """
        Operation log rows by id, each flattened to its newest values and its op time.
        `having` keeps the operations whose row holds that column within the time range:
        storage filters on the column alone, and each row it keeps is then read whole.
        `min_duration_ms` keeps, the same way, those whose newest duration is at least it.
        """
        if properties is None:
            properties = attributes.OperationLogs.all()
        times = dict(
            start_time=start_time,
            end_time=end_time,
            end_time_inclusive=end_time_inclusive,
        )
        value_from = None
        if min_duration_ms is not None:
            if having is not None:
                raise ValueError("pass `having` or `min_duration_ms`, not both")
            having = attributes.OperationLogs.Duration
            value_from = having.serialize(np.uint64(min_duration_ms))
        if having is not None:
            kept = self._read_log_rows(
                operation_ids,
                properties=[having],
                value_from=value_from,
                latest=value_from is not None,
                **times,
            )
            operation_ids = list(kept)
            if not operation_ids:
                return {}
            times = {}
        logs_d = self._read_log_rows(
            operation_ids, user_id=user_id, properties=properties, **times
        )
        if not logs_d:
            return {}
        for record in logs_d.values():
            record["timestamp"] = _flatten_log(record)
        return logs_d

    def lock_roots(
        self,
        root_ids: typing.Sequence[np.uint64],
        operation_id: np.uint64,
        future_root_ids_d: dict[np.uint64, np.ndarray],
        max_tries: int = 1,
        waittime_s: float = 0.5,
    ) -> typing.Tuple[bool, typing.Iterable]:
        i_try = 0
        while i_try < max_tries:
            root_ids = _with_future_roots(root_ids, future_root_ids_d.__getitem__)
            locked = _lock_each(
                self.logger, self.lock_root, self.unlock_root, root_ids, operation_id
            )
            if all(outcome.ok for outcome in locked):
                return True, root_ids
            time.sleep(waittime_s)
            i_try += 1
            self.logger.debug(f"Try {i_try}")
        return False, root_ids

    def lock_roots_indefinitely(
        self,
        root_ids: typing.Sequence[np.uint64],
        operation_id: np.uint64,
        future_root_ids_d: dict[np.uint64, np.ndarray],
        leased: bool = False,
    ) -> typing.Tuple[bool, typing.Iterable, typing.Iterable]:
        """`lock_root_indefinitely` for each of `root_ids`, or for none of them."""
        root_ids = _with_future_roots(root_ids, future_root_ids_d.get)
        locked = _lock_each(
            self.logger,
            partial(self.lock_root_indefinitely, leased=leased),
            self.unlock_indefinitely_locked_root,
            root_ids,
            operation_id,
        )
        failed_to_lock = [
            outcome.call[0]
            for outcome in locked
            if outcome.error is not None or outcome.result is False
        ]
        return all(outcome.ok for outcome in locked), root_ids, failed_to_lock

    def renew_locks(self, root_ids: np.uint64, operation_id: np.uint64) -> bool:
        calls = [(root_id, operation_id) for root_id in root_ids]
        for outcome in fan_out(self.renew_lock, calls, LOCK_WORKERS):
            root_id = outcome.call[0]
            if outcome.error is not None:
                self.logger.error(
                    f"Exception during renew_lock({root_id}): {outcome.error}"
                )
                return False
            if not outcome.result:
                self.logger.warning(f"renew_lock failed - {root_id}")
                return False
        return True

    def get_lock_timestamp(
        self, root_id: np.uint64, operation_id: np.uint64
    ) -> typing.Union[datetime, None]:
        row = self.read_node(root_id, properties=attributes.Concurrency.Lock)
        if len(row) == 0:
            self.logger.warning(f"No lock found for {root_id}")
            return None
        if row[0].value != operation_id:
            self.logger.warning(f"{root_id} not locked with {operation_id}")
            return None
        return row[0].timestamp

    def get_consolidated_lock_timestamp(
        self,
        root_ids: typing.Sequence[np.uint64],
        operation_ids: typing.Sequence[np.uint64],
    ) -> typing.Union[datetime, None]:
        if len(root_ids) == 0:
            return None
        calls = list(zip(root_ids, operation_ids))
        timestamps = []
        for outcome in fan_out(self.get_lock_timestamp, calls, LOCK_WORKERS):
            if outcome.error is not None:
                root_id, op_id = outcome.call
                self.logger.warning(f"({root_id}, {op_id}): {outcome.error}")
                return None
            if outcome.result is None:
                return None
            timestamps.append(outcome.result)
        if not timestamps:
            return None
        return np.min(timestamps)


class ClientWithIDGen(SimpleClient):
    """
    Abstract class for client to backend data store that has support for generating IDs.
    If not, something else can be used but these methods need to be implemented.
    Eg., Big Table row cells can be used to generate unique IDs.
    """

    @abstractmethod
    def _get_ids_range(self, key: bytes, size: int) -> typing.Tuple:
        """Atomically increment counter and return (min, max) range."""

    def create_node_ids(
        self, chunk_id: np.uint64, size: int, root_chunk=False
    ) -> np.ndarray:
        if root_chunk:
            new_ids = self._get_root_segment_ids_range(chunk_id, size)
        else:
            low, high = self._get_ids_range(counter_key(chunk_id), size)
            low, high = basetypes.SEGMENT_ID.type(low), basetypes.SEGMENT_ID.type(high)
            new_ids = np.arange(low, high + np.uint64(1), dtype=basetypes.SEGMENT_ID)
        return new_ids | chunk_id

    def create_node_id(
        self, chunk_id: np.uint64, root_chunk=False
    ) -> basetypes.NODE_ID:
        return self.create_node_ids(chunk_id, 1, root_chunk=root_chunk)[0]

    def set_max_node_id(self, chunk_id: np.uint64, node_id: np.uint64) -> None:
        """Set max segment ID for a given chunk."""
        size = int(np.uint64(chunk_id) ^ np.uint64(node_id))
        self._get_ids_range(counter_key(chunk_id), size)

    def get_max_node_id(
        self, chunk_id: basetypes.CHUNK_ID, root_chunk=False
    ) -> basetypes.NODE_ID:
        if root_chunk:
            max_value = 0
            for shard in range(COUNTER_SHARDS):
                value = self._read_counter(counter_shard_key(chunk_id, shard))
                val = shard_segment_id(basetypes.SEGMENT_ID.type(value), shard)
                max_value = val if val > max_value else max_value
            return chunk_id | basetypes.SEGMENT_ID.type(max_value)
        value = self._read_counter(counter_key(chunk_id))
        return chunk_id | basetypes.SEGMENT_ID.type(value)

    def create_operation_id(self):
        """The ID of a new operation, given to no other, and below every node's: the rows
        of both are keyed by their IDs. IDs of operations are in no order to rely on."""
        return self._get_ids_range(attributes.OperationLogs.key, 1)[1]

    def get_max_operation_id(self):
        return self._read_counter(attributes.OperationLogs.key)

    def _read_counter(self, key: bytes):
        """The newest value of the id counter in row `key`; zero when it holds none."""
        column = attributes.Concurrency.Counter
        row = self._read_byte_row(key, columns=column)
        return row[0].value if row else column.basetype(0)

    def _get_root_segment_ids_range(
        self, chunk_id: basetypes.CHUNK_ID, size: int = 1, counter: int = None
    ) -> np.ndarray:
        n_counters = np.uint64(COUNTER_SHARDS)
        counter = (
            np.uint64(counter % n_counters)
            if counter
            else np.uint64(np.random.randint(0, n_counters))
        )
        min_, max_ = self._get_ids_range(
            key=counter_shard_key(chunk_id, counter), size=size
        )
        return np.arange(
            shard_segment_id(min_, counter),
            shard_segment_id(max_, counter) + np.uint64(1),
            n_counters,
            dtype=basetypes.SEGMENT_ID,
        )


class OperationLogger(ABC):
    """
    Abstract class for the backend data store that holds the operation logs.
    Eg., BigTableClient can be used to store logs in Google BigTable.
    """
