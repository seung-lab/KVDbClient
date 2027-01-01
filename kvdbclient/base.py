import secrets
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
from . import overlap
from .serializers import pad_node_id
from .serializers import serialize_key
from .serializers import serialize_uint64
from .serializers import serialize_uint64_batch
from .serializers import deserialize_uint64
from .extensions import RootExtension
from .id_arrays import unique
from .registry import register_backend
from .rows import Cell
from .rows import NewestCells
from .rows import newest_cells
from .utils import get_compatible_time_stamp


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
# The bits of an operation id that count the operations of one row, below its number.
OPERATION_COUNT_BITS = 44


class OperationRow(typing.NamedTuple):
    """
    One of the rows that operation ids are counted in. Its `number` opens each id it hands
    out, so none is another row's, and those of row 0 are the lowest.
    """

    number: int

    @property
    def key(self) -> bytes:
        """The row's key in storage."""
        key = attributes.OperationLogs.key
        return key + b"_%d" % self.number if self.number else key

    def ids(self, low: int, high: int) -> np.ndarray:
        """The ids of its counts `low` to `high`, ascending."""
        if high >> OPERATION_COUNT_BITS:
            raise RuntimeError(f"{self.key} has handed out all of its operation ids")
        first = self.number << OPERATION_COUNT_BITS
        return np.arange(first + low, first + high + 1, dtype=basetypes.OPERATION_ID)


#: Every row that counts operations. Row 0 counts a table's, or in its place, for a client
#: with `sharded_operation_ids`, all the others: the store adds to one row one ask after
#: another.
OPERATION_ROWS = tuple(OperationRow(number) for number in range(COUNTER_SHARDS + 1))
#: The first number above every operation id, below 2**53 and below every node's id.
OPERATION_IDS_END = np.uint64(len(OPERATION_ROWS) << OPERATION_COUNT_BITS)


def _drawn_shard() -> int:
    """One of the `COUNTER_SHARDS` rows that ids are counted over, by the system's
    randomness: by numpy's, the processes forked from one server would all draw alike.
    """
    return secrets.randbelow(COUNTER_SHARDS)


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


class RowsAlike(typing.NamedTuple):
    """
    The same cells for each of many nodes: `write` takes it for so many rows of
    `mutate_row`, each of which lands or fails by itself, as those do.
    """

    node_ids: np.ndarray
    cells: dict[attributes._Attribute, typing.Any]
    time_stamp: typing.Optional[datetime] = None

    def rows(self, mutate_row) -> list[object]:
        """Its rows one by one, as `mutate_row`, a client's, gives each."""
        keys = serialize_uint64_batch(self.node_ids)
        return [mutate_row(key, self.cells, self.time_stamp) for key in keys]


class CounterRow(typing.NamedTuple):
    """The chunk a counter row counts for, and its shard; None for the unsharded row."""

    chunk_id: np.uint64
    shard: typing.Optional[int]


def counter_row(key: bytes) -> CounterRow:
    """What `counter_key` or `counter_shard_key` built `key` from."""
    chunk, _, shard = key[1:].partition(b"_")
    return CounterRow(np.uint64(int(chunk)), int(shard) if shard else None)


def _as_ids(node_ids: typing.Collection[int]) -> np.ndarray:
    """`node_ids`, any sized collection of ids, as one array."""
    if isinstance(node_ids, np.ndarray):
        return node_ids.astype(basetypes.NODE_ID, copy=False)
    return np.fromiter(node_ids, dtype=basetypes.NODE_ID, count=len(node_ids))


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
    return unique(expanded)


_LOCK_FAILED = "Failed to lock root {root}: {error}"
_UNLOCK_FAILED = "Failed to unlock root: {error}"


def key_batches(keys: typing.Sequence, size: int) -> list[typing.Sequence]:
    """`keys` in their order, cut into runs of at most `size` keys each."""
    return [keys[at : at + size] for at in range(0, len(keys), size)]


def fan_out(method, calls, workers: int, turns: bool = False) -> list[_Outcome]:
    """
    Each `method(*call)`, up to `workers` of them at once, in the order of `calls`; every
    call runs to its outcome, one failing or not, as the lock callers need. With `turns`,
    a client's `takes_turns`, they run on the calling thread, else on threads of theirs.
    """

    def outcome(call) -> _Outcome:
        try:
            return _Outcome(call, method(*call), None)
        except Exception as error:
            return _Outcome(call, None, error)

    calls = list(calls)
    if turns:
        return [
            one
            for batch in key_batches(calls, workers)
            for one in overlap.together(*(partial(outcome, call) for call in batch))
        ]
    if not calls:
        return []
    with ThreadPoolExecutor(max_workers=min(workers, len(calls))) as executor:
        return list(executor.map(outcome, calls))


def all_of(method, calls, workers: int, turns: bool = False) -> list[object]:
    """What each call of `fan_out` gives; the first of them that failed raises, once every
    one has ended."""
    outcomes = fan_out(method, calls, workers, turns)
    for outcome in outcomes:
        if outcome.error is not None:
            raise outcome.error
    return [outcome.result for outcome in outcomes]


def _log_errors(logger: logging.Logger, outcomes: list[_Outcome], message: str) -> None:
    """Logs each failed outcome's error with `message`, which may name the root."""
    for outcome in outcomes:
        if outcome.error is not None:
            logger.error(message.format(root=outcome.call[0], error=outcome.error))


def _lock_each(
    logger: logging.Logger, lock, unlock, root_ids, operation_id, turns: bool
) -> list[_Outcome]:
    """Locks every root with `lock`; if any refuses, releases them all with `unlock`."""
    calls = [(root_id, operation_id) for root_id in root_ids]
    locked = fan_out(lock, calls, LOCK_WORKERS, turns)
    _log_errors(logger, locked, _LOCK_FAILED)
    if not all(outcome.ok for outcome in locked):
        unlocked = fan_out(unlock, calls, LOCK_WORKERS, turns)
        _log_errors(logger, unlocked, _UNLOCK_FAILED)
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
    # Whether its calls give way while they wait, as `overlap` has it, so that several run
    # side by side on the thread that makes them.
    takes_turns = False
    # Whether this client reads a fork's table through its sources; plain ones refuse it.
    opens_forks = False
    # The open table's fork marker; None for a plain table.
    marker = None
    # Attribute holding backend's data handle, and that handle's read-only calls;
    # upstream of a fork, only those pass.
    DATA_HANDLE = ""
    READ_CALLS: frozenset[str] = frozenset()
    # `rows.newest_cells` of whole rows this client read; a backend that keeps its rows
    # another way may cut many of them at once.
    newest_cells = staticmethod(newest_cells)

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
        """Write a list of mutated rows and `RowsAlike` in bulk, and beside it each
        `SharedCell` in it."""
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
        all_of(
            lambda write, *asked: write(*asked), calls, LOCK_WORKERS, self.takes_turns
        )

    @abstractmethod
    def _write_rows(self, rows, slow_retry=True, block_size=2000):
        """Backend-specific bulk write implementation, of rows and `RowsAlike`."""

    def _each_row(self, rows) -> list[object]:
        """`rows`, each `RowsAlike` among them as rows of its own."""
        each = []
        for row in rows:
            each += row.rows(self.mutate_row) if isinstance(row, RowsAlike) else [row]
        return each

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

    def release_root(self, root_id: np.uint64, operation_id: np.uint64) -> bool:
        """
        Unlocks root node of both locks of operation_id, once what it locked the node for
        indefinitely is done. False, and neither is let go of, where it does not hold it
        so. A lock another operation has on the node stays.
        """
        held = bool(self.unlock_indefinitely_locked_root(root_id, operation_id))
        if held:
            self.unlock_root(root_id, operation_id)
        return held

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
    def update_column_family(self, column_family: ColumnFamilyConfig) -> None:
        """Give a column family of the table the limits of `column_family` in place of its
        own. What is past them already goes as well, whenever storage next compacts."""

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
            node_ids=unique(node_ids),
            properties=list(columns),
            end_time=end_time,
            end_time_inclusive=end_time_inclusive,
            latest=True,
            whole=True,
        )
        rows = [rows.get(node) for node in node_ids.tolist()]
        return self.newest_cells(rows, columns, None)[0]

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
        """The log rows of `operation_ids`, or of every operation when None."""
        if operation_ids is not None:
            return self.read_nodes(node_ids=operation_ids, **filters)
        return self.read_nodes(
            start_id=np.uint64(0), end_id=OPERATION_IDS_END, **filters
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
                self.logger,
                self.lock_root,
                self.unlock_root,
                root_ids,
                operation_id,
                self.takes_turns,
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
            self.takes_turns,
        )
        failed_to_lock = [
            outcome.call[0]
            for outcome in locked
            if outcome.error is not None or outcome.result is False
        ]
        return all(outcome.ok for outcome in locked), root_ids, failed_to_lock

    def renew_locks(self, root_ids: np.uint64, operation_id: np.uint64) -> bool:
        calls = [(root_id, operation_id) for root_id in root_ids]
        for outcome in fan_out(self.renew_lock, calls, LOCK_WORKERS, self.takes_turns):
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
        for outcome in fan_out(
            self.get_lock_timestamp, calls, LOCK_WORKERS, self.takes_turns
        ):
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

    #: Whether it counts operations over many rows, so that no row is asked by every edit.
    #: Whoever opens a table sets it, where that table asks for it.
    sharded_operation_ids = False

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

    def create_operation_id(self) -> np.uint64:
        """The ID of a new operation, given to no other, and below every node's: the rows
        of both are keyed by their IDs. One row counts them, each ID above the one before;
        with `sharded_operation_ids` they are in no order, so none is to be relied on. Who
        asks logs the operation within `safe_time.SETTLE`, or never."""
        number = 1 + _drawn_shard() if self.sharded_operation_ids else 0
        return self._count_operations(OPERATION_ROWS[number], 1)[0]

    def _count_operations(self, row: OperationRow, count: int) -> np.ndarray:
        """The next `count` operation IDs of `row`."""
        return row.ids(*map(int, self._get_ids_range(row.key, count)))

    def operation_counts(self) -> dict[OperationRow, int]:
        """How many operation IDs each row has handed out, by one read; none of a row that
        has handed out none."""
        counter = attributes.Concurrency.Counter
        keys = [row.key for row in OPERATION_ROWS]
        held = self._read_byte_rows(row_keys=keys, columns=counter, latest=True)
        counts = {
            row: int(held[row.key][0].value)
            for row in OPERATION_ROWS
            if row.key in held
        }
        return {row: count for row, count in counts.items() if count}

    def get_max_operation_id(self) -> np.uint64:
        """The highest operation ID handed out, by any row; zero for none."""
        counts = self.operation_counts().items()
        highest = [row.ids(count, count)[0] for row, count in counts]
        return max(highest, default=np.uint64(0))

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
            np.uint64(counter % n_counters) if counter else np.uint64(_drawn_shard())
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
