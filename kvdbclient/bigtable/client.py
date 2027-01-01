# pylint: disable=invalid-name, missing-docstring, line-too-long
# pylint: disable=logging-fstring-interpolation, too-many-arguments

import atexit
import functools
import importlib
import threading
import time
import typing
import logging
import weakref
from datetime import datetime
from datetime import timedelta

import numpy as np
from google.cloud import bigtable
from google.cloud.bigtable.data import BigtableDataClient
from google.cloud.bigtable.data import ReadRowsQuery
from google.cloud.bigtable.data import RowRange
from google.cloud.bigtable.data.mutations import SetCell
from google.cloud.bigtable.data.mutations import DeleteRangeFromColumn
from google.cloud.bigtable.data.mutations import DeleteAllFromRow
from google.cloud.bigtable.data.mutations import RowMutationEntry
from google.cloud.bigtable.data.read_modify_write_rules import IncrementRule
from google.cloud.bigtable.data.exceptions import MutationsExceptionGroup
from google.cloud.bigtable.data.exceptions import ShardedReadRowsExceptionGroup
from google.cloud.bigtable.column_family import GCRuleIntersection
from google.cloud.bigtable.column_family import MaxAgeGCRule
from google.cloud.bigtable.column_family import MaxVersionsGCRule
from google.cloud.bigtable.data.row_filters import RowFilter
from google.cloud.bigtable.data.row_filters import RowFilterChain
from google.cloud.bigtable_v2.types import MutateRowsRequest
from google.cloud.bigtable_v2.types import Mutation
from google.api_core.exceptions import DeadlineExceeded
from google.api_core.exceptions import GoogleAPICallError
from google.api_core.exceptions import ServiceUnavailable
from tenacity import retry
from tenacity import retry_if_exception_type
from tenacity import stop_after_attempt
from tenacity import wait_exponential

from . import utils
from . import BigTableConfig
from . import get_client_info
from .channel import data_client as make_data_client
from .rowdecode import _rowdecode
from .rowdecode import newest_cells
from ..base import ClientWithIDGen
from ..base import ColumnFamilyConfig
from ..base import LegacyRow
from ..base import LegacyRows
from ..base import OperationLogger
from ..base import RowsAlike
from ..base import SharedCell
from ..base import all_of
from ..base import column_view
from ..base import deserialize_cells
from ..base import key_batches
from ..base import log_lock_holders
from .. import attributes
from .. import basetypes
from .. import exceptions
from .. import overlap
from ..rows import Cell
from ..rows import WholeRow
from ..serializers import deserialize_uint64
from ..serializers import serialize_uint64
from ..serializers import serialize_uint64_batch

_LOG = logging.getLogger(__name__)
try:
    from . import rows as _rows
except ImportError as _lacking:  # no compiled decoder, or a library without its helpers
    _rows = None
    if _rowdecode is not None:
        _LOG.warning("reads go by the library's path: %r", _lacking)
#: Held while a read failing on a helper of the library's turns the decoder off.
_ROWS_OFF = threading.Lock()

CHECK_AND_MUTATE_TIMEOUT_S = 30.0
#: What one request of a bulk write holds before the next is begun, mutations and bytes of
#: values, and how many are out at once: 8, and 100 MB, are what the library's own batcher
#: has under way, which would start three pools of threads for each `write`.
BULK_MUTATIONS, BULK_BYTES, BULK_WORKERS = 1000, 12 * 2**20, 8
#: The fewest `RowsAlike` that go out as requests of their own, others beside them.
LEAST_ALIKE = 100
#: The longest one try of a bulk write may take.
ATTEMPT_S = 20.0
#: A `SetCell` timestamp that has the server stamp the cell from its own clock.
SERVER_TIME_MICROS = -1
#: Where a data client sends its calls: where the library would send them. Told so, the
#: library starts no writer of its own metrics to Cloud Monitoring, which holds a thread
#: and slows every call.
ENDPOINT = "bigtable.googleapis.com"


def _datetime_to_micros(dt: datetime) -> int:
    """Convert datetime to microseconds for bigtable mutations."""
    return int(dt.timestamp() * 1_000_000)


def _set_cell(column: attributes._Attribute, value, timestamp_micros) -> SetCell:
    """SetCell of `value` in `column`, at `timestamp_micros`.

    None stamps it from this process's clock, `SERVER_TIME_MICROS` from the server's.
    """
    return SetCell(
        family=column.family_id,
        qualifier=column.key,
        new_value=column.serialize(value),
        timestamp_micros=timestamp_micros,
    )


def _set_lock_mutation(
    lock_column: attributes._Attribute, operation_id: np.uint64
) -> SetCell:
    """SetCell of `operation_id` in `lock_column`, stamped by the server's clock."""
    return _set_cell(lock_column, operation_id, SERVER_TIME_MICROS)


def _delete_range(
    column: attributes._Attribute, start_micros=None, end_micros=None
) -> DeleteRangeFromColumn:
    """Deletes `column`'s cells from `start_micros` until `end_micros`; None is open."""
    return DeleteRangeFromColumn(
        family=column.family_id,
        qualifier=column.key,
        start_timestamp_micros=start_micros,
        end_timestamp_micros=end_micros,
    )


def _client_kwargs(config: BigTableConfig, **extra) -> dict[str, object]:
    """A client's keywords for `config`'s project, with its credentials when set."""
    kwargs = dict(project=config.PROJECT, **extra)
    if config.CREDENTIALS:
        kwargs["credentials"] = config.CREDENTIALS
    return kwargs


def _close_quietly(data_client) -> None:
    """Closes `data_client`, ignoring one already closed or broken."""
    try:
        data_client.close()
    except Exception:
        pass


#: The data clients of this process's clients not yet collected.
_open_data_clients = weakref.WeakSet()


def _end_channel_refreshes() -> None:
    """Ends the channel refresh of every data client a client of this process still holds.

    The clients stay open: a thread may outlive the main one and still use its client, and
    a forked child runs this on its parent's clients, whose close would wait for a refresh
    the child has no thread of. `Client._finalizer` closes them, once every thread ended.
    """
    for data_client in list(_open_data_clients):
        data_client._is_closed.set()


def _end_channel_refreshes_at_shutdown() -> None:
    """Has the interpreter end channel refreshes before it joins thread-pool threads.

    A data client's refresh waits 35 to 45 minutes in a pool thread for the client to
    close, and `atexit` runs only after pool threads are joined. Threading's shutdown
    hooks run before, the last registered first, so the pool's own hook, which joins, is
    registered first by importing its module.
    """
    importlib.import_module("concurrent.futures.thread")
    register = getattr(threading, "_register_atexit", atexit.register)
    register(_end_channel_refreshes)


_end_channel_refreshes_at_shutdown()


def _read_natively(table, *asked) -> typing.Optional[dict]:
    """
    The rows `rows.read` gives for `asked`, or None while the compiled decoder is
    off. Any such read failing with an AttributeError or TypeError from a helper of
    the library's or `rows.py`, its retries included, turns it off for the process,
    logged once, and gives None, so that read takes the library's path.
    """
    global _rows  # pylint: disable=global-statement
    native = _rows
    if native is None:
        return None
    try:
        return native.read(table, *asked)
    except (AttributeError, TypeError) as error:
        if not native.broke(error):
            raise
        with _ROWS_OFF:
            if _rows is native:
                _rows = None
                _LOG.warning(
                    "reads leave the compiled decoder for the library's path: %r",
                    error,
                    exc_info=error,
                )
        return None


_MUTATION, _ENTRY = Mutation.pb(), MutateRowsRequest.Entry.pb()
_REQUEST = MutateRowsRequest.pb()


class _Entry(RowMutationEntry):
    """The mutations of one row, whose message for a bulk write is built in one step: the
    library's own way wraps each of its parts, at ten times the cost. It is taken where
    this one fails, as it knows its own shape and says best what is wrong."""

    def _to_pb(self) -> MutateRowsRequest.Entry:
        try:
            mutations = [_MUTATION(**one._to_dict()) for one in self.mutations]
            entry = _ENTRY(row_key=self.row_key, mutations=mutations)
        except (AttributeError, TypeError, ValueError):
            return super()._to_pb()
        return MutateRowsRequest.Entry.wrap(entry)


def _repeated(table, keys: list[bytes], entry: RowMutationEntry) -> MutateRowsRequest:
    """The bulk write of `entry`'s mutations to each of `keys`, every one as long as its
    own: the message of one row, its bytes once more around each key."""
    named = _REQUEST(table_name=table.table_name, app_profile_id=table.app_profile_id)
    one = _REQUEST(entries=[MutateRowsRequest.Entry.pb(entry._to_pb())])
    before, after = one.SerializeToString().split(entry.row_key, 1)
    rows = before + (after + before).join(keys) + after
    return MutateRowsRequest.deserialize(named.SerializeToString() + rows)


def _within(timeout: float) -> dict[str, float]:
    """How long the library may take over a bulk write, and over each try of it."""
    return {"operation_timeout": timeout, "attempt_timeout": min(timeout, ATTEMPT_S)}


def _bytes(entry: RowMutationEntry) -> int:
    """Those of the values `entry` writes."""
    return sum(len(getattr(one, "new_value", b"")) for one in entry.mutations)


def _bulks(entries: list[RowMutationEntry]) -> list[list[RowMutationEntry]]:
    """`entries` in their order, cut where one bulk write is full."""
    bulks, count, size = [], 0, 0
    for entry in entries:
        if not bulks or count >= BULK_MUTATIONS or size >= BULK_BYTES:
            bulks.append([])
            count = size = 0
        bulks[-1].append(entry)
        count += len(entry.mutations)
        size += _bytes(entry)
    return bulks


def _bulks_alike(
    keys: list[bytes], entry: RowMutationEntry
) -> list[tuple[list[bytes], RowMutationEntry]]:
    """`keys` cut as `_bulks` cuts so many rows of `entry`'s mutations, each run with it."""
    most = min(
        BULK_MUTATIONS // len(entry.mutations), BULK_BYTES // (_bytes(entry) or 1)
    )
    return [(some, entry) for some in key_batches(keys, max(most, 1))]


def _row_range(start_key: bytes, end_key: bytes, end_inclusive: bool) -> RowRange:
    """The rows from `start_key`, included, to `end_key`, included when `end_inclusive`."""
    return RowRange(
        start_key=start_key,
        end_key=end_key,
        start_is_inclusive=True,
        end_is_inclusive=end_inclusive,
    )


def _gc_rule(column_family: ColumnFamilyConfig):
    """`column_family`'s garbage-collection rule, or None when it keeps every cell."""
    rules = []
    if column_family.max_versions is not None:
        rules.append(MaxVersionsGCRule(column_family.max_versions))
    if column_family.max_age is not None:
        rules.append(MaxAgeGCRule(column_family.max_age))
    if not rules:
        return None
    if len(rules) == 1:
        return rules[0]
    return GCRuleIntersection(rules)


class Client(ClientWithIDGen, OperationLogger):
    config_class = BigTableConfig
    DATA_HANDLE = "_table"
    READ_CALLS = frozenset(
        {"read_row", "read_rows", "read_rows_sharded", "read_rows_stream"}
    )
    newest_cells = staticmethod(newest_cells)

    @staticmethod
    def default_client_info():
        return get_client_info(admin=True, read_only=False)

    def __init__(
        self,
        table_id: str,
        config: BigTableConfig = BigTableConfig(),
        table_meta=None,
        lock_expiry: timedelta = timedelta(minutes=3),
        data_client: typing.Optional[BigtableDataClient] = None,
    ):
        # Store config for lazy admin client creation
        self._config = config
        self._table_id = table_id
        self.__admin_table = None

        # A data client passed in is shared, and closed only by the client that made it.
        owns_data_client = data_client is None
        if owns_data_client:
            data_client = make_data_client(
                **_client_kwargs(config, client_options={"api_endpoint": ENDPOINT})
            )
        self._data_client = data_client
        self._table = self._data_client.get_table(
            config.INSTANCE,
            table_id,
            # Read rows
            default_read_rows_operation_timeout=600.0,
            default_read_rows_attempt_timeout=20.0,
            # Mutate rows (batch)
            default_mutate_rows_retryable_errors=(
                DeadlineExceeded,
                ServiceUnavailable,
            ),
            default_mutate_rows_operation_timeout=lock_expiry.total_seconds(),
            default_mutate_rows_attempt_timeout=60.0,
            # Single-row ops; lock compare-and-sets pass CHECK_AND_MUTATE_TIMEOUT_S
            default_operation_timeout=60.0,
            default_attempt_timeout=20.0,
            default_retryable_errors=(DeadlineExceeded, ServiceUnavailable),
        )

        self._init_common(
            logger_name=f"{config.PROJECT}/{config.INSTANCE}/{table_id}",
            table_meta=table_meta,
            lock_expiry=lock_expiry,
            max_row_key_count=config.MAX_ROW_KEY_COUNT,
        )
        self._finalizer = None
        if owns_data_client:
            self._finalizer = weakref.finalize(self, _close_quietly, self._data_client)
            _open_data_clients.add(self._data_client)

    def close(self):
        if self._finalizer is not None:
            self._finalizer()

    @property
    def takes_turns(self) -> bool:
        """Its calls over a lane give way, where turns can be taken."""
        laned = getattr(self._data_client, "laned", None)
        return laned is not None and overlap.greenlet is not None

    @property
    def _admin_table(self):
        if self.__admin_table is None:
            kwargs = _client_kwargs(self._config, admin=self._config.ADMIN)
            instance = bigtable.Client(**kwargs).instance(self._config.INSTANCE)
            self.__admin_table = instance.table(self._table_id)
        return self.__admin_table

    def _table_exists(self) -> bool:
        return self._admin_table.exists()

    def _create_storage(self, column_families) -> None:
        self._admin_table.create()
        for column_family in column_families:
            self.create_column_family(column_family)

    def create_column_family(self, family_id, gc_rule=None):
        if isinstance(family_id, ColumnFamilyConfig):
            gc_rule = _gc_rule(family_id)
            family_id = family_id.family_id
        f = self._admin_table.column_family(family_id, gc_rule=gc_rule)
        f.create()

    def update_column_family(self, column_family: ColumnFamilyConfig) -> None:
        name, rule = column_family.family_id, _gc_rule(column_family)
        self._admin_table.column_family(name, gc_rule=rule).update()

    def mutate_row(
        self,
        row_key: bytes,
        val_dict: typing.Dict[attributes._Attribute, typing.Any],
        time_stamp: typing.Optional[datetime] = None,
    ) -> RowMutationEntry:
        ts_micros = _datetime_to_micros(time_stamp) if time_stamp else None
        mutations = [
            _set_cell(column, value, ts_micros) for column, value in val_dict.items()
        ]
        return _Entry(row_key, mutations)

    def _write_rows(self, rows, slow_retry=True, block_size=10000):
        others, alike = [], []
        for row in rows:
            if isinstance(row, RowsAlike) and len(row.node_ids) >= LEAST_ALIKE:
                keys = serialize_uint64_batch(row.node_ids)
                entry = self.mutate_row(keys[0], row.cells, row.time_stamp)
                alike += _bulks_alike(keys, entry)
            else:
                others.append(row)
        others = self._each_row(others)
        if not others and not alike:
            return

        timeout = self._lock_expiry.total_seconds() if slow_retry else 30.0
        try:
            if len(others) == 1 and not alike:
                [entry] = others
                self._table.mutate_row(
                    entry.row_key,
                    list(entry.mutations),
                    operation_timeout=timeout,
                )
            else:
                # On a table above a fork this look is refused, before anything is sent.
                write = self._table.bulk_mutate_rows
                within = functools.partial(write, **_within(timeout))
                calls = [(within, bulk) for bulk in _bulks(others)]
                calls += [(self._write_alike, write, timeout, *bulk) for bulk in alike]
                all_of(
                    lambda does, *asked: does(*asked),
                    calls,
                    BULK_WORKERS,
                    self.takes_turns,
                )
        except MutationsExceptionGroup as exc:
            raise exceptions.KVDBClientError(f"Bulk write failed: {exc}") from exc

    def _write_alike(
        self,
        write: typing.Callable[..., None],
        timeout: float,
        keys: list[bytes],
        entry: RowMutationEntry,
    ) -> None:
        """
        One bulk write of `entry`'s mutations to each of `keys`, tried once as the one
        message `_repeated` makes. Every row it does not see landed, whatever kept it, is
        left to `write`, the library's, which knows what is tried again and how a row that
        fails is told of: with its time in each cell, one that landed unseen is the same
        once more.
        """
        began, landed = time.monotonic(), set()
        try:
            # Half the time at most, so that the library has as much left.
            answers = self._table.client._gapic_client.mutate_rows(
                request=_repeated(self._table, keys, entry),
                timeout=min(timeout / 2, ATTEMPT_S),
                retry=None,
            )
            for answer in answers:
                landed.update(
                    one.index for one in answer.entries if not one.status.code
                )
        except (GoogleAPICallError, AttributeError, TypeError, ValueError):
            pass
        left = [key for at, key in enumerate(keys) if at not in landed]
        if left:
            entries = [_Entry(key, entry.mutations) for key in left]
            write(entries, **_within(timeout - (time.monotonic() - began)))

    def _check_and_mutate(
        self, row_key: bytes, predicate: RowFilter, **case_mutations
    ) -> bool:
        """Mutates `row_key` by whether `predicate` matches; True when it matched.

        Takes the table's `true_case_mutations` and `false_case_mutations`
        keywords, under the one compare-and-set timeout.
        """
        return self._table.check_and_mutate_row(
            row_key,
            predicate=predicate,
            operation_timeout=CHECK_AND_MUTATE_TIMEOUT_S,
            **case_mutations,
        )

    # Safe to run again when an answer was lost: rows that landed are not added twice.
    @retry(
        retry=retry_if_exception_type((DeadlineExceeded, ServiceUnavailable)),
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=0.1, max=2),
        reraise=True,
    )
    def _add_to_cell(self, cell: SharedCell) -> None:
        at, held = _datetime_to_micros(cell.time_stamp), None
        in_cell = utils.get_cell_filter(cell.column, cell.time_stamp)
        while (value := cell.joined(held)) != held:
            mutation = SetCell(cell.column.family_id, cell.column.key, value, at)
            # Written where no cell is, or over the one that was read: when another wrote
            # first, neither is so any more.
            if held is None:
                asked = {"predicate": in_cell, "false_case_mutations": mutation}
            else:
                opens = utils.get_opening_filter(held[: cell.width])
                as_read = RowFilterChain([in_cell, opens])
                asked = {"predicate": as_read, "true_case_mutations": mutation}
            if self._check_and_mutate(cell.row_key, **asked) == (held is not None):
                return
            row = self._table.read_row(cell.row_key, row_filter=in_cell)
            held = None if row is None else row.cells[0].value

    def _set_lock_unless(
        self,
        row_key: bytes,
        predicate: RowFilter,
        lock_column: attributes._Attribute,
        operation_id: np.uint64,
    ) -> bool:
        """Writes the lock cell unless `predicate` matches; True when it wrote."""
        mutation = _set_lock_mutation(lock_column, operation_id)
        return not self._check_and_mutate(
            row_key, predicate, false_case_mutations=mutation
        )

    def _set_lock_if(
        self,
        row_key: bytes,
        predicate: RowFilter,
        lock_column: attributes._Attribute,
        operation_id: np.uint64,
    ) -> bool:
        """Writes the lock cell when `predicate` matches; True when it wrote."""
        mutation = _set_lock_mutation(lock_column, operation_id)
        return bool(
            self._check_and_mutate(row_key, predicate, true_case_mutations=mutation)
        )

    def _delete_lock_if(
        self, row_key: bytes, predicate: RowFilter, lock_column: attributes._Attribute
    ) -> bool:
        """Deletes `lock_column` when `predicate` matches.

        Returns the table's result as is: whether `predicate` matched.
        """
        mutation = _delete_range(lock_column)
        return self._check_and_mutate(row_key, predicate, true_case_mutations=mutation)

    def _acquire(
        self,
        row_key: bytes,
        predicate: RowFilter,
        lock_column: attributes._Attribute,
        operation_id: np.uint64,
        log_prefix: str,
        on_match: bool = False,
    ) -> bool:
        """Locks `lock_column` on `row_key` unless `predicate` matches, or with `on_match`
        only when it does.

        True when locked. A refusal logs `log_prefix` and the holding op ids, at debug.
        """
        set_lock = self._set_lock_if if on_match else self._set_lock_unless
        acquired = set_lock(row_key, predicate, lock_column, operation_id)
        if not acquired and self.logger.isEnabledFor(logging.DEBUG):
            row = self._read_byte_row(row_key, columns=lock_column)
            log_lock_holders(self.logger, log_prefix, row)
        return acquired

    def _lock_root(self, root_id: np.uint64, operation_id: np.uint64) -> bool:
        lock_column = attributes.Concurrency.Lock
        indefinite_lock_column = attributes.Concurrency.IndefiniteLock
        filter_ = utils.get_root_lock_filter(
            lock_column, self._lock_expiry, indefinite_lock_column
        )
        row_key = serialize_uint64(root_id)
        return self._acquire(row_key, filter_, lock_column, operation_id, "Locked")

    def _lock_root_indefinitely(
        self, root_id: np.uint64, operation_id: np.uint64, leased: bool
    ) -> bool:
        lock_column = attributes.Concurrency.IndefiniteLock
        if leased:
            filter_ = utils.get_leased_root_lock_filter(
                attributes.Concurrency.Lock, operation_id, lock_column
            )
        else:
            filter_ = utils.get_indefinite_root_lock_filter(lock_column)
        return self._acquire(
            serialize_uint64(root_id),
            filter_,
            lock_column,
            operation_id,
            "Indefinitely locked",
            on_match=leased,
        )

    def renew_lock(self, root_id: np.uint64, operation_id: np.uint64) -> bool:
        lock_column = attributes.Concurrency.Lock
        row_key = serialize_uint64(root_id)
        filter_ = utils.get_renew_lock_filter(lock_column, operation_id)
        return self._set_lock_if(row_key, filter_, lock_column, operation_id)

    def lock_by_row_key(self, row_key: bytes, operation_id: np.uint64) -> bool:
        lock_column = attributes.Concurrency.Lock
        filter_ = utils.get_row_key_lock_filter(lock_column, self._lock_expiry)
        return self._set_lock_unless(row_key, filter_, lock_column, operation_id)

    def _lock_by_row_key_with_indefinite(
        self, row_key: bytes, operation_id: np.uint64
    ) -> bool:
        """Temporal lock on a row key that also refuses if indefinite is held.

        `lock_root`'s filter adds the NewParent check on top of this one. Locks to be
        upgraded to indefinite need it: without it, an acquire could succeed on a row
        whose indefinite cell a crashed worker left set.
        """
        lock_column = attributes.Concurrency.Lock
        indefinite_lock_column = attributes.Concurrency.IndefiniteLock
        filter_ = utils.get_row_key_lock_filter_with_indefinite(
            lock_column, self._lock_expiry, indefinite_lock_column
        )
        return self._acquire(row_key, filter_, lock_column, operation_id, "Locked")

    def _put_if_absent(
        self, row_key: bytes, column: attributes._Attribute, value
    ) -> bool:
        filter_ = utils.get_has_column_filter(column)
        return self._set_lock_unless(row_key, filter_, column, value)

    def unlock_by_row_key(self, row_key: bytes, operation_id: np.uint64):
        lock_column = attributes.Concurrency.Lock
        filter_ = utils.get_unexpired_held_lock_filter(
            lock_column, self._lock_expiry, operation_id
        )
        return self._delete_lock_if(row_key, filter_, lock_column)

    def unlock_indefinitely_locked_by_row_key(
        self, row_key: bytes, operation_id: np.uint64
    ):
        """Release the indefinite lock on any row, roots included, holding `operation_id`.

        Deleting only a matching cell means a lock stolen after a crash cannot be released
        under its new holder.
        """
        lock_column = attributes.Concurrency.IndefiniteLock
        filter_ = utils.get_held_lock_filter(lock_column, operation_id)
        return self._delete_lock_if(row_key, filter_, lock_column)

    def release_root(self, root_id: np.uint64, operation_id: np.uint64) -> bool:
        """The contract's two unlocks, in one step but where another operation has the
        temporal lock, or this one no indefinite lock."""
        lock, for_good = (
            attributes.Concurrency.Lock,
            attributes.Concurrency.IndefiniteLock,
        )
        released = self._check_and_mutate(
            serialize_uint64(root_id),
            utils.get_both_held_filter(lock, for_good, operation_id),
            true_case_mutations=[_delete_range(lock), _delete_range(for_good)],
        )
        return released or super().release_root(root_id, operation_id)

    def renew_lock_by_row_key(self, row_key: bytes, operation_id: np.uint64) -> bool:
        lock_column = attributes.Concurrency.Lock
        filter_ = utils.get_held_lock_filter(lock_column, operation_id)
        return self._set_lock_if(row_key, filter_, lock_column, operation_id)

    def _get_ids_range(self, key: bytes, size: int) -> typing.Tuple:
        column = attributes.Concurrency.Counter
        result_row = self._table.read_modify_write_row(
            key,
            IncrementRule(column.family_id, column.key, increment_amount=size),
        )
        cells = result_row.get_cells(column.family_id, column.key)
        high = column.deserialize(cells[0].value)
        return high + np.uint64(1) - size, high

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
        row_ranges = None
        if row_keys is not None:
            pass
        elif start_key is not None and end_key is not None:
            row_ranges = [_row_range(start_key, end_key, end_key_inclusive)]
        else:
            raise exceptions.PreconditionError(
                "Need to either provide a valid set of rows, or"
                " both, a start row and an end row."
            )

        filter_ = utils.get_time_range_and_column_filter(
            columns=columns,
            start_time=start_time,
            end_time=end_time,
            end_inclusive=end_time_inclusive,
            user_id=user_id,
            latest=latest,
            value_from=value_from,
            versions=versions,
        )

        rows = self._read(
            row_keys=row_keys,
            row_ranges=row_ranges,
            row_filter=filter_,
            whole=whole,
            # Only a row kept to be cut again has to tell what its read left out.
            versions=versions if whole else None,
        )

        if whole:
            return rows
        return {
            row_key: column_view(row.cut(None, None, None, False), columns)
            for row_key, row in rows.items()
        }

    def _read_byte_row(
        self,
        row_key,
        columns=None,
        start_time=None,
        end_time=None,
        end_time_inclusive=False,
        latest: bool = False,
    ):
        filter_ = utils.get_time_range_and_column_filter(
            columns=columns,
            start_time=start_time,
            end_time=end_time,
            end_inclusive=end_time_inclusive,
            latest=latest,
        )
        row = self._table.read_row(row_key, row_filter=filter_)
        if row is None:
            return column_view({}, columns)
        column_dict = utils.row_to_column_dict(row)
        deserialize_cells(column_dict)
        return column_view(column_dict, columns)

    def _read(
        self,
        row_keys=None,
        row_ranges=None,
        row_filter: typing.Optional[RowFilter] = None,
        whole: bool = False,
        versions: typing.Optional[int] = None,
    ):
        """
        The rows asked for, by key, ascending, as one request returns them, each to be
        cut: the compiled decoder's while it is on, else `WholeRow`s by the library. No
        request carries more keys than the configured `MAX_ROW_KEY_COUNT`. `versions` is
        how many of each column's newest cells `row_filter` keeps, None for every one.
        """
        if not row_keys and not row_ranges:
            return {}
        rows = _read_natively(
            self._table,
            row_keys,
            row_ranges,
            row_filter,
            self._max_row_key_count,
            whole,
            versions,
        )
        if rows is None:
            rows = self._read_by_library(row_keys, row_ranges, row_filter, versions)
        return rows

    def _read_by_library(
        self, row_keys, row_ranges, row_filter, versions=None
    ) -> dict[bytes, WholeRow]:
        """
        `_read` without the compiled decoder: one request read by the calling thread,
        several sent at once by the library, the first that failed failing the read with
        its own error.
        """
        runs = key_batches(sorted(set(row_keys or ())), self._max_row_key_count)
        queries = [
            ReadRowsQuery(
                row_keys=run, row_ranges=row_ranges or [], row_filter=row_filter
            )
            for run in runs or [[]]
        ]
        try:
            if len(queries) == 1:
                rows = self._table.read_rows(queries[0])
            else:
                rows = self._table.read_rows_sharded(queries)
        except ShardedReadRowsExceptionGroup as failed:
            error = failed.exceptions[0].__cause__
        else:
            return {
                row.row_key: WholeRow(utils.row_to_column_dict(row), versions)
                for row in rows
            }
        # Raised outside the handler, so the error keeps its own cause and context.
        raise error

    def read_node_ids_holding(
        self,
        start_id: np.uint64,
        end_id: np.uint64,
        column: attributes._Attribute,
        value,
    ) -> np.ndarray:
        """
        The ids from `start_id` to `end_id`, both included, of the rows whose newest
        cell of `column` holds exactly `value`, sorted. Storage filters on the value.
        """
        span = _row_range(serialize_uint64(start_id), serialize_uint64(end_id), True)
        rows = self._read(
            row_ranges=[span], row_filter=utils.get_exact_value_filter(column, value)
        )
        ids = [deserialize_uint64(key) for key in rows]
        return np.sort(np.array(ids, dtype=basetypes.NODE_ID))

    def read_all_rows(self):
        return LegacyRows(
            {
                row.row_key: LegacyRow(
                    (
                        cell.family,
                        (
                            cell.qualifier
                            if isinstance(cell.qualifier, bytes)
                            else cell.qualifier.encode()
                        ),
                        Cell(value=cell.value, timestamp=cell.timestamp_micros),
                    )
                    for cell in row.cells
                )
                for row in self._table.read_rows_stream(ReadRowsQuery())
            }
        )

    def _delete_meta(self):
        self._table.mutate_row(attributes.TableMeta.key, DeleteAllFromRow())

    def delete_cells(self, mutations, row_keys_to_delete=None):
        entries = []
        for row_key, column, timestamps in mutations:
            row_mutations = []
            for ts in timestamps:
                start_us = _datetime_to_micros(ts)
                end_us = start_us + 1000  # 1ms (bigtable granularity)
                row_mutations.append(_delete_range(column, start_us, end_us))
            entries.append(RowMutationEntry(row_key, row_mutations))
        for key in row_keys_to_delete or []:
            entries.append(RowMutationEntry(key, DeleteAllFromRow()))
        if entries:
            self._table.bulk_mutate_rows(entries)

    def delete_row(self, row_key):
        self._table.mutate_row(row_key, DeleteAllFromRow())
