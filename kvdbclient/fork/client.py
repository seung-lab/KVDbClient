"""Fork reads for any backend's client, mixed in before the backend's own class.

A fork's table holds only what was written after its fork time `TF`; older data is read
upstream, through the chain of source tables its marker names.
"""

import functools
import typing
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta
from operator import attrgetter

from .. import attributes
from .. import exceptions
from .. import overlap
from ..base import SimpleClient
from ..base import column_view
from ..rows import Cell
from ..serializers import serialize_uint64
from ..utils import TICK
from ..utils import get_compatible_time_range
from ..utils import get_compatible_time_stamp
from ..utils import to_micros
from .counters import IdSpace
from .marker import ForkMarker, MarkerState

# Source reads in flight at once per fork client; each overlaps the fork's own read.
SOURCE_WORKERS = 8
T = typing.TypeVar("T")

# A table's identity rows are its own: a fork never reads its source's meta or version.
OWN_ROWS = frozenset({attributes.TableMeta.key, attributes.TableVersion.key})

#: The order a merged row's columns are given in, that of storage within a family.
_AS_STORED = attrgetter("family_id", "key")
#: One row's cells by column, newest first.
Columns = dict[attributes._Attribute, list[Cell]]


class _Row(typing.Protocol):
    """A whole row of a backend's, as `rows.WholeRow` is."""

    def cut(self, columns, start, end, latest) -> Columns | None:
        """The row's cells in `columns` from `start` until `end`; None when one it lacks
        could be among them."""


def _merged_cells(own: list[Cell], upstream: list[Cell]) -> list[Cell]:
    """One column's cells in two tables, newest first; a cell of the fork's own wins a
    timestamp tie."""
    taken = {cell.timestamp for cell in own}
    cells = own + [cell for cell in upstream if cell.timestamp not in taken]
    return sorted(cells, key=attrgetter("timestamp"), reverse=True)


def _merged(own: Columns, upstream: Columns, most: int | None) -> Columns:
    """One row's cells in two tables, each column's newest `most`, or all for None."""
    return {
        column: _merged_cells(own.get(column, []), upstream.get(column, []))[:most]
        for column in sorted({*own, *upstream}, key=_AS_STORED)
    }


class _Both(typing.NamedTuple):
    """A row that a fork's own table and its source both hold, cut as one row."""

    own: _Row
    upstream: _Row
    #: Whether each was read for every column's newest cell alone.
    newest: bool

    def cut(self, columns, start, end, latest) -> Columns | None:
        """`WholeRow.cut` of the two tables' cells together. Of two newest cells the older
        is left out before the time range is applied, as storage would."""
        bounds = (None, None, True) if self.newest else (start, end, latest)
        own = self.own.cut(columns, *bounds)
        upstream = self.upstream.cut(columns, *bounds)
        if own is None or upstream is None:
            return None
        cells = _merged(own, upstream, 1 if self.newest or latest else None)
        if not self.newest:
            return cells
        return {
            column: [cell]
            for column, [cell] in cells.items()
            if (start is None or to_micros(cell.timestamp) >= start)
            and (end is None or to_micros(cell.timestamp) < end)
        }


def _filtered(row: Columns, user_id: str | None, value_from: bytes | None) -> Columns:
    """What storage's filters on a value keep of a row: nothing where no cell of it gives
    `user_id`, and no cell whose stored value is less than `value_from`."""
    given = row.get(attributes.OperationLogs.UserID, ())
    if user_id is not None and all(cell.value != user_id for cell in given):
        return {}
    if value_from is None:
        return row
    kept = {
        column: [cell for cell in cells if column.serialize(cell.value) >= value_from]
        for column, cells in row.items()
    }
    return {column: cells for column, cells in kept.items() if cells}


class Upstream(typing.NamedTuple):
    """One table above a fork, and the time up to which the fork reads it."""

    client: "ForkMixin"
    tf: datetime


class _ReadOnly:
    """A backend's data handle on a table above a fork: of its calls, reads alone pass."""

    def __init__(self, handle, reads: frozenset[str], table_id: str):
        self._handle, self._reads, self._table_id = handle, reads, table_id

    def __getattr__(self, name):
        held = getattr(self._handle, name)
        if callable(held) and name not in self._reads:
            raise exceptions.ForkTableError(
                f"{self._table_id} is upstream of a fork, which never writes it"
            )
        return held


class ForkMixin(ABC):
    """Fork reads and writes over a backend's client, which supplies the hooks below.

    On a plain table every method behaves as the backend's own.
    """

    opens_forks = True
    # The client reading this table's source, and its read pool; None on a plain table.
    _source = None
    _pool = None

    @abstractmethod
    def _upstream_client(self, table_id: str) -> "ForkMixin":
        """A client of this backend for `table_id`, sharing this client's connection."""

    def _refuse_writes(self) -> None:
        """Makes this client refuse every write, as a table above a fork must."""
        handle = getattr(self, self.DATA_HANDLE)
        setattr(
            self, self.DATA_HANDLE, _ReadOnly(handle, self.READ_CALLS, self._table_id)
        )

    @classmethod
    def create_fork_table(
        cls,
        table_id: str,
        marker: ForkMarker,
        meta,
        version: str,
        config,
        column_families=None,
        lock_expiry: timedelta = timedelta(minutes=3),
    ) -> "ForkMixin":
        """Creates a fork's table, meta and marker in one row, attached, op ids seeded.

        `marker.tf` must be a safe time, below every edit that may still write upstream.
        """
        client = cls(table_id, config, lock_expiry=lock_expiry)
        client.marker = marker
        client.create_table(meta, version, column_families)
        client.attach(marker)
        # Op ids start above every upstream table's, so no inherited op shares one.
        client.seed_counter(attributes.OperationLogs.key)
        return client

    def attach(self, marker: ForkMarker) -> None:
        """Routes reads below `TF` to the marker's chain of source tables."""
        if marker.state is not MarkerState.READY:
            raise exceptions.ForkTableError(
                f"fork {self._table_id} is {marker.state.value}"
            )
        self.marker, self._tf = marker, get_compatible_time_stamp(marker.tf)
        self._source = self._upstream_client(marker.chain[0].table)
        if len(marker.chain) > 1:
            self._source.attach(replace(marker, chain=marker.chain[1:]))
        self._source._refuse_writes()
        self._pool = ThreadPoolExecutor(max_workers=SOURCE_WORKERS)
        # Counter keys this fork has seeded above upstream ids, each once.
        self._seeded: set[bytes] = set()

    def close(self):
        if self._source is not None:
            self._pool.shutdown(wait=False)
            self._source.close()
        super().close()

    def _open_fork(self, marker: str) -> None:
        """Attaches the chain a fork's marker names, once."""
        if self._source is None:
            self.attach(ForkMarker.from_json(marker))

    def _meta_row(self, meta) -> dict[attributes._Attribute, typing.Any]:
        """A fork's marker rides in its meta row, so neither lands without the other."""
        row = super()._meta_row(meta)
        if self.marker is not None:
            row[attributes.TableMeta.Fork] = self.marker.to_json()
        return row

    def read_all_rows(self):
        """A plain table's every row; a fork's own table holds too few to answer."""
        if self._source is not None:
            raise exceptions.ForkTableError(
                f"{self._table_id} is a fork; read_all_rows reads one table alone"
            )
        return super().read_all_rows()

    def _delete_meta(self):
        """A fork keeps its meta row: reads take the newest version, so an overwrite
        only writes, and no crash can leave the table without its marker."""
        if self.marker is None:
            super()._delete_meta()

    def _lock_refused(self, row_key: bytes) -> bool:
        """Refused while an inherited op holds the row's indefinite lock upstream.

        Its writes below that row may be half done. Each upstream table answers for its
        own ops, read where this fork sees it.
        """
        if self._source is None:
            return False
        held = self._ask_upstream(lambda up: up.client._holds_inherited(row_key, up.tf))
        return any(held)

    def _ask_upstream(self, ask: typing.Callable[[Upstream], T]) -> list[T]:
        """`ask` of each table above this fork, all at once."""
        if self.takes_turns:
            asked = (functools.partial(ask, one) for one in self._upstream())
            return overlap.together(*asked)
        return list(self._pool.map(ask, self._upstream()))

    def _upstream(self) -> typing.Iterator[Upstream]:
        """Each table above this fork, nearest first, with the time it is read up to."""
        client = self
        for hop in self.marker.chain:
            client = client._source
            yield Upstream(client, hop.tf)

    def _get_ids_range(self, key: bytes, size: int):
        """Allocates from this table's counter, seeded above upstream ids on first use."""
        if self._source is not None and key not in self._seeded:
            self.seed_counter(key)
        return super()._get_ids_range(key, size)

    def seed_counter(self, key: bytes) -> None:
        """Starts the counter at `key` above every id upstream tables minted in its space.

        The write is conditional, so concurrent first allocations keep one seed.
        """
        space = IdSpace.of(key)
        minted = self._ask_upstream(
            lambda up: space.highest(up.client._own_counters(space))
        )
        start = space.start(max(minted, default=0))
        self._put_if_absent(key, attributes.Concurrency.Counter, start)
        self._seeded.add(key)

    def _own_counters(self, space: IdSpace) -> dict[bytes, int]:
        """This table's own counters in `space`, uncapped, each read as its newest cell."""
        keys = [key for key, _ in space.rows]
        rows = self._own_rows(keys, attributes.Concurrency.Counter, latest=True)
        return {key: int(cells[0].value) for key, cells in rows.items()}

    def _holds_inherited(self, row_key: bytes, tf: datetime) -> bool:
        """Whether an op begun here by `tf` holds `row_key`'s indefinite lock here.

        An edit locks indefinitely after compute, so its lock cell is read uncapped.
        Its log row sits in this same table at its op time, so an id reused in another
        table never matches.
        """
        cap = get_compatible_time_stamp(tf) + TICK
        holders = self._own_cells(row_key, attributes.Concurrency.IndefiniteLock)
        status = attributes.OperationLogs.Status
        return any(
            self._own_cells(serialize_uint64(c.value), status, cap) for c in holders
        )

    def _own_cells(self, row_key: bytes, column, end_time=None) -> list[Cell]:
        """This table's own cells of `column` in `row_key`, never merged with a source."""
        return self._own_rows([row_key], column, end_time).get(row_key, [])

    def _own_rows(
        self, row_keys: list[bytes], column, end_time=None, latest: bool = False
    ) -> dict[bytes, list[Cell]]:
        """This table's own cells of `column` in each of `row_keys`, never merged."""
        return super()._read_byte_rows(
            row_keys=row_keys, columns=column, end_time=end_time, latest=latest
        )

    def _source_end(
        self,
        start_time: typing.Optional[datetime],
        end_time: typing.Optional[datetime],
        end_inclusive: bool,
    ) -> typing.Optional[datetime]:
        """The source read's exclusive end; None with no source or a window past `TF`."""
        if self._source is None:
            return None
        window = get_compatible_time_range(start_time, end_time, end_inclusive)
        if window.start is not None and window.start > self._tf:
            return None
        cap = self._tf + TICK
        return cap if window.end is None else min(window.end, cap)

    def _read_both(
        self, own_end: dict[str, object], upstream_end: datetime, join, **query
    ) -> dict[bytes, typing.Any]:
        """The rows this table and its source, up to `upstream_end`, give for one query, in
        key order: one that both hold is `join` of the two. The two reads run side by side,
        and what runs beside this one gets its turns while they are waited for."""
        ask_own = functools.partial(super()._read_byte_rows, **own_end, **query)
        ask_above = functools.partial(
            self._source._read_byte_rows, end_time=upstream_end, **query
        )
        if self.takes_turns:
            own, above = overlap.together(ask_own, ask_above)
        else:
            upstream = self._pool.submit(ask_above)
            own = ask_own()
            overlap.until([upstream])
            above = upstream.result()
        rows = {**above, **own}
        for key in own.keys() & above.keys():
            rows[key] = join(own[key], above[key])
        return dict(sorted(rows.items()))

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
        """The contract's read of both tables. A filter on a value is applied to the merged
        row, since a cell of the other table may decide: the rows that either server's
        filter keeps are read again without it, then filtered here."""
        rows = {
            "start_key": start_key,
            "end_key": end_key,
            "end_key_inclusive": end_key_inclusive,
            "row_keys": row_keys,
        }
        cells = {
            "columns": columns,
            "start_time": start_time,
            "latest": latest,
            "whole": whole,
            "versions": versions,
        }
        own_end = {"end_time": end_time, "end_time_inclusive": end_time_inclusive}
        filters = {"user_id": user_id, "value_from": value_from}
        upstream_end = self._source_end(start_time, end_time, end_time_inclusive)
        if upstream_end is None:
            return super()._read_byte_rows(**rows, **cells, **own_end, **filters)
        filtered = user_id is not None or value_from is not None
        if whole and filtered:
            raise exceptions.ForkTableError("a fork reads no whole rows by a value")
        if whole:
            join = functools.partial(_Both, newest=latest)
            return self._read_both(own_end, upstream_end, join, **rows, **cells)
        if isinstance(columns, attributes._Attribute):
            cells["columns"] = [columns]
        join = functools.partial(_merged, most=1 if latest else versions)
        read = functools.partial(self._read_both, own_end, upstream_end, join, **cells)
        if filtered:
            rows = {"row_keys": list(read(**rows, **filters))}
        found = read(**rows)
        if filtered:
            found = {key: _filtered(row, **filters) for key, row in found.items()}
        return {key: column_view(row, columns) for key, row in found.items() if row}

    def _read_byte_row(
        self,
        row_key,
        columns=None,
        start_time=None,
        end_time=None,
        end_time_inclusive=False,
        latest: bool = False,
    ):
        asked = {
            "columns": columns,
            "start_time": start_time,
            "end_time": end_time,
            "end_time_inclusive": end_time_inclusive,
            "latest": latest,
        }
        if self._source is None or row_key in OWN_ROWS:
            return super()._read_byte_row(row_key, **asked)
        rows = self._read_byte_rows(row_keys=[row_key], **asked)
        return rows.get(row_key, column_view({}, columns))

    def read_node_ids_holding(self, start_id, end_id, column, value):
        """A plain table's server filters on the value; a fork compares the newest cell of
        both tables here, as the contract does for a backend with no such filter."""
        if self._source is None:
            return super().read_node_ids_holding(start_id, end_id, column, value)
        return SimpleClient.read_node_ids_holding(self, start_id, end_id, column, value)
