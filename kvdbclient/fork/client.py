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
from ..base import Cell
from ..base import SimpleClient
from ..base import column_view
from ..utils import TICK
from ..utils import get_compatible_time_range
from ..utils import get_compatible_time_stamp
from ..utils import to_micros
from .marker import ForkMarker, MarkerState

# Source reads in flight at once per fork client; each overlaps the fork's own read.
SOURCE_WORKERS = 8

# A table's identity rows are its own: a fork never reads its source's meta or version.
OWN_ROWS = frozenset({attributes.TableMeta.key, attributes.TableVersion.key})

#: The order a merged row's columns are given in, that of storage within a family.
_AS_STORED = attrgetter("family_id", "key")
#: One row's cells by column, newest first.
Columns = dict[attributes._Attribute, list[Cell]]


class _Row(typing.Protocol):
    """A whole row of a backend's, as `base.WholeRow` is."""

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


class ForkMixin(ABC):
    """Fork reads over a backend's client, which supplies the hook below.

    On a plain table every method behaves as the backend's own.
    """

    opens_forks = True
    # The client reading this table's source, and its read pool; None on a plain table.
    _source = None
    _pool = None

    @abstractmethod
    def _upstream_client(self, table_id: str) -> "ForkMixin":
        """A client of this backend for `table_id`, sharing this client's connection."""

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
        """Creates a fork's table, its meta and marker in one row, then attaches it."""
        client = cls(table_id, config, lock_expiry=lock_expiry)
        client.marker = marker
        client.create_table(meta, version, column_families)
        client.attach(marker)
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
        self._pool = ThreadPoolExecutor(max_workers=SOURCE_WORKERS)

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
        key order: one that both hold is `join` of the two. The source's read runs on the
        pool, and what runs beside this one gets its turns while it is waited for."""
        upstream = self._pool.submit(
            self._source._read_byte_rows, end_time=upstream_end, **query
        )
        own = super()._read_byte_rows(**own_end, **query)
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
