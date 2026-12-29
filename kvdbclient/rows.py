"""
Rows as every backend's reads give them, and the newest cells of many rows at once.

A backend may keep a row its own way: what a caller asks of one is `cut`, as `WholeRow`
has it.
"""

import typing

import numpy as np

from . import attributes
from . import basetypes
from .utils import from_micros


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
    newest `versions`, from which `cut` answers a read."""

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
        """The arrays laid over their bytes, as compiled code gives them."""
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


def cut_each(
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
    found, lacking = cut_each(rows, columns, end, range(len(rows)))
    return NewestCells.laid(found), lacking
