"""What storage returned during one operation, each row kept whole.

A caller passes its own read; rows asked together and not yet kept are read by one call,
and a row storage holds nothing for is kept as absent. One thread asks of it, so nothing
here locks or waits; a read of one caller can run while another's is out, by `overlap`.
Nothing here knows a client or outlives its owner.
"""

from collections.abc import Callable, Iterable, Mapping

import numpy as np

from . import basetypes


class _Marker:
    """A named value no storage answer can be."""

    __slots__ = ("_name",)

    def __init__(self, name: str) -> None:
        self._name = name

    def __repr__(self) -> str:
        return self._name


#: Storage was asked for the row and holds nothing for it.
ABSENT = _Marker("ABSENT")

#: Reads the given rows from storage and returns what it found, keyed by row.
Loader = Callable[[np.ndarray], Mapping[int, object]]


def _row_ids(rows: Iterable[int]) -> list[int]:
    return np.asarray(rows, dtype=basetypes.NODE_ID).tolist()


class ReadCache:
    """Each row storage returned during one operation, whole, by its id."""

    def __init__(self) -> None:
        self._kept: dict[int, object] = {}
        #: The rows of each load now out that a drop left behind it.
        self._late: list[set[int]] = []

    def rows(self, rows: Iterable[int], load: Loader) -> list[object]:
        """Each row asked, in order, `ABSENT` where storage holds none.

        Rows not kept are read by one `load` call, and a failed load keeps nothing. A row
        another read kept meanwhile stays as that one's, so every read repeats the first
        answer; one dropped meanwhile is this read's alone.
        """
        ids, kept = _row_ids(rows), self._kept
        missing = [row for row in dict.fromkeys(ids) if row not in kept]
        if not missing:
            return [kept[row] for row in ids]
        answer, late = {row: kept[row] for row in ids if row in kept}, set()
        self._late.append(late)
        try:
            found = load(np.array(missing, dtype=basetypes.NODE_ID))
        finally:
            self._late = [one for one in self._late if one is not late]
        for row in missing:
            value = found[row] if row in found else ABSENT
            if row not in late and self._kept is kept:
                value = kept.setdefault(row, value)
            answer[row] = value
        return [answer[row] for row in ids]

    def kept(self, rows: Iterable[int]) -> list[object]:
        """Each row asked, in order, as kept: `ABSENT` where storage holds none, None where
        it is not kept. Nothing is read."""
        return [self._kept.get(row) for row in _row_ids(rows)]

    def renew(self, row: int, kept: object, value: object) -> None:
        """Keep `value` for `row` in place of `kept`, unless that was dropped meanwhile."""
        if self._kept.get(int(row)) is kept:
            self._kept[int(row)] = value

    def drop(self, rows: Iterable[int]) -> None:
        """Forget `rows`, once their cells are rewritten."""
        ids = _row_ids(rows)
        for row in ids:
            self._kept.pop(row, None)
        for late in self._late:
            late.update(ids)

    def clear(self) -> None:
        """Forget everything; what a load now out brings is that load's alone."""
        self._kept = {}
