"""
Bigtable's answers taken apart by compiled code, `_rowdecode`, which keeps their rows and
makes a cell of one when a read asks for it. Where it is not built, Google's library reads,
and its rows are cut in Python as any backend's are.
"""

from ...rows import NewestCells
from ...rows import cut_each
from ...rows import newest_cells as newest_cells_of_any

try:
    from . import _rowdecode
except ImportError:
    _rowdecode = None


def newest_cells(rows, columns, end) -> tuple[NewestCells, list[int]]:
    """What `rows.newest_cells` gives: of the rows compiled code keeps by that code, all in
    one call, and of any other among them by its own `cut`."""
    if _rowdecode is None:
        return newest_cells_of_any(rows, columns, end)
    *arrays, lacking, others = _rowdecode.newest_cells(rows, columns, end)
    cells = NewestCells.of(*arrays)
    if others:
        found, short = cut_each(rows, columns, end, others)
        cells = NewestCells.joined([cells, NewestCells.laid(found)])
        lacking = sorted(lacking + short)
    return cells, lacking
