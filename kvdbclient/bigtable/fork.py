"""Bigtable's fork client: a plain table as before, a fork read through its sources."""

from google.cloud.bigtable.data.row_filters import CellsColumnLimitFilter
from google.cloud.bigtable.data.row_filters import RowFilterChain

from . import utils
from ..base import Cell
from ..base import column_view
from ..base import deserialize_cells
from ..fork.client import ForkMixin
from .client import Client


class ForkClient(ForkMixin, Client):
    """The registered Bigtable client, reading a fork through its source tables."""

    backend_name = "bigtable"

    def _upstream_client(self, table_id: str) -> "ForkClient":
        return ForkClient(
            table_id,
            self._config,
            lock_expiry=self._lock_expiry,
            data_client=self._data_client,
        )

    def _newest_cells(self, row_keys: list[bytes], column) -> dict[bytes, Cell]:
        newest = RowFilterChain(
            [
                utils.get_time_range_and_column_filter(columns=column),
                CellsColumnLimitFilter(1),
            ]
        )
        cells = {}
        for row_key, column_dict in self._read(
            row_keys=row_keys, row_filter=newest
        ).items():
            deserialize_cells(column_dict)
            if found := column_view(column_dict, column):
                cells[row_key] = found[0]
        return cells
