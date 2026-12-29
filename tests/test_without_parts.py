"""The package where no part of it in C is built, and `greenlet` is not installed."""

from helpers import run_apart

_IMPORTED = """
import sys

for absent in (
    "kvdbclient.bigtable.rowdecode._rowdecode",
    "kvdbclient.id_arrays._id_arrays",
    "kvdbclient.lanes._http2",
    "greenlet",
):
    sys.modules[absent] = None

import numpy as np
from kvdbclient import id_arrays, lanes, overlap
from kvdbclient.bigtable import client

ids = np.array([3, 1, 3], dtype=np.uint64)
assert client._rows is None
assert lanes._http2 is None and not lanes.usable()
assert id_arrays._id_arrays is None and id_arrays.unique(ids).tolist() == [1, 3]
assert overlap.greenlet is None and overlap.together(int, str) == [0, ""]
"""


def test_it_imports_and_does_all_of_it_another_way():
    """And says nothing of it: only a library that does not fit the decoder is told."""
    assert "reads go by the library's path" not in run_apart(_IMPORTED)
