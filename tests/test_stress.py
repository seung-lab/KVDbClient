# pylint: disable=missing-docstring
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from helpers import CHILD
from helpers import no_future
from helpers import write_nodes

ROWS = int(os.environ.get("STRESS_ROW_COUNT", "2500"))
LOCKS = int(os.environ.get("STRESS_LOCK_COUNT", "100"))


def test_many_rows_read_back_by_id_and_by_range(client):
    """More than a request writes or reads, over and over."""
    ids = write_nodes(client, range(2_000_000, 2_000_000 + ROWS))
    span = {"start_id": ids[0], "end_id": ids[-1], "end_id_inclusive": True}
    for asked in ({"node_ids": ids}, span):
        data = client.read_nodes(**asked, properties=CHILD)
        assert list(data) == ids.tolist()
        np.testing.assert_array_equal([data[i][0].value for i in ids], ids[:, None])


def test_many_roots_lock_unlock_and_relock(client):
    op, other = np.uint64(1), np.uint64(2)
    roots = [np.uint64(5_000_000 + i) for i in range(LOCKS)]
    assert client.lock_roots(roots, op, no_future(roots))[0] is True
    assert not any(client.lock_root(root, other) for root in roots)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda root: client.unlock_root(root, op), roots))
    assert client.lock_roots(roots, other, no_future(roots))[0] is True
