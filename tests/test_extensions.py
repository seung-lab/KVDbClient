# pylint: disable=missing-docstring, redefined-outer-name

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from kvdbclient import attributes

from helpers import SMALL_BATCH
from helpers import TEST_VERSION
from helpers import node_ids
from helpers import write_node
from helpers import write_parent

# ── is_latest_roots ───────────────────────────────────────────────────────

CREATED = datetime(2024, 1, 1, tzinfo=timezone.utc)
EDITED = CREATED + timedelta(days=2)
OLD_ROOT, NEW_ROOT, NO_ROW = 100, 200, 300


@pytest.fixture(params=[None, SMALL_BATCH], ids=["one_read", "batched_reads"])
def edited_client(request, backend):
    """`OLD_ROOT` exists from `CREATED` and is replaced by `NEW_ROOT` at `EDITED`."""
    client = backend.client(max_row_key_count=request.param)
    children = node_ids(1)
    write_node(client, OLD_ROOT, {attributes.Hierarchy.Child: children}, CREATED)
    write_node(client, NEW_ROOT, {attributes.Hierarchy.Child: children}, EDITED)
    write_node(
        client, OLD_ROOT, {attributes.Hierarchy.NewParent: node_ids(NEW_ROOT)}, EDITED
    )
    return client


class TestIsLatestRoots:
    @pytest.mark.parametrize(
        "time_stamp, expected",
        [
            (CREATED + timedelta(days=1), [True, False, False]),
            (EDITED, [True, False, False]),
            (EDITED + timedelta(milliseconds=1), [False, True, False]),
            (None, [False, True, False]),
        ],
        ids=["before_edit", "at_edit", "after_edit", "now"],
    )
    def test_matches_pcg(self, edited_client, time_stamp, expected):
        latest = edited_client.root_ext.is_latest_roots(
            [OLD_ROOT, NEW_ROOT, NO_ROW], time_stamp=time_stamp
        )
        np.testing.assert_array_equal(latest, expected)

    def test_childless_row_is_not_latest(self, edited_client):
        childless = 400
        write_node(
            edited_client,
            childless,
            {attributes.Hierarchy.Parent: np.uint64(OLD_ROOT)},
            CREATED,
        )
        latest = edited_client.root_ext.is_latest_roots([childless])
        np.testing.assert_array_equal(latest, [False])

    def test_keeps_input_order_and_duplicates(self, edited_client):
        # 60 ids sorting below the roots push them into the second chunk of a 50-key read.
        absent = list(range(10, 70))
        latest = edited_client.root_ext.is_latest_roots(
            [NEW_ROOT, OLD_ROOT, *absent, OLD_ROOT, NEW_ROOT]
        )
        np.testing.assert_array_equal(
            latest, [True, False, *[False] * len(absent), False, True]
        )

    def test_empty(self, edited_client):
        latest = edited_client.root_ext.is_latest_roots([])
        assert latest.dtype == bool
        assert latest.shape == (0,)


# ── get_roots ─────────────────────────────────────────────────────────────


def _node(layer: int, number: int) -> int:
    return layer << 56 | number


class TestGetRoots:
    """Of a graph of four layers, where one node of the second lies under none of the
    third."""

    ROOT, LOW, OTHER = _node(4, 1), _node(2, 1), _node(2, 2)
    PARENTS = {
        _node(1, 1): LOW,
        _node(1, 2): LOW,
        _node(1, 3): OTHER,
        LOW: ROOT,
        OTHER: _node(3, 1),
        _node(3, 1): ROOT,
    }

    @pytest.fixture
    def root_ext(self, client_no_table):
        client_no_table.create_table(meta={"layer_count": 4}, version=TEST_VERSION)
        for node, parent in self.PARENTS.items():
            write_parent(client_no_table, node, parent, CREATED)
        return client_no_table.root_ext

    def test_each_node_has_its_own_whatever_its_layer(self, root_ext):
        asked = node_ids(_node(1, 1), _node(1, 3), 0, self.LOW, self.ROOT, _node(1, 1))
        roots = root_ext.get_roots(asked)
        assert roots.tolist() == [self.ROOT, self.ROOT, 0] + [self.ROOT] * 3

    def test_up_to_a_layer(self, root_ext):
        asked = node_ids(_node(1, 1), _node(1, 2), _node(1, 3))
        nodes = root_ext.get_roots(asked, stop_layer=2)
        assert nodes.tolist() == [self.LOW, self.LOW, self.OTHER]
