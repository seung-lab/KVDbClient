"""Tests for kvdbclient.attributes"""

import numpy as np
import pytest

from kvdbclient.attributes import (
    _Attribute,
    Concurrency,
    Connectivity,
    Hierarchy,
    OperationLogs,
    from_key,
)
from kvdbclient import basetypes

from helpers import node_ids


@pytest.mark.parametrize(
    "column, value",
    [
        (Hierarchy.Child, node_ids(1, 2, 3)),
        (OperationLogs.UserID, "test_user"),
        (Connectivity.CrossChunkEdge, node_ids([1, 2], [3, 4])),
    ],
    ids=["array", "string", "edge_array"],
)
def test_a_column_value_roundtrips(column, value):
    np.testing.assert_equal(column.deserialize(column.serialize(value)), value)


class TestAttribute:
    def test_basetype(self):
        assert Hierarchy.Child.basetype == basetypes.NODE_ID.type
        assert OperationLogs.UserID.basetype == str

    def test_index(self):
        assert Connectivity.CrossChunkEdge[5].index == 5

    def test_family_id(self):
        assert Hierarchy.Child.family_id == "0"
        assert Concurrency.Counter.family_id == "1"
        assert OperationLogs.UserID.family_id == "2"


def test_nothing_a_graph_needs_lives_in_the_family_that_expires():
    """PyChunkedGraph has storage delete what an ingest left in family 3: the supervoxel
    pairs of its layers. Fake edges and stale times there are version 2's."""
    keys = {key for family, key in _Attribute._attributes if family == "3"}
    pairs = {b"atomic_cross_edges_%d" % layer for layer in range(20)}
    assert keys - pairs == {b"fake_edges", b"stale_ts"} and pairs <= keys


class TestAttributeArray:
    def test_getitem(self):
        attr = Connectivity.AtomicCrossChunkEdge[3]
        assert isinstance(attr, _Attribute)
        assert attr.key == b"atomic_cross_edges_3"

    def test_pattern(self):
        assert Connectivity.CrossChunkEdge.pattern == b"cross_edges_%d"


class TestFromKey:
    def test_valid_key(self):
        assert from_key("0", b"children") is Hierarchy.Child

    def test_invalid_key_raises(self):
        with pytest.raises(KeyError, match="Unknown key"):
            from_key("99", b"nonexistent")


class TestHierarchy:
    def test_the_integrity_flag_stores_each_state_as_a_value_of_its_own(self):
        flag, states = Hierarchy.Integrity, Hierarchy.IntegrityStates
        assert from_key("0", b"integrity") is flag
        assert [state.value for state in states] == [0, 1, 2, 3]
        stored = [flag.serialize(state.value) for state in states]
        assert len(set(stored)) == len(states)
        assert [flag.deserialize(value) for value in stored] == [0, 1, 2, 3]


class TestOperationLogs:
    def test_all_returns_list(self):
        result = OperationLogs.all()
        assert isinstance(result, list)
        # Representative sample — no brittle count. Any addition to the
        # attribute set shouldn't break this test.
        for attr in (
            OperationLogs.OperationID,
            OperationLogs.UserID,
            OperationLogs.RootID,
            OperationLogs.AddedEdge,
            OperationLogs.Status,
            OperationLogs.OperationTimeStamp,
            OperationLogs.IndividualOperationIDs,
            OperationLogs.CombinedOperationID,
            OperationLogs.L2ChunkLockScope,
            OperationLogs.StaleCrossEdges,
            OperationLogs.Duration,
            OperationLogs.GateDuration,
            OperationLogs.RepairDuration,
        ):
            assert attr in result

    @pytest.mark.parametrize(
        "key, column",
        [
            (b"gate_ms", OperationLogs.GateDuration),
            (b"repair_ms", OperationLogs.RepairDuration),
        ],
    )
    def test_the_gate_s_and_the_repair_s_times_store_as_the_edit_s_does(
        self, key, column
    ):
        # The duration's serializer keeps numeric order, so storage selects on these too.
        took = np.uint64(1250)
        assert from_key("0", key) is column
        assert column.serialize(took) == OperationLogs.Duration.serialize(took)
        assert column.deserialize(column.serialize(took)) == took

    def test_merges_made_as_one_edit_and_the_operation_that_made_them_read_back(self):
        # The order of the merges is the one they count in.
        merges, combined = np.array([8610004, 8610001], np.uint64), np.uint64(8610012)
        listed = OperationLogs.IndividualOperationIDs
        assert from_key("2", b"individual_operation_ids") is listed
        assert listed.deserialize(listed.serialize(merges)).tolist() == merges.tolist()
        named = OperationLogs.CombinedOperationID
        assert from_key("2", b"combined_operation_id") is named
        assert named.deserialize(named.serialize(combined)) == combined

    def test_the_stale_cross_edges_flag_reads_back_set(self):
        flag = OperationLogs.StaleCrossEdges
        assert from_key("2", b"stale_cx") is flag
        assert flag.serializer.deserialize(flag.serializer.serialize(True))

    def test_status_codes(self):
        assert OperationLogs.StatusCodes.SUCCESS.value == 0
        assert OperationLogs.StatusCodes.CREATED.value == 1
        assert OperationLogs.StatusCodes.EXCEPTION.value == 2
        assert OperationLogs.StatusCodes.WRITE_STARTED.value == 3
        assert OperationLogs.StatusCodes.WRITE_FAILED.value == 4
