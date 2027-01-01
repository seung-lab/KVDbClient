# pylint: disable=invalid-name, missing-docstring, protected-access, raise-missing-from

from enum import Enum
from typing import NamedTuple

from . import serializers
from . import basetypes


class _AttributeType(NamedTuple):
    key: bytes
    family_id: str
    serializer: serializers._Serializer


class _Attribute(_AttributeType):
    __slots__ = ()
    _attributes = {}

    def __init__(self, **kwargs):
        super().__init__()
        _Attribute._attributes[(kwargs["family_id"], kwargs["key"])] = self

    def serialize(self, obj):
        return self.serializer.serialize(obj)

    def deserialize(self, stream):
        return self.serializer.deserialize(stream)

    @property
    def basetype(self):
        return self.serializer.basetype

    @property
    def index(self):
        return int(self.key.decode("utf-8").split("_")[-1])


class _AttributeArray:
    _attributearrays = {}

    def __init__(self, pattern, family_id, serializer):
        self._pattern = pattern
        self._family_id = family_id
        self._serializer = serializer
        _AttributeArray._attributearrays[(family_id, pattern)] = self

        # TODO: Add missing check in `fromkey(family_id, key)` and remove this
        #       loop (pre-creates `_Attributes`, so that the inverse lookup works)
        for i in range(20):
            self[i]  # pylint: disable=W0104

    def __getitem__(self, item):
        return _Attribute(
            key=self.pattern % item,
            family_id=self._family_id,
            serializer=self._serializer,
        )

    @property
    def pattern(self):
        return self._pattern

    @property
    def serialize(self):
        return self._serializer.serialize

    @property
    def deserialize(self):
        return self._serializer.deserialize

    @property
    def basetype(self):
        return self._serializer.basetype


class Concurrency:
    Counter = _Attribute(
        key=b"counter",
        family_id="1",
        serializer=serializers.NumPyValue(dtype=basetypes.COUNTER),
    )

    Lock = _Attribute(key=b"lock", family_id="0", serializer=serializers.UInt64String())

    IndefiniteLock = _Attribute(
        key=b"indefinite_lock", family_id="0", serializer=serializers.UInt64String()
    )


class Connectivity:
    Affinity = _Attribute(
        key=b"affinities",
        family_id="0",
        serializer=serializers.NumPyArray(dtype=basetypes.EDGE_AFFINITY),
    )

    Area = _Attribute(
        key=b"areas",
        family_id="0",
        serializer=serializers.NumPyArray(dtype=basetypes.EDGE_AREA),
    )

    # What an ingest of PyChunkedGraph hands from layer to layer. Once it is done it gives
    # this family an age limit, so a column a graph needs later goes into another one.
    AtomicCrossChunkEdge = _AttributeArray(
        pattern=b"atomic_cross_edges_%d",
        family_id="3",
        serializer=serializers.NumPyArray(
            dtype=basetypes.NODE_ID, shape=(-1, 2), compression_level=22
        ),
    )

    CrossChunkEdge = _AttributeArray(
        pattern=b"cross_edges_%d",
        family_id="4",
        serializer=serializers.NumPyArray(
            dtype=basetypes.NODE_ID, shape=(-1, 2), compression_level=22
        ),
    )

    FakeEdgesCF3 = _Attribute(
        key=b"fake_edges",
        family_id="3",
        serializer=serializers.NumPyArray(dtype=basetypes.NODE_ID, shape=(-1, 2)),
    )

    FakeEdges = _Attribute(
        key=b"fake_edges",
        family_id="4",
        serializer=serializers.NumPyArray(dtype=basetypes.NODE_ID, shape=(-1, 2)),
    )

    # new edges as a result of supervoxel split
    SplitEdges = _Attribute(
        key=b"split_edges",
        family_id="4",
        serializer=serializers.NumPyArray(dtype=basetypes.NODE_ID, shape=(-1, 2)),
    )

    # compacted split edges — single cell with only currently-valid edges
    CompactedSplitEdges = _Attribute(
        key=b"compacted_split_edges",
        family_id="4",
        serializer=serializers.NumPyArray(dtype=basetypes.NODE_ID, shape=(-1, 2)),
    )

    CompactedAffinity = _Attribute(
        key=b"compacted_affinities",
        family_id="4",
        serializer=serializers.NumPyArray(dtype=basetypes.EDGE_AFFINITY),
    )

    CompactedArea = _Attribute(
        key=b"compacted_areas",
        family_id="4",
        serializer=serializers.NumPyArray(dtype=basetypes.EDGE_AREA),
    )


class Hierarchy:
    class IntegrityStates(Enum):
        VALID = 0  # no edit met damage under the root; never written
        INVALID = 1  # an edit met damage under the root
        REPAIRED = 2  # the edit that met the damage repaired it and replaced the root
        REPAIR_ATTEMPTED = 3  # the edit's repair failed, and the damage stands

    # Present only on a root an edit met damage under, so a filter on its value finds
    # the roots in one state with no row decoded.
    Integrity = _Attribute(
        key=b"integrity", family_id="0", serializer=serializers.UInt64String()
    )

    Child = _Attribute(
        key=b"children",
        family_id="0",
        serializer=serializers.NumPyArray(
            dtype=basetypes.NODE_ID, compression_level=22
        ),
    )

    FormerParent = _Attribute(
        key=b"former_parents",
        family_id="0",
        serializer=serializers.NumPyArray(dtype=basetypes.NODE_ID),
    )

    NewParent = _Attribute(
        key=b"new_parents",
        family_id="0",
        serializer=serializers.NumPyArray(dtype=basetypes.NODE_ID),
    )

    Parent = _Attribute(
        key=b"parents",
        family_id="0",
        serializer=serializers.NumPyValue(dtype=basetypes.NODE_ID),
    )

    # track when nodes became stale, required for migration
    StaleTimeStamp = _Attribute(
        key=b"stale_ts", family_id="3", serializer=serializers.Pickle()
    )

    FormerIdentity = _Attribute(
        key=b"former_ids",
        family_id="0",
        serializer=serializers.NumPyArray(dtype=basetypes.NODE_ID),
    )

    NewIdentity = _Attribute(
        key=b"new_ids",
        family_id="0",
        serializer=serializers.NumPyArray(dtype=basetypes.NODE_ID),
    )


class GraphSettings:
    """PCGv1 graph configuration row (row key b'params')."""

    key = b"params"
    LayerCount = _Attribute(
        key=b"n_layers",
        family_id="0",
        serializer=serializers.NumPyValue(dtype=basetypes.LAYERCOUNT),
    )


class TableMeta:
    key = b"meta"
    Meta = _Attribute(key=key, family_id="0", serializer=serializers.Pickle())
    # Only a fork's table holds it: the fork's marker, as `kvdbclient.fork.marker` JSON.
    Fork = _Attribute(
        key=b"fork", family_id="0", serializer=serializers.String("utf-8")
    )


class TableVersion:
    key = b"version"
    Version = _Attribute(key=key, family_id="0", serializer=serializers.String("utf-8"))


class OperationLogs:
    key = b"ioperations"

    class StatusCodes(Enum):
        SUCCESS = 0  # all is well, new changes persisted
        CREATED = 1  # log record created in storage
        EXCEPTION = 2  # edit unsuccessful, unknown error
        WRITE_STARTED = 3  # edit successful, start persisting changes
        WRITE_FAILED = 4  # edit successful, but changes not persisted

    OperationID = _Attribute(
        key=b"operation_id", family_id="0", serializer=serializers.UInt64String()
    )

    UndoOperationID = _Attribute(
        key=b"undo_operation_id", family_id="2", serializer=serializers.UInt64String()
    )

    RedoOperationID = _Attribute(
        key=b"redo_operation_id", family_id="2", serializer=serializers.UInt64String()
    )

    UserID = _Attribute(
        key=b"user", family_id="2", serializer=serializers.String("utf-8")
    )

    RootID = _Attribute(
        key=b"roots",
        family_id="2",
        serializer=serializers.NumPyArray(dtype=basetypes.NODE_ID),
    )

    SourceID = _Attribute(
        key=b"source_ids",
        family_id="2",
        serializer=serializers.NumPyArray(dtype=basetypes.NODE_ID),
    )

    SinkID = _Attribute(
        key=b"sink_ids",
        family_id="2",
        serializer=serializers.NumPyArray(dtype=basetypes.NODE_ID),
    )

    SourceCoordinate = _Attribute(
        key=b"source_coords",
        family_id="2",
        serializer=serializers.NumPyArray(dtype=basetypes.COORDINATES, shape=(-1, 3)),
    )

    SinkCoordinate = _Attribute(
        key=b"sink_coords",
        family_id="2",
        serializer=serializers.NumPyArray(dtype=basetypes.COORDINATES, shape=(-1, 3)),
    )

    BoundingBoxOffset = _Attribute(
        key=b"bb_offset",
        family_id="2",
        serializer=serializers.NumPyArray(dtype=basetypes.COORDINATES),
    )

    AddedEdge = _Attribute(
        key=b"added_edges",
        family_id="2",
        serializer=serializers.NumPyArray(dtype=basetypes.NODE_ID, shape=(-1, 2)),
    )

    RemovedEdge = _Attribute(
        key=b"removed_edges",
        family_id="2",
        serializer=serializers.NumPyArray(dtype=basetypes.NODE_ID, shape=(-1, 2)),
    )

    Affinity = _Attribute(
        key=b"affinities",
        family_id="2",
        serializer=serializers.NumPyArray(dtype=basetypes.EDGE_AFFINITY),
    )

    Status = _Attribute(
        key=b"operation_status", family_id="0", serializer=serializers.Pickle()
    )

    OperationException = _Attribute(
        key=b"operation_exception",
        family_id="0",
        serializer=serializers.String("utf-8"),
    )

    # timestamp at which the new IDs were created during the operation
    # this is needed because the timestamp of the operation log
    # will change with change in status
    OperationTimeStamp = _Attribute(
        key=b"operation_ts", family_id="0", serializer=serializers.Pickle()
    )

    # Of an operation that makes several merges as one edit: theirs, in the order they
    # count in. Each of theirs names it in `CombinedOperationID`.
    IndividualOperationIDs = _Attribute(
        key=b"individual_operation_ids",
        family_id="2",
        serializer=serializers.NumPyArray(dtype=basetypes.OPERATION_ID),
    )

    # Of a merge made with others as one edit: the operation that made them all, whose
    # row holds what came of it.
    CombinedOperationID = _Attribute(
        key=b"combined_operation_id",
        family_id="2",
        serializer=serializers.UInt64String(),
    )

    # L2 chunk IDs the op acquired an indefinite lock on. Written when
    # `IndefiniteL2ChunkLock.__enter__` takes the lock; cleared on clean
    # `__exit__`. Persists through a worker crash, giving the operator
    # recovery path (cleanup of partial OCDBT writes) a durable scope
    # without a bigtable chunk-row scan.
    L2ChunkLockScope = _Attribute(
        key=b"l2_chunk_lock_scope",
        family_id="0",
        serializer=serializers.NumPyArray(dtype=basetypes.NODE_ID),
    )

    # Present only on an edit that read a cross edge to a node an earlier edit had
    # replaced, so a filter on the column finds those edits with no row decoded.
    StaleCrossEdges = _Attribute(
        key=b"stale_cx",
        family_id="2",
        serializer=serializers.NumPyValue(dtype=basetypes.FLAG),
    )

    # Whole milliseconds from an edit's log row written to its rows written, set when
    # it succeeds. Zero-padded digits sort as numbers, so a value range in storage
    # selects the edits that took at least so long.
    Duration = _Attribute(
        key=b"duration_ms", family_id="0", serializer=serializers.UInt64String()
    )

    # Whole milliseconds the gate of an edit's first run took, present on a succeeded or
    # failed edit whose gate ran; no part of it is in `RepairDuration`.
    GateDuration = _Attribute(
        key=b"gate_ms", family_id="0", serializer=serializers.UInt64String()
    )

    # Whole milliseconds the repair of an edit took, its own gate included, present on a
    # succeeded or failed edit that started one.
    RepairDuration = _Attribute(
        key=b"repair_ms", family_id="0", serializer=serializers.UInt64String()
    )

    @staticmethod
    def all():
        return [
            OperationLogs.OperationID,
            OperationLogs.UndoOperationID,
            OperationLogs.RedoOperationID,
            OperationLogs.UserID,
            OperationLogs.RootID,
            OperationLogs.SourceID,
            OperationLogs.SinkID,
            OperationLogs.SourceCoordinate,
            OperationLogs.SinkCoordinate,
            OperationLogs.BoundingBoxOffset,
            OperationLogs.AddedEdge,
            OperationLogs.RemovedEdge,
            OperationLogs.Affinity,
            OperationLogs.Status,
            OperationLogs.OperationException,
            OperationLogs.OperationTimeStamp,
            OperationLogs.IndividualOperationIDs,
            OperationLogs.CombinedOperationID,
            OperationLogs.L2ChunkLockScope,
            OperationLogs.StaleCrossEdges,
            OperationLogs.Duration,
            OperationLogs.GateDuration,
            OperationLogs.RepairDuration,
        ]


def from_key(family_id: str, key: bytes):
    try:
        return _Attribute._attributes[(family_id, key)]
    except KeyError:
        # FIXME: Look if the key matches a columnarray pattern and
        #        remove loop initialization in _AttributeArray.__init__()
        raise KeyError(f"Unknown key {family_id}:{key.decode()}")
