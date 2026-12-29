# pylint: disable=missing-docstring, redefined-outer-name
import functools
import inspect
import itertools
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from hypothesis import HealthCheck, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine
from hypothesis.stateful import invariant
from hypothesis.stateful import rule
from hypothesis.stateful import run_state_machine_as_test

from kvdbclient import attributes
from kvdbclient import get_client_class
from kvdbclient import read_scope
from kvdbclient.base import RowsAlike
from kvdbclient.serializers import serialize_uint64

from helpers import CHILD
from helpers import LOG_WRITTEN
from helpers import no_future
from helpers import node_ids
from helpers import write_node

PARENT = attributes.Hierarchy.Parent
FAKE_EDGES = attributes.Connectivity.FakeEdges
ATOMIC = attributes.Connectivity.AtomicCrossChunkEdge[2]
# Ids the size of real node ids: past 2**53 a float no longer tells neighbours apart.
BASE = 2**56
ROOT, OP = np.uint64(BASE + 100), np.uint64(1)
NODE, NO_NODE = np.uint64(BASE + 500), np.uint64(BASE + 999)


def _child(rows: dict[np.uint64, object]) -> list[int]:
    """The newest children of `NODE` in a `read_nodes` answer, whatever its key form."""
    [row] = rows.values()
    cells = row if isinstance(row, list) else next(iter(row.values()))
    return cells[0].value.tolist()


@pytest.fixture
def locked(one_table):
    """A stand-in over a client holding a root lock, as an edit run has it, on a table
    with one node, and a way to rewrite that node from another client, which the
    stand-in cannot see happen."""
    client, other = one_table(), one_table()
    write_node(client, NODE, {CHILD: node_ids(10), PARENT: np.uint64(42)}, LOG_WRITTEN)

    def rewrite(child, node=NODE, time_stamp=None, columns=None):
        write_node(other, node, columns or {CHILD: node_ids(child)}, time_stamp)

    _lock(client)
    cached = read_scope.CachedClient(client)
    yield cached, rewrite
    cached.close()
    client.unlock_root(ROOT, OP)


def _lock(client, root=ROOT, operation=OP) -> None:
    locked, _ = client.lock_roots([root], operation, no_future([root]))
    assert locked


def _recording(base, note):
    """`base` whose every read of rows that reaches storage is given to `note` first, its
    arguments by name."""

    class Recording(base):
        @functools.wraps(base.read_nodes)
        def read_nodes(self, *args, **kwargs):
            bound = inspect.signature(base.read_nodes).bind(self, *args, **kwargs)
            note(**bound.arguments)
            return base.read_nodes(self, *args, **kwargs)

    return Recording


def _unwrapped(client) -> bool:
    """Whether `client.read_nodes` is its class's own function, with nothing in front."""
    return getattr(client.read_nodes, "__func__", None) is type(client).read_nodes


#: Each read a stand-in serves, giving the newest value of one column in one row.
_READS = {
    "read_nodes": lambda client, row, column: client.read_nodes(
        node_ids=[row], properties=column
    )[row][0].value,
    "read_node": lambda client, row, column: client.read_node(row, column)[0].value,
    "read_newest": lambda client, row, column: client.read_newest(
        [row], {column: 0}
    ).values,
}


def _by(*names: str):
    """Runs a test once by each of these of `_READS`, its `read`."""
    return pytest.mark.parametrize("read", [_READS[name] for name in names], ids=names)


class TestRepeatableReads:
    def test_through_a_stand_in_a_repeated_read_is_its_first_answer(self, locked):
        client, rewrite = locked
        ids = node_ids(NODE, NO_NODE)
        first = client.read_nodes(node_ids=ids, properties=CHILD)
        rewrite(11)
        rewrite(7, node=NO_NODE)
        second = client.read_nodes(node_ids=ids, properties=CHILD)
        assert set(first) == set(second) == {NODE}
        assert _child(second) == [10]

    def test_the_client_itself_keeps_nothing(self, one_table):
        """i.1: a root lock opens no cache, and a stand-in sets nothing on its client,
        so every read on the client is storage's while the stand-in keeps its own."""
        client, other = one_table(), one_table()
        write_node(client, NODE, {CHILD: node_ids(10)})
        _lock(client)
        client.read_nodes(node_ids=[NODE], properties=CHILD)
        before = set(vars(client))
        cached = read_scope.CachedClient(client)
        assert _child(cached.read_nodes(node_ids=[NODE], properties=CHILD)) == [10]
        write_node(other, NODE, {CHILD: node_ids(11)})
        assert _child(client.read_nodes(node_ids=[NODE], properties=CHILD)) == [11]
        assert _child(cached.read_nodes(node_ids=[NODE], properties=CHILD)) == [10]
        assert set(vars(client)) == before and _unwrapped(client)
        cached.close()
        client.unlock_root(ROOT, OP)

    def test_close_empties_it_and_an_unlock_does_not(self, locked):
        """An unlock leaves the cache serving; a close empties it, the client open."""
        client, rewrite = locked
        client.read_nodes(node_ids=[NODE], properties=CHILD)
        rewrite(11)
        client.unlock_root(ROOT, OP)
        assert _child(client.read_nodes(node_ids=[NODE], properties=CHILD)) == [10]
        client.close()
        assert _child(client.read_nodes(node_ids=[NODE], properties=CHILD)) == [11]

    def test_a_forgotten_row_is_read_again_and_the_rest_stay_kept(self, locked):
        """A row `forget` names answered from its kept copy once storage changed it, or a
        row it does not name read from storage again."""
        client, rewrite = locked
        node = np.uint64(BASE + 600)
        rewrite(20, node=node)
        client.read_nodes(node_ids=node_ids(NODE, node), properties=CHILD)
        rewrite(11)
        rewrite(21, node=node)
        client.forget(node_ids(NODE))
        rows = client.read_nodes(node_ids=node_ids(NODE, node), properties=CHILD)
        assert {int(row): cells[0].value.tolist() for row, cells in rows.items()} == {
            int(NODE): [11],
            int(node): [20],
        }

    def test_a_row_the_client_writes_is_read_again(self, locked):
        client, _ = locked
        client.read_nodes(node_ids=[NODE], properties=CHILD)
        write_node(client, NODE, {CHILD: node_ids(12)})
        assert _child(client.read_nodes(node_ids=[NODE], properties=CHILD)) == [12]

    def test_rows_alike_the_client_writes_are_read_again(self, locked):
        client, _ = locked
        client.read_nodes(node_ids=[NODE], properties=CHILD)
        ids = np.array([NODE, NODE + np.uint64(1)], dtype=np.uint64)
        client.write([RowsAlike(ids, {CHILD: node_ids(12)})])
        assert _child(client.read_nodes(node_ids=[NODE], properties=CHILD)) == [12]

    def test_a_write_from_another_thread_drops_the_holder_s_row(self, locked):
        client, _ = locked
        client.read_nodes(node_ids=[NODE], properties=CHILD)
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(write_node, client, NODE, {CHILD: node_ids(12)}).result()
        assert _child(client.read_nodes(node_ids=[NODE], properties=CHILD)) == [12]

    def test_a_row_the_client_deletes_is_read_again(self, locked):
        client, _ = locked
        client.read_nodes(node_ids=[NODE], properties=CHILD)
        client.delete_row(serialize_uint64(NODE))
        assert client.read_nodes(node_ids=[NODE], properties=CHILD) == {}

    def test_a_fake_edge_row_the_client_writes_is_read_again(self, locked):
        client, _ = locked
        edges = node_ids(1, 2).reshape(1, 2)
        row_key = serialize_uint64(NODE, fake_edges=True)
        ask = {"node_ids": [NODE], "properties": FAKE_EDGES, "fake_edges": True}
        assert client.read_nodes(**ask) == {}
        client.write([client.mutate_row(row_key, {FAKE_EDGES: edges})])
        np.testing.assert_array_equal(client.read_nodes(**ask)[NODE][0].value, edges)

    def test_newest_reads_share_their_first_answer(self, locked):
        client, rewrite = locked
        now = datetime.now(timezone.utc)
        ask = {"node_ids": [NODE], "properties": CHILD, "end_time_inclusive": True}
        assert _child(client.read_nodes(end_time=now, **ask)) == [10]
        rewrite(11)
        later = now + timedelta(seconds=5)
        assert _child(client.read_nodes(end_time=later, **ask)) == [10]

    @pytest.mark.parametrize(
        "first, second",
        [
            ("no bound", "newest"),
            ("newest", "no bound"),
            ("newest", "later past"),
            ("no bound", "later past"),
            ("early past", "later past"),
            ("early past", "newest"),
            ("early past", "no bound"),
        ],
    )
    def test_a_read_of_another_time_class_is_cut_from_the_first_fetch(
        self, locked, first, second
    ):
        """i.7: every bound is cut from one whole read, so another client's rewrite
        between two reads of the row is not seen, a newest read after a past one too."""
        client, rewrite = locked
        bounds = {
            "no bound": lambda: None,
            "newest": lambda: datetime.now(timezone.utc) + timedelta(seconds=5),
            "early past": lambda: LOG_WRITTEN + timedelta(days=1),
            "later past": lambda: LOG_WRITTEN + timedelta(days=3),
        }
        ask = {"node_ids": [NODE], "properties": CHILD, "end_time_inclusive": True}
        assert _child(client.read_nodes(end_time=bounds[first](), **ask)) == [10]
        rewrite(11, time_stamp=LOG_WRITTEN + timedelta(days=2))
        assert _child(client.read_nodes(end_time=bounds[second](), **ask)) == [10]

    @pytest.mark.parametrize(
        "first, second",
        [
            ({"properties": CHILD}, {"properties": [CHILD]}),
            ({"properties": [CHILD]}, {"properties": [CHILD, PARENT]}),
            ({"properties": CHILD}, {"properties": CHILD, "start_time": LOG_WRITTEN}),
            ({"properties": [CHILD]}, {"properties": [CHILD], "attr_keys": False}),
            (
                {"properties": CHILD, "end_time": LOG_WRITTEN},
                {"properties": CHILD, "end_time": LOG_WRITTEN, "end_time_inclusive": 1},
            ),
        ],
        ids=["one or listed", "columns", "start", "plain keys", "end"],
    )
    def test_a_read_that_differs_in_one_argument_is_cut_from_the_first_fetch(
        self, locked, first, second
    ):
        client, rewrite = locked
        client.read_nodes(node_ids=[NODE], **first)
        rewrite(11, time_stamp=LOG_WRITTEN)
        assert _child(client.read_nodes(node_ids=[NODE], **second)) == [10]

    def test_a_row_is_fetched_once_whatever_is_asked_of_it(self, one_table, backend):
        """i.1: columns, bounds, `latest`, key form and the single-row read, all cut from
        one storage read of each row."""
        base = get_client_class(backend.name)
        fetched = []

        class Counting(base):
            @functools.wraps(base.read_nodes)
            def read_nodes(self, *args, **kwargs):
                bound = inspect.signature(base.read_nodes).bind(self, *args, **kwargs)
                ids = bound.arguments.get("node_ids")
                fetched.extend([] if ids is None else np.asarray(ids).tolist())
                return base.read_nodes(self, *args, **kwargs)

        client = one_table(client_class=Counting)
        write_node(
            client, NODE, {CHILD: node_ids(10), PARENT: np.uint64(42)}, LOG_WRITTEN
        )
        cached = read_scope.CachedClient(client)
        past = LOG_WRITTEN + timedelta(days=1)
        asks = [
            {"properties": CHILD},
            {"properties": [CHILD, PARENT]},
            {"properties": PARENT, "latest": True},
            {"properties": CHILD, "end_time": past},
            {"properties": CHILD, "end_time": past, "end_time_inclusive": True},
            {"properties": [PARENT], "start_time": LOG_WRITTEN},
            {"properties": [CHILD], "attr_keys": False},
        ]
        fetched.clear()
        for ask in asks:
            cached.read_nodes(node_ids=[NODE, NO_NODE], **ask)
            cached.read_node(NODE, **{k: v for k, v in ask.items() if k != "attr_keys"})
        assert sorted(fetched) == sorted([int(NODE), int(NO_NODE)])
        cached.close()

    def test_a_row_is_read_twice_only_once_its_newest_cells_are_too_few(
        self, one_table, backend
    ):
        """275 i.3: any newest read, and any read of a column written once, is cut from
        the first read; the first read of more than it holds reads the row once more, and
        nothing after it does."""
        sent = []

        def note(node_ids, versions=None, **_):
            sent.append((np.asarray(node_ids).tolist(), versions))

        client = one_table(
            client_class=_recording(get_client_class(backend.name), note)
        )
        write_node(client, NODE, {PARENT: np.uint64(42)}, LOG_WRITTEN)
        for days, child in enumerate((10, 11, 12)):
            when = LOG_WRITTEN + timedelta(days=days)
            write_node(client, NODE, {CHILD: node_ids(child)}, when)
        cached = read_scope.CachedClient(client)
        both = {"node_ids": [NODE], "properties": [CHILD, PARENT]}
        for ask in (
            {**both, "latest": True},
            {**both, "latest": True, "end_time": LOG_WRITTEN + timedelta(days=2)},
            {"node_ids": [NODE], "properties": PARENT},
            {**both, "start_time": LOG_WRITTEN + timedelta(days=1)},
        ):
            assert _plain(cached.read_nodes(**ask)) == _plain(client.read_nodes(**ask))
        first = ([int(NODE)], read_scope._NEWEST)
        assert [one for one in sent if one[1] is not None] == [first]
        del sent[:]
        early = {**both, "latest": True, "end_time": LOG_WRITTEN + timedelta(days=1)}
        for keep in (False, True, True):
            answer = cached.read_nodes(**early, keep=keep)[NODE]
            assert [cell.value.tolist() for cell in answer[CHILD]] == [[10]]
            assert [int(cell.value) for cell in answer[PARENT]] == [42]
        every = cached.read_nodes(**both)
        assert sent == [([int(NODE)], None)]
        assert _plain(every) == _plain(client.read_nodes(**both))
        assert list(every[NODE]) == list(client.read_nodes(**both)[NODE])
        cached.close()

    def test_a_row_read_twice_keeps_what_its_first_read_gave(self, locked):
        """275 i.5: what another client writes between the two reads is seen no more than
        with one read, whenever it is dated after the oldest cell the first read gave.
        """
        client, rewrite = locked
        for days, child in ((2, 11), (4, 12)):
            rewrite(child, time_stamp=LOG_WRITTEN + timedelta(days=days))
        ask = {"node_ids": [NODE], "properties": CHILD}
        assert _child(client.read_nodes(**ask, latest=True)) == [12]
        rewrite(13)
        rewrite(14, time_stamp=LOG_WRITTEN + timedelta(days=3))
        cells = client.read_nodes(**ask)[NODE]
        assert [cell.value.tolist() for cell in cells] == [[12], [11], [10]]
        assert _child(client.read_nodes(**ask, latest=True)) == [12]
        early = {"end_time": LOG_WRITTEN + timedelta(days=1), "latest": True}
        assert _child(client.read_nodes(**ask, **early)) == [10]

    def test_a_row_deleted_between_its_two_reads_keeps_what_its_first_gave(
        self, locked, one_table
    ):
        client, rewrite = locked
        for days, child in ((2, 11), (4, 12)):
            rewrite(child, time_stamp=LOG_WRITTEN + timedelta(days=days))
        ask = {"node_ids": [NODE], "properties": CHILD}
        assert _child(client.read_nodes(**ask, latest=True)) == [12]
        one_table().delete_row(serialize_uint64(NODE))
        cells = client.read_nodes(**ask)[NODE]
        assert [cell.value.tolist() for cell in cells] == [[12], [11]]

    @pytest.mark.parametrize(
        "extra",
        [{"user_id": "someone"}, {"value_from": b"\x00"}, {"fake_edges": True}],
        ids=["user", "raw value", "fake-edge row"],
    )
    def test_a_read_an_argument_the_cut_does_not_honour_names_is_storage_s(
        self, one_table, backend, extra
    ):
        """i.4: such a read reaches the client each time it is asked."""
        sent = []

        def note(**asked):
            sent.append({name: asked.get(name) for name in extra})

        client = one_table(
            client_class=_recording(get_client_class(backend.name), note)
        )
        write_node(client, NODE, {CHILD: node_ids(10)}, LOG_WRITTEN)
        cached = read_scope.CachedClient(client)
        for _ in range(2):
            cached.read_nodes(node_ids=[NODE], properties=CHILD, **extra)
        assert sent[-2:] == [extra, extra]
        cached.close()

    def test_a_read_naming_an_argument_a_client_adds_is_storage_s(
        self, one_table, backend
    ):
        """i.4: an argument the cut does not know, given a value, sends the read to the
        client each time; left at its default, kept rows answer it."""
        base = get_client_class(backend.name)
        limits = []

        class WithLimit(base):
            def read_nodes(self, *args, limit=None, **kwargs):
                limits.append(limit)
                return base.read_nodes(self, *args, **kwargs)

        signature = inspect.signature(base.read_nodes)
        added = inspect.Parameter("limit", inspect.Parameter.KEYWORD_ONLY, default=None)
        WithLimit.read_nodes.__signature__ = signature.replace(
            parameters=[*signature.parameters.values(), added]
        )
        client = one_table(client_class=WithLimit)
        write_node(client, NODE, {CHILD: node_ids(10)}, LOG_WRITTEN)
        cached = read_scope.CachedClient(client)
        limits.clear()
        for _ in range(2):
            cached.read_nodes(node_ids=[NODE], properties=CHILD, limit=5)
        for _ in range(2):
            cached.read_nodes(node_ids=[NODE], properties=CHILD)
        assert limits == [5, 5, None]
        cached.close()

    def test_a_read_keeping_nothing_is_cut_from_kept_rows_and_keeps_the_rest_out(
        self, one_table, backend
    ):
        """236 i.12: a `keep=False` read over a kept row and a missing one sends one read,
        of the missing row alone with the read's own arguments, and answers as storage
        does; the missing row is not kept, so a later read fetches it whole."""
        sent = []

        def note(node_ids, properties=None, latest=False, **_):
            sent.append((np.asarray(node_ids).tolist(), properties, latest))

        client = one_table(
            client_class=_recording(get_client_class(backend.name), note)
        )
        other = np.uint64(BASE + 600)
        write_node(
            client, NODE, {CHILD: node_ids(10), PARENT: np.uint64(42)}, LOG_WRITTEN
        )
        write_node(
            client, other, {CHILD: node_ids(20), PARENT: np.uint64(43)}, LOG_WRITTEN
        )
        asked = {"node_ids": [other, NODE], "properties": [CHILD], "latest": True}
        stored = _plain(client.read_nodes(**asked))
        cached = read_scope.CachedClient(client)
        cached.read_nodes(node_ids=[NODE], properties=PARENT)
        del sent[:]
        rows = cached.read_nodes(**asked, keep=False)
        assert sent == [([int(other)], [CHILD], True)]
        assert list(rows) == [NODE, other] and _plain(rows) == stored
        del sent[:]
        cached.read_nodes(node_ids=[other], properties=PARENT)
        cached.read_nodes(node_ids=[other, NODE], properties=CHILD)
        assert sent == [([int(other)], None, False)]
        cached.close()

    def test_the_newest_cells_ask_storage_for_what_is_not_kept_alone(
        self, one_table, backend
    ):
        """274 i.6: a row kept is asked for no more, whatever is asked of it; those not
        kept are read whole in one read, each once however often asked; with `keep=False`
        for the columns alone, and kept nowhere; one with too few cells once more, alone.
        """
        sent = []

        def note(node_ids, properties=None, versions=None, **_):
            sent.append((np.asarray(node_ids).tolist(), properties, versions))

        client = one_table(
            client_class=_recording(get_client_class(backend.name), note)
        )
        kept, lacking, passed = NODE, np.uint64(BASE + 600), np.uint64(BASE + 700)
        for days, child in enumerate((10, 11, 12)):
            when = LOG_WRITTEN + timedelta(days=days)
            write_node(client, kept, {CHILD: node_ids(child)}, when)
        for node in (lacking, passed):
            cells = {CHILD: node_ids(node), PARENT: np.uint64(42)}
            write_node(client, node, cells, LOG_WRITTEN)
        cached = read_scope.CachedClient(client)

        def asks(*ask, **options):
            """What storage is asked for by `read_newest`, its answer a plain client's."""
            expected = client.read_newest(*ask)
            del sent[:]
            answer = cached.read_newest(*ask, **options)
            assert [part.tolist() for part in answer] == [
                part.tolist() for part in expected
            ]
            return list(sent)

        both, early = {CHILD: 1, PARENT: 0}, LOG_WRITTEN + timedelta(days=1)
        cached.read_nodes(node_ids=[kept], properties=PARENT)
        first = (None, read_scope._NEWEST)
        assert asks([lacking, kept, lacking], both) == [([int(lacking)], *first)]
        assert asks([kept, lacking, NO_NODE], {CHILD: 5}) == [([int(NO_NODE)], *first)]
        assert asks([NO_NODE, lacking, kept], both) == []
        for _ in range(2):
            alone = ([int(passed)], [CHILD], None)
            assert asks([passed, kept, passed], {CHILD: 1}, keep=False) == [alone]
        assert asks([lacking, kept], both, early) == [([int(kept)], None, None)]
        assert asks([lacking, kept], both, early, keep=False) == []
        cached.close()

    def test_a_client_with_no_cache_answers_a_read_keeping_nothing_as_any(
        self, one_table
    ):
        """236 i.13: a client's own `read_nodes` ignores `keep`."""
        client = one_table()
        write_node(
            client, NODE, {CHILD: node_ids(10), PARENT: np.uint64(42)}, LOG_WRITTEN
        )
        for options in (
            {"properties": CHILD},
            {"properties": [CHILD, PARENT], "latest": True},
            {"end_time": LOG_WRITTEN + timedelta(days=1)},
        ):
            asked = {"node_ids": [NODE, NO_NODE], **options}
            alike = _plain(client.read_nodes(**asked, keep=False))
            assert alike == _plain(client.read_nodes(**asked)) != {}

    def test_an_atomic_cx_read_is_cut_from_the_kept_row(self, locked):
        """i.4: the unfiltered fetch holds atomic cx edges, so a read of them is kept."""
        client, rewrite = locked
        ask = {"node_ids": [NODE], "properties": ATOMIC}
        rewrite(None, columns={ATOMIC: node_ids(1, 2).reshape(1, 2)})
        assert client.read_nodes(**ask)[NODE][0].value.tolist() == [[1, 2]]
        rewrite(None, columns={ATOMIC: node_ids(3, 4).reshape(1, 2)})
        assert client.read_nodes(**ask)[NODE][0].value.tolist() == [[1, 2]]

    @_by("read_nodes", "read_node")
    def test_a_lock_column_read_is_storage_s(self, locked, read):
        """i.4: a lock cell changes outside `write`, so its read reaches storage each time."""
        client, _ = locked
        assert read(client, ROOT, attributes.Concurrency.Lock) == OP
        client.unlock_root(ROOT, OP)
        _lock(client, operation=np.uint64(2))
        assert read(client, ROOT, attributes.Concurrency.Lock) == 2

    @pytest.mark.parametrize(
        "read",
        [
            lambda client: client.read_node(properties=CHILD),
            lambda client: client.read_node(NODE, CHILD, None, None, *[False] * 4),
        ],
        ids=["no row", "one argument too many"],
    )
    def test_a_read_its_client_would_refuse_is_refused_the_same(self, locked, read):
        client, _ = locked
        with pytest.raises(TypeError, match="argument"):
            read(client)

    @pytest.mark.parametrize(
        "read",
        [
            lambda client, **kw: client.read_nodes(node_ids=[NODE], **kw)[NODE],
            lambda client, **kw: client.read_node(NODE, **kw),
        ],
        ids=["rows", "row"],
    )
    def test_a_full_read_after_a_newest_read_returns_every_version(self, locked, read):
        client, rewrite = locked
        rewrite(11, time_stamp=LOG_WRITTEN + timedelta(days=1))
        rewrite(12, time_stamp=LOG_WRITTEN + timedelta(days=2))
        newest = read(client, properties=CHILD, latest=True)
        every = read(client, properties=CHILD)
        assert [cell.value.tolist() for cell in newest] == [[12]]
        assert [cell.value.tolist() for cell in every] == [[12], [11], [10]]

    def test_a_fake_edge_read_is_not_the_plain_row_s(self, locked):
        client, _ = locked
        client.read_nodes(node_ids=[NODE], properties=CHILD)
        assert client.read_nodes(node_ids=[NODE], properties=CHILD, fake_edges=1) == {}

    def test_a_single_row_read_repeats_its_first_answer(self, locked):
        client, rewrite = locked
        assert client.read_node(NODE, properties=CHILD)[0].value.tolist() == [10]
        assert client.read_node(NO_NODE, properties=CHILD) == []
        assert client.read_node(NO_NODE, properties=[CHILD, PARENT]) == {}
        rewrite(11)
        rewrite(7, node=NO_NODE)
        assert client.read_node(NODE, properties=CHILD)[0].value.tolist() == [10]
        assert client.read_node(NO_NODE, properties=CHILD) == []
        assert client.read_node(NO_NODE, properties=[CHILD, PARENT]) == {}

    def test_a_row_the_client_wrote_is_fetched_once_more_then_kept(self, locked):
        """i.3: the read after the stand-in's own write fetches the row whole again, and
        that fetch then stands."""
        client, rewrite = locked
        write_node(client, NODE, {CHILD: node_ids(12)})
        rewrite(13)
        assert _child(client.read_nodes(node_ids=[NODE], properties=CHILD)) == [13]
        rewrite(14)
        assert _child(client.read_nodes(node_ids=[NODE], properties=CHILD)) == [13]
        assert client.read_node(NODE, properties=CHILD)[0].value.tolist() == [13]

    def test_rows_come_back_in_ascending_id_whatever_the_order_asked(self, locked):
        client, rewrite = locked
        rewrite(7, node=NO_NODE)
        low = np.uint64(BASE + 400)
        write_node(client, low, {CHILD: node_ids(4)})
        for _ in range(2):
            rows = client.read_nodes(node_ids=[NO_NODE, NODE, low], properties=CHILD)
            assert list(rows) == [low, NODE, NO_NODE]

    def test_a_lock_column_is_never_kept(self, locked):
        client, _ = locked
        taken = client.get_lock_timestamp(ROOT, OP)
        time.sleep(0.01)
        assert client.renew_lock(ROOT, OP)
        assert client.get_lock_timestamp(ROOT, OP) > taken

    @_by("read_nodes", "read_node", "read_newest")
    def test_another_thread_reads_storage(self, locked, read):
        client, rewrite = locked
        assert read(client, NODE, CHILD).tolist() == [10]
        rewrite(11)
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(read, client, NODE, CHILD).result().tolist() == [11]
        assert read(client, NODE, CHILD).tolist() == [10]

    def test_a_caller_s_change_to_a_row_leaves_the_next_answer_whole(self, locked):
        client, _ = locked
        client.read_nodes(node_ids=[NODE], properties=CHILD)[NODE].clear()
        assert _child(client.read_nodes(node_ids=[NODE], properties=CHILD)) == [10]

    def test_a_range_read_and_a_read_of_every_column_are_storage_s(self, locked):
        client, rewrite = locked
        ranged = {"start_id": NODE, "end_id": NODE, "end_id_inclusive": True}
        client.read_nodes(properties=CHILD, **ranged)
        client.read_nodes(node_ids=[NODE])
        rewrite(11)
        assert _child(client.read_nodes(properties=CHILD, **ranged)) == [11]
        assert client.read_nodes(node_ids=[NODE])[NODE][CHILD][0].value.tolist() == [11]

    def test_rows_beside_many_written_rows_are_all_returned(self, locked):
        client, rewrite = locked
        written = np.arange(BASE + 1000, BASE + 1080, 2, dtype=np.uint64)
        beside = written + np.uint64(1)
        for row in np.concatenate([written, beside]):
            rewrite(row, node=row)
        for row in written:
            write_node(client, row, {CHILD: node_ids(row)})
        asked = np.concatenate([written, beside])
        rows = client.read_nodes(node_ids=asked, properties=CHILD)
        assert list(rows) == sorted(asked.tolist())

    def test_a_cell_the_client_deletes_is_read_again(self, locked):
        client, _ = locked
        client.read_nodes(node_ids=[NODE], properties=CHILD)
        client.delete_cells([(serialize_uint64(NODE), CHILD, [LOG_WRITTEN])])
        assert client.read_nodes(node_ids=[NODE], properties=CHILD) == {}

    def test_a_method_the_cache_does_not_know_empties_it_and_it_keeps_serving(
        self, one_table, backend
    ):
        base = get_client_class(backend.name)

        class WithRewrite(base):
            def rewrite_node(self, node, child):
                """Writes past the client's own `write`, as an unknown method may."""
                row = self.mutate_row(serialize_uint64(node), {CHILD: node_ids(child)})
                base.write(self, [row])

        client, other = one_table(client_class=WithRewrite), one_table()
        write_node(client, NODE, {CHILD: node_ids(10)}, LOG_WRITTEN)
        cached = read_scope.CachedClient(client)
        cached.read_nodes(node_ids=[NODE], properties=CHILD)
        cached.rewrite_node(NODE, 11)
        assert _child(cached.read_nodes(node_ids=[NODE], properties=CHILD)) == [11]
        write_node(other, NODE, {CHILD: node_ids(12)})
        assert _child(cached.read_nodes(node_ids=[NODE], properties=CHILD)) == [11]
        cached.close()

    def test_every_call_an_edit_makes_under_its_lock_leaves_the_scope_serving(
        self, locked
    ):
        client, rewrite = locked
        client.read_nodes(node_ids=[NODE], properties=CHILD)
        rewrite(11)
        client.mutate_row(serialize_uint64(NODE), {CHILD: node_ids(1)})
        client.newest_cells([None], {CHILD: 0}, None)
        client.read_log_entry(np.uint64(1))
        client.read_log_entries(operation_ids=[np.uint64(1)])
        client.create_node_ids(np.uint64(BASE), 2)
        client.create_operation_id()
        client.get_max_node_id(np.uint64(BASE))
        client.get_max_operation_id()
        client.get_consolidated_lock_timestamp([ROOT], [OP])
        client.get_lock_timestamp(ROOT, OP)
        assert client.renew_locks([ROOT], OP)
        for lock, unlock in [
            (client.lock_by_row_key, client.unlock_by_row_key),
            (client.lock_by_row_key_with_indefinite, client.unlock_by_row_key),
            (
                client.lock_by_row_key_indefinitely,
                client.unlock_indefinitely_locked_by_row_key,
            ),
        ]:
            assert lock(b"chunk_lock", OP)
            client.renew_lock_by_row_key(b"chunk_lock", OP)
            unlock(b"chunk_lock", OP)
        assert client.lock_roots_indefinitely([ROOT], OP, no_future([ROOT]))[0]
        client.unlock_indefinitely_locked_root(ROOT, OP)
        assert _child(client.read_nodes(node_ids=[NODE], properties=CHILD)) == [10]

    def test_a_caller_s_change_to_a_cell_leaves_the_next_answer_whole(self, locked):
        client, _ = locked
        [cell] = client.read_nodes(node_ids=[NODE], properties=CHILD)[NODE]
        with pytest.raises(ValueError):
            cell.value[0] = 7
        cell.value = node_ids(7)
        assert _child(client.read_nodes(node_ids=[NODE], properties=CHILD)) == [10]

    def test_a_column_whose_values_could_change_in_place_is_served_as_copies(
        self, locked
    ):
        """i.5: a pickled value is the caller's own copy, cut from the one fetch."""
        client, rewrite = locked
        status = attributes.OperationLogs.Status  # pickled: its values are mutable
        rewrite(None, columns={status: [1]})
        first = client.read_nodes(node_ids=[NODE], properties=status)[NODE][0].value
        first.append(2)
        rewrite(None, columns={status: [9]})
        assert client.read_nodes(node_ids=[NODE], properties=status)[NODE][0].value == [
            1
        ]


#: Every column set a read can name, one column bare or listed.
_COLUMN_SETS = [CHILD, [CHILD], PARENT, [PARENT], [CHILD, PARENT]]
#: A read's end bound in each time class; the newest is taken at the read.
_BOUNDS = {
    "no bound": lambda: None,
    "newest": lambda: datetime.now(timezone.utc) + timedelta(seconds=5),
    "early past": lambda: LOG_WRITTEN + timedelta(days=1),
    "later past": lambda: LOG_WRITTEN + timedelta(days=3),
}
#: The past times a write or a cell deletion takes, around the past bounds.
_PAST_WRITES = [LOG_WRITTEN + timedelta(days=days) for days in (0, 2, 4)]
_ROWS = 4


def _plain(answer):
    """A read's answer as values and times, whatever its form, so two reads compare."""
    if isinstance(answer, dict):
        return {key: _plain(value) for key, value in answer.items()}
    return [(np.asarray(cell.value).tolist(), cell.timestamp) for cell in answer]


def test_reads_through_a_stand_in_equal_storage_s(one_table, backend, way):
    """t.1, i.2: seeded reads of every time class, start bound, end inclusion, column set
    and key form, between writes and deletes through a stand-in; each read on its making
    thread equals the same read sent by a client with no stand-in, whichever way
    Bigtable's reads take."""
    if backend.name != "bigtable" and way == "library":
        pytest.skip("only Bigtable's client has the compiled decoder to turn off")
    client, plain = one_table(), one_table()
    rounds = itertools.count(1)
    rows = st.integers(0, _ROWS - 1)
    columns = st.sampled_from(_COLUMN_SETS)
    bounds = st.sampled_from(sorted(_BOUNDS))

    class ReadsAgainstStorage(RuleBasedStateMachine):
        def __init__(self):
            super().__init__()
            # Each example's own rows, so no example reads another's writes.
            first = BASE + 10_000 * next(rounds)
            self.rows = [np.uint64(first + at) for at in range(_ROWS)]
            for row in self.rows[:-1]:
                cells = {CHILD: node_ids(row), PARENT: np.uint64(42)}
                write_node(plain, row, cells, LOG_WRITTEN)
            self.cached = read_scope.CachedClient(client)
            # The last reads asked, asked again after each step of what is kept.
            self.recent = []

        def teardown(self):
            self.cached.close()

        @rule(
            at=rows,
            child=st.none() | st.integers(1, 99),
            parent=st.none() | st.integers(1, 99),
            when=st.sampled_from([None, *_PAST_WRITES]),
        )
        def write(self, at, child, parent, when):
            cells = {} if child is None else {CHILD: node_ids(child)}
            if parent is not None or not cells:
                cells[PARENT] = np.uint64(parent or 1)
            write_node(self.cached, self.rows[at], cells, when)

        @rule(
            at=rows,
            whole=st.booleans(),
            column=st.sampled_from([CHILD, PARENT]),
            when=st.sampled_from(_PAST_WRITES),
        )
        def delete(self, at, whole, column, when):
            row_key = serialize_uint64(self.rows[at])
            if whole:
                self.cached.delete_row(row_key)
            else:
                self.cached.delete_cells([(row_key, column, [when])])

        @rule(
            one=st.booleans(),
            asked=st.lists(rows, min_size=1, max_size=_ROWS, unique=True),
            properties=columns,
            bound=bounds,
            latest=st.booleans(),
            inclusive=st.booleans(),
            start=st.sampled_from([None, *_PAST_WRITES]),
            plain_keys=st.booleans(),
            keep=st.booleans(),
        )
        def read(
            self,
            one,
            asked,
            properties,
            bound,
            latest,
            inclusive,
            start,
            plain_keys,
            keep,
        ):
            ask = (
                one,
                asked,
                properties,
                bound,
                latest,
                inclusive,
                start,
                plain_keys,
                keep,
            )
            self.compare(ask)
            self.recent = [ask, *self.recent[:1]]

        @invariant()
        def kept_reads_are_storage_s(self):
            for ask in self.recent:
                self.compare(ask)

        def compare_newest(self, ask):
            """`read_newest` of the rows and columns `ask` reads, by the stand-in, by the
            plain client and laid from its `read_nodes`, a row asked twice."""
            _, asked, properties, bound, _, inclusive, _, _, keep = ask
            nodes = np.array([self.rows[at] for at in [*asked, asked[0]]])
            numbered = {CHILD: 1, PARENT: 0}
            if not isinstance(properties, list):
                numbered = {properties: numbered.get(properties, 5)}
            if not {CHILD, PARENT}.issuperset(numbered):
                return
            end = _BOUNDS[bound]()
            stored = plain.read_nodes(
                node_ids=nodes[:-1],
                properties=list(numbered),
                end_time=end,
                end_time_inclusive=inclusive,
                latest=True,
            )
            expected = [
                (at, numbered[column], np.asarray(cells[0].value).ravel().tolist())
                for at, node in enumerate(nodes)
                for column, cells in stored.get(node, {}).items()
            ]
            for reader in (self.cached, plain):
                cells = reader.read_newest(nodes, numbered, end, inclusive, keep)
                found = zip(cells.row.tolist(), cells.column.tolist(), cells.each())
                assert [(at, n, v.tolist()) for at, n, v in found] == expected

        def compare(self, ask):
            """The read `ask` by the stand-in and by the plain client, alike."""
            (
                one,
                asked,
                properties,
                bound,
                latest,
                inclusive,
                start,
                plain_keys,
                keep,
            ) = ask
            options = {
                "properties": properties,
                "start_time": start,
                "end_time": _BOUNDS[bound](),
                "end_time_inclusive": inclusive,
                "latest": latest,
            }
            if one:
                row = self.rows[asked[0]]
                cached = self.cached.read_node(row, **options)
                stored = plain.read_node(row, **options)
            else:
                options["node_ids"] = [self.rows[at] for at in asked]
                self.compare_newest(ask)
                if plain_keys and isinstance(properties, list):
                    options["attr_keys"] = False
                cached = self.cached.read_nodes(**options, keep=keep)
                stored = plain.read_nodes(**options)
            assert _plain(cached) == _plain(stored)

    run_state_machine_as_test(
        ReadsAgainstStorage,
        settings=settings(
            max_examples=30,
            stateful_step_count=20,
            deadline=None,
            database=None,
            derandomize=True,
            suppress_health_check=[HealthCheck.too_slow],
        ),
    )
