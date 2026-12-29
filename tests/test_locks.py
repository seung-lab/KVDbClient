# pylint: disable=missing-docstring
import logging
import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from kvdbclient.attributes import Concurrency

from helpers import CHILD
from helpers import no_future
from helpers import node_ids
from helpers import raise_backend_error
from helpers import write_node

ROOT, OTHER_ROOT = np.uint64(100), np.uint64(200)
ROOTS = [ROOT, OTHER_ROOT]
OP, OTHER_OP = np.uint64(1), np.uint64(2)
ROW, OTHER_ROW = b"chunk\x01\x02\x03", b"chunk_b"


def year_2000(_timestamp=None) -> datetime:
    """A worker's clock running far behind, in place of `get_valid_timestamp`."""
    return datetime(2000, 1, 1, tzinfo=timezone.utc)


class TestRootLock:
    def test_an_unheld_root_locks(self, client):
        assert client.lock_root(ROOT, OP) is True

    def test_a_held_root_refuses_another_op(self, client):
        client.lock_root(ROOT, OP)
        assert client.lock_root(ROOT, OTHER_OP) is False

    def test_roots_lock_independently(self, client):
        client.lock_root(ROOT, OP)
        assert client.lock_root(OTHER_ROOT, OTHER_OP) is True

    def test_an_indefinite_lock_refuses_it(self, client):
        client.lock_root_indefinitely(ROOT, OP)
        assert client.lock_root(ROOT, OTHER_OP) is False

    def test_unlock_frees_it_for_another_op(self, client):
        client.lock_root(ROOT, OP)
        client.unlock_root(ROOT, OP)
        assert client.lock_root(ROOT, OTHER_OP) is True

    def test_unlock_by_another_op_keeps_it(self, client):
        client.lock_root(ROOT, OP)
        client.unlock_root(ROOT, OTHER_OP)
        assert client.lock_root(ROOT, OTHER_OP) is False

    def test_renew_by_its_holder_succeeds(self, client):
        client.lock_root(ROOT, OP)
        assert client.renew_lock(ROOT, OP) is True

    def test_renew_by_another_op_fails(self, client):
        client.lock_root(ROOT, OP)
        assert client.renew_lock(ROOT, OTHER_OP) is False

    def test_renew_of_a_root_nobody_locked_fails(self, client):
        assert client.renew_lock(ROOT, OP) is False

    def test_a_refusal_logs_the_holders_at_debug(self, client, caplog):
        caplog.set_level(logging.DEBUG, logger=client.logger.name)
        client.lock_root(ROOT, OP)
        client.lock_root(ROOT, OTHER_OP)
        assert "Locked operation ids" in caplog.text


class TestIndefiniteRootLock:
    def test_an_unheld_root_locks(self, client):
        assert client.lock_root_indefinitely(ROOT, OP) is True

    def test_a_held_root_refuses_another_op(self, client):
        client.lock_root_indefinitely(ROOT, OP)
        assert client.lock_root_indefinitely(ROOT, OTHER_OP) is False

    def test_unlock_frees_it_for_another_op(self, client):
        client.lock_root_indefinitely(ROOT, OP)
        client.unlock_indefinitely_locked_root(ROOT, OP)
        assert client.lock_root_indefinitely(ROOT, OTHER_OP) is True

    def test_unlock_by_another_op_keeps_it(self, client):
        client.lock_root_indefinitely(ROOT, OP)
        client.unlock_indefinitely_locked_root(ROOT, OTHER_OP)
        assert client.lock_root_indefinitely(ROOT, OTHER_OP) is False

    def test_a_refusal_logs_the_holders_at_debug(self, client, caplog):
        caplog.set_level(logging.DEBUG, logger=client.logger.name)
        client.lock_root_indefinitely(ROOT, OP)
        client.lock_root_indefinitely(ROOT, OTHER_OP)
        assert "Indefinitely locked operation ids" in caplog.text

    def test_a_release_lets_go_of_both_locks(self, client):
        """And of nothing where the operation does not hold the root for good."""
        write_node(client, ROOT, {CHILD: node_ids(10)})
        assert client.lock_root(ROOT, OP)
        for one in (OP, OTHER_OP):
            assert client.release_root(ROOT, one) is False
        assert client.lock_root_indefinitely(ROOT, OP, leased=True)
        assert client.release_root(ROOT, OTHER_OP) is False
        assert client.lock_root(ROOT, OTHER_OP) is False
        assert client.release_root(ROOT, OP) is True
        locks = [Concurrency.Lock, Concurrency.IndefiniteLock]
        assert not client.read_node(ROOT, properties=locks)
        assert client.lock_root(ROOT, OTHER_OP) is True
        assert client.release_root(ROOT, OP) is False
        assert client.renew_lock(ROOT, OTHER_OP) is True

    def test_a_release_leaves_the_lock_of_another_operation(self, client_short_expiry):
        """One that locked the root once the first lock ran out, before the first operation
        locked it for good with no word of that."""
        client = client_short_expiry
        write_node(client, ROOT, {CHILD: node_ids(10)})
        assert client.lock_root(ROOT, OP)
        time.sleep(1.5)
        assert client.lock_root(ROOT, OTHER_OP)
        assert client.lock_root_indefinitely(ROOT, OP)
        assert client.release_root(ROOT, OP) is True
        rows = client.read_node(ROOT, properties=[Concurrency.Lock])
        assert rows[Concurrency.Lock][0].value == OTHER_OP
        assert client.lock_root_indefinitely(ROOT, OTHER_OP, leased=True)
        assert client.release_root(ROOT, OTHER_OP) is True

    def test_a_release_lets_go_of_a_root_whose_other_lock_is_gone(self, client):
        write_node(client, ROOT, {CHILD: node_ids(10)})
        assert client.lock_root_indefinitely(ROOT, OP)
        assert client.release_root(ROOT, OP) is True
        assert client.lock_root(ROOT, OTHER_OP) is True

    @pytest.mark.parametrize(
        "before, given",
        [
            ("nobody locked it", False),
            ("another holds it", False),
            ("it holds it", True),
            ("its lock expired", True),
            ("another took it since", False),
            ("another took it since and let go", False),
        ],
    )
    def test_with_leased_only_the_holder_of_the_newest_lock_gets_it(
        self, client_short_expiry, before, given
    ):
        client = client_short_expiry
        # A root has children, whoever holds it.
        write_node(client, ROOT, {CHILD: node_ids(10)})
        if before == "another holds it":
            client.lock_root(ROOT, OTHER_OP)
        elif before != "nobody locked it":
            assert client.lock_root(ROOT, OP)
        if before == "its lock expired" or "since" in before:
            time.sleep(client._lock_expiry.total_seconds() + 0.1)
        if "since" in before:
            assert client.lock_root(ROOT, OTHER_OP)
        if before.endswith("let go"):
            client.unlock_root(ROOT, OTHER_OP)
        assert client.lock_root_indefinitely(ROOT, OP, leased=True) is given
        # Refused, it leaves nothing behind.
        assert client.lock_root_indefinitely(ROOT, OTHER_OP) is not given

    def test_with_leased_a_lock_it_holds_for_good_is_refused_as_ever(self, client):
        write_node(client, ROOT, {CHILD: node_ids(10)})
        client.lock_root(ROOT, OP)
        assert client.lock_root_indefinitely(ROOT, OP, leased=True) is True
        assert client.lock_root_indefinitely(ROOT, OP, leased=True) is False


class TestRowKeyLock:
    def test_a_held_row_refuses_another_op(self, client):
        assert client.lock_by_row_key(ROW, OP) is True
        assert client.lock_by_row_key(ROW, OTHER_OP) is False

    def test_unlock_frees_it_for_another_op(self, client):
        client.lock_by_row_key(ROW, OP)
        client.unlock_by_row_key(ROW, OP)
        assert client.lock_by_row_key(ROW, OTHER_OP) is True

    def test_renew_by_its_holder_succeeds(self, client):
        client.lock_by_row_key(ROW, OP)
        assert client.renew_lock_by_row_key(ROW, OP) is True

    def test_renew_by_another_op_fails(self, client):
        client.lock_by_row_key(ROW, OP)
        assert client.renew_lock_by_row_key(ROW, OTHER_OP) is False


class TestRowKeyLockWithIndefinite:
    def test_a_clean_row_locks(self, client):
        assert client.lock_by_row_key_with_indefinite(ROW, OP) is True

    @pytest.mark.parametrize(
        "hold",
        ["lock_by_row_key_with_indefinite", "lock_by_row_key_indefinitely"],
        ids=["temporal", "indefinite"],
    )
    def test_either_held_lock_refuses_it(self, client, hold):
        getattr(client, hold)(ROW, OP)
        assert client.lock_by_row_key_with_indefinite(ROW, OTHER_OP) is False


class TestIndefiniteRowKeyLock:
    def test_a_held_row_refuses_another_op(self, client):
        assert client.lock_by_row_key_indefinitely(ROW, OP) is True
        assert client.lock_by_row_key_indefinitely(ROW, OTHER_OP) is False

    def test_rows_lock_independently(self, client):
        client.lock_by_row_key_indefinitely(ROW, OP)
        assert client.lock_by_row_key_indefinitely(OTHER_ROW, OTHER_OP) is True

    def test_unlock_frees_it_for_another_op(self, client):
        client.lock_by_row_key_indefinitely(ROW, OP)
        client.unlock_indefinitely_locked_by_row_key(ROW, OP)
        assert client.lock_by_row_key_indefinitely(ROW, OTHER_OP) is True

    def test_unlock_by_another_op_keeps_it(self, client):
        client.lock_by_row_key_indefinitely(ROW, OP)
        client.unlock_indefinitely_locked_by_row_key(ROW, OTHER_OP)
        assert client.lock_by_row_key_indefinitely(ROW, OTHER_OP) is False


class TestLockRoots:
    def test_locks_every_root(self, client):
        success, locked = client.lock_roots(ROOTS, OP, no_future(ROOTS))
        assert success is True
        assert set(locked) == set(ROOTS)

    def test_a_refusal_releases_the_rest(self, client):
        client.lock_root(OTHER_ROOT, np.uint64(999))
        success, _ = client.lock_roots(ROOTS, OP, no_future(ROOTS), waittime_s=0)
        assert success is False
        assert client.lock_root(ROOT, OTHER_OP) is True

    def test_locks_future_roots_in_place_of_old(self, client):
        success, locked = client.lock_roots([ROOT], OP, {ROOT: node_ids(300)})
        assert success is True
        np.testing.assert_array_equal(locked, [300])
        assert client.lock_root(np.uint64(300), OTHER_OP) is False

    def test_no_roots_lock_at_once(self, client):
        success, locked = client.lock_roots([], OP, {})
        assert success is True
        assert len(locked) == 0

    def test_a_raising_lock_call_fails_and_logs(self, client, monkeypatch, caplog):
        monkeypatch.setattr(client, "lock_root", raise_backend_error)
        success, _ = client.lock_roots(ROOTS, OP, no_future(ROOTS), waittime_s=0)
        assert success is False
        assert "Failed to lock root" in caplog.text


class TestLockRootsIndefinitely:
    def test_locks_every_root(self, client):
        success, locked, failed = client.lock_roots_indefinitely(
            ROOTS, OP, no_future(ROOTS)
        )
        assert success is True
        assert set(locked) == set(ROOTS)
        assert failed == []

    def test_a_refusal_releases_the_rest_and_names_it(self, client):
        client.lock_root_indefinitely(OTHER_ROOT, np.uint64(999))
        success, _, failed = client.lock_roots_indefinitely(ROOTS, OP, no_future(ROOTS))
        assert success is False
        assert failed == [OTHER_ROOT]
        assert client.lock_root_indefinitely(ROOT, OTHER_OP) is True

    def test_with_leased_one_another_took_refuses_them_all(self, client):
        for root, holder in ((ROOT, OP), (OTHER_ROOT, OTHER_OP)):
            write_node(client, root, {CHILD: node_ids(10)})
            client.lock_root(root, holder)
        success, _, failed = client.lock_roots_indefinitely(
            ROOTS, OP, no_future(ROOTS), leased=True
        )
        assert success is False and failed == [OTHER_ROOT]
        assert client.lock_root_indefinitely(ROOT, OTHER_OP) is True


class TestRenewLocks:
    def test_renews_every_held_root(self, client):
        for root in ROOTS:
            client.lock_root(root, OP)
        assert client.renew_locks(ROOTS, OP) is True

    def test_a_root_held_by_another_op_fails_it(self, client):
        client.lock_root(ROOT, OP)
        client.lock_root(OTHER_ROOT, OTHER_OP)
        assert client.renew_locks(ROOTS, OP) is False

    def test_a_raising_renew_call_fails_and_logs(self, client, monkeypatch, caplog):
        monkeypatch.setattr(client, "renew_lock", raise_backend_error)
        assert client.renew_locks(ROOTS, OP) is False
        assert "Exception during renew_lock" in caplog.text


class TestLockTimestamp:
    def test_is_when_the_lock_was_taken(self, client):
        before = datetime.now(timezone.utc) - timedelta(milliseconds=1)
        client.lock_root(ROOT, OP)
        after = datetime.now(timezone.utc)
        assert before <= client.get_lock_timestamp(ROOT, OP) <= after

    def test_is_the_server_s_clock_whatever_the_worker_s_reads(
        self, client, monkeypatch
    ):
        before = datetime.now(timezone.utc) - timedelta(seconds=1)
        with monkeypatch.context() as worker_clock:
            # Both clocks a lock writer could stamp from: the client's, and the one
            # the Bigtable library reads for a cell given no time.
            for name, module in list(sys.modules.items()):
                if name.startswith("kvdbclient") and hasattr(
                    module, "get_valid_timestamp"
                ):
                    worker_clock.setattr(module, "get_valid_timestamp", year_2000)
            worker_clock.setattr(
                time, "time_ns", lambda: int(year_2000().timestamp() * 1e9)
            )
            client.lock_root(ROOT, OP)
        assert before <= client.get_lock_timestamp(ROOT, OP)

    def test_is_a_whole_millisecond(self, client):
        client.lock_root(ROOT, OP)
        assert client.get_lock_timestamp(ROOT, OP).microsecond % 1000 == 0

    def test_an_unheld_root_has_none(self, client):
        assert client.get_lock_timestamp(ROOT, OP) is None

    def test_another_op_s_lock_gives_none(self, client):
        client.lock_root(ROOT, OP)
        assert client.get_lock_timestamp(ROOT, OTHER_OP) is None


class TestConsolidatedLockTimestamp:
    def test_is_the_earliest_lock(self, client):
        client.lock_root(ROOT, OP)
        client.lock_root(OTHER_ROOT, OTHER_OP)
        earliest = min(
            client.get_lock_timestamp(ROOT, OP),
            client.get_lock_timestamp(OTHER_ROOT, OTHER_OP),
        )
        assert client.get_consolidated_lock_timestamp(ROOTS, [OP, OTHER_OP]) == earliest

    def test_no_roots_give_none(self, client):
        assert client.get_consolidated_lock_timestamp([], []) is None

    def test_a_root_held_by_another_op_gives_none(self, client):
        client.lock_root(ROOT, OP)
        assert client.get_consolidated_lock_timestamp([ROOT], [OTHER_OP]) is None

    def test_a_raising_lookup_gives_none_and_logs(self, client, monkeypatch, caplog):
        monkeypatch.setattr(client, "get_lock_timestamp", raise_backend_error)
        assert client.get_consolidated_lock_timestamp([ROOT], [OP]) is None
        assert "backend down" in caplog.text


class TestLockExpiry:
    @pytest.mark.parametrize(
        "lock, renew, key",
        [
            ("lock_root", "renew_lock", ROOT),
            ("lock_by_row_key", "renew_lock_by_row_key", ROW),
        ],
    )
    def test_a_retaken_lock_refuses_its_old_holder_s_renew(
        self, client_short_expiry, lock, renew, key
    ):
        getattr(client_short_expiry, lock)(key, OP)
        time.sleep(1.5)
        getattr(client_short_expiry, lock)(key, OTHER_OP)
        assert getattr(client_short_expiry, renew)(key, OP) is False

    def test_an_expired_lock_frees_the_root(self, client_short_expiry):
        client_short_expiry.lock_root(ROOT, OP)
        time.sleep(1.5)
        assert client_short_expiry.lock_root(ROOT, OTHER_OP) is True

    def test_an_unexpired_lock_holds(self, client_short_expiry):
        client_short_expiry.lock_root(ROOT, OP)
        assert client_short_expiry.lock_root(ROOT, OTHER_OP) is False
