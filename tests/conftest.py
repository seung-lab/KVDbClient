# pylint: disable=missing-docstring, protected-access, redefined-outer-name
import os
from datetime import timedelta
from typing import NamedTuple

import pytest

from kvdbclient import get_client_class
from kvdbclient import get_config_class
from kvdbclient import lanes
from kvdbclient.bigtable import client as bigtable_client
from kvdbclient.fork.marker import Hop
from kvdbclient_testing import backends

from helpers import NODE
from helpers import OTHER
from helpers import SMALL_BATCH
from helpers import T1
from helpers import T2
from helpers import TEST_META
from helpers import TEST_VERSION
from helpers import TF1
from helpers import TF2
from helpers import create_fork
from helpers import fork_marker
from helpers import new_table_id
from helpers import write_parent

_HARNESSES = {harness.name: harness for harness in backends()}
#: CI's setting, under which a test of an unbuilt decoder fails instead of skipping.
_REQUIRE_NATIVE = os.environ.get("KVDBCLIENT_REQUIRE_NATIVE") == "1"
#: The compiled decoder as this process imported it, None where it is not built.
_DECODER = bigtable_client._rows


class Backend(NamedTuple):
    name: str
    config: object

    def client(
        self,
        create_table=True,
        max_row_key_count=None,
        table_id=None,
        client_class=None,
        **options,
    ):
        config = self.config
        if max_row_key_count is not None:
            config = config._replace(MAX_ROW_KEY_COUNT=max_row_key_count)
        client = (client_class or get_client_class(self.name))(
            table_id=table_id or new_table_id(), config=config, **options
        )
        if create_table:
            client.create_table(meta=TEST_META, version=TEST_VERSION)
        return client


@pytest.fixture(scope="session", params=sorted(_HARNESSES))
def backend(request):
    harness = _HARNESSES[request.param]
    if not harness.available():
        pytest.skip(f"no local {request.param} instance can start here")
    with harness.server() as handle:
        info = harness.backend_client(handle)
        yield Backend(request.param, get_config_class(request.param)(**info["CONFIG"]))


@pytest.fixture
def client(backend):
    return backend.client()


@pytest.fixture
def client_no_table(backend):
    return backend.client(create_table=False)


@pytest.fixture
def client_short_expiry(backend):
    return backend.client(lock_expiry=timedelta(seconds=1))


@pytest.fixture
def client_small_batch(backend):
    return backend.client(max_row_key_count=SMALL_BATCH)


@pytest.fixture
def one_table(backend):
    """Makes clients of one fresh table: the first creates it, later ones share it."""
    table_id, made = new_table_id(), []

    def client(**options):
        made.append(backend.client(create_table=not made, table_id=table_id, **options))
        return made[-1]

    return client


@pytest.fixture
def laned():
    """Calls go over lanes. The test skips where they are not built, and fails there under
    `KVDBCLIENT_REQUIRE_NATIVE=1`."""
    if not lanes.usable():
        if _REQUIRE_NATIVE:
            pytest.fail("lanes are not built; KVDBCLIENT_REQUIRE_NATIVE=1")
        pytest.skip("lanes are not built")


@pytest.fixture
def decoder(monkeypatch):
    """The compiled decoder, on for the test and put back after it, though a read of the
    test's turn it off. The test skips where it is not built, and fails there under
    `KVDBCLIENT_REQUIRE_NATIVE=1`."""
    if _DECODER is None:
        if _REQUIRE_NATIVE:
            pytest.fail(
                "the compiled decoder is not built; KVDBCLIENT_REQUIRE_NATIVE=1"
            )
        pytest.skip("the compiled decoder is not built")
    monkeypatch.setattr(bigtable_client, "_rows", _DECODER)
    return _DECODER


@pytest.fixture(params=["decoder", "library"])
def way(request, monkeypatch) -> str:
    """The way Bigtable reads take: through the compiled decoder, or, with it off,
    through the library alone."""
    if request.param == "library":
        monkeypatch.setattr(bigtable_client, "_rows", None)
    else:
        request.getfixturevalue("decoder")
    return request.param


@pytest.fixture
def source(backend):
    """A plain table holding `NODE` at `T1` and `T2`, and `OTHER` at `T2` only."""
    client = backend.client()
    write_parent(client, NODE, 1, T1)
    write_parent(client, NODE, 2, T2)
    write_parent(client, OTHER, 3, T2)
    return client


@pytest.fixture
def fork(backend, source):
    """A fork of `source` at `TF1`, between its two writes of `NODE`."""
    return create_fork(backend, fork_marker(Hop(source._table_id, TF1)))


@pytest.fixture
def second(backend, fork, source):
    """A fork of `fork` at `TF2`, its chain running through `fork` to `source`."""
    hops = (Hop(fork._table_id, TF2), Hop(source._table_id, TF1))
    return create_fork(backend, fork_marker(*hops))
