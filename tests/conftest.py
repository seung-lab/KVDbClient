# pylint: disable=missing-docstring, protected-access, redefined-outer-name
import os
import uuid
from datetime import timedelta
from typing import NamedTuple

import pytest

from kvdbclient import get_client_class
from kvdbclient import get_config_class
from kvdbclient.bigtable import client as bigtable_client
from kvdbclient_testing import backends

from helpers import SMALL_BATCH
from helpers import TEST_META
from helpers import TEST_VERSION

_HARNESSES = {harness.name: harness for harness in backends()}
#: CI's setting, under which a test of an unbuilt decoder fails instead of skipping.
_REQUIRE_NATIVE = os.environ.get("KVDBCLIENT_REQUIRE_NATIVE") == "1"
#: The compiled decoder as this process imported it, None where it is not built.
_DECODER = bigtable_client._rows


def _table_id() -> str:
    return f"test_{uuid.uuid4().hex[:12]}"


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
            table_id=table_id or _table_id(), config=config, **options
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
    table_id, made = _table_id(), []

    def client(**options):
        made.append(backend.client(create_table=not made, table_id=table_id, **options))
        return made[-1]

    return client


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
