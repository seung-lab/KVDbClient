[![codecov](https://codecov.io/gh/seung-lab/KVDbClient/graph/badge.svg)](https://app.codecov.io/gh/seung-lab/KVDbClient)

A Python client library providing a unified interface for key-value database backends. Currently supports Google Cloud BigTable and Apache HBase.

Built for:

- Node read/write operations with automatic serialization
- Concurrency control via row-level locking
- Atomic unique ID generation
- Operation logging and auditing
- Configurable column families with per-attribute serializers (NumPy arrays, JSON, Pickle, strings)
- Reads that overlap their waits for storage, and a read cache for one run, both opt-in

## Installation

Needs Python 3.13 or later.

```bash
pip install kvdbclient
```

| extra | installs | used by |
|---|---|---|
| `kvdbclient[overlap]` | `greenlet` | [overlapping reads](#overlapping-reads) |
| `kvdbclient[extensions]` | `tensorstore` | the [root extension](#root-extension), where PyChunkedGraph is not installed |

BigTable rows are decoded by a C extension. PyPI has a wheel with it for Python 3.14 on x86-64
Linux; for anything else `pip` compiles it, which needs a C compiler. Without one the package still
installs, and BigTable reads go through Google's library alone: the same rows, more slowly.
`python -c "import kvdbclient._rowdecode"` fails where the extension is missing.

For development:

```bash
git clone https://github.com/seung-lab/KVDbClient.git
cd KVDbClient
pip install -r requirements-dev.txt
pip install -e .  # compiles kvdbclient/_rowdecode.c: run it again after changing that file
```

## Usage

```python
import numpy as np

from kvdbclient import BigTableConfig, get_client_class
from kvdbclient.attributes import Hierarchy
from kvdbclient.serializers import serialize_uint64

config = BigTableConfig(PROJECT="my-project", INSTANCE="my-instance", ADMIN=True, READ_ONLY=False)
client = get_client_class("bigtable")("my_table", config)
client.create_table(meta={}, version="1")  # once, for a new table

node, children = np.uint64(7), np.array([1, 2], dtype=np.uint64)
client.write([client.mutate_row(serialize_uint64(node), {Hierarchy.Child: children})])

newest = client.read_nodes(node_ids=[node], properties=Hierarchy.Child)[node][0]
newest.value      # array([1, 2], dtype=uint64)
newest.timestamp  # when it was written
```

The backend is selected by passing a name to `get_client_class()` (its config class via `get_config_class()`); `available_backends()` lists the registered names. Alternatively, `get_default_client_info()` reads configuration from environment variables automatically.

A cell is one row, column and time, so of two plain writes of it the later one stays. Where writers
that hold no lock in common can write a cell at one time, each hands `write` its rows of the array as
a `SharedCell` in place of a `mutate_row`, and all of them stay.

### Overlapping reads

`kvdbclient.overlap` runs functions that read through a client beside each other, all on the calling
thread. Each gives way once `read_nodes`, or a read built on it, has sent its requests, and goes on
when its turn comes again, so their waits for storage overlap:

```python
from kvdbclient import overlap

children, parents = overlap.together(
    lambda: client.read_nodes(node_ids=[node], properties=Hierarchy.Child),
    lambda: client.read_nodes(node_ids=[node], properties=Hierarchy.Parent),
)

with overlap.beside(lambda: client.read_nodes(node_ids=[node], properties=Hierarchy.Child)) as begun:
    parents = client.read_nodes(node_ids=[node], properties=Hierarchy.Parent)  # both are out at once
    children = begun.result()
```

No two compute at once, so they need no lock, but none may read what another writes. Without the
`overlap` extra, on HBase, or without the C extension, they run one after another and give the same
answers.

### Read cache

A client keeps nothing it reads. A `CachedClient` stands in for one through a run that reads the same
rows again and again, such as one edit under its locks: a read by id that names its columns reads the
whole row, and later ones are answered from it until the stand-in writes the row. Any other read is
the client's own.

```python
from kvdbclient.read_scope import CachedClient

cached = CachedClient(client)
cached.read_nodes(node_ids=[node], properties=Hierarchy.Child)   # reads the whole row
cached.read_nodes(node_ids=[node], properties=Hierarchy.Parent)  # answered from that read
cached.close()  # `client` stays open
```

It serves the thread that made it, and what it answers from is as old as the row's first read,
whatever others wrote since: make one for each run.

### Locks

`lock_root` and `lock_by_row_key` lock a row for one operation id, for `lock_expiry`: 3 minutes,
unless the client is made with another. `renew_lock` and `renew_lock_by_row_key` start that time
anew, and the `_indefinitely` forms last until they are unlocked. The storage server's clock stamps
a lock; whether it has expired is judged by the clock of the process that asks for it.

`lock_root_indefinitely(..., leased=True)` locks a root only for the operation whose `lock_root` lock
is the root's newest, so whoever lost the root meanwhile, even for a moment, is refused.

### Root extension

`client.root_ext` answers root queries (`get_root(s)`, `get_parent(s)`, `is_latest_roots`) straight
from a graph's table. It is read-only, for admin access that skips the latency of PyChunkedGraph's
Flask frontend, and it mirrors PyChunkedGraph's rules. PyChunkedGraph itself must never call it.

## Backends

**Google BigTable** — Uses the `google-cloud-bigtable` SDK. Configure with `BigTableConfig` or set `BIGTABLE_PROJECT` and `BIGTABLE_INSTANCE` environment variables. A read of many ids goes out as several requests at once.

**Apache HBase** — Communicates via the HBase REST API using HTTP. Configure with `HBaseConfig` or set the `HBASE_REST_URL` environment variable.

Set `PCG_BACKEND_TYPE` to `bigtable` or `hbase` to control which backend `get_default_client_info()` uses.

`MAX_ROW_KEY_COUNT`, a field of both configs, is the most ids one request asks for: 500 on BigTable and 1000 on HBase, unless set.

### Adding a backend

A backend is a concrete `SimpleClient` subclass that sets `backend_name`, `config_class`, and
`default_client_info()`; defining the class self-registers it, and a concrete client missing any of
these fails at import. Its test double lives in the sibling `kvdbclient_testing` package: a
`BackendHarness` subclass exposed as `harness` at `kvdbclient_testing/<name>/harness.py`.
`kvdbclient_testing.backends()` discovers it, and a registered backend with no harness is an error.
Downstream test suites then run against every discovered backend with no change on their side.

## Testing

```bash
pytest
```

Every client test runs on each backend: on HBase against an in-process mock, on BigTable against its
emulator, the one at `BIGTABLE_EMULATOR_HOST` or else one the suite starts with `gcloud beta
emulators bigtable`. With neither, the BigTable tests are skipped. The C extension's tests are
skipped where it is not built, and fail there under `KVDBCLIENT_REQUIRE_NATIVE=1`, as in CI. The
`Dockerfile` builds an image that has all of it.

Test doubles (the bigtable emulator bootstrap and the in-process HBase REST mock) live in the
`kvdbclient_testing` package — a sibling of `kvdbclient/` that ships in the same wheel but is never
imported by the runtime library. `kvdbclient_testing.backends()` yields a harness for each available
backend — start a local instance, hand out its client config, tear down — the discovery API that this
suite and downstream suites parametrize over.

## Release

Published to PyPI by a one-click workflow — no manual tag or version edit.

- **Release:** Actions → **CI** → **Run workflow** → choose `part` (`major`/`minor`/`patch`), or
  `gh workflow run test.yml -f part=patch`. It computes the next version from the latest `vX.Y.Z`
  tag, builds it, pushes its tag, and publishes to PyPI (OIDC trusted publishing). A build that
  fails leaves no tag.
- **Preview:** `dry-run=true` prints the next version without tagging or publishing.
- **What it builds:** a wheel with the C extension, for Python 3.14 on x86-64 Linux, and the source
  archive every other platform installs from.

The version is derived from the git tag by `setuptools_scm`; there is no version literal to bump.

## License

MIT
