# KVDbClient: the details

[How to use this file](#how-to-use-this-file) · [How is it set up](#how-is-it-set-up) · [What lives here](#what-lives-here) · [What keeps each rule](#what-keeps-each-rule) · [How is a backend added](#how-is-a-backend-added) · [How are the tests run](#how-are-the-tests-run)

### How to use this file
- `README.md` tells people what the package does and how it is used; this file holds where each part is, what keeps each rule, and how a change is tested. A change to a rule is made in both.
- Each part in C has a directory of its own, with the Python that goes with it and a `README.md` that says why it is there, what it gives and what else was weighed. A change that moves one of its numbers or its rules is made there too.

### How is it set up
```bash
git clone https://github.com/seung-lab/KVDbClient.git
cd KVDbClient
pip install -r requirements-dev.txt
pip install -e .  # compiles the three files in C: run it again after changing one
```

- `kvdbclient/lanes/_http2.c` is compiled where the headers of nghttp2, 1.33 or later, and OpenSSL, 1.1.1 or later, are found: `apt-get install libnghttp2-dev libssl-dev`.

- The version is derived from the newest git tag by `setuptools_scm`; no file holds it.

### What lives here
| module | holds |
|---|---|
| `kvdbclient/base.py` | the contract every backend carries out: `SimpleClient` for tables, rows and locks, `ClientWithIDGen` for IDs, `OperationLogger` for the log; `SharedCell`, `RowsAlike`, and the reads of rows |
| `kvdbclient/attributes.py` | every column, its family and its serializer; `from_key` finds one by both |
| `kvdbclient/serializers.py` | the bytes of each kind of value, and of row keys |
| `kvdbclient/registry.py` | the backends by name; a client class registers itself as it is defined |
| `kvdbclient/bigtable/` | the Bigtable client; `rows.py` sends reads and has `rowdecode/`, with `_rowdecode.c`, parse the replies and keep their rows, `channel.py` has Google's library ask over the lanes, `utils.py` builds its filters, `fork.py` joins it with fork reads |
| `kvdbclient/hbase/` | the HBase client, over HBase's REST server |
| `kvdbclient/fork/` | forks for any backend: the marker that names a fork's sources, the reads through them, the refusals, and where a fork's IDs start; `safe_time.py`, the newest time below which no edit still writes, which a fork may start from |
| `kvdbclient/overlap.py` | functions run beside each other on one thread |
| `kvdbclient/rows.py` | rows as every backend's reads give them, `Cell`, `WholeRow` and `NewestCells`, and `newest_cells`, which cuts many rows at once |
| `kvdbclient/lanes/`, with `_http2.c` | each thread's own connections, over which the thread that waits for an answer takes it in itself; `lanes.get` asks a host for files over them |
| `kvdbclient/id_arrays/`, with `_id_arrays.c` | all that sorts, matches, joins and looks up arrays of IDs, for PyChunkedGraph too: numpy's answers, by whichever is the fastest for so many |
| `kvdbclient/read_scope.py`, `read_cache.py` | `CachedClient`, the stand-in that keeps the rows one run reads, and the rows it keeps |
| `kvdbclient/extensions.py` | `RootExtension`, behind `client.root_ext` |
| `kvdbclient_testing/` | a local instance of each backend for tests, this package's and others'; in the same wheel, and never imported by `kvdbclient/` |

### What keeps each rule
| rule | kept by |
|---|---|
| every backend keeps one contract | the abstract methods of `base.py`, and the tests, each of which runs on every backend |
| a value is written and read by its column's serializer | `attributes.py`: a column carries it, and no backend picks one |
| an ID is given out once | the counter's row is counted up by the store in one step, `_get_ids_range` of each backend |
| no row is asked by every edit of a table that asks for it | whoever opens the table sets `sharded_operation_ids` on its client: `create_operation_id` in `base.py` then counts over 256 rows, one drawn for each, as the IDs of new roots are; one row counts any other table's |
| two rows that count operations never give out one ID | each has a range of its own, opened by its number, `OperationRow` in `base.py` |
| no reader takes operation IDs for an order or a time | only `fork/safe_time.py`, which rests on this: of one row, a lower ID was given out earlier |
| a client keeps nothing it reads | `CachedClient` is an object around a client, never a setting of it |
| a lock carries the storage server's time | `_set_lock_mutation` on Bigtable; on HBase the server stamps the cell by itself |
| a lock taken for good is refused to one who lost the row | `lock_root_indefinitely` with `leased=True`, which only passes while the root's newest lock is the operation's own |
| functions run beside each other never compute at once | `overlap.py`: one gives way only where it has sent a call, a write or a lock's as much as a read's, or waits for work of others |
| none of them reads what another writes | whoever begins one beside another; nothing here can tell |
| no part in C is needed | `bigtable/rows.py` raises `ImportError` where the decoder is not built or does not fit Google's library, and the client then reads through that library; `lanes.usable` tells where calls go over that library's connections instead; `id_arrays` leaves arrays to numpy |
| an array of IDs is sorted, matched and joined as numpy does it | `tests/test_id_arrays.py`, which asks both, at each size where another way is taken |
| no caller picks between numpy and another for an array of IDs | `id_arrays` alone knows which is the faster for how many; its callers, here and in PyChunkedGraph, import its functions and not numpy's |
| a call over a lane gives, and fails with, what one of gRPC's would | `bigtable/channel.py`; `tests/test_channel.py` asks one misbehaving host both ways |
| no call is sent twice but one its host says it has not taken | `not_taken` in `_http2.c`; which failures are tried again stays Google's library's to say |
| two threads never use one lane at once, and a child of `fork` never uses its parent's | `enter` in `_http2.c`, by the lane's lock and the process it belongs to; `lanes` makes a child lanes of its own by the same, as a server such as uWSGI runs none of Python's hooks in its workers |
| a fork never writes a table it was made from | the source's client passes read calls alone, `_ReadOnly` in `fork/client.py` |
| `client.root_ext` mirrors PyChunkedGraph's rules, which PyChunkedGraph owns | it only reads, and PyChunkedGraph never calls it |

### How is a backend added
1. Define a concrete subclass of `SimpleClient` with `backend_name`, `config_class` and `default_client_info`. Defining the class registers it, and one that lacks any of them fails at import.
2. Give it a test double: a subclass of `BackendHarness`, as `harness` in `kvdbclient_testing/<name>/harness.py`. `kvdbclient_testing.backends` finds it there, and a registered backend with none is an error.
3. The tests of this package and of every package that asks `kvdbclient_testing.backends` then run on it with no change of theirs.

### How are the tests run
```bash
pytest -n auto --dist worksteal
```

- Without `-n auto` they run one after another, three times as long on four processors.
- Every test of a client runs on each backend: on HBase against a stand-in in the same process, on Bigtable against its emulator, the one at `BIGTABLE_EMULATOR_HOST` or else one started with `gcloud beta emulators bigtable`, by each process of a run for itself. With neither, the Bigtable tests are skipped.
- The tests of the parts in C are skipped where they are not built. `KVDBCLIENT_REQUIRE_NATIVE=1` makes them fail there instead, as in CI.
- `tests/http2_host.py` is a host that misbehaves as a test tells it to: every test of the connections asks one, never the network.
- With `KVDB_CONNECTION_PER_THREAD=0` the same tests run over Google's own connections.
- CI runs them on Python 3.13 with the oldest Google library `pyproject.toml` allows, and on 3.14 with the newest.
- The `Dockerfile` builds an image that has all of it.
- `tests/test_stress.py` writes `STRESS_ROW_COUNT` rows and takes `STRESS_LOCK_COUNT` locks, 2,500 and 100 unless set: more than one request or one batch of locks holds.
