# Tests

- Every client test runs on every registered backend: use `client` or a `client_*` fixture from `conftest.py`.
- A file holds one behaviour: table, reads, writes, locks, ids, oplog, stress; never one per backend or per coverage target.
- A module with behaviour of its own has its file: overlap, read_cache, read_scope, rowdecode, registry, extensions, serializers.
- Behaviour only one backend has goes in `test_bigtable.py` or `test_hbase.py`; what a Bigtable read asks its server, and how it meets a failure, in `test_requests.py`.
- What the emulator cannot be made to answer is served by `local_bigtable.py`, whose answers a test writes message by message.
- A Bigtable read is tested both ways it can go, through the compiled decoder and through the library alone, by the `way` fixture.
- A test of the compiled decoder itself takes the `decoder` fixture, which skips where it is not built and fails there under `KVDBCLIENT_REQUIRE_NATIVE=1`.
- What an import does where the decoder, `greenlet` or a library's helper is missing runs in a process of its own, by `run_apart`, whose lines coverage counts.
- One behaviour, one test: parametrize variants, never copy them.
- Setup lives once, in `helpers.py` or `conftest.py`.
- Assert exact values: whole key sets and counts, never `>=`, never a loop that passes on an empty result.
- A test that cannot fail when its behaviour breaks is deleted.
- Names state the behaviour; comments state invariants, never what the code does.
- Every line a change adds under `kvdbclient/` is reached by a test, as Codecov's patch check counts it.
