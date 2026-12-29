# KVDbClient

[![PyPI](https://badge.fury.io/py/kvdbclient.svg)](https://pypi.org/project/kvdbclient/)
[![codecov](https://codecov.io/gh/seung-lab/KVDbClient/graph/badge.svg)](https://app.codecov.io/gh/seung-lab/KVDbClient)

This package keeps a graph in a table. It reads and writes the rows behind [PyChunkedGraph](https://github.com/CAVEconnectome/PyChunkedGraph), in Google Cloud Bigtable or in Apache HBase.

[What is this for](#what-is-this-for) · [Which words mean what](#which-words-mean-what) · [How is it installed](#how-is-it-installed) · [How is it used](#how-is-it-used) · [What else can it do](#what-else-can-it-do) · [What if something goes wrong](#what-if-something-goes-wrong) · [What always holds](#what-always-holds) · [How is a version released](#how-is-a-version-released) · [What to read next](#what-to-read-next)

### What is this for
- A graph is kept as a table: a row for each of its parts, and in it a value for each thing known of that part, such as its children, with the time it was written.
- A store of such rows knows only bytes. This package turns numbers, arrays, JSON and Python objects into bytes and back.
- It adds what many people editing one graph at once need: locks on rows, IDs that no two writers share, and a log of every edit.
- A program written with it runs on either store, so a graph can live in Google's cloud or on machines of your own.

### Which words mean what
| word | meaning |
|---|---|
| backend | the store behind a table: Bigtable or HBase |
| row | everything kept of one part of a graph, under its ID |
| column | one kind of thing known of a row, such as a part's children |
| cell | the value of one row and column written at one time; older cells stay, so a table can be read as it was |
| operation | one edit of a graph, by its number: a lock is held for one, and the log has a row for each |

### How is it installed
It needs Python 3.13 or later.

```bash
pip install kvdbclient
```

| extra | what it is for |
|---|---|
| `kvdbclient[overlap]` | [reading several things at once](#read-several-things-at-once) |
| `kvdbclient[extensions]` | [finding roots without the server](#find-roots-without-the-server), where PyChunkedGraph is not installed |

- Three parts are written in C: one [takes Bigtable's answers apart into rows](https://github.com/seung-lab/KVDbClient/blob/main/kvdbclient/bigtable/rowdecode/README.md), one [holds the connections to it](https://github.com/seung-lab/KVDbClient/blob/main/kvdbclient/lanes/README.md), and one [sorts and matches arrays of IDs](https://github.com/seung-lab/KVDbClient/blob/main/kvdbclient/id_arrays/README.md). Each page says why the part is there and what it gives. They come ready-made for Python 3.14 on x86-64 Linux. Elsewhere `pip` compiles them, which takes a C compiler, and for the connections the headers of nghttp2 and OpenSSL.
- Without them the package still installs and gives the same answers, only more slowly. `python -c "import kvdbclient.bigtable.rowdecode._rowdecode, kvdbclient.lanes._http2, kvdbclient.id_arrays._id_arrays"` fails where one is missing.

### How is it used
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

For HBase it is `"hbase"` and an `HBaseConfig`. A program can also leave both to the environment:

```python
from kvdbclient import get_client_class, get_default_client_info

info = get_default_client_info()
client = get_client_class(info.TYPE)("my_table", info.CONFIG)
```

| variable | meaning |
|---|---|
| `PCG_BACKEND_TYPE` | `bigtable`, unless set, or `hbase` |
| `BIGTABLE_PROJECT`, `BIGTABLE_INSTANCE` | the Google Cloud project and the Bigtable instance |
| `HBASE_REST_URL` | the address of HBase's REST server |
| `KVDB_CONNECTION_PER_THREAD` | `0` has all threads share the connections to Bigtable that Google's library makes, where each has its own otherwise |

- A read of many IDs goes out as several requests. `MAX_ROW_KEY_COUNT`, a field of both configs, is the most IDs one of them asks for: 500 on Bigtable and 1,000 on HBase, unless set.

### What else can it do
#### Read several things at once
Most of a read is waiting for the store. Functions run beside each other wait at the same time, on one thread:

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

- No two of them compute at once, so they need no lock among themselves. None may read what another writes.
- Without the extra, without the part in C, or on HBase, they run one after another and give the same answers.

#### Read a row only once
A run that comes back to the same rows again and again, such as one edit, can keep them:

```python
from kvdbclient.read_scope import CachedClient

cached = CachedClient(client)
cached.read_nodes(node_ids=[node], properties=Hierarchy.Child)   # reads the whole row
cached.read_nodes(node_ids=[node], properties=Hierarchy.Parent)  # answered from that read
cached.close()  # `client` stays open
```

- It answers as of a row's first read, whatever others wrote since, until it writes the row itself. So make one for each run, and use it on the thread that made it.

#### Lock a row
```python
client.lock_root(node, operation_id=5)    # True, or False while another operation holds it
client.renew_lock(node, operation_id=5)   # its time starts anew
client.unlock_root(node, operation_id=5)
```

- A lock lasts 3 minutes, unless the client is made with another time. One can also be taken for good, until it is unlocked, so that nobody meets a half-written row.
- Before it locks for good, an operation can ask that its own lock is still the newest. If it lost the row in between, even for a moment, it is refused.
- Once its work is done, `release_root` lets go of both.

#### Write one cell from several places
- Of two plain writes of one cell the later one stays. Writers that can meet at a cell and hold no lock in common each write a `SharedCell` in its place, and what each of them wrote stays.

#### Write the same to many rows
```python
from kvdbclient.base import RowsAlike

client.write([RowsAlike(node_ids, {Hierarchy.Parent: np.uint64(7)}, time_stamp)])
```

- Each of the nodes gets a row of its own, as if written one by one, for a small part of the computing. Other rows can go with it.

#### Fork a table
- A fork starts as another table was at one moment. It holds only what is written to it since, reads everything older from the table it came from, and never changes that one.
- Forks are for Bigtable alone, for now. PyChunkedGraph makes them.

#### Find roots without the server
- `client.root_ext` tells which object a part belongs to, now or at any time, straight from the table. It only reads, and it is for tools that cannot wait for PyChunkedGraph's server.

### What if something goes wrong
| what | what comes of it |
|---|---|
| a row is locked by another operation | the lock is refused; it can be had once that operation is done or its lock has run out |
| a program dies while it holds a lock | the lock runs out by itself; one taken for good stays until someone unlocks it |
| a read of Bigtable fails on the way | it is sent again, by the rules of Google's library |
| a part in C is missing, or does not fit the installed library of Google | that library does its work: the same answers, more slowly |
| the machine reaches the internet through a proxy | calls go over the connections of Google's library, which know of proxies |

### What always holds
| what | why |
|---|---|
| every backend keeps one contract | a program does not have to know which store it runs on |
| an ID is given out once, however many ask at a time | two parts of a graph under one ID could not be told apart |
| an operation's ID tells it from every other, and nothing of its order or its time | how IDs are handed out can change, and an edit that waited is made after others asked later |
| a client keeps nothing it reads, unless a run asks for it | another user of the client would be given rows that have changed since |
| a lock carries the time of the storage server | machines whose clocks differ agree on when it was taken; whether it has run out is still told by the clock of the one that asks |

### How is a version released
A version goes to PyPI by one click: Actions → **CI** → **Run workflow** → which part of the version goes up. Or:

```bash
gh workflow run test.yml -f part=patch                   # major, minor or patch
gh workflow run test.yml -f part=patch -f dry-run=true   # only says what the version would be
```

- The version is told by the newest tag of this repository, and no file has to be changed. The workflow builds the package, tags it and publishes it. A build that fails leaves no tag.
- It builds the package with its parts in C for Python 3.14 on x86-64 Linux, and the source every other platform installs from.

### What to read next
- [PyChunkedGraph](https://github.com/CAVEconnectome/PyChunkedGraph), which this package is made for.
- [How rows are read from Bigtable](https://github.com/seung-lab/KVDbClient/blob/main/kvdbclient/bigtable/README.md), and what was measured to find out how.
- [CLAUDE.md](https://github.com/seung-lab/KVDbClient/blob/main/CLAUDE.md), for changing this package: where each part is, how a backend is added, and how the tests are run.

The license is MIT.
