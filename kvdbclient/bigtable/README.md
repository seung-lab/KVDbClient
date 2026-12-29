# Bigtable

[What is this for](#what-is-this-for) · [Which words mean what](#which-words-mean-what) · [What happens to a read](#what-happens-to-a-read) · [Why requests of thirty rows](#why-requests-of-thirty-rows) · [What is known of reading scattered rows](#what-is-known-of-reading-scattered-rows) · [What happens to a write](#what-happens-to-a-write) · [What a written row costs](#what-a-written-row-costs) · [What else was weighed](#what-else-was-weighed) · [What always holds](#what-always-holds) · [What can be set](#what-can-be-set) · [What to read next](#what-to-read-next)

### What is this for
- This is the part of the package that talks to Google Cloud Bigtable.
- An edit of a graph needs hundreds of rows, sometimes ten thousand, and they lie all over a table of billions. Bigtable is at its best with rows that lie side by side: one looked up by itself costs it some fifty times as much.
- So how such rows are asked for decides how long an edit waits. This page says how this package asks for them, how it writes, and what was read and measured to find that out.

### Which words mean what
| word | meaning |
|---|---|
| node | one of the machines that serve the tables of a cluster |
| scattered rows | rows asked for one by one, each by its ID, with others lying between them |
| range | every row from one ID to another |
| request | one question to Bigtable, which can name many rows |
| at once | sent without waiting for the answers to those before |

### What happens to a read
1. The rows asked for are put in order, each once.
2. They are cut into requests of 30 rows or more, and up to 8 of them are out at once.
3. Each answer is [taken apart as it comes in](rowdecode/README.md), over [connections of the package's own](../lanes/README.md).
4. Reads that need nothing of each other are sent beside each other, so that their waits overlap.

### Why requests of thirty rows
A read that is alone ends sooner when it is cut finer. Rows that edits of a real graph asked for, each read for the first time; nine reads in ten ended within so many milliseconds:

| rows | 30 a request, 8 at once | 10 a request, 16 at once | 5 a request, 64 at once |
|---|---|---|---|
| 10 | 18 | 18 | 14 |
| 30 | 37 | 19 | 19 |
| 100 | 31 | 27 | 44 |
| 300 | 44 | 42 | 111 |
| 1,000 | 95 | 74 | 122 |
| 3,000 | 212 | 137 | 135 |

An edit has several reads out at the same time, and there the finer cut does not pay:

| edits made with 10 rows a request | against 30 rows, 8 at once |
|---|---|
| the longest merges, on a copy of a graph | 43 ms more with 8 at once, and 142 ms more with 16 |
| recent merges and splits, on the graph itself | no difference that stands out, or a twentieth less with 32 at once over four connections, for as much more of the processor |

### What is known of reading scattered rows
| what | from where |
|---|---|
| Bigtable reads the rows of one request one after another, so a request of 30 rows takes about twice as long as one of 10 | Google's page on [reads](https://docs.cloud.google.com/bigtable/docs/reads); measured |
| several small requests at once end sooner than one large one, up to about 30 at once; more of them slow each other down | the same page; [Feast](https://github.com/feast-dev/feast/pull/7193), which came to 5 rows a request and 50 at once; the first table above |
| a node gives 2.3 million rows a second by range, and 45,000 scattered ones | measured |
| a request costs a node next to nothing beside its rows, and the machine that asks 0.3 ms | measured |
| asking for fewer columns of a row spares a node a tenth of its work at most | measured |
| a node should be busy no more than 60 % where answers have to come soon, and after nodes are added it can take 20 minutes until reads get faster | Google's page on [performance](https://docs.cloud.google.com/bigtable/docs/performance) |

### What happens to a write
1. Rows go out in requests of 1,000, up to 8 of them at once.
2. Rows that are to hold the same go out as one message. A merge gives thousands of supervoxels one parent: the bytes of one such row are repeated around the ID of each.
3. Bigtable tells of each row whether it landed. A row it does not tell that of is written once more by Google's library, which knows what can be tried again. Each value carries its time, so a row written twice is still one.

### What a written row costs
Bigtable has 6,000 rows of a merge in 18 ms. What takes long is on the side of the machine that writes: putting the messages together, and going through the answers row by row. Millionths of a second for each row, measured:

| | a row that holds the same as others | any other row |
|---|---|---|
| by Google's library alone | 25 | 39 |
| its answers read without a wrapper around each part | 11 | 25 |
| the same repeated around each ID | 0.7 | |
| a part in C that puts the message together and reads the answers | 2.3 | 14 |

- An edit writes some 300 rows, half of them alike. A part in C would save it 2 more milliseconds of 190, so there is none.

### What else was weighed
| option | why not |
|---|---|
| one request for all rows of a read | the slowest there is, as they are read one after another |
| a request for each row | the machine that asks spends 0.3 ms on each, and past 30 at once they slow each other down |
| reading the ranges the rows lie in | rows of one edit lie far apart: it would cost a node 70 times as much |
| joining the requests of several reads | the joined answer comes with its slowest row; a merge took 23 ms longer |
| rows kept in Bigtable's memory | such reads are answered to programs in Java and Go only |

### What always holds
| what | why |
|---|---|
| a read gives what Google's library would give, in the same order | how it is cut must change nothing but the time it takes |
| a write leaves the rows it would leave one by one, and fails with the same words | how it is sent is nobody's concern but this package's |
| one request asks for 500 rows at most, unless a program sets another number | its rows are read one after another, so the largest would hold up the whole read |
| which failures are tried again is for Google's library to say | it knows which of them can be |

### What can be set
- The most rows one request asks for: `MAX_ROW_KEY_COUNT` of `BigTableConfig`. How finely a read is cut and how many requests are out at once is the same for every program.
- Block sizes, filters and what stays in memory are Bigtable's own to decide; [on HBase](https://docs.cloud.google.com/bigtable/docs/hbase-differences) they are the table's to set.
- What a deployment can do: run in the zone of the cluster, and keep enough nodes for the busiest hour.

### What to read next
- [How answers are taken apart](rowdecode/README.md) and [the connections they come over](../lanes/README.md).
- [Reading several things at once](https://github.com/seung-lab/KVDbClient#read-several-things-at-once), from a program's side.
