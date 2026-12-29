# Rows out of Bigtable's answers

[What is this for](#what-is-this-for) · [Which words mean what](#which-words-mean-what) · [What happens to an answer](#what-happens-to-an-answer) · [Which rows are there](#which-rows-are-there) · [What if something goes wrong](#what-if-something-goes-wrong) · [What else was weighed](#what-else-was-weighed) · [What always holds](#what-always-holds) · [How is it turned off or built](#how-is-it-turned-off-or-built)

### What is this for
- Bigtable answers a read with a stream of messages. They have to be taken apart into rows, columns and cells, and the bytes of each value turned into numbers.
- In Python that took 87 % of a read's time, more than Bigtable and the network together. And Python does it for one thread at a time, so reads sent side by side still waited for each other.
- Here a part in C takes the messages apart while other threads go on. It keeps the rows to itself, and makes a cell only when somebody asks for it, as most cells of a row are never asked for.

| rows read at once from a table in use | before | with it |
|---|---|---|
| 50 | 21 to 29 ms | 14 ms |
| 500 | 76 to 90 ms | 28 ms |
| 5,000 | 243 to 260 ms | 91 to 101 ms |

### Which words mean what
| word | meaning |
|---|---|
| row | everything a table holds of one part of a graph, under its ID |
| column | one kind of thing known of a row, such as a part's children |
| cell | the value of one row and column written at one time; older ones stay |
| newest cell | the last one written before the time a reader asks about |

### What happens to an answer
1. Each message is taken apart as it comes. A row that is cut off at its end goes on with the next one.
2. The finished rows stay in C. A reader gets a handle to each.
3. The reader asks a row for some columns and a time, and gets those cells, made for it alone. It can ask the same row again for other columns or another time, and nothing is read twice.
4. What an edit asks most is the newest cell of a few columns of many rows. It gets all of them in one call, as arrays: which row, which column, how long, and the values end to end. No cell is made at all.

### Which rows are there
| a row | is | and answers |
|---|---|---|
| of Bigtable, read with the part in C | kept in C | in C |
| of Bigtable, read without it | kept in Python | the same, more slowly |
| of HBase | kept in Python | the same |
| that a run has kept and written to since | put together from both | the same |

- All of them can be handed over in one list.

### What if something goes wrong
| what | what comes of it |
|---|---|
| a message breaks the rules of Bigtable's format | it is refused as Google's library refuses it, with none of its rows |
| an answer ends too soon | the read goes on after the last whole row, by the rules of Google's library |
| Google's library has changed in a way this does not know | this part turns itself off, the log says so once, and that library reads |
| the part in C is missing | that library reads: the same rows, more slowly |

### What else was weighed
| option | why not |
|---|---|
| Google's own parser, in Python | the times in the first table |
| the same work in Python, better written | faster, but still for one thread at a time |
| a parser with rules of its own | every reader would have to know where it differs |

- The price is some 2,000 lines of C, which have to follow what Google's library takes and refuses.

### What always holds
| what | why |
|---|---|
| it takes, refuses and gives what Google's library does | a graph must not read otherwise on a machine that lacks it |
| no two readers share a cell | one of them could change its value under the other |
| a row that was read only in part says so when a cell it lacks is asked for | an old value would pass for the newest |

### How is it turned off or built?
- Nothing turns it on or off: it is used wherever it was built and fits Google's library.
- `python -c "import kvdbclient.bigtable.rowdecode._rowdecode"` fails where it is missing. The ready-made package holds it; from source, `pip` builds it where there is a C compiler.
