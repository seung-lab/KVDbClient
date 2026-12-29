# Arrays of IDs

[What is this for](#what-is-this-for) · [Which words mean what](#which-words-mean-what) · [What does each function tell](#what-does-each-function-tell) · [Who does the work](#who-does-the-work) · [What else was weighed](#what-else-was-weighed) · [What if the part in C is missing](#what-if-the-part-in-c-is-missing) · [What always holds](#what-always-holds) · [How is it used](#how-is-it-used)

### What is this for
- Much of what an edit of a graph computes is done to arrays of IDs: which ones are in a list, which are in two, which are left when some are taken away.
- One edit of a large graph makes about 1,000 such calls. Seven in ten are on sixteen IDs or fewer, and twenty are on more than 5,000.
- numpy is made for long arrays. A call of it takes 2 to 40 microseconds before it looks at the first ID, and that is most of what a call on four IDs costs.
- So the short arrays are done by a small part in C, in one to four microseconds a call, and the long ones by whatever is fastest for them.
- An edit computes 17 milliseconds less than with numpy alone, of 172.

### Which words mean what
| word | meaning |
|---|---|
| ID | a whole number of 64 bits that names one part of a graph |
| array | IDs in a row, as numpy holds them |
| rows | an array of two or more columns, such as pairs of parts that touch |

### What does each function tell
| function | answer |
|---|---|
| `unique` | each ID once, ascending; if asked, also where each first stands, which of them each one was, and how often it is there |
| `unique` with `axis=0` | the same for rows |
| `isin` | for each ID, whether it is one of some others |
| `union1d` | the IDs of either of two arrays |
| `setdiff1d` | those of the first that are not in the second |
| `intersect1d` | those in both |
| `find_sorted` | where each ID stands in a sorted array, or -1 |

- All but the last are numpy's functions by name and by answer, with the arguments that work on a graph has needed. A program that uses no others changes from one to the other by its import alone.

### Who does the work
Nobody who calls has to know this; it is here for whoever wonders why a call is fast.

| array | done by | why |
|---|---|---|
| fewer than 512 IDs, to be sorted | the part in C | numpy spends more on the call than on the IDs |
| 512 IDs or more, to be sorted | numpy's sort, then the repeats dropped | it sorts several numbers with one instruction of the processor |
| any number of IDs, looked for among others | the part in C, by a table of those others | one look at the table for most IDs, however many are in it |
| rows | numpy, column by column | numpy's own way compares whole rows as records, at three times the cost |
| anything but whole numbers of 64 bits | numpy | the rules for other types are its own |

Microseconds a call, on one processor of the kind the graph's servers run on:

| call | IDs | numpy | here |
|---|---|---|---|
| `isin`, among half as many | 4 | 13 | 1.5 |
| | 600 | 76 | 3.3 |
| | 100,000 | 9,300 | 970 |
| `isin`, among 30 | 100,000 | 625 | 207 |
| `setdiff1d` | 4 | 30 | 3.8 |
| | 5,000 | 503 | 89 |
| `union1d` | 4 | 3.5 | 2.3 |
| | 5,000 | 314 | 39 |
| `unique` of pairs | 4 | 34 | 11 |
| | 5,000 | 2,470 | 785 |

### What else was weighed
| option | why not |
|---|---|
| numpy for all of it | the times above |
| fastremap, which PyChunkedGraph uses for images | its `unique` is faster than numpy's on long arrays, but a sort with the repeats dropped is faster still, at every size tried |
| the Python code around these calls, compiled as it stands by Cython | a merge computed 149 ms in place of 151: the calls are what costs, not the lines between them |
| numba | it compiles a function when a program first calls it, and a server starts its processes often |

Microseconds a call for the unique of long arrays, each ID about three times in them:

| IDs | fastremap | numpy's `unique` | sorted, repeats dropped |
|---|---|---|---|
| 1,000 | 26 | 37 | 13 |
| 5,000 | 209 | 224 | 54 |
| 100,000 | 5,900 | 7,570 | 1,570 |
| 1,000,000 | 67,000 | 174,000 | 18,000 |

- Asked where each ID stands, or how often it is there, numpy is as fast as fastremap or faster.
- fastremap is the faster at swapping many IDs for others by a list of pairs, so PyChunkedGraph has it do that.

### What if the part in C is missing
- numpy does all of it: the same answers, more slowly. Nothing has to be set.
- `python -c "import kvdbclient.id_arrays._id_arrays"` fails where the part is missing. How it is installed is told in the package's [README](../../README.md#how-is-it-installed).

### What always holds
| what | why |
|---|---|
| an answer is numpy's: the same numbers in the same order, of the same type and shape | a graph must not come out otherwise on a machine that lacks the part in C |
| what is given is only read, and an answer is the caller's own to change | two callers can share an array |
| no caller chooses who does the work | what is fastest for a size is known in one place, and can change there |

### How is it used
```python
import numpy as np

from kvdbclient.id_arrays import find_sorted, isin, setdiff1d, unique

ids = np.array([7, 3, 7, 5], dtype=np.uint64)
some = np.array([3, 4], dtype=np.uint64)

unique(ids)                      # [3, 5, 7]
isin(ids, some)                  # [False, True, False, False]
setdiff1d(ids, some)             # [5, 7]
find_sorted(unique(ids), some)   # [0, -1]
```
