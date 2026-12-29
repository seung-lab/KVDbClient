# Connections

[What is this for](#what-is-this-for) · [Which words mean what](#which-words-mean-what) · [What happens to a call](#what-happens-to-a-call) · [When are they not used](#when-are-they-not-used) · [What if something goes wrong](#what-if-something-goes-wrong) · [What else was weighed](#what-else-was-weighed) · [What always holds](#what-always-holds) · [How is it turned off or built](#how-is-it-turned-off-or-built)

### What is this for
- An edit of a graph asks Bigtable about sixty times, and mostly for a few rows. How each answer comes in cost more of the processor than all the edit computed itself.
- Google's library keeps connections for the whole program. Threads of its own take in what comes, and hand it by a queue to another thread and then to the one that asked, and each of these has to be woken.
- Here each thread has connections of its own and takes its answers in itself. Nobody is woken.

| of edits made on a copy of a real graph | Google's connections | these |
|---|---|---|
| processor time of a merge | 344 ms | 178 ms |
| processor time of a split | 463 ms | 245 ms |
| nine merges in ten end within | 717 ms | 601 ms |
| ninety-nine in a hundred end within | 1,201 ms | 863 ms |
| edits a second on one machine of 16 processors | 39 | 78 |

### Which words mean what
| word | meaning |
|---|---|
| host | the machine that answers, such as Bigtable's |
| call | one question to a host, and its answer |
| lane | all the connections of one thread, one to each host it asks |

### What happens to a call
1. A thread that asks for the first time gets a lane: one that a thread before it has left, or a new one.
2. It sends its call. If it has several to make, it sends them all, over the one connection.
3. While it waits for one answer it takes in whatever comes for the others. So ten calls sent together take about as long as the slowest of them, on one thread.
4. When the thread ends, its lane stays for the next one.

- Google's library is still there: it says what a request holds, proves who is asking, decides what is asked again after an error, and raises its own errors. Only the road is another, so a program notices nothing.
- PyChunkedGraph fetches files from Google's storage this way too.

### When are they not used?
Google's own connections carry the calls, with the same answers, where

| what | how it is known |
|---|---|
| `KVDB_CONNECTION_PER_THREAD` is `0` | the program's environment |
| the part in C was not built | `python -c "import kvdbclient.lanes._http2"` fails |
| the machine reaches the internet through a proxy | `https_proxy` or one like it is set |
| there are no certificates to know Google by | the log says so |
| Google's library has changed in a way this does not know | the log says so, once |

### What if something goes wrong
| what | what comes of it |
|---|---|
| a host closes a connection and says which calls it has not taken | those are sent once more, over a new one |
| a connection breaks without a word | its calls fail, and Google's library decides whether to ask again |
| a host says nothing | the call ends when its time is over, and the connection is asked whether it still lives before it is used again |
| a program makes a copy of itself, as servers do to start workers | the copy makes connections of its own and leaves its parent's alone |

### What else was weighed
| option | why not |
|---|---|
| Google's library as it comes | a merge spent 166 of its 344 ms on handing answers over |
| its mode for a single thread | it hands them over all the same: 328 of 341 ms were left |
| libcurl | it sends a call again by its own judgement when a connection dies, which a write must never have happen |
| the HTTP/2 packages for Python | each hands every piece of an answer to Python or to a thread |
| one connection that all threads share | then one thread reads for the others, and handing over is what costs |

- The price is some 2,100 lines of C that have to be kept, and OpenSSL inside the ready-made package: a flaw found in OpenSSL asks for a new release of this one.

### What always holds
| what | why |
|---|---|
| a call is sent twice only when its host has said it did not take the first | what it asks may be a write |
| a call gives what it would over Google's connections, or fails with the same error | programs and Google's library go by those |
| no two threads use one lane at once | an answer would come to the wrong one |
| no thread is started | nothing keeps a program alive after its own work is done |
| everything is encrypted, and a host shows by its certificate who it is | as over any connection to Google |

### How is it turned off or built?
- `KVDB_CONNECTION_PER_THREAD=0` turns it off. Nothing turns it on: a client uses it wherever it can.
- The ready-made package holds all it needs. Building from source takes a C compiler and the headers of nghttp2, 1.33 or later, and OpenSSL, 1.1.1 or later: `apt-get install libnghttp2-dev libssl-dev`.
