/*
 * kvdbclient.lanes._http2: HTTP/2 calls that the thread which waits for them sends
 * and takes in by itself.
 *
 * A Lane holds a thread's connections, one an origin, and the calls in flight
 * on them. nghttp2 speaks the protocol and OpenSSL encrypts; this file moves
 * bytes between them and the sockets, keeps each call's time, and tells how it
 * ended. It has no thread: whoever waits for one call moves every call of the
 * lane on, the GIL released. A lane is one thread's by use, not by rule: each
 * use of it has it alone, and one by another thread waits its turn.
 *
 * A call with a body is a gRPC one: a flag and the length, five bytes, go
 * before the body and come before each message of the answer, and the status
 * comes in the headers that follow the answer.
 *
 * No call is sent twice, but one the host says it has not acted on: a stream
 * it refused, or one above the last it names in a GOAWAY, RFC 9113, 8.7.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stddef.h>

#include <arpa/inet.h>
#include <errno.h>
#include <math.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <nghttp2/nghttp2.h>
#include <openssl/err.h>
#include <openssl/ssl.h>
#include <openssl/x509v3.h>
#include <poll.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

/* How a call stands: in flight; its answer at its end; its time over; given
 * up; no connection to be had; the one it was on lost; reset by the host. */
enum { FLYING, ANSWERED, LATE, CANCELLED, UNREACHED, LOST, RESET };

enum {
    MOST_HEADERS = 40,
    MOST_POLLED = 16,
    IN_AT_ONCE = 64 * 1024,
    OUT_AT_ONCE = 256 * 1024,
    STREAM_WINDOW = 16 * 1024 * 1024,
    CONN_WINDOW = 64 * 1024 * 1024,
    FRAME = 5,  /* what comes before a gRPC message */
    WHY = 160,
    /* The system takes a host for gone that acknowledges nothing for so many
     * milliseconds, or answers none of its probes, in seconds. */
    ACKED_MS = 20 * 1000,
    PROBE_AFTER = 20,
    PROBE_EVERY = 5,
    PROBES = 4
};

/* Seconds: for one address to take a connection; for which what a connection's
 * host has said is not looked for again; for the answer to a PING; of waiting
 * without a look at the interpreter's signals or at who else wants the lane;
 * and that whoever wants it is left to take it. */
static const double REACH = 10.0;
static const double FRESH = 0.001;
static const double PONG = 2.0;
static const double SLICE = 0.1;
static const long TURN_NS = 200 * 1000;

typedef struct {
    uint8_t *p;
    size_t len;
    size_t cap;
} buf_t;

typedef struct LaneObject LaneObject;
typedef struct CallObject CallObject;

/* The certificates a host's own is checked against. */
typedef struct {
    PyObject_HEAD
    SSL_CTX *ctx;
} TrustObject;

typedef struct conn {
    struct conn *next;
    LaneObject *lane;
    char *origin;
    int fd;
    SSL *ssl;  /* NULL for one in the clear */
    nghttp2_session *h2;
    buf_t out;  /* frames made and not written yet, from out_at on */
    size_t out_at;
    CallObject *calls;  /* in flight on it */
    double looked;      /* when it was last seen whether anything came */
    double heard;       /* when anything last came */
    int pongs;
    int doubted;   /* a call's time ran out on it, and no PONG came since */
    int to_write;  /* OpenSSL has to write before it reads on */
    int leaving;   /* it takes no new call */
    int gone;      /* nothing goes over it any more */
    char why[WHY];
} conn_t;

struct CallObject {
    PyObject_HEAD
    LaneObject *lane;  /* owned while it flies */
    conn_t *conn;      /* while it is on one */
    CallObject *before;  /* among those of conn */
    CallObject *after;
    CallObject *next;  /* among those to be sent again, or ended */
    /* its origin, its path, then each header's name and value, a NUL after
     * each: what it is sent again from */
    char *asked;
    size_t n_headers;
    buf_t body;
    size_t given;  /* bytes of body that are in frames */
    buf_t answer;
    size_t taken;   /* bytes of answer given out as messages */
    size_t owed;    /* bytes of answer the host does not know are taken in */
    buf_t headers;  /* the answer's, each name and value with a NUL after it */
    double until;
    int32_t stream;
    uint32_t error;  /* the host's code for a reset */
    int post;
    int whole;  /* its answer is wanted once it has ended, and not before */
    int again;  /* it was sent a second time */
    int reset;  /* the host cut it off, whatever the error it gave */
    atomic_int end;  /* set last, so that who sees it sees how it ended */
    int http;
    int status;  /* the gRPC status, -1 for none told */
    int exports;
    atomic_int dropped;  /* given up by a thread that could not end it */
    char why[WHY];
};

struct LaneObject {
    PyObject_HEAD
    TrustObject *trust;  /* owned; NULL for a lane that goes in the clear */
    nghttp2_session_callbacks *back;  /* the module's */
    nghttp2_option *option;           /* the module's */
    conn_t *conns;
    CallObject *unsent;  /* to be sent again */
    CallObject *ended;   /* over, and still owned by the lane */
    atomic_int dropped;
    PyThread_type_lock alone;  /* held by whoever uses the lane */
    int wanted;  /* how many threads wait for it */
    pid_t pid;   /* of the process whose connections they are */
    long opened;
    double quiet;  /* seconds unused after which a connection has to answer */
    uint8_t in[IN_AT_ONCE];
};

typedef struct {
    PyTypeObject *trust_type;
    PyTypeObject *lane_type;
    PyTypeObject *call_type;
    nghttp2_session_callbacks *back;
    nghttp2_option *option;
    BIO_METHOD *socket;
} http2_state;

static double
now(void)
{
    struct timespec at;

    clock_gettime(CLOCK_MONOTONIC, &at);
    return (double)at.tv_sec + (double)at.tv_nsec / 1e9;
}

/* Room for n bytes more in b; -1 when there is none. */
static int
buf_room(buf_t *b, size_t n)
{
    size_t cap = b->cap != 0 ? b->cap : 512;
    uint8_t *p;

    if (n > (size_t)PY_SSIZE_T_MAX / 4 || b->len > (size_t)PY_SSIZE_T_MAX / 4) {
        return -1;
    }
    if (b->len + n <= b->cap) {
        return 0;
    }
    while (cap < b->len + n) {
        cap *= 2;
    }
    p = PyMem_RawRealloc(b->p, cap);
    if (p == NULL) {
        return -1;
    }
    b->p = p;
    b->cap = cap;
    return 0;
}

static int
buf_put(buf_t *b, const void *data, size_t n)
{
    if (n == 0) {
        return 0;
    }
    if (buf_room(b, n) != 0) {
        return -1;
    }
    memcpy(b->p + b->len, data, n);
    b->len += n;
    return 0;
}

/* ------------------------------------------------------------------------
 * A socket under OpenSSL whose writes raise no signal when the host is gone.
 */

static int
socket_write(BIO *bio, const char *data, int n)
{
    const int fd = (int)(intptr_t)BIO_get_data(bio);
    ssize_t wrote;

    do {
        wrote = send(fd, data, (size_t)n, MSG_NOSIGNAL);
    } while (wrote < 0 && errno == EINTR);
    BIO_clear_retry_flags(bio);
    if (wrote < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
        BIO_set_retry_write(bio);
    }
    return (int)wrote;
}

static int
socket_read(BIO *bio, char *to, int n)
{
    const int fd = (int)(intptr_t)BIO_get_data(bio);
    ssize_t got;

    do {
        got = recv(fd, to, (size_t)n, 0);
    } while (got < 0 && errno == EINTR);
    BIO_clear_retry_flags(bio);
    if (got < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
        BIO_set_retry_read(bio);
    }
    return (int)got;
}

static long
socket_ctrl(BIO *bio, int what, long number, void *data)
{
    (void)bio;
    (void)number;
    (void)data;
    return what == BIO_CTRL_FLUSH;
}

static int
socket_create(BIO *bio)
{
    BIO_set_init(bio, 1);
    return 1;
}

/* ------------------------------------------------------------------------
 * Calls, as nghttp2 tells of them. The GIL is released.
 */

static void
off_conn(CallObject *c)
{
    conn_t *k = c->conn;

    if (k == NULL) {
        return;
    }
    if (c->before != NULL) {
        c->before->after = c->after;
    }
    else {
        k->calls = c->after;
    }
    if (c->after != NULL) {
        c->after->before = c->before;
    }
    c->conn = NULL;
    c->before = c->after = NULL;
}

/* c is over; the lane lets go of it once it holds the GIL. */
static void
finish(CallObject *c, int how, const char *why)
{
    LaneObject *l = c->lane;

    off_conn(c);
    if (why != NULL) {
        snprintf(c->why, sizeof c->why, "%s", why);
    }
    c->next = l->ended;
    l->ended = c;
    atomic_store(&c->end, how);
}

/* The host has not acted on c: it is sent again, once. */
static void
not_taken(CallObject *c, const char *why)
{
    LaneObject *l = c->lane;

    if (c->again) {
        finish(c, LOST, why);
        return;
    }
    off_conn(c);
    c->again = 1;
    c->next = l->unsent;
    l->unsent = c;
}

static ssize_t
give_body(nghttp2_session *h2, int32_t stream, uint8_t *to, size_t room,
          uint32_t *flags, nghttp2_data_source *of, void *user)
{
    CallObject *c = of->ptr;
    const size_t left = c->body.len - c->given;
    const size_t n = left < room ? left : room;

    (void)h2;
    (void)stream;
    (void)user;
    memcpy(to, c->body.p + c->given, n);
    c->given += n;
    if (c->given == c->body.len) {
        *flags |= NGHTTP2_DATA_FLAG_EOF;
    }
    return (ssize_t)n;
}

/* Where the message after the ones given out ends, 0 while it is not whole. */
static size_t
message_end(const CallObject *c)
{
    const uint8_t *p = c->answer.p + c->taken;
    const size_t left = c->answer.len - c->taken;
    size_t size;

    if (left < FRAME) {
        return 0;
    }
    size = ((size_t)p[1] << 24) | ((size_t)p[2] << 16) | ((size_t)p[3] << 8)
           | (size_t)p[4];
    return left - FRAME < size ? 0 : c->taken + FRAME + size;
}

static int
on_data(nghttp2_session *h2, uint8_t flags, int32_t stream,
        const uint8_t *data, size_t n, void *user)
{
    CallObject *c = nghttp2_session_get_stream_user_data(h2, stream);

    (void)flags;
    (void)user;
    if (nghttp2_session_consume_connection(h2, n) != 0) {
        return NGHTTP2_ERR_CALLBACK_FAILURE;
    }
    if (c == NULL) {
        return 0;
    }
    if (buf_put(&c->answer, data, n) != 0) {
        return NGHTTP2_ERR_CALLBACK_FAILURE;
    }
    c->owed += n;
    /* the host sends no more than there is room for, until some is taken: of one
     * wanted whole, or of a message that is longer, that is at once */
    if (c->whole || (c->owed >= STREAM_WINDOW / 2 && message_end(c) == 0)) {
        if (nghttp2_session_consume_stream(h2, stream, c->owed) != 0) {
            return NGHTTP2_ERR_CALLBACK_FAILURE;
        }
        c->owed = 0;
    }
    return 0;
}

static int
is(const uint8_t *name, size_t n, const char *what)
{
    return n == strlen(what) && memcmp(name, what, n) == 0;
}

/* The number a header's value is, -1 for one that is none. */
static long
number_of(const uint8_t *value, size_t n, long most)
{
    long number = 0;
    size_t i;

    for (i = 0; i < n; i++) {
        if (value[i] < '0' || value[i] > '9' || number > most / 10) {
            return -1;
        }
        number = number * 10 + (value[i] - '0');
    }
    return n > 0 && number <= most ? number : -1;
}

static int
on_header(nghttp2_session *h2, const nghttp2_frame *frame,
          const uint8_t *name, size_t name_len, const uint8_t *value,
          size_t len, uint8_t flags, void *user)
{
    CallObject *c = nghttp2_session_get_stream_user_data(
        h2, frame->hd.stream_id);

    (void)flags;
    (void)user;
    if (c == NULL) {
        return 0;
    }
    if (is(name, name_len, ":status")) {
        c->http = (int)number_of(value, len, 999);
    }
    else if (is(name, name_len, "grpc-status")) {
        c->status = (int)number_of(value, len, 1000);
        /* one that is no number is told, as gRPC tells it, as unknown */
        c->status = c->status < 0 ? 2 : c->status;
    }
    else if (is(name, name_len, "content-length")) {
        const long size = number_of(value, len, 1L << 30);

        if (size > 0 && buf_room(&c->answer, (size_t)size) != 0) {
            return NGHTTP2_ERR_CALLBACK_FAILURE;
        }
    }
    /* nghttp2 passes no name or value with a NUL in it */
    if (buf_put(&c->headers, name, name_len) != 0
        || buf_put(&c->headers, "", 1) != 0
        || buf_put(&c->headers, value, len) != 0
        || buf_put(&c->headers, "", 1) != 0) {
        return NGHTTP2_ERR_CALLBACK_FAILURE;
    }
    return 0;
}

static int
on_frame(nghttp2_session *h2, const nghttp2_frame *frame, void *user)
{
    conn_t *k = user;

    if (frame->hd.type == NGHTTP2_PING
        && (frame->hd.flags & NGHTTP2_FLAG_ACK) != 0) {
        k->pongs++;
        k->doubted = 0;
    }
    else if (frame->hd.type == NGHTTP2_RST_STREAM) {
        CallObject *c = nghttp2_session_get_stream_user_data(
            h2, frame->hd.stream_id);

        if (c != NULL) {
            c->reset = 1;
        }
    }
    else if (frame->hd.type == NGHTTP2_GOAWAY) {
        k->leaving = 1;
        snprintf(k->why, sizeof k->why, "GOAWAY: %s",
                 nghttp2_http2_strerror(frame->goaway.error_code));
    }
    return 0;
}

static int
on_close(nghttp2_session *h2, int32_t stream, uint32_t error, void *user)
{
    CallObject *c = nghttp2_session_get_stream_user_data(h2, stream);
    const conn_t *k = user;

    if (c == NULL) {
        return 0;
    }
    /* so nghttp2 ends, too, one it could not send any more, and one above the
     * last a GOAWAY names */
    if (error == NGHTTP2_REFUSED_STREAM && c->http == 0) {
        not_taken(c, k->why[0] != '\0' ? k->why : "refused");
    }
    else if ((error == NGHTTP2_NO_ERROR && !c->reset) || c->status >= 0) {
        finish(c, ANSWERED, NULL);
    }
    else {
        c->error = error;
        finish(c, RESET, nghttp2_http2_strerror(error));
    }
    return 0;
}

/* ------------------------------------------------------------------------
 * Connections. The GIL is released.
 */

static void
conn_free(conn_t *k)
{
    nghttp2_session_del(k->h2);
    SSL_free(k->ssl);
    if (k->fd >= 0) {
        close(k->fd);
    }
    PyMem_RawFree(k->out.p);
    PyMem_RawFree(k->origin);
    PyMem_RawFree(k);
}

static void
lose(conn_t *k, const char *why)
{
    if (!k->gone) {
        k->gone = 1;
        snprintf(k->why, sizeof k->why, "%s", why);
    }
}

/* What OpenSSL's last failure was. */
static const char *
tls_why(const SSL *ssl, const char *otherwise)
{
    const unsigned long error = ERR_peek_last_error();
    const char *why = error != 0 ? ERR_reason_error_string(error) : NULL;

    if (ssl != NULL && SSL_get_verify_result(ssl) != X509_V_OK) {
        why = X509_verify_cert_error_string(SSL_get_verify_result(ssl));
    }
    return why != NULL ? why : otherwise;
}

/* Wait until fd is ready for events; 0 once until is over, -1 on failure. */
static int
settle(int fd, short events, double until)
{
    for (;;) {
        struct pollfd on = {fd, events, 0};
        const double left = until - now();
        int ready;

        if (left <= 0) {
            return 0;
        }
        ready = poll(&on, 1, (int)(left * 1000) + 1);
        if (ready > 0) {
            return 1;
        }
        if (ready < 0 && errno != EINTR) {
            return -1;
        }
    }
}

/* Connect to one address, until then; the socket, -1 for none. */
static int
dial_one(const struct addrinfo *one, double until, char *why)
{
    const int on = 1;
    const int acked = ACKED_MS;
    const int after = PROBE_AFTER;
    const int every = PROBE_EVERY;
    const int probes = PROBES;
    int error = 0;
    socklen_t size = sizeof error;
    const int fd = socket(one->ai_family,
                          one->ai_socktype | SOCK_CLOEXEC | SOCK_NONBLOCK,
                          one->ai_protocol);

    if (fd < 0) {
        snprintf(why, WHY, "socket: %s", strerror(errno));
        return -1;
    }
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof on);
    setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &on, sizeof on);
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &after, sizeof after);
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &every, sizeof every);
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &probes, sizeof probes);
    setsockopt(fd, IPPROTO_TCP, TCP_USER_TIMEOUT, &acked, sizeof acked);
    if (connect(fd, one->ai_addr, one->ai_addrlen) != 0) {
        error = errno;
        if (error == EINPROGRESS || error == EINTR) {
            error = settle(fd, POLLOUT, until) == 1 ? 0 : ETIMEDOUT;
            if (error == 0
                && getsockopt(fd, SOL_SOCKET, SO_ERROR, &error, &size) != 0) {
                error = errno;
            }
        }
    }
    if (error != 0) {
        snprintf(why, WHY, "connect: %s", strerror(error));
        close(fd);
        return -1;
    }
    return fd;
}

/* Connect to host, each of its addresses in turn; the socket, -1 for none. */
static int
dial(const char *host, const char *port, double until, char *why)
{
    struct addrinfo how;
    struct addrinfo *found = NULL;
    const struct addrinfo *one;
    int fd = -1;
    int failed;

    memset(&how, 0, sizeof how);
    how.ai_socktype = SOCK_STREAM;
    how.ai_flags = AI_ADDRCONFIG;
    failed = getaddrinfo(host, port, &how, &found);
    if (failed != 0) {
        snprintf(why, WHY, "%.80s: %s", host, gai_strerror(failed));
        return -1;
    }
    for (one = found; one != NULL && fd < 0; one = one->ai_next) {
        const double most = now() + REACH;

        fd = dial_one(one, most < until ? most : until, why);
    }
    freeaddrinfo(found);
    return fd;
}

/* Agree on keys and on HTTP/2 with the host, its certificate checked to be
 * its own; -1 on failure. */
static int
shake_hands(conn_t *k, const http2_state *state, const char *host,
            double until, char *why)
{
    static const unsigned char spoken[] = "\x02h2";
    const unsigned char *agreed = NULL;
    unsigned char address[16];
    unsigned int n = 0;
    const int is_address = inet_pton(AF_INET, host, address) == 1
                           || inet_pton(AF_INET6, host, address) == 1;
    BIO *bio;

    ERR_clear_error();
    k->ssl = SSL_new(k->lane->trust->ctx);
    bio = k->ssl != NULL ? BIO_new(state->socket) : NULL;
    if (bio == NULL) {
        snprintf(why, WHY, "TLS: %s", tls_why(NULL, "out of memory"));
        return -1;
    }
    BIO_set_data(bio, (void *)(intptr_t)k->fd);
    SSL_set_bio(k->ssl, bio, bio);
    if (SSL_set_alpn_protos(k->ssl, spoken, 3) != 0
        || (is_address
                ? X509_VERIFY_PARAM_set1_ip_asc(SSL_get0_param(k->ssl), host)
                : SSL_set1_host(k->ssl, host)
                      && SSL_set_tlsext_host_name(k->ssl, host)) != 1) {
        snprintf(why, WHY, "TLS: %s", tls_why(NULL, "the host's name"));
        return -1;
    }
    for (;;) {
        const int done = SSL_connect(k->ssl);
        const int error = done == 1 ? 0 : SSL_get_error(k->ssl, done);
        int ready;

        if (done == 1) {
            break;
        }
        if (error != SSL_ERROR_WANT_READ && error != SSL_ERROR_WANT_WRITE) {
            snprintf(why, WHY, "TLS: %s", tls_why(k->ssl, "closed"));
            return -1;
        }
        ready = settle(k->fd, error == SSL_ERROR_WANT_READ ? POLLIN : POLLOUT,
                       until);
        if (ready != 1) {
            snprintf(why, WHY, "TLS: %s", ready == 0 ? "timed out" : "poll");
            return -1;
        }
    }
    SSL_get0_alpn_selected(k->ssl, &agreed, &n);
    if (n != 2 || memcmp(agreed, "h2", 2) != 0) {
        snprintf(why, WHY, "the host does not speak HTTP/2");
        return -1;
    }
    return 0;
}

/* origin's parts: whether it is secure, and its host and port, each with room
 * for n bytes; -1 for one that is no http or https origin. */
static int
part(const char *origin, int *secure, char *host, char *port, size_t n)
{
    const char *at = strstr(origin, "://");
    const char *colon;
    size_t len;

    if (at == NULL) {
        return -1;
    }
    *secure = strncmp(origin, "https://", 8) == 0;
    if (!*secure && strncmp(origin, "http://", 7) != 0) {
        return -1;
    }
    at += 3;
    if (*at == '[') {
        const char *close = strchr(++at, ']');

        if (close == NULL) {
            return -1;
        }
        len = (size_t)(close - at);
        colon = close[1] == ':' ? close + 1 : NULL;
    }
    else {
        colon = strrchr(at, ':');
        len = colon != NULL ? (size_t)(colon - at) : strlen(at);
    }
    if (len == 0 || len >= n
        || (colon != NULL && (colon[1] == '\0' || strlen(colon + 1) >= n))) {
        return -1;
    }
    memcpy(host, at, len);
    host[len] = '\0';
    snprintf(port, n, "%s", colon != NULL ? colon + 1 : *secure ? "443" : "80");
    return 0;
}

/* A connection to origin made until then, the first of l's; NULL for none,
 * and why. */
static conn_t *
conn_open(LaneObject *l, const http2_state *state, const char *origin,
          double until, char *why)
{
    const nghttp2_settings_entry ours[] = {
        {NGHTTP2_SETTINGS_ENABLE_PUSH, 0},
        {NGHTTP2_SETTINGS_INITIAL_WINDOW_SIZE, STREAM_WINDOW},
    };
    const double most = now() + 2 * REACH;
    conn_t *k = PyMem_RawCalloc(1, sizeof *k);
    char host[256];
    char port[256];
    int secure = 0;

    if (k == NULL) {
        snprintf(why, WHY, "out of memory");
        return NULL;
    }
    k->lane = l;
    k->fd = -1;
    k->origin = PyMem_RawMalloc(strlen(origin) + 1);
    if (k->origin == NULL || part(origin, &secure, host, port, sizeof host)) {
        snprintf(why, WHY, "no origin to connect to");
        conn_free(k);
        return NULL;
    }
    strcpy(k->origin, origin);
    k->fd = dial(host, port, until, why);
    if (k->fd < 0
        || (secure
            && shake_hands(k, state, host, until < most ? until : most, why)
                   != 0)) {
        conn_free(k);
        return NULL;
    }
    if (nghttp2_session_client_new2(&k->h2, l->back, k, l->option) != 0
        || nghttp2_submit_settings(k->h2, NGHTTP2_FLAG_NONE, ours, 2) != 0
        || nghttp2_session_set_local_window_size(k->h2, NGHTTP2_FLAG_NONE, 0,
                                                 CONN_WINDOW) != 0) {
        snprintf(why, WHY, "out of memory");
        conn_free(k);
        return NULL;
    }
    k->heard = k->looked = now();
    k->next = l->conns;
    l->conns = k;
    l->opened++;
    return k;
}

/* Fill the empty out with the next frames there are to send. */
static void
next_frames(conn_t *k)
{
    const uint8_t *data;
    ssize_t n = 1;

    k->out_at = k->out.len = 0;
    while (!k->gone && k->out.len < OUT_AT_ONCE
           && (n = nghttp2_session_mem_send(k->h2, &data)) != 0) {
        if (n < 0 || buf_put(&k->out, data, (size_t)n) != 0) {
            lose(k, n < 0 ? nghttp2_strerror((int)n) : "out of memory");
        }
    }
}

/* Write some of out; how much, 0 when the socket takes none now. */
static size_t
write_some(conn_t *k)
{
    const uint8_t *from = k->out.p + k->out_at;
    const size_t left = k->out.len - k->out_at;
    ssize_t wrote;

    if (k->ssl != NULL) {
        ERR_clear_error();
        errno = 0;
        wrote = SSL_write(k->ssl, from, (int)left);
        if (wrote <= 0) {
            const int error = SSL_get_error(k->ssl, (int)wrote);

            if (error != SSL_ERROR_WANT_WRITE && error != SSL_ERROR_WANT_READ) {
                lose(k, errno != 0 ? strerror(errno) : tls_why(NULL, "closed"));
            }
            return 0;
        }
        return (size_t)wrote;
    }
    do {
        wrote = send(k->fd, from, left, MSG_NOSIGNAL);
    } while (wrote < 0 && errno == EINTR);
    if (wrote < 0) {
        if (errno != EAGAIN && errno != EWOULDBLOCK) {
            lose(k, strerror(errno));
        }
        return 0;
    }
    return (size_t)wrote;
}

/* Send what there is to send, as far as the socket takes it. */
static void
send_out(conn_t *k)
{
    size_t wrote = 1;

    while (!k->gone && wrote > 0) {
        if (k->out_at == k->out.len) {
            next_frames(k);
            if (k->out.len == 0) {
                return;
            }
        }
        wrote = k->gone ? 0 : write_some(k);
        k->out_at += wrote;
    }
}

/* Take in what has come. */
static void
take_in(conn_t *k)
{
    uint8_t *in = k->lane->in;

    k->looked = now();
    while (!k->gone) {
        ssize_t n;
        ssize_t used;

        errno = 0;
        if (k->ssl != NULL) {
            ERR_clear_error();
            n = SSL_read(k->ssl, in, IN_AT_ONCE);
            if (n <= 0) {
                const int error = SSL_get_error(k->ssl, (int)n);

                k->to_write = error == SSL_ERROR_WANT_WRITE;
                if (k->to_write || error == SSL_ERROR_WANT_READ) {
                    return;
                }
                lose(k, errno != 0 ? strerror(errno)
                                   : tls_why(NULL, "closed by the host"));
                return;
            }
        }
        else {
            do {
                n = recv(k->fd, in, IN_AT_ONCE, 0);
            } while (n < 0 && errno == EINTR);
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                return;
            }
            if (n <= 0) {
                lose(k, n < 0 ? strerror(errno) : "closed by the host");
                return;
            }
        }
        k->heard = now();
        used = nghttp2_session_mem_recv(k->h2, in, (size_t)n);
        if (used != n) {
            lose(k, used < 0 ? nghttp2_strerror((int)used) : "HTTP/2");
        }
    }
}

/* A call's time ran out on k, which may be slow, or lost, or have its host's words
 * mixed up: a PING will tell. */
static void
doubt(conn_t *k)
{
    if (k->gone) {
        return;
    }
    k->doubted = 1;
    if (nghttp2_submit_ping(k->h2, NGHTTP2_FLAG_NONE, NULL) != 0) {
        lose(k, "out of memory");
    }
}

/* See what a connection's host has said meanwhile, so that no call goes out on
 * one it has ended, or that is still in doubt; and of one unused for long, that it
 * is still there. */
static void
look_after(conn_t *k)
{
    const int pongs = k->pongs;
    const double at = now();
    double until;

    if (!k->doubted && at - k->looked < FRESH) {
        return;
    }
    take_in(k);
    if (k->doubted) {
        k->leaving = 1;
    }
    if (k->gone || k->leaving || k->calls != NULL
        || at - k->heard <= k->lane->quiet) {
        return;
    }
    if (nghttp2_submit_ping(k->h2, NGHTTP2_FLAG_NONE, NULL) != 0) {
        lose(k, "out of memory");
        return;
    }
    send_out(k);
    until = now() + PONG;
    while (!k->gone && k->pongs == pongs) {
        if (settle(k->fd, POLLIN, until) != 1) {
            lose(k, "no answer to a PING");
            return;
        }
        take_in(k);
    }
}

/* l's connection to origin that takes a call, made where there is none; NULL
 * for none to be had, and why. */
static conn_t *
conn_to(LaneObject *l, const http2_state *state, const char *origin,
        double until, char *why)
{
    conn_t *k;

    for (k = l->conns; k != NULL; k = k->next) {
        if (k->gone || k->leaving || strcmp(k->origin, origin) != 0) {
            continue;
        }
        look_after(k);
        if (!k->gone && !k->leaving
            && nghttp2_session_check_request_allowed(k->h2)) {
            return k;
        }
    }
    return conn_open(l, state, origin, until, why);
}

static void
put(nghttp2_nv *nv, size_t *n, const char *name, const char *value,
    uint8_t flags)
{
    nv[*n].name = (uint8_t *)name;
    nv[*n].namelen = strlen(name);
    nv[*n].value = (uint8_t *)value;
    nv[*n].valuelen = strlen(value);
    nv[*n].flags = flags;
    ++*n;
}

/* Have a connection of l carry c, which is on none; it ends where none can. */
static void
carry(LaneObject *l, const http2_state *state, CallObject *c)
{
    nghttp2_nv nv[MOST_HEADERS + 5];
    nghttp2_data_provider body;
    char timeout[32];
    char why[WHY] = "";
    const char *path = c->asked + strlen(c->asked) + 1;
    const char *at = path + strlen(path) + 1;
    conn_t *k = conn_to(l, state, c->asked, c->until, why);
    size_t n = 0;
    size_t i;

    if (k == NULL) {
        finish(c, now() < c->until ? UNREACHED : LATE, why);
        return;
    }
    put(nv, &n, ":method", c->post ? "POST" : "GET", NGHTTP2_NV_FLAG_NONE);
    put(nv, &n, ":scheme", k->ssl != NULL ? "https" : "http",
        NGHTTP2_NV_FLAG_NONE);
    put(nv, &n, ":authority", strstr(c->asked, "://") + 3,
        NGHTTP2_NV_FLAG_NONE);
    put(nv, &n, ":path", path, NGHTTP2_NV_FLAG_NONE);
    for (i = 0; i < c->n_headers; i++) {
        const char *value = at + strlen(at) + 1;

        put(nv, &n, at, value, NGHTTP2_NV_FLAG_NONE);
        at = value + strlen(value) + 1;
    }
    if (c->post && !isinf(c->until)) {
        double left = (c->until - now()) * 1000;

        /* gRPC gives it eight digits */
        left = left < 1 ? 1 : left > 99999999 ? 99999999 : left;
        snprintf(timeout, sizeof timeout, "%ldm", (long)left);
        put(nv, &n, "grpc-timeout", timeout, NGHTTP2_NV_FLAG_NO_INDEX);
    }
    c->given = 0;
    body.source.ptr = c;
    body.read_callback = give_body;
    c->stream = nghttp2_submit_request(k->h2, NULL, nv, n,
                                       c->post ? &body : NULL, c);
    if (c->stream < 0) {
        finish(c, LOST, nghttp2_strerror(c->stream));
        return;
    }
    c->conn = k;
    c->after = k->calls;
    if (k->calls != NULL) {
        k->calls->before = c;
    }
    k->calls = c;
}

/* End c where it is; what still comes for it is passed over. */
static void
give_up(CallObject *c, int how, const char *why)
{
    conn_t *k = c->conn;

    if (k == NULL) {
        CallObject **at = &c->lane->unsent;

        while (*at != NULL && *at != c) {
            at = &(*at)->next;
        }
        if (*at == c) {
            *at = c->next;
        }
    }
    else if (!k->gone) {
        nghttp2_session_set_stream_user_data(k->h2, c->stream, NULL);
        if (nghttp2_submit_rst_stream(k->h2, NGHTTP2_FLAG_NONE, c->stream,
                                      NGHTTP2_CANCEL) != 0) {
            lose(k, "out of memory");
        }
    }
    finish(c, how, why);
}

/* The calls that threads other than the lane's own gave up. */
static void
give_up_dropped(LaneObject *l)
{
    CallObject *c = l->unsent;
    CallObject *after;
    conn_t *k;

    for (; c != NULL; c = after) {
        after = c->next;
        if (atomic_load(&c->dropped)) {
            give_up(c, CANCELLED, NULL);
        }
    }
    for (k = l->conns; k != NULL; k = k->next) {
        for (c = k->calls; c != NULL; c = after) {
            after = c->after;
            if (atomic_load(&c->dropped)) {
                give_up(c, CANCELLED, NULL);
            }
        }
    }
}

/* Send everything that waits for it, and be rid of connections that are over,
 * their calls ended or sent again. */
static void
flush(LaneObject *l, const http2_state *state)
{
    if (atomic_exchange(&l->dropped, 0)) {
        give_up_dropped(l);
    }
    for (;;) {
        conn_t **at = &l->conns;
        CallObject *c;
        conn_t *k;

        for (k = l->conns; k != NULL; k = k->next) {
            send_out(k);
        }
        while ((k = *at) != NULL) {
            if (!k->gone && !nghttp2_session_want_read(k->h2)
                && !nghttp2_session_want_write(k->h2)) {
                lose(k, k->why[0] != '\0' ? k->why : "ended by the host");
            }
            if (!k->gone && !(k->leaving && k->calls == NULL)) {
                at = &k->next;
                continue;
            }
            while (k->calls != NULL) {
                finish(k->calls, LOST, k->why);
            }
            *at = k->next;
            conn_free(k);
        }
        c = l->unsent;
        if (c == NULL) {
            return;
        }
        l->unsent = c->next;
        c->next = NULL;
        carry(l, state, c);
    }
}

/* Whether c has ended or, but for a whole one, has a message to give, and with
 * it at least so many bytes. */
static int
has_more(const CallObject *c, size_t enough)
{
    return atomic_load(&c->end) != FLYING
           || (!c->whole && c->answer.len - c->taken >= enough
               && message_end(c) != 0);
}

/* Whether k waits for its socket to take something. */
static int
has_out(const conn_t *k)
{
    return k->to_write || k->out_at < k->out.len;
}

/* The connections to look at for c, on one itself: that one, and each other of
 * l's with a call in flight or something to send. */
static nfds_t
to_look_at(const LaneObject *l, const CallObject *c, conn_t **of)
{
    nfds_t n = 0;
    conn_t *k;

    of[n++] = c->conn;
    for (k = l->conns; k != NULL && n < MOST_POLLED; k = k->next) {
        if (k != c->conn && (k->calls != NULL || has_out(k))) {
            of[n++] = k;
        }
    }
    return n;
}

/* Move every call of l on until c has_more, for a slice of time. */
static void
spin(LaneObject *l, const http2_state *state, CallObject *c, size_t enough)
{
    const double slice = now() + SLICE;

    flush(l, state);
    while (!has_more(c, enough)) {
        struct pollfd on[MOST_POLLED];
        conn_t *of[MOST_POLLED];
        const double at = now();
        double left = c->until - at;
        nfds_t n;
        nfds_t i;
        int ready;

        if (left <= 0) {
            if (c->conn != NULL) {
                doubt(c->conn);
            }
            give_up(c, LATE, "timed out");
            flush(l, state);
            return;
        }
        if (at >= slice) {
            return;
        }
        left = left < slice - at ? left : slice - at;
        n = to_look_at(l, c, of);
        for (i = 0; i < n; i++) {
            on[i].fd = of[i]->fd;
            on[i].events = has_out(of[i]) ? POLLIN | POLLOUT : POLLIN;
            on[i].revents = 0;
        }
        ready = poll(on, n, (int)(left * 1000) + 1);
        if (ready < 0) {
            return;  /* a signal, which the interpreter looks at */
        }
        for (i = 0; i < n; i++) {
            if (on[i].revents != 0) {
                take_in(of[i]);
            }
        }
        flush(l, state);
    }
}

/* ------------------------------------------------------------------------
 * What Python sees. The GIL is held.
 */

static struct PyModuleDef http2_module;

/* Have l alone, once whoever uses it leaves; no code of Python's runs before it
 * is left again. -1 when a signal's handler raises, and for a lane of the
 * process this one was forked from, which alone may use its connections. */
static int
enter(LaneObject *l)
{
    PyLockStatus got = PY_LOCK_FAILURE;

    if (l->pid != getpid()) {
        PyErr_SetString(PyExc_RuntimeError,
                        "a lane of the process this one was forked from");
        return -1;
    }
    if (PyThread_acquire_lock(l->alone, NOWAIT_LOCK)) {
        return 0;
    }
    l->wanted++;
    while (got != PY_LOCK_ACQUIRED && PyErr_CheckSignals() == 0) {
        Py_BEGIN_ALLOW_THREADS
        got = PyThread_acquire_lock_timed(l->alone,
                                          (PY_TIMEOUT_T)(SLICE * 1e6), 1);
        Py_END_ALLOW_THREADS
    }
    l->wanted--;
    return got == PY_LOCK_ACQUIRED ? 0 : -1;
}

/* Leave l to others, what it held of the calls that ended let go of. */
static void
leave(LaneObject *l)
{
    while (l->ended != NULL) {
        CallObject *c = l->ended;

        l->ended = c->next;
        c->next = NULL;
        c->lane = NULL;
        Py_DECREF(c);
        Py_DECREF(l);
    }
    PyThread_release_lock(l->alone);
}

/* Enter the lane c flies on, if it does, held by the caller from then on. */
static int
enter_of(const CallObject *c, LaneObject **l)
{
    *l = (LaneObject *)Py_XNewRef(c->lane);
    if (*l != NULL && enter(*l) != 0) {
        Py_CLEAR(*l);
        return -1;
    }
    return 0;
}

static void
leave_of(LaneObject *l)
{
    if (l != NULL) {
        leave(l);
        Py_DECREF(l);
    }
}

PyDoc_STRVAR(trust_doc,
"Trust(path)\n"
"--\n"
"\n"
"The certificates of the file at path, which a host's own has to rest on.");

static PyObject *
trust_new(PyTypeObject *type, PyObject *args, PyObject *kwargs)
{
    PyObject *path = NULL;
    TrustObject *t;

    if (kwargs != NULL && PyDict_GET_SIZE(kwargs) > 0) {
        PyErr_SetString(PyExc_TypeError, "Trust() takes no keywords");
        return NULL;
    }
    if (!PyArg_ParseTuple(args, "O&:Trust", PyUnicode_FSConverter, &path)) {
        return NULL;
    }
    t = (TrustObject *)type->tp_alloc(type, 0);
    if (t == NULL) {
        Py_DECREF(path);
        return NULL;
    }
    ERR_clear_error();
    t->ctx = SSL_CTX_new(TLS_client_method());
    if (t->ctx == NULL
        || SSL_CTX_set_min_proto_version(t->ctx, TLS1_2_VERSION) != 1
        || SSL_CTX_load_verify_locations(t->ctx, PyBytes_AS_STRING(path), NULL)
               != 1) {
        PyErr_Format(PyExc_OSError, "%S: %s", path,
                     tls_why(NULL, "no certificates"));
        Py_DECREF(path);
        Py_DECREF(t);
        return NULL;
    }
    Py_DECREF(path);
    SSL_CTX_set_verify(t->ctx, SSL_VERIFY_PEER, NULL);
    SSL_CTX_set_mode(t->ctx, SSL_MODE_ENABLE_PARTIAL_WRITE
                                 | SSL_MODE_ACCEPT_MOVING_WRITE_BUFFER);
    SSL_CTX_set_read_ahead(t->ctx, 1);
    SSL_CTX_set_default_read_buffer_len(t->ctx, IN_AT_ONCE);
    return (PyObject *)t;
}

static void
trust_dealloc(PyObject *self)
{
    PyTypeObject *tp = Py_TYPE(self);

    SSL_CTX_free(((TrustObject *)self)->ctx);
    tp->tp_free(self);
    Py_DECREF(tp);
}

static PyType_Slot trust_slots[] = {
    {Py_tp_doc, (void *)trust_doc},
    {Py_tp_new, trust_new},
    {Py_tp_dealloc, trust_dealloc},
    {0, NULL},
};

static PyType_Spec trust_spec = {
    .name = "kvdbclient._http2.Trust",
    .basicsize = sizeof(TrustObject),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = trust_slots,
};

PyDoc_STRVAR(lane_doc,
"Lane(trust, quiet=30.0)\n"
"--\n"
"\n"
"One thread's connections, each made when a call first needs it: to https\n"
"origins by what trust holds, a Trust, or with None to http ones alone. One that\n"
"nothing was heard on for quiet seconds, and nobody waits on, has to answer a\n"
"PING before a call goes out on it, or is replaced.\n"
"Another thread may use it, or a call of it, and waits while this one does.");

static PyObject *
lane_new(PyTypeObject *type, PyObject *args, PyObject *kwargs)
{
    PyObject *module = PyType_GetModuleByDef(type, &http2_module);
    const http2_state *state;
    PyObject *trust = NULL;
    double quiet = 30.0;
    LaneObject *l;

    if (module == NULL) {
        return NULL;
    }
    state = PyModule_GetState(module);
    if (kwargs != NULL && PyDict_GET_SIZE(kwargs) > 0) {
        PyErr_SetString(PyExc_TypeError, "Lane() takes no keywords");
        return NULL;
    }
    if (!PyArg_ParseTuple(args, "O|d:Lane", &trust, &quiet)) {
        return NULL;
    }
    if (trust != Py_None && !Py_IS_TYPE(trust, state->trust_type)) {
        PyErr_SetString(PyExc_TypeError, "Lane() takes a Trust or None");
        return NULL;
    }
    l = (LaneObject *)type->tp_alloc(type, 0);
    if (l == NULL) {
        return NULL;
    }
    l->alone = PyThread_allocate_lock();
    if (l->alone == NULL) {
        Py_DECREF(l);
        return PyErr_NoMemory();
    }
    l->trust = trust == Py_None ? NULL : (TrustObject *)Py_NewRef(trust);
    l->back = state->back;
    l->option = state->option;
    l->quiet = quiet;
    l->pid = getpid();
    return (PyObject *)l;
}

/* value's text, of str or bytes; NULL for another kind, or for one that no
 * header may hold. */
static const char *
text_of(PyObject *value, Py_ssize_t *n)
{
    const char *text = NULL;
    Py_ssize_t i;

    if (PyBytes_Check(value)) {
        text = PyBytes_AS_STRING(value);
        *n = PyBytes_GET_SIZE(value);
    }
    else if (PyUnicode_Check(value)) {
        text = PyUnicode_AsUTF8AndSize(value, n);
    }
    else {
        PyErr_SetString(PyExc_TypeError, "text is str or bytes");
    }
    for (i = 0; text != NULL && i < *n; i++) {
        if (text[i] == '\0' || text[i] == '\r' || text[i] == '\n') {
            PyErr_SetString(PyExc_ValueError, "a header holds one line");
            return NULL;
        }
    }
    return text;
}

static int
put_text(buf_t *b, PyObject *value)
{
    Py_ssize_t n = 0;
    const char *text = text_of(value, &n);

    if (text == NULL) {
        return -1;
    }
    if (buf_put(b, text, (size_t)n) != 0 || buf_put(b, "", 1) != 0) {
        PyErr_NoMemory();
        return -1;
    }
    return 0;
}

/* c's origin, path and headers, as it is sent from. */
static int
set_asked(CallObject *c, PyObject *origin, PyObject *path, PyObject *headers)
{
    buf_t b = {NULL, 0, 0};
    PyObject *pairs = PySequence_Fast(headers, "headers are name, value pairs");
    char host[256];
    char port[256];
    int secure;
    Py_ssize_t i;

    if (pairs == NULL) {
        return -1;
    }
    if (PySequence_Fast_GET_SIZE(pairs) > MOST_HEADERS) {
        PyErr_SetString(PyExc_ValueError, "too many headers");
        goto failed;
    }
    if (put_text(&b, origin) != 0) {
        goto failed;
    }
    if (part((const char *)b.p, &secure, host, port, sizeof host) != 0) {
        PyErr_SetString(PyExc_ValueError, "no http or https origin");
        goto failed;
    }
    if (secure && c->lane->trust == NULL) {
        PyErr_SetString(PyExc_ValueError, "an https origin needs a Trust");
        goto failed;
    }
    if (put_text(&b, path) != 0) {
        goto failed;
    }
    for (i = 0; i < PySequence_Fast_GET_SIZE(pairs); i++) {
        PyObject *pair = PySequence_Fast_GET_ITEM(pairs, i);

        if (!PyTuple_Check(pair) || PyTuple_GET_SIZE(pair) != 2) {
            PyErr_SetString(PyExc_TypeError, "headers are name, value pairs");
            goto failed;
        }
        if (put_text(&b, PyTuple_GET_ITEM(pair, 0)) != 0
            || put_text(&b, PyTuple_GET_ITEM(pair, 1)) != 0) {
            goto failed;
        }
    }
    c->asked = (char *)b.p;
    c->n_headers = (size_t)PySequence_Fast_GET_SIZE(pairs);
    Py_DECREF(pairs);
    return 0;
failed:
    PyMem_RawFree(b.p);
    Py_DECREF(pairs);
    return -1;
}

/* c's body, a gRPC message, with what comes before one. */
static int
set_body(CallObject *c, PyObject *body)
{
    Py_buffer view;
    uint8_t head[FRAME] = {0};
    int failed;

    if (PyObject_GetBuffer(body, &view, PyBUF_SIMPLE) != 0) {
        return -1;
    }
    if (view.len > (Py_ssize_t)UINT32_MAX) {
        PyBuffer_Release(&view);
        PyErr_SetString(PyExc_ValueError, "too long a message");
        return -1;
    }
    head[1] = (uint8_t)(view.len >> 24);
    head[2] = (uint8_t)(view.len >> 16);
    head[3] = (uint8_t)(view.len >> 8);
    head[4] = (uint8_t)view.len;
    failed = buf_room(&c->body, FRAME + (size_t)view.len) != 0
             || buf_put(&c->body, head, FRAME) != 0
             || buf_put(&c->body, view.buf, (size_t)view.len) != 0;
    PyBuffer_Release(&view);
    if (failed) {
        PyErr_NoMemory();
        return -1;
    }
    c->post = 1;
    return 0;
}

PyDoc_STRVAR(lane_start_doc,
"start(origin, path, headers, body, seconds, whole)\n"
"--\n"
"\n"
"A call, which goes out with the next push() or wait(): a gRPC one of body, a\n"
"message, or with None a plain GET. It has so many seconds until its end, inf\n"
"for any.\n"
"With whole its answer is wanted once it has ended and is not waited for\n"
"before; without, the host stops sending while no message is taken.");

static PyObject *
lane_start(PyObject *self, PyTypeObject *defining, PyObject *const *args,
           Py_ssize_t nargs, PyObject *kwnames)
{
    LaneObject *l = (LaneObject *)self;
    const http2_state *state = PyType_GetModuleState(defining);
    CallObject *c;
    double seconds;
    int whole;

    if (nargs != 6 || kwnames != NULL) {
        PyErr_SetString(PyExc_TypeError, "start() takes origin, path, headers,"
                                         " body, seconds and whole");
        return NULL;
    }
    seconds = PyFloat_AsDouble(args[4]);
    whole = PyObject_IsTrue(args[5]);
    if (PyErr_Occurred()) {
        return NULL;
    }
    if (isnan(seconds)) {
        PyErr_SetString(PyExc_ValueError, "seconds is a number");
        return NULL;
    }
    c = (CallObject *)state->call_type->tp_alloc(state->call_type, 0);
    if (c == NULL) {
        return NULL;
    }
    c->lane = l;
    if (set_asked(c, args[0], args[1], args[2]) != 0
        || (args[3] != Py_None && set_body(c, args[3]) != 0)
        || enter(l) != 0) {
        c->lane = NULL;
        Py_DECREF(c);
        return NULL;
    }
    c->until = now() + seconds;
    c->whole = whole;
    c->status = -1;
    /* the lane holds the call while it flies, and the call its lane */
    Py_INCREF(l);
    Py_INCREF(c);
    Py_BEGIN_ALLOW_THREADS
    carry(l, state, c);
    Py_END_ALLOW_THREADS
    leave(l);
    return (PyObject *)c;
}

PyDoc_STRVAR(lane_push_doc,
"push()\n"
"--\n"
"\n"
"Send the calls started so far.");

static PyObject *
lane_push(PyObject *self, PyTypeObject *defining, PyObject *const *args,
          Py_ssize_t nargs, PyObject *kwnames)
{
    LaneObject *l = (LaneObject *)self;
    const http2_state *state = PyType_GetModuleState(defining);

    (void)args;
    if (nargs != 0 || kwnames != NULL) {
        PyErr_SetString(PyExc_TypeError, "push() takes nothing");
        return NULL;
    }
    if (enter(l) != 0) {
        return NULL;
    }
    Py_BEGIN_ALLOW_THREADS
    flush(l, state);
    Py_END_ALLOW_THREADS
    leave(l);
    Py_RETURN_NONE;
}

PyDoc_STRVAR(lane_wait_doc,
"wait(call, enough)\n"
"--\n"
"\n"
"Move every call of the lane on until call has ended or, but for a whole one,\n"
"has a message to take, and with it at least enough bytes.");

static PyObject *
lane_wait(PyObject *self, PyTypeObject *defining, PyObject *const *args,
          Py_ssize_t nargs, PyObject *kwnames)
{
    LaneObject *l = (LaneObject *)self;
    const http2_state *state = PyType_GetModuleState(defining);
    CallObject *c;
    size_t enough;
    int more = 0;

    if (nargs != 2 || kwnames != NULL
        || !Py_IS_TYPE(args[0], state->call_type)) {
        PyErr_SetString(PyExc_TypeError, "wait() takes a Call and enough");
        return NULL;
    }
    c = (CallObject *)args[0];
    enough = PyLong_AsSize_t(args[1]);
    if (PyErr_Occurred()) {
        return NULL;
    }
    while (!more && atomic_load(&c->end) == FLYING) {
        if (enter(l) != 0) {
            return NULL;
        }
        if (c->lane != l && atomic_load(&c->end) == FLYING) {
            leave(l);
            PyErr_SetString(PyExc_ValueError, "a call of another lane");
            return NULL;
        }
        more = has_more(c, enough);
        if (!more) {
            Py_BEGIN_ALLOW_THREADS
            spin(l, state, c, enough);
            Py_END_ALLOW_THREADS
            more = has_more(c, enough);
        }
        leave(l);
        if (!more && l->wanted > 0) {
            const struct timespec turn = {0, TURN_NS};

            Py_BEGIN_ALLOW_THREADS
            nanosleep(&turn, NULL);
            Py_END_ALLOW_THREADS
        }
        if (!more && PyErr_CheckSignals() != 0) {
            return NULL;
        }
    }
    Py_RETURN_NONE;
}

PyDoc_STRVAR(lane_close_doc,
"close()\n"
"--\n"
"\n"
"Drop every connection, its calls in flight with it.");

static PyObject *
lane_close(PyObject *self, PyObject *Py_UNUSED(ignored))
{
    LaneObject *l = (LaneObject *)self;

    if (enter(l) != 0) {
        return NULL;
    }
    while (l->unsent != NULL) {
        give_up(l->unsent, CANCELLED, "the lane was closed");
    }
    while (l->conns != NULL) {
        conn_t *k = l->conns;

        while (k->calls != NULL) {
            finish(k->calls, CANCELLED, "the lane was closed");
        }
        l->conns = k->next;
        conn_free(k);
    }
    leave(l);
    Py_RETURN_NONE;
}

static void
lane_dealloc(PyObject *self)
{
    LaneObject *l = (LaneObject *)self;
    PyTypeObject *tp = Py_TYPE(self);

    /* a call in flight holds its lane, so none is left */
    while (l->conns != NULL) {
        conn_t *k = l->conns;

        l->conns = k->next;
        conn_free(k);
    }
    if (l->alone != NULL) {
        PyThread_free_lock(l->alone);
    }
    Py_XDECREF(l->trust);
    tp->tp_free(self);
    Py_DECREF(tp);
}

static PyMethodDef lane_methods[] = {
    {"start", (PyCFunction)(void (*)(void))lane_start,
     METH_METHOD | METH_FASTCALL | METH_KEYWORDS, lane_start_doc},
    {"push", (PyCFunction)(void (*)(void))lane_push,
     METH_METHOD | METH_FASTCALL | METH_KEYWORDS, lane_push_doc},
    {"wait", (PyCFunction)(void (*)(void))lane_wait,
     METH_METHOD | METH_FASTCALL | METH_KEYWORDS, lane_wait_doc},
    {"close", lane_close, METH_NOARGS, lane_close_doc},
    {NULL, NULL, 0, NULL},
};

static PyMemberDef lane_members[] = {
    {"opened", Py_T_LONG, offsetof(LaneObject, opened), Py_READONLY,
     PyDoc_STR("How many connections it has made.")},
    {NULL, 0, 0, 0, NULL},
};

static PyType_Slot lane_slots[] = {
    {Py_tp_doc, (void *)lane_doc},
    {Py_tp_new, lane_new},
    {Py_tp_dealloc, lane_dealloc},
    {Py_tp_methods, lane_methods},
    {Py_tp_members, lane_members},
    {0, NULL},
};

static PyType_Spec lane_spec = {
    .name = "kvdbclient._http2.Lane",
    .basicsize = sizeof(LaneObject),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = lane_slots,
};

PyDoc_STRVAR(call_cancel_doc,
"cancel()\n"
"--\n"
"\n"
"Give the call up, by any thread and without waiting, its host told at once or\n"
"by the thread that uses the lane now; a no-op once it has ended.");

static PyObject *
call_cancel(PyObject *self, PyTypeObject *defining, PyObject *const *args,
            Py_ssize_t nargs, PyObject *kwnames)
{
    CallObject *c = (CallObject *)self;
    LaneObject *l = c->lane;
    const http2_state *state = PyType_GetModuleState(defining);

    (void)args;
    if (nargs != 0 || kwnames != NULL) {
        PyErr_SetString(PyExc_TypeError, "cancel() takes nothing");
        return NULL;
    }
    if (l == NULL || atomic_load(&c->end) != FLYING || l->pid != getpid()) {
        Py_RETURN_NONE;
    }
    if (!PyThread_acquire_lock(l->alone, NOWAIT_LOCK)) {
        /* whoever uses the lane ends it, or whoever does next */
        atomic_store(&c->dropped, 1);
        atomic_store(&l->dropped, 1);
        Py_RETURN_NONE;
    }
    /* the lane can be this call's alone to hold */
    Py_INCREF(l);
    if (atomic_load(&c->end) == FLYING) {
        Py_BEGIN_ALLOW_THREADS
        give_up(c, CANCELLED, NULL);
        flush(l, state);
        Py_END_ALLOW_THREADS
    }
    leave_of(l);
    Py_RETURN_NONE;
}

PyDoc_STRVAR(call_take_doc,
"take()\n"
"--\n"
"\n"
"The messages of the answer that came whole since the last take.");

static PyObject *
call_take(PyObject *self, PyObject *Py_UNUSED(ignored))
{
    CallObject *c = (CallObject *)self;
    LaneObject *l;
    PyObject *out;
    size_t end;

    if (enter_of(c, &l) != 0) {
        return NULL;
    }
    if (c->exports > 0) {
        leave_of(l);
        PyErr_SetString(PyExc_BufferError, "the answer is being read");
        return NULL;
    }
    out = PyList_New(0);
    while (out != NULL && (end = message_end(c)) != 0) {
        const uint8_t *p = c->answer.p + c->taken;
        PyObject *one = NULL;

        if (p[0] != 0) {
            PyErr_SetString(PyExc_ValueError, "a compressed message");
        }
        else {
            one = PyBytes_FromStringAndSize(
                (const char *)p + FRAME,
                (Py_ssize_t)(end - c->taken - FRAME));
        }
        if (one == NULL || PyList_Append(out, one) != 0) {
            Py_CLEAR(out);
        }
        Py_XDECREF(one);
        c->taken = end;
    }
    if (c->taken == c->answer.len) {
        c->taken = c->answer.len = 0;
    }
    else if (c->taken > c->answer.cap / 2) {
        memmove(c->answer.p, c->answer.p + c->taken, c->answer.len - c->taken);
        c->answer.len -= c->taken;
        c->taken = 0;
    }
    /* the host may send as much again; it learns so with the next flush */
    if (c->owed > 0 && c->end == FLYING && c->conn != NULL && !c->conn->gone) {
        nghttp2_session_consume_stream(c->conn->h2, c->stream, c->owed);
        c->owed = 0;
    }
    leave_of(l);
    return out;
}

static PyObject *
call_end(PyObject *self, void *Py_UNUSED(closure))
{
    return PyLong_FromLong(atomic_load(&((CallObject *)self)->end));
}

static PyObject *
call_headers(PyObject *self, void *Py_UNUSED(closure))
{
    const CallObject *c = (CallObject *)self;
    LaneObject *l;
    PyObject *out;
    size_t at = 0;

    if (enter_of(c, &l) != 0) {
        return NULL;
    }
    out = PyList_New(0);
    while (out != NULL && at < c->headers.len) {
        const char *name = (const char *)c->headers.p + at;
        const char *value = name + strlen(name) + 1;
        PyObject *pair = Py_BuildValue("(yy)", name, value);

        if (pair == NULL || PyList_Append(out, pair) != 0) {
            Py_CLEAR(out);
        }
        Py_XDECREF(pair);
        at += strlen(name) + strlen(value) + 2;
    }
    leave_of(l);
    return out;
}

static PyObject *
call_left(PyObject *self, void *Py_UNUSED(closure))
{
    const CallObject *c = (CallObject *)self;
    LaneObject *l;
    size_t left;

    if (enter_of(c, &l) != 0) {
        return NULL;
    }
    left = c->answer.len - c->taken;
    leave_of(l);
    return PyLong_FromSize_t(left);
}

static PyObject *
call_why(PyObject *self, void *Py_UNUSED(closure))
{
    const char *why = ((CallObject *)self)->why;

    return PyUnicode_DecodeUTF8(why, (Py_ssize_t)strlen(why), "replace");
}

static int
call_getbuffer(PyObject *self, Py_buffer *view, int flags)
{
    CallObject *c = (CallObject *)self;

    if (atomic_load(&c->end) == FLYING) {
        PyErr_SetString(PyExc_BufferError, "the call has not ended");
        return -1;
    }
    if (PyBuffer_FillInfo(view, self,
                          c->answer.p != NULL ? c->answer.p + c->taken : NULL,
                          (Py_ssize_t)(c->answer.len - c->taken), 1, flags)
        != 0) {
        return -1;
    }
    c->exports++;
    return 0;
}

static void
call_releasebuffer(PyObject *self, Py_buffer *view)
{
    (void)view;
    ((CallObject *)self)->exports--;
}

static void
call_dealloc(PyObject *self)
{
    CallObject *c = (CallObject *)self;
    PyTypeObject *tp = Py_TYPE(self);

    /* its lane holds it while it flies, so it does no more */
    PyMem_RawFree(c->asked);
    PyMem_RawFree(c->body.p);
    PyMem_RawFree(c->answer.p);
    PyMem_RawFree(c->headers.p);
    tp->tp_free(self);
    Py_DECREF(tp);
}

static PyMethodDef call_methods[] = {
    {"cancel", (PyCFunction)(void (*)(void))call_cancel,
     METH_METHOD | METH_FASTCALL | METH_KEYWORDS, call_cancel_doc},
    {"take", call_take, METH_NOARGS, call_take_doc},
    {NULL, NULL, 0, NULL},
};

static PyMemberDef call_members[] = {
    {"http", Py_T_INT, offsetof(CallObject, http), Py_READONLY,
     PyDoc_STR("The answer's HTTP status, 0 while none came.")},
    {"status", Py_T_INT, offsetof(CallObject, status), Py_READONLY,
     PyDoc_STR("The answer's gRPC status, -1 while none came.")},
    {"error", Py_T_UINT, offsetof(CallObject, error), Py_READONLY,
     PyDoc_STR("The HTTP/2 code the host reset it with.")},
    {NULL, 0, 0, 0, NULL},
};

static PyGetSetDef call_getset[] = {
    {"end", call_end, NULL,
     PyDoc_STR("How it stands, by the names of the module."), NULL},
    {"headers", call_headers, NULL,
     PyDoc_STR("The answer's headers so far, name and value as bytes."), NULL},
    {"left", call_left, NULL,
     PyDoc_STR("How many bytes of its answer are there and were not taken."), NULL},
    {"why", call_why, NULL,
     PyDoc_STR("What ended it, where the host's answer did not."), NULL},
    {NULL, NULL, NULL, NULL, NULL},
};

PyDoc_STRVAR(call_doc,
"A call of a Lane. Once it has ended, a buffer over the bytes of its answer\n"
"that were not taken.");

static PyType_Slot call_slots[] = {
    {Py_tp_doc, (void *)call_doc},
    {Py_tp_dealloc, call_dealloc},
    {Py_tp_methods, call_methods},
    {Py_tp_members, call_members},
    {Py_tp_getset, call_getset},
    {Py_bf_getbuffer, call_getbuffer},
    {Py_bf_releasebuffer, call_releasebuffer},
    {0, NULL},
};

static PyType_Spec call_spec = {
    .name = "kvdbclient._http2.Call",
    .basicsize = sizeof(CallObject),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE
             | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    .slots = call_slots,
};

static int
add_type(PyObject *module, PyType_Spec *spec, PyTypeObject **out)
{
    *out = (PyTypeObject *)PyType_FromModuleAndSpec(module, spec, NULL);
    return *out == NULL ? -1 : PyModule_AddType(module, *out);
}

static int
http2_exec(PyObject *module)
{
    static const struct {
        const char *name;
        int value;
    } ends[] = {
        {"FLYING", FLYING},       {"ANSWERED", ANSWERED}, {"LATE", LATE},
        {"CANCELLED", CANCELLED}, {"UNREACHED", UNREACHED}, {"LOST", LOST},
        {"RESET", RESET},
    };
    http2_state *state = PyModule_GetState(module);
    size_t i;

    if (nghttp2_session_callbacks_new(&state->back) != 0
        || nghttp2_option_new(&state->option) != 0) {
        PyErr_NoMemory();
        return -1;
    }
    nghttp2_session_callbacks_set_on_data_chunk_recv_callback(state->back,
                                                              on_data);
    nghttp2_session_callbacks_set_on_header_callback(state->back, on_header);
    nghttp2_session_callbacks_set_on_frame_recv_callback(state->back, on_frame);
    nghttp2_session_callbacks_set_on_stream_close_callback(state->back,
                                                           on_close);
    nghttp2_option_set_no_auto_window_update(state->option, 1);
#if NGHTTP2_VERSION_NUM >= 0x014300
    /* what still comes for calls given up is passed over, however much it is: nghttp2
     * would take a thousand such frames for an attack and end the connection */
    nghttp2_option_set_glitch_rate_limit(state->option, UINT64_MAX, UINT64_MAX);
#endif
    state->socket = BIO_meth_new(BIO_get_new_index() | BIO_TYPE_SOURCE_SINK,
                                 "socket");
    if (state->socket == NULL
        || BIO_meth_set_write(state->socket, socket_write) != 1
        || BIO_meth_set_read(state->socket, socket_read) != 1
        || BIO_meth_set_ctrl(state->socket, socket_ctrl) != 1
        || BIO_meth_set_create(state->socket, socket_create) != 1) {
        PyErr_NoMemory();
        return -1;
    }
    for (i = 0; i < sizeof ends / sizeof *ends; i++) {
        if (PyModule_AddIntConstant(module, ends[i].name, ends[i].value)) {
            return -1;
        }
    }
    if (add_type(module, &trust_spec, &state->trust_type) != 0
        || add_type(module, &lane_spec, &state->lane_type) != 0
        || add_type(module, &call_spec, &state->call_type) != 0) {
        return -1;
    }
    return 0;
}

static int
http2_traverse(PyObject *module, visitproc visit, void *arg)
{
    http2_state *state = PyModule_GetState(module);

    if (state != NULL) {
        Py_VISIT(state->trust_type);
        Py_VISIT(state->lane_type);
        Py_VISIT(state->call_type);
    }
    return 0;
}

static int
http2_clear(PyObject *module)
{
    http2_state *state = PyModule_GetState(module);

    if (state != NULL) {
        Py_CLEAR(state->trust_type);
        Py_CLEAR(state->lane_type);
        Py_CLEAR(state->call_type);
    }
    return 0;
}

static void
http2_free(void *module)
{
    http2_state *state = PyModule_GetState((PyObject *)module);

    if (state != NULL) {
        nghttp2_session_callbacks_del(state->back);
        nghttp2_option_del(state->option);
        BIO_meth_free(state->socket);
        state->back = NULL;
        state->option = NULL;
        state->socket = NULL;
    }
    (void)http2_clear((PyObject *)module);
}

static PyModuleDef_Slot http2_slots[] = {
    {Py_mod_exec, (void *)http2_exec},
    {Py_mod_multiple_interpreters, Py_MOD_PER_INTERPRETER_GIL_SUPPORTED},
    {0, NULL},
};

PyDoc_STRVAR(http2_doc,
"HTTP/2 calls sent and taken in by the thread that waits for them.");

static struct PyModuleDef http2_module = {
    PyModuleDef_HEAD_INIT,
    .m_name = "kvdbclient._http2",
    .m_doc = http2_doc,
    .m_size = sizeof(http2_state),
    .m_slots = http2_slots,
    .m_traverse = http2_traverse,
    .m_clear = http2_clear,
    .m_free = http2_free,
};

PyMODINIT_FUNC
PyInit__http2(void)
{
    return PyModuleDef_Init(&http2_module);
}
