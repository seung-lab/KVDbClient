/*
 * kvdbclient._rowdecode: serialized google.bigtable.v2.ReadRowsResponse
 * messages, parsed with the GIL released into rows kept in C, whose cells
 * become Python objects only when a read asks for them.
 *
 * Carry.feed follows the Bigtable client's _ReadRowsOperation:
 * chunk_stream's key order and last scanned key, then merge_rows' rules for
 * cells, split cells, resets and commits. A row still open at a message's
 * end, its split cell's pieces and the stream's last key stay in the carry
 * for the next message; a malformed message raises ValueError, leaves none
 * of its rows and has the carry refuse further ones. Carry.take moves the
 * committed rows out as Rows over one buffer of values, and Row.cut builds
 * the cells one read asks of a row.
 *
 * Field numbers, google/bigtable/v2/bigtable.proto:
 *   ReadRowsResponse: chunks 1, last_scanned_row_key 2
 *   CellChunk: row_key 1, family_name 2 (StringValue), qualifier 3
 *   (BytesValue), timestamp_micros 4, labels 5, value 6, value_size 7,
 *   reset_row 8, commit_row 9
 *   StringValue, BytesValue: value 1
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stddef.h>

#include <stdint.h>
#include <string.h>

enum { WIRE_VARINT = 0, WIRE_I64 = 1, WIRE_LEN = 2, WIRE_I32 = 5 };
enum { SRC_DATA = 0, SRC_VALS = 1, SRC_FRAME = 2 };
enum { FIRST_CAP = 64 };
/* Every value of a batch starts at a multiple of it, so one array laid over
 * them all, its rows' size dividing it, holds each value as whole rows. */
enum { ALIGN = 16 };

typedef enum {
    ST_OK = 0,
    ST_NOMEM,
    ST_TRUNCATED,
    ST_WIRE,
    ST_SCAN_ORDER,
    ST_KEY_ORDER,
    ST_NO_KEY,
    ST_NEW_KEY,
    ST_NO_FAMILY,
    ST_NO_QUALIFIER,
    ST_MID_CELL,
    ST_RESET_DATA
} status_t;

static const char *const status_text[] = {
    "",
    "out of memory",
    "truncated field",
    "group, unknown wire type or field number 0",
    "last scanned out of order",
    "row keys should be strictly increasing",
    "first row chunk is missing key",
    "unexpected new row key",
    "missing family",
    "new family without qualifier",
    "family, qualifier, timestamp, labels or row key changed mid cell",
    "reset row with data",
};

typedef struct {
    const uint8_t *p;
    Py_ssize_t len;
} span_t;

typedef struct {
    uint8_t *p;
    Py_ssize_t len;
    Py_ssize_t cap;
} buf_t;

/* A column's family and qualifier, in the carry's names. */
typedef struct {
    Py_ssize_t fam_off;
    Py_ssize_t fam_len;
    Py_ssize_t qual_off;
    Py_ssize_t qual_len;
} column_t;

/* A cell and where its value lies: of the open row, in the message or in
 * vals; of a committed one, in ovals, as a zstd frame or not; of a batch, in
 * the batch's values. col is its column's place in the carry's cols. */
typedef struct {
    int64_t ts;
    Py_ssize_t off;
    Py_ssize_t len;
    Py_ssize_t col;
    int src;
} cell_t;

typedef struct {
    Py_ssize_t key_off;
    Py_ssize_t key_len;
    Py_ssize_t end;  /* one past its last cell in the output */
} row_t;

typedef struct {
    span_t key;
    span_t fam;
    span_t qual;
    span_t value;
    int64_t ts;
    int32_t value_size;
    int has_fam;
    int has_qual;
    int reset;
    int commit;
    Py_ssize_t n_labels;
} chunk_t;

/* chunk_stream's current key, kept for one response. */
typedef struct {
    const uint8_t *base;
    span_t cur;
    int cur_set;
} call_t;

typedef struct {
    PyObject_HEAD
    column_t *cols;
    Py_ssize_t n_cols;
    Py_ssize_t cap_cols;
    buf_t names;
    /* the open row */
    int in_row;
    int in_split;
    int key_in_data;
    span_t row_key;
    buf_t key;
    Py_ssize_t cur_col;
    cell_t *cells;
    Py_ssize_t n_cells;
    Py_ssize_t cap_cells;
    buf_t vals;
    buf_t spare;
    buf_t join;
    buf_t labels;
    buf_t split_labels;
    int64_t split_ts;
    /* chunk_stream's last yielded row key */
    int last_set;
    int last_in_data;
    span_t last;
    buf_t last_buf;
    /* the rows committed since the last take */
    cell_t *ocells;
    Py_ssize_t n_ocells;
    Py_ssize_t cap_ocells;
    row_t *orows;
    Py_ssize_t n_orows;
    Py_ssize_t cap_orows;
    buf_t okeys;
    buf_t ovals;
    int busy;
    int broken;
} CarryObject;

typedef struct {
    PyTypeObject *carry_type;
    PyTypeObject *batch_type;
    PyTypeObject *row_type;
} rowdecode_state;

/* items, grown to hold need of size bytes each; NULL when that fails. */
static void *
grow(void *items, Py_ssize_t *cap, Py_ssize_t need, size_t size)
{
    Py_ssize_t n;
    void *p;

    if (need <= *cap) {
        return items;
    }
    n = *cap > 0 ? *cap : FIRST_CAP;
    while (n < need) {
        if (n > PY_SSIZE_T_MAX / 2) {
            return NULL;
        }
        n *= 2;
    }
    if ((size_t)n > (size_t)PY_SSIZE_T_MAX / size) {
        return NULL;
    }
    p = PyMem_RawRealloc(items, (size_t)n * size);
    if (p == NULL) {
        return NULL;
    }
    *cap = n;
    return p;
}

static int
buf_init(buf_t *b)
{
    b->p = PyMem_RawMalloc(FIRST_CAP);
    b->len = 0;
    b->cap = b->p != NULL ? FIRST_CAP : 0;
    return b->p != NULL ? 0 : -1;
}

static int
buf_put(buf_t *b, const uint8_t *s, Py_ssize_t n)
{
    uint8_t *p;

    if (n == 0) {
        return 0;
    }
    if (n > PY_SSIZE_T_MAX - b->len) {
        return -1;
    }
    p = grow(b->p, &b->cap, b->len + n, 1);
    if (p == NULL) {
        return -1;
    }
    b->p = p;
    memcpy(b->p + b->len, s, (size_t)n);
    b->len += n;
    return 0;
}

static Py_ssize_t
aligned(Py_ssize_t n)
{
    return (n + ALIGN - 1) / ALIGN * ALIGN;
}

static int
span_eq(span_t a, span_t b)
{
    return a.len == b.len
           && (a.len == 0 || memcmp(a.p, b.p, (size_t)a.len) == 0);
}

/* Bytes order, as Python compares bytes. */
static int
span_cmp(span_t a, span_t b)
{
    Py_ssize_t n = a.len < b.len ? a.len : b.len;
    int c = n > 0 ? memcmp(a.p, b.p, (size_t)n) : 0;

    if (c != 0) {
        return c;
    }
    return (a.len > b.len) - (a.len < b.len);
}

static int64_t
to_int64(uint64_t v)
{
    if (v <= (uint64_t)INT64_MAX) {
        return (int64_t)v;
    }
    return -(int64_t)(~v) - 1;
}

static int32_t
to_int32(uint64_t v)
{
    uint32_t low = (uint32_t)(v & 0xffffffffu);

    if (low <= (uint32_t)INT32_MAX) {
        return (int32_t)low;
    }
    return -(int32_t)(~low) - 1;
}

/* A varint of at most ten bytes. */
static int
read_varint(const uint8_t **s, const uint8_t *e, uint64_t *out)
{
    uint64_t v = 0;
    int shift;

    for (shift = 0; shift < 70; shift += 7) {
        uint8_t b;

        if (*s == e) {
            return -1;
        }
        b = *(*s)++;
        v |= (uint64_t)(b & 0x7f) << shift;
        if ((b & 0x80) == 0) {
            *out = v;
            return 0;
        }
    }
    return -1;
}

static int
read_len(const uint8_t **s, const uint8_t *e, span_t *d)
{
    uint64_t n;

    if (read_varint(s, e, &n) != 0 || n > (uint64_t)(e - *s)) {
        return -1;
    }
    d->p = *s;
    d->len = (Py_ssize_t)n;
    *s += n;
    return 0;
}

static status_t
read_tag(const uint8_t **s, const uint8_t *e, uint32_t *field, int *wire)
{
    uint64_t tag;

    if (read_varint(s, e, &tag) != 0) {
        return ST_TRUNCATED;
    }
    if ((tag >> 3) == 0 || (tag >> 3) > 0x1fffffff) {
        return ST_WIRE;
    }
    *field = (uint32_t)(tag >> 3);
    *wire = (int)(tag & 7);
    return ST_OK;
}

/* An unknown field, by its wire type; groups are refused. */
static status_t
skip_field(const uint8_t **s, const uint8_t *e, int wire)
{
    uint64_t v;
    span_t d;

    switch (wire) {
    case WIRE_VARINT:
        return read_varint(s, e, &v) != 0 ? ST_TRUNCATED : ST_OK;
    case WIRE_I64:
        if (e - *s < 8) {
            return ST_TRUNCATED;
        }
        *s += 8;
        return ST_OK;
    case WIRE_LEN:
        return read_len(s, e, &d) != 0 ? ST_TRUNCATED : ST_OK;
    case WIRE_I32:
        if (e - *s < 4) {
            return ST_TRUNCATED;
        }
        *s += 4;
        return ST_OK;
    default:
        return ST_WIRE;
    }
}

/* A StringValue's or BytesValue's value; an occurrence without one keeps the
 * value an earlier occurrence set, as protobuf merges them. */
static status_t
read_wrapper(span_t d, span_t *value)
{
    const uint8_t *s = d.p;
    const uint8_t *e = d.p + d.len;

    while (s < e) {
        uint32_t field;
        int wire;
        status_t rc = read_tag(&s, e, &field, &wire);

        if (rc != ST_OK) {
            return rc;
        }
        if (field == 1 && wire == WIRE_LEN) {
            if (read_len(&s, e, value) != 0) {
                return ST_TRUNCATED;
            }
        }
        else {
            rc = skip_field(&s, e, wire);
            if (rc != ST_OK) {
                return rc;
            }
        }
    }
    return ST_OK;
}

/* A chunk's labels, each its length then its bytes, so two chunks' labels
 * are equal when these bytes are. */
static int
put_label(buf_t *b, span_t label)
{
    return buf_put(b, (const uint8_t *)&label.len, sizeof label.len) != 0
           || buf_put(b, label.p, label.len) != 0;
}

static status_t
read_chunk(CarryObject *st, span_t d, chunk_t *c)
{
    const uint8_t *s = d.p;
    const uint8_t *e = d.p + d.len;

    memset(c, 0, sizeof *c);
    c->key.p = c->fam.p = c->qual.p = c->value.p = d.p;
    st->labels.len = 0;
    while (s < e) {
        uint32_t field;
        int wire;
        span_t f;
        uint64_t v;
        status_t rc = read_tag(&s, e, &field, &wire);

        if (rc != ST_OK) {
            return rc;
        }
        if (wire == WIRE_LEN) {
            if (read_len(&s, e, &f) != 0) {
                return ST_TRUNCATED;
            }
            switch (field) {
            case 1:
                c->key = f;
                break;
            case 2:
                c->has_fam = 1;
                rc = read_wrapper(f, &c->fam);
                break;
            case 3:
                c->has_qual = 1;
                rc = read_wrapper(f, &c->qual);
                break;
            case 5:
                c->n_labels++;
                rc = put_label(&st->labels, f) != 0 ? ST_NOMEM : ST_OK;
                break;
            case 6:
                c->value = f;
                break;
            default:
                break;
            }
            if (rc != ST_OK) {
                return rc;
            }
        }
        else if (wire == WIRE_VARINT) {
            if (read_varint(&s, e, &v) != 0) {
                return ST_TRUNCATED;
            }
            switch (field) {
            case 4:
                c->ts = to_int64(v);
                break;
            case 7:
                c->value_size = to_int32(v);
                break;
            case 8:
                c->reset = v != 0;
                break;
            case 9:
                c->commit = v != 0;
                break;
            default:
                break;
            }
        }
        else {
            rc = skip_field(&s, e, wire);
            if (rc != ST_OK) {
                return rc;
            }
        }
    }
    return ST_OK;
}

static span_t
names_span(const CarryObject *st, Py_ssize_t off, Py_ssize_t len)
{
    span_t s;

    s.p = st->names.p + off;
    s.len = len;
    return s;
}

/* The current column becomes (fam, qual), or (the current family, qual). */
static status_t
set_column(CarryObject *st, span_t fam, int same_family, span_t qual)
{
    Py_ssize_t i;
    Py_ssize_t fam_off = 0;
    column_t *cols;
    column_t *c;

    if (same_family) {
        fam_off = st->cols[st->cur_col].fam_off;
        fam = names_span(st, fam_off, st->cols[st->cur_col].fam_len);
    }
    for (i = 0; i < st->n_cols; i++) {
        c = &st->cols[i];
        if (span_eq(names_span(st, c->qual_off, c->qual_len), qual)
            && span_eq(names_span(st, c->fam_off, c->fam_len), fam)) {
            st->cur_col = i;
            return ST_OK;
        }
    }
    cols = grow(st->cols, &st->cap_cols, st->n_cols + 1, sizeof *cols);
    if (cols == NULL) {
        return ST_NOMEM;
    }
    st->cols = cols;
    c = &cols[st->n_cols];
    c->fam_len = fam.len;
    if (same_family) {
        c->fam_off = fam_off;
    }
    else {
        c->fam_off = st->names.len;
        if (buf_put(&st->names, fam.p, fam.len) != 0) {
            return ST_NOMEM;
        }
    }
    c->qual_off = st->names.len;
    c->qual_len = qual.len;
    if (buf_put(&st->names, qual.p, qual.len) != 0) {
        return ST_NOMEM;
    }
    st->cur_col = st->n_cols++;
    return ST_OK;
}

static status_t
add_cell(CarryObject *st, int64_t ts, int src, Py_ssize_t off,
         Py_ssize_t len)
{
    cell_t *cells = grow(st->cells, &st->cap_cells, st->n_cells + 1,
                         sizeof *cells);

    if (cells == NULL) {
        return ST_NOMEM;
    }
    st->cells = cells;
    cells[st->n_cells].ts = ts;
    cells[st->n_cells].off = off;
    cells[st->n_cells].len = len;
    cells[st->n_cells].col = st->cur_col;
    cells[st->n_cells].src = src;
    st->n_cells++;
    return ST_OK;
}

/* The open row goes to the output: its key, its cells, their values. */
static status_t
commit_row(CarryObject *st, const call_t *x)
{
    Py_ssize_t i;
    row_t *rows;
    cell_t *out;

    rows = grow(st->orows, &st->cap_orows, st->n_orows + 1, sizeof *rows);
    if (rows == NULL) {
        return ST_NOMEM;
    }
    st->orows = rows;
    out = grow(st->ocells, &st->cap_ocells, st->n_ocells + st->n_cells,
               sizeof *out);
    if (out == NULL) {
        return ST_NOMEM;
    }
    st->ocells = out;
    rows[st->n_orows].key_off = st->okeys.len;
    rows[st->n_orows].key_len = st->row_key.len;
    if (buf_put(&st->okeys, st->row_key.p, st->row_key.len) != 0) {
        return ST_NOMEM;
    }
    for (i = 0; i < st->n_cells; i++) {
        cell_t c = st->cells[i];
        const uint8_t *v = c.src == SRC_DATA ? x->base + c.off
                                             : st->vals.p + c.off;

        c.off = st->ovals.len;
        if (buf_put(&st->ovals, v, c.len) != 0) {
            return ST_NOMEM;
        }
        out[st->n_ocells++] = c;
    }
    rows[st->n_orows].end = st->n_ocells;
    st->n_orows++;
    st->in_row = 0;
    st->n_cells = 0;
    st->vals.len = 0;
    return ST_OK;
}

/* merge_rows' reset: a chunk carrying nothing else drops the open row. */
static status_t
drop_row(CarryObject *st, const chunk_t *c)
{
    if (c->key.len > 0 || c->has_fam || c->has_qual || c->ts != 0
        || c->n_labels > 0 || c->value.len > 0) {
        return ST_RESET_DATA;
    }
    st->in_row = 0;
    st->in_split = 0;
    st->n_cells = 0;
    st->vals.len = 0;
    st->join.len = 0;
    return ST_OK;
}

/* A chunk opening a cell: its column, then the whole cell or its first
 * piece. A piece's commit_row is not read, as merge_rows reads none. */
static status_t
start_cell(CarryObject *st, const call_t *x, const chunk_t *c)
{
    status_t rc = ST_OK;

    if (c->reset) {
        return drop_row(st, c);
    }
    if (c->key.len > 0 && !span_eq(c->key, st->row_key)) {
        return ST_NEW_KEY;
    }
    if (c->has_fam && c->fam.len > 0) {
        if (!c->has_qual) {
            return ST_NO_QUALIFIER;
        }
        rc = set_column(st, c->fam, 0, c->qual);
    }
    else if (st->cur_col < 0) {
        return ST_NO_FAMILY;
    }
    else if (c->has_qual) {
        rc = set_column(st, c->fam, 1, c->qual);
    }
    if (rc != ST_OK) {
        return rc;
    }
    if (c->value_size > 0) {
        st->in_split = 1;
        st->split_ts = c->ts;
        st->split_labels.len = 0;
        st->join.len = 0;
        if (buf_put(&st->split_labels, st->labels.p, st->labels.len) != 0
            || buf_put(&st->join, c->value.p, c->value.len) != 0) {
            return ST_NOMEM;
        }
        return ST_OK;
    }
    rc = add_cell(st, c->ts, SRC_DATA, c->value.p - x->base, c->value.len);
    if (rc != ST_OK) {
        return rc;
    }
    return c->commit ? commit_row(st, x) : ST_OK;
}

/* A later piece of a split cell; the last one, value_size 0, ends it. */
static status_t
continue_cell(CarryObject *st, const call_t *x, const chunk_t *c)
{
    const column_t *col = &st->cols[st->cur_col];
    Py_ssize_t off;
    Py_ssize_t len;
    status_t rc;

    if ((c->has_fam
         && !span_eq(c->fam, names_span(st, col->fam_off, col->fam_len)))
        || (c->has_qual
            && !span_eq(c->qual,
                        names_span(st, col->qual_off, col->qual_len)))
        || (c->ts != 0 && c->ts != st->split_ts)
        || (c->n_labels > 0
            && !(st->labels.len == st->split_labels.len
                 && memcmp(st->labels.p, st->split_labels.p,
                           (size_t)st->labels.len) == 0))
        || (c->key.len > 0 && !span_eq(c->key, st->row_key))) {
        return ST_MID_CELL;
    }
    if (c->reset) {
        return drop_row(st, c);
    }
    if (buf_put(&st->join, c->value.p, c->value.len) != 0) {
        return ST_NOMEM;
    }
    if (c->value_size > 0) {
        return ST_OK;
    }
    st->in_split = 0;
    off = st->vals.len;
    len = st->join.len;
    st->join.len = 0;
    if (buf_put(&st->vals, st->join.p, len) != 0) {
        return ST_NOMEM;
    }
    rc = add_cell(st, st->split_ts, SRC_VALS, off, len);
    if (rc != ST_OK) {
        return rc;
    }
    return c->commit ? commit_row(st, x) : ST_OK;
}

static status_t
take_chunk(CarryObject *st, call_t *x, const chunk_t *c)
{
    status_t rc;

    /* chunk_stream: the first chunk of a response, or after a commit or a
     * reset, comes after the last yielded key when that key is not empty */
    if (!x->cur_set) {
        x->cur = c->key;
        x->cur_set = 1;
        if (st->last_set && st->last.len > 0
            && span_cmp(x->cur, st->last) <= 0) {
            return ST_KEY_ORDER;
        }
    }
    if (!st->in_row) {
        if (c->key.len == 0) {
            return ST_NO_KEY;
        }
        st->in_row = 1;
        st->row_key = c->key;
        st->key_in_data = 1;
        st->cur_col = -1;
        st->n_cells = 0;
        st->vals.len = 0;
    }
    rc = st->in_split ? continue_cell(st, x, c) : start_cell(st, x, c);
    if (rc != ST_OK) {
        return rc;
    }
    if (c->reset) {
        x->cur_set = 0;
    }
    else if (c->commit) {
        st->last = x->cur;
        st->last_set = 1;
        st->last_in_data = 1;
        x->cur_set = 0;
    }
    return ST_OK;
}

static status_t
parse_response(CarryObject *st, const uint8_t *base, Py_ssize_t n)
{
    const uint8_t *s = base;
    const uint8_t *e = base + n;
    span_t scanned = {base, 0};
    span_t d;
    call_t x = {base, {base, 0}, 0};
    chunk_t c;
    uint32_t field;
    int wire;
    status_t rc;

    /* chunk_stream reads the last scanned key before the chunks */
    while (s < e) {
        rc = read_tag(&s, e, &field, &wire);
        if (rc != ST_OK) {
            return rc;
        }
        if (wire == WIRE_LEN) {
            if (read_len(&s, e, &d) != 0) {
                return ST_TRUNCATED;
            }
            if (field == 2) {
                scanned = d;
            }
        }
        else {
            rc = skip_field(&s, e, wire);
            if (rc != ST_OK) {
                return rc;
            }
        }
    }
    if (scanned.len > 0) {
        if (st->last_set && span_cmp(scanned, st->last) <= 0) {
            return ST_SCAN_ORDER;
        }
        st->last = scanned;
        st->last_set = 1;
        st->last_in_data = 1;
    }
    for (s = base; s < e;) {
        rc = read_tag(&s, e, &field, &wire);
        if (rc != ST_OK) {
            return rc;
        }
        if (field != 1 || wire != WIRE_LEN) {
            rc = skip_field(&s, e, wire);
        }
        else if (read_len(&s, e, &d) != 0) {
            rc = ST_TRUNCATED;
        }
        else {
            rc = read_chunk(st, d, &c);
            if (rc == ST_OK) {
                rc = take_chunk(st, &x, &c);
            }
        }
        if (rc != ST_OK) {
            return rc;
        }
    }
    return ST_OK;
}

/* The open row's key and values, and the last key, copied out of the
 * response so the next one can read them. */
static status_t
keep_open(CarryObject *st, const uint8_t *base)
{
    Py_ssize_t i;
    buf_t t;

    if (st->in_row) {
        if (st->key_in_data) {
            st->key.len = 0;
            if (buf_put(&st->key, st->row_key.p, st->row_key.len) != 0) {
                return ST_NOMEM;
            }
            st->row_key.p = st->key.p;
            st->key_in_data = 0;
        }
        st->spare.len = 0;
        for (i = 0; i < st->n_cells; i++) {
            cell_t *c = &st->cells[i];
            const uint8_t *v = c->src == SRC_DATA ? base + c->off
                                                  : st->vals.p + c->off;

            c->off = st->spare.len;
            c->src = SRC_VALS;
            if (buf_put(&st->spare, v, c->len) != 0) {
                return ST_NOMEM;
            }
        }
        t = st->vals;
        st->vals = st->spare;
        st->spare = t;
    }
    if (st->last_set && st->last_in_data) {
        st->last_buf.len = 0;
        if (buf_put(&st->last_buf, st->last.p, st->last.len) != 0) {
            return ST_NOMEM;
        }
        st->last.p = st->last_buf.p;
        st->last_in_data = 0;
    }
    return ST_OK;
}

/* What a refused message leaves: nothing of its own. */
typedef struct {
    Py_ssize_t rows;
    Py_ssize_t cells;
    Py_ssize_t keys;
    Py_ssize_t values;
    int last_set;
} mark_t;

static status_t
run(CarryObject *st, const uint8_t *base, Py_ssize_t n)
{
    const mark_t was = {st->n_orows, st->n_ocells, st->okeys.len,
                        st->ovals.len, st->last_set};
    status_t rc = parse_response(st, base, n);

    if (rc == ST_OK) {
        rc = keep_open(st, base);
    }
    if (rc != ST_OK) {
        st->n_orows = was.rows;
        st->n_ocells = was.cells;
        st->okeys.len = was.keys;
        st->ovals.len = was.values;
        st->last.p = st->last_buf.p;
        st->last.len = st->last_buf.len;
        st->last_set = was.last_set;
        st->last_in_data = 0;
    }
    return rc;
}

static int
refuse_busy(const CarryObject *st)
{
    if (st->busy) {
        PyErr_SetString(PyExc_RuntimeError,
                        "carry is being fed or taken from already");
    }
    return st->busy;
}

PyDoc_STRVAR(feed_doc,
"feed(data)\n"
"--\n"
"\n"
"Parses one serialized ReadRowsResponse, the GIL released, after the ones\n"
"fed before it; the rows it commits wait for take.\n"
"Raises ValueError on a malformed one, keeping none of its rows, and on\n"
"every one after it.");

static PyObject *
carry_feed(PyObject *self, PyObject *data)
{
    CarryObject *st = (CarryObject *)self;
    const uint8_t *base;
    Py_ssize_t n;
    status_t rc;

    if (!PyBytes_Check(data)) {
        PyErr_SetString(PyExc_TypeError, "data must be bytes");
        return NULL;
    }
    if (refuse_busy(st)) {
        return NULL;
    }
    if (st->broken) {
        PyErr_SetString(PyExc_ValueError,
                        "an earlier response of this carry failed");
        return NULL;
    }
    st->busy = 1;
    Py_INCREF(data);
    base = (const uint8_t *)PyBytes_AS_STRING(data);
    n = PyBytes_GET_SIZE(data);
    Py_BEGIN_ALLOW_THREADS
    rc = run(st, base, n);
    Py_END_ALLOW_THREADS
    Py_DECREF(data);
    st->busy = 0;
    if (rc != ST_OK) {
        st->broken = 1;
        if (rc == ST_NOMEM) {
            return PyErr_NoMemory();
        }
        PyErr_Format(PyExc_ValueError, "malformed ReadRowsResponse: %s",
                     status_text[rc]);
        return NULL;
    }
    Py_RETURN_NONE;
}

/* How a column's values are read: the tuple column_of gave for it, and the
 * tuple's own (attribute, read, frame, over, stride, single). */
typedef struct {
    PyObject *of;       /* owned; NULL while no cell of the batch is its own */
    PyObject *attribute;
    PyObject *read;
    PyObject *frame;    /* NULL for a column storing no frame */
    PyObject *base;     /* owned: over(values), NULL for a value read alone */
    Py_ssize_t stride;  /* bytes of one row of base */
    int single;
} plan_t;

/* What the rows of one take share. Nothing it holds, columns, a class, a
 * function and plain values, holds a row, so no cycle passes through it. */
typedef struct {
    PyObject_HEAD
    plan_t *plans;  /* by column id */
    Py_ssize_t n_plans;
    cell_t *cells;
    PyObject *values;  /* bytes, each value at a multiple of ALIGN */
    PyObject *cell;
    PyObject *stamp;
    PyObject *stamps;  /* a dict: microseconds, and what stamp gave for them */
    Py_ssize_t versions;  /* the newest cells of a column asked, 0 for every one */
    int64_t last_ts;
    PyObject *last_stamp;  /* borrowed from stamps: last_ts's */
} BatchObject;

typedef struct {
    PyObject_HEAD
    BatchObject *batch;
    Py_ssize_t first;
    Py_ssize_t end;
} RowObject;

static void
batch_dealloc(PyObject *self)
{
    BatchObject *b = (BatchObject *)self;
    PyTypeObject *tp = Py_TYPE(self);
    Py_ssize_t i;

    for (i = 0; i < b->n_plans; i++) {
        Py_XDECREF(b->plans[i].of);
        Py_XDECREF(b->plans[i].base);
    }
    PyMem_Free(b->plans);
    PyMem_RawFree(b->cells);
    Py_XDECREF(b->values);
    Py_XDECREF(b->cell);
    Py_XDECREF(b->stamp);
    Py_XDECREF(b->stamps);
    tp->tp_free(self);
    Py_DECREF(tp);
}

static int
describe(plan_t *p, const CarryObject *st, const column_t *c,
         PyObject *column_of)
{
    PyObject *of = PyObject_CallFunction(
        column_of, "s#y#", (const char *)st->names.p + c->fam_off, c->fam_len,
        (const char *)st->names.p + c->qual_off, c->qual_len);

    if (of == NULL) {
        return -1;
    }
    p->of = of;
    if (!PyTuple_Check(of) || PyTuple_GET_SIZE(of) != 6) {
        PyErr_SetString(PyExc_TypeError, "a column is a tuple of six");
        return -1;
    }
    p->attribute = PyTuple_GET_ITEM(of, 0);
    p->read = PyTuple_GET_ITEM(of, 1);
    p->frame = PyTuple_GET_ITEM(of, 2);
    if (p->frame == Py_None) {
        p->frame = NULL;
    }
    else if (!PyBytes_Check(p->frame)) {
        PyErr_SetString(PyExc_TypeError, "a frame opens with bytes or None");
        return -1;
    }
    p->stride = PyLong_AsSsize_t(PyTuple_GET_ITEM(of, 4));
    p->single = PyObject_IsTrue(PyTuple_GET_ITEM(of, 5));
    return PyErr_Occurred() ? -1 : 0;
}

static int
opens_frame(const plan_t *p, const uint8_t *value, Py_ssize_t len)
{
    return p->frame != NULL && len >= PyBytes_GET_SIZE(p->frame)
           && memcmp(value, PyBytes_AS_STRING(p->frame),
                     (size_t)PyBytes_GET_SIZE(p->frame)) == 0;
}

/* The content of each of the n frames among cells, in order, as buffers the
 * caller releases; NULL, with an error set, when that fails. */
static Py_buffer *
frame_contents(const CarryObject *st, const cell_t *cells, Py_ssize_t n_cells,
               Py_ssize_t n, PyObject *contents)
{
    PyObject *stored = PyBytes_FromStringAndSize((const char *)st->ovals.p,
                                                 st->ovals.len);
    PyObject *where = PyBytes_FromStringAndSize(
        NULL, n * 2 * (Py_ssize_t)sizeof(uint64_t));
    Py_buffer *views = PyMem_Calloc((size_t)n, sizeof *views);
    PyObject *got = NULL;
    uint64_t span[2];
    Py_ssize_t i;
    Py_ssize_t k = 0;

    if (stored == NULL || where == NULL || views == NULL) {
        PyErr_NoMemory();
        goto fail;
    }
    for (i = 0; i < n_cells; i++) {
        if (cells[i].src == SRC_FRAME) {
            span[0] = (uint64_t)cells[i].off;
            span[1] = (uint64_t)cells[i].len;
            memcpy(PyBytes_AS_STRING(where) + k++ * (Py_ssize_t)sizeof span,
                   span, sizeof span);
        }
    }
    got = PyObject_CallFunctionObjArgs(contents, stored, where, NULL);
    for (k = 0; got != NULL && k < n; k++) {
        PyObject *item = PySequence_GetItem(got, k);
        int failed = item == NULL
                     || PyObject_GetBuffer(item, &views[k], PyBUF_SIMPLE) != 0;

        Py_XDECREF(item);
        if (failed) {
            Py_CLEAR(got);
        }
    }
    if (got != NULL) {
        Py_DECREF(got);
        Py_DECREF(where);
        Py_DECREF(stored);
        return views;
    }
fail:
    for (k = 0; views != NULL && k < n; k++) {
        PyBuffer_Release(&views[k]);
    }
    PyMem_Free(views);
    Py_XDECREF(where);
    Py_XDECREF(stored);
    return NULL;
}

/* b->values made of every cell's value, a frame's content in the frame's
 * place, each at a multiple of ALIGN with zeros after it; the cells then
 * point into it. */
static int
lay_out(BatchObject *b, const CarryObject *st, Py_ssize_t n_cells,
        PyObject *contents)
{
    Py_buffer *views = NULL;
    Py_ssize_t n_frames = 0;
    Py_ssize_t total = 0;
    Py_ssize_t i;
    Py_ssize_t k;
    char *to;

    for (i = 0; i < n_cells; i++) {
        cell_t *c = &b->cells[i];

        c->src = SRC_VALS;
        if (opens_frame(&b->plans[c->col], st->ovals.p + c->off, c->len)) {
            c->src = SRC_FRAME;
            n_frames++;
        }
    }
    if (n_frames > 0) {
        views = frame_contents(st, b->cells, n_cells, n_frames, contents);
        if (views == NULL) {
            return -1;
        }
    }
    for (i = 0, k = 0; i < n_cells; i++) {
        const cell_t *c = &b->cells[i];

        total += aligned(c->src == SRC_FRAME ? views[k++].len : c->len);
    }
    /* never empty: an array cannot be laid over no bytes */
    b->values = PyBytes_FromStringAndSize(NULL, total > 0 ? total : ALIGN);
    if (b->values != NULL) {
        to = PyBytes_AS_STRING(b->values);
        memset(to, 0, (size_t)PyBytes_GET_SIZE(b->values));
        for (i = 0, k = 0, total = 0; i < n_cells; i++) {
            cell_t *c = &b->cells[i];
            const void *from = st->ovals.p + c->off;

            if (c->src == SRC_FRAME) {
                from = views[k].buf;
                c->len = views[k++].len;
            }
            c->off = total;
            if (c->len > 0) {
                memcpy(to + total, from, (size_t)c->len);
            }
            total += aligned(c->len);
        }
    }
    for (k = 0; k < n_frames; k++) {
        PyBuffer_Release(&views[k]);
    }
    PyMem_Free(views);
    return b->values == NULL ? -1 : 0;
}

/* The batch of st's rows waiting, whose cells it takes. */
static BatchObject *
batch_of(rowdecode_state *state, CarryObject *st, PyObject *column_of,
         PyObject *contents, PyObject *cell, PyObject *stamp,
         Py_ssize_t versions)
{
    const Py_ssize_t n_cells = st->n_ocells;
    BatchObject *b = (BatchObject *)state->batch_type->tp_alloc(
        state->batch_type, 0);
    Py_ssize_t i;

    if (b == NULL) {
        return NULL;
    }
    b->cells = st->ocells;
    st->ocells = NULL;
    st->cap_ocells = 0;
    st->n_ocells = 0;
    b->cell = Py_NewRef(cell);
    b->stamp = Py_NewRef(stamp);
    b->stamps = PyDict_New();
    b->versions = versions;
    b->plans = PyMem_Calloc((size_t)st->n_cols + 1, sizeof *b->plans);
    if (b->stamps == NULL || b->plans == NULL) {
        PyErr_NoMemory();
        goto fail;
    }
    b->n_plans = st->n_cols;
    for (i = 0; i < n_cells; i++) {
        const Py_ssize_t col = b->cells[i].col;

        if (b->plans[col].of == NULL
            && describe(&b->plans[col], st, &st->cols[col], column_of) != 0) {
            goto fail;
        }
    }
    if (lay_out(b, st, n_cells, contents) != 0) {
        goto fail;
    }
    for (i = 0; i < b->n_plans; i++) {
        plan_t *p = &b->plans[i];
        PyObject *over = p->of == NULL ? Py_None : PyTuple_GET_ITEM(p->of, 3);

        if (over != Py_None && p->stride > 0 && ALIGN % p->stride == 0) {
            p->base = PyObject_CallOneArg(over, b->values);
            if (p->base == NULL) {
                goto fail;
            }
        }
    }
    return b;
fail:
    Py_DECREF(b);
    return NULL;
}

PyDoc_STRVAR(take_doc,
"take(column_of, contents, cell, stamp, versions)\n"
"--\n"
"\n"
"The rows committed since the last take, as their keys and their Rows.\n"
"column_of(family, qualifier) gives a column's (attribute, read, frame,\n"
"over, stride, single), whose values are read one by one when over is None;\n"
"contents(values, segments), the content of each zstd frame of values,\n"
"whose offsets and lengths segments packs as native uint64; a Row makes\n"
"cell(value, stamp(microseconds)) of each cell asked; versions is how many\n"
"of each column's newest cells storage was asked for, 0 for every one.");

static PyObject *
carry_take(PyObject *self, PyTypeObject *defining, PyObject *const *args,
           Py_ssize_t nargs, PyObject *kwnames)
{
    CarryObject *st = (CarryObject *)self;
    rowdecode_state *state = PyType_GetModuleState(defining);
    BatchObject *b;
    PyObject *keys;
    PyObject *rows;
    PyObject *out = NULL;
    Py_ssize_t versions;
    Py_ssize_t i;
    Py_ssize_t first = 0;

    if (nargs != 5 || kwnames != NULL) {
        PyErr_SetString(PyExc_TypeError, "take() takes column_of, contents, "
                                         "cell, stamp and versions");
        return NULL;
    }
    versions = PyLong_AsSsize_t(args[4]);
    if (versions == -1 && PyErr_Occurred()) {
        return NULL;
    }
    if (refuse_busy(st)) {
        return NULL;
    }
    st->busy = 1;  /* the calls below run Python, which may let go of the GIL */
    keys = PyList_New(st->n_orows);
    rows = PyList_New(st->n_orows);
    b = batch_of(state, st, args[0], args[1], args[2], args[3], versions);
    if (keys == NULL || rows == NULL || b == NULL) {
        goto done;
    }
    for (i = 0; i < st->n_orows; i++) {
        const row_t *r = &st->orows[i];
        PyObject *key = PyBytes_FromStringAndSize(
            (const char *)st->okeys.p + r->key_off, r->key_len);
        RowObject *row = (RowObject *)state->row_type->tp_alloc(
            state->row_type, 0);

        if (row != NULL) {
            row->batch = (BatchObject *)Py_NewRef((PyObject *)b);
            row->first = first;
            row->end = first = r->end;
        }
        PyList_SET_ITEM(keys, i, key);
        PyList_SET_ITEM(rows, i, (PyObject *)row);
        if (key == NULL || row == NULL) {
            goto done;
        }
    }
    out = PyTuple_Pack(2, keys, rows);
done:
    st->busy = 0;
    st->n_orows = 0;
    st->okeys.len = 0;
    st->ovals.len = 0;
    Py_XDECREF(keys);
    Py_XDECREF(rows);
    Py_XDECREF((PyObject *)b);
    return out;
}

/* What stamp gives for ts, asked once a batch; borrowed. */
static PyObject *
stamp_of(BatchObject *b, int64_t ts)
{
    PyObject *micros;
    PyObject *stamp;

    if (b->last_stamp != NULL && b->last_ts == ts) {
        return b->last_stamp;
    }
    micros = PyLong_FromLongLong(ts);
    if (micros == NULL) {
        return NULL;
    }
    stamp = PyDict_GetItemWithError(b->stamps, micros);
    if (stamp == NULL && !PyErr_Occurred()) {
        stamp = PyObject_CallOneArg(b->stamp, micros);
        if (stamp != NULL) {
            int failed = PyDict_SetItem(b->stamps, micros, stamp);

            Py_DECREF(stamp);  /* the dict holds it */
            stamp = failed ? NULL : stamp;
        }
    }
    Py_DECREF(micros);
    if (stamp != NULL) {
        b->last_ts = ts;
        b->last_stamp = stamp;
    }
    return stamp;
}

static PyObject *
value_of(const BatchObject *b, const cell_t *c)
{
    const plan_t *p = &b->plans[c->col];
    PyObject *raw;
    PyObject *value;

    if (p->base != NULL && c->len % p->stride == 0) {
        const Py_ssize_t at = c->off / p->stride;

        if (!p->single) {
            return PySequence_GetSlice(p->base, at, at + c->len / p->stride);
        }
        if (c->len == p->stride) {
            return PySequence_GetItem(p->base, at);
        }
    }
    raw = PyBytes_FromStringAndSize(PyBytes_AS_STRING(b->values) + c->off,
                                    c->len);
    if (raw == NULL) {
        return NULL;
    }
    value = PyObject_CallOneArg(p->read, raw);
    Py_DECREF(raw);
    return value;
}

static PyObject *
cell_of(BatchObject *b, const cell_t *c)
{
    PyObject *args[3] = {NULL, value_of(b, c), NULL};
    PyObject *cell = NULL;

    if (args[1] == NULL) {
        return NULL;
    }
    args[2] = stamp_of(b, c->ts);
    if (args[2] != NULL) {
        cell = PyObject_Vectorcall(b->cell, args + 1,
                                   2 | PY_VECTORCALL_ARGUMENTS_OFFSET, NULL);
    }
    Py_DECREF(args[1]);
    return cell;
}

/* The list out holds for column, made when it holds none; borrowed. */
static PyObject *
list_of(PyObject *out, PyObject *column)
{
    PyObject *held = PyDict_GetItemWithError(out, column);
    int failed;

    if (held != NULL || PyErr_Occurred()) {
        return held;
    }
    held = PyList_New(0);
    if (held == NULL) {
        return NULL;
    }
    failed = PyDict_SetItem(out, column, held);
    Py_DECREF(held);  /* out holds it */
    return failed ? NULL : held;
}

static int
bound_of(PyObject *value, int64_t open, int64_t *out)
{
    if (value == Py_None) {
        *out = open;
        return 0;
    }
    *out = PyLong_AsLongLong(value);
    return *out == -1 && PyErr_Occurred() ? -1 : 0;
}

/* A read's time range; open_end tells a cell of the last time is inside. */
typedef struct {
    int64_t start;
    int64_t end;
    int open_end;
} range_t;

static int
inside(const range_t *range, int64_t ts)
{
    return ts >= range->start && (ts < range->end || range->open_end);
}

/* Whether a cell of column col that storage left out of row, older than every
 * one it gave, could be in what a cut gives. */
static int
may_lack(const RowObject *row, Py_ssize_t col, const range_t *range, int latest)
{
    const BatchObject *b = row->batch;
    int64_t oldest = INT64_MAX;
    Py_ssize_t held = 0;
    Py_ssize_t i;

    if (b->versions == 0 || (!range->open_end && range->start >= range->end)) {
        return 0;
    }
    for (i = row->first; i < row->end; i++) {
        const cell_t *c = &b->cells[i];

        if (c->col != col) {
            continue;
        }
        if (latest && inside(range, c->ts)) {
            return 0;
        }
        oldest = c->ts < oldest ? c->ts : oldest;
        held++;
    }
    return held >= b->versions && range->start < oldest;
}

PyDoc_STRVAR(cut_doc,
"cut(columns, start, end, latest)\n"
"--\n"
"\n"
"The row's cells in columns, or in every column for None, as a dict of\n"
"lists in the row's own order: those from start until end, microseconds\n"
"since the epoch, None where open, or the first of them alone in each\n"
"column with latest. Every cell and value is made anew, so none is shared\n"
"with another cut but the memory of arrays laid over the batch's values,\n"
"which no caller can write. A column with no cell left is left out. None\n"
"when the row was read for its newest cells alone and one it lacks could be\n"
"among them.");

static PyObject *
row_cut(PyObject *self, PyObject *const *args, Py_ssize_t nargs)
{
    const RowObject *row = (RowObject *)self;
    BatchObject *b = row->batch;
    PyObject *out;
    range_t range;
    int latest;
    Py_ssize_t i;
    Py_ssize_t next;

    if (nargs != 4) {
        PyErr_SetString(PyExc_TypeError,
                        "cut() takes columns, start, end and latest");
        return NULL;
    }
    latest = PyObject_IsTrue(args[3]);
    range.open_end = args[2] == Py_None;
    if (latest < 0 || bound_of(args[1], INT64_MIN, &range.start) != 0
        || bound_of(args[2], INT64_MAX, &range.end) != 0) {
        return NULL;
    }
    out = PyDict_New();
    if (out == NULL) {
        return NULL;
    }
    for (i = row->first; i < row->end; i = next) {
        const Py_ssize_t col = b->cells[i].col;
        PyObject *attribute = b->plans[col].attribute;
        PyObject *held = NULL;
        int asked = args[0] == Py_None
                    ? 1 : PySequence_Contains(args[0], attribute);

        if (asked < 0) {
            goto fail;
        }
        if (asked && may_lack(row, col, &range, latest)) {
            Py_DECREF(out);
            Py_RETURN_NONE;
        }
        for (next = i; next < row->end && b->cells[next].col == col; next++) {
            const cell_t *c = &b->cells[next];
            PyObject *cell;
            int failed;

            if (!asked || !inside(&range, c->ts)) {
                continue;
            }
            if (held == NULL) {
                held = list_of(out, attribute);
                if (held == NULL) {
                    goto fail;
                }
            }
            if (latest && PyList_GET_SIZE(held) > 0) {
                continue;
            }
            cell = cell_of(b, c);
            if (cell == NULL) {
                goto fail;
            }
            failed = PyList_Append(held, cell);
            Py_DECREF(cell);
            if (failed) {
                goto fail;
            }
        }
    }
    return out;
fail:
    Py_DECREF(out);
    return NULL;
}

static void
row_dealloc(PyObject *self)
{
    PyTypeObject *tp = Py_TYPE(self);

    Py_XDECREF((PyObject *)((RowObject *)self)->batch);
    tp->tp_free(self);
    Py_DECREF(tp);
}

static void
carry_release(CarryObject *st)
{
    buf_t *bufs[] = {
        &st->names, &st->key, &st->vals, &st->spare, &st->join, &st->labels,
        &st->split_labels, &st->last_buf, &st->okeys, &st->ovals,
    };
    size_t i;

    for (i = 0; i < sizeof bufs / sizeof bufs[0]; i++) {
        PyMem_RawFree(bufs[i]->p);
        bufs[i]->p = NULL;
    }
    PyMem_RawFree(st->cols);
    PyMem_RawFree(st->cells);
    PyMem_RawFree(st->ocells);
    PyMem_RawFree(st->orows);
    st->cols = NULL;
    st->cells = NULL;
    st->ocells = NULL;
    st->orows = NULL;
}

static PyObject *
carry_new(PyTypeObject *type, PyObject *args, PyObject *kwargs)
{
    static char *kwlist[] = {"last", NULL};
    PyObject *last = Py_None;
    CarryObject *st;

    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "|O:Carry", kwlist,
                                     &last)) {
        return NULL;
    }
    if (last != Py_None && !PyBytes_Check(last)) {
        PyErr_SetString(PyExc_TypeError, "last must be bytes or None");
        return NULL;
    }
    st = (CarryObject *)type->tp_alloc(type, 0);
    if (st == NULL) {
        return NULL;
    }
    st->cur_col = -1;
    if (buf_init(&st->names) || buf_init(&st->key) || buf_init(&st->vals)
        || buf_init(&st->spare) || buf_init(&st->join)
        || buf_init(&st->labels) || buf_init(&st->split_labels)
        || buf_init(&st->last_buf) || buf_init(&st->okeys)
        || buf_init(&st->ovals)) {
        Py_DECREF(st);
        return PyErr_NoMemory();
    }
    if (last != Py_None) {
        if (buf_put(&st->last_buf, (const uint8_t *)PyBytes_AS_STRING(last),
                    PyBytes_GET_SIZE(last)) != 0) {
            Py_DECREF(st);
            return PyErr_NoMemory();
        }
        st->last.p = st->last_buf.p;
        st->last.len = st->last_buf.len;
        st->last_set = 1;
    }
    return (PyObject *)st;
}

static int
carry_traverse(PyObject *self, visitproc visit, void *arg)
{
    Py_VISIT(Py_TYPE(self));
    return 0;
}

static void
carry_dealloc(PyObject *self)
{
    PyTypeObject *tp = Py_TYPE(self);

    PyObject_GC_UnTrack(self);
    carry_release((CarryObject *)self);
    tp->tp_free(self);
    Py_DECREF(tp);
}

static PyObject *
carry_open(PyObject *self, void *Py_UNUSED(closure))
{
    return PyBool_FromLong(((CarryObject *)self)->in_row);
}

static PyObject *
carry_last(PyObject *self, void *Py_UNUSED(closure))
{
    const CarryObject *st = (CarryObject *)self;

    if (!st->last_set) {
        Py_RETURN_NONE;
    }
    return PyBytes_FromStringAndSize((const char *)st->last.p, st->last.len);
}

static PyGetSetDef carry_getset[] = {
    {"open", carry_open, NULL,
     PyDoc_STR("Whether a row is open: begun, not yet committed or reset."),
     NULL},
    {"last", carry_last, NULL,
     PyDoc_STR("The stream's last row key, committed or scanned, or None."),
     NULL},
    {NULL, NULL, NULL, NULL, NULL},
};

static PyMethodDef carry_methods[] = {
    {"feed", carry_feed, METH_O, feed_doc},
    {"take", (PyCFunction)(void (*)(void))carry_take,
     METH_METHOD | METH_FASTCALL | METH_KEYWORDS, take_doc},
    {NULL, NULL, 0, NULL},
};

PyDoc_STRVAR(carry_doc,
"Carry(last=None)\n"
"--\n"
"\n"
"One ReadRows stream as far as it was fed: the rows committed and not yet\n"
"taken, the open row and its split cell, the columns seen, and the last row\n"
"key, starting from last.");

static PyType_Slot carry_slots[] = {
    {Py_tp_new, carry_new},
    {Py_tp_dealloc, carry_dealloc},
    {Py_tp_traverse, carry_traverse},
    {Py_tp_getset, carry_getset},
    {Py_tp_methods, carry_methods},
    {Py_tp_doc, (void *)carry_doc},
    {0, NULL},
};

static PyType_Spec carry_spec = {
    .name = "kvdbclient._rowdecode.Carry",
    .basicsize = sizeof(CarryObject),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC
             | Py_TPFLAGS_IMMUTABLETYPE,
    .slots = carry_slots,
};

static PyType_Slot batch_slots[] = {
    {Py_tp_dealloc, batch_dealloc},
    {0, NULL},
};

static PyType_Spec batch_spec = {
    .name = "kvdbclient._rowdecode.Batch",
    .basicsize = sizeof(BatchObject),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE
             | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    .slots = batch_slots,
};

static PyMethodDef row_methods[] = {
    {"cut", (PyCFunction)(void (*)(void))row_cut, METH_FASTCALL, cut_doc},
    {NULL, NULL, 0, NULL},
};

static PyType_Slot row_slots[] = {
    {Py_tp_dealloc, row_dealloc},
    {Py_tp_methods, row_methods},
    {Py_tp_doc, (void *)PyDoc_STR("A committed row, held whole in C.")},
    {0, NULL},
};

static PyType_Spec row_spec = {
    .name = "kvdbclient._rowdecode.Row",
    .basicsize = sizeof(RowObject),
    .flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_IMMUTABLETYPE
             | Py_TPFLAGS_DISALLOW_INSTANTIATION,
    .slots = row_slots,
};

/* A cell newest_cells found: its row's place, its column's number, its value. */
typedef struct {
    int64_t row;
    int64_t column;
    int64_t len;
    const char *value;
} found_t;

/* The numbers columns, a dict, gives b's columns, -1 for one it lacks. */
static int
number_columns(const BatchObject *b, PyObject *columns, int64_t **numbers,
               Py_ssize_t *cap)
{
    int64_t *to = grow(*numbers, cap, b->n_plans, sizeof *to);
    Py_ssize_t i;

    if (to == NULL) {
        PyErr_NoMemory();
        return -1;
    }
    *numbers = to;
    for (i = 0; i < b->n_plans; i++) {
        PyObject *number = NULL;

        to[i] = -1;
        if (b->plans[i].of != NULL) {
            number = PyDict_GetItemWithError(columns, b->plans[i].attribute);
        }
        if (number != NULL) {
            to[i] = PyLong_AsLongLong(number);
        }
        if (PyErr_Occurred()) {
            return -1;
        }
    }
    return 0;
}

/* items' field at offset, of each of n, as bytes of int64s. */
static PyObject *
field_bytes(const found_t *items, Py_ssize_t n, size_t offset)
{
    PyObject *out = PyBytes_FromStringAndSize(
        NULL, n * (Py_ssize_t)sizeof(int64_t));
    Py_ssize_t i;

    for (i = 0; out != NULL && i < n; i++) {
        memcpy(PyBytes_AS_STRING(out) + i * (Py_ssize_t)sizeof(int64_t),
               (const char *)&items[i] + offset, sizeof(int64_t));
    }
    return out;
}

/* Append at, a row's place, to places; -1 on failure. */
static int
append_place(PyObject *places, Py_ssize_t at)
{
    PyObject *place = PyLong_FromSsize_t(at);
    const int failed = place == NULL ? -1 : PyList_Append(places, place);

    Py_XDECREF(place);
    return failed;
}

PyDoc_STRVAR(newest_cells_doc,
"newest_cells(rows, columns, end)\n"
"--\n"
"\n"
"Of each of rows, a list of Rows and None, the newest cell before end,\n"
"microseconds since the epoch or None for any time, of each column in\n"
"columns, a dict of a column to its number. Four bytes and two lists: each\n"
"cell's row's place, its column's number and its value's length as native\n"
"int64s, a row's cells in its own order; the values end to end; the places\n"
"of the rows read for their newest cells alone that lack one that could be\n"
"among these; and those of the rows of another kind, which give no cell.");

static PyObject *
newest_cells(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    const rowdecode_state *state = PyModule_GetState(module);
    range_t range = {INT64_MIN, INT64_MAX, 0};
    const BatchObject *numbered = NULL;
    int64_t *numbers = NULL;
    Py_ssize_t cap_numbers = 0;
    found_t *found = NULL;
    Py_ssize_t cap_found = 0;
    Py_ssize_t n = 0;
    Py_ssize_t total = 0;
    PyObject *out = NULL;
    PyObject *values = NULL;
    PyObject *lacking = NULL;
    PyObject *others = NULL;
    Py_ssize_t at;
    Py_ssize_t i;

    if (nargs != 3 || !PyList_Check(args[0]) || !PyDict_Check(args[1])) {
        PyErr_SetString(PyExc_TypeError, "newest_cells() takes a list of rows, "
                                         "a dict of columns and end");
        return NULL;
    }
    range.open_end = args[2] == Py_None;
    if (bound_of(args[2], INT64_MAX, &range.end) != 0) {
        return NULL;
    }
    lacking = PyList_New(0);
    others = PyList_New(0);
    if (lacking == NULL || others == NULL) {
        goto done;
    }
    for (at = 0; at < PyList_GET_SIZE(args[0]); at++) {
        PyObject *item = PyList_GET_ITEM(args[0], at);
        const RowObject *row = (const RowObject *)item;
        const Py_ssize_t own = n;  /* where this row's cells start */
        int lacks = 0;
        Py_ssize_t next;

        if (item == Py_None) {
            continue;
        }
        if (!Py_IS_TYPE(item, state->row_type)) {
            if (append_place(others, at) != 0) {
                goto done;
            }
            continue;
        }
        if (row->batch != numbered) {
            if (number_columns(row->batch, args[1], &numbers, &cap_numbers)) {
                goto done;
            }
            numbered = row->batch;
        }
        for (i = row->first; i < row->end; i = next) {
            const cell_t *cells = row->batch->cells;
            const Py_ssize_t col = cells[i].col;
            const cell_t *newest = NULL;
            found_t *grown;
            Py_ssize_t k;

            for (next = i; next < row->end && cells[next].col == col; next++) {
                if (newest == NULL && inside(&range, cells[next].ts)) {
                    newest = &cells[next];
                }
            }
            if (numbers[col] < 0) {
                continue;
            }
            for (k = own; k < n && found[k].column != numbers[col]; k++) {
            }
            if (k < n) {
                continue;  /* a column's first cell is its newest */
            }
            if (newest == NULL) {
                lacks |= may_lack(row, col, &range, 1);
                continue;
            }
            grown = grow(found, &cap_found, n + 1, sizeof *found);
            if (grown == NULL) {
                PyErr_NoMemory();
                goto done;
            }
            found = grown;
            found[n].row = (int64_t)at;
            found[n].column = numbers[col];
            found[n].len = (int64_t)newest->len;
            found[n].value = PyBytes_AS_STRING(row->batch->values) + newest->off;
            total += newest->len;
            n++;
        }
        if (lacks && append_place(lacking, at) != 0) {
            goto done;
        }
    }
    values = PyBytes_FromStringAndSize(NULL, total);
    if (values != NULL) {
        char *to = PyBytes_AS_STRING(values);

        for (i = 0; i < n; i++) {
            if (found[i].len > 0) {
                memcpy(to, found[i].value, (size_t)found[i].len);
                to += found[i].len;
            }
        }
        out = Py_BuildValue(
            "(NNNOOO)", field_bytes(found, n, offsetof(found_t, row)),
            field_bytes(found, n, offsetof(found_t, column)),
            field_bytes(found, n, offsetof(found_t, len)), values, lacking,
            others);
    }
done:
    PyMem_RawFree(numbers);
    PyMem_RawFree(found);
    Py_XDECREF(values);
    Py_XDECREF(lacking);
    Py_XDECREF(others);
    return out;
}

static PyMethodDef rowdecode_functions[] = {
    {"newest_cells", (PyCFunction)(void (*)(void))newest_cells, METH_FASTCALL,
     newest_cells_doc},
    {NULL, NULL, 0, NULL},
};

static int
add_type(PyObject *module, PyType_Spec *spec, PyTypeObject **out)
{
    *out = (PyTypeObject *)PyType_FromModuleAndSpec(module, spec, NULL);
    return *out == NULL ? -1 : PyModule_AddType(module, *out);
}

static int
rowdecode_exec(PyObject *module)
{
    rowdecode_state *state = PyModule_GetState(module);

    if (add_type(module, &carry_spec, &state->carry_type) != 0
        || add_type(module, &batch_spec, &state->batch_type) != 0
        || add_type(module, &row_spec, &state->row_type) != 0) {
        return -1;
    }
    return 0;
}

static int
rowdecode_traverse(PyObject *module, visitproc visit, void *arg)
{
    rowdecode_state *state = PyModule_GetState(module);

    if (state != NULL) {
        Py_VISIT(state->carry_type);
        Py_VISIT(state->batch_type);
        Py_VISIT(state->row_type);
    }
    return 0;
}

static int
rowdecode_clear(PyObject *module)
{
    rowdecode_state *state = PyModule_GetState(module);

    if (state != NULL) {
        Py_CLEAR(state->carry_type);
        Py_CLEAR(state->batch_type);
        Py_CLEAR(state->row_type);
    }
    return 0;
}

static void
rowdecode_free(void *module)
{
    (void)rowdecode_clear((PyObject *)module);
}

static PyModuleDef_Slot rowdecode_slots[] = {
    {Py_mod_exec, (void *)rowdecode_exec},
    {Py_mod_multiple_interpreters, Py_MOD_PER_INTERPRETER_GIL_SUPPORTED},
    {0, NULL},
};

PyDoc_STRVAR(rowdecode_doc,
"Bigtable ReadRows responses parsed off the GIL into rows held in C.");

static struct PyModuleDef rowdecode_module = {
    PyModuleDef_HEAD_INIT,
    .m_name = "kvdbclient._rowdecode",
    .m_doc = rowdecode_doc,
    .m_size = sizeof(rowdecode_state),
    .m_methods = rowdecode_functions,
    .m_slots = rowdecode_slots,
    .m_traverse = rowdecode_traverse,
    .m_clear = rowdecode_clear,
    .m_free = rowdecode_free,
};

PyMODINIT_FUNC
PyInit__rowdecode(void)
{
    return PyModuleDef_Init(&rowdecode_module);
}
