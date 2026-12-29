/*
 * kvdbclient.id_arrays._id_arrays: arrays of 64-bit integers, such as IDs, sorted, matched
 * and looked up in one call each. numpy spends more on a call than on the few
 * IDs that most arrays of an edit hold.
 *
 * An array comes as a buffer of native numbers, at any address, and goes as a
 * bytearray, which its caller lays an array over.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    SIZE = 8,
    /* so many are sorted by insertion, and held on the stack */
    FEW = 24,
    /* among so many one is looked for by looking at each */
    SOME = 8,
    /* from so many on other threads run meanwhile */
    MANY = 1 << 16,
    /* so many places of a table the processor has at hand */
    NEAR = 1 << 16
};

/* A signed number and this, exclusive or, are ordered as unsigned ones. */
#define SIGN (UINT64_C(1) << 63)

typedef struct {
    Py_buffer view;
    const char *items;
    Py_ssize_t n;
} array_t;

static int
array_of(PyObject *from, array_t *to)
{
    if (PyObject_GetBuffer(from, &to->view, PyBUF_SIMPLE) != 0) {
        return -1;
    }
    if (to->view.len % SIZE != 0) {
        PyBuffer_Release(&to->view);
        PyErr_SetString(PyExc_ValueError, "an array of 64-bit integers");
        return -1;
    }
    to->items = to->view.buf;
    to->n = to->view.len / SIZE;
    return 0;
}

static uint64_t
item(const char *items, Py_ssize_t at)
{
    uint64_t one;

    memcpy(&one, items + at * SIZE, SIZE);
    return one;
}

static void
put(char *items, Py_ssize_t at, uint64_t one)
{
    memcpy(items + at * SIZE, &one, SIZE);
}

/* An ID and where it stood. */
typedef struct {
    uint64_t id;
    Py_ssize_t at;
} stood_t;

static int
by_id_and_place(const void *a, const void *b)
{
    const stood_t *x = a;
    const stood_t *y = b;

    if (x->id != y->id) {
        return x->id < y->id ? -1 : 1;
    }
    return (x->at > y->at) - (x->at < y->at);
}

/* The IDs of an array ascending, each where it stood, equal ones in the order
 * they stood; with is_signed as unsigned numbers of the same order. */
static void
sorted_from(stood_t *to, const array_t *ids, int is_signed)
{
    const uint64_t flip = is_signed ? SIGN : 0;
    int sorted = 1;
    Py_ssize_t i;

    for (i = 0; i < ids->n; i++) {
        to[i].id = item(ids->items, i) ^ flip;
        to[i].at = i;
        sorted = sorted && (i == 0 || to[i - 1].id <= to[i].id);
    }
    if (sorted) {
        return;
    }
    if (ids->n > FEW) {
        qsort(to, (size_t)ids->n, sizeof *to, by_id_and_place);
        return;
    }
    for (i = 1; i < ids->n; i++) {
        const stood_t one = to[i];
        Py_ssize_t j = i;

        for (; j > 0 && to[j - 1].id > one.id; j--) {
            to[j] = to[j - 1];
        }
        to[j] = one;
    }
}

PyDoc_STRVAR(unique_doc,
"unique(ids, is_signed, index, inverse, counts)\n"
"--\n"
"\n"
"ids ascending, each once, and for each flag that is true, else None, as int64s:\n"
"where each of them stands first in ids, the place of each of ids among them,\n"
"and how often each is there.");

static PyObject *
unique(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    array_t ids;
    stood_t few[FEW];
    stood_t *all = few;
    PyObject *parts[4] = {NULL, NULL, NULL, NULL};
    char *to[4] = {NULL, NULL, NULL, NULL};
    int flags[5] = {0, 0, 0, 0, 0};
    PyObject *out = NULL;
    uint64_t flip;
    Py_ssize_t first = 0;
    Py_ssize_t found = 0;
    Py_ssize_t i;

    (void)module;
    if (nargs != 5) {
        PyErr_SetString(PyExc_TypeError, "unique() takes ids, is_signed, index,"
                                         " inverse and counts");
        return NULL;
    }
    for (i = 1; i < 5; i++) {
        flags[i] = PyObject_IsTrue(args[i]);
        if (flags[i] < 0) {
            return NULL;
        }
    }
    if (array_of(args[0], &ids) != 0) {
        return NULL;
    }
    if (ids.n > FEW) {
        all = PyMem_New(stood_t, (size_t)ids.n);
        if (all == NULL) {
            PyBuffer_Release(&ids.view);
            return PyErr_NoMemory();
        }
    }
    sorted_from(all, &ids, flags[1]);
    flip = flags[1] ? SIGN : 0;
    for (i = 0; i < ids.n; i++) {
        found += i == 0 || all[i].id != all[i - 1].id;
    }
    for (i = 0; i < 4; i++) {
        if (i > 0 && !flags[i + 1]) {
            parts[i] = Py_NewRef(Py_None);
            continue;
        }
        parts[i] = PyByteArray_FromStringAndSize(NULL,
                                                 (i == 2 ? ids.n : found) * SIZE);
        if (parts[i] == NULL) {
            goto done;
        }
        to[i] = PyByteArray_AS_STRING(parts[i]);
    }
    found = -1;
    for (i = 0; i < ids.n; i++) {
        if (i == 0 || all[i].id != all[i - 1].id) {
            found++;
            first = i;
            put(to[0], found, all[i].id ^ flip);
            if (to[1] != NULL) {
                put(to[1], found, (uint64_t)all[i].at);
            }
        }
        if (to[2] != NULL) {
            put(to[2], all[i].at, (uint64_t)found);
        }
        if (to[3] != NULL) {
            put(to[3], found, (uint64_t)(i - first + 1));
        }
    }
    out = PyTuple_Pack(4, parts[0], parts[1], parts[2], parts[3]);
done:
    for (i = 0; i < 4; i++) {
        Py_XDECREF(parts[i]);
    }
    if (all != few) {
        PyMem_Free(all);
    }
    PyBuffer_Release(&ids.view);
    return out;
}

/* Where an ID is looked for first in a table of size places, a power of two. */
static size_t
place_of(uint64_t id, size_t size)
{
    id ^= id >> 32;
    id *= UINT64_C(0x9e3779b97f4a7c15);
    return (size_t)(id ^ (id >> 29)) & (size - 1);
}

/* How many places a table for some IDs gets, a power of two: two an ID or more,
 * and where many are looked for so many that one it lacks is mostly told by the
 * first place looked at, as long as the table is no longer than they are. */
static size_t
places_for(Py_ssize_t some, Py_ssize_t looked_for)
{
    size_t size = 32;

    while (size < (size_t)some * 2
           || (size < (size_t)some * 16 && size < (size_t)looked_for && size < NEAR)) {
        size *= 2;
    }
    return size;
}

/* The place in the table that holds an ID, or the empty one it would go to; 0
 * stands for none, so the ID 0 is in no table. */
static size_t
placed(const uint64_t *table, size_t size, uint64_t id)
{
    size_t at = place_of(id, size);

    while (table[at] != 0 && table[at] != id) {
        at = (at + 1) & (size - 1);
    }
    return at;
}

static void
look_among(char *to, const array_t *ids, const array_t *some, uint64_t *table,
           size_t size)
{
    int zero = 0;
    Py_ssize_t i;

    for (i = 0; i < some->n; i++) {
        const uint64_t one = item(some->items, i);

        zero = zero || one == 0;
        if (table != NULL && one != 0) {
            table[placed(table, size, one)] = one;
        }
    }
    for (i = 0; i < ids->n; i++) {
        const uint64_t one = item(ids->items, i);

        if (one == 0) {
            to[i] = (char)zero;
        }
        else if (table != NULL) {
            to[i] = table[placed(table, size, one)] != 0;
        }
        else {
            Py_ssize_t k = 0;

            while (k < some->n && item(some->items, k) != one) {
                k++;
            }
            to[i] = k < some->n;
        }
    }
}

PyDoc_STRVAR(among_doc,
"among(ids, some)\n"
"--\n"
"\n"
"Of each of ids whether it is one of some, a byte each.");

static PyObject *
among(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    array_t ids;
    array_t some;
    PyObject *out = NULL;
    uint64_t *table = NULL;
    size_t size = 0;

    (void)module;
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "among() takes ids and some");
        return NULL;
    }
    if (array_of(args[0], &ids) != 0) {
        return NULL;
    }
    if (array_of(args[1], &some) != 0) {
        PyBuffer_Release(&ids.view);
        return NULL;
    }
    if (some.n > SOME) {
        size = places_for(some.n, ids.n);
        table = PyMem_Calloc(size, sizeof *table);
        if (table == NULL) {
            PyErr_NoMemory();
            goto done;
        }
    }
    out = PyByteArray_FromStringAndSize(NULL, ids.n);
    if (out == NULL) {
        goto done;
    }
    if (ids.n + some.n < MANY) {
        look_among(PyByteArray_AS_STRING(out), &ids, &some, table, size);
    }
    else {
        char *to = PyByteArray_AS_STRING(out);

        Py_BEGIN_ALLOW_THREADS
        look_among(to, &ids, &some, table, size);
        Py_END_ALLOW_THREADS
    }
done:
    PyMem_Free(table);
    PyBuffer_Release(&some.view);
    PyBuffer_Release(&ids.view);
    return out;
}

PyDoc_STRVAR(places_doc,
"places(ordered, ids)\n"
"--\n"
"\n"
"The place of each of ids in ordered, unsigned numbers ascending with none\n"
"twice, -1 for one it lacks, as int64s.");

static PyObject *
places(PyObject *module, PyObject *const *args, Py_ssize_t nargs)
{
    array_t ordered;
    array_t ids;
    PyObject *out;
    Py_ssize_t i;

    (void)module;
    if (nargs != 2) {
        PyErr_SetString(PyExc_TypeError, "places() takes ordered and ids");
        return NULL;
    }
    if (array_of(args[0], &ordered) != 0) {
        return NULL;
    }
    if (array_of(args[1], &ids) != 0) {
        PyBuffer_Release(&ordered.view);
        return NULL;
    }
    out = PyByteArray_FromStringAndSize(NULL, ids.n * SIZE);
    for (i = 0; out != NULL && i < ids.n; i++) {
        const uint64_t one = item(ids.items, i);
        Py_ssize_t low = 0;
        Py_ssize_t high = ordered.n;

        while (low < high) {
            const Py_ssize_t middle = low + (high - low) / 2;

            if (item(ordered.items, middle) < one) {
                low = middle + 1;
            }
            else {
                high = middle;
            }
        }
        if (low == ordered.n || item(ordered.items, low) != one) {
            low = -1;
        }
        put(PyByteArray_AS_STRING(out), i, (uint64_t)low);
    }
    PyBuffer_Release(&ids.view);
    PyBuffer_Release(&ordered.view);
    return out;
}

static PyMethodDef functions[] = {
    {"unique", (PyCFunction)(void (*)(void))unique, METH_FASTCALL, unique_doc},
    {"among", (PyCFunction)(void (*)(void))among, METH_FASTCALL, among_doc},
    {"places", (PyCFunction)(void (*)(void))places, METH_FASTCALL, places_doc},
    {NULL, NULL, 0, NULL},
};

static PyModuleDef_Slot slots[] = {
    {Py_mod_multiple_interpreters, Py_MOD_PER_INTERPRETER_GIL_SUPPORTED},
    {0, NULL},
};

PyDoc_STRVAR(module_doc, "Arrays of 64-bit integers sorted, matched and looked up.");

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    .m_name = "kvdbclient._id_arrays",
    .m_doc = module_doc,
    .m_size = 0,
    .m_methods = functions,
    .m_slots = slots,
};

PyMODINIT_FUNC
PyInit__id_arrays(void)
{
    return PyModuleDef_Init(&module);
}
