# pylint: disable=missing-docstring, protected-access, redefined-outer-name
"""Arrays of IDs sorted, matched, joined and looked up: numpy's answers, by the compiled
code and without it."""

import os
import threading
from itertools import product

import numpy as np
import pytest

from kvdbclient import id_arrays

from helpers import run_apart

#: Sizes around those at which the compiled code goes another way.
SIZES = (0, 1, 2, 8, 9, 23, 24, 25, 100, 511, 512, 700)


@pytest.fixture(params=["compiled", "numpy"], autouse=True)
def compiled(request, monkeypatch) -> bool:
    """Whether the compiled code answers. A test skips where it is not built, and fails
    there under `KVDBCLIENT_REQUIRE_NATIVE=1`."""
    if request.param == "numpy":
        monkeypatch.setattr(id_arrays, "_id_arrays", None)
    elif id_arrays._id_arrays is None:
        if os.environ.get("KVDBCLIENT_REQUIRE_NATIVE") == "1":
            pytest.fail("the arrays are not built; KVDBCLIENT_REQUIRE_NATIVE=1")
        pytest.skip("the arrays are not built")
    return request.param == "compiled"


@pytest.mark.parametrize("compiled", ["numpy"], indirect=True)
def test_where_the_code_is_not_built_numpy_answers():
    run_apart(
        "import sys; sys.modules['kvdbclient.id_arrays._id_arrays'] = None;"
        "import numpy as np; from kvdbclient import id_arrays;"
        "assert id_arrays._id_arrays is None;"
        "ids = np.array([3, 1, 3], dtype=np.uint64);"
        "assert id_arrays.unique(ids).tolist() == [1, 3]"
    )


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


def _ids(rng, size: int, dtype=np.uint64, many: bool = True) -> np.ndarray:
    """Random numbers of the whole range of `dtype`, some of them the same, 0 and the
    ends of the range among them; or, with `many` false, a few all the time."""
    ends = np.iinfo(dtype)
    of = rng.integers(ends.min, ends.max, max(size, 1), dtype=dtype, endpoint=True)
    of[:3] = [0, ends.min, ends.max][: of.size]
    return rng.choice(of if many else of[:7], size)


def _alike(one, other) -> None:
    if isinstance(other, tuple):
        assert isinstance(one, tuple) and len(one) == len(other)
        for a, b in zip(one, other):
            _alike(a, b)
        return
    assert (one.dtype, one.shape) == (other.dtype, other.shape)
    assert np.array_equal(one, other) and one.flags.writeable


@pytest.mark.parametrize("dtype", [np.uint64, np.int64])
@pytest.mark.parametrize("many", [True, False])
@pytest.mark.parametrize("size", SIZES)
def test_unique_is_numpy_s(rng, size, many, dtype):
    ids = _ids(rng, size, dtype, many)
    for flags in product((False, True), repeat=3):
        for given in (ids, np.sort(ids), ids[::-1], ids[::2]):
            _alike(id_arrays.unique(given, *flags), np.unique(given, *flags))


@pytest.mark.parametrize("dtype", [np.uint64, np.int64, np.uint8])
@pytest.mark.parametrize("width", [1, 2, 3])
@pytest.mark.parametrize("size", [0, 1, 2, 9, 300, 2000])
def test_unique_of_rows_is_numpy_s(rng, size, width, dtype):
    """Equal rows among them, and rows alike in all but one number."""
    rows = rng.integers(0, 12, (size, width)).astype(dtype)
    if size:
        rows[-1] = np.iinfo(dtype).max
        rows[0] = np.iinfo(dtype).min
    for flags in product((False, True), repeat=3):
        for given in (rows, rows[::-1], rows[::2], np.asfortranarray(rows)):
            _alike(
                id_arrays.unique(given, *flags, axis=0),
                np.unique(given, *flags, axis=0),
            )


def test_unique_of_what_is_no_rows_of_numbers_is_numpy_s():
    """Columns, a cube, rows of nothing, and numbers with a part after the point."""
    cube = np.arange(12, dtype=np.uint64).reshape(2, 3, 2) % 4
    floats = np.array([[0.5, np.nan], [0.5, np.nan], [-0.0, 0.0]])
    for ids, axis in ((cube[0], 1), (cube, 0), (cube, 2), (cube[:, :0, 0], 0)):
        _alike(id_arrays.unique(ids, axis=axis), np.unique(ids, axis=axis))
    assert len(id_arrays.unique(floats, axis=0)) == len(np.unique(floats, axis=0))


@pytest.mark.parametrize("dtype", [np.uint64, np.int64])
@pytest.mark.parametrize("size, others", product(SIZES, (0, 1, 9, 600)))
@pytest.mark.parametrize("name", ["union1d", "setdiff1d", "intersect1d"])
def test_two_arrays_are_joined_and_parted_as_numpy_does(name, rng, size, others, dtype):
    ours, numpy_s = getattr(id_arrays, name), getattr(np, name)
    ids = _ids(rng, size, dtype)
    some = np.concatenate([_ids(rng, others, dtype), ids[: size // 2]])
    for one, other in ((ids, some), (np.unique(ids), np.unique(some)), (some, ids[:0])):
        _alike(ours(one, other), numpy_s(one, other))
        _alike(ours(other, one), numpy_s(other, one))


@pytest.mark.parametrize("name", ["union1d", "setdiff1d", "intersect1d"])
def test_two_arrays_of_other_types_and_shapes_are_numpy_s_to_join(name):
    """Two types, of which numpy makes one, a list with nothing in it, and rows."""
    ours, numpy_s = getattr(id_arrays, name), getattr(np, name)
    unsigned, signed = np.array([[3, 1], [3, 7]], np.uint64), np.array(
        [7, -1], np.int64
    )
    for one, other in (
        (unsigned, signed),
        (unsigned, []),
        ([], unsigned),
        ([2, 1], [1]),
    ):
        _alike(ours(one, other), numpy_s(one, other))


@pytest.mark.parametrize("dtype", [np.uint64, np.int64])
@pytest.mark.parametrize("size, others", product(SIZES, (0, 1, 8, 9, 40, 3000)))
def test_isin_is_numpy_s(rng, size, others, dtype):
    some = _ids(rng, others, dtype)
    ids = np.concatenate([_ids(rng, size, dtype), rng.permutation(some)[:size]])
    for given in (ids, ids[::2], ids[:0]):
        _alike(id_arrays.isin(given, some), np.isin(given, some))
        _alike(id_arrays.isin(given, some[some != 0]), np.isin(given, some[some != 0]))


@pytest.mark.parametrize("size, others", product(SIZES, (0, 1, 2, 9, 3000)))
def test_find_sorted_gives_the_place_of_each(rng, size, others):
    within = np.unique(_ids(rng, others))
    ids = np.concatenate([_ids(rng, size), rng.permutation(within)[:size]])
    place = {one: at for at, one in enumerate(within.tolist())}
    expected = np.array([place.get(one, -1) for one in ids.tolist()], dtype=np.int64)
    for given, told in ((ids, expected), (ids[::2], expected[::2])):
        _alike(id_arrays.find_sorted(within, given), told)


@pytest.mark.parametrize("shape", [(), (4, 3), (0, 2), (2, 1, 3)])
def test_arrays_of_any_shape(rng, shape):
    ids = _ids(rng, int(np.prod(shape)), many=False).reshape(shape)
    _alike(id_arrays.isin(ids, ids.ravel()[:2]), np.isin(ids, ids.ravel()[:2]))
    for flags in product((False, True), repeat=3):
        _alike(id_arrays.unique(ids, *flags), np.unique(ids, *flags))


@pytest.mark.parametrize("offset", range(8))
def test_an_array_laid_over_a_file_at_any_address(rng, offset):
    """What a column of an edge file is, which starts where the one before it ends."""
    ids = _ids(rng, 50)
    laid = np.frombuffer(bytes(offset) + ids.tobytes(), np.uint64, offset=offset)
    assert np.array_equal(id_arrays.isin(laid, ids[:20]), np.isin(ids, ids[:20]))
    assert np.array_equal(id_arrays.unique(laid), np.unique(ids))
    found = id_arrays.find_sorted(np.unique(ids), laid)
    assert np.array_equal(np.unique(ids)[found], ids)


def test_other_types_are_numpy_s_to_answer():
    """Numbers of two types too, which numpy compares by its own rules, and lists."""
    small, floats = np.array([3, 1, 3], dtype=np.uint8), np.array([0.5, 0.5, -1.0])
    swapped = np.array([3, 1, 3], dtype=">u8")
    unsigned, signed = np.array([1, 2], np.uint64), np.array([2, -1], np.int64)
    for one in (small, floats, swapped, [2, 1, 2], []):
        _alike(id_arrays.unique(one, True, True), np.unique(one, True, True))
        _alike(id_arrays.isin(one, one[:1]), np.isin(one, one[:1]))
    _alike(id_arrays.isin(unsigned, signed), np.isin(unsigned, signed))
    _alike(
        id_arrays.find_sorted(np.array([1, 3], np.uint8), small), np.array([1, 0, 1])
    )


def test_what_is_no_array_of_numbers_is_refused(compiled):
    if not compiled:
        pytest.skip("numpy's own")
    arrays, ids = id_arrays._id_arrays, np.arange(4, dtype=np.uint64)
    for call in (
        lambda one: arrays.unique(one, False, False, False, False),
        lambda one: arrays.among(one, ids),
        lambda one: arrays.among(ids, one),
        lambda one: arrays.places(one, ids),
        lambda one: arrays.places(ids, one),
    ):
        with pytest.raises(ValueError, match="64-bit"):
            call(b"seven b")
        with pytest.raises(ValueError, match="contiguous"):
            call(ids[::2])
        with pytest.raises(TypeError):
            call(None)
    for call in (arrays.unique, arrays.among, arrays.places):
        with pytest.raises(TypeError, match="takes"):
            call(ids)


def test_large_arrays_are_matched_beside_other_threads(rng):
    """Each thread gets the answer of its own arrays."""
    some = np.unique(_ids(rng, 50_000))
    parts = [_ids(rng, 100_000) for _ in range(4)]
    given = [None] * len(parts)

    def match(at):
        given[at] = id_arrays.isin(parts[at], some)

    threads = [threading.Thread(target=match, args=(at,)) for at in range(len(parts))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for ids, found in zip(parts, given):
        assert np.array_equal(found, np.isin(ids, some))
