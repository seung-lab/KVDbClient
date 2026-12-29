"""
All that is done to arrays of IDs: sorted, matched, looked up, joined and taken from each
other. A caller never chooses who does it.

Each function gives what numpy's of its name gives, by whichever is the faster for so many
IDs: compiled code, `_id_arrays`, or numpy, which takes any array of anything but 64-bit
integers too, and every one where that code is not built.
"""

import numpy as np

try:
    from . import _id_arrays
except ImportError:  # not built
    _id_arrays = None

#: Whether the numbers of each type the compiled code takes are signed.
_SIGNED = {np.dtype(np.uint64): False, np.dtype(np.int64): True}
#: The size from which numpy sorts as fast.
_MANY = 512


def unique(
    ids,
    return_index: bool = False,
    return_inverse: bool = False,
    return_counts: bool = False,
    axis: int | None = None,
):
    """`numpy.unique` of `ids`, over the flattened array, or with `axis` 0 of its rows."""
    ids = np.asarray(ids)
    flags = return_index, return_inverse, return_counts
    if axis is not None:
        if axis == 0 and ids.ndim == 2 and ids.shape[1] and ids.dtype.kind in "iu":
            return _unique_rows(ids, *flags)
        return np.unique(ids, *flags, axis=axis)
    signed = _SIGNED.get(ids.dtype)
    if signed is None:
        return np.unique(ids, *flags)
    if ids.size >= _MANY or _id_arrays is None:
        if any(flags):
            return np.unique(ids, *flags)
        ids = np.sort(ids, axis=None)
        return ids[_unlike_the_last(ids)]
    found, *parts = _id_arrays.unique(np.ascontiguousarray(ids), signed, *flags)
    found = np.frombuffer(found, ids.dtype)
    if not any(flags):
        return found
    parts = [None if one is None else np.frombuffer(one, np.intp) for one in parts]
    if return_inverse:
        parts[1] = parts[1].reshape(ids.shape)
    return found, *(one for one in parts if one is not None)


def _unlike_the_last(ordered: np.ndarray) -> np.ndarray:
    """Of each of `ordered`, numbers or rows of them, whether it differs from the last."""
    differs = np.ones(len(ordered), bool)
    if ordered.ndim == 1:
        np.not_equal(ordered[1:], ordered[:-1], out=differs[1:])
    else:
        np.any(ordered[1:] != ordered[:-1], axis=1, out=differs[1:])
    return differs


def _unique_rows(rows: np.ndarray, index: bool, inverse: bool, counts: bool):
    """`numpy.unique` of rows, which it compares as records, at many times the cost."""
    order = np.lexsort(rows.T[::-1])
    ordered = rows[order]
    first = _unlike_the_last(ordered)
    found = [ordered[first]]
    if index:
        found.append(order[first])
    if inverse:
        place = np.empty(len(rows), np.intp)
        place[order] = np.cumsum(first) - 1
        found.append(place)
    if counts:
        found.append(np.diff(np.flatnonzero(first), append=len(rows)))
    return tuple(found) if len(found) > 1 else found[0]


def isin(ids, some) -> np.ndarray:
    """`numpy.isin`: of each of `ids` whether it is one of `some`."""
    ids, some = np.asarray(ids), np.asarray(some)
    alike = ids.dtype == some.dtype and ids.dtype in _SIGNED
    if not alike or _id_arrays is None:
        return np.isin(ids, some)
    found = _id_arrays.among(np.ascontiguousarray(ids), np.ascontiguousarray(some))
    return np.frombuffer(found, bool).reshape(ids.shape)


def union1d(ids, others) -> np.ndarray:
    """`numpy.union1d`: those of either, each once and ascending."""
    return unique(np.concatenate((ids, others), axis=None))


def setdiff1d(ids, others) -> np.ndarray:
    """`numpy.setdiff1d`: those of `ids` that are none of `others`, likewise."""
    ids = unique(ids)
    return ids[~isin(ids, others)]


def intersect1d(ids, others) -> np.ndarray:
    """`numpy.intersect1d`: those of `ids` that are one of `others`, likewise."""
    ids, others = np.asarray(ids), np.asarray(others)
    if ids.dtype != others.dtype:
        return np.intersect1d(ids, others)
    ids = unique(ids)
    return ids[isin(ids, others)]


def find_sorted(sorted_ids: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """The index of each of `ids` in `sorted_ids`, sorted with no id twice; -1 for none."""
    unsigned = _SIGNED.get(sorted_ids.dtype) is _SIGNED.get(ids.dtype) is False
    if unsigned and ids.ndim == 1 and _id_arrays is not None:
        both = np.ascontiguousarray(sorted_ids), np.ascontiguousarray(ids)
        return np.frombuffer(_id_arrays.places(*both), np.int64)
    if sorted_ids.size == 0:
        return np.full(len(ids), -1, dtype=np.int64)
    at = np.searchsorted(sorted_ids, ids)
    at[at == sorted_ids.size] = 0
    return np.where(sorted_ids[at] == ids, at, -1)
