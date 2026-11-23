"""The storage orientation of a Matrix, and the one rule that picks it for a new Matrix.

A Matrix is stored rowwise (by row, as CSR) or columnwise (by column, as CSC). The
values are the same either way; the orientation changes how fast operations run and the
order of ``to_coo(sort=True)``.

Every path that creates a Matrix calls ``resolve_orientation``, which returns, in order:

1. the orientation the caller asked for with ``order=``;
2. if the new Matrix has one row or one column, None: SuiteSparse:GraphBLAS stores an
   n-by-1 Matrix (including 1-by-1) by column and a 1-by-n Matrix by row, whatever its
   global format, and SuiteSparse's MATLAB interface keeps that rule too;
3. if ``config["propagate_orientation"]`` is true, the orientation of the operation's
   Matrix inputs, when they all agree. Vectors, Scalars, masks and Matrix inputs with one
   row or one column do not vote (a Vector cast to a Matrix is n-by-1), nor does a diagonal
   Matrix made from a Vector without ``order=`` (see ``Matrix._abstains``);
4. ``config["matrix_orientation"]``. None (the default) leaves the orientation the C
   library gives, which for SuiteSparse:GraphBLAS is its global format,
   ``gb.ss.config["format"]`` (rowwise unless changed). With propagation on, that global
   decides only for a new Matrix that no input votes for, where it used to decide for all.

Internal temporaries, which the user never sees, use ``like`` instead: the layout of their
input, whatever the config, so that making them needs no transpose.

Updating an existing Matrix (``C << expr``, ``C(mask) << expr``) never changes its
orientation; only ``C.orientation = ...`` does.
"""

from .. import config
from ..dtypes import INT32
from ..exceptions import check_status
from . import ffi, lib
from .base import _is_recording, call
from .utils import get_order

# How ``A.T`` votes:
# - "data": as A is stored (SuiteSparse's MATLAB interface, Julia). A columnwise program
#   is then the mirror image of a rowwise one, and rowwise code gets what it got before
#   orientation was propagated; ``A.T.new()`` costs a transpose of the data, as before.
# - "effective": the opposite of A's orientation, which is how ``A.T`` is laid out and
#   what ``A.T.orientation`` reports, as in numpy and scipy. ``A.T.new()`` is then a copy
#   with no transpose, but its orientation changes for rowwise code.
# - "abstain": ``A.T`` does not vote, as before orientation was propagated.
TRANSPOSED_VOTE = "data"

# What a new Matrix gets when its Matrix inputs disagree:
# - "default": the default, step 4 above.
# - "first": the vote of the first Matrix input (SuiteSparse's MATLAB interface, scipy).
#   It reads one orientation instead of all of them.
MIXED_VOTE = "default"

_ORIENTATIONS = ("rowwise", "columnwise")  # indexed by GrB_ROWMAJOR (0) and GrB_COLMAJOR (1)
_FLIP = {"rowwise": "columnwise", "columnwise": "rowwise"}
_HINT = lib.GrB_STORAGE_ORIENTATION_HINT
_COLMAJOR = lib.GrB_COLMAJOR
_matrix_get = lib.GrB_Matrix_get_INT32
_matrix_set = lib.GrB_Matrix_set_INT32
_global_get = lib.GrB_Global_get_INT32
_GLOBAL = lib.GrB_GLOBAL
_VALUES = {"rowwise": lib.GrB_ROWMAJOR, "columnwise": _COLMAJOR}
_recorded_args = {}  # named C scalars for a Recorder; see _record_set
_MATRIX_TYPES = ()  # (Matrix, TransposedMatrix), set by core/matrix.py, which imports this
# Passed as ``Matrix(order=LIBRARY_DEFAULT)`` by a caller that already resolved the
# orientation to None: keep what GrB_Matrix_new gives, without resolving again.
LIBRARY_DEFAULT = object()

# Each Matrix caches its orientation in ``Matrix._orientation`` (see the comment there for
# what keeps it right). With VERIFY_CACHE, every use of a cached value first checks it
# against the C library and raises AssertionError if it is stale. It also fills the cache
# of a new Matrix, and ``forget`` refreshes the cache instead of clearing it, so that a
# path that changes a Matrix in place without calling ``forget`` leaves a stale value for
# the checks to find. The test suite turns it on. SuiteSparse's global orientation is read
# each time, not cached: a raw GrB_Global_set, the only way to change it under the
# vanilla backend, would leave a cache stale.
VERIFY_CACHE = False

# The functions below read ``config.config``, the dict behind ``config.get``, which is
# about 70 ns faster per read. donfig stores the keys with the underscores of
# graphblas.yaml whatever spelling ``config.set`` gets. It may replace the dict, so it is
# looked up on each call.


def get_orientation(matrix):
    """Return "rowwise" or "columnwise" for a Matrix (not a TransposedMatrix).

    This reads the C library and refreshes the Matrix's cache. It is not recorded: like
    ``_nvals``, it only reads.
    """
    val = ffi.new("int32_t*")
    if status := _matrix_get(matrix.gb_obj[0], val, _HINT):
        check_status(status, matrix)  # pragma: no cover (safety)
    matrix._orientation = rv = "columnwise" if val[0] == _COLMAJOR else "rowwise"
    return rv


def known_orientation(matrix):
    """Return a Matrix's orientation from its cache, reading the C library if not cached."""
    rv = matrix._orientation
    if rv is None:
        return get_orientation(matrix)
    if VERIFY_CACHE:
        _verify(matrix, rv)
    return rv


def _verify(matrix, cached):
    if (current := get_orientation(matrix)) != cached:
        raise AssertionError(
            f"Stale orientation cache for Matrix {matrix.name}: cached {cached!r}, but it is "
            f"stored {current!r}. A path that changes a Matrix's orientation in place must "
            "call orientation.forget on it."
        )


def forget(matrix):
    """Drop a Matrix's cached orientation, after something may have changed it in place.

    Call it after a C call that can change how the Matrix is stored without
    python-graphblas setting the orientation: a GxB_Container load, a pack or an unpack, or
    a format option. With VERIFY_CACHE it reads the C library instead (see VERIFY_CACHE).
    A diagonal that did not vote (``Matrix._abstains``) votes from then on.
    """
    if VERIFY_CACHE:
        get_orientation(matrix)
    else:
        matrix._orientation = None
    matrix._abstains = False  # whatever it holds now, it votes


def global_orientation():
    """Return the orientation GrB_Matrix_new gives a Matrix with neither one row nor one column.

    That is SuiteSparse's global format, ``gb.ss.config["format"]``.
    """
    val = ffi.new("int32_t*")
    if status := _global_get(_GLOBAL, val, _HINT):  # pragma: no cover (safety)
        raise RuntimeError(f"GrB_Global_get_INT32 failed with status {status}")
    return "columnwise" if val[0] == _COLMAJOR else "rowwise"


def set_orientation(matrix, orientation):
    """Store a Matrix by ``orientation`` ("rowwise" or "columnwise"), converting its data."""
    if matrix._parent is not None:
        # A Vector or Scalar cast to a Matrix shares its handle, and SuiteSparse returns
        # GrB_SUCCESS for a rowwise set that leaves the Vector with size 1
        raise TypeError(
            f"Cannot set the orientation of {matrix.name}, a Matrix view of a "
            f"{type(matrix._parent).__name__}"
        )
    if _is_recording():
        _record_set(matrix, orientation)
    elif status := _matrix_set(matrix.gb_obj[0], _VALUES[orientation], _HINT):
        check_status(status, matrix)  # pragma: no cover (safety)
    matrix._orientation = orientation
    matrix._abstains = False  # an orientation someone chose votes


def set_new_orientation(matrix, orientation):
    """Like ``set_orientation``, for a Matrix just made, where the set often changes nothing.

    A set that changes nothing is about as fast as the get that would skip it, so this
    reads first only when a Recorder would otherwise record a set that does nothing.
    """
    if _is_recording():
        if get_orientation(matrix) != orientation:
            _record_set(matrix, orientation)
    elif status := _matrix_set(matrix.gb_obj[0], _VALUES[orientation], _HINT):
        check_status(status, matrix)  # pragma: no cover (safety)
    matrix._orientation = orientation


def _record_set(matrix, orientation):
    # Named C scalars, so a Recorder shows GrB_Matrix_set_INT32(A, GrB_COLMAJOR, ...).
    # Made on first use: importing Scalar here would be circular.
    if not _recorded_args:
        from .scalar import Scalar

        for key, name in [
            (_HINT, "GrB_STORAGE_ORIENTATION_HINT"),
            ("rowwise", "GrB_ROWMAJOR"),
            ("columnwise", "GrB_COLMAJOR"),
        ]:
            value = _HINT if key == _HINT else _VALUES[key]
            _recorded_args[key] = Scalar.from_value(value, INT32, name=name, is_cscalar=True)
    call("GrB_Matrix_set_INT32", [matrix, _recorded_args[orientation], _recorded_args[_HINT]])


def default_orientation():
    """Return ``config["matrix_orientation"]`` as "rowwise", "columnwise" or None."""
    val = config.config.get("matrix_orientation")
    if val is None or val in _ORIENTATIONS:
        return val
    if isinstance(val, str) and val.lower() in {"null", "none", ""}:
        return None  # as YAML spells None, or an environment variable can
    try:
        return get_order(val)
    except (AttributeError, ValueError):
        raise ValueError(
            "Bad value for graphblas.config['matrix_orientation'] (or the "
            f"GRAPHBLAS_MATRIX_ORIENTATION environment variable): {val!r}. "
            'Must be "rowwise", "columnwise" (or an alias such as "row", "col", "C", "F"), '
            "or None"
        ) from None


def propagates():
    """Return ``config["propagate_orientation"]`` as a bool.

    An environment variable arrives as a string unless it is a Python literal, so accept
    the usual spellings of true and false and reject the rest.
    """
    val = config.config.get("propagate_orientation")
    if val is True or val is False:
        return val
    if val in (0, 1):
        return bool(val)
    if isinstance(val, str):
        if val.lower() in {"true", "yes", "on", "1"}:
            return True
        if val.lower() in {"false", "no", "off", "0", "null", "none"}:
            return False
    raise ValueError(
        "Bad value for graphblas.config['propagate_orientation'] (or the "
        f"GRAPHBLAS_PROPAGATE_ORIENTATION environment variable): {val!r}. Must be True or False"
    )


def parse_order(order):
    """Parse an explicit ``order=`` argument; None stays None."""
    if order is None or order in _ORIENTATIONS:
        return order
    if not isinstance(order, str):
        raise TypeError(
            f'order must be "rowwise", "columnwise" or None, not {type(order).__name__}'
        )
    return get_order(order)


def _layout(matrix):
    """How a Matrix or TransposedMatrix is laid out (A.T opposite to A), for ``like``.

    None for a Matrix with one row or one column, whose layout follows its shape.
    """
    if matrix._nrows == 1 or matrix._ncols == 1:
        return None
    if matrix._is_transposed:
        return _FLIP[known_orientation(matrix._matrix)]
    return known_orientation(matrix)


def resolve_orientation(order=None, inputs=(), shape=None):
    """Return the orientation of a new Matrix, or None to keep what the C library gives.

    ``order`` is the caller's ``order=`` argument. ``inputs`` are the operation's
    arguments; only Matrix and TransposedMatrix ones vote, and the caller leaves out masks.
    ``shape`` is the new Matrix's ``(nrows, ncols)``, when the caller knows it.

    This runs for every new Matrix, so it inlines ``known_orientation``, ``propagates`` and
    ``default_orientation`` for their common cases.
    """
    if order is not None:
        return parse_order(order)
    if shape is not None and (shape[0] == 1 or shape[1] == 1):
        return None
    if inputs:
        prop = config.config.get("propagate_orientation")
        if prop is not True and prop is not False:
            prop = propagates()
        if prop:
            rule = TRANSPOSED_VOTE
            first_only = MIXED_VOTE == "first"
            agreed = None
            for x in inputs:
                if not isinstance(x, _MATRIX_TYPES) or x._nrows == 1 or x._ncols == 1:
                    continue
                if x._is_transposed:
                    if rule == "abstain":
                        continue
                    flip = rule == "effective"
                    matrix = x._matrix
                else:
                    flip = False
                    matrix = x
                if matrix._abstains:
                    continue
                # known_orientation, inlined
                vote = matrix._orientation
                if vote is None:
                    vote = get_orientation(matrix)
                elif VERIFY_CACHE:
                    _verify(matrix, vote)
                if flip:
                    vote = _FLIP[vote]
                if first_only:
                    return vote
                if agreed is None:
                    agreed = vote
                elif vote != agreed:
                    agreed = None  # mixed: the default decides
                    break
            if agreed is not None:
                return agreed
    val = config.config.get("matrix_orientation")
    if val is None or val in _ORIENTATIONS:
        return val
    return default_orientation()


def new_matrix_orientation(nrows, ncols):
    """Return the orientation ``GrB_Matrix_new`` gives a new nrows-by-ncols Matrix.

    For constructors that build their Matrix another way, such as ``from_dense``, so that
    they agree with ``Matrix(...)`` when ``resolve_orientation`` returns None.
    """
    if ncols == 1:
        return "columnwise"
    if nrows == 1:
        return "rowwise"
    return global_orientation()


def like(*inputs):
    """Return the orientation for an internal temporary computed from ``inputs``.

    It is the layout of the first input that would vote, or None if no input votes. It
    ignores the config: nobody sees a temporary, so only speed counts, and a result laid
    out like its input is made without a transpose.
    Inputs that are not Matrix or TransposedMatrix objects, such as expressions, are skipped.
    """
    # _layout uses the "effective" rule whatever TRANSPOSED_VOTE says: a temporary made
    # from A.T is laid out as A.T is (opposite to A), which makes it a copy of A's data,
    # while A's own orientation would cost a transpose. TRANSPOSED_VOTE weighs what users
    # see; a temporary is never seen.
    for x in inputs:
        if isinstance(x, _MATRIX_TYPES) and (layout := _layout(x)) is not None:
            return layout
    return None


def keeps_input_orientation(order):
    """Whether a copy of one Matrix, such as ``A.dup()``, takes A's orientation.

    It does when no ``order=`` is given and propagation is on, also for a diagonal that
    does not vote (``Matrix._abstains``): a copy keeps the orientation of what it copies.
    The C calls that copy (``GrB_Matrix_dup``) keep it already, so the caller can skip the
    get and set.
    """
    return order is None and propagates()
