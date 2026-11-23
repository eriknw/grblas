"""Tests of ``Matrix.orientation`` and of how a new Matrix gets one (core/orientation.py)."""

import pickle

import numpy as np
import pytest

import graphblas as gb
from graphblas import backend, binary, monoid, select, semiring, unary
from graphblas.core import ffi, lib
from graphblas.core import orientation as orient

from .conftest import autocompute

from graphblas import Matrix, Scalar, Vector  # isort:skip (for dask-graphblas)

suitesparse = backend == "suitesparse"
ROW = "rowwise"
COL = "columnwise"


@pytest.fixture(autouse=True)
def _default_config():
    """Run each test with the default policy and a rowwise C default, whatever the session uses.

    The C default is SuiteSparse's global format, which a session may set by column.
    """
    hint = lib.GrB_STORAGE_ORIENTATION_HINT
    prev = ffi.new("int32_t*")
    assert lib.GrB_Global_get_INT32(lib.GrB_GLOBAL, prev, hint) == 0
    assert lib.GrB_Global_set_INT32(lib.GrB_GLOBAL, lib.GrB_ROWMAJOR, hint) == 0
    try:
        with gb.config.set(matrix_orientation=None, propagate_orientation=True):
            yield
    finally:
        assert lib.GrB_Global_set_INT32(lib.GrB_GLOBAL, prev[0], hint) == 0


def make(order, nrows=3, ncols=4, dtype=int):
    """A 3x4 Matrix with entries in rows and columns that sort differently."""
    rows = [0, 0, 1, 2]
    cols = [1, 2, 0, 0]
    values = [1, 2, 3, 4]
    A = Matrix.from_coo(rows, cols, values, dtype, nrows=nrows, ncols=ncols)
    A.orientation = order
    return A


@pytest.fixture
def R():
    return make(ROW)


@pytest.fixture
def C():
    return make(COL)


def test_orientation_property(R):
    """Getting and setting ``orientation`` reads and converts the storage in place."""
    assert R.orientation == ROW
    expected = R.dup()
    for value, result in [("columnwise", COL), ("F", COL), ("rows", ROW), ("col", COL)]:
        R.orientation = value
        assert R.orientation == result
        assert R.isequal(expected, check_dtype=True)
    with pytest.raises(ValueError, match="Bad value for order"):
        R.orientation = "diagonal"
    with pytest.raises(TypeError, match="not None"):
        R.orientation = None
    with pytest.raises(TypeError, match="not int"):
        R.orientation = 1


def test_to_coo_follows_orientation(R):
    """``to_coo(sort=True)`` sorts in storage order on both backends, as documented."""
    rows, cols, values = R.to_coo()
    np.testing.assert_array_equal(rows, [0, 0, 1, 2])
    np.testing.assert_array_equal(cols, [1, 2, 0, 0])
    R.orientation = COL
    rows, cols, values = R.to_coo()
    np.testing.assert_array_equal(rows, [1, 2, 0, 0])
    np.testing.assert_array_equal(cols, [0, 0, 1, 2])
    np.testing.assert_array_equal(values, [3, 4, 1, 2])
    # A.T of a columnwise A reads rowwise
    rows, cols, values = R.T.to_coo()
    np.testing.assert_array_equal(rows, [0, 0, 1, 2])
    np.testing.assert_array_equal(cols, [1, 2, 0, 0])


@pytest.mark.parametrize("transpose", [False, True])
def test_exports_agree(R, C, transpose):
    """Every export of a columnwise Matrix matches the rowwise one, except in sort order.

    The vanilla backend's ``to_dcsr`` once assumed ``to_coo(sort=True)`` sorts by row.
    """
    if transpose:
        R, C = R.T, C.T
    for method in ["to_csr", "to_csc", "to_dcsr", "to_dcsc"]:
        for x, y in zip(getattr(R, method)(), getattr(C, method)(), strict=True):
            np.testing.assert_array_equal(x, y, err_msg=method)
    for order in [ROW, COL]:
        assert R.to_dicts(order) == C.to_dicts(order)
    np.testing.assert_array_equal(R.to_dense(0), C.to_dense(0))
    assert set(zip(*R.to_coo(), strict=True)) == set(zip(*C.to_coo(), strict=True))
    edges_r, values_r = R.to_edgelist()
    edges_c, values_c = C.to_edgelist()
    edges_r = set(zip(map(tuple, edges_r), values_r, strict=True))
    assert edges_r == set(zip(map(tuple, edges_c), values_c, strict=True))
    assert sorted(R) == sorted(C)


def test_transposed_orientation(R, C):
    """``A.T.orientation`` is the opposite of A's, the layout the transpose presents."""
    assert R.T.orientation == COL
    assert C.T.orientation == ROW
    assert R.T.T.orientation == ROW
    with pytest.raises(AttributeError):
        R.T.orientation = ROW
    # By default ("data"), A.T votes as A is stored
    assert R.T.new().orientation == ROW
    assert C.T.new().orientation == COL
    assert (C.T + C.T).new().orientation == COL


@pytest.mark.skipif("not suitesparse")
def test_ss_orientation(R, C):
    """``A.ss.orientation`` reads the same as ``A.orientation`` and is not settable."""
    assert R.ss.orientation == ROW
    assert C.ss.orientation == COL
    with pytest.raises(AttributeError):
        R.ss.orientation = COL
    R.ss.config["format"] = "by_col"
    assert R.orientation == COL


def test_matrix_constructor():
    """``Matrix(order=)`` is keyword-only, and the config default applies when it is None."""
    assert Matrix(int, 3, 4).orientation == ROW
    assert Matrix(int, 3, 4, order=COL).orientation == COL
    assert Matrix(int, 3, 4, order="C").orientation == ROW
    with pytest.raises(TypeError):
        Matrix(int, 3, 4, "columnwise")
    with gb.config.set(matrix_orientation="columnwise"):
        assert Matrix(int, 3, 4).orientation == COL
        assert Matrix(int, 3, 4, order=ROW).orientation == ROW
    with gb.config.set(matrix_orientation="F"):
        assert Matrix(int, 3, 4).orientation == COL
    with gb.config.set(matrix_orientation="diagonal"), pytest.raises(ValueError, match="config"):
        Matrix(int, 3, 4)
    with pytest.raises(ValueError, match="Bad value for order"):
        Matrix(int, 3, 4, order="diagonal")


def test_config_values():
    """Environment variables arrive as strings; their spellings of true, false and null work."""
    for val, expected in [(True, True), (False, False), (0, False), (1, True)]:
        with gb.config.set(propagate_orientation=val):
            assert orient.propagates() is expected
    for val in ["true", "True", "yes", "on", "1"]:
        with gb.config.set(propagate_orientation=val):
            assert orient.propagates() is True
    for val in ["false", "FALSE", "no", "off", "0", "null", "None"]:
        with gb.config.set(propagate_orientation=val):
            assert orient.propagates() is False
            assert (make(COL) + make(COL)).new().orientation == ROW
    for val in ["maybe", 2, 0.5]:
        with gb.config.set(propagate_orientation=val), pytest.raises(ValueError, match="propagate"):
            (make(COL) + make(COL)).new()
    for val in ["null", "None", "none", ""]:
        with gb.config.set(matrix_orientation=val):
            assert orient.default_orientation() is None


def test_config_scope():
    """``with gb.config.set(matrix_orientation=...)`` changes the default only in the block."""
    with gb.config.set(matrix_orientation=COL):
        A = Matrix(int, 3, 4)
        with gb.config.set(matrix_orientation=ROW):
            B = Matrix(int, 3, 4)
        D = Matrix(int, 3, 4)
    E = Matrix(int, 3, 4)
    assert [A.orientation, B.orientation, D.orientation, E.orientation] == [COL, ROW, COL, ROW]


@pytest.mark.skipif("not suitesparse")
def test_config_none_is_ss_format():
    """A null default leaves SuiteSparse's global format in charge, as before."""
    prev = gb.ss.config["format"]
    try:
        gb.ss.config["format"] = "by_col"
        assert Matrix(int, 3, 4).orientation == COL
        # Constructors that import agree with Matrix(...)
        assert Matrix.from_dense([[1, 2], [3, 4]]).orientation == COL
        assert Matrix.from_scalar(1, 2, 3).orientation == COL
        assert Matrix.from_scalar(1, 1, 3).orientation == ROW
        with gb.config.set(matrix_orientation=ROW):
            assert Matrix(int, 3, 4).orientation == ROW
            assert Matrix.from_dense([[1, 2], [3, 4]]).orientation == ROW
    finally:
        gb.ss.config["format"] = prev


def test_format_constructors():
    """Constructors that take a compressed format store by it on both backends."""
    for config in [{}, {"matrix_orientation": COL}, {"matrix_orientation": ROW}]:
        with gb.config.set(**config):
            assert Matrix.from_csr([0, 1, 2], [0, 1]).orientation == ROW
            assert Matrix.from_csc([0, 1, 2], [0, 1]).orientation == COL
            assert Matrix.from_dcsr([0, 2], [0, 1, 2], [0, 1]).orientation == ROW
            assert Matrix.from_dcsc([0, 2], [0, 1, 2], [0, 1]).orientation == COL
            dicts = {0: {1: 2}, 2: {0: 3}}
            assert Matrix.from_dicts(dicts).orientation == ROW
            assert Matrix.from_dicts(dicts, order=COL).orientation == COL
            assert Matrix.from_dicts([{1: 2}, {0: 3}], order=COL).orientation == COL


@pytest.mark.skipif("not suitesparse")
def test_ss_diag():
    """``gb.ss.diag(v, order=)`` gives that orientation; a Matrix input takes no order."""
    v = Vector.from_coo([0, 1], [1, 2], size=3)
    assert gb.ss.diag(v).orientation == ROW
    assert gb.ss.diag(v, order=COL).orientation == COL
    with gb.config.set(matrix_orientation=COL):
        assert gb.ss.diag(v).orientation == COL
    with pytest.raises(TypeError, match="from a Vector"):
        gb.ss.diag(make(ROW), order=COL)


@pytest.mark.parametrize("order", [ROW, COL])
@pytest.mark.parametrize("how", ["explicit", "default"])
def test_constructors(order, how):
    """Every constructor that takes ``order=`` gives that orientation, or the default."""
    kwargs = {"order": order} if how == "explicit" else {}
    other = ROW if order == COL else COL
    dense = np.arange(12).reshape(3, 4)
    with gb.config.set(matrix_orientation=order if how == "default" else other):
        results = {
            "Matrix": Matrix(int, 3, 4, **kwargs),
            "from_coo": Matrix.from_coo([0, 2], [1, 3], [1, 2], **kwargs),
            "from_coo scalar": Matrix.from_coo([0, 2], [1, 3], 1, nrows=3, ncols=4, **kwargs),
            "from_edgelist": Matrix.from_edgelist([(0, 1), (2, 3)], **kwargs),
            "from_scalar": Matrix.from_scalar(5, 3, 4, **kwargs),
            "from_dense": Matrix.from_dense(dense, **kwargs),
            "from_dense missing": Matrix.from_dense(dense, 0, **kwargs),
            "Vector.diag": Vector.from_coo([0, 1], [1, 2], size=3).diag(1, **kwargs),
        }
    for key, A in results.items():
        assert A.orientation == order, key
    np.testing.assert_array_equal(results["from_dense"].to_dense(), dense)
    assert results["from_scalar"].reduce_scalar().new() == 60


@pytest.mark.parametrize("order", [ROW, COL])
def test_dup(order):
    """``A.dup()`` keeps A's orientation, and ``order=`` converts in the same copy."""
    A = make(order)
    other = ROW if order == COL else COL
    assert A.dup().orientation == order
    assert A.dup(float).orientation == order
    assert A.dup(mask=A.S).orientation == order
    assert A.dup(clear=True).orientation == order
    for kwargs in [{}, {"dtype": float}, {"mask": A.S}, {"clear": True}]:
        B = A.dup(order=other, **kwargs)
        assert B.orientation == other, kwargs
        if not kwargs.get("clear"):
            assert B.isequal(A), kwargs
    with gb.config.set(propagate_orientation=False, matrix_orientation=other):
        assert A.dup().orientation == other
        assert A.dup(float).orientation == other
    with gb.config.set(propagate_orientation=False):
        # No default: A.dup() keeps what GrB_Matrix_dup gives (A's), dup(dtype) a new Matrix
        assert A.dup().orientation == order
        assert A.dup(float).orientation == ROW


def _expressions(A, B, K):
    """Expressions with Matrix inputs A and B (3x4) and K (4x3), none transposed."""
    return {
        "ewise_add": A.ewise_add(B),
        "ewise_mult": A.ewise_mult(B, binary.times),
        "ewise_union": A.ewise_union(B, binary.plus, 0, 0),
        "infix |": A.dup(bool) | B.dup(bool),
        "infix &": A.dup(bool) & B.dup(bool),
        "monoid(|)": monoid.plus(A | B),
        "infix +": A + B,
        "mxm": A.mxm(K),
        "infix @": A @ K,
        "kronecker": A.kronecker(B),
    }


@pytest.mark.parametrize("order", [ROW, COL])
def test_expressions_propagate(order):
    """A new Matrix takes the orientation its Matrix inputs agree on."""
    A = make(order)
    B = make(order)
    other = ROW if order == COL else COL
    exprs = _expressions(A, B, make(order, nrows=4, ncols=3))
    exprs.update(
        {
            "apply": unary.ainv(A),
            "apply bind": binary.plus(A, 1),
            "select": select.offdiag(A),
            "extract": A[[0, 2], :],
            "extract slice": A[:2, 1:],
            "assign recipe": A.reposition(1, 1),
            "power": make(order, ncols=3).power(2, semiring.plus_times),
        }
    )
    for key, expr in exprs.items():
        assert expr.new().orientation == order, key
        assert expr.new(order=other).orientation == other, key
        assert expr.new(float, mask=None, order=other).orientation == other, key
        assert expr.dup().orientation == order, key
        assert expr.dup(order=other).orientation == other, key
        assert expr.dup(clear=True).orientation == order, key
        assert expr.dup(clear=True, order=other).orientation == other, key
        # the values do not depend on the orientation
        assert expr.new(order=other).isequal(expr.new()), key


def test_mixed_inputs(R, C, monkeypatch):
    """Inputs that disagree give the default; ``MIXED_VOTE = "first"`` gives the first."""
    for key, expr in _expressions(R, C, make(COL, nrows=4, ncols=3)).items():
        assert expr.new().orientation == ROW, key
        with gb.config.set(matrix_orientation=COL):
            assert expr.new().orientation == COL, key
    monkeypatch.setattr(orient, "MIXED_VOTE", "first")
    assert (R + C).new().orientation == ROW
    assert (C + R).new().orientation == COL
    with gb.config.set(matrix_orientation=ROW):
        assert (C + R).new().orientation == COL
    # "first" reads one orientation; "default" must read both. Count in the resolver alone:
    # under a Recorder, making the Matrix reads once more.
    # Uncached, so each vote reads the C library.
    calls = []
    get = orient._matrix_get
    monkeypatch.setattr(orient, "_matrix_get", lambda *args: calls.append(1) or get(*args))
    monkeypatch.setattr(orient, "VERIFY_CACHE", False)
    C._orientation = R._orientation = None
    assert orient.resolve_orientation(None, [C, R], (3, 4)) == COL
    assert len(calls) == 1
    monkeypatch.setattr(orient, "MIXED_VOTE", "default")
    C._orientation = R._orientation = None
    calls.clear()
    assert orient.resolve_orientation(None, [C, R], (3, 4)) is None  # the C default
    assert len(calls) == 2
    # Cached, no vote reads the C library
    calls.clear()
    assert orient.resolve_orientation(None, [C, R], (3, 4)) is None
    assert not calls


def test_propagation_off(C):
    """With ``propagate_orientation=False``, inputs do not vote; the default decides."""
    with gb.config.set(propagate_orientation=False):
        assert (C + C).new().orientation == ROW
        assert C.T.new().orientation == ROW
        assert C[:2, :2].new().orientation == ROW
        assert C.S.new().orientation == ROW
        with gb.config.set(matrix_orientation=COL):
            assert (C + C).new().orientation == COL
        assert (C + C).new(order=COL).orientation == COL


@pytest.mark.parametrize("rule", ["data", "effective", "abstain"])
@pytest.mark.parametrize("order", [ROW, COL])
def test_transposed_inputs(rule, order, monkeypatch):
    """``A.T`` votes A's orientation ("data"), the flipped one ("effective"), or none."""
    monkeypatch.setattr(orient, "TRANSPOSED_VOTE", rule)
    A = make(order)
    other = ROW if order == COL else COL
    expected = {"data": order, "effective": other, "abstain": ROW}[rule]
    assert A.T.new().orientation == expected
    assert A.T.dup().orientation == expected
    assert A.T.dup(clear=True).orientation == expected
    assert A.T.new(order=order).orientation == order
    assert A.T.new(order=other).orientation == other
    assert A.T.dup(clear=True, order=other).orientation == other
    assert unary.ainv(A.T).new().orientation == expected
    assert A.T[:2, :2].new().orientation == expected
    # A @ A.T: the votes agree under "data", disagree under "effective" (the default,
    # rowwise), and only A votes under "abstain"
    assert (A @ A.T).new().orientation == {"data": order, "effective": ROW, "abstain": order}[rule]
    assert A.T.new(order=other).isequal(A.T.new())


@pytest.mark.parametrize("default", [None, ROW, COL])
def test_vector_shapes(default):
    """A Matrix with one row or column keeps SuiteSparse's choice unless ``order=`` is given.

    SuiteSparse stores n-by-1 (including 1-by-1) by column and 1-by-n by row whatever its
    global format, as SuiteSparse's MATLAB interface does.
    """
    with gb.config.set(matrix_orientation=default):
        assert Matrix(int, 5, 1).orientation == COL
        assert Matrix(int, 1, 1).orientation == COL
        assert Matrix(int, 1, 5).orientation == ROW
        assert Matrix(int, 5, 1, order=ROW).orientation == ROW
        assert Matrix(int, 1, 5, order=COL).orientation == COL
        assert Matrix.from_scalar(1, 1, 5).orientation == ROW
        assert Matrix.from_scalar(1, 5, 1).orientation == COL
        assert Matrix.from_dense([[1, 2, 3]]).orientation == ROW
        assert Matrix.from_dense([[1], [2]]).orientation == COL
        assert Vector.from_coo([0], [1], size=1).diag().orientation == COL
        for order in [ROW, COL]:
            A = make(order)
            # propagation does not override the shape rule either
            assert A[:, [0]].new().orientation == COL
            assert A[[0], :].new().orientation == ROW
            assert A.T[:, [0]].new().orientation == COL
            assert A[:, [0]].new(order=ROW).orientation == ROW
            assert A[:, [0]].dup(clear=True).orientation == COL
            # a copy keeps the orientation, as GrB_Matrix_dup does
            B = A[[0], :].new(order=COL)
            assert B.dup().orientation == COL
            assert B.dup(float).orientation == COL


@pytest.mark.skipif("not suitesparse")
def test_views_refuse_orientation():
    """A Vector or Scalar cast to a Matrix shares its handle; setting it would corrupt it."""
    v = Vector.from_coo([0, 3], [1, 2], size=5)
    M = v._as_matrix()
    assert M.orientation == COL
    with pytest.raises(TypeError, match="view of a Vector"):
        M.orientation = ROW
    assert v.size == 5
    assert v._size == 5
    assert v.nvals == 2
    s = Scalar.from_value(1, is_cscalar=False)  # pragma: is_grbscalar (a C scalar copies)
    with pytest.raises(TypeError, match="view of a Scalar"):
        s._as_matrix().orientation = ROW
    assert s.value == 1


def test_orientation_cache(R, monkeypatch):
    """Each path that changes a Matrix's orientation in place calls ``orientation.forget``.

    The test suite runs with VERIFY_CACHE, so ``forget`` refreshes the cache instead of
    clearing it, and a stale cache raises wherever it is used.
    """
    assert orient.VERIFY_CACHE  # set by conftest.py
    assert R._orientation == ROW
    assert R.dup()._orientation == ROW
    assert R.T.new()._orientation == ROW
    if suitesparse:
        R.ss.config["format"] = "by_col"
        assert R._orientation == COL
        assert (R + R).new().orientation == COL
        info = R.ss.unpack("csr")
        assert R._orientation == ROW
        R.ss.pack_csr(**info)
        assert R._orientation == ROW
        assert (R + R).new().orientation == ROW
        info = R.ss.unpack("csc")
        R.ss.pack_any(**info)
        assert (R + R).new().orientation == COL
        col = Matrix.from_coo([0, 2], [0, 0], [1, 2], nrows=3, ncols=1)
        col.ss.config["format"] = "by_row"
        col._as_vector()
        assert col._orientation == COL
        assert col.orientation == COL
    # A raw C call bypasses the cache; VERIFY_CACHE catches the stale value
    hint = lib.GrB_STORAGE_ORIENTATION_HINT
    D = make(ROW)
    assert lib.GrB_Matrix_set_INT32(D.gb_obj[0], lib.GrB_COLMAJOR, hint) == 0
    with pytest.raises(AssertionError, match="Stale orientation cache"):
        (D + D).new()
    # The check read the C library, which refreshed the cache; make it stale again
    assert D._orientation == COL
    assert lib.GrB_Matrix_set_INT32(D.gb_obj[0], lib.GrB_ROWMAJOR, hint) == 0
    monkeypatch.setattr(orient, "VERIFY_CACHE", False)
    assert (D + D).new().orientation == COL  # stale: the wrong orientation, right values
    assert (D + D).new().isequal((make(ROW) + make(ROW)).new())
    assert D.orientation == ROW  # reading refreshes the cache
    assert (D + D).new().orientation == ROW


def test_forget():
    """``orientation.forget`` after an in-place change through C leaves no stale cache."""
    hint = lib.GrB_STORAGE_ORIENTATION_HINT
    D = make(ROW)
    assert lib.GrB_Matrix_set_INT32(D.gb_obj[0], lib.GrB_COLMAJOR, hint) == 0
    orient.forget(D)
    assert (D + D).new().orientation == COL


@pytest.mark.parametrize(
    "how", ["Matrix", "from_coo", "from_csr", "from_dcsr", "diag", "outer", "pickle"]
)
def test_verify_cache_fills_new_matrices(how):
    """Under VERIFY_CACHE a new Matrix starts with its orientation cached, also where the
    default leaves it unknown, so an in-place change without ``forget`` is caught at the next
    use.
    """
    assert orient.VERIFY_CACHE  # set by conftest.py
    B = Matrix.from_coo([0, 1], [1, 2], [1, 2], nrows=3, ncols=4)
    v = Vector.from_coo([0, 2], [1, 2], size=3)
    w = Vector.from_coo([1, 3], [1, 2], size=4)
    A = {
        "Matrix": lambda: Matrix(int, 3, 4),
        "from_coo": lambda: B,
        "from_csr": lambda: Matrix.from_csr([0, 1, 2, 2], [1, 2], [1, 2], ncols=4),
        "from_dcsr": lambda: Matrix.from_dcsr([0, 1], [0, 1, 2], [1, 2], [1, 2], nrows=3, ncols=4),
        "diag": lambda: Vector.from_coo([0, 2], [1, 2], size=4).diag(),
        # A result with no Matrix input; an input that votes caches the result's orientation
        "outer": lambda: v.outer(w).new(),
        "pickle": lambda: pickle.loads(pickle.dumps(B)),
    }[how]()
    assert A._orientation == ROW
    hint = lib.GrB_STORAGE_ORIENTATION_HINT
    assert lib.GrB_Matrix_set_INT32(A.gb_obj[0], lib.GrB_COLMAJOR, hint) == 0
    # A diagonal from a Vector does not vote, but a temporary laid out like it reads its cache
    use = (lambda: A.isequal(A)) if how == "diag" else (A + A).new
    with pytest.raises(AssertionError, match="Stale orientation cache"):
        use()


def test_global_orientation():
    """``Matrix()`` reads SuiteSparse's global orientation each time; nothing caches it.

    Under the vanilla backend a raw GrB_Global_set is the only way to change it, so a cache
    would go stale and leave a new Matrix stored the other way from what it reports.
    """
    hint = lib.GrB_STORAGE_ORIENTATION_HINT
    R = make(ROW)
    assert orient.global_orientation() == ROW
    assert (R + R).new().orientation == ROW
    if suitesparse:
        gb.ss.config["format"] = "by_col"
        try:
            assert orient.global_orientation() == COL
            assert (R + R).new().orientation == ROW
            assert Matrix(int, 3, 4).orientation == COL
        finally:
            gb.ss.config["format"] = "by_row"
    assert lib.GrB_Global_set_INT32(lib.GrB_GLOBAL, lib.GrB_COLMAJOR, hint) == 0
    try:
        assert orient.global_orientation() == COL
        for M in [
            (R + R).new(),
            (R @ R.T).new(),
            unary.ainv(R).new(),
            R.dup(float),
            Matrix(int, 3, 4, order=ROW),
        ]:
            assert M._orientation == ROW
            assert M.orientation == ROW
        assert Matrix(int, 3, 4).orientation == COL
    finally:
        assert lib.GrB_Global_set_INT32(lib.GrB_GLOBAL, lib.GrB_ROWMAJOR, hint) == 0


@pytest.mark.parametrize("order", [ROW, COL])
def test_cache_paths(order):
    """Each path that sets or changes a Matrix's orientation leaves its cache right.

    VERIFY_CACHE checks a cached value only where it is used, so this uses each one.
    """
    other = ROW if order == COL else COL

    def check(M, expected=None):
        """The cache agrees with C (or is empty), and C agrees with ``expected`` if given."""
        val = ffi.new("int32_t*")
        assert lib.GrB_Matrix_get_INT32(M.gb_obj[0], val, lib.GrB_STORAGE_ORIENTATION_HINT) == 0
        actual = COL if val[0] == lib.GrB_COLMAJOR else ROW
        assert M._orientation in {actual, None}
        if expected is not None:
            assert actual == expected
        # a vote reads the cache, and VERIFY_CACHE checks it
        assert (M + M).new().orientation == actual
        assert M.orientation == actual
        assert M._orientation == actual

    A = make(order)
    check(A, order)
    check(A.dup(), order)
    A.orientation = other
    check(A, other)
    with gb.config.set(matrix_orientation=other):
        check(Matrix(int, 3, 4), other)
        check(Matrix.from_coo([0, 2], [1, 3], [1, 2], nrows=3, ncols=4), other)
    if not suitesparse:
        return
    A = make(order)
    A.ss.config["format"] = "by_col" if other == COL else "by_row"
    check(A, other)
    for fmt in ["csr", "csc", "hypercsr", "hypercsc", "bitmapr", "bitmapc", "fullr", "fullc"]:
        A = Matrix.from_dense(np.arange(12).reshape(3, 4), order=order)
        A.orientation  # fill the cache
        info = A.ss.unpack(fmt)
        A.ss.pack_any(**info)
        expected = COL if fmt.endswith("c") else ROW
        check(A, expected)
    # GxB_Matrix_sort stores its outputs in the direction it sorts, whatever they were
    A = make(order)
    with gb.config.set(matrix_orientation=other):
        for direction in [ROW, COL]:
            for M in A.ss.sort(order=direction):
                check(M)
    # _as_vector stores a one-column Matrix by column
    M = Matrix.from_coo([0, 2], [0, 0], [1, 2], nrows=3, ncols=1, order=ROW)
    M._as_vector()
    assert M._orientation == COL
    assert M.orientation == COL


def test_from_scalar_scalar_dimensions():
    """``from_scalar`` with Scalar dimensions makes a Matrix with int dimensions.

    The SuiteSparse import kept the Scalar, which an operation's result then inherited.
    """
    A = Matrix.from_scalar(1, Scalar.from_value(3), Scalar.from_value(4))
    assert type(A._nrows) is int
    assert type(A._ncols) is int
    B = (A + A).new()
    assert (type(B._nrows), type(B._ncols)) == (int, int)
    assert B.shape == (3, 4)


def test_vote_counting():
    """Three or more votes: one disagreement makes the inputs mixed for good."""
    R, C = make(ROW), make(COL)
    assert orient.resolve_orientation(None, [R, C, C], (3, 4)) is None
    assert orient.resolve_orientation(None, [C, R, C], (3, 4)) is None
    assert orient.resolve_orientation(None, [C, C, C], (3, 4)) == COL
    with gb.config.set(matrix_orientation=COL):
        assert orient.resolve_orientation(None, [C, C, R], (3, 4)) == COL
    with gb.config.set(matrix_orientation=ROW):
        assert orient.resolve_orientation(None, [R, C, C], (3, 4)) == ROW
    if suitesparse:
        assert gb.ss.concat([[R, C, C]]).orientation == ROW
        assert gb.ss.concat([[C, C, C]]).orientation == COL
    # A Matrix with one row or one column does not vote, whatever it is stored as
    row = Matrix.from_coo([0], [1], [1], nrows=1, ncols=4, order=COL)
    col = Matrix.from_coo([1], [0], [1], nrows=3, ncols=1, order=ROW)
    assert row.orientation == COL
    assert col.orientation == ROW
    for inputs in [[row, R], [R, row], [col, R], [R, col, row]]:
        assert orient.resolve_orientation(None, inputs, (3, 4)) == ROW
        assert orient.resolve_orientation(None, [*inputs, C], (3, 4)) is None
    assert orient.resolve_orientation(None, [row, col], (3, 4)) is None
    assert col.mxm(row).new().orientation == ROW  # the C default, not row's or col's


def _temporaries_by_column(records):
    """Map each Matrix an operation wrote into during ``records`` to: was it set columnwise?

    Only matrices with more than one row and column count; P in first/last is built, not
    written by an operation.
    """
    new = {}
    for line in records:
        if line.startswith("GrB_Matrix_new(&"):
            name, _, nrows, ncols = line[len("GrB_Matrix_new(&") : -2].split(", ")
            if int(nrows) > 1 and int(ncols) > 1:
                new[name] = False
        elif line.startswith("GrB_Matrix_set_INT32(") and "GrB_COLMAJOR" in line:
            new[line[len("GrB_Matrix_set_INT32(") :].split(",")[0]] = True
    ops = ("GrB_Matrix_apply", "GrB_Matrix_eWise", "GrB_mxm", "GrB_Matrix_select")
    written = {line.split("(")[1].split(",")[0] for line in records if line.startswith(ops)}
    return {name: new[name] for name in written if name in new}


@pytest.mark.parametrize("aggname", ["first", "last", "argmin", "argmax"])
def test_agg_temporaries(C, aggname):
    """The agg recipes lay out their Matrix temporaries like their columnwise input."""
    agg = getattr(gb.agg, aggname)
    with gb.config.set(propagate_orientation=False), gb.Recorder() as rec:
        C.reduce_rowwise(agg).new(name="out_rows")
        C.reduce_columnwise(agg).new(name="out_cols")
    temps = _temporaries_by_column(rec.data)
    assert all(temps.values()), (temps, rec.data)
    if not suitesparse:
        # first, last, argmin and argmax each make one through an apply
        assert temps, rec.data


def test_to_dense_temporary(C):
    """``to_dense(fill_value)`` fills a rowwise temporary, read out rowwise without a transpose."""
    with gb.Recorder() as rec:
        dense = C.to_dense(0)
    assert not [line for line in rec.data if "GrB_COLMAJOR" in line], rec.data
    np.testing.assert_array_equal(dense, make(ROW).to_dense(0))


def test_temporaries_follow_inputs(C):
    """Internal temporaries take their input's layout whatever the config, so no transpose.

    A Recorder shows the set on each temporary that the default would make rowwise.
    """
    D = C.dup()
    for config in [{}, {"propagate_orientation": False}, {"matrix_orientation": ROW}]:
        with gb.config.set(**config), gb.Recorder() as rec:
            assert C.isequal(D)
            assert C.isclose(D)
            assert C.T.isequal(D.T)
        sets = [line for line in rec.data if "GrB_Matrix_set_INT32" in line]
        # M_isequal and M_isclose for C; C.T reads rowwise, so its M_isequal needs no set
        assert len(sets) == 2, (config, rec.data)
        assert all("GrB_COLMAJOR" in line for line in sets), sets
    # The agg recipes
    expected = C.reduce_rowwise(monoid.min).new()
    with gb.config.set(propagate_orientation=False), gb.Recorder() as rec:
        result = C.reduce_columnwise(gb.agg.argmin).new()
        C.reduce_rowwise(gb.agg.first).new()
    assert result.size == 4
    assert expected.size == 3
    sets = [line for line in rec.data if "GrB_Matrix_set_INT32" in line]
    assert sets, rec.data
    assert all("GrB_COLMAJOR" in line for line in sets), sets


def test_vectors_scalars_masks_do_not_vote(C):
    """Only Matrix inputs with two or more rows and columns vote."""
    v = Vector.from_coo([0, 1], [1, 2], size=3)
    w = Vector.from_coo([0, 3], [1, 2], size=4)
    assert v.outer(w).new().orientation == ROW
    assert v.outer(w).new(order=COL).orientation == COL
    with gb.config.set(matrix_orientation=COL):
        assert v.outer(w).new().orientation == COL
    # the mask does not vote
    R = make(ROW)
    assert unary.ainv(R).new(mask=C.S).orientation == ROW
    # a Scalar operand does not vote
    assert binary.plus(C, Scalar.from_value(1)).new().orientation == COL
    # one-row and one-column matrices do not vote
    col = C[:, [0]].new()
    assert col.shape == (3, 1)
    assert col.orientation == COL  # SuiteSparse stores n-by-1 by column anyway
    row = make(COL)[[0], :].new()
    assert row.shape == (1, 4)
    assert col.mxm(row).new().orientation == ROW
    assert make(ROW).ewise_add(col.mxm(row).new()).new().orientation == ROW


def test_diagonals_from_vectors_do_not_vote(C, monkeypatch):
    """A diagonal Matrix made from a Vector without ``order=`` does not vote, so scaling a
    Matrix by it keeps that Matrix's orientation instead of making a mixed vote that the
    default decides. With ``order=``, or once its orientation is set, it votes.
    """
    v = Vector.from_coo([0, 1, 3], [1, 2, 3], size=4)
    w = Vector.from_coo([0, 2], [1, 2], size=3)
    assert v.diag().orientation == ROW  # the default
    assert (C @ v.diag()).new().orientation == COL
    assert (w.diag() @ C).new().orientation == COL
    assert semiring.any_times(C @ v.diag().T).new().orientation == COL
    assert (C.T @ w.diag()).new().orientation == COL
    assert (w.diag(1) @ v.diag()).new().orientation == ROW  # no vote: the default
    with gb.config.set(matrix_orientation=COL):
        assert (w.diag(1) @ v.diag()).new().orientation == COL
        assert (make(ROW) @ v.diag()).new().orientation == ROW
    if suitesparse:
        assert (C @ gb.ss.diag(v)).new().orientation == COL
        assert (C @ gb.ss.diag(v, order=ROW)).new().orientation == ROW
        D = gb.ss.diag(v)
        D.ss.config["hyper_switch"] = 0.5  # options other than the format leave it out
        D.ss.config["sparsity_control"] = "sparse"
        assert (C @ D).new().orientation == COL
        D.ss.config["format"] = "by_row"
        assert (C @ D).new().orientation == ROW
    # order= makes it vote: mixed, so the default decides
    assert (C @ v.diag(order=ROW)).new().orientation == ROW
    assert (C @ v.diag(order=COL)).new().orientation == COL
    D = v.diag()
    D.orientation = ROW
    assert (C @ D).new().orientation == ROW
    monkeypatch.setattr(orient, "MIXED_VOTE", "first")
    assert (w.diag() @ C).new().orientation == COL
    assert (w.diag(order=ROW) @ C).new().orientation == ROW


def test_update_keeps_orientation(R, C):
    """``C << expr`` and ``C(...) << expr`` never change C's orientation."""
    for out_order, inputs in [(ROW, C), (COL, R)]:
        out = make(out_order)
        out << inputs + inputs
        assert out.orientation == out_order
        out(inputs.S, accum=binary.plus) << inputs.T.T
        assert out.orientation == out_order
        out(binary.plus) << inputs
        assert out.orientation == out_order
        out[:2, :2] << inputs[1:, 1:3].new()
        assert out.orientation == out_order
        out(inputs.V)[:, :] = 7
        assert out.orientation == out_order
        out.update(unary.ainv(inputs))
        assert out.orientation == out_order
        del out[0, :]
        assert out.orientation == out_order


@pytest.mark.parametrize("order", [ROW, COL])
def test_mask_new(order):
    """``Mask.new`` of a Matrix mask takes its Matrix's orientation, or ``order=``."""
    A = make(order)
    other = ROW if order == COL else COL
    B = make(order)
    B[1, 1] = 0
    for mask in [A.S, A.V, ~A.S, ~A.V]:
        assert mask.new().orientation == order
        assert mask.new(complement=True).orientation == order
        assert mask.new(order=other).orientation == other
        for mask2 in [B.S, B.V, ~B.S, ~B.V]:
            assert mask.new(mask=mask2).orientation == order
            val = mask.new(mask=mask2, order=other)
            assert val.orientation == other
            assert val.isequal(mask.new(mask=mask2))
            assert mask.new(mask=mask2, complement=True, order=other).orientation == other
    # mask= does not vote, whatever its kind: the result follows the mask being made new
    E = make(other)
    for mask in [A.S, A.V, ~A.S, ~A.V]:
        for mask2 in [E.S, E.V, ~E.S, ~E.V]:
            assert mask.new(mask=mask2).orientation == order, (mask, mask2)
            assert mask.new(mask=mask2, complement=True).orientation == order
        # mask1 & mask2 is laid out as mask1's Matrix
        assert (mask & E.S).parent.orientation == order
    v = Vector.from_coo([0], [1], size=3)
    assert v.S.new().size == 3
    with pytest.raises(TypeError, match="Matrix mask"):
        v.S.new(order=COL)


def test_index_expr(C):
    """``A[...].new(order=)`` and ``input_mask=`` work together."""
    assert C[[0, 1], :].new().orientation == COL
    assert C[[0, 1], :].new(order=ROW).orientation == ROW
    D = C[:, :].new(input_mask=C.S, order=ROW)
    assert D.orientation == ROW
    assert D.isequal(C)
    with pytest.raises(TypeError, match="cannot both"):
        C[:, :].new(mask=C.S, input_mask=C.S, order=ROW)
    v = C[0, :]
    assert v.new().size == 4
    with pytest.raises(TypeError):
        v.new(order=ROW)


@autocompute
@pytest.mark.parametrize("order", [ROW, COL])
def test_autocompute_cache(order):
    """``.new(order=)`` honors the order when it hands out the value autocompute cached."""
    A = make(order)
    other = ROW if order == COL else COL
    for make_expr in [lambda: A.ewise_add(A), lambda: A + A, lambda: A.T.T.ewise_mult(A)]:
        expr = make_expr()
        assert expr.nvals == 4  # computes and caches the value
        assert expr._value is not None
        assert expr.orientation == order
        cached = expr._value
        B = expr.new(order=other)
        assert B is cached
        assert B.orientation == other
        assert expr._value is None
        # The default applies to the cached value, as it does to a computed one
        expr = make_expr()
        assert expr.nvals == 4
        with gb.config.set(propagate_orientation=False, matrix_orientation=other):
            assert expr.new().orientation == other
        expr = make_expr()
        assert expr.nvals == 4
        assert expr.new().orientation == order


def test_new_tells_matrix_expressions_by_type():
    """``BaseExpression.new`` takes ``order=``, and orients a value autocompute cached, only
    for an expression that makes a Matrix, not for every expression with two dimensions.
    """
    from graphblas.core.base import BaseExpression

    class TwoD(BaseExpression):
        """A 2-d expression whose result is not a Matrix."""

        ndim = 2
        output_type = Vector

    v = Vector.from_coo([0, 2], [1, 2], size=3)
    expr = TwoD("apply", None, [v, None, None], dtype=v.dtype, expr_repr="{0.name}")
    expr._value = v  # as autocompute leaves it
    with pytest.raises(TypeError, match="order= is only for a new Matrix, not a Vector"):
        expr.new(order=ROW)
    assert expr.new() is v


@pytest.mark.parametrize("order", [ROW, COL])
def test_pickle(order):
    """Pickling keeps the orientation on both backends."""
    A = make(order)
    B = pickle.loads(pickle.dumps(A))
    assert B.orientation == order
    assert B.isequal(A, check_dtype=True)
    if not suitesparse:
        # A pickle from before the orientation was saved
        func, (pieces, name) = A.__reduce__()
        B = func(pieces[:6], name)
        assert B.orientation == ROW
        assert B.isequal(A, check_dtype=True)


def test_recorder():
    """A Recorder records each set that changes the orientation, and only those."""
    with gb.Recorder() as rec:
        A = Matrix(int, 3, 4, name="A", order=COL)
        Matrix(int, 3, 4, name="B", order=ROW)
        A.orientation = ROW
    assert rec.data == [
        "GrB_Matrix_new(&A, GrB_INT64, 3, 4);",
        "GrB_Matrix_set_INT32(A, GrB_COLMAJOR, GrB_STORAGE_ORIENTATION_HINT);",
        "GrB_Matrix_new(&B, GrB_INT64, 3, 4);",
        "GrB_Matrix_set_INT32(A, GrB_ROWMAJOR, GrB_STORAGE_ORIENTATION_HINT);",
    ]


@pytest.mark.skipif("not suitesparse")
@pytest.mark.parametrize("order", [ROW, COL])
def test_ss_concat_and_reshape(order):
    """``gb.ss.concat`` takes the tiles' orientation or ``order=``; ``ss.reshape`` keeps A's."""
    A = make(order)
    other = ROW if order == COL else COL
    assert gb.ss.concat([[A, A], [A, A]]).orientation == order
    assert gb.ss.concat([[A, A]], order=other).orientation == other
    assert gb.ss.concat([[A, make(other)]]).orientation == ROW
    v = Vector.from_coo([0], [1], size=3)
    # The Vector tile does not vote
    assert gb.ss.concat([[A, v]]).orientation == order
    with pytest.raises(TypeError, match="into a Matrix"):
        gb.ss.concat([v, v], order=COL)
    for reshape_order in [ROW, COL]:
        assert A.ss.reshape(4, 3, reshape_order).orientation == order
        assert A.ss.reshape(2, 6, order=reshape_order).orientation == order
    with gb.config.set(propagate_orientation=False, matrix_orientation=other):
        assert A.ss.reshape(4, 3).orientation == other
        assert gb.ss.concat([[A, A]]).orientation == other
    expected = A.ss.reshape(4, 3)
    A.ss.reshape(4, 3, inplace=True)
    assert A.orientation == order
    assert A.isequal(expected)


def test_reduce_and_vectors_unaffected(C):
    """Results that are not Matrix objects do not take ``order=``."""
    with pytest.raises(TypeError):
        C.reduce_rowwise(monoid.plus).new(order=COL)
    with pytest.raises(TypeError):
        C.reduce_scalar(monoid.plus).new(order=COL)
