"""Reference data for the MATLAB O1 ports (tests/ValidationsO1Test.m): the double-double oracle layer.

Run from the library root with the NuGApy venv:
    .venv/bin/python -I NuGA-MATLAB/tools/reference/gen_validations_o1.py NuGA-MATLAB/tests/data_validations_o1.json

Ported modules: validations/dd.py, harness.py, evaluator_base.py, oracle_common.py, bivectors_oracle.py.

* ``dd``: double-double scalars and matrix functions on explicit inputs, as decimal strings with 40 digits
  (compare to ~1e-28 relative; the MATLAB port uses vpa at 34 digits).
* ``harness``: oracle value classes (compare / distance / describe), the eigen oracle, complex rank/nullspace and
  the Plucker kernels on explicit inputs.
* ``base``: evaluator_base module functions (mix_seed, fmt, quantiles, sign test, summaries, report cells).
* ``common``: oracle_common helpers and the configuration list.
* ``bivector``: bivectors_oracle module functions (pfaffian, bch, arnoldi, numerical support, ...).
* ``fixed``: the bivector catalog on explicit trial inputs drawn by Python (no perturbations, kappa = 1): every
  operation's truth in both frames, and every contestant's outcome and algorithmic error.
* ``runs``: the bivector oracle run for get_witt_configurations(2, 4), RUN_TRIALS trials, seed 42: one row per
  (operation, contestant) with the outcome counts and the maximum errors. MATLAB's random streams differ, so the
  rows are compared by name, order, pass flag and the order of magnitude of the errors.

Matrices are {"rows", "cols", "data"} with the data in column-major order; DD numbers are strings.
Non-finite floats are written as the strings "NaN", "Infinity" and "-Infinity" (strict JSON).
"""
from __future__ import annotations

import json
import math
import sys
import time
import warnings

import numpy as np

from nuga.spaces.witt import WittQuadraticSpace
from nuga.validations import bivectors_oracle as bo
from nuga.validations import evaluator_base as eb
from nuga.validations import oracle_common as oc
from nuga.validations.dd import DDMatrix, ONE, ZERO, PI, ctx, dd, describe, inv_sqrt, sign, abs_squared
from nuga.validations.harness import (
    BladeListValue, BladeValue, ComplexDDAlgebra, DecisionValue, EigenEntry, EigenOracle, EigenpairListValue,
    EigenpairTruthValue, EigenSetValue, InvariantListValue, LogarithmValue, MatrixValue, OperationKind,
    OracleKernels, Outcome, ResidualValue, ScalarValue, Score, SimilitudeValue, SpanListValue, SpanValue,
    StorageValue, SubspaceListValue, TextValue, TrialRecord, UndefinedValue,
)
from nuga.validations.random import CsRandom

warnings.filterwarnings("ignore", category=RuntimeWarning)

RUN_MIN, RUN_MAX, RUN_TRIALS, SEED = 2, 4, 6, 42
FIXED_CONFIGS = [("Minkowski", 3), ("Euclidean", 3), ("Split Witt(2,2)", 4)]
FIXED_TRIALS = 3


# ---------------------------------------------------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------------------------------------------------

def f(x) -> object:
    x = float(x)
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Infinity" if x > 0 else "-Infinity"
    return x


def s(x) -> str:
    """A DD real as a 40-digit decimal string."""
    return ctx.nstr(x, 40, strip_zeros=False) if ctx.isfinite(x) else ("NaN" if ctx.isnan(x) else
                                                                        ("Infinity" if x > 0 else "-Infinity"))


def sc(z) -> list:
    """A DD real or complex number as [re, im] strings."""
    if isinstance(z, type(ctx.mpc(0))):
        return [s(z.real), s(z.imag)]
    return [s(z), s(ZERO)]


def mat(m) -> dict:
    a = np.asarray(m, dtype=float)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    return {"rows": a.shape[0], "cols": a.shape[1], "data": [f(x) for x in a.ravel(order="F")]}


def ddmat(m: DDMatrix) -> dict:
    return {"rows": m.rows, "cols": m.columns, "data": [s(m.a[i, j]) for j in range(m.columns) for i in range(m.rows)]}


def score(sv: Score) -> dict:
    return {"error": f(sv.error), "structural": sv.structural, "ambiguous": bool(sv.ambiguous)}


# ---------------------------------------------------------------------------------------------------------------------
# dd.py
# ---------------------------------------------------------------------------------------------------------------------

def gen_dd() -> dict:
    out = {}
    xs = [0.1, 1.0 / 3.0, -2.5e17, 1e-300, 7.0, -0.0, 2.0 ** -60, 123.456]
    out["scalars"] = [{"x": f(x), "dd": s(dd(x)), "sqrt": s(ctx.sqrt(dd(abs(x)))), "inv_sqrt": s(inv_sqrt(dd(abs(x))))
                       if x != 0 else "Infinity", "sign": sign(dd(x)), "hi": f(float(dd(x) / 3))} for x in xs]
    out["pi"] = s(PI)
    out["inv_sqrt2"] = s(oc.INV_SQRT2_DD)
    third = dd(1.0) / 3
    out["describe"] = [
        {"re": s(third), "im": s(ZERO), "complex": False, "text": describe(third)},
        {"re": s(-third * 1e-9), "im": s(ZERO), "complex": False, "text": describe(-third * 1e-9)},
        {"re": s(third * 1e20), "im": s(ZERO), "complex": False, "text": describe(third * 1e20)},
        {"re": s(dd(1.0)), "im": s(ZERO), "complex": True, "text": describe(ctx.mpc(1.0))},
        {"re": s(third), "im": s(-third), "complex": True, "text": describe(ctx.mpc(third, -third))},
        {"re": s(dd(0.0)), "im": s(dd(2.5)), "complex": True, "text": describe(ctx.mpc(0.0, 2.5))},
        {"re": s(dd(12345.678)), "im": s(ZERO), "complex": False, "text": describe(dd(12345.678))},
    ]
    out["nstr"] = [{"x": s(v), "n": n, "text": ctx.nstr(v, n)} for v in (third, dd(5e-10), dd(1e17), dd(123.5), dd(-0.000125))
                   for n in (5, 17)]
    out["abs_squared"] = {"re": s(third), "im": s(dd(0.25)), "value": s(abs_squared(ctx.mpc(third, 0.25)))}

    a = np.array([[2.0, 1.0, 0.1], [1.0, 3.0, 1.0 / 3.0], [0.25, 1.0, 4.0]])
    b = np.array([[1.0, 0.5], [-2.0, 0.125], [0.3, 7.0]])
    da = DDMatrix.from_real(a)
    db = DDMatrix.from_real(b)
    dep = np.array([[1.0, 2.0, 0.3], [0.5, 1.0, -0.2], [0.25, 0.5, 0.7], [1.0 / 3, 2.0 / 3, 0.1]])
    metric = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    c = np.array([[0.0, 0.4, -0.7], [-0.4, 0.0, 0.25], [0.7, -0.25, 0.0]])
    l_gen = DDMatrix.from_real(c) * DDMatrix.from_real(metric)
    small = DDMatrix.from_real(c * 0.05) * DDMatrix.from_real(metric)
    rot = DDMatrix.exp(small)
    out["matrix"] = {
        "a": mat(a), "b": mat(b), "dep": mat(dep), "metric": mat(metric), "c": mat(c),
        "det": s(da.determinant()), "inverse": ddmat(da.inverse()), "solve": ddmat(da.solve(db)),
        "product": ddmat(da * db), "transpose_product": ddmat(db.transpose() * da),
        "fro": s(da.frobenius_norm()), "norm": f(da.norm), "max_abs": f(da.max_abs()),
        "orthonormalize": ddmat(DDMatrix.from_real(dep).orthonormalize()),
        "exp": ddmat(DDMatrix.exp(l_gen)), "rotor": ddmat(rot), "log": ddmat(DDMatrix.principal_log(rot)),
        "relative_distance": f(DDMatrix.relative_distance(DDMatrix.from_real(a + 1e-9), da)),
        "span_distance": f(DDMatrix.span_distance(DDMatrix.from_real(dep[:, :2]),
                                                   DDMatrix.from_real(dep[:, :2] + 1e-7 * dep[:, 2:3]))),
        "span_distance_dims": f(DDMatrix.span_distance(DDMatrix.from_real(dep[:, :2]), DDMatrix.from_real(dep))),
        "containment": f(DDMatrix.containment_residual(DDMatrix.from_real(dep[:, :2]), DDMatrix.from_real(dep[:, 2:3]))),
    }
    return out


# ---------------------------------------------------------------------------------------------------------------------
# harness.py
# ---------------------------------------------------------------------------------------------------------------------

def eigen_entries(truths) -> list:
    return [{"lam": sc(t.lam), "is_real": t.is_real, "algebraic": t.algebraic, "geometric": t.geometric,
             "standard": ddmat(t.standard), "generalized": ddmat(t.generalized), "ambiguous": t.ambiguous}
            for t in truths]


def gen_harness() -> dict:
    out = {}
    # complex rank / nullspace and trace of inverse
    rk = []
    for m in ([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [1.0, 0.0, 1.0]], [[1.0, 0.0], [0.0, 1e-23]],
              [[0.0, 0.0], [0.0, 0.0]], [[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 2.0, 1.0], [2.0, 3.0, 1.0]],
              [[1.0, 0.0], [0.0, 1e-15]]):
        a = DDMatrix.from_real(np.array(m))
        za = np.empty(a.shape, dtype=object)
        for i in range(a.rows):
            for j in range(a.columns):
                za[i, j] = ctx.mpc(a.a[i, j])
        rank, null, amb = ComplexDDAlgebra.rank_and_nullspace(za)
        nullm = DDMatrix(a.columns, len(null))
        for j, v in enumerate(null):
            for i in range(a.columns):
                nullm.a[i, j] = v[i].real
        rk.append({"a": mat(m), "rank": rank, "ambiguous": amb, "nullspace": ddmat(nullm)})
    out["rank"] = rk
    t3 = DDMatrix.from_real(np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 0.5], [0.0, 0.5, 2.0]]))
    singular, tr = ComplexDDAlgebra.trace_of_inverse(ComplexDDAlgebra.shifted(t3, ctx.mpc(0.5, 0.25)))
    out["trace_of_inverse"] = {"a": mat(t3.to_real()), "shift": [0.5, 0.25], "singular": singular, "trace": sc(tr)}
    singular0, _ = ComplexDDAlgebra.trace_of_inverse(ComplexDDAlgebra.shifted(DDMatrix.from_real(np.zeros((2, 2))),
                                                                              ctx.mpc(0)))
    out["trace_of_inverse_singular"] = singular0

    eig = []
    cs, sn = math.cos(0.7), math.sin(0.7)
    for m in ([[cs, -sn, 0.0], [sn, cs, 0.0], [0.0, 0.0, 1.0]], [[2.0, 1.0], [0.0, 2.0]],
              [[3.0, 1.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, -1.0]], [[0.5, 0.2], [0.1, -0.3]],
              [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]]):
        eig.append({"a": mat(m), "truths": eigen_entries(EigenOracle.analyze(DDMatrix.from_real(np.array(m))))})
    out["eigen"] = eig

    out["subsets"] = OracleKernels.subsets(4, 2)
    out["mask_indices"] = OracleKernels.mask_indices(13)
    basis = np.array([[1.0, 0.5], [0.25, -1.0], [0.0, 2.0], [1.0 / 3.0, 0.1]])
    out["plucker"] = {"basis": mat(basis), "weight": 1.5,
                      "value": [s(x) for x in OracleKernels.plucker_coordinates(DDMatrix.from_real(basis), dd(1.5))]}
    t = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]) * 0.5 + np.eye(3) * 0.25
    out["compound"] = {"t": mat(t), "value": ddmat(OracleKernels.compound(DDMatrix.from_real(t), 2))}

    # value classes
    T = DDMatrix.from_real(np.array([[1.0, 2.0], [3.0, 4.0]]))
    A = DDMatrix.from_real(np.array([[1.0, 2.0 + 1e-12], [3.0, 4.0]]))
    vals = {}
    vals["matrix"] = score(MatrixValue(T).compare(MatrixValue(A)))
    vals["matrix_scale"] = score(MatrixValue(T, 10.0).compare(MatrixValue(A)))
    vals["matrix_shape"] = score(MatrixValue(T).compare(MatrixValue(DDMatrix.from_real(np.ones((2, 3))))))
    vals["matrix_nonfinite"] = score(MatrixValue(T).compare(MatrixValue(DDMatrix.from_real(np.array([[1.0, math.nan],
                                                                                                    [0.0, 1.0]])))))
    vals["matrix_type"] = score(MatrixValue(T).compare(ScalarValue(dd(1.0))))
    vals["matrix_none"] = score(MatrixValue(T).compare(None))
    vals["scalar"] = score(ScalarValue(dd(1.0) / 3).compare(ScalarValue(dd(1.0 / 3.0))))
    vals["scalar_scale"] = score(ScalarValue(dd(1.0) / 3, 5.0).compare(ScalarValue(dd(0.3))))
    vals["scalar_zero"] = score(ScalarValue(ZERO).compare(ScalarValue(dd(1e-20))))
    vals["scalar_nonfinite"] = score(ScalarValue(dd(1.0)).compare(ScalarValue(dd(math.inf))))
    vals["scalar_both_nonfinite"] = score(ScalarValue(dd(math.inf)).compare(ScalarValue(dd(math.nan))))
    vals["text_same"] = score(TextValue("abc").compare(TextValue("abc")))
    vals["text_diff"] = score(TextValue("abc").compare(TextValue("abd")))
    vals["undefined"] = score(UndefinedValue("why").compare(MatrixValue(T)))
    b1 = BladeValue.from_basis(DDMatrix.from_real(basis), 1.5)
    b2 = BladeValue.from_basis(DDMatrix.from_real(basis[:, ::-1]), 1.5)
    b3 = BladeValue.from_basis(DDMatrix.from_real(basis[:, :1]), 1.0)
    vals["blade_same"] = score(b1.compare(BladeValue.from_basis(DDMatrix.from_real(basis + 1e-10), 1.5)))
    vals["blade_oriented"] = score(b1.compare(b2))
    vals["blade_unoriented"] = score(BladeValue.from_basis(DDMatrix.from_real(basis), 1.5, True).compare(b2))
    vals["blade_grade"] = score(b1.compare(b3))
    vals["blade_list"] = score(BladeListValue([b1, b3]).compare(BladeListValue([b3, b1])))
    vals["blade_list_count"] = score(BladeListValue([b1, b3]).compare(BladeListValue([b3])))
    normals = DDMatrix.from_real(basis)
    vals["similitude"] = score(SimilitudeValue(normals, dd(2.0)).compare(
        SimilitudeValue(DDMatrix.from_real(basis * (1 + 1e-9)), dd(2.0 + 1e-12))))
    vals["similitude_count"] = score(SimilitudeValue(normals, dd(2.0)).compare(
        SimilitudeValue(DDMatrix.from_real(basis[:, :1]), dd(2.0))))
    vals["similitude_zero_scale"] = score(SimilitudeValue(DDMatrix(4, 0), ZERO).compare(
        SimilitudeValue(DDMatrix(4, 0), dd(-0.5))))
    sp1 = SpanValue(DDMatrix.from_real(dep_cols()), False)
    sp2 = SpanValue(DDMatrix.from_real(dep_cols() + 1e-8 * np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 0.0], [1.0, 1.0]])),
                    False)
    vals["span"] = score(sp1.compare(sp2))
    vals["span_zero"] = score(SpanValue(DDMatrix(4, 0), True).compare(sp1))
    vals["span_zero_actual"] = score(sp1.compare(SpanValue(DDMatrix(4, 0), True)))
    vals["span_grade"] = score(sp1.compare(SpanValue(DDMatrix.from_real(dep_cols()[:, :1]), False)))
    vals["span_list"] = score(SpanListValue([sp1, sp1]).compare(SpanListValue([sp2, SpanValue(DDMatrix(4, 0), True)])))
    d1 = DecisionValue(True, 0.5, 0.25)
    vals["decision_same"] = score(d1.compare(DecisionValue.actual(True)))
    vals["decision_diff"] = score(d1.compare(DecisionValue.actual(False)))
    vals["decision_distance"] = f(d1.distance(DecisionValue(True, 0.75, 0.25)))
    vals["decision_distance_nan"] = f(d1.distance(DecisionValue.actual(True)))
    vals["decision_describe"] = DecisionValue(False, 1.5e-7, 1e-10, True).describe()
    vals["decision_describe_nan"] = DecisionValue.actual(True).describe()
    st = StorageValue(np.array([1.0, 0.0, 2.5]))
    vals["storage_same"] = score(st.compare(StorageValue(np.array([1.0, 0.0, 2.5]))))
    vals["storage_bits"] = score(st.compare(StorageValue(np.array([1.0, -0.0, 2.5000000000000004]))))
    vals["storage_count"] = score(st.compare(StorageValue(np.array([1.0]))))
    vals["undefined_describe"] = UndefinedValue("dimension mismatch", True).describe()
    vals["residual_describe"] = ResidualValue(lambda a: Score(0.0), "residual", 12345.678).describe()
    vals["residual_describe_1"] = ResidualValue(lambda a: Score(0.0), "residual", math.inf).describe()
    vals["text_describe"] = TextValue("x" * 70).describe()
    vals["blade_describe"] = b1.describe()
    vals["span_describe"] = sp1.describe() + " / " + SpanValue(DDMatrix(4, 0), True).describe()
    vals["scalar_describe"] = ScalarValue(dd(1.0) / 3).describe()
    vals["similitude_describe"] = SimilitudeValue(normals, dd(2.0)).describe()

    # eigen sets
    e_truth = EigenSetValue([EigenEntry(ctx.mpc(1.0), DDMatrix.from_real(np.array([[1.0], [0.0], [0.0]])), False),
                             EigenEntry(ctx.mpc(0.5, 0.75), DDMatrix.from_real(np.array([[0.0, 0.0], [1.0, 0.0],
                                                                                        [0.0, 1.0]])), True)])
    e_act = EigenSetValue([EigenEntry(ctx.mpc(1.0 + 1e-12), DDMatrix.from_real(np.array([[1.0], [1e-9], [0.0]])), False),
                           EigenEntry(ctx.mpc(0.5, -0.75), DDMatrix.from_real(np.array([[0.0], [1.0], [0.0]])), False)])
    e_spur = EigenSetValue([EigenEntry(ctx.mpc(3.0), DDMatrix.from_real(np.array([[1.0], [0.0], [0.0]])), False)])
    vals["eigen_set"] = score(e_truth.compare(e_act))
    vals["eigen_set_spurious"] = score(e_truth.compare(e_spur))
    vals["eigen_distance"] = f(EigenSetValue.eigenvalue_distance(ctx.mpc(0.5, -0.75), ctx.mpc(0.5, 0.75 + 1e-9)))
    m_t, d_t = e_truth.match(ctx.mpc(0.5, -0.75 + 1e-8))
    vals["eigen_match"] = [m_t, f(d_t)]
    inv = InvariantListValue(e_truth, [DDMatrix.from_real(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))], 2, 1, False)
    vals["invariant"] = score(inv.compare(SubspaceListValue([DDMatrix.from_real(np.array([[1e-9, 0.0], [1.0, 1.0],
                                                                                          [0.0, 1.0]]))])))
    vals["invariant_count"] = score(inv.compare(SubspaceListValue([])))
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
    drot = DDMatrix.from_real(rot)
    truths = EigenOracle.analyze(drot)
    src = EigenSetValue([EigenEntry(t.lam, t.standard, t.ambiguous) for t in truths])
    pair_truth = EigenpairTruthValue(drot, src, truths)
    pairs = EigenpairListValue([(ctx.mpc(0.0, 1.0), DDMatrix.from_real(np.array([[1.0], [0.0], [0.0]]))),
                                (ctx.mpc(0.0, -1.0), DDMatrix.from_real(np.array([[0.0], [-1.0], [0.0]]))),
                                (ctx.mpc(2.0 + 1e-13), DDMatrix.from_real(np.array([[0.0], [0.0], [1.0]])))])
    vals["eigenpairs"] = score(pair_truth.compare(pairs))
    vals["eigenpairs_count"] = score(pair_truth.compare(EigenpairListValue([])))
    small_gen = DDMatrix.from_real(np.array([[0.0, 0.3], [-0.3, 0.0]]))
    rotor = DDMatrix.exp(small_gen)
    lv = LogarithmValue(rotor, DDMatrix.principal_log(rotor), None)
    vals["log_target"] = score(lv.compare(MatrixValue(DDMatrix.from_real(np.array([[0.0, 0.3 + 1e-12], [-0.3, 0.0]])))))
    lv2 = LogarithmValue(rotor, None, None)
    vals["log_residual"] = score(lv2.compare(MatrixValue(DDMatrix.from_real(np.array([[0.0, 0.3 + 1e-12], [-0.3, 0.0]])))))
    vals["log_distance"] = f(lv.distance(LogarithmValue(rotor, small_gen, None)))
    out["values"] = vals
    return out


def dep_cols() -> np.ndarray:
    return np.array([[1.0, 0.3], [0.5, -0.2], [0.25, 0.7], [1.0 / 3, 0.1]])


# ---------------------------------------------------------------------------------------------------------------------
# evaluator_base.py
# ---------------------------------------------------------------------------------------------------------------------

def gen_base() -> dict:
    out = {}
    seeds = [[42, 3, 5, -12345, 7], [1], [], [2 ** 31 - 1, -1, 0], [42, 2, 15, eb._string_hash("Euclidean (2,0)"), 0]]
    out["mix_seed"] = [{"values": v, "seed": eb.mix_seed(*v)} for v in seeds]
    out["string_hash"] = [{"text": t, "hash": eb._string_hash(t)} for t in
                          ("Euclidean (2,0)", "Lorentzian Witt(1,2) (1,2)", "Split Witt(2,2) (2,2)", "")]
    xs = [math.nan, math.inf, 0.0, 12345.678, 1e-5, 0.0099, 0.01, 3.14159, -2.5, 9999.996, -0.004, 1e300]
    out["fmt"] = [{"x": f(x), "text": eb.fmt(x)} for x in xs]
    out["quantile"] = [{"values": v, "q": q, "value": f(eb._quantile(v, q))}
                       for v in ([1.0, 2.0, 3.0, 4.0], [5.0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
                       for q in (0.5, 0.95)]
    out["sign_test"] = [{"a": a, "b": b, "p": f(eb._sign_test_p(a, b))} for a, b in ((0, 0), (5, 0), (3, 2), (20, 4),
                                                                                    (1, 9))]
    out["snake"] = [{"name": n, "snake": eb._snake(n)} for n in ("CoefficientsMatrix", "IsSimpleBlade",
                                                                 "GetGABasis", "Get2FormMatrix", "already_snake")]
    out["repr"] = [{"x": f(x), "text": repr(float(x))} for x in (0.01, 1e-05, 123.0, 1e16, 1.5e16, 0.1 + 0.2,
                                                                 -2.5e-7, 12345678.9, 1e22, 5e-324)]
    recs = [
        TrialRecord(0, 0, 0, Outcome.ACCURATE, 1e-16, 2e-16, 1e-17, 1.5, 0.3, None),
        TrialRecord(1, 1, 0, Outcome.ACCURATE, 3e-16, math.nan, math.nan, 2.0, 0.6757, None),
        TrialRecord(2, 2, 0, Outcome.AMBIGUOUS, math.nan, math.nan, math.nan, 1.0, math.nan, "split"),
        TrialRecord(3, 0, 1, Outcome.STRUCTURAL, math.nan, math.nan, math.nan, 1.0, math.nan, "shape 2×3"),
        TrialRecord(4, 1, 1, Outcome.CORRECT_THROW, math.nan, math.nan, math.nan, 1.0, math.nan, None),
        TrialRecord(5, 2, 1, Outcome.ACCURATE, 5e-16, 6e-16, 0.0, 1.0, 2.25, None),
    ]
    summary = eb._summarize(recs)
    out["records"] = [{"trial": r.trial, "stratum": r.stratum, "home": r.home, "outcome": r.outcome.value,
                       "algorithmic": f(r.algorithmic), "end_to_end": f(r.end_to_end), "floor": f(r.floor),
                       "kappa": f(r.kappa), "normalized": f(r.normalized), "detail": r.detail} for r in recs]
    out["summary"] = {k: (f(v) if isinstance(v, float) else v) for k, v in vars(summary).items()}
    out["summary"]["failures"] = summary.failures
    summary_ok = eb._summarize([r for r in recs if r.outcome is not Outcome.STRUCTURAL])
    out["summary_ok"] = {"worst_trial": summary_ok.worst_trial, "worst_detail": summary_ok.worst_detail}

    class Op:
        def __init__(self, kind):
            self.kind = kind

    out["cells"] = {k.value: eb.AccuracyEvaluatorBase._contestant_cell(Op(k), summary) for k in OperationKind}
    e = bo.BivectorsAccuracyEvaluator(WittQuadraticSpace.euclidean(2), "Euclidean", 4, SEED)
    out["trial_seeds"] = [e.trial_seed(t) for t in range(4)]
    out["perturbation_size"] = e.perturbation_size
    # paired verdict counts on synthetic record lists
    a = [TrialRecord(t, 0, 0, Outcome.ACCURATE, 0.0, 0.0, 0.0, 1.0, x, None) for t, x in enumerate([1.0, 5.0, 0.2, 9.0])]
    b = [TrialRecord(t, 0, 0, o, 0.0, 0.0, 0.0, 1.0, x, None)
         for t, (o, x) in enumerate([(Outcome.ACCURATE, 3.0), (Outcome.STRUCTURAL, math.nan), (Outcome.ACCURATE, 0.25),
                                     (Outcome.ACCURATE, 1.0)])]
    wa, wb, p = e._paired(a, b)
    out["paired"] = {"a": [r.normalized for r in a], "b_outcomes": [r.outcome.value for r in b],
                     "b": [f(r.normalized) for r in b], "wins_a": wa, "wins_b": wb, "p": f(p)}
    return out


# ---------------------------------------------------------------------------------------------------------------------
# oracle_common.py
# ---------------------------------------------------------------------------------------------------------------------

def gen_common() -> dict:
    out = {}
    out["configurations"] = [{"name": n, "p": sp.positive_dimensions, "q": sp.negative_dimensions,
                              "configuration": oc.configuration_name_of(sp, n)}
                             for n, sp in oc.get_witt_configurations(2, 7)]
    out["configuration_empty"] = oc.configuration_name_of(WittQuadraticSpace.witt(2, 1), "  ")
    m = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 0.0]])
    out["skew_real"] = {"m": mat(m), "value": mat(oc.skew_real(m)),
                        "neg_zero_lower": bool(math.copysign(1.0, oc.skew_real(np.zeros((2, 2)))[1, 0]) < 0)}
    h = np.asarray(WittQuadraticSpace.witt(2, 1).get_hadamard_matrix(), dtype=float)
    out["hadamard"] = {"h": mat(h), "value": ddmat(oc.exact_hadamard(h))}
    metric = DDMatrix.from_real(np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))
    normals = DDMatrix.from_real(np.array([[1.0, 0.2], [0.3, 1.0], [0.5, -0.4]]))
    x = DDMatrix.from_real(np.array([[1.0, 0.0], [2.0, 1.0], [-1.0, 0.5]]))
    out["kernels"] = {
        "metric": mat(metric.to_real()), "normals": mat(normals.to_real()), "x": mat(x.to_real()),
        "norm_sq": s(oc.norm_sq(metric, normals.column(0))), "dot": s(oc.dot(normals.column(0), normals.column(1))),
        "outer": ddmat(oc.outer_product(normals.column(0), normals.column(1))),
        "reflect": ddmat(oc.reflect(metric, normals.column(0), x)), "versor": ddmat(oc.versor(metric, normals, x)),
        "unit_columns": ddmat(oc.unit_columns(4, 2, 0)), "condition": f(oc.condition_number(normals)),
        "condition_deficient": f(oc.condition_number(DDMatrix.from_real(np.array([[1.0, 2.0], [2.0, 4.0]])))),
        "flags": oc.flags(True, 2, 0.5, False).data.tolist(),
    }
    return out


# ---------------------------------------------------------------------------------------------------------------------
# bivectors_oracle.py module functions
# ---------------------------------------------------------------------------------------------------------------------

def gen_bivector() -> dict:
    out = {}
    rng = np.random.default_rng(7)
    c4 = oc.skew_real(rng.uniform(-1, 1, (4, 4)))
    c6 = oc.skew_real(rng.uniform(-1, 1, (6, 6)))
    c3 = oc.skew_real(rng.uniform(-1, 1, (3, 3)))
    m4 = np.diag([1.0, 1.0, -1.0, 1.0])
    out["c4"], out["c6"], out["c3"], out["m4"] = mat(c4), mat(c6), mat(c3), mat(m4)
    d4, d6, d3, dm = (DDMatrix.from_real(x) for x in (c4, c6, c3, m4))
    out["pfaffian4"] = s(bo.pfaffian(d4))
    out["pfaffian6"] = s(bo.pfaffian(d6))
    out["pfaffian3"] = s(bo.pfaffian(d3))
    b4 = DDMatrix.from_real(oc.skew_real(rng.uniform(-1, 1, (4, 4))))
    out["b4"] = mat(b4.to_real())
    out["inner"] = s(bo.inner(d4 * dm, b4 * dm))
    out["bracket"] = ddmat(bo.bracket(dm, d4, b4))
    out["bch"] = ddmat(bo.bch(dm, d4.scale(dd(0.1)), b4.scale(dd(0.1))))
    v = DDMatrix.from_vector(np.array([0.5, -1.0, 0.25, 2.0]))
    out["v"] = mat(v.to_real())
    out["arnoldi"] = [ddmat(bo.arnoldi(d4 * dm, v, dd(0.7), m)) for m in (1, 2, 3, 4)]
    out["reflect_hyperplane"] = ddmat(bo.reflect_hyperplane(dm, d4, v))
    out["log_unit_scale"] = [f(bo.log_unit_scale(c4)), f(bo.log_unit_scale(np.zeros((3, 3))))]
    out["scaled_invariant"] = [s(bo.scaled_invariant((1.0, 0.5), 0.25).value),
                               s(bo.scaled_invariant((-1.0, -2.0), 0.0).value),
                               s(bo.scaled_invariant((0.0, -math.inf), 1.0).value),
                               s(bo.scaled_invariant((1.0, 0.5), -math.inf).value)]
    st = bo.scaled_truth(dd(3.0), 0.5)
    out["scaled_truth"] = [s(st.value), f(st.natural_scale)]
    out["orthonormal"] = mat(bo._orthonormal(np.array([[1.0, 1.0], [0.0, 1.0], [1.0, 0.5]])))
    supports = []
    planes = np.zeros((4, 4))
    planes[0, 1], planes[1, 0] = 1.0, -1.0
    for name, c, m in (("generic", c4, m4), ("plane", planes, np.eye(4)), ("zero", np.zeros((4, 4)), m4),
                       ("odd", c3, np.diag([1.0, -1.0, 1.0]))):
        sup = bo.NumericalSupport.of(DDMatrix.from_real(c), DDMatrix.from_real(m))
        supports.append({"name": name, "c": mat(c), "m": mat(m), "rank": sup.rank, "ambiguous": sup.ambiguous,
                         "q_columns": sup.q.columns,
                         "projector": None if sup.projector is None else ddmat(sup.projector)})
    out["supports"] = supports
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Fixed problems and runs
# ---------------------------------------------------------------------------------------------------------------------

FIELD_NAMES = {"stratum": "Stratum", "a": "A", "b": "B", "e": "E", "small_a": "SmallA", "small_b": "SmallB", "v": "V",
               "normal": "Normal", "support": "Support", "map": "Map", "sub_basis": "SubBasis",
               "sub_weight": "SubWeight", "scalar": "Scalar", "interpolation": "Interpolation", "exponent": "Exponent",
               "krylov": "Krylov"}


def truth_data(v) -> dict:
    if v is None:
        return {"type": "None"}
    t = type(v).__name__
    if isinstance(v, MatrixValue):
        return {"type": t, "matrix": ddmat(v.matrix), "scale": f(v.natural_scale)}
    if isinstance(v, ScalarValue):
        return {"type": t, "value": sc(v.value), "scale": f(v.natural_scale)}
    if isinstance(v, DecisionValue):
        return {"type": t, "value": v.value, "quantity": f(v.quantity), "threshold": f(v.threshold),
                "ambiguous": v.ambiguous}
    if isinstance(v, StorageValue):
        return {"type": t, "data": [f(x) for x in v.data]}
    if isinstance(v, UndefinedValue):
        return {"type": t, "reason": v.reason, "ambiguous": v.ambiguous}
    return {"type": t}


def gen_fixed() -> list:
    configs = {(n, sp.dimensions): sp for n, sp in oc.get_witt_configurations(2, 4)}
    out = []
    for name, n in FIXED_CONFIGS:
        space = configs[(name, n)]
        e = bo.BivectorsAccuracyEvaluator(space, name, FIXED_TRIALS, SEED)
        e.perturbation_count = 0
        trials = []
        for trial in range(FIXED_TRIALS):
            stratum, home, home_frame = e._trial_layout(trial)
            inp = e.generate(CsRandom(e.trial_seed(trial)), home_frame, stratum)
            values = {}
            for key, matlab in FIELD_NAMES.items():
                v = getattr(inp, key)
                values[matlab] = mat(v) if isinstance(v, np.ndarray) else f(v)
            home_problem = e.to_problem(inp, home_frame)
            frames = []
            for frame in (e.witt_frame, e.canonical_frame):
                end_to_end = e.transport(home_problem, home_frame, frame)
                rounded = e.round(end_to_end)
                algorithmic = e.to_problem(rounded, frame)
                ft = eb._FrameTrial(frame, rounded, algorithmic, end_to_end, [])
                ops = []
                for op in e.catalog:
                    truth = e._compute_truth(op, ft)
                    rec = []
                    for c in e.contestants:
                        if c.frame is not frame:
                            continue
                        if truth.algorithmic is None and not truth.failed:
                            rec.append({"contestant": c.name, "outcome": "NotApplicable"})
                            continue
                        r, _, _ = e._score_contestant(op, c, ft, truth, trial, stratum, home)
                        rec.append({"contestant": c.name, "outcome": r.outcome.value, "algorithmic": f(r.algorithmic),
                                    "detail": r.detail})
                    ops.append({"name": op.name, "truth": truth_data(truth.algorithmic), "failed": truth.failed,
                                "floor": f(truth.floor), "records": rec})
                frames.append({"frame": frame.name, "input": {k: (mat(getattr(rounded, py)) if isinstance(
                    getattr(rounded, py), np.ndarray) else f(getattr(rounded, py))) for py, k in FIELD_NAMES.items()},
                               "ops": ops})
            trials.append({"trial": trial, "stratum": stratum, "home": home, "home_input": values, "frames": frames})
        out.append({"name": name, "n": n, "configuration": e.configuration_name, "p": space.positive_dimensions,
                    "q": space.negative_dimensions, "trials": trials})
    return out


def gen_runs() -> list:
    out = []
    for name, space in oc.get_witt_configurations(RUN_MIN, RUN_MAX):
        t0 = time.time()
        e = bo.BivectorsAccuracyEvaluator(space, name, RUN_TRIALS, SEED)
        lines = []
        e.out = lines.append
        e.run()
        rows = []
        for o, op in enumerate(e.catalog):
            for c, contestant in enumerate(e.contestants):
                recs = e._records[(o, c)]
                summ = eb._summarize(recs)
                acc = [r.algorithmic for r in recs if r.outcome is Outcome.ACCURATE and math.isfinite(r.algorithmic)]
                rows.append({"operation": op.name, "group": op.group, "kind": op.kind.value, "contestant": contestant.name,
                             "count": summ.count, "accurate": summ.accurate, "ambiguous": summ.ambiguous,
                             "wrong": summ.wrong, "structural": summ.structural, "missing": summ.missing_throw,
                             "unexpected": summ.unexpected_throw, "correct_throw": summ.correct_throw,
                             "oracle_failure": summ.oracle_failure, "failures": summ.failures,
                             "normalized_max": f(summ.normalized_max), "normalized_p95": f(summ.normalized_p95),
                             "algorithmic_max": f(max(acc) if acc else math.nan), "tolerance": f(e.defect_threshold),
                             "passed": summ.failures == 0})
        out.append({"name": name, "n": space.dimensions, "p": space.positive_dimensions,
                    "q": space.negative_dimensions, "configuration": e.configuration_name, "trials": RUN_TRIALS,
                    "generation_failures": e._generation_failures, "startup_notes": e.startup_notes,
                    "contestants": [c.name for c in e.contestants], "operations": [op.name for op in e.catalog],
                    "seconds": time.time() - t0, "rows": rows})
        print(f"  {e.configuration_name}: {time.time() - t0:.1f} s", file=sys.stderr)
    return out


def main(path: str) -> None:
    t0 = time.time()
    data = {"dd": gen_dd(), "harness": gen_harness(), "base": gen_base(), "common": gen_common(),
            "bivector": gen_bivector()}
    print(f"helpers: {time.time() - t0:.1f} s", file=sys.stderr)
    data["fixed"] = gen_fixed()
    print(f"fixed: {time.time() - t0:.1f} s", file=sys.stderr)
    data["runs"] = gen_runs()
    data["run_settings"] = {"min": RUN_MIN, "max": RUN_MAX, "trials": RUN_TRIALS, "seed": SEED}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, allow_nan=False)
    print(f"wrote {path} in {time.time() - t0:.1f} s", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "NuGA-MATLAB/tests/data_validations_o1.json")
