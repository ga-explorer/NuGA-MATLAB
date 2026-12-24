"""Reference data for the MATLAB X3 validation ports (tests/ValidationsX3Test.m).

Run from the library root with the NuGApy venv:
    .venv/bin/python -I NuGA-MATLAB/tools/reference/gen_validations_x3.py NuGA-MATLAB/tests/data_validations_x3.json

Ported modules: validations/quadratic_bivectors_witt.py, quadratic_similitudes_witt.py,
witt_metric_quadratic_validations.py and euclidean_metric_quadratic_validations.py, run through the
command-line paths of validations/__main__.py (cross-bivectors-witt, cross-similitudes-witt,
witt-metric-quadratic, euclidean-metric-quadratic) with small settings.

The random streams of MATLAB and NumPy differ, so the suites are compared row by row through their names,
order, pass flags and the order of magnitude of their maximum errors. Each row is
``{"name", "max", "tol", "passed"}``. For the metric / quadratic reports a row is a merged check
"<space> | <check>" and "passed" means no unexpected failure and no exception for that check ("raw" is
max <= tol). The deterministic helpers are evaluated on explicit inputs (``helpers``) and compared to ~1e-12.

Non-finite floats are written as the strings "NaN", "Infinity" and "-Infinity" (strict JSON).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import sys
import warnings

import numpy as np

from nuga.spaces.witt import WittQuadraticSpace
from nuga.validations import __main__ as cli
from nuga.validations import euclidean_metric_quadratic_validations as em
from nuga.validations import quadratic_bivectors_witt as qb
from nuga.validations import quadratic_similitudes_witt as qs
from nuga.validations import witt_metric_quadratic_validations as wm
from nuga.validations.cross_rep_common import IDENTITY_FRAME, CoordinateFrame

warnings.filterwarnings("ignore", category=RuntimeWarning)

SEED = 42
BIVECTOR_RUN = dict(min=2, max=3, trials=6)          # cross-bivectors-witt
SIMILITUDE_RUN = dict(min=2, max=2, trials=3)        # cross-similitudes-witt
SIMILITUDE_SINGLES = [("Minkowski", "minkowski", 3, 5), ("Lorentzian Witt(1,2)", (1, 2), 3, 5)]
METRIC_TRIALS = 10                                   # TRIALS of both metric / quadratic modules
WITT_METRIC_MAX_DIM = 4                              # witt-metric-quadratic --max
EUCLIDEAN_MAX_DIM = 3                                # euclidean-metric-quadratic --max


def num(x):
    x = float(x)
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Infinity" if x > 0 else "-Infinity"
    return x


def arr(a):
    """A matrix (list of rows) or a vector (list), non-finite entries as strings."""
    a = np.asarray(a, dtype=float)
    if a.ndim == 0:
        return num(a)
    if a.ndim == 1:
        return [num(v) for v in a]
    return [[num(v) for v in row] for row in a]


def cplx(z):
    z = complex(z)
    return [num(z.real), num(z.imag)]


def row(name, max_error, tol, passed, **extra):
    r = {"name": name, "max": num(max_error), "tol": num(tol), "passed": bool(passed)}
    r.update(extra)
    return r


def captured(fn, *args, **kwargs):
    """fn(*args, **kwargs) with stdout captured: (result, lines)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = fn(*args, **kwargs)
    return result, buf.getvalue().split("\n")[:-1]


def evaluator_rows(e):
    return {"space_name": e.space_name, "dims": e.dimensions, "trials": e.trials,
            "p": e.witt_space.positive_dimensions, "q": e.witt_space.negative_dimensions,
            "failures": len(e.failures()),
            "rows": [row(r.name, r.max_error, r.display_tolerance, r.passed) for r in e.results]}


def first_evaluator_lines(lines):
    starts = [i for i, s in enumerate(lines) if s.startswith("--- Accuracy Benchmark")]
    end = starts[1] if len(starts) > 1 else len(lines)
    return lines[:end]


def report_rows(report):
    bad = {f"{f.space} | {f.check}" for f in report.unexpected_failures}
    bad |= {f"{space} | {check}" for space, check, _, _ in report.exceptions}
    return {"space": report.space, "failures": len(report.failures),
            "unexpected": len(report.unexpected_failures), "exceptions": len(report.exceptions),
            "rows": [row(k, v, report.tolerances[k], k not in bad, raw=bool(v <= report.tolerances[k]))
                     for k, v in report.max_errors.items()]}


# ----------------------------------------------------------------------------------------------------- suites
def cross_bivectors():
    a = argparse.Namespace(trials=BIVECTOR_RUN["trials"], seed=SEED, min_dimensions=BIVECTOR_RUN["min"],
                           max_dimensions=BIVECTOR_RUN["max"])
    evaluators, lines = captured(qb.QuadraticBivectorsWittAccuracyEvaluator.run_full_benchmarks,
                                 trials=a.trials, seed=a.seed, min_dimensions=a.min_dimensions,
                                 max_dimensions=a.max_dimensions)
    bad = sum(len(e.failures()) for e in evaluators)
    return {**BIVECTOR_RUN, "seed": SEED, "bad": bad, "evaluators": [evaluator_rows(e) for e in evaluators],
            "lines": first_evaluator_lines(lines)}


def cross_similitudes():
    evaluators, lines = captured(qs.QuadraticSimilitudesWittAccuracyEvaluator.run_full_benchmarks,
                                 trials=SIMILITUDE_RUN["trials"], seed=SEED,
                                 min_dimensions=SIMILITUDE_RUN["min"], max_dimensions=SIMILITUDE_RUN["max"])
    bad = sum(len(e.failures()) for e in evaluators)
    singles = []
    for name, kind, n, trials in SIMILITUDE_SINGLES:
        space = WittQuadraticSpace.minkowski(n) if kind == "minkowski" else WittQuadraticSpace.witt(*kind)
        e = qs.QuadraticSimilitudesWittAccuracyEvaluator(space, name, trials, SEED)
        e.out = lambda s: None
        e.run_full_benchmark()
        entry = evaluator_rows(e)
        entry["factory"] = "minkowski" if kind == "minkowski" else "witt"
        entry["n"] = n
        singles.append(entry)
    return {**SIMILITUDE_RUN, "seed": SEED, "bad": bad, "evaluators": [evaluator_rows(e) for e in evaluators],
            "lines": first_evaluator_lines(lines), "singles": singles}


def witt_metric_quadratic():
    wm.TRIALS = METRIC_TRIALS
    em.TRIALS = METRIC_TRIALS
    a = argparse.Namespace(max_dimensions=WITT_METRIC_MAX_DIM)
    metric, metric_lines = captured(wm.validate_all_metric_spaces, a.max_dimensions)
    quadratic, quadratic_lines = captured(wm.validate_all_quadratic_spaces, a.max_dimensions)
    bad = sum(len(r.unexpected_failures) + len(r.exceptions) for r in (metric, quadratic))
    return {"trials": METRIC_TRIALS, "max_dim": WITT_METRIC_MAX_DIM, "bad": bad,
            "metric": {**report_rows(metric), "lines": metric_lines},
            "quadratic": {**report_rows(quadratic), "lines": quadratic_lines}}


def euclidean_metric_quadratic():
    wm.TRIALS = METRIC_TRIALS
    em.TRIALS = METRIC_TRIALS
    reports, lines = captured(em.validate_all, EUCLIDEAN_MAX_DIM, raise_on_failure=False)
    bad = sum(len(r.unexpected_failures) + len(r.exceptions) for r in reports)
    return {"trials": METRIC_TRIALS, "max_dim": EUCLIDEAN_MAX_DIM, "bad": bad,
            "reports": [report_rows(r) for r in reports], "lines": lines}


# ----------------------------------------------------------------------------------------------------- helpers
C3 = np.array([[0.0, 0.3, -0.7], [-0.3, 0.0, 0.45], [0.7, -0.45, 0.0]])
B1 = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
B2 = np.array([[0.0, 0.0], [0.6, 0.8], [0.8, -0.6]])
V1 = np.array([[1.0], [0.0], [0.0]])
N3 = np.array([[1.0, 0.2], [0.3, -1.0], [0.5, 0.4]])


def bivector_helpers():
    ws = WittQuadraticSpace.witt(2, 1)
    e = qb.QuadraticBivectorsWittAccuracyEvaluator(ws, "  ", 3, SEED)
    c = e.canonical_frame
    w = ws.bivector_from_coefficients_matrix(C3)
    zero = ws.bivector_from_coefficients_matrix(np.zeros((3, 3)))
    o = qb._transport(e.canonical_space, c, w)
    lus = qb._log_unit_scale(w)
    blades = [ws.subspace(B1, 0.8, True), ws.subspace(B2, -0.3, True), ws.subspace(V1, 1.0, True)]
    sub = ws.subspace(B2, -0.3, True)
    tsub = qb._transport_subspace(e.canonical_space, c, sub)
    tscalar = qb._transport_subspace(e.canonical_space, c, ws.scalar(2.5))
    bad_storage = C3.copy()
    bad_storage[1, 1] = 1e-300
    bad_storage[2, 0] = 0.71
    scaled_cases = [((1, 0.3), 0.1), ((-1, 2.0), 0.5), ((0, -math.inf), 0.2), ((1.0, -1.0), -math.inf)]
    error_cases = [((1, 0.3), (1, 0.3), 1, 0.1), ((1, 0.3), (-1, 0.3), -1, 0.1), ((1, 0.3), (1, 0.31), 1, 0.0),
                   ((0, -math.inf), (0, -math.inf), 1, -math.inf), ((1, 0.0), (0, -math.inf), 1, -math.inf),
                   ((1, 0.0), (1, math.inf), 1, 0.0)]
    return {
        "C": arr(C3), "space_name": e.space_name, "orientation": num(c.orientation),
        "from_dimensions_name": qb.QuadraticBivectorsWittAccuracyEvaluator.from_dimensions(5, 3, SEED).space_name,
        "from_signature_name": qb.QuadraticBivectorsWittAccuracyEvaluator.from_signature(1, 3, 3, SEED).space_name,
        "foreign": arr(e.foreign_bivector.coefficients_matrix),
        "transport": arr(o.coefficients_matrix),
        "copy": arr(qb._copy_witt(w).coefficients_matrix),
        "log_unit_scale": num(lus), "log_unit_scale_zero": num(qb._log_unit_scale(zero)),
        "pfaffian_w": [num(v) for v in w.pfaffian()], "pfaffian_o": [num(v) for v in o.pfaffian()],
        "determinant_w": [num(v) for v in w.determinant()], "determinant_o": [num(v) for v in o.determinant()],
        "pfaffian_error": num(qb._scaled_invariant_error(w.pfaffian(), o.pfaffian(), int(np.sign(c.orientation)),
                                                         0.5 * w.dimensions * lus)),
        "determinant_error": num(qb._scaled_invariant_error(w.determinant(), o.determinant(), 1,
                                                            w.dimensions * lus)),
        "scaled": [{"value": [num(v) for v in val], "log_scale": num(ls), "result": num(qb._scaled_invariant(val, ls))}
                   for val, ls in scaled_cases],
        "scaled_error": [{"expected": [num(v) for v in ex], "actual": [num(v) for v in ac], "orientation": ori,
                          "log_scale": num(ls), "result": num(qb._scaled_invariant_error(ex, ac, ori, ls))}
                         for ex, ac, ori, ls in error_cases],
        "skew_storage": [num(qb._skew_storage_bit_mismatches(C3)), num(qb._skew_storage_bit_mismatches(bad_storage))],
        "bad_storage": arr(bad_storage),
        "enumeration": [num(qb._enumeration_bit_mismatches(w)), num(qb._enumeration_bit_mismatches(o))],
        "blade_error_canonical": num(qb._blade_reconstruction_error(o, blades, c, w)),
        "blade_error_identity": num(qb._blade_reconstruction_error(w, blades[:2], IDENTITY_FRAME, w)),
        "transport_subspace": {"basis": arr(tsub.get_basis_matrix()), "weight": num(tsub.weight),
                               "scalar_weight": num(tscalar.weight), "scalar_dims": tscalar.subspace_dimensions},
    }


def similitude_helpers():
    ws = WittQuadraticSpace.witt(2, 1)
    e = qs.QuadraticSimilitudesWittAccuracyEvaluator(ws, "", 3, SEED)
    c = e.canonical_frame
    sim = ws.similitude(N3, 1.7)
    o = qs._transport_similitude(e.canonical_space, c, sim)
    perturbed = ws.similitude(N3 * 1.001, 1.7)
    single = ws.similitude(N3[:, :1], 1.7)
    X = np.array([[1.0, 0.5], [0.2, -0.3], [0.0, 1.0]])
    Bm = np.array([[1.0, 0.0], [0.1, 1.0], [0.0, 0.2]])
    A = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.3, 0.0, 1.0]])
    th = 0.7
    cs, sn = math.cos(th), math.sin(th)
    R = np.array([[cs, -sn, 0.0], [sn, cs, 0.0], [0.0, 0.0, 1.0]])
    vr = np.array([1.0, 0.0, 0.0]) / math.sqrt(2.0)
    vi = np.array([0.0, -1.0, 0.0]) / math.sqrt(2.0)
    e2 = np.array([0.0, 0.0, 1.0])
    pairs = [(1 + 0j, e2), (complex(cs, sn), vr), (complex(cs, -sn), vi)]
    pairs_far = [(complex(cs, -sn), vi), (2.0 + 0j, e2), (complex(cs, sn), vr)]
    lonely = [(complex(cs, sn), vr)]
    ev_expected = [(1 + 0j, e2), (complex(0.6, 0.8), vr), (complex(0.6, -0.8), vi)]
    ev_actual = [(1.0000001 + 0j, e2), (complex(0.6, -0.8), vi), (2.0 + 0j, e2)]
    plane = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    plane_tilted = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.01]])
    cspace = e.canonical_space
    H = np.asarray(ws.get_hadamard_matrix(), dtype=float)
    expected_es = {1 + 0j: ws.subspace(e2.reshape(-1, 1), 1.0, True),
                   complex(cs, sn): ws.subspace(plane, 1.0, True), complex(cs, -sn): ws.subspace(plane, 1.0, True)}
    actual_es = {complex(cs, sn) + 1e-9: cspace.subspace(H.T @ plane, 1.0, True),
                 1 + 0j: cspace.subspace(H.T @ e2.reshape(-1, 1), 1.0, True),
                 complex(-1.0, 0.0): cspace.subspace(H.T @ plane_tilted, 1.0, False)}
    inv_expected = [ws.subspace(e2.reshape(-1, 1), 1.0, True), ws.subspace(plane, 1.0, True)]
    inv_actual = [cspace.subspace(H.T @ e2.reshape(-1, 1), 1.0, True), cspace.subspace(H.T @ plane_tilted, 1.0, False)]
    v = np.array([0.4, -0.2, 0.9])
    return {
        "N": arr(N3), "scale": 1.7, "space_name": e.space_name,
        "with_column": arr(qs._with_column(N3, 0.5)), "with_column_empty": arr(qs._with_column(np.zeros((3, 0)), 2.0)),
        "column_matrix": arr(qs._column_matrix(v)),
        "enumerated": arr(qs._enumerated_columns(sim)),
        "mismatch_transport": num(qs._similitude_mismatch(o, sim, c)),
        "mismatch_perturbed": num(qs._similitude_mismatch(perturbed, sim, IDENTITY_FRAME)),
        "mismatch_count": num(qs._similitude_mismatch(single, sim, IDENTITY_FRAME)),
        "X": arr(X), "B": arr(Bm), "A": arr(A),
        "pinv_residual": num(qs._pinv_residual(Bm, X)),
        "span_residual": num(qs._span_residual(Bm, X)),
        "span_residual_count": num(qs._span_residual(Bm, X[:, :1])),
        "span_residual_empty": num(qs._span_residual(np.zeros((3, 0)), np.zeros((3, 0)))),
        "invariance_residual": num(qs._invariance_residual(A, Bm)),
        "invariance_residual_empty": num(qs._invariance_residual(A, np.zeros((3, 0)))),
        "stack": arr(qs._stack_bases([Bm, X])), "stack_empty_shape": list(qs._stack_bases([]).shape),
        "theta": th,
        "eigenvalue_list_error": num(qs._eigenvalue_list_error(ev_expected, ev_actual)),
        "eigenvalue_list_error_self": num(qs._eigenvalue_list_error(ev_expected, ev_expected)),
        "eigenpair_identity": num(qs._eigenpair_residual(R, pairs, IDENTITY_FRAME, 1e-12)),
        "eigenpair_canonical": num(qs._eigenpair_residual(R, pairs, c, 1e-12)),
        "eigenpair_far": num(qs._eigenpair_residual(R, pairs_far, IDENTITY_FRAME, 1e-12)),
        "eigenpair_lonely": num(qs._eigenpair_residual(R, lonely, IDENTITY_FRAME, 1e-12)),
        "eigenspace_errors": num(qs.QuadraticSimilitudesWittAccuracyEvaluator._eigenspace_errors(
            expected_es, actual_es, c)),
        "invariant_list_errors": num(qs.QuadraticSimilitudesWittAccuracyEvaluator._invariant_list_errors(
            inv_expected, inv_actual, R, c)),
        "invariant_list_errors_count": num(qs.QuadraticSimilitudesWittAccuracyEvaluator._invariant_list_errors(
            inv_expected, inv_actual[:1], R, c)),
        "similarity_self_bits": [num(qs.QuadraticSimilitudesWittAccuracyEvaluator._similarity_self_bits(sim)),
                                 num(qs.QuadraticSimilitudesWittAccuracyEvaluator._similarity_self_bits(o))],
        "v": arr(v), "witt_norm_sq": num(e._witt_norm_sq(v)), "canonical_norm_sq": num(e._canonical_norm_sq(v)),
        "witt_norm_sq_zero": num(e._witt_norm_sq(np.zeros(3))),
        "constants": [qs.EIGEN_MATCH_TOLERANCE, qs.MIN_NORM_RATIO, qs.MIN_GRAM_RATIO],
    }


def metric_helpers():
    ws = WittQuadraticSpace.witt(2, 1)
    Ma = np.array([[1.0, 2.0], [-0.5, 0.25], [3.0, 0.0]])
    Mb = Ma + np.array([[1e-3, 0.0], [0.0, -2e-3], [0.0, 0.0]])
    near_null = np.array([[1.0, 1.0], [0.3, -0.49], [0.5, 1.0]])
    sim = ws.similitude(N3, 1.7)
    sim_near = ws.similitude(near_null, 0.9)
    other = sim.get_similarity_matrix() + 1e-3
    sa = ws.subspace(B2, -0.3, True)
    sb = ws.subspace(B1, 0.8, True)
    sv = ws.subspace(V1, 1.5, True)

    def err(e):
        return {"value": num(float(e)), "scale": num(getattr(e, "scale", 1.0))}

    failures = [wm.Failure("WittSpace (2, 1)", "Space: norm squared", 3, 2.5e-9, 1e-10, 40.0),
                wm.Failure("S", "C", 0, math.nan, 1e-10),
                wm.Failure("S", "C", 7, 3e-6, 1e-6, math.inf)]
    r = wm.Report(space="WittSpace (2, 1)")
    r.check("a", 0, lambda: 1e-12, 1e-10)
    r.check("a", 1, lambda: -3e-10, 1e-10)
    r.check("b", 0, lambda: wm.Error(5e-10, 100.0), 1e-10)
    r.check("b", 1, lambda: 1 / 0, 1e-10)
    r.check("c", 0, lambda: wm.Error(2e-11, 3.0), 1e-10)
    r.check("b", 2, lambda: 1e-11, 1e-10)
    total = wm.Report(space="Total")
    total.merge(r)
    total.merge(r)

    def custom(c, rep):
        rep.check("Custom: absolute", 0, lambda: wm.Error(3e-9, 2.0), 1e-10)
        rep.check("Custom: absolute", 1, lambda: wm.Error(4e-9, 1e3), 1e-10)
        rep.check("Custom: raises", 0, lambda: 1 / 0, 1e-10)

    lines = []
    custom_report = wm.validate_all_metric_spaces(3, out=lines.append, validations=[custom])
    first = custom_report.unexpected_failures[0]
    raise_message = (f"{len(custom_report.unexpected_failures)} failed comparisons, "
                     f"{len(custom_report.exceptions)} exceptions; first: {first}")

    def report_dict(rep):
        return {"space": rep.space, "names": list(rep.max_errors), "max": [num(v) for v in rep.max_errors.values()],
                "tol": [num(v) for v in rep.tolerances.values()], "failures": [str(f) for f in rep.failures],
                "unexpected": len(rep.unexpected_failures), "passed": rep.passed,
                "exceptions": [{"space": s, "check": k, "trial": t, "message": m} for s, k, t, m in rep.exceptions]}

    return {
        "Ma": arr(Ma), "Mb": arr(Mb), "near_null": arr(near_null),
        "fro_matrix": num(wm._fro(Ma)), "fro_vector": num(wm._fro(Ma[:, 0])),
        "dist_matrix": err(wm._dist(Ma, Mb)), "dist_vector": err(wm._dist(Ma[:, 0], Mb[:, 0])),
        "conditioning": num(wm.reflection_conditioning(sim)),
        "conditioning_near": num(wm.reflection_conditioning(sim_near)),
        "conditioning_identity": num(wm.reflection_conditioning(ws.similitude(np.zeros((3, 0)), 2.0))),
        "sim_dist": err(wm._sim_dist(sim, other)), "sim_dist_near": err(wm._sim_dist(sim_near, other)),
        "kvector_same": err(wm.kvector_distance(sa, sb)), "kvector_grades": err(wm.kvector_distance(sa, sv)),
        "kvector_scalars": err(wm.kvector_distance(ws.scalar(2.0), ws.scalar(-0.5))),
        "failures": [{"text": str(f), "relative": num(f.relative_error), "conditioning": f.is_conditioning}
                     for f in failures],
        "report": report_dict(r), "total": report_dict(total),
        "custom_lines": lines, "custom_raise": raise_message,
        "metric_space_names": [n for n, _ in wm.get_metric_spaces(5)],
        "metric_space_dims": [c.dimensions for _, c in wm.get_metric_spaces(5)],
        "quadratic_space_names": [n for n, _, _ in wm.get_quadratic_spaces(5)],
        "trials_constant": 100,
    }


def euclidean_helpers():
    r = wm.Report(space="X")
    check = em._Checker(r, em.TOLERANCE_OVERRIDES["Canonical"])
    check("Subspace: gap distance", 0, lambda: 5e-8)
    check("Space: norm squared", 0, lambda: 5e-8)
    check("Bivector: exp", 0, lambda: wm.Error(5e-12, 2.0))
    return {
        "default_tolerance": em.DEFAULT_TOLERANCE,
        "overrides": {kind: {"keys": sorted(d), "values": [d[k] for k in sorted(d)]}
                      for kind, d in em.TOLERANCE_OVERRIDES.items()},
        "spaces": {kind: {"names": [n for n, _ in em.get_spaces(kind, 4)],
                          "dims": [s.dimensions for _, s in em.get_spaces(kind, 4)],
                          "classes": [type(s).__name__ for _, s in em.get_spaces(kind, 4)]}
                   for kind in ("Canonical", "Witt", "Sylvester")},
        "checker": {"names": list(r.max_errors), "tol": list(r.tolerances.values()),
                    "max": [num(v) for v in r.max_errors.values()], "failures": len(r.failures)},
    }


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else "data_validations_x3.json"
    data = {
        "bivectors": cross_bivectors(),
        "similitudes": cross_similitudes(),
        "witt_metric": witt_metric_quadratic(),
        "euclidean": euclidean_metric_quadratic(),
        "helpers": {"bivector": bivector_helpers(), "similitude": similitude_helpers(),
                    "metric": metric_helpers(), "euclidean": euclidean_helpers()},
    }
    # CLI summary lines (validations/__main__.py prints "<name>: <bad> unexpected failures")
    data["cli"] = {"cross-bivectors-witt": data["bivectors"]["bad"],
                   "cross-similitudes-witt": data["similitudes"]["bad"],
                   "witt-metric-quadratic": data["witt_metric"]["bad"],
                   "euclidean-metric-quadratic": data["euclidean"]["bad"]}
    assert cli.SUITES["cross-bivectors-witt"] is not None
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False, allow_nan=False)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
