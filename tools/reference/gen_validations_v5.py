"""Reference data for the MATLAB V5 validation ports (tests/ValidationsV5Test.m).

Run from the library root with the NuGApy venv:
    .venv/bin/python -I NuGA-MATLAB/tools/reference/gen_validations_v5.py NuGA-MATLAB/tests/data_validations_v5.json

Ported modules: validations/pseudo_euclidean.py, cross_rep_common.py, witt_metric_converter_validations.py,
witt_space_robustness.py, rotor_pipeline_tracer.py, euclidean_validations.py, quadratic_space_validations.py.

The random streams of MATLAB and NumPy differ, so the suites are compared row by row through their names,
order, pass flags and the order of magnitude of their maximum errors. Each suite row is
``{"name", "max", "tol", "passed"}`` (``max``/``tol`` may be NaN for pass/fail checks; extra keys are allowed).
The deterministic helpers are evaluated on explicit inputs (``helpers``) and compared to ~1e-12.

Non-finite floats are written as the strings "NaN", "Infinity" and "-Infinity" (strict JSON).
Python check names (snake_case) are saved in their MATLAB spelling (lowerCamelCase).
"""
from __future__ import annotations

import json
import math
import sys
import time
import warnings

import numpy as np

from nuga.converters.witt_metric import WittMetricConverter
from nuga.spaces.witt import WittQuadraticSpace
from nuga.validations import cross_rep_common as crc
from nuga.validations import euclidean_validations as ev
from nuga.validations import quadratic_space_validations as qv
from nuga.validations import rotor_pipeline_tracer as rpt
from nuga.validations import witt_metric_converter_validations as wmc
from nuga.validations.pseudo_euclidean import PseudoEuclideanAccuracyEvaluator, relative_frobenius_error
from nuga.validations.statistics import DataStatistics
from nuga.validations.witt_space_robustness import WittSpaceRobustnessEvaluator

warnings.filterwarnings("ignore", category=RuntimeWarning)

PSEUDO_SIGNATURES = [(3, 1), (4, 2), (5, 5), (2, 3), (1, 2)]
PSEUDO_TRIALS = 50
SEED = 42
ROBUSTNESS_SIGNATURE = (3, 2)
ROBUSTNESS_ITERATIONS = [100, 50, 50, 100, 20, 100, 50, 50]   # defaults / 10 (rotor log 100 -> 20)
TRACER_RUNS = [(5, 2, 100), (3, 1, 50)]
CONVERTER_MAX_DIM = 4
EUCLIDEAN_DIMS = (2, 4)
QUADRATIC_MAX_DIM = 5


def camel(name: str) -> str:
    head, *rest = name.split("_")
    return head + "".join(p[:1].upper() + p[1:] for p in rest)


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


def row(name, max_error, tol, passed, **extra):
    r = {"name": name, "max": num(max_error), "tol": num(tol), "passed": bool(passed)}
    r.update(extra)
    return r


def quiet(_s):
    pass


# --------------------------------------------------------------------------------------------- suites
def pseudo_suite():
    out = []
    for p, q in PSEUDO_SIGNATURES:
        t = time.time()
        e = PseudoEuclideanAccuracyEvaluator(p, q, PSEUDO_TRIALS, SEED)
        e.out = quiet
        e.run_full_benchmark()
        rows = [row(r.name, r.max_error, r.display_tolerance, r.passed) for r in e.results]
        unexpected = sum(1 for r in e.failures() if "BCH" not in r.name)
        out.append({"p": p, "q": q, "trials": PSEUDO_TRIALS, "seed": SEED, "rows": rows,
                    "unexpected": unexpected, "exceptions": sorted(e.exceptions)})
        print(f"pseudo ({p},{q}): {len(rows)} rows, {len(e.failures())} failures, {unexpected} unexpected, "
              f"{time.time() - t:.1f}s", flush=True)
    return out


def robustness_suite():
    p, q = ROBUSTNESS_SIGNATURE
    e = WittSpaceRobustnessEvaluator(p, q, SEED)
    rows = []
    for (title, method), iterations in zip(WittSpaceRobustnessEvaluator.TESTS, ROBUSTNESS_ITERATIONS):
        try:
            d, w = getattr(e, method)(iterations)
            error = ""
        except Exception as exc:  # noqa: BLE001
            d = w = float("nan")
            error = f"{type(exc).__name__}: {exc}"
        for label, value in (("MetricSpace", d), ("WittSpace", w)):
            rows.append(row(f"{title} [{label}]", value, 1e-7,
                            not error and math.isfinite(value) and value <= 1e-7,
                            method=camel(method), iterations=iterations))
    # the full driver on a small space: report layout (numbers differ), titles and errors
    full = WittSpaceRobustnessEvaluator(1, 1, SEED)
    report = full.run_full_evaluation()
    return {"p": p, "q": q, "seed": SEED, "rows": rows,
            "full": {"p": 1, "q": 1, "lines": report.split("\n"), "errors": len(full.errors),
                     "titles": [t for t, _ in WittSpaceRobustnessEvaluator.TESTS]}}


def tracer_suite():
    runs = []
    for p, q, iterations in TRACER_RUNS:
        lines = []
        errors = rpt.trace(p, q, iterations, out=lines.append)
        rows = [row(f"trace({p},{q},{iterations}) {key}", value, 1e-10, value < 1e-10)
                for key, value in errors.items()]
        runs.append({"p": p, "q": q, "iterations": iterations, "rows": rows,
                     "keys": ["Exp", "Decomposition", "Log", "EndToEnd"], "lines": lines[:4]})
    return runs


def converter_suite():
    results = wmc.validate_all(CONVERTER_MAX_DIM, checks="all", out=quiet)
    labels = {
        "validate_vectors": ["Witt-Diag-Witt Vectors", "Diag-Witt-Diag Vectors"],
        "validate_column_vectors": ["Witt-Diag-Witt Column Vectors", "Diag-Witt-Diag Column Vectors"],
        "validate_subspaces": ["Witt-Diag-Witt Subspace", "Diag-Witt-Diag Subspace"],
        "validate_bivectors": ["Witt-Diag-Witt Bivector", "Diag-Witt-Diag Bivector"],
        "validate_similitudes": ["Witt-Diag-Witt Similitude", "Diag-Witt-Diag Similitude"],
        "validate_similitude_matrices": ["Witt Mat-Sim-Mat Similitude", "Diag Mat-Sim-Mat Similitude"],
        "validate_euclidean_similitude_matrices": ["Witt Similitude Matrix", "Diag Similitude Matrix",
                                                   "Eucl Similitude Matrix"],
        "validate_bivector_exp": ["Witt Bivector Exp", "Diag Bivector Exp"],
    }
    rows = []
    spaces = []
    for (name, p, q), checks in results.items():
        spaces.append({"name": name, "p": p, "q": q, "checks": [camel(c) for c in checks]})
        for check, result in checks.items():
            if check == "validate_quadratic_space_matrices":
                rows.append(row(f"{name}({p},{q}) {camel(check)}", result, 1e-7, result <= 1e-7,
                                check=camel(check), index=1))
                continue
            if result is None:
                continue
            for k, (label, stats) in enumerate(zip(labels[check], result), start=1):
                m = stats.get_max()
                rows.append(row(f"{name}({p},{q}) {label}", m, 1e-7, math.isfinite(m) and m <= 1e-7,
                                check=camel(check), index=k))
    return {"max_dim": CONVERTER_MAX_DIM, "rows": rows, "spaces": spaces}


def euclidean_suite():
    rows = []
    ev.reset_random(10)
    for n in range(EUCLIDEAN_DIMS[0], EUCLIDEAN_DIMS[1] + 1):
        space = ev.get_space(n)
        for validation in ev.ALL_VALIDATIONS:
            try:
                validation(space)
                ok, msg = True, ""
            except Exception as exc:  # noqa: BLE001
                ok, msg = False, f"{type(exc).__name__}: {exc}"
            rows.append(row(f"n={n} {camel(validation.__name__)}", float("nan"), float("nan"), ok, error=msg))
    return {"dims": list(EUCLIDEAN_DIMS), "rows": rows}


def quadratic_suite():
    def run(validations):
        failures = qv.validate_all(QUADRATIC_MAX_DIM, 0, out=quiet, stop_on_failure=False, validations=validations)
        failed = {(f[0], f[1], f[2]): f for f in failures}
        rows = []
        for name, space in qv.get_spaces(QUADRATIC_MAX_DIM, 0):
            for v in validations:
                f = failed.get((name, space.dimensions, v.__name__))
                rows.append(row(f"{name} (dim={space.dimensions}) {camel(v.__name__)}", float("nan"), float("nan"),
                                f is None, known=bool(f is not None and f[4] is not None),
                                known_check=qv.known_defect(name, v.__name__) is not None,
                                error="" if f is None else f[3]))
        return rows, sum(1 for f in failures if f[4] is None), len(failures)

    rows, unexpected, total = run(qv.ALL_VALIDATIONS)
    corrected, c_unexpected, c_total = run(qv.CORRECTED_VALIDATIONS)
    extra, _, _ = run(qv.EXTRA_VALIDATIONS)
    spaces = [{"name": name, "dim": space.dimensions} for name, space in qv.get_spaces(QUADRATIC_MAX_DIM, 0)]
    return {"max_dim": QUADRATIC_MAX_DIM, "rows": rows, "unexpected": unexpected, "failures": total,
            "corrected": corrected, "corrected_failures": c_total, "extra": extra, "spaces": spaces,
            "all_names": [camel(v.__name__) for v in qv.ALL_VALIDATIONS],
            "corrected_names": [camel(v.__name__) for v in qv.CORRECTED_VALIDATIONS],
            "extra_names": [camel(v.__name__) for v in qv.EXTRA_VALIDATIONS],
            "known": [{"check": camel(k), "reason": v[1]} for k, v in qv.KNOWN_CSHARP_DEFECTS.items()]}


# --------------------------------------------------------------------------------------------- helpers
def helpers():
    h = {}
    a = np.array([[1.0, -2.0, 0.5], [0.25, 3.0, -1.5], [2.0, 0.0, 1.0]])
    b = a + 1e-3 * np.array([[1.0, 0.0, -2.0], [0.5, 1.0, 0.0], [0.0, -1.0, 3.0]])
    h["a"] = arr(a)
    h["b"] = arr(b)
    h["rel_fro"] = num(relative_frobenius_error(b, a))
    h["rel_fro_zero"] = num(relative_frobenius_error(b, np.zeros((3, 3))))
    h["rel_dev_matrix"] = num(crc.relative_deviation(b, a))
    h["rel_dev_vector"] = num(crc.relative_deviation(b[:, 0], a[:, 0]))
    h["rel_dev_scalar"] = num(crc.relative_deviation(3.5, -2.0))
    h["rel_dev_shape"] = num(crc.relative_deviation(a, a[:, :2]))
    c = a.copy()
    c[1, 2] = np.nan
    h["c"] = arr(c)
    h["bits_ab"] = num(crc.bit_mismatches(a, b))
    h["bits_ac"] = num(crc.bit_mismatches(a, c))
    h["bits_cc"] = num(crc.bit_mismatches(c, c))
    h["bits_shape"] = num(crc.bit_mismatches(a, a[:2, :]))

    basis = np.array([[1.0, 0.5], [0.0, 2.0], [-1.0, 1.0], [0.5, -0.25]])
    h["basis"] = arr(basis)
    h["minor_13"] = num(crc.minor(basis, (0, 2)))
    h["minor_empty"] = num(crc.minor(basis, ()))
    h["plucker"] = arr(crc.plucker_coordinates(basis, 1.7))
    h["plucker_grade0"] = arr(crc.plucker_coordinates(np.zeros((4, 0)), 2.5))
    terms = crc.plucker_terms(basis, 2, -0.5, 4)
    h["plucker_terms"] = [{"indices": [i + 1 for i in k], "value": num(v)} for k, v in terms.items()]
    ref = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    h["ref"] = arr(ref)
    h["oriented_weight"] = num(crc.oriented_weight(ref, basis[:, ::-1], 3.0))
    h["oriented_weight_pos"] = num(crc.oriented_weight(ref, basis, 3.0))
    h["oriented_weight_grade0"] = num(crc.oriented_weight(np.zeros((4, 0)), np.zeros((4, 0)), 3.0))
    other = basis + 1e-4 * np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 0.0], [2.0, -1.0]])
    h["other"] = arr(other)
    h["span_mismatch"] = num(crc.span_mismatch(basis, other))
    h["span_mismatch_dims"] = num(crc.span_mismatch(basis, other[:, :1]))
    h["span_mismatch_empty"] = num(crc.span_mismatch(np.zeros((4, 0)), np.zeros((4, 0))))

    # subspaces through a Hadamard frame
    ws = WittQuadraticSpace.witt(2, 2)
    cs = ws.to_canonical_space()
    hm = np.asarray(ws.get_hadamard_matrix(), dtype=float)
    frame = crc.CoordinateFrame(hm)
    h["hadamard"] = arr(hm)
    h["frame_orientation"] = num(frame.orientation)
    v = np.array([0.5, -1.0, 2.0, 0.25])
    h["v"] = arr(v)
    h["frame_to_witt"] = arr(frame.to_witt(v))
    h["frame_from_witt"] = arr(frame.from_witt(v))
    h["frame_operator_to_witt"] = arr(frame.operator_to_witt(np.vstack([a, [1.0, 2.0, 3.0]])[:, [0, 1, 2, 0]]))
    h["frame_op_input"] = arr(np.vstack([a, [1.0, 2.0, 3.0]])[:, [0, 1, 2, 0]])
    h["frame_operator_from_witt"] = arr(frame.operator_from_witt(np.vstack([a, [1.0, 2.0, 3.0]])[:, [0, 1, 2, 0]]))
    expected = ws.subspace(basis, 1.7)
    actual = cs.subspace(hm.T @ basis, 1.7)
    actual_off = cs.subspace(hm.T @ other, 1.7)
    h["subspace_mismatch_same"] = num(crc.subspace_mismatch(actual, expected, frame))
    h["subspace_mismatch_off"] = num(crc.subspace_mismatch(actual_off, expected, frame))
    h["subspace_mismatch_neg"] = num(crc.subspace_mismatch(actual, expected, frame, -1.0))
    h["subspace_mismatch_unoriented"] = num(crc.subspace_mismatch(actual, expected, frame, -1.0, True))
    h["subspace_mismatch_dims"] = num(crc.subspace_mismatch(cs.subspace(hm.T @ basis[:, :1]), expected, frame))
    h["raw_bits_same"] = num(crc.raw_subspace_bit_mismatches(expected, ws.subspace(basis, 1.7)))
    h["raw_bits_weight"] = num(crc.raw_subspace_bit_mismatches(expected, ws.subspace(basis, 1.8)))
    lin = np.array([[2.0, 1.0, 0.0, 0.0], [0.0, 3.0, 1.0, 0.0], [0.0, 0.0, -1.0, 0.5], [0.0, 0.0, 0.0, 0.5]])
    h["linear_map"] = arr(lin)
    es_w = ws.get_generalized_eigenspaces(lin)
    es_c = cs.get_generalized_eigenspaces(hm.T @ lin @ hm)
    h["eigenspace_mismatch"] = num(crc.eigenspace_mismatch(es_w, es_c, frame))
    h["eigenspace_count"] = len(es_w)
    h["invariance_error"] = num(PseudoEuclideanAccuracyEvaluator._invariance_error(es_w, lambda q: lin @ q))
    h["invariance_error_empty"] = num(PseudoEuclideanAccuracyEvaluator._invariance_error({}, lambda q: q))
    rot = np.array([[0.0, -1.0], [1.0, 0.0]])
    h["neg_axis_rot"] = crc.has_eigenvalue_on_negative_axis(rot)
    h["neg_axis_diag"] = crc.has_eigenvalue_on_negative_axis(np.diag([1.0, -2.0, 3.0]))
    h["neg_axis_pos"] = crc.has_eigenvalue_on_negative_axis(np.diag([1.0, 2.0]))
    h["fit_residual"] = num(crc.fit_residual(a, b, a @ a))
    u = crc.euclidean_orthonormal_basis(basis)
    h["eob_projector"] = arr(u @ u.T)

    # compensated kernels (fma-exact)
    m = np.array([[1.0, 1e-8, 0.0], [1e-8, -1.0, 3.0], [0.0, 3.0, 1e16]])
    x = np.array([1.0 + 2 ** -30, -3.0, 1e-8])
    y = np.array([0.1, 0.7, -2e-16])
    h["m"] = arr(m)
    h["x"] = arr(x)
    h["y"] = arr(y)
    hi, lo = crc.compensated_bilinear(m, x, y)
    h["cb_hi"] = num(hi)
    h["cb_lo"] = num(lo)
    xy = np.column_stack([x, y, x - y])
    h["xy"] = arr(xy)
    h["cgram"] = arr(crc.compensated_gram(m, xy))
    h["cprod"] = arr(crc.compensated_product(m, xy))
    h["dd_sum"] = num(crc.double_double_sum((1.0, 1e-17), (1e-16, -3e-33), (-1.0, 0.0)))
    s, lo2 = crc.accumulate_two_sum(1.0, 0.0, 1e-16, 1e-33)
    h["two_sum"] = [num(s), num(lo2)]
    big = np.array([[0.3, -1.2, 0.4], [0.9, 0.1, -0.7], [-0.5, 0.8, 0.2]])
    h["big"] = arr(big)
    h["ref_exp"] = arr(crc.reference_exp(big))
    h["ref_exp_small"] = arr(crc.reference_exp(0.1 * big))
    h["combinations"] = [[i + 1 for i in c] for c in crc.combinations(4, 2)]
    h["sign_codes"] = [crc.sign_code(v) for v in (-2.0, 0.0, 3.0, float("nan"))]
    h["mismatch"] = [num(crc.mismatch(True)), num(crc.mismatch(False))]

    # CheckRecorder scenario
    k = crc.CheckRecorder()
    worst = {}

    def errors(inp):
        e = 0.0
        e += k.scalar("scalar", lambda: inp, lambda: inp * (1 + 1e-9))
        e += k.scalar("scalar nan", lambda: float("nan"), lambda: 1.0)
        e += k.array("array", lambda: a, lambda: b)
        e += k.array("array exact", lambda: a, lambda: b, True)
        e += k.array("array size", lambda: a, lambda: a[:, :2])
        e += k.bits("bits", lambda: a, lambda: c)
        e += k.same("same false", lambda: 1 > 2)
        e += k.same("same throws", lambda: 1 / 0)
        e += k.throw_agreement("throw agree", lambda: 1 / 0, lambda: [][1])
        e += k.throw_agreement("throw disagree", lambda: 1 / 0, lambda: 1.0)
        e += k.decision("decision eq", lambda: "e1^e2", lambda: "e1^e2")
        e += k.decision("decision ne", lambda: True, lambda: False)
        e += k.vector("vector", lambda: frame.to_witt(v), lambda: v * (1 + 1e-6), frame)
        e += k.vector("vector signless", lambda: frame.to_witt(v), lambda: -v, frame, 1.0, True)
        e += k.matrix("matrix", lambda: frame.operator_to_witt(lin), lambda: lin, frame, True)
        e += k.matrix("matrix cols", lambda: frame.to_witt(basis), lambda: basis, frame, False)
        e += k.plain("plain", lambda: a, lambda: b)
        e += k.subspace("subspace", lambda: expected, lambda: actual_off, frame)
        e += k.raw_subspace("raw subspace", lambda: expected, lambda: ws.subspace(basis, 1.8))
        e += k.dictionary_bits("dict", lambda: {(0, 1): 1.0, (1, 2): 2.0}, lambda: {(0, 1): 1.0, (0, 2): 3.0})
        return e + 0.25

    h["recorder_total"] = num(k.run_representation(errors, 2.0, worst, 1e-7))
    h["recorder_total_unguarded"] = num(k.run_representation(lambda inp: inp["missing"], {}, worst))
    h["recorder_worst"] = [{"check": key, "value": num(val)} for key, val in sorted(worst.items())]

    # formatting: cross-representation base and pseudo-Euclidean tables
    lines = []
    base = crc.CrossRepresentationEvaluatorBase("Witt(2,1)", 3, 10, 42)
    base.out = lines.append
    stats = crc.PerSpaceStatistics(["Canonical", "Sylvester"])
    for value in (1e-16, 3e-15, 2e-14):
        stats["Canonical"].add(value)
    for value in (1e-9, 0.5, float("nan")):
        stats["Sylvester"].add(value)
    base.print_results("Test Section (deviations)", stats)
    ref_stats = DataStatistics()
    for value in (0.0, 1.0, 2.0, 100.0):
        ref_stats.add(value)
    base.print_reference_line("Witt ref", ref_stats, "Reference Section")
    base.record_single("Single", "Canonical", 1e-3)
    base.print_breakdown("Canonical", [("w.Magnitude()", 1e-17), ("w.Exp()", 2.5e-8)])
    base.print_worst_per_check("Sylvester", {"a check": 1e-12, "b check": 3e-7})
    crc.print_flagged_checks(base.out, {"Canonical": {"x": 1e-6, "y": 2e-6, "z": 1e-9, "w": 2e-6},
                                        "Sylvester": {"q": 1e-10}}, 1e-7)
    h["base_lines"] = lines
    h["base_results"] = [row(r.name, r.max_error, r.display_tolerance, r.passed, note=r.note) for r in base.results]
    h["base_failures"] = len(base.failures())

    pe = PseudoEuclideanAccuracyEvaluator(2, 0, 3, 42, print_all=True)
    plines = []
    pe.out = plines.append
    s1, s2, s3, s4 = DataStatistics(), DataStatistics(), DataStatistics(), DataStatistics()
    for s, values in ((s1, (1e-15, 2e-15)), (s2, (3e-12, 1.5e-16, 2.5e-13)), (s3, (0.0, 0.0)), (s4, (float("nan"), 1.0))):
        for value in values:
            s.add(value)
    pe._print_results("Table Test (||x||)", {"Witt": s1, "Diagonal": s2, "Quadratic": s3, "Euclidean": s4})
    h["pseudo_lines"] = plines
    h["pseudo_dims"] = [pe.dim, int(pe.is_euclidean), len(pe.reps)]

    # Witt converter helpers
    st = DataStatistics()
    for value in (1e-16, 2e-15, 0.0, 7e-14):
        st.add(value)
    h["header_string"] = wmc.header_string("Validation")
    h["stats_string"] = wmc.stats_string(st, "Witt-Diag-Witt Vectors")
    qlines = []
    h["quadratic_space_matrices"] = num(wmc.validate_quadratic_space_matrices(WittMetricConverter.witt(3, 2),
                                                                             qlines.append))
    h["quadratic_space_matrices_line"] = qlines[0]
    h["converter_spaces"] = [{"name": n, "p": c.base_witt_space.positive_dimensions,
                              "q": c.base_witt_space.negative_dimensions} for n, c in wmc.get_spaces(6)]
    h["known_defect"] = [
        {"space": s, "check": camel(c), "known": qv.known_defect(s, c) is not None}
        for s, c in (("Dense Minkowski", "quadratic_properties_consistent"),
                     ("Minkowski", "quadratic_properties_consistent"),
                     ("Euclidean", "estimate_similarity_scale_check"),
                     ("Dense Euclidean", "get_quadratic_coordinate_transform_check"),
                     ("Dense Degenerate", "metric_matrix_determinant_correct"),
                     ("Degenerate", "metric_matrix_determinant_correct"),
                     ("Euclidean", "basis_vector_correct"))]
    return h


def main(path: str) -> None:
    t = time.time()
    data = {"helpers": helpers()}
    print(f"helpers {time.time() - t:.1f}s", flush=True)
    for key, fn in (("robustness", robustness_suite), ("tracer", tracer_suite), ("converter", converter_suite),
                    ("euclidean", euclidean_suite), ("quadratic", quadratic_suite), ("pseudo", pseudo_suite)):
        t = time.time()
        data[key] = fn()
        print(f"{key} {time.time() - t:.1f}s", flush=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=1)
    print(f"wrote {path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tests/data_validations_v5.json")
