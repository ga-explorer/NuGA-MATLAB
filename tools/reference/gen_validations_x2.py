"""Reference data for the MATLAB X2 validation ports (tests/ValidationsX2Test.m).

Run from the library root with the NuGApy venv:
    .venv/bin/python -I NuGA-MATLAB/tools/reference/gen_validations_x2.py NuGA-MATLAB/tests/data_validations_x2.json

Ported modules: validations/quadratic_spaces_witt.py (QuadraticSpacesWittAccuracyEvaluator) and
validations/quadratic_subspaces_witt.py (QuadraticSubspacesWittAccuracyEvaluator, CrossWittSubspaceInputs).

The random streams of MATLAB and NumPy differ, so the evaluators are compared row by row through their names,
order, pass flags and the order of magnitude of their maximum errors. Both suites run the ``__main__`` path
(``run_full_benchmarks(trials, seed, min_dimensions, max_dimensions)``) with small settings; each evaluator is
``{"name", "dims", "p", "q", "rows", "failures"}`` and each row ``{"name", "max", "tol", "passed"}``.
The deterministic helpers are evaluated on explicit inputs (``helpers``) and compared to ~1e-12.

Non-finite floats are written as the strings "NaN", "Infinity" and "-Infinity" (strict JSON). Index sets and
indices are saved 0-based as in Python (the test converts them).
"""
from __future__ import annotations

import json
import math
import sys
import time
import warnings

import numpy as np

from nuga.spaces.witt import WittQuadraticSpace
from nuga.tolerances import NumericalLinearAlgebraTolerances
from nuga.validations import cross_rep_common as crc
from nuga.validations import quadratic_spaces_witt as qsp
from nuga.validations import quadratic_subspaces_witt as qss
from nuga.validations.quadratic_spaces_witt import QuadraticSpacesWittAccuracyEvaluator
from nuga.validations.quadratic_subspaces_witt import QuadraticSubspacesWittAccuracyEvaluator

warnings.filterwarnings("ignore", category=RuntimeWarning)

SEED = 42
MIN_DIM = 2
MAX_DIM = 4
SPACES_TRIALS = 5
SUBSPACES_TRIALS = 5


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


def row(r):
    return {"name": r.name, "max": num(r.max_error), "tol": num(r.display_tolerance), "passed": bool(r.passed)}


def quiet(_s):
    pass


def blade(s):
    """A subspace as its weight, grade and Plücker coordinates (an invariant of the blade)."""
    basis = np.asarray(s.get_basis_matrix(), dtype=float)
    return {"weight": num(s.weight), "grade": int(s.subspace_dimensions),
            "plucker": arr(crc.plucker_coordinates(basis, float(s.weight)))}


# --------------------------------------------------------------------------------------------- suites
def suite(cls, trials):
    """The __main__ path: cls.run_full_benchmarks(trials, seed, min, max), its report silenced."""
    import contextlib
    import io

    t = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        evaluators = cls.run_full_benchmarks(trials=trials, seed=SEED, min_dimensions=MIN_DIM,
                                             max_dimensions=MAX_DIM)
    out = []
    for e in evaluators:
        w = e.witt_space
        out.append({"name": e.space_name, "dims": e.dimensions, "p": w.positive_dimensions,
                    "q": w.negative_dimensions, "rows": [row(r) for r in e.results],
                    "failures": len(e.failures())})
    bad = sum(len(e.failures()) for e in evaluators)
    print(f"{cls.__name__}: {len(out)} evaluators, {sum(len(x['rows']) for x in out)} rows, {bad} failures, "
          f"{time.time() - t:.1f}s", flush=True)
    return {"trials": trials, "seed": SEED, "min": MIN_DIM, "max": MAX_DIM, "evaluators": out, "bad": bad}


# --------------------------------------------------------------------------------------------- helpers
def subspace_helpers():
    h = {}
    h["coordinate_selector"] = [{"n": n, "k": k, "zero_first": zf, "m": arr(qss._coordinate_selector(n, k, zf))}
                                for n, k, zf in ((4, 0, True), (4, 2, True), (4, 2, False), (3, 3, False),
                                                 (5, 1, False), (5, 4, True))]
    h["get_spaces"] = [{"name": name, "p": s.positive_dimensions, "q": s.negative_dimensions}
                       for name, s in qss.get_spaces(2, 8)]

    # CGA references on explicit canonical blades
    mink = WittQuadraticSpace.minkowski(4).to_canonical_space()
    eucl = WittQuadraticSpace.euclidean(3).to_canonical_space()
    split = WittQuadraticSpace.witt(2, 2).to_canonical_space()
    v = mink.vector(np.array([0.3, -0.5, 0.7, 0.2]), weight=1.7)
    plane = mink.subspace(np.array([[1.0, 0.2], [0.0, 1.0], [0.5, -0.3], [0.25, 0.75]]), 0.9)
    ev = eucl.vector(np.array([0.3, -0.5, 0.7]), weight=1.7)
    cga = {"mink_dims": 4,
           "eo": num(qss._cga_eo_reference(v)), "ei": num(qss._cga_ei_reference(v)),
           "eo_library": num(v.get_cga_vector_eo_scalar()), "ei_library": num(v.get_cga_vector_ei_scalar()),
           "map_plane": blade(qss._cga_map_reference(plane)),
           "map_plane_library": blade(plane.map_using_cga_musical_isomorphism()),
           "eucl_eo": num(qss._cga_eo_reference(ev)), "eucl_ei": num(qss._cga_ei_reference(ev)),
           "eucl_map": blade(qss._cga_map_reference(ev))}
    errors = {}
    for label, fn in (("eo_plane", lambda: qss._cga_eo_reference(plane)),
                      ("ei_plane", lambda: qss._cga_ei_reference(plane)),
                      ("map_split", lambda: qss._cga_map_reference(split.vector(np.array([1.0, 2.0, 3.0, 4.0])))),
                      ("require_split", lambda: qss._require_minkowski(split.vector(np.array([1.0, 2.0, 3.0, 4.0])))),
                      ("require_mink", lambda: qss._require_minkowski(v))):
        try:
            fn()
            errors[label] = ""
        except Exception as exc:  # noqa: BLE001
            errors[label] = f"{type(exc).__name__}: {exc}"
    cga["errors"] = errors
    h["cga"] = cga

    w21 = WittQuadraticSpace.witt(2, 1)
    basis = np.array([[1.0, 0.4], [0.2, -0.7], [0.5, 0.9]])
    h["off_diagonal_gram_residual"] = {"p": 2, "q": 1, "basis": arr(basis),
                                       "value": num(qss._off_diagonal_gram_residual(w21, basis))}

    dual_basis = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, -0.5]])
    h["dual_blade"] = {"p": 2, "q": 1, "weight": 2.5, "basis": arr(dual_basis),
                       "blade": blade(qss._dual_blade(w21, (2.5, dual_basis))),
                       "scalar_weight": num(qss._dual_blade(w21, (-1.25, np.zeros((3, 0)))).weight),
                       "hodge": blade(qss._dual_blade(w21, w21.subspace(dual_basis, 1.5).get_hodge_dual_data()))}

    w22 = WittQuadraticSpace.witt(2, 2)
    q, _ = np.linalg.qr(np.array([[1.0, 0.3], [0.2, -1.0], [0.4, 0.5], [-0.6, 0.1]]))
    source = w22.subspace(q, 1.3, True)
    frame = crc.CoordinateFrame(np.asarray(w22.get_hadamard_matrix(), dtype=float))
    moved = qss._transport(w22.to_canonical_space(), frame, source)
    scalar_moved = qss._transport(w22.to_sylvester_space(), crc.IDENTITY_FRAME, w22.scalar(-0.75))
    h["transport"] = {"p": 2, "q": 2, "q_basis": arr(q), "weight": 1.3, "basis": arr(moved.get_basis_matrix()),
                      "moved_weight": num(moved.weight), "scalar_weight": num(scalar_moved.weight),
                      "scalar_grade": int(scalar_moved.subspace_dimensions)}

    h["list_bits"] = [{"x": arr(x), "y": arr(y), "value": num(qss._list_bits(list(x.T), list(y.T), crc.bit_mismatches))}
                      for x, y in ((np.eye(3)[:, :2], np.eye(3)[:, :2]),
                                   (np.eye(3)[:, :2], np.eye(3)),
                                   (np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[1.0, 2.5], [3.0, 4.5]])))]

    e = QuadraticSubspacesWittAccuracyEvaluator(w21, "", 1, SEED)
    rb = np.array([[0.6, 0.0], [0.8, 0.0], [0.0, 1.0]])
    rev = e._reversed_orientation(w21.subspace(rb, 0.8, True))
    h["reversed"] = {"basis_in": arr(rb), "basis": arr(rev.get_basis_matrix()), "weight": num(rev.weight),
                     "scalar_weight": num(e._reversed_orientation(w21.scalar(1.5)).weight)}
    h["names"] = {"from_dimensions_5": QuadraticSubspacesWittAccuracyEvaluator.from_dimensions(5, 1).space_name,
                  "from_signature_1_2": QuadraticSubspacesWittAccuracyEvaluator.from_signature(1, 2, 1).space_name,
                  "blank": QuadraticSubspacesWittAccuracyEvaluator(w22, "  ", 1).space_name,
                  "named": QuadraticSubspacesWittAccuracyEvaluator(w22, "Split", 1).space_name}

    ops = []   # a list of {key, blade}: jsondecode would mangle '+x' / '-x' into colliding field names
    x = w21.vector(np.array([0.5, -1.0, 2.0]), weight=1.0)
    y = w21.vector(np.array([1.0, -2.0, 4.0]), weight=0.5)
    vec = np.array([0.25, 0.5, -0.5])
    for key, args in (("+x", (x,)), ("-x", (x,)), ("x + y", (x, y)), ("x - y", (x, y)), ("x + v", (x, vec)),
                      ("v + x", (vec, x)), ("x - v", (x, vec)), ("v - x", (vec, x)), ("s * x", (1.5, x)),
                      ("x * s", (x, 1.5)), ("x / s", (x, 4.0))):
        ops.append({"key": key, "blade": blade(qss._OPERATORS[key](*args))})
    sc = w21.scalar(2.0)
    for key, args in (("x + s", (sc, 0.5)), ("s + x", (0.5, sc)), ("x - s", (sc, 0.5)), ("s - x", (0.5, sc))):
        ops.append({"key": key, "blade": blade(qss._OPERATORS[key](*args))})
    h["operators"] = {"x": arr(np.array([0.5, -1.0, 2.0])), "y": arr(np.array([1.0, -2.0, 4.0])), "v": arr(vec),
                      "results": ops}
    return h


def space_helpers():
    h = {}
    h["det_parts"] = [{"data": arr(d), "parts": arr(qsp._det_parts(d))}
                      for d in ((1.0, 0.0, 1.0), (-1.0, math.log(2.0), -2.0), (0.0, -math.inf, 0.0))]
    h["get_spaces"] = [{"name": name, "p": s.positive_dimensions, "q": s.negative_dimensions}
                       for name, s in QuadraticSpacesWittAccuracyEvaluator.get_spaces(2, 8)]

    w = WittQuadraticSpace.witt(2, 2)
    e = QuadraticSpacesWittAccuracyEvaluator(w, "", 1, SEED)
    normal = np.array([1.0, 0.5, 0.25, 2.0])
    null_normal = np.array([1.0, 0.5, -0.25, 2.0])   # <n, n> = 0 in Witt(2, 2)
    normals = np.array([[1.0, 0.3, 0.0], [0.0, 1.0, 0.2], [0.0, -0.4, 1.0], [0.0, 0.1, 0.5]])
    m = np.array([[1.0, 0.2, 0.0, 0.1], [0.3, 1.1, -0.2, 0.0], [0.0, 0.4, 0.9, 0.2], [0.5, 0.0, 0.1, 1.2]])
    try:
        e.reference_metric_reflection(null_normal)
        null_error = ""
    except Exception as exc:  # noqa: BLE001
        null_error = f"{type(exc).__name__}: {exc}"
    h["reflections"] = {"p": 2, "q": 2, "normal": arr(normal), "normals": arr(normals),
                        "null_normal": arr(null_normal), "null_error": null_error,
                        "reflection": arr(e.reference_metric_reflection(normal)),
                        "product": arr(e.reference_metric_reflection_product(normals)),
                        "m": arr(m), "isometry_residual": num(e.metric_isometry_residual(m)),
                        "isometry_residual_product": num(e.metric_isometry_residual(
                            e.reference_metric_reflection_product(normals)))}

    u = np.array([1.5e3, -2.0e-4, 3.0, 0.7])
    v = np.array([-0.2, 4.0e2, 1.0e-3, -5.0])
    b = np.array([[1.0, 0.5, -0.3], [0.2, -1.0, 0.4], [0.0, 0.3, 1.0], [-0.6, 0.1, 0.2]])
    cf = e.canonical_frame
    metric_c = np.asarray(e.canonical_space.get_metric_matrix(), dtype=float)
    h["kernel"] = {"u": arr(u), "v": arr(v), "b": arr(b),
                   "witt": num(qsp.QuadraticSpacesWittAccuracyEvaluator._kernel_arithmetic_error(
                       w, e.witt_metric, u, v, b)),
                   "canonical": num(qsp.QuadraticSpacesWittAccuracyEvaluator._kernel_arithmetic_error(
                       e.canonical_space, metric_c, cf.from_witt(u), cf.from_witt(v), cf.columns_from_witt(b))),
                   "transport": num(e._kernel_transport_error(metric_c, cf.from_witt(u), cf.from_witt(v), u, v))}

    h["representation"] = {"canonical": num(e._representation_metric_data_errors("Canonical")),
                           "sylvester": num(e._representation_metric_data_errors("Sylvester"))}
    try:
        e._representation_metric_data_errors("Witt")
        h["representation"]["unknown"] = ""
    except Exception as exc:  # noqa: BLE001
        h["representation"]["unknown"] = type(exc).__name__
    h["catalog"] = {"canonical": num(e._basis_subspaces_catalog_errors(e.canonical_space)),
                    "sylvester": num(e._basis_subspaces_catalog_errors(e.sylvester_space))}
    h["accepts"] = {"same": bool(qsp.QuadraticSpacesWittAccuracyEvaluator._accepts(w, b, b)),
                    "mismatched": bool(qsp.QuadraticSpacesWittAccuracyEvaluator._accepts(w, b, b[:, :2])),
                    "rows": bool(qsp.QuadraticSpacesWittAccuracyEvaluator._accepts(w, b[:3, :], b[:3, :]))}

    # subspace construction on explicit inputs (p, q) = (2, 2): mismatch, bits and the trial-0 breakdown
    frame = e.random_strict_orthonormal_frame(2)   # random but recorded: the test feeds it back
    vector_array = np.array([0.3, -0.6, 0.9, 0.1])
    a1 = np.array([1.0, 0.0, 0.0, 0.0])
    b1 = np.array([0.0, 0.6, 0.8, 0.0])
    x = dict(weight=1.75, vector=np.array([0.2, -0.4, 0.6, 0.8]), second_vector=np.array([-0.5, 0.1, 0.3, 0.7]),
             normal=np.array([0.9, 0.2, -0.3, 0.4]), vector_array=vector_array, short_array=vector_array[:3].copy(),
             basis=np.array([[0.5, -0.2, 0.1], [0.3, 0.8, -0.4], [-0.6, 0.1, 0.9], [0.2, 0.4, 0.3]]),
             orthonormal_basis=frame, plane_skew=np.outer(a1, b1) - np.outer(b1, a1))
    construction = {"x": {k: arr(val) if isinstance(val, np.ndarray) else num(val) for k, val in x.items()}}
    for label, space, c in (("canonical", e.canonical_space, e.canonical_frame),
                            ("sylvester", e.sylvester_space, e.identity_frame)):
        breakdown = []
        mm, bits = e._subspace_construction_errors(space, c, x, breakdown)
        construction[label] = {"mismatch": num(mm), "bits": num(bits),
                               "checks": [k for k, _ in breakdown], "values": [num(v) for _, v in breakdown]}
    h["construction"] = construction

    basis3 = np.array([[0.5, -0.2], [0.3, 0.8], [-0.6, 0.1], [0.2, 0.4]])
    h["dictionary"] = {"basis": arr(basis3), "grade": 2, "weight": -1.25,
                       "canonical": num(e._subspace_from_dictionary_errors(e.canonical_space, e.canonical_frame,
                                                                           basis3, 2, -1.25)),
                       "sylvester": num(e._subspace_from_dictionary_errors(e.sylvester_space, e.identity_frame,
                                                                           basis3, 2, -1.25)),
                       "canonical_scalar": num(e._subspace_from_dictionary_errors(
                           e.canonical_space, e.canonical_frame, np.zeros((4, 0)), 0, 0.75))}

    coefficients = np.array([[0.0, 0.3, -0.1, 0.2], [-0.3, 0.0, 0.4, 0.0], [0.1, -0.4, 0.0, 0.5],
                             [-0.2, 0.0, -0.5, 0.0]])
    generator = coefficients @ e.witt_metric
    rotor = crc.reference_exp(0.5 * generator)
    xb = dict(coefficients=coefficients, rotor=rotor, generator=generator, u=np.array([0.2, -0.4, 0.6, 0.8]),
              v=np.array([-0.5, 0.1, 0.3, 0.7]), plane_weight=1.2)
    h["bivector"] = {"coefficients": arr(coefficients), "plane_weight": 1.2, "u": arr(xb["u"]), "v": arr(xb["v"]),
                     "canonical": num(e._bivector_construction_errors(e.canonical_space, e.canonical_frame, xb)),
                     "sylvester": num(e._bivector_construction_errors(e.sylvester_space, e.identity_frame, xb))}
    sim_normals = np.array([[1.0, 0.3, 0.2], [1.0, 1.0, 0.2], [0.0, -0.4, 1.0], [0.0, 0.1, 0.5]])  # non-null
    a2 = np.array([0.6, 0.8, 0.0, 0.0])
    b2 = np.array([0.0, 0.0, 0.6, 0.8])
    xs = dict(scale=1.3, plane_weight=0.8, u=xb["u"], v=xb["v"], generator=0.5 * generator,
              plane_skew=0.4 * (np.outer(a2, b2) - np.outer(b2, a2)), normals=sim_normals,
              rotor=crc.reference_exp(0.5 * generator))
    xs["improper"] = e.reference_metric_reflection_product(normals)
    h["similitude"] = {"scale": 1.3, "plane_weight": 0.8, "normals": arr(sim_normals),
                       "canonical": num(e._similitude_construction_errors(e.canonical_space, e.canonical_frame, xs)),
                       "sylvester": num(e._similitude_construction_errors(e.sylvester_space, e.identity_frame, xs))}

    h["eigenspaces"] = {"map": arr(m),
                        "canonical": num(e._eigenspace_errors(e.canonical_space, e.canonical_frame, m)),
                        "sylvester": num(e._eigenspace_errors(e.sylvester_space, e.identity_frame, m))}
    tv = np.array([0.25, -1.5, 0.0, 2.0])
    h["text"] = {"v": arr(tv), "canonical": num(e._coordinate_transform_text_errors(e.canonical_space, tv)),
                 "sylvester": num(e._coordinate_transform_text_errors(e.sylvester_space, tv)),
                 "witt_text": w.to_ga_text(tv), "canonical_text": e.canonical_space.to_ga_text(tv)}

    # the layout block of the metric-data benchmark: printed lines and the recorded value
    lines = []
    e.out = lines.append
    e._print_witt_layout_errors()
    h["layout"] = {"lines": lines, "value": num(e.results[-1].max_error), "name": e.results[-1].name}
    return h


def main(path: str) -> None:
    t = time.time()
    data = {
        "spaces": suite(QuadraticSpacesWittAccuracyEvaluator, SPACES_TRIALS),
        "subspaces": suite(QuadraticSubspacesWittAccuracyEvaluator, SUBSPACES_TRIALS),
        "helpers": {"subspaces": subspace_helpers(), "spaces": space_helpers()},
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=1, ensure_ascii=True, allow_nan=False)
    print(f"wrote {path} in {time.time() - t:.1f}s")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data_validations_x2.json")
