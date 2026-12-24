"""Reference data for the MATLAB validation tests of the GV1 port (tests/ValidationsGV1Test.m).

Covers nuga.validations.cga_common (CgaCommon / CgaRandom in MATLAB) and
nuga.validations.canonical_cga_accuracy (CanonicalCGaAccuracyEvaluator). Run from the library root
with the NuGApy venv:
    .venv/bin/python -I NuGA-MATLAB/tools/reference/gen_validations_gv1.py

Writes tests/data_validations_gv1.json with
  evaluator  the "canonical-cga-accuracy" suite (validations/__main__.py, _oracle runner) for
             n = 2..4, TRIALS trials, seed 42: per n, the benchmark rows (name, note, max error,
             display tolerance, pass flag) and the suite's failure count;
  helpers    cga_common module functions on explicit inputs. Python 0-based arguments are saved
             already converted for MATLAB where the MATLAB API is 1-based (sub_vector start), and
             the callables of dense / vdense / mdense are written so that the MATLAB 1-based
             version gives the same values;
  evaluator_helpers  the deterministic helper methods of the evaluator (n = 3) on explicit inputs;
  messages   the AssertionError texts of check / check_approx / check_equal / check_be_one_of.

The evaluators draw from NumPy streams that MATLAB cannot reproduce, so only their structure
(names, order, tolerances, pass flags) and the order of magnitude of the max errors are compared.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import warnings

import numpy as np

from nuga.validations import cga_common as cc
from nuga.validations.__main__ import SUITES
from nuga.validations.canonical_cga_accuracy import CanonicalCGaAccuracyEvaluator

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TESTS = os.path.join(ROOT, "tests")

DIMS = (2, 4)
TRIALS = 10
SEED = 42


def _f(x):
    """JSON-safe float (the data hold no NaN or Inf)."""
    x = float(x)
    assert math.isfinite(x), x
    return x


def _arr(a):
    a = np.asarray(a, dtype=float)
    return a.tolist()


def evaluator_data():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    lo, hi = DIMS
    per_n = []
    for e in CanonicalCGaAccuracyEvaluator.run_full_benchmarks(trials=TRIALS, seed=SEED, min_dimensions=lo,
                                                                max_dimensions=hi):
        rows = [{"name": r.name, "note": r.note, "max_error": _f(r.max_error),
                 "tolerance": _f(r.display_tolerance), "passed": bool(r.passed)} for r in e.results]
        per_n.append({"n": e.euclidean_dimensions, "space_name": e.space_name, "rows": rows,
                      "failures": len(e.failures())})
    ns = argparse.Namespace(trials=TRIALS, seed=SEED, min_dimensions=lo, max_dimensions=hi, all_lines=False)
    bad = SUITES["canonical-cga-accuracy"](ns)
    return {"dims": list(range(lo, hi + 1)), "trials": TRIALS, "seed": SEED, "per_n": per_n, "suite_bad": bad,
            "failure_score": CanonicalCGaAccuracyEvaluator.FAILURE_SCORE}


def helper_data():
    p = np.array([1.5, -2.0, 0.25])
    t = np.array([0.1, 0.2, -0.3])
    c = np.array([0.5, 0.5, -1.0])
    m = np.array([[1.0, 2.0, 0.5], [0.0, -1.0, 3.0], [2.0, 1.0, 1.0]])
    normal = np.array([1.0, 2.0, 2.0])
    s, distance = 1.7, 0.8
    counter = iter(range(100))
    h = {
        "inputs": {"p": _arr(p), "t": _arr(t), "c": _arr(c), "m": _arr(m), "normal": _arr(normal), "s": s,
                   "distance": distance},
        "DEFAULT_TOLERANCE": cc.DEFAULT_TOLERANCE,
        "apply_translation": _arr(cc.apply_translation(p, t)),
        "apply_uniform_scaling": _arr(cc.apply_uniform_scaling(p, s, c)),
        "apply_linear_map": _arr(cc.apply_linear_map(p, m)),
        "apply_hyper_plane_reflection": _arr(cc.apply_hyper_plane_reflection(p, distance, normal)),
        "apply_point_reflection": _arr(cc.apply_point_reflection(p, c)),
        "apply_conformal_transversion": _arr(cc.apply_conformal_transversion(p, t)),
        "l2": cc.l2(p), "dot": cc.dot(p, t), "fro": cc.fro(m), "fro_vector": cc.fro(p), "det": cc.det(m),
        "det_empty": cc.det(np.zeros((0, 0))), "linf": cc.linf(p), "linf_empty": cc.linf(np.zeros(0)),
        "is_near_zero": [cc.is_near_zero(1e-13), cc.is_near_zero(np.array([1e-13, -2e-13])),
                         cc.is_near_zero(1e-3, 1e-2), cc.is_near_zero(np.array([1e-3, 1.0]), 1e-2),
                         cc.is_near_zero(2e-12)],
        "is_near_equal": [cc.is_near_equal(1.0, 1.0 + 1e-13), cc.is_near_equal(math.inf, math.inf),
                          cc.is_near_equal(p, p + 1e-14), cc.is_near_equal(p, t), cc.is_near_equal(1.0, 1.1, 0.2),
                          cc.is_near_equal(1.0, 1.0 + 1e-11)],
        # dense / vdense / mdense; MATLAB callables get 1-based indices: (i - 1) stands for Python's i
        "dense_n": _arr(cc.dense(3)),
        "dense_copy": _arr(cc.dense([1.0, 2.0])),
        "dense_rc": _arr(cc.dense(2, 3)),
        "dense_rf": _arr(cc.dense(3, lambda i: i * i)),                     # MATLAB @(i) (i - 1)^2
        "dense_rcf": _arr(cc.dense(2, 3, lambda i, j: 10 * i + j)),         # MATLAB @(i, j) 10 (i - 1) + (j - 1)
        "dense_rcv": _arr(cc.dense(2, 2, 7.0)),
        "vdense_n": _arr(cc.vdense(3)),
        "vdense_value": _arr(cc.vdense(3, 2.5)),
        "vdense_f": _arr(cc.vdense(3, lambda i: i + 0.5)),                  # MATLAB @(i) (i - 1) + 0.5
        "vdense_copy": _arr(cc.vdense([1.0, 2.0, 3.0])),
        "mdense_zero": _arr(cc.mdense(2, 3)),
        "mdense_value": _arr(cc.mdense(2, 3, 1.25)),
        "mdense_f": _arr(cc.mdense(2, 3, lambda i, j: 10 * i + j)),         # MATLAB @(i, j) 10 (i - 1) + (j - 1)
        "mdense_order": _arr(cc.mdense(2, 3, lambda *_: next(counter))),   # row by row: [[0 1 2]; [3 4 5]]
        "columns_args": _arr(cc.columns([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])),
        "columns_list": _arr(cc.columns([np.array([1.0, 2.0]), np.array([3.0, 4.0]), np.array([5.0, 6.0])])),
        "columns_matrix": _arr(cc.columns(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))),  # rows become columns
        "columns_none_shape": list(cc.columns().shape),
        "vec_of": _arr(cc.vec_of(1, 2.5, -3)),
        "sub_vector": {"v": [10.0, 20.0, 30.0, 40.0, 50.0], "start_matlab": 1 + 1, "count": 2,
                       "value": _arr(cc.sub_vector([10.0, 20.0, 30.0, 40.0, 50.0], 1, 2))},
        "sub_vector_clip": {"start_matlab": 3 + 1, "count": 10,
                            "value": _arr(cc.sub_vector([10.0, 20.0, 30.0, 40.0, 50.0], 3, 10))},
        "trim_end": [{"k": k, "value": _arr(cc.trim_end([1.0, 2.0, 3.0, 4.0], k))} for k in (0, 1, 3, 4, 5, 6, 9)],
        "quat": _arr(cc.quat(1, 2, 3, 4)),
        "quaternion": _arr(cc.quaternion([0.5, -0.5, 0.25, 1.0])),
        "normalized_vector": _arr(cc.normalized([3.0, 4.0])),
        "normalized_matrix": _arr(cc.normalized(m)),
        "sincos": list(cc.sincos(0.7)),
        "sign": [cc.sign(-2.5), cc.sign(0.0), cc.sign(3.0)],
        "clamp": [cc.clamp(5.0, 0.0, 3.0), cc.clamp(-1.0, 0.0, 3.0), cc.clamp(2.0, 0.0, 3.0)],
        "is_blank": [cc.is_blank(None), cc.is_blank(""), cc.is_blank("  \t"), cc.is_blank("a"), cc.is_blank(0)],
        "rad": [cc.rad(0.3).radians_value, cc.rad(0.3).cos_value, cc.rad(0.3).sin_value],
    }
    return h


def evaluator_helper_data():
    """Deterministic CanonicalCGaAccuracyEvaluator helpers on explicit inputs (n = 3)."""
    from nuga.geometry import CGaBladeKind

    e = CanonicalCGaAccuracyEvaluator(3, trials=1)
    sp = e.space
    eu = sp.euclidean_space_base
    x = np.array([1.0, -2.0, 0.5])
    u = np.array([1.0, 0.0, 0.0])
    v = np.array([0.0, 0.6, 0.8])
    c = np.array([0.3, -0.7, 1.1])
    q = np.array([[1.0, 0.0], [0.0, 0.6], [0.0, 0.8]])
    ma = np.array([[1.0, 0.2], [0.5, -1.0], [0.0, 0.3]])
    mb = np.array([[0.9, 0.1], [0.6, -1.1], [0.1, 0.2]])
    a_sub = eu.subspace(ma, 2.0)
    b_sub = eu.subspace(mb, -1.5)
    att = eu.subspace(np.array([[1.0, 0.0], [0.2, 1.0], [0.0, 0.4]]), 1.3)
    att2 = eu.subspace(np.array([[0.0], [1.0], [0.5]]), 0.7)
    rsq = 2.25
    comps = sp.decode_opns_blade(sp.opns_round(c, att, rsq))
    conformal = np.array([0.4, -0.2, 1.0, 0.3, 2.3])
    t = np.array([0.5, -1.0, 2.0])
    return {
        "x": _arr(x), "u": _arr(u), "v": _arr(v), "c": _arr(c), "q": _arr(q), "ma": _arr(ma), "mb": _arr(mb),
        "att_basis": [[1.0, 0.0], [0.2, 1.0], [0.0, 0.4]], "att_weight": 1.3, "att2_basis": [[0.0], [1.0], [0.5]],
        "att2_weight": 0.7, "rsq": rsq, "conformal": _arr(conformal), "t": _arr(t),
        "rotate_in_plane": _arr(e.rotate_in_plane(x, u, v, 0.9)),
        "to_euclidean": _arr(e.to_euclidean(conformal)),
        "map_point": _arr(e.map_point(sp.translation(t), x)),
        "relative_error": e.relative_error(x, c), "scalar_error": [e.scalar_error(2.5, 2.0), e.scalar_error(0.3, 0.1)],
        "project_onto": _arr(e.project_onto(q, x)), "foot_point": _arr(e.foot_point(q, c)),
        "distance_to_round": e.distance_to_round(q, c, 1.5, x),
        "subspace_error": [e.subspace_error(a_sub, mb / np.linalg.norm(mb, axis=0)), e.subspace_error(att2, q),
                           e.subspace_error(a_sub, np.zeros((3, 0)))],
        "attitude_error": [e.attitude_error(a_sub, b_sub), e.attitude_error(a_sub, a_sub.times(-1.0)),
                           e.attitude_error(a_sub, att2), e.attitude_error(eu.subspace(np.zeros((3, 0)), 2.0),
                                                                           eu.subspace(np.zeros((3, 0)), -3.0))],
        "components_error": [e.components_error(comps, CGaBladeKind.ROUND, att, c, rsq),
                             e.components_error(comps, CGaBladeKind.FLAT, att2, x, 3.0),
                             e.components_error(comps, CGaBladeKind.ROUND, att, None, -1.0)],
        "rotate_attitude_basis_projector": _arr(
            (lambda b: b @ b.T)(e.rotate_attitude(att, u, v, 0.4).basis_matrix)),
        "rotate_attitude_weight": e.rotate_attitude(att, u, v, 0.4).weight,
        "coordinates": _arr(e.coordinates(np.array([4.0, 5.0, 6.0, 7.0]))),
        "unit_basis_vector_1": _arr(e.unit_basis_vector(1)),          # MATLAB unitBasisVector(2)
        "flag": [e.flag(True), e.flag(False)],
    }


def message_data():
    def msg(f, *args, **kwargs):
        try:
            f(*args, **kwargs)
        except AssertionError as ex:
            return str(ex)
        return None

    return {
        "check_default": msg(cc.check, False),
        "check_text": msg(cc.check, 0, "custom text"),
        "check_pass": msg(cc.check, True),
        "check_approx": msg(cc.check_approx, 1.0, 2.0, 0.5, "approx"),
        "check_approx_tol": msg(cc.check_approx, 0.25, 0.5, 1e-3, "approx2"),
        "check_approx_pass": msg(cc.check_approx, 1.0, 1.2, 0.5, "x"),
        "check_equal": msg(cc.check_equal, 3, 4, "equal"),
        "check_equal_text": msg(cc.check_equal, "ab", "cd", "text"),
        "check_equal_pass": msg(cc.check_equal, 4, 4, "x"),
        "check_be_one_of": msg(cc.check_be_one_of, 3, 1, 2, message="one of"),
        "check_be_one_of_single": msg(cc.check_be_one_of, 3, 1, message="single"),
        "check_be_one_of_pass": msg(cc.check_be_one_of, 2, 1, 2, message="x"),
    }


def main():
    data = {"evaluator": evaluator_data(), "helpers": helper_data(), "evaluator_helpers": evaluator_helper_data(),
            "messages": message_data()}
    out = os.path.join(TESTS, "data_validations_gv1.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
    ev = data["evaluator"]
    print(f"wrote {out}: {sum(len(p['rows']) for p in ev['per_n'])} benchmark rows, suite bad = {ev['suite_bad']}")


if __name__ == "__main__":
    main()
