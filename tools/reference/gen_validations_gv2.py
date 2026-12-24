"""Reference data for tests/ValidationsGV2Test.m (WittCGaAccuracyEvaluator, validations/witt_cga_accuracy.py).

Runs the NuGApy Witt CGA accuracy evaluator for small settings (Euclidean dimensions 2..4, seed 42,
TRIALS trials) and stores, per benchmark line, the dimension, note (space name), name, maximum error,
display tolerance and pass flag, plus the failure count of the ``witt-cga-accuracy`` suite runner
(``__main__._oracle``) at the same settings. The random streams of NumPy and MATLAB differ, so the
MATLAB test compares names and order, pass flags and the order of magnitude of the maximum errors.

It also stores reference values of the deterministic evaluator helpers on explicit inputs
(witt_to_canonical_*, witt_basis_subscripts, rotate_in_plane, relative_error, to_euclidean,
project_onto, foot_point, distance_to_round, scalar_error, coordinates, unit_basis_vector,
subspace_error, attitude_error, blade_error, components_error, rotate_attitude, map_point).

Run from the project root:  .venv/bin/python -I NuGA-MATLAB/tools/reference/gen_validations_gv2.py
Output: NuGA-MATLAB/tests/data_validations_gv2.json (non-finite numbers as the strings
"nan" / "inf" / "-inf", ASCII-escaped text).
"""

from __future__ import annotations

import json
import math
import time
import warnings
from pathlib import Path

import numpy as np

from nuga.geometry import CGaBladeKind
from nuga.spaces.euclidean import EuclideanQuadraticSpace
from nuga.validations.cga_common import PolarAngle
from nuga.validations.witt_cga_accuracy import WittCGaAccuracyEvaluator

OUT = Path(__file__).resolve().parents[2] / "tests" / "data_validations_gv2.json"

# Settings shared with tests/ValidationsGV2Test.m (keep both in sync).
SEED = 42
DIMS = [2, 3, 4]
TRIALS = 15


def num(x):
    x = float(x)
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return x


def vec(v):
    return [num(x) for x in np.asarray(v, dtype=float).reshape(-1)]


def mat(m):
    m = np.asarray(m, dtype=float)
    return [[num(x) for x in row] for row in m]


def benchmark_rows():
    rows = []
    bad = 0
    for e in WittCGaAccuracyEvaluator.run_full_benchmarks(trials=TRIALS, seed=SEED, min_dimensions=DIMS[0],
                                                           max_dimensions=DIMS[-1]):
        bad += len(e.failures())
        for r in e.results:
            rows.append({
                "dims": e.euclidean_dimensions,
                "note": r.note,
                "name": r.name,
                "max_error": num(r.max_error),
                "tolerance": num(r.display_tolerance),
                "passed": bool(r.passed),
            })
    return rows, bad


def helper_values():
    ev = WittCGaAccuracyEvaluator(3, 1, SEED)
    sp = ev.space
    euclid = sp.euclidean_space_base
    h = {}

    v5 = np.array([0.3, -1.2, 0.5, 2.0, -0.7])
    h["witt_v"] = vec(v5)
    h["witt_to_canonical_vector"] = vec(ev.witt_to_canonical_vector(v5))
    cols = np.array([[0.3, 1.0], [-1.2, 0.5], [0.5, -0.25], [2.0, 0.0], [-0.7, 3.0]])
    h["witt_cols"] = mat(cols)
    h["witt_to_canonical_columns"] = mat(ev.witt_to_canonical_columns(cols))
    h["subscripts_text"] = ev.witt_basis_subscripts(latex=False)
    h["subscripts_latex"] = ev.witt_basis_subscripts(latex=True)

    x = np.array([1.0, -2.0, 0.5])
    u = np.array([1.0, 0.0, 0.0])
    v = np.array([0.0, 0.6, 0.8])
    h["x"], h["u"], h["v"], h["angle"] = vec(x), vec(u), vec(v), 0.7
    h["rotate_in_plane"] = vec(ev.rotate_in_plane(x, u, v, 0.7))
    h["relative_error_1"] = num(ev.relative_error(np.array([1.0, 2.0, 3.1]), np.array([1.0, 2.0, 3.0])))
    h["relative_error_2"] = num(ev.relative_error(np.array([0.1, 0.2, 0.0]), np.array([0.1, 0.1, 0.1])))
    conformal = np.array([2.0, -3.0, 1.0, 4.0, -2.0])
    h["conformal"] = vec(conformal)
    h["to_euclidean"] = vec(ev.to_euclidean(conformal))

    q = np.column_stack([u, v])
    c = np.array([0.5, -1.0, 2.0])
    p = np.array([2.0, 1.0, -1.0])
    h["q"], h["c"], h["p"] = mat(q), vec(c), vec(p)
    h["project_onto"] = vec(ev.project_onto(q, p))
    h["foot_point"] = vec(ev.foot_point(q, p))
    h["distance_to_round"] = num(ev.distance_to_round(q, c, 1.5, p))
    h["scalar_error_1"] = num(ev.scalar_error(3.5, 3.0))
    h["scalar_error_2"] = num(ev.scalar_error(0.2, 0.1))
    h["coordinates"] = vec(ev.coordinates(np.array([4.0, 5.0, 6.0, 7.0])))
    h["unit_basis_vector_py1"] = vec(ev.unit_basis_vector(1))

    b1 = np.array([[1.0, 0.2], [0.1, 1.0], [0.3, 0.4]])
    b2 = b1 @ np.array([[1.0, 2.0], [0.0, -1.0]])          # same span, opposite orientation
    b3 = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, -0.5]])   # another span
    h["b1"], h["b2"], h["b3"] = mat(b1), mat(b2), mat(b3)
    s1 = euclid.subspace(b1, 2.0)
    s2 = euclid.subspace(b2, -1.5)
    s3 = euclid.subspace(b3, 0.7)
    h["subspace_error_same"] = num(ev.subspace_error(s1, np.linalg.qr(b1)[0]))
    h["subspace_error_other"] = num(ev.subspace_error(s1, q))
    h["subspace_error_dims"] = num(ev.subspace_error(s1, q[:, :1]))
    h["subspace_error_empty"] = num(ev.subspace_error(euclid.scalar(1.0), np.zeros((3, 0))))
    h["attitude_error_same_span"] = num(ev.attitude_error(s1, s2))
    h["attitude_error_other_span"] = num(ev.attitude_error(s1, s3))
    h["attitude_error_scalars"] = num(ev.attitude_error(euclid.scalar(2.5), euclid.scalar(-1.0)))
    h["attitude_error_dims"] = num(ev.attitude_error(s1, euclid.vector(u)))

    mk = sp.minkowski_space_base
    w1 = np.array([[1.0, 0.0], [0.2, 1.0], [0.0, 0.3], [0.5, -0.4], [1.0, 2.0]])
    w2 = w1 @ np.array([[0.5, 1.0], [1.0, 0.0]])            # same span, det -1
    h["w1"], h["w2"] = mat(w1), mat(w2)
    h["blade_error_same_span"] = num(ev.blade_error(mk.subspace(w1, 1.25), mk.subspace(w2, 3.0)))
    h["blade_error_other_span"] = num(ev.blade_error(mk.subspace(w1, 1.25), mk.subspace(w1[:, [1, 0]] + 0.1, 0.5)))

    center = np.array([0.5, -1.0, 2.0])
    r_sq = 2.25
    attitude = euclid.subspace(b1, 1.7)
    comps = sp.decode_opns_blade(sp.opns_round(center, attitude, r_sq))
    h["center"], h["r_sq"] = vec(center), r_sq
    h["components_error_close"] = num(ev.components_error(comps, CGaBladeKind.ROUND, euclid.subspace(b1, 1.3),
                                                          center + np.array([1e-3, 0.0, 0.0]), r_sq + 0.05))
    h["components_error_none"] = num(ev.components_error(comps, CGaBladeKind.FLAT, euclid.subspace(b3, 1.7), None,
                                                         -r_sq))

    rotated = ev.rotate_attitude(attitude, u, v, 0.7)
    h["rotate_attitude_basis"] = mat(rotated.basis_matrix)
    h["rotate_attitude_weight"] = num(rotated.weight)

    t = np.array([0.3, -1.0, 2.0])
    h["t"] = vec(t)
    h["map_point_translation"] = vec(ev.map_point(sp.translation(t), x))
    h["map_point_rotation"] = vec(ev.map_point(sp.euclidean_rotation_from_plane_angle(u, v, PolarAngle(0.7)), x))
    h["map_point_inversion"] = vec(ev.map_point(sp.spherical_inversion(center, r_sq), x))
    h["space_name"] = ev.space_name
    h["display_tolerance"] = ev.display_tolerance
    return h


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    t0 = time.time()
    rows, bad = benchmark_rows()
    data = {
        "seed": SEED,
        "dims": DIMS,
        "trials": TRIALS,
        "rows": rows,
        "suite_failures": bad,
        "helpers": helper_values(),
    }
    OUT.write_text(json.dumps(data, ensure_ascii=True, indent=1))
    print(f"wrote {OUT} ({len(rows)} rows, {bad} failing) in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
