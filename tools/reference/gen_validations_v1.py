"""Reference data for the MATLAB validation tests of the V1 port (tests/ValidationsV1Test.m).

Covers nuga.validations: reference_metric, reference_subspace, grassmann_checks, quadratic_checks,
canonical_spaces, sylvester_spaces, witt_spaces, grassmann_space, euclidean_space. Run from the
library root with the NuGApy venv:
    .venv/bin/python -I NuGA-MATLAB/tools/reference/gen_validations_v1.py

Writes
  tests/data_validations_v1.json  benchmark lists of GrassmannSpaceAccuracyEvaluator and
                                  EuclideanSpaceAccuracyEvaluator (dims 2..5, 20 trials, seed 42):
                                  name, note, max error, display tolerance, pass flag per result;
                                  and the names of the canonical / Witt / Sylvester test spaces.
  tests/data_validations_v1.mat   deterministic reference values: ReferenceMetricContext
                                  factories, the Plucker model (reference_subspace), the
                                  grassmann_space module functions and the check functions.

The evaluators draw from NumPy streams that MATLAB cannot reproduce, so only their structure is
compared. The check functions are compared exactly: they run on fixed spaces with a scripted
random source (ScriptedRandom below, mirrored by tests/V1ScriptedRandom.m) that returns a saved
sequence of doubles; next(k) = floor(u*k), shuffled = stable argsort of fresh draws, real_matrix
fills column by column. Calls that use random.generator (the library's own random methods) are
not compared. Index lists are saved 1-based.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys

import numpy as np
import scipy.io as sio

from nuga.kernels import linalg as la
from nuga.spaces.canonical import CanonicalQuadraticSpace
from nuga.spaces.euclidean import EuclideanQuadraticSpace
from nuga.spaces.grassmann import GrassmannSpace
from nuga.spaces.sylvester import SylvesterQuadraticSpace
from nuga.spaces.witt import WittQuadraticSpace
from nuga.validations import canonical_spaces, grassmann_checks as gc, quadratic_checks as qc
from nuga.validations import reference_subspace as RS
from nuga.validations import sylvester_spaces, witt_spaces
from nuga.validations.euclidean_space import EuclideanSpaceAccuracyEvaluator
from nuga.validations.grassmann_space import (
    GrassmannSpaceAccuracyEvaluator,
    bit_mismatches,
    reference_plane_rotation,
    reference_reflection_product,
    reference_subspace_reflection,
    span_mismatch,
)
from nuga.validations.random import CsRandom
from nuga.validations.reference_metric import ReferenceMetricContext

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TESTS = os.path.join(ROOT, "tests")

SEQ = np.random.default_rng(20261209).random(6000)


class ScriptedRandom(CsRandom):
    """CsRandom over a fixed sequence of doubles (mirrored by tests/V1ScriptedRandom.m)."""

    def __init__(self, offset: int = 0) -> None:
        super().__init__(7)
        self.position = int(offset)

    def next_double(self) -> float:
        x = float(SEQ[self.position % len(SEQ)])
        self.position += 1
        return x

    def next(self, upper=None) -> int:
        if upper is None:
            return int(self.next_double() * (2**31 - 1))
        if upper <= 0:
            return 0
        return int(self.next_double() * upper)

    def next_in(self, lower, upper) -> int:
        if upper <= lower:
            return int(lower)
        return int(lower) + int(self.next_double() * (upper - lower))

    def shuffled(self, items) -> list:
        items = list(items)
        u = np.array([self.next_double() for _ in items])
        return [items[i] for i in np.argsort(u, kind="stable")]

    def real_vector(self, n):
        return np.array([2.0 * self.next_double() - 1.0 for _ in range(n)])

    def real_matrix(self, rows, cols):
        a = np.zeros((rows, cols))
        for j in range(cols):
            for i in range(rows):
                a[i, j] = 2.0 * self.next_double() - 1.0
        return a


def cellstr(items):
    """1 x k MATLAB cell array of strings or arrays."""
    out = np.empty((1, len(items)), dtype=object)
    for i, s in enumerate(items):
        out[0, i] = s
    return out


def plus1(indices):
    return np.array([i + 1 for i in indices], dtype=float).reshape(1, -1)


def fixed_orthogonal(n, seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).standard_normal((n, n)))
    return q * np.sign(np.diag(r))


# =================================================================================================
#  Benchmarks (structure only)
# =================================================================================================
def benchmark_lists():
    out = {}
    for cls in (GrassmannSpaceAccuracyEvaluator, EuclideanSpaceAccuracyEvaluator):
        rows = []
        for n in range(2, 6):
            for r in cls(n, 20, 42).run_full_benchmark():
                m = r.max_error
                rows.append({
                    "dimensions": n,
                    "name": r.name,
                    "note": r.note,
                    "max_error": m if math.isfinite(m) else str(m),
                    "display_tolerance": r.display_tolerance,
                    "passed": bool(r.passed),
                })
        out[cls.__name__] = rows
    return out


def space_names():
    canonical = [name for name, _ in canonical_spaces.get_spaces(2, 7)]
    witt = [name for name, _ in witt_spaces.get_spaces(2, 8)]
    sylvester = {}
    for n in range(2, 6):
        sylvester[f"n{n}"] = [ts.name for ts in sylvester_spaces.get_spaces_for(n)]
    return {"canonical": canonical, "witt": witt, "sylvester": sylvester}


# =================================================================================================
#  Reference metric contexts
# =================================================================================================
def ctx_dict(c: ReferenceMetricContext):
    return {
        "Dimensions": float(c.dimensions),
        "Metric": c.metric,
        "Frame": c.frame,
        "FrameInverse": c.frame_inverse,
        "Signs": c.signs.reshape(-1, 1),
        "PositiveAxes": plus1(c.positive_axes),
        "NegativeAxes": plus1(c.negative_axes),
        "RadicalAxes": plus1(c.radical_axes),
        "MetricNorm": c.metric_norm,
        "MetricScale": c.metric_scale,
        "MetricPseudoInverse": c.metric_pseudo_inverse,
        "RadicalProjector": c.radical_projector,
        "Rank": float(c.rank),
        "IsNonDegenerate": bool(c.is_non_degenerate),
    }


SYLV_Q4 = fixed_orthogonal(4, 11)
SYLV_EV = np.array([0.5, -2.0, 1.5, -0.7])
SYLV_EV_DEG = np.array([1.2, -0.8, 0.0, 2.0])


def reference_metric_data():
    out = {}
    out["diag"] = ctx_dict(ReferenceMetricContext.from_diagonal_signs([1.0, -1.0, 0.0, 1.0, 0.0]))
    for p, q in ((2, 1), (1, 2), (2, 2), (3, 1), (0, 3), (3, 0), (2, 3)):
        out[f"witt_{p}_{q}"] = ctx_dict(ReferenceMetricContext.from_witt(p, q))
    m = sylvester_spaces.symmetric_congruence(SYLV_Q4, SYLV_EV)
    out["eigen"] = ctx_dict(ReferenceMetricContext.from_eigen_frame(m, SYLV_Q4, list(SYLV_EV)))
    out["eigen"]["Q"] = SYLV_Q4
    out["eigen"]["Lambda"] = SYLV_EV.reshape(-1, 1)
    m2 = sylvester_spaces.symmetric_congruence(SYLV_Q4, SYLV_EV_DEG)
    out["eigendeg"] = ctx_dict(ReferenceMetricContext.from_eigen_frame(m2, SYLV_Q4, list(SYLV_EV_DEG)))
    out["eigendeg"]["Q"] = SYLV_Q4
    out["eigendeg"]["Lambda"] = SYLV_EV_DEG.reshape(-1, 1)
    w = ReferenceMetricContext.from_witt(2, 1)
    d = np.arange(9.0).reshape(3, 3) / 7.0
    out["canonical_operator_in"] = d
    out["canonical_operator_out"] = w.from_canonical_operator(d)
    return out


# =================================================================================================
#  Plucker model
# =================================================================================================
def reference_subspace_data():
    rng = np.random.default_rng(5)
    out = {}
    for n, k in ((5, 2), (4, 0), (6, 3), (4, 4), (3, 1)):
        out[f"masks_{n}_{k}"] = np.array(RS.masks(n, k), dtype=float).reshape(1, -1)
    out["mask_to_indices_45"] = plus1(RS.mask_to_indices(45))
    out["reverse_sign"] = np.array([RS.reverse_sign(k) for k in range(8)], dtype=float).reshape(1, -1)
    out["grade_involution_sign"] = np.array([RS.grade_involution_sign(k) for k in range(8)], dtype=float).reshape(1, -1)
    pairs = [(3, 12), (5, 10), (6, 9), (1, 30), (21, 10), (7, 56)]
    out["reorder_pairs"] = np.array(pairs, dtype=float)
    out["reorder_sign"] = np.array([RS.reorder_sign(a, b) for a, b in pairs], dtype=float).reshape(1, -1)
    vectors = [np.array([3.0, -4.0, 12.0]), np.zeros(4), np.array([1e300, 1e300]), np.array([1e-300, -2e-300, 5e-301])]
    out["norm_inputs"] = cellstr([v.reshape(-1, 1) for v in vectors])
    out["norm_values"] = np.array([RS.norm(v) for v in vectors]).reshape(1, -1)
    out["norm_empty"] = RS.norm(np.zeros(0))
    mats = [rng.standard_normal((4, 4)), np.array([[0.0, 2.0, 1.0], [1.0, 0.0, 3.0], [4.0, 1.0, 0.0]]),
            np.array([[1.0, 2.0], [2.0, 4.0]]), np.array([[0.0, 0.0], [0.0, 1.0]]), rng.standard_normal((6, 6))]
    out["det_inputs"] = cellstr(mats)
    out["det_values"] = np.array([RS.determinant(a) for a in mats]).reshape(1, -1)

    n = 5
    bases = [rng.standard_normal((n, k)) for k in range(n + 1)]
    weights = [1.5, -0.7, 2.0, 0.3, -1.1, 0.9]
    out["blade_bases"] = cellstr(bases)
    out["blade_weights"] = np.array(weights).reshape(1, -1)
    blades = [RS.blade(b, w) for b, w in zip(bases, weights)]
    out["blade_coords"] = cellstr([b.coordinates.reshape(-1, 1) for b in blades])
    lc = {}
    for ga in range(n + 1):
        for gb in range(n + 1):
            r = RS.left_contraction(n, blades[ga], blades[gb])
            lc[f"a{ga}_b{gb}"] = {"Grade": float(r.grade), "Coordinates": r.coordinates.reshape(-1, 1)}
    out["left_contraction"] = lc
    e1 = RS.blade(bases[2], 1.0)
    e2 = RS.blade(bases[2] + 1e-3 * rng.standard_normal((n, 2)), 1.0)
    out["error_same_grade"] = RS.error(e1, e2, 0.5)
    out["error_other_grade"] = RS.error(blades[1], blades[2], 0.5)
    out["error_coords_a"] = e1.coordinates.reshape(-1, 1)
    out["error_coords_b"] = e2.coordinates.reshape(-1, 1)
    cond = [mats[0], mats[2], np.zeros((0, 0)), rng.standard_normal((3, 5))]
    out["cond_inputs"] = cellstr(cond)
    out["cond_values"] = np.array([RS.condition_number(a) for a in cond]).reshape(1, -1)
    q = np.linalg.qr(rng.standard_normal((5, 2)))[0]
    out["span_q"] = q
    out["span_projector"] = RS.span_projector(q)
    out["span_projector_empty"] = RS.span_projector(np.zeros((4, 0)))
    out["pseudoscalar_coords"] = RS.pseudoscalar(4).coordinates.reshape(-1, 1)
    return out


# =================================================================================================
#  grassmann_space module functions
# =================================================================================================
def grassmann_space_data():
    rng = np.random.default_rng(9)
    out = {}
    a, b = np.linalg.qr(rng.standard_normal((5, 2)))[0].T
    out["plane_a"] = a.reshape(-1, 1)
    out["plane_b"] = b.reshape(-1, 1)
    out["plane_rotation"] = reference_plane_rotation(a, b, 0.83)
    q3 = np.linalg.qr(rng.standard_normal((5, 3)))[0]
    out["subspace_q"] = q3
    out["subspace_reflection"] = reference_subspace_reflection(q3, 5)
    out["subspace_reflection_empty"] = reference_subspace_reflection(np.zeros((5, 0)), 5)
    x = rng.standard_normal((5, 3))
    y = x @ rng.standard_normal((3, 3)) + 1e-4 * rng.standard_normal((5, 3))
    out["mismatch_x"] = x
    out["mismatch_y"] = y
    out["span_mismatch"] = span_mismatch(x, y)
    out["span_mismatch_dims"] = span_mismatch(x, y[:, :2])
    out["span_mismatch_empty"] = span_mismatch(np.zeros((5, 0)), np.zeros((5, 0)))
    m1 = rng.standard_normal((3, 4))
    m2 = m1.copy()
    m2[0, 1] += 1e-16
    m2[2, 3] = np.nan
    out["bits_a"] = m1
    out["bits_b"] = m2
    out["bit_mismatches"] = bit_mismatches(m1, m2)
    out["bit_mismatches_shape"] = bit_mismatches(m1, m1[:, :3])
    normals = rng.standard_normal((5, 3))
    out["normals"] = normals
    out["reflection_product"] = reference_reflection_product(normals, 1.7)
    return out


# =================================================================================================
#  Check functions on fixed spaces with the scripted random source
# =================================================================================================
def witt_apply(p, q):
    r = min(p, q)
    tail = 1.0 if p >= q else -1.0

    def f(x):
        x = np.asarray(x, dtype=np.float64)
        y = x.copy()
        for c in range(r):
            y[2 * c], y[2 * c + 1] = x[2 * c + 1], x[2 * c]
        y[2 * r:] = tail * x[2 * r:]
        return y

    return f


def space_cases():
    cases = {}
    cases["grassmann4"] = (GrassmannSpace.grassmann(4), ReferenceMetricContext.from_diagonal_signs([1.0] * 4), gc, lambda x: np.array(x))
    cases["euclid4"] = (EuclideanQuadraticSpace.euclidean(4), ReferenceMetricContext.from_diagonal_signs([1.0] * 4), qc, lambda x: np.array(x))
    for name, sp in (("mink4", CanonicalQuadraticSpace.minkowski(4)), ("gal3", CanonicalQuadraticSpace.galilean(3)),
                     ("degind5", CanonicalQuadraticSpace.canonical([1.0, -1.0, 0.0, 1.0, -1.0])),
                     ("anti3", CanonicalQuadraticSpace.anti_euclidean(3))):
        eta = np.array(sp.metric_matrix_diagonal, dtype=float)
        cases[name] = (sp, ReferenceMetricContext.from_diagonal_signs(list(eta)), qc, (lambda e: (lambda x: e * np.asarray(x)))(eta))
    for p, q in ((2, 2), (3, 1), (1, 2)):
        sp = WittQuadraticSpace.witt(p, q)
        cases[f"witt{p}{q}"] = (sp, ReferenceMetricContext.from_witt(p, q), qc, witt_apply(p, q))
    for name, ev in (("sylv4", SYLV_EV), ("sylvdeg4", SYLV_EV_DEG)):
        m = sylvester_spaces.symmetric_congruence(SYLV_Q4, ev)
        sp = SylvesterQuadraticSpace.sylvester(m)
        cases[name] = (sp, ReferenceMetricContext.from_eigen_frame(m, SYLV_Q4, list(ev)), qc, None)
    return cases


def run_check(fn):
    """(value(s), position) or ('error', id)."""
    try:
        return fn(), None
    except Exception as ex:  # noqa: BLE001
        return None, type(ex).__name__


def checks_data():
    out = {}
    for name, (space, ref, chk, apply) in space_cases().items():
        d = {"Module": "grassmann" if chk is gc else "quadratic", "N": float(ref.dimensions)}
        n = ref.dimensions

        def record(key, fn, offset):
            rnd = ScriptedRandom(offset)
            value, err = run_check(lambda: fn(rnd))
            if err is not None:
                d[key] = {"Error": err, "Position": float(rnd.position)}
                return
            if isinstance(value, tuple):
                d[key] = {"Value": np.array([float(v) for v in value]).reshape(1, -1), "Position": float(rnd.position)}
            else:
                d[key] = {"Value": float(value), "Position": float(rnd.position)}

        record("expImage", lambda r: chk.exp_image_decision_errors(space, ref, r), 0)
        for c in range(5):
            record(f"factorization{c}", lambda r, c=c: chk.isometry_factorization_error(space, ref, r, c), 100 + 37 * c)
        d["factorizationContract"] = float(chk.factorization_contract_errors(space, ref))
        record("inputValidation", lambda r: chk.input_validation_errors(space, ref, r), 400)
        record("planeBranches", lambda r: chk.plane_exponential_branches_error(space, ref, r), 700)
        for g in range(n + 1):
            record(f"bladeTerms{g}", lambda r, g=g: chk.blade_terms_error(space, r, g), 900 + 13 * g)
        if apply is not None:
            record("kernelDeterminism", lambda r: chk.kernel_determinism_mismatches(space, apply, r), 1100)
        if chk is qc:
            record("generatorConversion", lambda r: chk.generator_conversion_error(space, ref, r), 1300)
            record("storagePaths", lambda r: chk.storage_path_consistency(space, r), 1500)
            record("optimalFrameMaps", lambda r: chk.optimal_frame_maps_error(space, ref, r), 1700)
        else:
            record("optimalFrameMaps", lambda r: chk.optimal_frame_maps_error(
                space, ref, r, la.optimal_euclidean_frame_rotation, la.optimal_euclidean_frame_isometry), 1700)

        # plane cases
        rnd = ScriptedRandom(1900)
        cases = gc.build_plane_cases(ref, rnd)
        d["planeCases"] = {
            "Names": cellstr([c.name for c in cases]),
            "U": np.array([c.u for c in cases]).T if cases else np.zeros((n, 0)),
            "V": np.array([c.v for c in cases]).T if cases else np.zeros((n, 0)),
            "Parameter": np.array([c.parameter for c in cases]).reshape(1, -1),
            "AngleWeighted": np.array([c.angle_weighted for c in cases], dtype=bool).reshape(1, -1),
            "Position": float(rnd.position),
        }

        # reference-based random helpers
        helpers = {}
        rnd = ScriptedRandom(2100)
        c, l = gc.random_generator(ref, rnd, 0.7)
        helpers["generatorC"] = c
        helpers["generatorL"] = l
        r = gc.reference_exp(l)
        helpers["expL"] = r
        helpers["isometryErrorExpL"] = gc.isometry_error(ref, r)
        helpers["isometryErrorDense"] = gc.isometry_error(ref, np.arange(float(n * n)).reshape(n, n) / 10.0)
        if ref.rank > 0:
            w = gc.random_non_null_normal(ref, rnd, 0.25)
            helpers["nonNullNormal"] = w.reshape(-1, 1)
            helpers["reflection"] = gc.reference_reflection(ref, w)
            helpers["reflectionProduct"] = gc.random_reflection_product(ref, rnd, 3, 0.25)
        if ref.positive_count > 0:
            helpers["positiveNormal"] = gc.random_signed_normal(ref, rnd, 1, 0.25).reshape(-1, 1)
        if ref.negative_count > 0:
            helpers["negativeNormal"] = gc.random_signed_normal(ref, rnd, -1, 0.25).reshape(-1, 1)
        helpers["signedPermutation"] = gc.signed_permutation_isometry(ref, rnd)
        if ref.positive_count > 0 and ref.negative_count > 0:
            helpers["flip"] = gc.positive_negative_flip_isometry(ref, rnd)
        if ref.positive_count >= 2 and ref.negative_count >= 2:
            helpers["negatedBoost"] = gc.negated_boost_isometry(ref, rnd, 0.7)
        if ref.radical_count > 0:
            helpers["radicalScaling"] = gc.radical_scaling_isometry(ref)
        helpers["Position"] = float(rnd.position)
        d["helpers"] = helpers
        out[name] = d
    return out


def plain_random_data():
    out = {}
    rnd = ScriptedRandom(3000)
    out["skew"] = gc.random_skew(rnd, 4, 2.0)
    out["dense"] = gc.random_dense(rnd, 3, 4)
    out["vector"] = gc.random_vector(rnd, 5).reshape(-1, 1)
    out["orthonormalColumns"] = gc.random_orthonormal_columns(rnd, 5, 3)
    out["wideRange"] = gc.random_wide_range_array(rnd, 6).reshape(-1, 1)
    out["defectiveMap"] = gc.defective_map(rnd, 4)
    out["orthogonalMatrix"] = rnd.orthogonal_matrix(4, 3)
    out["Position"] = float(rnd.position)
    a = np.random.default_rng(3).standard_normal(13)
    b = np.random.default_rng(4).standard_normal(13)
    out["laneA"] = a.reshape(-1, 1)
    out["laneB"] = b.reshape(-1, 1)
    out["laneDot"] = gc.lane_dot(a, b)
    out["laneDot3"] = gc.lane_dot(a[:3], b[:3])
    x = np.array([[0.1, -0.7, 0.3], [0.9, 0.2, -0.4], [-0.5, 0.6, 0.05]])
    out["expIn"] = x
    out["expOut"] = gc.reference_exp(x)
    out["expInLarge"] = 7.5 * x
    out["expOutLarge"] = gc.reference_exp(7.5 * x)
    # eigenspace errors on fixed maps (invariants of non-unique bases)
    space = GrassmannSpace.grassmann(4)
    a4 = np.random.default_rng(21).standard_normal((4, 4))
    dm = gc.defective_map(ScriptedRandom(3500), 4)
    out["eigA"] = a4
    out["eigDefective"] = dm
    out["stdErrA"] = gc.standard_eigenspace_error(a4, space.get_standard_eigenspaces(a4))
    out["genErrA"] = gc.generalized_eigenspace_error(a4, space.get_generalized_eigenspaces(a4))
    res_std = space.get_standard_eigenspaces(dm)
    res_gen = space.get_generalized_eigenspaces(dm)
    out["stdErrDefective"] = gc.standard_eigenspace_error(dm, res_std)
    out["genErrDefective"] = gc.generalized_eigenspace_error(dm, res_gen)
    out["stdDimAt05"] = float(gc.eigenspace_dimension_at(res_std, 0.5))
    out["genDimAt05"] = float(gc.eigenspace_dimension_at(res_gen, 0.5))
    return out


def sylvester_data():
    out = {}
    q = SYLV_Q4
    ev = SYLV_EV_DEG
    out["Q"] = q
    out["ev"] = ev.reshape(-1, 1)
    out["congruence"] = sylvester_spaces.symmetric_congruence(q, ev)
    m = out["congruence"]
    ts = sylvester_spaces.SylvesterTestSpace("custom", SylvesterQuadraticSpace.sylvester(m), q, list(ev), True, m)
    out["ReferenceMetricInverse"] = ts.reference_metric_inverse
    out["PositiveIndices"] = plus1(ts.positive_indices)
    out["NegativeIndices"] = plus1(ts.negative_indices)
    out["NullIndices"] = plus1(ts.null_indices)
    out["MetricNorm"] = ts.metric_norm
    out["MinNonZero"] = ts.min_non_zero_eigenvalue_magnitude
    out["BaseMapConditionSquared"] = ts.base_map_condition_squared
    out["MetricConditionNumber"] = ts.metric_condition_number
    out["PseudoOrthonormalFrame"] = ts.pseudo_orthonormal_frame()
    out["MetricSquareRootFactor"] = ts.metric_square_root_factor()
    out["LightLike"] = ts.light_like_vector(2.0).reshape(-1, 1)
    out["Text"] = str(ts)
    ref = sylvester_spaces.SylvesterEvaluatorBase(ts, 5, 42).reference
    out["RefFrame"] = ref.frame
    # private helpers with the scripted random source
    rnd = ScriptedRandom(4000)
    out["randomSigns"] = np.array(sylvester_spaces._random_signs(rnd, 5)).reshape(-1, 1)
    out["randomScaling"] = np.array(sylvester_spaces._random_scaling(rnd, 4, 0.25, 4.0)).reshape(-1, 1)
    out["logSpaced"] = np.array(sylvester_spaces._log_spaced_scaling(rnd, 5, 1e3)).reshape(-1, 1)
    out["helperPosition"] = float(rnd.position)
    out["cyclic"] = sylvester_spaces._cyclic_permutation_frame(4)
    for n in (4, 5):
        w = sylvester_spaces._witt_null_pairs(n)
        out[f"wittNull{n}"] = {"Name": w.name, "Metric": w.reference_metric, "Frame": w.frame, "Ev": np.array(w.eigenvalues).reshape(-1, 1)}
        c = sylvester_spaces._conformal_null_basis(n)
        out[f"conformal{n}"] = {"Name": c.name, "Metric": c.reference_metric, "Frame": c.frame, "Ev": np.array(c.eigenvalues).reshape(-1, 1)}
    base = CanonicalQuadraticSpace.from_signature(2, 1, 1)
    scaling = [0.5, 2.0, 3.0, 7.0]
    fb = sylvester_spaces._from_base("fb", base, scaling, q)
    out["fromBaseEv"] = np.array(fb.eigenvalues).reshape(-1, 1)
    out["fromBaseMetric"] = fb.space.metric_matrix
    out["fromBaseRefMetric"] = fb.reference_metric
    # Witt spaces of the family list are deterministic: metrics and reference frames
    witt = {}
    for k, (name, sp) in enumerate(witt_spaces.get_spaces(2, 7)):
        ref = witt_spaces.WittEvaluatorBase(sp, name, 5, 42).reference
        witt[f"s{k + 1}"] = {"Name": name, "Metric": sp.metric_matrix, "Frame": ref.frame, "Signs": ref.signs.reshape(-1, 1)}
    out["wittSpaces"] = witt
    return out


def main():
    data = {
        "seq": SEQ.reshape(-1, 1),
        "refmetric": reference_metric_data(),
        "refsub": reference_subspace_data(),
        "gspace": grassmann_space_data(),
        "checks": checks_data(),
        "plain": plain_random_data(),
        "sylv": sylvester_data(),
    }
    sio.savemat(os.path.join(TESTS, "data_validations_v1.mat"), data, oned_as="column", long_field_names=True)
    js = {"benchmarks": benchmark_lists(), "spaces": space_names()}
    with open(os.path.join(TESTS, "data_validations_v1.json"), "w") as f:
        json.dump(js, f, indent=1)
    print("written", file=sys.stderr)


if __name__ == "__main__":
    main()
