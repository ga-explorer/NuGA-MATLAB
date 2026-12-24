"""Reference data for tests/ValidationsV2Test.m: the generic quadratic reference suites
(validations/quadratic_subspace_suite.py, quadratic_bivector_suite.py, quadratic_similitude_suite.py).

Run from the project root with the NuGApy venv:
    .venv/bin/python -I NuGA-MATLAB/tools/reference/gen_validations_v2.py NuGA-MATLAB/tests/data_validations_v2.mat

The random streams of NumPy and MATLAB differ, so the suites' error values are not comparable bit for
bit; the test compares the benchmark names (same order), the pass flags and the order of magnitude of
the maximum errors. Three groups are saved:

* ``suites``: every suite run on its own, as a family evaluator runs it (evaluator seeded 42 + n,
  ``print_results`` of an :class:`EvaluatorBase`), on Euclidean, Canonical (Minkowski, anti-Euclidean,
  degenerate, null), Witt and Sylvester spaces of dimension 2..5. Each case stores the space and
  reference-metric recipe, then the benchmark names, maximum errors, display tolerances and pass flags.
* ``families``: the family evaluators that call the suites (``euclidean_subspace``, ``canonical_bivector``,
  ``witt_similitude``, ...), with a flag marking the benchmarks printed by the suite.
* ``helpers``: the deterministic module helpers and suite methods on explicit inputs.

To keep the MATLAB test short, its default run covers the ``suites`` cases whose space no family case
uses; the others run when NUGA_VALIDATIONS_V2_EXTENDED is set (see ValidationsV2Test.m).
"""
import math
import sys

import numpy as np
import scipy.io as sio

from nuga.spaces.canonical import CanonicalQuadraticSpace as C
from nuga.spaces.euclidean import EuclideanQuadraticSpace as E
from nuga.spaces.sylvester import SylvesterQuadraticSpace as S
from nuga.spaces.witt import WittQuadraticSpace as W
from nuga.tolerances import NumericalLinearAlgebraTolerances
from nuga.validations import quadratic_bivector_suite as QB
from nuga.validations import quadratic_checks as chk
from nuga.validations import quadratic_similitude_suite as QS
from nuga.validations import quadratic_subspace_suite as QU
from nuga.validations import reference_subspace as RS
from nuga.validations.base import EvaluatorBase
from nuga.validations.canonical_bivector import CanonicalBivectorAccuracyEvaluator
from nuga.validations.canonical_similitude import CanonicalSimilitudeAccuracyEvaluator
from nuga.validations.canonical_subspace import CanonicalSubspaceAccuracyEvaluator
from nuga.validations.euclidean_bivector import EuclideanBivectorAccuracyEvaluator
from nuga.validations.euclidean_similitude import EuclideanSimilitudeAccuracyEvaluator
from nuga.validations.euclidean_subspace import EuclideanSubspaceAccuracyEvaluator
from nuga.validations.random import CsRandom
from nuga.validations.reference_metric import ReferenceMetricContext as R
from nuga.validations.sylvester_bivector import SylvesterBivectorAccuracyEvaluator
from nuga.validations.sylvester_similitude import SylvesterSimilitudeAccuracyEvaluator
from nuga.validations.sylvester_spaces import SylvesterTestSpace, symmetric_congruence
from nuga.validations.sylvester_subspace import SylvesterSubspaceAccuracyEvaluator
from nuga.validations.witt_bivector import WittBivectorAccuracyEvaluator
from nuga.validations.witt_similitude import WittSimilitudeAccuracyEvaluator
from nuga.validations.witt_subspace import WittSubspaceAccuracyEvaluator

TRIALS = 20
SEED = 42
rng = np.random.default_rng(20261209)


# =================================================================================================
#  Space and reference recipes (rebuilt verbatim in MATLAB)
# =================================================================================================


def orthogonal(n):
    q, r = np.linalg.qr(rng.uniform(-1.0, 1.0, (n, n)))
    return q * np.sign(np.diag(r))[None, :]


def sylvester_recipe(base_diag, scaling, frame):
    """``_from_base`` of sylvester_spaces.py: S.sylvester(C.canonical(eta), s, Q, tol(n))."""
    n = len(base_diag)
    s = [1.0 if base_diag[i] == 0.0 else scaling[i] for i in range(n)]
    ev = [e * x for e, x in zip(base_diag, s)]
    return {"kind": "sylvester", "diag": np.array(base_diag, dtype=float), "scaling": np.array(s, dtype=float),
            "frame": np.array(frame, dtype=float), "eigenvalues": np.array(ev, dtype=float),
            "metric": symmetric_congruence(frame, ev)}


def build_space(spec):
    k = spec["kind"]
    if k == "euclidean":
        return E.euclidean(int(spec["n"]))
    if k == "canonical":
        return C.canonical(list(spec["diag"]))
    if k == "witt":
        return W.witt(int(spec["p"]), int(spec["q"]))
    if k == "sylvester":
        n = len(spec["diag"])
        return S.sylvester(C.canonical(list(spec["diag"])), spec["scaling"], spec["frame"],
                           NumericalLinearAlgebraTolerances.from_dimensions(n))
    raise ValueError(k)


def build_reference(spec):
    k = spec["kind"]
    if k == "euclidean":
        return R.from_diagonal_signs([1.0] * int(spec["n"]))
    if k == "canonical":
        return R.from_diagonal_signs(list(spec["diag"]))
    if k == "witt":
        return R.from_witt(int(spec["p"]), int(spec["q"]))
    if k == "sylvester":
        return R.from_eigen_frame(spec["metric"], spec["frame"], list(spec["eigenvalues"]))
    raise ValueError(k)


def euc(n):
    return {"kind": "euclidean", "n": n}


def can(diag):
    return {"kind": "canonical", "diag": np.array(diag, dtype=float)}


def witt(p, q):
    return {"kind": "witt", "p": p, "q": q}


SYL3 = sylvester_recipe([1.0, 1.0, -1.0], [0.6, 1.7, 2.3], orthogonal(3))

SUITE_CASES = [
    # (case, suite, recipe)
    ("sub_euc2", "subspace", euc(2)),
    ("sub_euc4", "subspace", euc(4)),
    ("sub_mink3", "subspace", can([1.0, 1.0, -1.0])),
    ("sub_neg2", "subspace", can([-1.0, -1.0])),
    ("sub_deg3", "subspace", can([0.0, 1.0, 1.0])),
    ("sub_witt21", "subspace", witt(2, 1)),
    ("sub_witt22", "subspace", witt(2, 2)),
    ("sub_syl3", "subspace", SYL3),
    ("biv_euc3", "bivector", euc(3)),
    ("biv_mink4", "bivector", can([1.0, 1.0, 1.0, -1.0])),
    ("biv_deg3", "bivector", can([0.0, 1.0, 1.0])),
    ("biv_mink5", "bivector", can([1.0, 1.0, 1.0, 1.0, -1.0])),
    ("biv_witt22", "bivector", witt(2, 2)),
    ("biv_syl3", "bivector", SYL3),
    ("sim_euc3", "similitude", euc(3)),
    ("sim_mink4", "similitude", can([1.0, 1.0, 1.0, -1.0])),
    ("sim_neg2", "similitude", can([-1.0, -1.0])),
    ("sim_deg3", "similitude", can([0.0, 1.0, 1.0])),
    ("sim_null2", "similitude", can([0.0, 0.0])),
    ("sim_witt21", "similitude", witt(2, 1)),
    ("sim_syl3", "similitude", SYL3),
]

SUITE_TYPES = {"subspace": QU.QuadraticSubspaceSuite, "bivector": QB.QuadraticBivectorSuite,
               "similitude": QS.QuadraticSimilitudeSuite}


def results_record(results, from_suite=None):
    rec = {
        "names": np.array([r.name for r in results], dtype=object),
        "maxErrors": np.array([r.max_error for r in results], dtype=float),
        "tolerances": np.array([r.display_tolerance for r in results], dtype=float),
        "passed": np.array([1.0 if r.passed else 0.0 for r in results], dtype=float),
        "counts": np.array([float(len(r.statistics)) for r in results], dtype=float),
    }
    if from_suite is not None:
        rec["fromSuite"] = np.array([1.0 if f else 0.0 for f in from_suite], dtype=float)
    return rec


def run_suite_case(name, kind, recipe):
    space = build_space(recipe)
    reference = build_reference(recipe)
    ev = EvaluatorBase(space.dimensions, TRIALS, SEED)
    suite = SUITE_TYPES[kind](space, reference, ev._random, ev.trials, ev.print_results)
    suite.run_all()
    rec = results_record(ev.results)
    rec.update({"suite": kind, "trials": float(TRIALS), "seed": float(SEED), "recipe": recipe})
    return rec


# =================================================================================================
#  Family evaluators
# =================================================================================================


def permuted_minkowski_3():
    """The deterministic Sylvester test space 'Permuted Minkowski (diag(-1,+1,…,+1))' of n = 3."""
    n = 3
    frame = np.zeros((n, n))
    for k in range(n):
        frame[(k + 1) % n, k] = 1.0
    recipe = sylvester_recipe(list(C.minkowski(n).get_metric_matrix_diagonal()), [1.0] * n, frame)
    recipe["name"] = "Permuted Minkowski (diag(-1,+1,…,+1))"
    return recipe


PERM3 = permuted_minkowski_3()


def sylvester_test_space(recipe):
    return SylvesterTestSpace(recipe["name"], build_space(recipe), recipe["frame"], list(recipe["eigenvalues"]), False)


FAMILY_CASES = [
    # (case, evaluator class name, kind, recipe, space name or None)
    ("euclidean_subspace", "EuclideanSubspaceAccuracyEvaluator", "subspace", euc(3), None),
    ("canonical_subspace", "CanonicalSubspaceAccuracyEvaluator", "subspace", can([1.0, 1.0, -1.0]), "Minkowski"),
    ("witt_subspace", "WittSubspaceAccuracyEvaluator", "subspace", witt(1, 2), "Lorentzian Witt(1,2)"),
    ("sylvester_subspace", "SylvesterSubspaceAccuracyEvaluator", "subspace", PERM3, None),
    ("euclidean_bivector", "EuclideanBivectorAccuracyEvaluator", "bivector", euc(3), None),
    ("canonical_bivector", "CanonicalBivectorAccuracyEvaluator", "bivector", can([1.0, 1.0, 1.0, -1.0]), "Minkowski"),
    ("witt_bivector", "WittBivectorAccuracyEvaluator", "bivector", witt(2, 2), "Split Witt(2,2)"),
    ("sylvester_bivector", "SylvesterBivectorAccuracyEvaluator", "bivector", PERM3, None),
    ("euclidean_similitude", "EuclideanSimilitudeAccuracyEvaluator", "similitude", euc(3), None),
    ("canonical_similitude", "CanonicalSimilitudeAccuracyEvaluator", "similitude", can([0.0, 1.0, 1.0]), "PGA-like (radical first)"),
    ("witt_similitude", "WittSimilitudeAccuracyEvaluator", "similitude", witt(1, 2), "Minkowski"),
    ("sylvester_similitude", "SylvesterSimilitudeAccuracyEvaluator", "similitude", PERM3, None),
]

EVALUATORS = {
    "EuclideanSubspaceAccuracyEvaluator": EuclideanSubspaceAccuracyEvaluator,
    "CanonicalSubspaceAccuracyEvaluator": CanonicalSubspaceAccuracyEvaluator,
    "WittSubspaceAccuracyEvaluator": WittSubspaceAccuracyEvaluator,
    "SylvesterSubspaceAccuracyEvaluator": SylvesterSubspaceAccuracyEvaluator,
    "EuclideanBivectorAccuracyEvaluator": EuclideanBivectorAccuracyEvaluator,
    "CanonicalBivectorAccuracyEvaluator": CanonicalBivectorAccuracyEvaluator,
    "WittBivectorAccuracyEvaluator": WittBivectorAccuracyEvaluator,
    "SylvesterBivectorAccuracyEvaluator": SylvesterBivectorAccuracyEvaluator,
    "EuclideanSimilitudeAccuracyEvaluator": EuclideanSimilitudeAccuracyEvaluator,
    "CanonicalSimilitudeAccuracyEvaluator": CanonicalSimilitudeAccuracyEvaluator,
    "WittSimilitudeAccuracyEvaluator": WittSimilitudeAccuracyEvaluator,
    "SylvesterSimilitudeAccuracyEvaluator": SylvesterSimilitudeAccuracyEvaluator,
}


def run_family_case(name, cls_name, kind, recipe, space_name):
    cls = EVALUATORS[cls_name]
    if recipe["kind"] == "euclidean":
        ev = cls(int(recipe["n"]), TRIALS, SEED)
    elif recipe["kind"] == "sylvester":
        ev = cls(sylvester_test_space(recipe), TRIALS, SEED)
    else:
        ev = cls(build_space(recipe), space_name, TRIALS, SEED)
    tagged = set()
    original = ev.suite._print

    def tagging_print(test_name, stats):
        result = original(test_name, stats)
        tagged.add(id(result))
        return result

    ev.suite._print = tagging_print
    results = ev.run_full_benchmark()
    rec = results_record(results, [id(r) in tagged for r in results])
    rec.update({"evaluator": cls_name, "suite": kind, "trials": float(TRIALS), "seed": float(SEED),
                "recipe": recipe, "spaceName": space_name or ""})
    return rec


# =================================================================================================
#  Deterministic helpers on explicit inputs
# =================================================================================================


def blade_record(b):
    """A ReferenceBlade as (grade, coordinates)."""
    return {"grade": float(b.grade), "coordinates": np.array(b.coordinates, dtype=float)}


def stub_suite(cls, space, reference, trials=TRIALS):
    ev = EvaluatorBase(space.dimensions, trials, SEED)
    return cls(space, reference, ev._random, trials, ev.print_results)


def frame_bivector(suite, space, reference, planes, frame, frame_inverse):
    d = np.zeros((space.dimensions, space.dimensions))
    fps = []
    for a, b, w in planes:
        fps.append(QB.FramePlane(a, b, w, float(reference.signs[a] * reference.signs[b])))
        d[a, b] = w
        d[b, a] = -w
    c = frame @ d @ frame.T
    return QB.FrameBivector(space.bivector_from_coefficients_matrix(c), c, frame, frame_inverse, fps)


def helpers():
    h = {}
    # ---------------------------------------------------------------- module constants
    h["FAILURE_SCORE"] = QU.FAILURE_SCORE
    h["MAX_REFERENCE_CONDITIONING"] = QU.MAX_REFERENCE_CONDITIONING
    h["CONSTRUCTED_ANGLES"] = np.array(QU.CONSTRUCTED_ANGLES)
    h["ANGLE_FLOOR"] = QU.ANGLE_FLOOR
    h["MACHINE_EPSILON"] = QS.MACHINE_EPSILON

    # ---------------------------------------------------------------- subspace-suite statics
    a34 = rng.uniform(-1.0, 1.0, (3, 4))
    v3 = rng.uniform(-1.0, 1.0, 3)
    b32 = rng.uniform(-1.0, 1.0, (3, 2))
    h["a34"], h["v3"], h["b32"] = a34, v3, b32
    h["decision"] = np.array([QU.decision(True, True), QU.decision(True, False), QU.decision(0, False)])
    h["angleError"] = np.array([QU.angle_error(1.1e-9, 1e-9), QU.angle_error(0.5, 0.0), QU.angle_error(-0.3, 0.2)])
    h["relative"] = np.array([QU.relative(1.5, 1.0, 0.1), QU.relative(0.0, 0.0, 0.0), QU.relative(1e-300, 0.0, 0.0),
                              QU.relative(2.0, 1.0, 4.0)])
    h["froA"], h["froV"], h["l2A"] = QU.fro(a34), QU.fro(v3), QU.l2(a34)
    h["concat"] = QU.concat(3, b32, np.zeros((3, 0)), v3)
    h["column"] = QU.column(v3)
    h["columns"] = QU.columns(a34, 1, 2)      # MATLAB columns(a34, 2, 2)
    h["detValue"] = np.array([QU.det_value((1, math.log(2.0))), QU.det_value((0, -math.inf)),
                              QU.det_value((-1, 0.5))])

    e3 = E.euclidean(3)
    q2 = np.linalg.qr(b32)[0]
    blade_a = e3.subspace(q2, -1.75, assume_orthonormal=True)
    blade_b = e3.subspace(q2[:, ::-1], 0.5, assume_orthonormal=True)
    h["q2"] = q2
    proj = RS.span_projector(q2)
    h["spanError"] = np.array([QU.span_error(blade_a, 2, proj), QU.span_error(blade_a.with_weight(1.0), 2, proj),
                               QU.span_error(blade_a, 1, proj), QU.span_error(blade_b.with_weight(1.0), 2, RS.span_projector(q2[:, :1]))])
    h["zeroBladeError"] = np.array([QU.zero_blade_error(e3.scalar(0.0)), QU.zero_blade_error(blade_a),
                                    QU.zero_blade_error(blade_a.with_weight(0.0))])
    h["sameBlade"] = np.array([QU.same_blade(blade_a, blade_a.clone()), QU.same_blade(blade_a, blade_b),
                               QU.same_blade(blade_a, blade_a.with_weight(2.0))])

    # ---------------------------------------------------------------- subspace-suite instance helpers
    for case, recipe in (("mink3", can([1.0, 1.0, -1.0])), ("witt21", witt(2, 1)), ("deg3", can([0.0, 1.0, 1.0])),
                         ("euc3", euc(3))):
        space, reference = build_space(recipe), build_reference(recipe)
        s = stub_suite(QU.QuadraticSubspaceSuite, space, reference)
        n = space.dimensions
        r = {"recipe": recipe}
        r["N"], r["M"], r["metricNorm"] = float(s.N), s.M, s.metric_norm
        r["trials"], r["heavyTrials"] = float(s.trials), float(s.heavy_trials)
        r["heavyTrials500"] = float(stub_suite(QU.QuadraticSubspaceSuite, space, reference, 500).heavy_trials)
        r["trials0"] = float(stub_suite(QU.QuadraticSubspaceSuite, space, reference, 0).trials)
        q = rng.uniform(-1.0, 1.0, (n, 2))
        r["q"] = q
        r["referenceGram"] = s.reference_gram(q)
        r["referenceGramDeterminant"] = s.reference_gram_determinant(q)
        r["referenceGramDeterminant0"] = s.reference_gram_determinant(np.zeros((n, 0)))
        r["gramScale2"] = s.gram_scale(2)
        p, cond = s.reference_projector(q)
        r["referenceProjector"] = np.zeros((0, 0)) if p is None else p
        r["referenceProjectorIsNone"] = 1.0 if p is None else 0.0
        r["referenceProjectorCond"] = cond
        p0, cond0 = s.reference_projector(np.zeros((n, 0)))
        r["referenceProjector0"], r["referenceProjectorCond0"] = p0, cond0
        # a nearly null / radical column: the projector is None when the Gram matrix is singular
        nv = s.null_vector_or_default()
        r["nullVector"] = np.zeros(0) if nv is None else nv
        if nv is not None:
            pn, condn = s.reference_projector(nv.reshape(-1, 1))
            r["nullProjectorIsNone"] = 1.0 if pn is None else 0.0
            r["nullProjectorCond"] = condn
        r["frameColumns"] = s.frame_columns([n - 1, 0])        # MATLAB frameColumns([n, 1])
        ua = np.linalg.qr(rng.uniform(-1.0, 1.0, (n, 2)))[0]
        ub = np.linalg.qr(rng.uniform(-1.0, 1.0, (n, 1)))[0]
        a = space.subspace(ua, 1.25, assume_orthonormal=True)
        b = space.subspace(ub, -0.8, assume_orthonormal=True)
        sc = space.scalar(-2.5)
        r["ua"], r["ub"] = ua, ub
        r["loweredBlade"] = blade_record(s.lowered_blade(a))
        r["loweredBladeScalar"] = blade_record(s.lowered_blade(sc))
        r["wedgeAB"] = blade_record(s.wedge(a, b))
        r["wedgeAA"] = blade_record(s.wedge(a, a))
        r["wedgeScalarB"] = blade_record(s.wedge(sc, b))
        r["wedgeAScalar"] = blade_record(s.wedge(a, sc))
        cols = rng.uniform(-1.0, 1.0, (n, 1))
        r["cols"] = cols
        r["wedgeWithColumns"] = blade_record(s.wedge_with_columns(a, cols, 0.75))
        r["wedgeWithColumnsScalar"] = blade_record(s.wedge_with_columns(sc, cols, 0.75))
        r["wedgeWithColumnsScalarEmpty"] = blade_record(s.wedge_with_columns(sc, np.zeros((n, 0)), 0.75))
        r["dictionaryError"] = np.array([s.dictionary_error(a), s.dictionary_error(b), s.dictionary_error(sc)])
        h["sub_" + case] = r

    # ---------------------------------------------------------------- bivector-suite statics
    m3 = rng.uniform(-1.0, 1.0, (3, 3))
    h["m3"] = m3
    h["bnorm"] = np.array([QB.norm(m3), QB.norm(np.zeros((2, 2)))])
    h["rel"] = np.array([QB.rel(m3, m3 * 1.001), QB.rel(m3 * 1e-3, np.zeros((3, 3)))])
    h["relTo"] = np.array([QB.rel_to(m3, m3 * 1.001, 0.5), QB.rel_to(m3, m3, 0.0), QB.rel_to(m3, 0.0 * m3, 0.0)])
    h["sameBits"] = np.array([QB.same_bits(m3, m3.copy()), QB.same_bits(m3, m3[:, :2]),
                              QB.same_bits(m3, m3 + 1e-300), QB.same_bits(np.zeros((0, 3)), np.zeros((3, 0)))])
    h["power3"] = QB.power(m3, 3)
    h["power0"] = QB.power(m3, 0)
    h["permutationSign"] = np.array([QB.permutation_sign([2, 0, 1, 3]), QB.permutation_sign([1, 0, 3, 2]),
                                     QB.permutation_sign([1, 0, 2]), QB.permutation_sign([0])])
    h["pairs"] = np.array([QB.any_pair(0.0, 0.0), QB.non_null_pair(1.0, 0.0), QB.non_null_pair(1.0, -1.0)], dtype=float)
    h["bladeMatrix"] = QB.blade_matrix(blade_a)

    for case, recipe, planes, scramble in (
            ("witt22", witt(2, 2), [(0, 2, 0.7), (1, 3, -1.3)], True),
            ("deg4", can([1.0, 0.0, 1.0, -1.0]), [(1, 0, 0.9), (2, 3, -0.4)], False),
            ("mink3", can([1.0, 1.0, -1.0]), [(2, 0, 1.1)], True)):
        space, reference = build_space(recipe), build_reference(recipe)
        s = stub_suite(QB.QuadraticBivectorSuite, space, reference)
        n = space.dimensions
        if scramble:
            _, g = chk.random_generator(reference, CsRandom(7), 0.5)
            iso, iso_inv = chk.reference_exp(g), chk.reference_exp(-g)
            frame, frame_inverse = iso @ reference.frame, reference.frame_inverse @ iso_inv
        else:
            frame, frame_inverse = np.array(reference.frame), np.array(reference.frame_inverse)
        f = frame_bivector(s, space, reference, planes, frame, frame_inverse)
        r = {"recipe": recipe, "frame": frame, "frameInverse": frame_inverse,
             "planes": np.array([[a + 1, b + 1, w] for a, b, w in planes], dtype=float),   # 1-based axes
             "coefficients": f.coefficients}
        r["metricNorm"] = s.metric_norm
        r["frameNormSquared"] = QB.QuadraticBivectorSuite.frame_norm_squared(f)
        r["frameExponential"] = s.frame_exponential(f)
        r["frameExponentialT"] = s.frame_exponential(f, -0.35)
        r["frameSupportProjector"] = s.frame_support_projector(f)
        r["planeMatrix"] = s.plane_matrix(f.planes[0], 2.5)
        r["generator"] = s.generator(f.bivector)
        r["enumerationError"] = s.enumeration_error(f.bivector)
        canon = f.bivector.get_canonical_subspaces()
        r["reconstructionError"] = QB.QuadraticBivectorSuite.reconstruction_error(canon, f.coefficients)
        r["reconstructionErrorBad"] = QB.QuadraticBivectorSuite.reconstruction_error(
            list(canon) + [space.subspace(np.eye(n)[:, :1])], f.coefficients)
        r["commutingDecompositionError"] = s.commuting_decomposition_error(f.bivector, canon)
        h["biv_" + case] = r

    # ---------------------------------------------------------------- similitude-suite helpers
    h["spectral"] = np.array([QS.spectral(m3), QS.spectral(np.zeros((0, 0))), QS.spectral(v3)])
    for case, recipe, count, scale in (("mink4", can([1.0, 1.0, 1.0, -1.0]), 3, 1.3), ("witt21", witt(2, 1), 2, -0.7),
                                        ("deg3", can([0.0, 1.0, 1.0]), 2, 2.0), ("euc3", euc(3), 3, 1.0)):
        space, reference = build_space(recipe), build_reference(recipe)
        s = stub_suite(QS.QuadraticSimilitudeSuite, space, reference)
        n = space.dimensions
        rnd = CsRandom(11)
        normals = np.column_stack([chk.random_non_null_normal(reference, rnd, 0.25) for _ in range(count)])
        sim = space.similitude(normals, scale)
        v = rng.uniform(-1.0, 1.0, n) * 10.0 ** rng.uniform(-8.0, 8.0, n)
        r = {"recipe": recipe, "normals": normals, "scale": scale, "v": v}
        r["metricNorm"] = s.metric_norm
        r["reflection"] = s.reflection(normals[:, 0])
        r["referenceMatrix"] = s.reference_matrix(sim)
        r["referenceInverse"] = s.reference_inverse(sim)
        r["isometryChainNorm"] = s.isometry_chain_norm(sim)
        r["chainNorm"] = s.chain_norm(sim)
        r["referenceNegativeCount"] = float(s.reference_negative_count(sim))
        r["reflectionSensitivity"] = s.reflection_sensitivity(sim)
        r["exactMap"] = s.exact_map(sim, v)
        ns = s.null_subspace_or_default()
        r["nullSubspaceBasis"] = np.zeros((n, 0)) if ns is None else ns.basis_matrix
        r["nullSubspaceWeight"] = math.nan if ns is None else ns.weight
        h["sim_" + case] = r
    return h


def main(path):
    out = {"suites": {}, "families": {}}
    for name, kind, recipe in SUITE_CASES:
        out["suites"][name] = run_suite_case(name, kind, recipe)
    for name, cls_name, kind, recipe, space_name in FAMILY_CASES:
        out["families"][name] = run_family_case(name, cls_name, kind, recipe, space_name)
    out["suiteCases"] = np.array([c[0] for c in SUITE_CASES], dtype=object)
    out["familyCases"] = np.array([c[0] for c in FAMILY_CASES], dtype=object)
    out["helpers"] = helpers()
    sio.savemat(path, out, oned_as="column", do_compression=True)
    for name, rec in list(out["suites"].items()) + list(out["families"].items()):
        failed = [str(n) for n, p in zip(rec["names"], rec["passed"]) if not p]
        print(f"{name}: {len(rec['names'])} benchmarks, failed in Python: {failed}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data_validations_v2.mat")
