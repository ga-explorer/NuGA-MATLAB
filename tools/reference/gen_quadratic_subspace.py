"""Reference data for tests/QuadraticSubspaceTest.m (nuga.QuadraticSubspace and its family subclasses
against NuGApy).

Run with the NuGApy venv:
    ../.venv/bin/python -I tools/reference/gen_quadratic_subspace.py tests/data_quadratic_subspace.mat

Same layout as gen_grassmann_subspace.py. Every case is one quadratic space (Euclidean, Canonical
-- Minkowski, indefinite, negative definite and degenerate --, Witt and Sylvester) with an environment
of blades (orthonormal basis Q and weight, built with assume_orthonormal=True in both languages so the
stored bits agree: random blades plus metric-definite, mixed-signature, null and radical blades),
vectors and matrices, and a table of operations ``(op, self, arg1, arg2, arg3, nout, mode)`` with their
NuGApy results. ``op`` is the MATLAB name; the Python name is its snake_case form (``_`` + snake_case for
private members). Results are encoded as

* blade   -> {t: 'b', g: grade, pl: weight * k x k minors of the basis (Pluecker coordinates)}
* number  -> {t: 'n', v: value}; exact integers/booleans -> {t: 'x', v: value}
* text    -> {t: 's', v: text}
* list    -> {t: 'l', items: [...]}; tuple -> {t: 't', items: [...]}
* error   -> {t: 'e', v: Python exception class name}

``mode`` 'u' compares blades up to sign; 'l' uses a looser tolerance (1e-8) for results that amplify rounding:
decompose on ill-conditioned direct sums, and gap distances sqrt(max(0, lambda)) of a rounding-level lambda.
Argument syntax: an environment name, '#<number>', '[N1,N2,...]' (a list of names), 'SPACE' (the space).
Special ops: 'repr' (Python repr), 'orthoGram' (Gram matrix X' M X of the Sylvester metric-orthogonal basis
X, an invariant of the non-unique eigenvectors), 'kabschAction' (R Q of the optimal basis rotation),
'ctor' / 'fromColumnVectors' / 'fromVectors' / 'fromPoints' (the subspace class of the space),
'static.weightedDeterminant'.
"""
import itertools
import math
import operator
import re
import sys

import numpy as np
import scipy.io as sio

from nuga.kernels.determinants import DeterminantData
from nuga.spaces.canonical import CanonicalQuadraticSpace
from nuga.spaces.euclidean import EuclideanQuadraticSpace
from nuga.spaces.sylvester import SylvesterQuadraticSpace
from nuga.spaces.witt import WittQuadraticSpace
from nuga.subspaces import quadratic as QM
from nuga.subspaces.grassmann import GrassmannSubspace
from nuga.similitudes.grassmann import GrassmannSimilitude

rng = np.random.default_rng(20261210)

CASES = [
    ("euc3", "euclidean", [3]),
    ("euc4", "euclidean", [4]),
    ("mink4", "canonical", [1.0, 1.0, 1.0, -1.0]),
    ("can3", "canonical", [1.0, -1.0, 1.0]),
    ("neg3", "canonical", [-1.0, -1.0, -1.0]),
    ("deg4", "canonical", [1.0, 0.0, 1.0, -1.0]),
    ("cga5", "canonical", [1.0, 1.0, 1.0, 1.0, -1.0]),
    ("witt21", "witt", [2, 1]),
    ("witt22", "witt", [2, 2]),
    ("syl4", "sylvester", [4]),
]


def make_space(kind, params):
    if kind == "euclidean":
        return EuclideanQuadraticSpace.euclidean(int(params[0]))
    if kind == "canonical":
        return CanonicalQuadraticSpace.canonical(params)
    if kind == "witt":
        return WittQuadraticSpace.witt(int(params[0]), int(params[1]))
    if kind == "sylvester":
        return SylvesterQuadraticSpace.minkowski(int(params[0]))
    raise ValueError(kind)


def snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def minors(m: np.ndarray) -> np.ndarray:
    n, k = m.shape
    if k == 0:
        return np.array([1.0])
    return np.array([np.linalg.det(m[list(c), :]) for c in itertools.combinations(range(n), k)])


def obj_array(items):
    a = np.empty(len(items), dtype=object)
    for i, x in enumerate(items):
        a[i] = x
    return a


def enc(x):
    if isinstance(x, GrassmannSubspace):
        return {"t": "b", "g": float(x.subspace_dimensions), "pl": x.weight * minors(x.basis_matrix)}
    if isinstance(x, GrassmannSimilitude):
        return {"t": "n", "v": np.array(x.reflection_vectors_matrix, dtype=float)}
    if isinstance(x, tuple):
        return {"t": "t", "items": obj_array([enc(y) for y in x])}
    if isinstance(x, list):
        if x and isinstance(x[0], GrassmannSubspace):
            return {"t": "l", "items": obj_array([enc(y) for y in x])}
        return {"t": "n", "v": np.array(x, dtype=float).reshape(-1)}
    if isinstance(x, (bool, np.bool_, int, np.integer)):
        return {"t": "x", "v": float(x)}
    if isinstance(x, (float, np.floating)):
        return {"t": "n", "v": float(x)}
    if isinstance(x, str):
        return {"t": "s", "v": x}
    if isinstance(x, np.ndarray):
        return {"t": "n", "v": np.array(x, dtype=float)}
    raise TypeError(f"cannot encode {type(x)}")


# ------------------------------------------------------------------ environment


def orthonormal(n, k, a=None):
    if k == 0:
        return np.zeros((n, 0))
    a = rng.standard_normal((n, k)) if a is None else a
    q, r = np.linalg.qr(a)
    return q * np.where(np.diag(r) < 0, -1.0, 1.0)


def build_case(space):
    n = space.dimensions
    m = np.array(space.get_metric_weighted_column_vectors(np.eye(n)), dtype=float)   # M (columns M e_i)
    lam, vec = np.linalg.eigh((m + m.T) / 2)
    scale = max(1.0, float(np.max(np.abs(lam))))
    pos = vec[:, lam > 1e-9 * scale]
    neg = vec[:, lam < -1e-9 * scale]
    rad = vec[:, np.abs(lam) <= 1e-9 * scale]
    env_blades = {}
    data = {}

    def put(name, q, w):
        env_blades[name] = (np.array(q, dtype=float), float(w))

    put("S", np.zeros((n, 0)), 2.5)
    put("Z", np.zeros((n, 0)), 0.0)
    qa = orthonormal(n, 2)
    put("D", orthonormal(n, 1), 0.6)
    put("D2", orthonormal(n, 1), -1.1)
    put("A", qa, 1.7)
    put("B", orthonormal(n, 2), -0.8)
    put("C", orthonormal(n, n - 1), 2.3)
    put("C2", orthonormal(n, n - 1), -0.7)
    put("P", orthonormal(n, n), -1.3)
    put("P2", np.eye(n), 0.45)
    t = 0.9
    rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    put("A2", qa @ rot, 0.4)
    put("Aneg", qa @ (rot @ np.diag([1.0, -1.0])), 1.7)
    extra = rng.standard_normal(n)
    extra -= qa @ (qa.T @ extra)
    extra /= np.linalg.norm(extra)
    put("F", np.column_stack([qa[:, 0], 0.6 * qa[:, 1] + 0.8 * extra]), 1.25)
    put("G", (qa @ np.array([0.6, 0.8])).reshape(n, 1), -0.75)
    if n >= 4:
        qe = orthonormal(n, 3)
        put("E", qe, 0.9)
        put("H", qe @ orthonormal(3, 2), -2.2)
    # metric-definite planes (both in the positive or both in the negative part)
    part = pos if pos.shape[1] >= 2 else (neg if neg.shape[1] >= 2 else None)
    if part is not None:
        put("Ap", orthonormal(n, 2, part @ rng.standard_normal((part.shape[1], 2))), 1.4)
        put("Bp", orthonormal(n, 2, part @ rng.standard_normal((part.shape[1], 2))), -0.9)
    # mixed-signature (hyperbolic) plane and null vector/plane
    if pos.shape[1] >= 1 and neg.shape[1] >= 1:
        up, un = pos[:, 0], neg[:, 0]
        lp, ln = lam[lam > 1e-9 * scale][0], lam[lam < -1e-9 * scale][0]
        put("Hy", orthonormal(n, 2, np.column_stack([up + 0.3 * un, un - 0.2 * up])), 1.1)
        nul = up / math.sqrt(lp) + un / math.sqrt(-ln)
        put("Dn", (nul / np.linalg.norm(nul)).reshape(n, 1), 1.6)
        mv = m @ nul
        r = rng.standard_normal(n)
        r -= (r @ mv) / (mv @ mv) * mv
        put("Nl", orthonormal(n, 2, np.column_stack([nul, r])), -1.2)
        data["vnull"] = 2.0 * nul
    if rad.shape[1] >= 1:
        put("Rd", rad[:, :1], 0.8)
        put("Rp", orthonormal(n, 2, np.column_stack([rad[:, 0], rng.standard_normal(n)])), 1.3)
        data["vnull"] = 1.5 * rad[:, 0]
    data["v"] = rng.standard_normal(n)
    data["w"] = rng.standard_normal(n)
    data["vin"] = qa @ np.array([0.3, -1.2])
    data["zero"] = np.zeros(n)
    data["M"] = rng.standard_normal((n, n))
    data["Cols"] = rng.standard_normal((n, 3))
    data["QA"] = qa
    data["La"] = rng.standard_normal((7, n))
    data["Lb"] = rng.standard_normal(7)
    data["R1"] = rng.standard_normal((n, 2))
    r2 = rng.standard_normal((n, 3))
    r2[:, 2] = r2[:, 0] - 2.0 * r2[:, 1]
    data["R2"] = r2
    data["R3"] = rng.standard_normal((n, n + 1))
    data["Pts"] = rng.standard_normal((n, 2)) @ rng.standard_normal((2, 6))
    data["Msq"] = rng.standard_normal((3, 3))
    msing = rng.standard_normal((3, 3))
    msing[:, 2] = msing[:, 0] + msing[:, 1]
    data["Msing"] = msing
    for key, value in WD.items():
        data[key] = np.array(value, dtype=float)
    return env_blades, data


def make_env(space, env_blades, data):
    env = dict(data)
    for name, (q, w) in env_blades.items():
        env[name] = space.subspace(q, w, True)
    env["SPACE"] = space
    return env


def resolve(env, a):
    if a == "":
        return None
    if a.startswith("#"):
        return float(a[1:])
    if a.startswith("["):
        return [env[s] for s in a[1:-1].split(",")]
    return env[a]


SPECIAL = {
    "plus": operator.add,
    "minus": operator.sub,
    "mtimes": operator.mul,
    "uminus": operator.neg,
}

# (w1, w2, mantissa, exponent): the determinant is mantissa * 2**exponent
WD = {"wd1": (1.5, -2.0, -1.3, 0), "wd2": (1e-300, 1e-10, 1.5, 1024), "wd3": (0.0, 2.0, 1.0, 0),
      "wd4": (1e200, 1e200, 1.0, 15), "wd5": (1e-200, 1e-200, -1.0, -7),
      "wd6": (2.0, 3.0, 1.0, 1023), "wd7": (1e-300, 1e-300, 1.0, 1000)}


def pyname(obj, op):
    name = snake(op)
    if hasattr(obj, name):
        return name
    return "_" + name


def run(space, env, op, self_name, args):
    vals = [resolve(env, a) for a in args if a != ""]
    if op in SPECIAL:
        return SPECIAL[op](resolve(env, self_name), *vals)
    sub_cls = type(space.scalar(1.0))
    if op == "ctor":
        return sub_cls(space, *vals)
    if op == "fromColumnVectors":
        return sub_cls.from_column_vectors(space, *vals)
    if op == "fromVectors":
        return sub_cls.from_vectors(space, [c for c in vals[0].T], *vals[1:])
    if op == "fromPoints":
        return sub_cls.from_points(space, [c for c in vals[0].T], int(vals[1]), *vals[2:])
    if op == "static.weightedDeterminant":
        w1, w2, mantissa, exponent = vals[0]
        return QM.weighted_determinant(float(w1), float(w2), DeterminantData(float(mantissa), int(exponent)))
    obj = env[self_name]
    if op.startswith("."):
        value = getattr(obj, pyname(obj, op[1:]))
        if op == ".MetricGramMatrixDeterminant":
            return np.array([float(value[0]), float(value[1])])
        return value
    if op == "repr":
        return repr(obj)
    if op == "toString":
        return str(obj)
    if op == "orthoGram":
        x = obj.get_metric_orthogonal_basis()
        return x.T @ space.get_metric_weighted_column_vectors(x)
    if op == "kabschAction":
        return obj.get_optimal_basis_rotation_matrix(vals[0]) @ obj.basis_matrix
    if op == "alignWithBasis":
        return obj.align_with_basis(int(vals[0]))
    return getattr(obj, pyname(obj, op))(*vals)


# --------------------------------------------------------------------- the tables

UNARY = [
    (".Grade", 1), (".Weight", 1), (".MetricGramMatrix", 1), (".WeightedMetricGramMatrix", 1),
    (".MetricWeightedBasis", 1), (".MetricGramMatrixDeterminant", 1), (".MetricGramRank", 1),
    (".MetricGramPseudoInverse", 1), (".MetricInverseSquareRoot", 1), (".IsEuclideanMetric", 1),
    (".BaseGrassmannSubspace", 1), (".MetricEntryScale", 1),
    ("isNull", 1), ("definiteGramSign", 1),
    ("hermitianNormSquared", 1), ("hermitianNorm", 1), ("magnitudeSquared", 1), ("magnitude", 1), ("squared", 1),
    ("metricVolume", 1), ("pseudoscalarScalingFactor", 1), ("pseudoscalarOrientation", 1),
    ("gaReverse", 1), ("gaHermitianConjugate", 1), ("gaHermitianInverse", 1), ("gaInverse", 1),
    ("gaUndual", 1), ("gaDual", 1), ("gaExp", 2), ("complement", 1), ("hodgeDual", 1),
    ("getReciprocalSubspace", 1), ("getReciprocalBasis", 1), ("getProjectionMatrix", 1), ("getReflectionMatrix", 1),
    ("mapUsingCgaMusicalIsomorphism", 1), ("getEuclideanOrientedHyperplaneNormal", 1),
    ("toGaText", 1), ("toString", 1), ("repr", 1), ("divideByMagnitude", 1), ("divideByMagnitudeSquared", 1),
    ("getHodgeDualData", 2), ("negative", 1), ("uminus", 1),
]
UNARY_ARGS = [
    ("complement", ["#2"]), ("gaReverse", ["#-1.5"]), ("gaHermitianConjugate", ["#-1.5"]),
    ("gaHermitianInverse", ["#3"]), ("gaInverse", ["#3"]), ("gaUndual", ["#1.5"]), ("gaDual", ["#0.5"]),
    ("hodgeDual", ["#2"]), ("withWeight", ["#-3.5"]), ("times", ["#2.5"]), ("mtimes", ["#-2"]),
    ("plus", ["#1.5"]), ("plus", ["v"]), ("minus", ["v"]),
    ("projectVector", ["v"]), ("rejectVector", ["v"]), ("reflectVector", ["v"]), ("projectVector", ["vin"]),
    ("projectColumnVectors", ["Cols"]), ("reflectColumnVectors", ["Cols"]),
    ("getMetricCrossVector", ["v"]), ("getMetricCrossVector", ["zero"]), ("getMetricCrossMatrix", ["Cols"]),
    ("vectorLeftContraction", ["v"]), ("vectorRightContraction", ["v"]), ("vectorLeftContraction", ["vin"]),
    ("factorOutProjectionOfVector", ["v"]), ("inverseProjectionOfVector", ["v"]), ("factorOutVector", ["vin"]),
    ("reflectInHyperPlane", ["w"]), ("projectOnHyperPlane", ["w"]), ("subtractNormalComponent", ["w", "#0.3"]),
    ("subtractNormalComponent", ["zero", "#1"]),
    ("getEuclideanRejectionBasis", ["Cols", "QA"]), ("getEuclideanRejectionBasis", ["v", "QA"]),
    ("mapUsing", ["M"]), ("solveConstrainedLeastSquares", ["La", "Lb"]),
    ("setSpace", ["SPACE"]), ("setSpace", ["SPACE", "#2"]),
    ("alignWithBasis", ["#1"], 2), ("alignWithBasis", ["#2"], 2),
]
NULL_ARGS = [
    ("reflectInHyperPlane", ["vnull"]), ("projectOnHyperPlane", ["vnull"]), ("subtractNormalComponent", ["vnull", "#0.3"]),
]
CANONICAL = [
    ("getCgaVectorEoScalar", []), ("getCgaVectorEiScalar", []), ("toCgaEpnText", []), ("toCgaEpnLatex", []),
    ("toCgaEoiText", []), ("toCgaEoiLatex", []), ("getMetricCrossMatrixOptimized", ["Cols"]),
    ("getMetricCrossVectorOptimized", ["v"]),
]
SYLVESTER = [("orthoGram", []), ("getMetricOrthogonalBasisViaMgs", [])]
BINARY_OPS = [
    ("gaOp", 1), ("gaSp", 1), ("gaLcp", 1), ("gaRcp", 1), ("gaFdp", 1), ("innerProduct", 1),
    ("leftContraction", 1), ("rightContraction", 1), ("isOrthogonalTo", 1), ("getCrossGramMatrix", 1),
    ("getVolumeContractionFactor", 1), ("getEffectiveVolumeContractionFactor", 1), ("contains", 1),
    ("plus", 1), ("minus", 1), ("getPrincipalAngles", 1), ("getMinPrincipalAngle", 1), ("getMaxPrincipalAngle", 1),
    ("getGapDistance", 1, "l"), ("getGeodesicDistance", 1), ("projectSubspace", 1), ("rejectSubspace", 1),
    ("reflectSubspace", 1), ("isSameSubspace", 1), ("sharedDirectionCount", 1), ("alignWithSubspace", 2),
    ("join", 1, "u"), ("meet", 1, "u"),
]
EUCLIDEAN_BINARY = [("getOptimalSubspaceRotationMatrix", 1)]


def pairs_for(n, names):
    p = [("A", "B"), ("B", "A"), ("A", "A2"), ("A", "Aneg"), ("A", "A"), ("A", "F"), ("F", "A"), ("D", "A"),
         ("A", "D"), ("D", "C"), ("C", "D"), ("A", "C"), ("C", "A"), ("A", "P"), ("P", "A"), ("P", "P2"),
         ("S", "A"), ("A", "S"), ("S", "Z"), ("Z", "A"), ("D", "D2"), ("C", "C2"), ("A", "G"), ("G", "A"),
         ("D", "G"), ("S", "S"), ("S", "D"), ("D", "S"),
         ("Ap", "Bp"), ("Bp", "Ap"), ("Ap", "A"), ("A", "Ap"), ("Hy", "A"), ("A", "Hy"), ("Hy", "Ap"),
         ("Nl", "A"), ("A", "Nl"), ("Nl", "Hy"), ("Dn", "D"), ("D", "Dn"), ("Dn", "Dn"), ("Dn", "Nl"),
         ("Rd", "D"), ("D", "Rd"), ("Rp", "A"), ("A", "Rp"), ("Rd", "Rp")]
    if n >= 4:
        p += [("A", "E"), ("E", "A"), ("H", "E"), ("E", "H"), ("E", "D"), ("D", "E"), ("E", "F")]
    return [pq for pq in p if pq[0] in names and pq[1] in names]


def table_for(kind, n, names, env_grades):
    rows = []

    def add(op, self_name, args=(), nout=1, mode=""):
        args = list(args) + [""] * (3 - len(args))
        rows.append([op, self_name] + args + [str(nout), mode])

    blades = [b for b in ["S", "Z", "D", "Dn", "Rd", "A", "B", "Ap", "Hy", "Nl", "Rp", "C", "P", "E", "Aneg"] if b in names]
    for name in blades:
        for op, nout in UNARY:
            add(op, name, (), nout)
        for item in UNARY_ARGS:
            add(item[0], name, item[1], item[2] if len(item) > 2 else 1)
        if "vnull" in names:
            for op, args in NULL_ARGS:
                add(op, name, args)
        if kind == "canonical":
            for op, args in CANONICAL:
                add(op, name, args)
        if kind == "sylvester":
            for op, args in SYLVESTER:
                add(op, name, args)
    for a, b in pairs_for(n, names):
        for item in BINARY_OPS:
            add(item[0], a, [b], item[1], item[2] if len(item) > 2 else "")
        add("decompose", a, ["v", b], 2, "l")
        if kind == "euclidean":
            for op, nout in EUCLIDEAN_BINARY:
                add(op, a, [b], nout)
            add("alignTo", a, [b, "A"], 1)
            if env_grades[a] == env_grades[b] and env_grades[a] < n:
                add("kabschAction", a, [b], 1)
    for r in ["R1", "R2", "R3"]:
        add("ctor", "", [r])
        add("ctor", "", [r, "#-2.5"])
    add("ctor", "", ["R1", "#1.5", "#0"])
    add("fromColumnVectors", "", ["R1", "#3"])
    add("fromVectors", "", ["R3", "#0.5"])
    add("fromPoints", "", ["Pts", "#3"], 1, "u")
    for wd in WD:
        add("static.weightedDeterminant", "", [wd])
    return rows


def main(path):
    out = {"names": obj_array([c[0] for c in CASES])}
    for name, kind, params in CASES:
        space = make_space(kind, params)
        n = space.dimensions
        env_blades, data = build_case(space)
        env = make_env(space, env_blades, data)
        names = set(env.keys())
        grades = {k: q.shape[1] for k, (q, _) in env_blades.items()}
        rows = table_for(kind, n, names, grades)
        res = []
        for op, self_name, a1, a2, a3, nout, mode in rows:
            try:
                r = run(space, env, op, self_name, [a1, a2, a3])
                e = enc(r)
            except Exception as ex:  # noqa: BLE001
                e = {"t": "e", "v": type(ex).__name__, "msg": str(ex)}
            res.append(e)
        blades = {k: {"Q": q, "w": w} for k, (q, w) in env_blades.items()}
        out[name] = {
            "kind": kind,
            "params": np.array(params, dtype=float),
            "n": float(n),
            "blades": blades,
            "data": data,
            "ops": np.array(rows, dtype=object),
            "res": obj_array(res),
        }
        errs = sum(1 for e in res if e["t"] == "e")
        print(f"{name}: {len(rows)} operations ({errs} raise)")
    sio.savemat(path, out, oned_as="column", do_compression=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tests/data_quadratic_subspace.mat")
