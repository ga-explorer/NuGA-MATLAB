"""Reference data for tests/GrassmannSubspaceTest.m (nuga.GrassmannSubspace against NuGApy).

Run with the NuGApy venv:
    ../.venv/bin/python -I tools/reference/gen_grassmann_subspace.py tests/data_grassmann_subspace.mat

Every case holds an environment (blades given by an orthonormal basis Q and a weight, built with
assume_orthonormal=True in both languages so the stored bits agree; vectors; matrices) and a table of
operations ``(op, self, arg1, arg2, arg3, nout, mode)``. The MATLAB test evaluates the same table
with the MATLAB method names (``op`` is the MATLAB name; the Python name is its snake_case form) and
compares the encoded results:

* blade   -> {t: 'b', g: grade, pl: weight * k x k minors of the basis (Pluecker coordinates)}
* number  -> {t: 'n', v: value}; exact integers/booleans -> {t: 'x', v: value}
* text    -> {t: 's', v: text}
* list    -> {t: 'l', items: [...]}; tuple -> {t: 't', items: [...]}
* error   -> {t: 'e', v: Python exception class name}

``mode`` 'u' compares blades up to sign (results whose orientation comes from an SVD sign),
'l' uses a looser tolerance (iterative algorithms).
Argument syntax: an environment name, '#<number>', '[N1,N2,...]' (a list of names),
'@pos' / '@true' / '@false' (predicates for filter_basis_vectors).
"""
import itertools
import math
import operator
import re
import sys

import numpy as np
import scipy.io as sio

from nuga.kernels.determinants import DeterminantData, scaled_product
from nuga.spaces.grassmann import GrassmannSpace
from nuga.subspaces import grassmann as G
from nuga.subspaces.grassmann import GrassmannSubspace
from nuga.similitudes.grassmann import GrassmannSimilitude

rng = np.random.default_rng(20261209)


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
    if isinstance(x, dict):
        rows = [[i + 1 for i in key] + [val] for key, val in x.items()]
        k = len(next(iter(x))) if x else 0
        return {"t": "n", "v": np.array(rows, dtype=float).reshape(len(rows), k + 1)}
    if isinstance(x, list):
        if x and isinstance(x[0], GrassmannSubspace):
            return {"t": "l", "items": obj_array([enc(y) for y in x])}
        if x and isinstance(x[0], np.ndarray):          # list of vectors -> columns
            return {"t": "n", "v": np.column_stack(x)}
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


def orthonormal(n, k):
    if k == 0:
        return np.zeros((n, 0))
    q, r = np.linalg.qr(rng.standard_normal((n, k)))
    return q * np.where(np.diag(r) < 0, -1.0, 1.0)


def build_case(n):
    env_blades = {}   # name -> (Q, weight)
    data = {}

    def put(name, q, w):
        env_blades[name] = (np.array(q, dtype=float), float(w))

    put("S", np.zeros((n, 0)), 2.5)
    put("Z", np.zeros((n, 0)), 0.0)
    qa = orthonormal(n, 2) if n >= 2 else orthonormal(n, 1)
    put("D", orthonormal(n, 1), 0.6)
    put("D2", orthonormal(n, 1), -1.1)
    put("A", qa, 1.7)
    put("B", orthonormal(n, 2), -0.8)
    put("C", orthonormal(n, n - 1), 2.3)
    put("C2", orthonormal(n, n - 1), -0.7)
    put("P", np.linalg.qr(rng.standard_normal((n, n)))[0], -1.3)
    put("P2", np.eye(n), 0.45)
    # same span as A: rotate and reflect inside the plane
    t = 0.9
    rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    put("A2", qa @ rot, 0.4)
    put("Aneg", qa @ (rot @ np.diag([1.0, -1.0])), 1.7)
    # shares one direction with A
    if n >= 3:
        extra = rng.standard_normal(n)
        extra -= qa @ (qa.T @ extra)
        extra /= np.linalg.norm(extra)
        put("F", np.column_stack([qa[:, 0], 0.6 * qa[:, 1] + 0.8 * extra]), 1.25)
    # a vector in A, and a nearby plane
    put("G", (qa @ np.array([0.6, 0.8])).reshape(n, 1), -0.75)
    tilt = 1e-3 * rng.standard_normal((n, 2))
    put("Ncl", np.linalg.qr(qa + tilt)[0], 1.9)
    if n >= 4:
        qe = orthonormal(n, 3)
        put("E", qe, 0.9)
        put("H", qe @ orthonormal(3, 2), -2.2)
    data["v"] = rng.standard_normal(n)
    data["w"] = rng.standard_normal(n)
    data["vin"] = qa @ np.array([0.3, -1.2])
    data["zero"] = np.zeros(n)
    data["M"] = rng.standard_normal((n, n))
    ms = rng.standard_normal((n, n))
    ms[:, -1] = 2.0 * ms[:, 0]
    data["Msing"] = ms
    data["Cols"] = rng.standard_normal((n, 3))
    data["La"] = rng.standard_normal((7, n))
    data["Lb"] = rng.standard_normal(7)
    pu = orthonormal(n, 2)
    data["planeU"] = pu[:, 0]
    data["planeV"] = pu[:, 1]
    data["planeAngle"] = 0.7
    # constructor inputs (raw bases)
    data["R1"] = rng.standard_normal((n, 2))
    r2 = rng.standard_normal((n, 3))
    r2[:, 2] = r2[:, 0] - 2.0 * r2[:, 1]
    data["R2"] = r2
    data["R3"] = rng.standard_normal((n, n + 1))
    data["R4"] = rng.standard_normal((n, 1))
    data["R5"] = np.zeros((n, 1))
    r6 = rng.standard_normal((n, 2))
    r6[:, 1] = r6[:, 0] * 3.0 + 1e-13 * rng.standard_normal(n)
    data["R6"] = r6
    data["R7"] = rng.standard_normal((n, min(n, 3))) * 1e-120
    pts = rng.standard_normal((n, 2)) @ rng.standard_normal((2, 6))
    data["Pts"] = pts
    return env_blades, data


def make_env(space, env_blades, data):
    env = dict(data)
    for name, (q, w) in env_blades.items():
        env[name] = space.subspace(q, w, True)
    env["planes"] = [(data["planeU"], data["planeV"], data["planeAngle"])]
    return env


def resolve(env, a):
    if a == "":
        return None
    if a.startswith("#"):
        return float(a[1:])
    if a.startswith("["):
        return [env[s] for s in a[1:-1].split(",")]
    if a == "@pos":
        return lambda v: v[0] > 0.0
    if a == "@true":
        return lambda v: True
    if a == "@false":
        return lambda v: False
    return env[a]


SPECIAL = {
    "plus": operator.add,
    "minus": operator.sub,
    "uminus": operator.neg,
    "uplus": operator.pos,
    "mtimes": operator.mul,
    "mrdivide": operator.truediv,
    "rplus": lambda s, x: x + s,
    "rminus": lambda s, x: x - s,
    "rmtimes": lambda s, x: x * s,
}


def run(space, env, op, self_name, args):
    vals = [resolve(env, a) for a in args if a != ""]
    if op in SPECIAL:
        return SPECIAL[op](resolve(env, self_name), *vals)
    if op == "ctor":
        return GrassmannSubspace(space, *vals)
    if op == "fromColumnVectors":
        return GrassmannSubspace.from_column_vectors(space, *vals)
    if op == "fromVectors":
        return GrassmannSubspace.from_vectors(space, [c for c in vals[0].T], *vals[1:])
    if op == "fromPoints":
        return GrassmannSubspace.from_points(space, [c for c in vals[0].T], int(vals[1]), *vals[2:])
    if op.startswith("static."):
        name = snake(op[len("static."):])
        fn = scaled_product if name == "scaled_product" else getattr(G, name, None) or getattr(G, "_" + name)
        if name in ("determinant_data", "robust_invert") and len(vals) == 1:
            vals.append(space.tolerances.zero if name == "determinant_data" else space.tolerances)
        if name == "robust_invert":
            vals = [vals[0], space.tolerances]
        if name == "scaled_product":
            vals = [list(vals[0])]
        if name in ("identity_of_order",):
            vals = [int(vals[0])]
        if name == "determinant_sign":
            vals = [vals[0], space.tolerances.zero]
        value = fn(*vals)
        return tuple(value) if name == "determinant_data" else value
    obj = env[self_name]
    if op.startswith("."):
        return getattr(obj, snake(op[1:]))
    if op == "toString":
        return str(obj)
    if op == "basisVector":
        return obj.basis_vector(int(vals[0]) - 1)
    if op == "kabschAction":
        r = obj.get_optimal_basis_rotation_matrix(vals[0])
        return r @ obj.basis_matrix
    if op == "rotateUsing":
        return obj.rotate_using(env["planes"])
    if op == "alignWithBasis":
        return obj.align_with_basis(int(vals[0]))
    if op in ("zeroOutFirstRows", "zeroOutLastRows"):
        return getattr(obj, snake(op))(int(vals[0]))
    if op == "directSumList":
        return obj.direct_sum(vals[0])
    if op == "getKarcherMean" and len(vals) > 1:
        return obj.get_karcher_mean(vals[0], int(vals[1]))
    return getattr(obj, snake(op))(*vals)


# --------------------------------------------------------------------- the tables

UNARY = [
    (".Grade", 1), (".Weight", 1), (".AbsWeight", 1), (".DualSubspaceDimensions", 1),
    (".WeightedMetricGramMatrix", 1), (".MetricGramMatrix", 1),
    ("gaReverse", 1), ("gaGradeInvolution", 1), ("gaCliffordConjugate", 1), ("gaHermitianConjugate", 1),
    ("gaInverse", 1), ("gaHermitianInverse", 1), ("gaDual", 1), ("gaUndual", 1),
    ("hodgeDual", 1), ("hodgeUndual", 1), ("complement", 1), ("getReciprocalSubspace", 1),
    ("magnitude", 1), ("magnitudeSquared", 1), ("squared", 1), ("hermitianNorm", 1), ("metricVolume", 1),
    ("getProjectionMatrix", 1), ("getReflectionMatrix", 1),
    ("toGaText", 1), ("toGaLatex", 1), ("toString", 1), ("getGaBasisScalarDictionary", 1),
    ("negative", 1), ("uminus", 1), ("uplus", 1), ("clone", 1), ("divideByMagnitude", 1), ("divideByMagnitudeSquared", 1),
    ("spanningVectors", 1), ("basisVectors", 1), ("getWeightedBasisMatrix", 1), ("getHodgeDualData", 2),
    ("pseudoscalarOrientation", 1), ("pseudoscalarScalingFactor", 1),
    ("isValid", 1), ("isZero", 1), ("isNearUnitWeight", 1), ("isNearZero", 1),
    ("isScalar", 1), ("isVector", 1), ("isBivector", 1), ("isTrivector", 1),
    ("gaExp", 2), ("toVector", 1), ("getBivectorMatrix", 1), ("getGrassmannOrientedHyperplaneNormal", 1),
    ("rotateUsing", 1), ("mapUsingCgaMusicalIsomorphism", 1), ("getReciprocalBasis", 1),
    ("basisVectorsAsSubspaces", 1), ("spanningVectorsAsSubspaces", 1),
]
UNARY_ARGS = [
    ("complement", ["#2"]), ("gaReverse", ["#-1.5"]), ("gaInverse", ["#3"]), ("gaDual", ["#0.5"]),
    ("hodgeDual", ["#2"]), ("hodgeUndual", ["#-2"]), ("gaUndual", ["#1.5"]),
    ("getGaBasisScalarDictionary", ["#-2"]), ("isOfGrade", ["#2"]), ("isNearZero", ["#3"]), ("isValid", ["#1e-30"]),
    ("withWeight", ["#-3.5"]), ("withScaledWeight", ["#0.25"]), ("times", ["#2.5"]), ("divide", ["#4"]),
    ("mtimes", ["#-2"]), ("mrdivide", ["#8"]), ("divide", ["#0"]),
    ("plus", ["#1.5"]), ("minus", ["#1.5"]), ("plus", ["v"]), ("minus", ["v"]), ("plus", ["zero"]), ("plus", ["#0"]),
    ("rplus", ["#1.5"]), ("rminus", ["#1.5"]), ("rplus", ["v"]), ("rminus", ["v"]), ("rmtimes", ["#3"]),
    ("minus", ["#0"]), ("minus", ["zero"]), ("divideByMagnitude", []),
    ("zeroOutFirstRows", ["#1"]), ("zeroOutLastRows", ["#1"]), ("zeroOutFirstRows", ["#0"]),
    ("mapUsing", ["M"]), ("mapUsing", ["Msing"]),
    ("projectVector", ["v"]), ("rejectVector", ["v"]), ("reflectVector", ["v"]), ("rejectVector", ["vin"]),
    ("projectColumnVectors", ["Cols"]), ("reflectColumnVectors", ["Cols"]),
    ("containsVector", ["v"]), ("containsVector", ["vin"]), ("containsVector", ["zero"]),
    ("vectorLeftContraction", ["v"]), ("vectorRightContraction", ["v"]), ("vectorLeftContraction", ["vin"]),
    ("factorOutVector", ["vin"]), ("factorOutVector", ["v"]), ("factorOutProjectionOfVector", ["v"]),
    ("inverseProjectionOfVector", ["v"]),
    ("getMetricCrossVector", ["v"]), ("getMetricCrossMatrix", ["Cols"]), ("toLocalCoordinates", ["v"]),
    ("reflectInHyperPlane", ["w"]), ("projectOnHyperPlane", ["w"]), ("subtractNormalComponent", ["w", "#0.3"]),
    ("solveConstrainedLeastSquares", ["La", "Lb"]), ("solveConstrainedTotalLeastSquares", ["La", "Lb"]),
    ("alignWithBasis", ["#1"], 2), ("alignWithBasis", ["#2"], 2), ("alignWithBasis", ["#5"], 2),
    ("filterBasisVectors", ["@pos"]), ("filterBasisVectors", ["@true"]), ("filterBasisVectors", ["@false"]),
    ("basisVector", ["#1"]),
]
BINARY_OPS = [
    ("gaOp", 1), ("outerProduct", 1), ("gaSp", 1), ("gaLcp", 1), ("gaRcp", 1), ("gaFdp", 1), ("innerProduct", 1),
    ("leftContraction", 1), ("rightContraction", 1), ("symmetricInnerProduct", 1),
    ("join", 1, "u"), ("union", 1, "u"), ("meet", 1, "u"), ("intersection", 1, "u"), ("symmetricDifference", 1, "u"),
    ("directSum", 1), ("projectSubspace", 1), ("rejectSubspace", 1), ("reflectSubspace", 1), ("reflectInSubspace", 1),
    ("opnsReflectInOpnsSubspace", 1), ("opnsReflectInIpnsSubspace", 1),
    ("ipnsReflectInOpnsSubspace", 1), ("ipnsReflectInIpnsSubspace", 1),
    ("isSameSpan", 1), ("isSameOrientedSpan", 1), ("isSameSubspace", 1), ("isNegativeSubspace", 1),
    ("isSameUnorientedSubspace", 1), ("getRelativeScale", 1), ("isOrthogonalTo", 1), ("isIsoclinicTo", 1),
    ("contains", 1), ("getPrincipalAngles", 1), ("getMinPrincipalAngle", 1), ("getMaxPrincipalAngle", 1),
    ("getGapDistance", 1), ("getGeodesicDistance", 1), ("getChordalDistance", 1), ("getBladeDistance", 1),
    ("getVolumeOverlap", 1), ("plus", 1), ("minus", 1), ("addSubspace", 1), ("subtractSubspace", 1),
    ("factorOut", 1), ("getCrossGramMatrix", 1), ("getOptimalSubspaceRotationMatrix", 1),
    ("alignWithSubspace", 2), ("getVolumeContractionFactor", 1),
    ("getEffectiveVolumeContractionFactor", 1), ("mtimes", 1),
]
BINARY_EXTRA = [("slerp", ["#0.3"], 1), ("slerp", ["#0.7"], 1), ("slerp", ["#0"], 1), ("decompose", ["v"], 2)]


def pairs_for(n):
    p = [("A", "B"), ("B", "A"), ("A", "A2"), ("A", "Aneg"), ("A", "A"), ("A", "F"), ("F", "A"), ("D", "A"),
         ("A", "D"), ("D", "C"), ("C", "D"), ("A", "C"), ("C", "A"), ("A", "P"), ("P", "A"), ("P", "P2"),
         ("S", "A"), ("A", "S"), ("S", "Z"), ("Z", "A"), ("D", "D2"), ("C", "C2"), ("B", "Ncl"), ("A", "Ncl"),
         ("A", "G"), ("G", "A"), ("D", "G"), ("S", "S"), ("D", "P")]
    if n >= 4:
        p += [("A", "E"), ("E", "A"), ("H", "E"), ("E", "H"), ("E", "D"), ("D", "E"), ("E", "F")]
    if n < 3:
        p = [pq for pq in p if "F" not in pq]
    return p


def table_for(n, names, env_grades):
    rows = []

    def add(op, self_name, args=(), nout=1, mode=""):
        args = list(args) + [""] * (3 - len(args))
        rows.append([op, self_name] + args + [str(nout), mode])

    blades = [b for b in ["S", "Z", "D", "A", "B", "C", "P", "E", "Aneg", "Ncl"] if b in names]
    for name in blades:
        for op, nout in UNARY:
            add(op, name, (), nout)
        for item in UNARY_ARGS:
            add(item[0], name, item[1], item[2] if len(item) > 2 else 1)
    for a, b in pairs_for(n):
        for item in BINARY_OPS:
            op, nout = item[0], item[1]
            mode = item[2] if len(item) > 2 else ""
            add(op, a, [b], nout, mode)
        for op, args, nout in BINARY_EXTRA:
            if op == "decompose":
                add(op, a, ["v", b], nout)
            else:
                add(op, a, [b] + args, nout)
        add("alignTo", a, [b, "A"], 1)
        # Kabsch maps of k < n frames act uniquely on the frame; same grades only (numpy shape errors otherwise)
        ka, kb = env_grades[a], env_grades[b]
        if ka == kb and ka < n:
            add("kabschAction", a, [b], 1)
        add("directSum", a, [b, "D"], 1)
        add("directSumList", a, ["[" + b + ",D2]"], 1)
    # group operations
    add("getFrechetVariance", "A", ["[A,B,A2,Ncl]"])
    add("getFrechetVariance", "A", ["[A]"])
    add("getKarcherMean", "A", ["[A,Ncl,A2]"], 1, "l")
    add("getKarcherMean", "A", ["[A,Ncl,B]"], 1, "l")
    add("getKarcherMean", "A", ["[Aneg,Ncl,A2]", "#5"], 1, "l")
    add("getKarcherMean", "D", ["[D,D2]"], 1, "l")
    add("getKarcherMean", "S", ["[S,Z]"], 1, "l")
    add("getKarcherMean", "A", ["[A,D]"], 1, "l")
    add("getKarcherMean", "C", ["[C,C2]"], 1, "l")
    # constructors and factories
    for r in ["R1", "R2", "R3", "R4", "R5", "R6", "R7"]:
        if r == "R2" and n < 3:
            continue
        add("ctor", "", [r])
        add("ctor", "", [r, "#-2.5"])
        add("ctor", "", [r, "#1.5", "#0"])
    add("ctor", "", ["R1", "#inf"])
    add("ctor", "", ["Cols", "#1", "#0"])
    add("fromColumnVectors", "", ["R1", "#3"])
    add("fromVectors", "", ["R3", "#0.5"])
    # the basis is taken from the SVD as is: its orientation is the sign of the singular vectors
    add("fromPoints", "", ["Pts", "#3"], 1, "u")
    add("fromPoints", "", ["Pts", "#1", "#2"], 1, "u")
    add("fromPoints", "", ["Pts", "#-1"])
    # static helpers
    add("static.determinantData", "", ["M"], 3)
    add("static.robustInvert", "", ["M"])
    add("static.robustInvert", "", ["Msing"])
    add("static.determinantSign", "", ["M"])
    add("static.identityOfOrder", "", ["#0"])
    add("static.identityOfOrder", "", ["#3"])
    add("static.scaledProduct", "", ["pvals"])
    add("static.scaledProduct", "", ["pvals2"])
    for wd in ["wd1", "wd2", "wd3", "wd4", "wd5"]:
        add("static.weightedDeterminant", "", [wd])
    return rows


# (w1, w2, mantissa, exponent): the determinant is mantissa * 2**exponent
WD = {"wd1": (1.5, -2.0, -1.3, 0), "wd2": (1e-300, 1e-10, 1.5, 1024), "wd3": (0.0, 2.0, 1.0, 0),
      "wd4": (1e200, 1e200, 1.0, 15), "wd5": (1e-200, 1e-200, -1.0, -7)}


def main(path):
    out = {"dims": np.array([2, 3, 4, 5, 6], dtype=float)}
    for n in (2, 3, 4, 5, 6):
        space = GrassmannSpace.grassmann(n)
        env_blades, data = build_case(n)
        data["pvals"] = np.array([1e200, 1e200, 1e-300])
        data["pvals2"] = np.array([0.5, 3.0, 7.0])
        for key, val in WD.items():
            data[key] = np.array(val, dtype=float)
        env = make_env(space, env_blades, data)
        rows = table_for(n, set(env_blades), {k: q.shape[1] for k, (q, _) in env_blades.items()})
        results = []
        for op, self_name, a1, a2, a3, nout, mode in rows:
            args = [a1, a2, a3]
            if op == "static.weightedDeterminant":
                w1, w2, mantissa, exponent = env[a1]
                fn = G.weighted_determinant
                try:
                    results.append(enc(fn(w1, w2, DeterminantData(mantissa, int(exponent)))))
                except Exception as exc:  # pragma: no cover
                    results.append({"t": "e", "v": type(exc).__name__})
                continue
            try:
                value = run(space, env, op, self_name, args)
                results.append(enc(value))
            except Exception as exc:
                results.append({"t": "e", "v": type(exc).__name__})
        case = {
            "n": float(n),
            "blades": {name: {"Q": q, "w": w} for name, (q, w) in env_blades.items()},
            "data": {k: v for k, v in data.items()},
            "ops": np.array(rows, dtype=object),
            "res": obj_array(results),
        }
        out[f"case{n}"] = case
    sio.savemat(path, out, oned_as="column")
    total = sum(len(out[f"case{n}"]["res"]) for n in (2, 3, 4, 5, 6))
    print("wrote", path, total, "results")


if __name__ == "__main__":
    main(sys.argv[1])
