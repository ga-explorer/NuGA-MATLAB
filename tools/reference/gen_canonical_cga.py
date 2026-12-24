"""Reference data for tests/CanonicalCGaTest.m (nuga.geometry.CanonicalCGaGeometricSpace against NuGApy).

Run with the NuGApy venv:
    ../.venv/bin/python -I tools/reference/gen_canonical_cga.py tests/data_canonical_cga.mat

One case per base Euclidean dimension n = 2, 3, 4 (CGA dimension n + 2). Every case holds explicit
inputs (points, normals, translation vectors, rotation matrices, Euclidean attitudes of every grade
stored as an orthonormal basis Q and a weight, built with assume_orthonormal=True in both languages so
the stored bits agree, Euclidean similitudes as normals and scale) and a table of operations

    (target, op, self, args, nout, mode)

run in order on an environment. ``op`` is the MATLAB name; the Python name is its snake_case form
(``_`` + snake_case for private members, ``_3d``-style digits split off). ``self`` is an environment
name: ``G`` is the CGA space, ``E`` its Euclidean base space. ``args`` is ``|``-separated: an
environment name, ``#<number>``, ``!T``/``!F`` (booleans) or ``~`` (None, ``[]`` in MATLAB). When
``target`` is not empty the result is stored in the environment under that name, so later rows use
the blades, versors and components built by earlier rows (in both languages). Results are encoded as

* blade       -> {t: 'b', g: grade, pl: weight * k x k minors of the basis (Pluecker coordinates)}
* similitude  -> {t: 'm', v: similarity matrix, c: number of reflections}
* components  -> {t: 'c', k: kind name, ctr: centre, r2: squared radius, att: blade of the VGA attitude}
* enum        -> {t: 's', v: member name}; text -> {t: 's', v: text}; CGA space -> {t: 's', v: repr}
* dual quaternion -> {t: 'n', v: [real; dual]}
* number      -> {t: 'n', v: value}; exact integers/booleans -> {t: 'x', v: value}
* tuple / NamedTuple -> {t: 't', items: [...]}; list of points -> {t: 'n', v: points as columns}
* error       -> {t: 'e', v: Python exception class name, msg: message}

``mode`` 'l' uses a looser tolerance (1e-9) for results that amplify rounding; 'e' compares only the
error class (NumPy-generated messages).
"""
import itertools
import math
import re
import sys

import numpy as np
import scipy.io as sio

from nuga.geometry import CanonicalCGaGeometricSpace, DualQuaternion
from nuga.geometry.cga_components import CGaBladeComponents
from nuga.geometry.enums import CGaBladeKind
from nuga.similitudes.grassmann import GrassmannSimilitude
from nuga.spaces.canonical import CanonicalQuadraticSpace
from nuga.spaces.euclidean import EuclideanQuadraticSpace
from nuga.subspaces.grassmann import GrassmannSubspace

DIMS = [2, 3, 4]


def snake(name: str) -> str:
    s = re.sub(r"(?<!^)(?=[A-Z])", "_", name)
    s = re.sub(r"(?<=[A-Za-z])(?=[0-9])", "_", s)
    return s.lower()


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
        return {"t": "m", "v": np.array(x.get_similarity_matrix(), dtype=float), "c": float(x.count)}
    if isinstance(x, CGaBladeComponents):
        return {"t": "c", "k": x.kind.name, "ctr": np.array(x.center, dtype=float), "r2": float(x.squared_radius),
                "att": enc(x.get_vga_attitude())}
    if isinstance(x, CGaBladeKind):
        return {"t": "s", "v": x.name}
    if isinstance(x, CanonicalCGaGeometricSpace):
        return {"t": "s", "v": repr(x)}
    if isinstance(x, DualQuaternion):
        return {"t": "n", "v": np.concatenate([np.asarray(x.real, dtype=float), np.asarray(x.dual, dtype=float)])}
    if isinstance(x, tuple):
        return {"t": "t", "items": obj_array([enc(y) for y in x])}
    if isinstance(x, list):
        return {"t": "n", "v": np.column_stack([np.asarray(p, dtype=float) for p in x])}
    if isinstance(x, (bool, np.bool_, int, np.integer)):
        return {"t": "x", "v": float(x)}
    if isinstance(x, (float, np.floating)):
        return {"t": "n", "v": float(x)}
    if isinstance(x, str):
        return {"t": "s", "v": x}
    if isinstance(x, np.ndarray):
        return {"t": "n", "v": np.array(x, dtype=float)}
    raise TypeError(f"cannot encode {type(x)}")


def orthonormal(a):
    a = np.asarray(a, dtype=float)
    if a.shape[1] == 0:
        return np.zeros((a.shape[0], 0))
    q, r = np.linalg.qr(a)
    return q * np.where(np.diag(r) < 0, -1.0, 1.0)


def givens(n, i, j, t):
    r = np.eye(n)
    c, s = math.cos(t), math.sin(t)
    r[i, i], r[j, j], r[i, j], r[j, i] = c, c, -s, s
    return r


# ------------------------------------------------------------------ inputs


def build_data(n):
    """Explicit inputs of the case (vectors, matrices) and Euclidean blades (Q, w)."""
    data = {}
    base = {
        "p1": [1.0, -0.5, 0.25, 2.0],
        "p2": [-0.3, 1.2, 0.7, -1.1],
        "p3": [0.4, 0.9, -1.3, 0.6],
        "p4": [2.0, 0.1, 0.5, -0.4],
        "p5": [-1.0, -0.7, 0.3, 0.9],
        "t": [0.3, -1.1, 0.8, 0.5],
        "nv": [0.6, 0.8, 0.0, 0.0],
        "nv2": [-0.28, 0.96, 0.0, 0.0],
        "nraw": [1.5, -2.0, 0.5, 1.0],
        "u": [1.0, 0.5, -0.3, 0.2],
        "v": [0.2, 1.0, 0.4, -0.6],
    }
    for k, val in base.items():
        data[k] = np.array(val[:n], dtype=float)
    data["zero"] = np.zeros(n)
    data["short"] = np.array([1.0])
    data["long"] = np.ones(n + 1)
    data["tiny"] = np.full(n, 1e-12)
    data["negnv"] = -data["nv"]
    data["ucol"] = 2.0 * data["u"]                       # collinear with u
    nv = data["nv"]
    t = data["t"]
    data["tperp"] = t - (t @ nv) * nv                     # orthogonal to nv (unit)
    # rotations
    r = givens(n, 0, 1, 0.7)
    if n >= 3:
        r = r @ givens(n, 1, 2, -0.4)
    if n >= 4:
        r = r @ givens(n, 2, 3, 1.1)
    data["R"] = r
    data["Rbad"] = np.eye(n + 1)
    data["ax"] = np.array([1.0, 2.0, 2.0])
    data["ax2"] = np.array([0.0, 0.0, 3.0])
    data["ax3"] = np.array([-0.5, 0.2, 0.1])
    data["axz"] = np.zeros(3)
    data["q4"] = np.array([0.8, 0.2, -0.4, 0.4])
    data["q4id"] = np.array([2.0, 0.0, 0.0, 0.0])
    data["q4z"] = np.zeros(4)
    data["dqr"] = np.array([0.9, -0.1, 0.3, 0.2])
    data["dqt"] = np.array([0.5, -1.0, 2.0])
    data["simN1"] = orthonormal(np.array([[1.0, 0.3, -0.2, 0.5], [0.2, -1.0, 0.4, 0.1]])[:, :n].T)
    data["simN0"] = np.zeros((n, 0))
    data["simNbad"] = np.ones((n + 1, 1))
    # Euclidean blades (orthonormal Q, weight)
    raw = np.array([[1.0, 0.2, -0.3, 0.5], [0.4, 1.0, 0.6, -0.2], [-0.1, 0.3, 1.0, 0.7], [0.2, -0.5, 0.1, 1.0]])
    blades = {}
    weights = [1.3, 0.8, -1.7, 2.1, -0.6]
    for k in range(n + 1):
        blades[f"A{k}"] = (orthonormal(raw[:n, :k]), weights[k])
    blades["L1"] = (orthonormal(np.array([[0.6, 0.8, 0.0, 0.0]])[:, :n].T), 1.0)
    blades["Hn"] = (orthonormal(raw[:n, : n - 1]), 1.4)            # hyperplane (grade n - 1)
    blades["Pl"] = (orthonormal(raw[:n, :2]), -0.9)                # plane (grade 2)
    blades["Z0"] = (np.zeros((n, 0)), 0.0)                          # zero scalar
    return data, blades


def env_for(n, data, blades):
    env = dict(data)
    e = EuclideanQuadraticSpace.euclidean(n)
    for name, (q, w) in blades.items():
        env[name] = e.subspace(q, w, True)
    env["E"] = e
    env["M"] = CanonicalQuadraticSpace.minkowski(n + 2)
    env["Ebig"] = EuclideanQuadraticSpace.euclidean(n + 1)
    env["Mbad"] = CanonicalQuadraticSpace.euclidean(n + 2)
    env["G"] = CanonicalCGaGeometricSpace.create(n)
    if n >= 2:
        env["Esmall"] = EuclideanQuadraticSpace.euclidean(n - 1)
    return env


# ------------------------------------------------------------------ running


def resolve(env, a):
    if a == "~":
        return None
    if a == "!T":
        return True
    if a == "!F":
        return False
    if a.startswith("#"):
        return float(a[1:])
    return env[a]


def pyname(obj, op):
    name = snake(op)
    if hasattr(obj, name):
        return name
    return "_" + name


def run(env, op, self_name, args):
    vals = [resolve(env, a) for a in args]
    if op == "create":
        a = vals[0]
        if isinstance(a, float):
            a = int(a)
        return CanonicalCGaGeometricSpace.create(a, *vals[1:])
    if op == "ctor":
        return CanonicalCGaGeometricSpace(*vals)
    if op == "dq":
        return DualQuaternion.from_rotation_translation(*vals)
    if op == "esim":
        return env["E"].similitude(*vals)
    obj = env[self_name]
    if op.startswith("."):
        return getattr(obj, snake(op[1:]))
    if op == "toString":
        return repr(obj)
    return getattr(obj, pyname(obj, op))(*vals)


# ------------------------------------------------------------------ the table


CLASSIFY = ["isDirection", "isFlat", "isTangent", "isPointOrHyperSphere", "isRound", "isRoundOrTangent",
            "isOpnsDirection", "isOpnsHyperPlane", "isOpnsFlat", "isOpnsTangent", "isOpnsHyperSphere",
            "isOpnsPointOrHyperSphere", "isOpnsRound", "isOpnsRoundOrTangent", "isIpnsDirection", "isIpnsHyperPlane",
            "isIpnsFlat", "isIpnsTangent", "isIpnsHyperSphere", "isIpnsPointOrHyperSphere", "isIpnsRound",
            "isIpnsRoundOrTangent", "isHyperPlane", "getOpnsBladeKind", "getIpnsBladeKind", "getBladeKind",
            "isEiWedgeZero", "isEiContractionZero"]
GENERIC = ["decodeDirectionWeight", "decodeFlatWeight", "decodeTangentWeight", "decodeRoundWeight", "decodeBladeWeight",
           "normalizeDirection", "normalizeFlat", "normalizeTangent", "normalizeRound", "normalizeBlade",
           "decodeVgaDirection", "getCgaEuclideanPart"]


def family(enc_kind):
    """Generic (kind-dispatching) decoders of an encoding."""
    p = enc_kind  # 'Opns' or 'Ipns'
    return [f"decode{p}Blade", f"decode{p}BladeCgaAttitude", f"decode{p}BladeVgaAttitude", f"decode{p}BladeCgaNormal",
            f"decode{p}BladeVgaNormal", f"decode{p}BladeWeight", f"decode{p}BladeCenter", f"decode{p}BladeSquaredRadius",
            f"normalize{p}Blade"]


def specific(p, kind, grade, dim):
    """Kind-specific decoders and conversions: list of (op, args)."""
    rows = []
    if kind == CGaBladeKind.DIRECTION:
        for s in ["", "CgaAttitude", "VgaAttitude", "CgaNormal", "VgaNormal", "Weight"]:
            rows.append((f"decode{p}Direction{s}", []))
        rows += [(f"normalize{p}Direction", []), (f"{p.lower()}DirectionToFlat", ["p2"]),
                 (f"{p.lower()}DirectionToTangent", ["p2"]), (f"{p.lower()}DirectionToRound", ["p2", "#0.81"]),
                 (f"isSame{p}Direction", ["SELF"]), (f"isSame{p}Direction", ["SELF", "!T", "#1e-9"])]
    elif kind == CGaBladeKind.FLAT:
        for s in ["", "CgaAttitude", "VgaAttitude", "CgaNormal", "VgaNormal", "Weight", "Center"]:
            rows.append((f"decode{p}Flat{s}", []))
        rows += [(f"decode{p}Flat", ["p2"]), (f"decode{p}FlatCenter", ["p2"]), (f"decode{p}FlatCenter", ["short"]),
                 (f"normalize{p}Flat", []), (f"{p.lower()}FlatToDirection", []), (f"{p.lower()}FlatToTangent", []),
                 (f"{p.lower()}FlatToTangent", ["p2"]), (f"{p.lower()}FlatToRound", ["#0.81"]),
                 (f"{p.lower()}FlatToRound", ["#-0.49", "p2"]), (f"{p.lower()}FlatContainsPoint", ["p1"]),
                 (f"{p.lower()}FlatContainsPoint", ["p2"]), (f"{p.lower()}FlatDistanceToPoint", ["p2"]),
                 (f"{p.lower()}FlatDistanceToPoint", ["p1"]), (f"decode{p}FlatSimplexPoints", []),
                 (f"isSame{p}Flat", ["SELF"])]
        hp = (p == "Opns" and grade == dim - 1) or (p == "Ipns" and grade == 1)
        if hp:
            for s in ["", "CgaAttitude", "VgaAttitude", "CgaNormal", "VgaNormal", "Weight", "Center"]:
                rows.append((f"decode{p}HyperPlane{s}", []))
            rows += [(f"decode{p}HyperPlane", ["p2"]), (f"decode{p}HyperPlaneCenter", ["p2"]),
                     (f"decode{p}HyperPlaneCenter", ["long"])]
    elif kind == CGaBladeKind.TANGENT:
        for s in ["", "CgaAttitude", "VgaAttitude", "CgaNormal", "VgaNormal", "Weight", "Center"]:
            rows.append((f"decode{p}Tangent{s}", []))
        rows += [(f"normalize{p}Tangent", []), (f"{p.lower()}TangentToDirection", []),
                 (f"{p.lower()}TangentToFlat", []), (f"{p.lower()}TangentToRound", ["#0.81"]),
                 (f"{p.lower()}TangentDistanceToPoint", ["p2"]), (f"{p.lower()}TangentDistanceToPoint", ["long"]),
                 (f"isSame{p}Tangent", ["SELF"])]
    elif kind == CGaBladeKind.ROUND:
        for s in ["", "CgaAttitude", "VgaAttitude", "CgaNormal", "VgaNormal", "Weight", "Center", "SquaredRadius",
                  "CenterAndSquaredRadius"]:
            rows.append((f"decode{p}Round{s}", []))
        rows += [(f"normalize{p}Round", []), (f"{p.lower()}RoundToDirection", []), (f"{p.lower()}RoundToFlat", []),
                 (f"{p.lower()}RoundToTangent", []), (f"{p.lower()}RoundDistanceToPoint", ["p2"]),
                 (f"{p.lower()}RoundDistanceToPoint", ["p1"]), (f"{p.lower()}RoundContainsPoint", ["p2"]),
                 (f"{p.lower()}RoundContainsPoint", ["p1"]), (f"{p.lower()}RoundDistanceToPoint", ["long"]),
                 (f"decode{p}RoundSimplexPoints", []), (f"isSame{p}Round", ["SELF"])]
        hs = (p == "Opns" and grade == dim - 1) or (p == "Ipns" and grade == 1)
        if hs:
            for s in ["", "CgaAttitude", "VgaAttitude", "CgaNormal", "VgaNormal", "Weight", "Center", "SquaredRadius",
                      "WeightAndCenter", "CenterAndSquaredRadius"]:
                rows.append((f"decode{p}HyperSphere{s}", []))
    return rows


def table_for(n, env):
    """Rows (target, op, self, args, nout, mode); the Python results are computed while the table grows,
    because the kind-specific rows of a blade depend on its kind."""
    rows = []
    results = []
    dim = n + 2

    def add(op, self_name="G", args=(), target="", nout=1, mode=""):
        args = list(args)
        rows.append([target, op, self_name, "|".join(args), str(nout), mode])
        try:
            r = run(env, op, self_name, args)
            if target:
                env[target] = r
            e = enc(r)
        except Exception as ex:  # noqa: BLE001
            e = {"t": "e", "v": type(ex).__name__, "msg": str(ex)}
        results.append(e)
        return e

    def battery(name, p):
        """Classification, generic and kind-specific decoders of the blade env[name] (encoding p)."""
        for op in CLASSIFY:
            add(op, "G", [name])
        for op in GENERIC:
            add(op, "G", [name])
        for q in ("Opns", "Ipns"):
            for op in family(q):
                add(op, "G", [name])
        add(f"isSame{p}Blade", "G", [name, name])
        x = env.get(name)
        if not isinstance(x, GrassmannSubspace):
            return
        try:
            kind = env["G"].get_opns_blade_kind(x) if p == "Opns" else env["G"].get_ipns_blade_kind(x)
        except Exception:  # noqa: BLE001
            return
        for op, args in specific(p, kind, x.subspace_dimensions, dim):
            args = [name if a == "SELF" else a for a in args]
            add(op, "G", [name] + args)

    # ---------------------------------------------------------------- construction
    add("create", "", [f"#{n}"])
    add("create", "", ["E"])
    add("create", "", ["M"])
    add("create", "", ["M", "E"])
    add("create", "", ["Mbad"])
    add("ctor", "", ["M", "E"])
    add("ctor", "", ["M", "Ebig"])
    add("ctor", "", ["Mbad", "E"])
    add("toString", "G")
    add("musicalIsomorphismMatrix", "G")
    add("musicalIsomorphism", "G")

    # ---------------------------------------------------------------- basic blades
    add("eo", "G", [], "EO")
    add("eo", "G", ["#2"])
    add("ei", "G", [], "EI")
    add("ei", "G", ["#-1.5"])
    add("euclideanPseudoscalar", "G", [], "EPS")
    add("euclideanPseudoscalar", "G", ["#2"])
    for k in range(n + 1):
        add("euclideanSubspace", "G", [f"A{k}"])
        add("euclideanSubspace", "G", [f"A{k}", "!T"])
    add("euclideanSubspace", "G", ["Z0"])
    add("point", "G", ["p1"], "PT1")
    add("point", "G", ["p2", "#2.5"], "PT2")
    add("point", "G", ["short"], mode="")
    add("point", "G", ["long"])
    add("point", "G", ["zero"], "PT0")
    add("ipnsHyperPlane", "G", ["nv", "#0.7"], "IHP")
    add("ipnsHyperPlane", "G", ["nraw", "#-1.3", "#2"], "IHP2")
    add("ipnsHyperPlane", "G", ["~", "#1"])
    add("ipnsHyperPlane", "G", ["nv", "#inf"])
    add("ipnsHyperPlane", "G", ["short", "#1"])
    add("opnsRoundSeed", "G", ["p1", "#2.25"], "SEED")
    add("opnsRoundSeed", "G", ["p1", "#-1", "#3"])
    add("opnsRoundSeed", "G", ["long", "#1"])
    add("ipnsHyperSphere", "G", ["p1", "#2.25"], "ISPH")
    add("ipnsHyperSphere", "G", ["p2", "#-1.0", "#-2"], "ISPHI")
    add("ipnsHyperSphere", "G", ["p3", "#0"], "ISPH0")
    add("ipnsHyperSphere", "G", ["~", "#1"])
    add("ipnsHyperSphere", "G", ["p1", "#nan"])
    add("ipnsHyperSphere", "G", ["long", "#1"])
    add("gaDual", "ISPH", [], "OSPH")
    add("gaDual", "IHP", [], "OHP")

    # ---------------------------------------------------------------- encoders over every attitude grade
    enc_names = []
    for k in range(n + 1):
        a = f"A{k}"
        add("opnsDirection", "G", [a], f"OD{k}")
        add("opnsDirection", "G", [a, "#-2"])
        add("opnsFlat", "G", ["p1", a], f"OF{k}")
        add("opnsFlat", "G", ["p1", a, "#0.5"])
        add("opnsTangent", "G", ["p1", a], f"OT{k}")
        add("opnsRound", "G", ["p1", a, "#2.25"], f"OR{k}")
        add("opnsRound", "G", ["p1", a, "#-1.44"], f"ORI{k}")
        add("opnsRound", "G", ["p1", a, "#2.25", "#3"])
        add("ipnsDirection", "G", [a], f"ID{k}")
        add("ipnsFlat", "G", ["p1", a], f"IF{k}")
        add("ipnsFlat", "G", ["p1", a, "#-1.5"])
        add("ipnsFlatFromNormal", "G", ["#0.7", a], f"IFN{k}")
        add("ipnsTangent", "G", ["p1", a], f"IT{k}")
        add("ipnsTangent", "G", ["p1", a, "#2"])
        add("ipnsRound", "G", ["p1", a, "#2.25"], f"IR{k}")
        add("ipnsRound", "G", ["p1", a, "#-1.44"], f"IRI{k}")
        enc_names += [(f"OD{k}", "Opns"), (f"OF{k}", "Opns"), (f"OT{k}", "Opns"), (f"OR{k}", "Opns"),
                      (f"ORI{k}", "Opns"), (f"ID{k}", "Ipns"), (f"IF{k}", "Ipns"), (f"IFN{k}", "Ipns"),
                      (f"IT{k}", "Ipns"), (f"IR{k}", "Ipns"), (f"IRI{k}", "Ipns")]
    # invalid attitudes and centres
    add("opnsFlat", "G", ["short", "A1"], mode="e")
    add("opnsFlat", "G", ["long", "A1"])
    add("opnsTangent", "G", ["short", "A1"], mode="e")
    add("opnsRound", "G", ["short", "A1", "#1"], mode="e")
    add("ipnsFlat", "G", ["short", "A1"], mode="e")
    add("ipnsFlat", "G", ["short", f"A{n}"], mode="e")
    # attitudes of a Euclidean space of another dimension (NumPy slicing and broadcasting rules)
    add("pseudoscalar", "Esmall", ["#1.5"], "AS")
    add("pseudoscalar", "Ebig", ["#0.5"], "AB")
    add("vector", "Ebig", ["long"], "AB1")
    for a in ["AS", "AB", "AB1"]:
        add("opnsDirection", "G", [a], mode="e")
        add("opnsFlat", "G", ["p1", a], mode="e")
        add("opnsTangent", "G", ["p1", a], mode="e")
        add("ipnsFlatFromNormal", "G", ["#0.7", a], mode="e")
        add("euclideanSubspace", "G", [a], mode="e")
        add("ipnsFlat", "G", ["p1", a], mode="e")
        add("ipnsDirection", "G", [a], mode="e")
    # points
    add("opnsFlatFromPoints", "G", ["E", "p1", "p2"], "OFP2")
    add("opnsFlatFromPoints", "G", ["E", "p1", "p2", "p3"], "OFP3")
    add("opnsFlatFromPoints", "G", ["E", "p1"])
    add("opnsFlatFromPoints", "G", ["E"])
    add("ipnsFlatFromPoints", "G", ["E", "p1", "p2"], "IFP2")
    add("ipnsFlatFromPoints", "G", ["E", "p1", "p2", "p3"])
    add("opnsRealRound", "G", ["E", "p1", "p2", "p3"], "ORR3")
    add("opnsRealRound", "G", ["E", "p1", "p2"], "ORR2")
    add("opnsImaginaryRound", "G", ["E", "p1", "p2", "p3"], "OIR3")
    add("ipnsRealRound", "G", ["E", "p1", "p2", "p3"], "IRR3")
    add("ipnsImaginaryRound", "G", ["E", "p1", "p2"], "IIR2")
    if n >= 3:
        add("opnsRealRound", "G", ["E", "p1", "p2", "p3", "p4"], "ORR4")
    enc_names += [("EO", "Opns"), ("EI", "Opns"), ("EPS", "Opns"), ("PT1", "Ipns"), ("PT2", "Ipns"), ("PT0", "Opns"),
                  ("IHP", "Ipns"), ("IHP2", "Ipns"), ("SEED", "Opns"), ("ISPH", "Ipns"), ("ISPHI", "Ipns"),
                  ("ISPH0", "Ipns"), ("OSPH", "Opns"), ("OHP", "Opns"), ("OFP2", "Opns"), ("OFP3", "Opns"),
                  ("IFP2", "Ipns"), ("ORR3", "Opns"), ("ORR2", "Opns"), ("OIR3", "Opns"), ("IRR3", "Ipns"),
                  ("IIR2", "Ipns")]

    # ---------------------------------------------------------------- decoding batteries
    for name, p in enc_names:
        if name in env:
            battery(name, p)

    # explicit decoder errors and edge cases
    add("decodeIpnsHyperSphere", "G", ["IHP"])
    add("decodeIpnsHyperSphereCenter", "G", ["IHP"])
    add("decodeIpnsHyperSphereWeightAndCenter", "G", ["IHP"])
    add("decodeIpnsHyperSphereCenterAndSquaredRadius", "G", ["IHP"])
    add("decodeIpnsHyperSphereSquaredRadius", "G", ["IHP"])
    add("decodeIpnsHyperSphereWeight", "G", ["IHP"])
    add("decodeIpnsHyperPlane", "G", ["ISPH"])
    add("decodeIpnsHyperPlane", "G", ["OF1"])
    add("decodeOpnsRound", "G", ["OF1"])
    add("decodeOpnsRoundSquaredRadius", "G", ["OD1"])
    add("decodeOpnsFlat", "G", ["OD1"])
    add("decodeOpnsTangent", "G", ["OF0"])
    add("decodeIpnsTangent", "G", ["IF1"])
    add("decodeIpnsHyperPlaneCenter", "G", ["IHP", "short"])
    add("decodeFlatWeight", "G", ["OR1"])
    add("ipnsFlatContainsPoint", "G", ["IF1", "~"])
    add("ipnsFlatContainsPoint", "G", [f"IF{n}", "p2"])
    add("ipnsRoundContainsPoint", "G", ["ISPH", "p2"])
    add("ipnsFlatContainsPoint", "G", ["IHP2", "p1"])
    add("isSameOpnsFlat", "G", ["OF1", "OFP2"])
    add("isSameOpnsFlat", "G", ["OF1", "OF1", "!T"])
    add("isSameOpnsRound", "G", ["OR1", "ORI1"])
    add("isSameIpnsRound", "G", ["IR1", "IR1", "!F", "#1e-6"])
    # components
    add("decodeOpnsRound", "G", ["ORR3"], "C1")
    add(".Center", "C1")
    add(".SquaredRadius", "C1")
    add(".Kind", "C1")
    add("getVgaAttitude", "C1")
    add("getOpnsRoundBlade", "C1")
    add("getSupportingSimplexPoints", "C1")

    # ---------------------------------------------------------------- versors
    add("translation", "G", ["t"], "T")
    add("translation", "G", ["zero"])
    add("translation", "G", ["tiny"])
    add("translation", "G", ["short"], mode="e")
    add("translation", "G", ["long"])
    add("transversion", "G", ["t"], "K")
    add("transversion", "G", ["zero"])
    add("transversion", "G", ["short"], mode="e")
    add("scaling", "G", ["#2.5"], "S")
    add("scaling", "G", ["#1"])
    add("scaling", "G", ["#-1"])
    add("scaling", "G", ["#0"])
    add("scaling", "G", ["p1", "#0.5"], "SC")
    add("scaling", "G", ["p1", "#1"])
    add("scaling", "G", ["p1", "#-2"])
    add("scaling", "G", ["short", "#2"])
    add("scaling", "G", ["~", "#2"])
    add("scaling", "G", ["p1"], mode="e")
    add("scaling", "G", ["~"], mode="e")
    add("esim", "", ["simN1"], "ES1")
    add("esim", "", ["simN1", "#2"], "ES2")
    add("esim", "", ["simN1", "#-1.5"], "ES3")
    add("esim", "", ["simN0", "#-1"], "ES4")
    add("esim", "", ["simN0"], "ES5")
    add("esim", "", ["simN0", "#0"], "ES6")
    for es in ["ES1", "ES2", "ES3", "ES4", "ES5", "ES6"]:
        add("euclideanSimilitude", "G", [es])
    add("euclideanSimilitude", "G", ["~"])
    add("euclideanRotation", "G", ["R"], "RO")
    add("euclideanRotation", "G", ["Rbad"])
    add("pgaEuclideanRotation", "G", ["R"])
    add("originHyperPlaneReflection", "G", ["nv"])
    add("originHyperPlaneReflection", "G", ["~"])
    add("originHyperPlaneReflection", "G", ["long"])
    add("pgaOriginHyperPlaneReflection", "G", ["nraw"])
    add("sphericalInversion", "G", ["p1", "#2.25"], "INV")
    add("sphericalInversion", "G", ["p1", "#nan"])
    add("originReflection", "G", [], "OREF")
    add("circleReflection", "G", ["p1", "#2.25", "Hn", "#0.3"], "CREF")
    add("circleReflection", "G", ["p1", "#2.25", "L1", "#-0.3"])
    add("circleReflection", "G", ["p1", "#2.25", "Pl", "#0.3"])
    add("circleReflection", "G", ["p1", "#2.25", "Z0", "#0.3"])
    add("circleReflection", "G", ["~", "#2.25", "Hn", "#0.3"])
    add("circleReflection", "G", ["short", "#2.25", "Hn", "#0.3"])
    add("scaledRigidBodyMotion", "G", ["#1.5", "t", "Pl", "#0.4", "#0.7"], "SRB")
    add("scaledRigidBodyMotion", "G", ["#1", "zero", "Pl", "#0", "#0"])
    add("scaledRigidBodyMotion", "G", ["#1", "t", "Z0", "#0", "#0.7"])
    add("scaledRigidBodyMotion", "G", ["#-1", "t", "Pl", "#0.4", "#0.7"])
    add("scaledRigidBodyMotion", "G", ["#1.5", "short", "Pl", "#0.4", "#0.7"])
    add("scaledRigidBodyMotion", "G", ["#1.5", "t", "Pl", "#inf", "#0.7"])
    add("scaledRigidBodyMotion", "G", ["#1.5", "t", "L1", "#0.4", "#0.7"])
    add("scaledRigidBodyMotion", "G", ["#1.5", "~", "Pl", "#0.4", "#0.7"])
    add("pgaRigidBodyMotion", "G", ["t", "Pl", "#0.4", "#-0.7"])
    add("loxodromicTransformation", "G", ["p1", "p2", "#0.8"], "LOX")
    add("loxodromicTransformation", "G", ["p1", "p1", "#0.8"])
    add("loxodromicTransformation", "G", ["p1", "p2", "#0"])
    add("loxodromicTransformation", "G", ["p1", "p2", "#inf"])
    add("loxodromicTransformation", "G", ["p1", "long", "#0.8"])
    add("loxodromicTransformation", "G", ["nv", "#1.5", "#2"], "LOX2")
    add("loxodromicTransformation", "G", ["nv", "#0", "#1"])
    add("loxodromicTransformation", "G", ["nv", "#1.5", "#-2"])
    add("loxodromicTransformation", "G", ["zero", "#1.5", "#2"])
    add("loxodromicTransformation", "G", ["~", "#1.5", "#2"])
    add("loxodromicTransformation", "G", ["nv", "~", "#2"], mode="e")
    hn_normal = env["G"]._get_plane_unit_normal(env["Hn"])
    env["dHn"] = float(hn_normal @ env["p1"]) + 0.2
    rows_dhn = f"#{env['dHn']!r}"
    add("circularRotation", "G", ["p1", "#2.25", "Hn", rows_dhn, "#0.9"], "CROT")
    add("circularRotation", "G", ["p1", "#2.25", "Hn", "#100", "#0.9"])
    add("circularRotation", "G", ["p1", "#-2.25", "Hn", rows_dhn, "#0.9"])
    add("circularRotation", "G", ["p1", "#2.25", "Hn", rows_dhn, "#0"])
    add("circularRotation", "G", ["p1", "#1.5", "nraw", "#0.9"], "CROT2")
    add("circularRotation", "G", ["p1", "#0", "nraw", "#0.9"])
    add("circularRotation", "G", ["p1", "#1.5", "zero", "#0.9"])
    add("circularRotation", "G", ["p1", "#1.5", "nraw"])
    add("hyperPlaneReflection", "G", ["nv", "#0.7"], "HREF")
    add("hyperPlaneReflection", "G", ["long", "#0.7"])
    add("pgaHyperPlaneReflection", "G", ["nraw", "#-0.4"])
    add("pointReflection", "G", ["p1"], "PREF")
    add("pointReflection", "G", ["short"])
    add("pgaPointReflection", "G", ["p2"])
    add("translationFromPoints", "G", ["p1", "p2"])
    add("translationFromPoints", "G", ["p1", "short"])
    add("pgaTranslationFromPoints", "G", ["p2", "p1"])
    add("pgaTranslation", "G", ["t"])
    add("euclideanRotationFromPlaneAngle", "G", ["Pl", "#0.6"], "RPA")
    add("euclideanRotationFromPlaneAngle", "G", ["Pl", "#0"])
    add("euclideanRotationFromPlaneAngle", "G", ["L1", "#0.6"])
    add("euclideanRotationFromPlaneAngle", "G", ["~", "#0.6"])
    add("euclideanRotationFromPlaneAngle", "G", ["u", "v", "#0.6"], "RUV")
    add("euclideanRotationFromPlaneAngle", "G", ["u", "ucol", "#0.6"])
    add("euclideanRotationFromPlaneAngle", "G", ["zero", "v", "#0.6"])
    add("euclideanRotationFromPlaneAngle", "G", ["u", "v", "#0"])
    add("euclideanRotationFromPlaneAngle", "G", ["u", "short", "#0.6"])
    add("euclideanRotationFromPlaneAngle", "G", ["u"], mode="e")
    add("pgaEuclideanRotationFromPlaneAngle", "G", ["Pl", "#-0.6"])
    add("euclideanRotation2d", "G", ["#0.6"])
    add("euclideanRotation2d", "G", ["#0"])
    add("pgaEuclideanRotation2d", "G", ["#-1.2"])
    add("euclideanRotationAroundPoint2d", "G", ["p1", "#0.6"])
    add("pgaEuclideanRotationAroundPoint2d", "G", ["p2", "#2.6"])
    add("euclideanRotation3d", "G", ["ax", "#0.6"])
    add("euclideanRotation3d", "G", ["ax2", "#0.6"])
    add("euclideanRotation3d", "G", ["ax3", "#-2.1"])
    add("euclideanRotation3d", "G", ["axz", "#0.6"])
    add("euclideanRotation3d", "G", ["ax", "#0"])
    add("pgaEuclideanRotation3d", "G", ["ax", "#1.1"])
    add("euclideanRotationFromAxisAngle3d", "G", ["ax", "#0.6"])
    add("pgaEuclideanRotationFromAxisAngle3d", "G", ["ax2", "#0.6"])
    add("euclideanRotationAroundAxis3d", "G", ["dqt", "ax", "#0.6"])
    add("pgaEuclideanRotationAroundAxis3d", "G", ["dqt", "ax3", "#0.6"])
    add("screwMotion3d", "G", ["dqt", "ax", "#0.6", "#1.2"], "SCREW")
    add("screwMotion3d", "G", ["dqt", "ax", "#0", "#1.2"])
    add("screwMotion3d", "G", ["dqt", "ax", "#0.6", "#0"])
    add("screwMotion3d", "G", ["dqt", "ax", "#0", "#0"])
    add("pgaScrewMotion3d", "G", ["dqt", "ax2", "#0.6", "#1.2"])
    add("dq", "", ["dqr", "dqt"], "DQ")
    add("motorFromDualQuaternion3d", "G", ["DQ"], "MOT")
    add("pgaMotorFromDualQuaternion3d", "G", ["DQ"], mode="e")
    add("pgaLineReflection3d", "G", ["dqt", "ax"])
    add("euclideanRotationFromQuaternion3d", "G", ["q4"])
    add("euclideanRotationFromQuaternion3d", "G", ["q4id"])
    add("euclideanRotationFromQuaternion3d", "G", ["q4z"])
    add("euclideanRotationFromQuaternion3d", "G", ["ax"])
    add("pgaEuclideanRotationFromQuaternion3d", "G", ["q4"])
    add("pgaGlideReflection", "G", ["nv", "#0.7", "tperp"], "GLIDE")
    add("pgaGlideReflection", "G", ["nv", "#0.7", "zero"])
    add("pgaGlideReflection", "G", ["nv", "#0.7", "t"])
    add("pgaGlideReflection", "G", ["zero", "#0.7", "t"])
    add("pgaGlideReflection", "G", ["~", "#0.7", "t"])
    add("pgaMotorToAlignPlanes", "G", ["nv", "#0.3", "nv2", "#-0.5"], "ALIGN")
    add("pgaMotorToAlignPlanes", "G", ["nv", "#0.3", "negnv", "#0.5"])
    add("pgaMotorToAlignPlanes", "G", ["nraw", "#0.3", "nraw", "#0.5"])
    add("pgaMotorToAlignPlanes", "G", ["zero", "#0.3", "nv", "#0.5"])
    add("dilation", "G", ["#2", "p1"], "DIL")
    add("dilation", "G", ["#1", "p1"])
    add("dilation", "G", ["#-1", "p1"])
    add("dilation", "G", ["#2", "~"])
    add("dilation", "G", ["#2", "short"])
    # versor actions on blades
    for vname in ["T", "K", "S", "SC", "RO", "INV", "OREF", "CREF", "SRB", "LOX", "LOX2", "CROT", "CROT2", "HREF", "PREF",
                  "RPA", "RUV", "GLIDE", "ALIGN", "DIL", "SCREW", "MOT"]:
        if vname in env:
            add("mapSubspace", vname, ["PT2"])
            add("mapSubspace", vname, ["OR1"])
    add("compose", "T", ["RO"], "TR")
    add("mapSubspace", "TR", ["OF1"], "TRF")
    battery("TRF", "Opns")
    return rows, results


def main(path):
    out = {"names": obj_array([f"n{n}" for n in DIMS])}
    for n in DIMS:
        data, blades = build_data(n)
        env = env_for(n, data, blades)
        rows, res = table_for(n, env)
        out[f"n{n}"] = {
            "n": float(n),
            "blades": {k: {"Q": q, "w": w} for k, (q, w) in blades.items()},
            "data": data,
            "ops": np.array(rows, dtype=object),
            "res": obj_array(res),
        }
        errs = sum(1 for e in res if e["t"] == "e")
        print(f"n={n}: {len(rows)} operations ({errs} raise)")
    sio.savemat(path, out, oned_as="column", do_compression=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tests/data_canonical_cga.mat")
