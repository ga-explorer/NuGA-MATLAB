"""Reference data for tests/GeometryBasicsTest.m (nuga.geometry: vectors, enums, components, affine, PGA,
Witt CGA) against NuGApy.

Run with the NuGApy venv:
    ../.venv/bin/python -I tools/reference/gen_geometry_basics.py tests/data_geometry_basics.mat

Every case is an environment (a space ``SPACE`` plus numeric data) and a table of operations replayed in
order by both languages. A row is

    (save, pyop, mop, self, arg1..arg6, nout, mode)

* ``pyop``/``mop``: the Python and MATLAB operations: ``m:name`` (method of ``self``), ``p:name``
  (property), ``f:path`` (function / static method), ``c:path`` (constructor), ``x:name`` (special,
  implemented by hand on both sides). MATLAB names are derived mechanically from the Python names
  (lowerCamelCase methods, UpperCamelCase properties, private ``_foo`` -> Hidden ``foo``).
* ``save``: when not empty, the raw result is stored in the environment under this name, so later
  rows can use it (blades built by encoders, decoded components, similitudes, ...).
* Arguments: an environment name, ``#<number>``, ``%<integer>`` (a Python int), ``&KIND`` (a
  CGaBladeKind member), ``~`` (None / []), ``!T`` / ``!F`` (booleans),
  ``[a,b]`` (a list: Python list, MATLAB cell), ``*[a,b]`` (spread as separate arguments).
* ``mode``: '' compares, 'k' only keeps the result (no comparison), 'u' compares blades up to sign,
  'l' uses a looser tolerance (1e-8).

Results are encoded as

* blade      -> {t: 'b', g: grade, pl: weight * k x k minors of the basis (Pluecker coordinates)}
* similitude -> {t: 'n', v: similarity matrix} (an invariant: the normals are not unique)
* components -> {t: 'c', cls, kind, center, sq, isatt, sub: blade, att: blade}
* affine     -> {t: 'a', origin, lin: blade}
* number / array -> {t: 'n', v}; exact integers, booleans and enums -> {t: 'x', v}
* text -> {t: 's', v}; None -> {t: 'z'}; tuple -> {t: 't', items}; list of blades -> {t: 'l', items};
  list of vectors -> {t: 'n', v: the vectors as columns}; PolarAngle -> {t: 'n', v: radians};
  DualQuaternion -> {t: 't', items: [real, dual]}
* error -> {t: 'e', v: Python exception class name, msg}
"""
import itertools
import math
import sys

import numpy as np
import scipy.io as sio

import nuga.geometry._vectors as V
from nuga.geometry import (AffineSubspace, CanonicalCGaBladeComponents, CanonicalCGaGeometricSpace,
                           CGaBladeComponents, DualQuaternion, PGaGeometricSpace, PolarAngle,
                           WittCGaBladeComponents, WittCGaGeometricSpace)
from nuga.geometry import cga_components as CC
from nuga.geometry import pga as PG
from nuga.geometry.enums import CGaBladeKind
from nuga.similitudes.grassmann import GrassmannSimilitude
from nuga.spaces.canonical import CanonicalQuadraticSpace
from nuga.spaces.euclidean import EuclideanQuadraticSpace
from nuga.spaces.witt import WittQuadraticSpace
from nuga.subspaces.grassmann import GrassmannSubspace

rng = np.random.default_rng(20261209)

PY_PATHS = {
    "Vectors": V,
    "PGaGeometricSpace": PGaGeometricSpace,
    "PG": PG,
    "AffineSubspace": AffineSubspace,
    "CGaBladeComponents": CGaBladeComponents,
    "CanonicalCGaBladeComponents": CanonicalCGaBladeComponents,
    "WittCGaBladeComponents": WittCGaBladeComponents,
    "WittCGaGeometricSpace": WittCGaGeometricSpace,
    "CanonicalCGaGeometricSpace": CanonicalCGaGeometricSpace,
    "DualQuaternion": DualQuaternion,
    "PolarAngle": PolarAngle,
    "EuclideanQuadraticSpace": EuclideanQuadraticSpace,
    "WittQuadraticSpace": WittQuadraticSpace,
    "CanonicalQuadraticSpace": CanonicalQuadraticSpace,
}
M_PATHS = {
    "Vectors": "nuga.geometry.Vectors",
    "PGaGeometricSpace": "nuga.geometry.PGaGeometricSpace",
    "PG": "nuga.geometry.PGaGeometricSpace",
    "AffineSubspace": "nuga.geometry.AffineSubspace",
    "CGaBladeComponents": "nuga.geometry.CGaBladeComponents",
    "CanonicalCGaBladeComponents": "nuga.geometry.CanonicalCGaBladeComponents",
    "WittCGaBladeComponents": "nuga.geometry.WittCGaBladeComponents",
    "WittCGaGeometricSpace": "nuga.geometry.WittCGaGeometricSpace",
    "CanonicalCGaGeometricSpace": "nuga.geometry.CanonicalCGaGeometricSpace",
    "DualQuaternion": "nuga.geometry.DualQuaternion",
    "PolarAngle": "nuga.geometry.PolarAngle",
    "EuclideanQuadraticSpace": "nuga.EuclideanQuadraticSpace",
    "WittQuadraticSpace": "nuga.WittQuadraticSpace",
    "CanonicalQuadraticSpace": "nuga.CanonicalQuadraticSpace",
}


# ------------------------------------------------------------------ names

def camel(name: str) -> str:
    """Python snake_case -> MATLAB lowerCamelCase; a leading underscore (private) is dropped."""
    special = {"__str__": "toString", "__repr__": "repr"}
    if name in special:
        return special[name]
    parts = name.lstrip("_").split("_")
    return parts[0] + "".join(p[:1].upper() + p[1:] for p in parts[1:])


def upper_camel(name: str) -> str:
    c = camel(name)
    return c[:1].upper() + c[1:]


def mop_of(pyop: str) -> str:
    kind, name = pyop.split(":", 1)
    if kind == "m":
        return "m:" + camel(name)
    if kind == "p":
        return "p:" + upper_camel(name)
    if kind in ("f", "c"):
        cls, _, member = name.partition(".")
        path = M_PATHS[cls]
        return f"{kind}:{path}.{camel(member)}" if member else f"{kind}:{path}"
    return pyop


# ------------------------------------------------------------------ encoding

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
    if x is None:
        return {"t": "z"}
    if isinstance(x, GrassmannSubspace):
        return {"t": "b", "g": float(x.subspace_dimensions), "pl": x.weight * minors(x.basis_matrix)}
    if isinstance(x, GrassmannSimilitude):
        return {"t": "n", "v": np.array(x.get_similarity_matrix(), dtype=float)}
    if isinstance(x, CGaBladeComponents):
        return {"t": "c", "cls": type(x).__name__, "kind": float(x.kind.value), "center": np.array(x.center, dtype=float),
                "sq": float(x.squared_radius), "isatt": float(x._is_attitude), "sub": enc(x._subspace_base),
                "att": enc(x.get_vga_attitude())}
    if isinstance(x, AffineSubspace):
        return {"t": "a", "origin": np.array(x.origin, dtype=float), "lin": enc(x.linear_subspace_base)}
    if isinstance(x, PolarAngle):
        return {"t": "n", "v": float(x.radians_value)}
    if isinstance(x, DualQuaternion):
        return {"t": "t", "items": obj_array([enc(np.asarray(x.real, dtype=float)), enc(np.asarray(x.dual, dtype=float))])}
    if isinstance(x, CGaBladeKind):
        return {"t": "x", "v": float(x.value)}
    if isinstance(x, tuple):
        return {"t": "t", "items": obj_array([enc(y) for y in x])}
    if isinstance(x, list):
        if x and isinstance(x[0], GrassmannSubspace):
            return {"t": "l", "items": obj_array([enc(y) for y in x])}
        if x and isinstance(x[0], np.ndarray):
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


# ------------------------------------------------------------------ table runner

class Case:
    def __init__(self, name, kind, params, space):
        self.name, self.kind, self.params = name, kind, params
        self.env = {"SPACE": space}
        self.data = {}
        self.rows = []
        self.res = []

    def put(self, name, value):
        """Numeric data shared by both languages (vectors become columns)."""
        value = np.array(value, dtype=float)
        self.env[name] = value
        self.data[name] = value
        return name

    def resolve(self, a):
        if a is None or a == "":
            return None
        if a == "~":
            return None
        if a == "!T":
            return True
        if a == "!F":
            return False
        if a.startswith("#"):
            return float(a[1:])
        if a.startswith("%"):
            return int(a[1:])
        if a.startswith("&"):
            return CGaBladeKind[a[1:]]
        if a.startswith("["):
            return [self.env[p] for p in a[1:-1].split(",") if p]
        return self.env[a]

    def call(self, pyop, self_name, args):
        vals = []
        for a in args:
            if a.startswith("*["):
                vals.extend(self.env[p] for p in a[2:-1].split(",") if p)
            else:
                vals.append(self.resolve(a))
        kind, name = pyop.split(":", 1)
        obj = self.env[self_name] if self_name else None
        if kind == "m":
            return getattr(obj, name)(*vals)
        if kind == "p":
            return getattr(obj, name)
        if kind in ("f", "c"):
            cls, _, member = name.partition(".")
            target = PY_PATHS[cls]
            return getattr(target, member)(*vals) if member else target(*vals)
        if kind == "x":
            return SPECIAL[name](self, obj, vals)
        raise ValueError(pyop)

    def op(self, pyop, self_name="", *args, save="", nout=None, mode="", mop=None):
        args = [a for a in args]
        assert len(args) <= 6, pyop
        try:
            out = self.call(pyop, self_name, args)
            if save:
                self.env[save] = out
            e = {"t": "k"} if mode == "k" else enc(out)
            if nout is None:
                # a NamedTuple is one MATLAB struct (CGaGeometricSpaceCore convention)
                nout = len(out) if isinstance(out, tuple) and not hasattr(out, "_fields") else 1
        except Exception as ex:  # noqa: BLE001 - every exception is part of the reference
            e = {"t": "e", "v": type(ex).__name__, "msg": str(ex)}
            if e["msg"] == "Last 2 dimensions of the array must be square":
                # NuGApy 0.6.1 decodes a blade of the full grade n + 2 as a round up to this NumPy error; the port
                # names the cause.
                e = {"t": "e", "v": "RuntimeError", "msg": "A blade of grade n + 2 is the whole space, not a round."}
            if nout is None:
                nout = 1
            if save:
                print(f"note: {self.name}: {save} = {pyop}({self_name}, {args}) raised {type(ex).__name__}: {ex}")
        row = [save, pyop, mop or mop_of(pyop), self_name] + args + [""] * (6 - len(args)) + [str(nout), mode]
        self.rows.append(row)
        self.res.append(e)
        return save

    def to_mat(self):
        ops = np.empty((len(self.rows), 12), dtype=object)
        for i, r in enumerate(self.rows):
            for j, x in enumerate(r):
                ops[i, j] = x
        return {"kind": self.kind, "params": np.array(self.params, dtype=float), "data": self.data,
                "ops": ops, "res": obj_array(self.res)}


def _special_fill(case, obj, vals):
    k, idx0 = int(vals[0]), int(vals[1])
    local = np.zeros(k)
    CGaBladeComponents._fill_quasi_uniform_sphere_point(local, idx0)
    return local


def _special_inv_cdf(case, obj, vals):
    return np.array([CC._STD_NORMAL.inv_cdf(float(p)) for p in np.asarray(vals[0]).reshape(-1)])


def _special_axis_frame(case, obj, vals):
    return PG._axis_frame_3d(vals[0], vals[1])


SPECIAL = {"fillQuasi": _special_fill, "invCdf": _special_inv_cdf, "axisFrame": _special_axis_frame}


def orthonormal(n, k):
    if k == 0:
        return np.zeros((n, 0))
    q, _ = np.linalg.qr(rng.standard_normal((n, k)))
    return q


def rotation_matrix(n):
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def put_blade(case, space_name, name, n, k, weight):
    """A Euclidean blade built from an explicit orthonormal basis (identical bits in both languages)."""
    if k == 0:
        return case.op("m:scalar", space_name, f"#{weight!r}", save=name, mode="k")
    q = case.put(f"Q_{name}", orthonormal(n, k))
    return case.op("m:subspace", space_name, q, f"#{weight!r}", "!T", save=name, mode="k")


# ------------------------------------------------------------------ misc: vectors, angles, quaternions, normal inverse CDF

def misc_case():
    c = Case("misc", "none", [0.0], None)
    v3 = c.put("v3", [1.0, -2.0, 0.5])
    v2 = c.put("v2", [1.0, 2.0])
    q1 = c.put("q1", [0.9, 0.1, -0.3, 0.2])
    q2 = c.put("q2", [-0.4, 0.7, 0.25, 1.1])
    t3 = c.put("t3", [0.3, -1.2, 2.0])
    c.op("f:Vectors.vec", "", v3)
    c.op("f:Vectors.vec", "", v3, "%3")
    c.op("f:Vectors.vec", "", v2, "%3")
    c.op("f:Vectors.quaternion", "", q1)
    c.op("f:Vectors.quaternion", "", v3)
    c.op("f:Vectors.quaternion_multiply", "", q1, q2)
    c.op("f:Vectors.quaternion_multiply", "", q2, q1)
    c.op("f:Vectors.quaternion_conjugate", "", q2)
    c.op("f:Vectors.quaternion_rotation_matrix", "", q1)
    c.op("f:Vectors.quaternion_rotation_matrix", "", q2)
    c.op("f:Vectors.quaternion_rotation_matrix", "", v3)
    c.op("f:Vectors.angle", "", "#0.7", save="pa")
    c.op("f:Vectors.angle", "", "pa")
    c.op("c:PolarAngle", "", "#-2.5", save="pb")
    for p in ["cos_value", "sin_value", "cos", "sin", "radians_value"]:
        c.op(f"p:{p}", "pa")
        c.op(f"p:{p}", "pb")
    c.op("m:half_polar_angle", "pa")
    c.op("m:half_polar_angle", "pb")
    c.op("m:__repr__", "pa", mop="m:toString")
    c.op("m:__eq__", "pa", "pa", mop="m:eq")
    c.op("m:__eq__", "pa", "pb", mop="m:eq")
    c.op("f:DualQuaternion.from_rotation_translation", "", q1, t3, save="dq")
    c.op("f:DualQuaternion.from_translation_rotation", "", t3, q2, save="dq2")
    c.op("c:DualQuaternion", "", q1, q2, save="dq3")
    for d in ["dq", "dq2", "dq3"]:
        c.op("m:get_rotation", d)
        c.op("m:get_translation", d)
        c.op("p:real", d)
        c.op("p:dual", d)
    c.op("f:DualQuaternion.from_rotation_translation", "", q1, v2)
    ps = c.put("ps", [1e-300, 1e-100, 1e-20, 1.3e-11, 1e-11, 1e-12, 1e-6, 0.001, 0.0123, 0.07, 0.075, 0.07500000001,
                      0.2, 0.31, 0.5, 0.5000001, 0.62, 0.925, 0.9250001, 0.99, 0.999999, 1.0 - 1e-12, 1.0 - 1e-15])
    c.op("x:invCdf", "", ps, mop="x:invCdf")
    for p in [0.0, 1.0, -0.5, 1.5]:
        c.op("x:invCdf", "", c.put(f"pbad{int(p * 10) + 10}", [p]), mop="x:invCdf")
    for p in [1, 2, 3, 4, 7, 10, 13, 24, 89, 113]:
        c.op("f:CGaBladeComponents._next_prime", "", f"%{p}")
    for k in [1, 2, 4, 5, 7]:
        for idx in [0, 1, 2, 5, 17, 100]:
            c.op("x:fillQuasi", "", f"%{k}", f"%{idx}")
    return c


# ------------------------------------------------------------------ PGA

def pga_case(n):
    pga = PGaGeometricSpace.create(n)
    c = Case(f"pga{n}", "pga", [n], pga)
    c.op("p:euclidean_space_base", "SPACE", save="E", mode="k")
    c.op("p:galilean_space_base", "SPACE", save="G", mode="k")
    p1 = c.put("p1", rng.uniform(-2, 2, n))
    p2 = c.put("p2", rng.uniform(-2, 2, n))
    p3 = c.put("p3", rng.uniform(-2, 2, n))
    nrm = c.put("nrm", rng.uniform(-1, 1, n))
    nrm2 = c.put("nrm2", rng.uniform(-1, 1, n))
    d1 = c.put("d1", rng.uniform(-1, 1, n))
    bad = c.put("bad", np.ones(n + 1))
    zero = c.put("zero", np.zeros(n))
    for k in range(n + 1):
        put_blade(c, "E", f"A{k}", n, k, [1.5, -0.8, 2.0, 0.6][k])
    c.op("f:PGaGeometricSpace.create", "", f"%{n}", save="pgaB", mode="k")
    c.op("p:dimensions", "E")
    c.op("f:PGaGeometricSpace.create", "", "E", save="pgaC", mode="k")
    c.op("f:PGaGeometricSpace.create", "", "G", save="pgaD", mode="k")
    c.op("f:PGaGeometricSpace.create", "", "G", "E", save="pgaE", mode="k")
    c.op("c:PGaGeometricSpace", "", "G", "E", save="pgaF", mode="k")
    c.op("f:EuclideanQuadraticSpace.euclidean", "", f"%{n + 1}", save="Ebig", mode="k")
    c.op("c:PGaGeometricSpace", "", "G", "Ebig")
    c.op("f:CanonicalQuadraticSpace.euclidean", "", f"%{n + 1}", save="Gbad", mode="k")
    c.op("c:PGaGeometricSpace", "", "Gbad", "E")
    for s in ["pgaB", "pgaC", "pgaD", "pgaE", "pgaF"]:
        c.op("m:point", s, p1)
    c.op("m:e0", "SPACE")
    c.op("m:e0", "SPACE", "#2.5")
    for k in range(n + 1):
        c.op("m:euclidean_subspace", "SPACE", f"A{k}")
        c.op("m:euclidean_subspace", "SPACE", f"A{k}", "!T")
    c.op("m:point", "SPACE", p1, save="P1")
    c.op("m:point", "SPACE", p2, "#2.5", save="P2")
    c.op("m:point", "SPACE", bad)
    c.op("m:hyper_plane", "SPACE", nrm, "#0.7", save="H1")
    c.op("m:hyper_plane", "SPACE", nrm2, "#-1.3", "#0.5", save="H2")
    c.op("m:hyper_plane", "SPACE", bad, "#1.0")
    c.op("m:line", "SPACE", p1, d1, save="L1")
    c.op("m:line", "SPACE", p2, nrm, "#3.0")
    if n == 3:
        c.op("m:line_from_plucker", "SPACE", d1, nrm, save="L2")
        c.op("m:line_from_plucker", "SPACE", d1, nrm, "#2.0")
        c.op("m:line_from_plucker", "SPACE", zero, nrm)
    else:
        c.op("m:line_from_plucker", "SPACE", c.put("d3", [1.0, 2.0, 3.0]), c.put("m3", [0.0, 1.0, 0.0]))
    c.op("m:direction", "SPACE", d1, save="D1")
    c.op("m:direction", "SPACE", d1, "#-2.0")
    c.op("m:direction", "SPACE", bad)
    c.op("m:ideal_line", "SPACE", nrm)
    c.op("m:ideal_line", "SPACE", nrm, "#1.5")
    for k in range(n + 1):
        c.op("m:flat", "SPACE", p1, f"A{k}", save=f"F{k}")
        c.op("m:flat", "SPACE", p2, f"A{k}", "#-0.5")
    c.op("m:flat_from_points", "SPACE", "E", f"*[{p1}]")
    c.op("m:flat_from_points", "SPACE", "E", f"*[{p1},{p2}]")
    c.op("m:flat_from_points", "SPACE", "E", f"*[{p1},{p2},{p3}]")
    c.op("m:dual_point", "SPACE", p1)
    c.op("m:dual_point", "SPACE", p1, "#2.0")
    c.op("m:dual_hyper_plane", "SPACE", nrm, "#0.7")
    c.op("m:dual_hyper_plane", "SPACE", nrm, "#0.7", "#-1.5")
    c.op("m:dual_line", "SPACE", p1, d1)
    c.op("m:dual_line", "SPACE", p1, d1, "#2.0")
    c.op("m:dual_direction", "SPACE", d1)
    c.op("m:dual_direction", "SPACE", d1, "#0.25")
    c.op("m:dual_direction", "SPACE", bad)
    for k in range(n + 1):
        c.op("m:dual_flat", "SPACE", p1, f"A{k}")
    c.op("m:dual_flat", "SPACE", p1, "A1", "#3.0")
    # versors
    c.op("m:reflection", "SPACE", "H1", save="R1")
    c.op("m:reflection", "SPACE", "P1")
    c.op("m:reflection", "SPACE", "L1")
    c.op("m:translation", "SPACE", d1, save="T1")
    c.op("m:translation", "SPACE", zero)
    c.op("m:translation_from_points", "SPACE", p1, p2, save="T2")
    c.op("m:translation_from_points", "SPACE", p1, bad)
    c.op("m:hyper_plane_reflection", "SPACE", nrm, "#0.4")
    c.op("m:hyper_plane_reflection", "SPACE", bad, "#0.4")
    c.op("m:euclidean_rotation", "SPACE", c.put("Rot", rotation_matrix(n)), save="ER")
    c.op("m:euclidean_rotation", "SPACE", c.put("RotBad", np.eye(n + 1)))
    c.op("m:point_reflection", "SPACE", p1)
    c.op("m:point_reflection", "SPACE", bad)
    c.op("m:glide_reflection", "SPACE", c.put("gn", np.eye(n)[0]), "#0.3", c.put("gt", np.eye(n)[1] * 1.7))
    c.op("m:glide_reflection", "SPACE", "gn", "#0.3", zero)
    c.op("m:glide_reflection", "SPACE", "gn", "#0.3", "gn")
    c.op("m:glide_reflection", "SPACE", bad, "#0.3", "gn")
    na = c.put("na", np.eye(n)[0])
    nb = c.put("nb", np.eye(n)[1])
    c.op("m:motor_to_align_planes", "SPACE", na, "#0.5", nb, "#-0.25")
    c.op("m:motor_to_align_planes", "SPACE", na, "#0.5", c.put("nma", -np.eye(n)[0]), "#1.5")
    c.op("m:motor_to_align_planes", "SPACE", c.put("nq", np.ones(n) / math.sqrt(n)), "#1.0", nb, "#2.0")
    c.op("m:motor_to_align_planes", "SPACE", na, "#0.5", bad, "#1.5")
    c.op("m:_sim", "SPACE", c.put("simN", np.column_stack([np.r_[c.env[nrm], 0.3], np.r_[c.env[nrm2], -0.1]])))
    c.op("m:_identity", "SPACE")
    c.op("m:motor_interpolate", "SPACE", "T1", "T2", "#-0.1")
    c.op("m:motor_interpolate", "SPACE", "T1", "T2", "#1.2")
    c.op("m:motor_interpolate", "SPACE", "T1", "T2", "#0.3")
    c.op("m:motor_interpolate", "SPACE", "T1", "ER", "#0.6", mode="l")
    if n == 2:
        c.op("m:euclidean_rotation_around_point_2d", "SPACE", p1, "#0.8", save="RP")
        c.op("m:euclidean_rotation_around_point_2d", "SPACE", p1, "#0.0")
        c.op("c:PolarAngle", "", "#-1.1", save="pa")
        c.op("m:euclidean_rotation_around_point_2d", "SPACE", p2, "pa")
        c.op("m:euclidean_rotation_around_axis_3d", "SPACE", p1, p1, "#0.8")
        c.op("m:screw_motion_3d", "SPACE", p1, p1, "#0.8", "#1.0")
        c.op("m:euclidean_rotation_from_quaternion_3d", "SPACE", c.put("q", [0.9, 0.1, -0.3, 0.2]))
        c.op("m:motor_look_at_3d", "SPACE", p1, p2, p3)
        c.op("m:line_reflection_3d", "SPACE", p1, d1)
        c.op("m:motor_from_bivector", "SPACE", "P1")
        c.op("m:motor_from_bivector", "SPACE", "L1")
        c.op("m:bivector_from_motor", "SPACE", "RP")
        c.op("m:bivector_from_motor", "SPACE", "T1")
        c.op("m:motor_interpolate", "SPACE", "RP", "T2", "#0.4", mode="l")
    else:
        c.op("m:euclidean_rotation_around_point_2d", "SPACE", p1, "#0.8")
        axis = c.put("axis", [0.3, -0.5, 0.8])
        c.op("m:euclidean_rotation_around_axis_3d", "SPACE", p1, axis, "#0.8", save="RA")
        c.op("m:euclidean_rotation_around_axis_3d", "SPACE", p1, axis, "#0.0")
        c.op("m:euclidean_rotation_around_axis_3d", "SPACE", p1, zero, "#0.8")
        for ax in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.2, 0.9, -0.1], [-0.7, 0.1, 0.2]):
            c.op("m:euclidean_rotation_around_axis_3d", "SPACE", p2, c.put(f"ax{len(c.data)}", ax), "#1.3")
        c.op("c:PolarAngle", "", "#2.1", save="pa")
        c.op("m:euclidean_rotation_around_axis_3d", "SPACE", p2, axis, "pa")
        c.op("m:screw_motion_3d", "SPACE", p1, axis, "#0.8", "#1.5", save="SC")
        c.op("m:screw_motion_3d", "SPACE", p1, axis, "#0.8", "#0.0")
        c.op("m:screw_motion_3d", "SPACE", p1, axis, "#0.0", "#1.5")
        c.op("m:screw_motion_3d", "SPACE", p1, axis, "#0.0", "#0.0")
        c.op("m:screw_motion_3d", "SPACE", p1, zero, "#0.8", "#1.5")
        q = c.put("q", [0.9, 0.1, -0.3, 0.2])
        c.op("m:euclidean_rotation_from_quaternion_3d", "SPACE", q)
        c.op("m:euclidean_rotation_from_quaternion_3d", "SPACE", c.put("q0", np.zeros(4)))
        c.op("m:euclidean_rotation_from_quaternion_3d", "SPACE", p1)
        c.op("f:DualQuaternion.from_rotation_translation", "", q, p2, save="dq")
        c.op("m:motor_from_dual_quaternion_3d", "SPACE", "dq")
        c.op("m:motor_look_at_3d", "SPACE", p1, p2, axis)
        c.op("m:motor_look_at_3d", "SPACE", p1, p1, axis)
        c.op("m:motor_look_at_3d", "SPACE", zero, axis, axis)
        c.op("m:line_reflection_3d", "SPACE", p1, d1)
        c.op("m:line_reflection_3d", "SPACE", p1, zero)
        c.op("m:motor_from_bivector", "SPACE", "L1")
        c.op("m:motor_from_bivector", "SPACE", "P1")
        c.op("m:bivector_from_motor", "SPACE", "RA")
        c.op("m:bivector_from_motor", "SPACE", "T1")
        c.op("m:bivector_from_motor", "SPACE", "SC")
        c.op("m:motor_interpolate", "SPACE", "RA", "T2", "#0.4", mode="l")
        for ax in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.6, 0.6, -0.5], [0.0, 0.0, 0.0]):
            a = c.put(f"axf{len(c.data)}", ax)
            c.op("x:axisFrame", "", a, "#1e-12", nout=3, mop="x:axisFrame")
    # actions of some versors on blades
    for sname in ["R1", "T1", "ER"]:
        c.op("m:map_subspace", sname, "P1")
        c.op("m:map_subspace", sname, "H2")
    return c


# ------------------------------------------------------------------ affine subspaces

def affine_case(n):
    e = EuclideanQuadraticSpace.euclidean(n)
    c = Case(f"aff{n}", "euclidean", [n], e)
    pts_m = rng.uniform(-2, 2, (n, 5))
    pts = "[" + ",".join(c.put(f"pp{i}", pts_m[:, i]) for i in range(5)) + "]"
    o1 = c.put("o1", rng.uniform(-1, 1, n))
    o2 = c.put("o2", rng.uniform(-1, 1, n))
    x = c.put("x", rng.uniform(-2, 2, n))
    bad = c.put("bad", np.ones(n + 1))
    for k in range(n + 1):
        put_blade(c, "SPACE", f"B{k}", n, k, [1.0, 2.0, -1.5, 0.7, 1.2][k])
    # line through o1, and a line through o2 that meets it
    c.op("c:AffineSubspace", "", o1, "B1", save="La")
    dir2 = c.put("dir2", rng.uniform(-1, 1, n))
    c.op("m:vector", "SPACE", "dir2", save="V2", mode="k")
    hit = c.put("hit", c.env[o1] + 0.75 * c.env["Q_B1"][:, 0])
    c.op("c:AffineSubspace", "", hit, "V2", save="Lb")
    c.op("c:AffineSubspace", "", o2, "V2", save="Lc")
    c.op("c:AffineSubspace", "", o2, "B2", save="Pa")
    c.op("c:AffineSubspace", "", x, f"B{n - 1}", save="Hy")
    c.op("c:AffineSubspace", "", o2, "B0", save="Pt")
    c.op("c:AffineSubspace", "", x, f"B{n}", save="Full")
    c.op("c:AffineSubspace", "", bad, "B1")
    # the signs of the singular vectors (and so the fitted frame and orientation) depend on
    # LAPACK: compare the fits up to sign, then rebuild them from the Python frames so that
    # the frame-dependent rows (local coordinates, ...) are deterministic
    c.op("f:AffineSubspace.create_from_points", "", "SPACE", pts, "%2", save="FitRaw2", mode="u")
    c.op("f:AffineSubspace.create_from_points", "", "SPACE", pts, "%1", save="FitRaw1", mode="u")
    for k in (2, 1):
        raw = c.env[f"FitRaw{k}"]
        q = c.put(f"Q_Fit{k}", raw.linear_subspace_base.basis_matrix)
        org = c.put(f"o_Fit{k}", raw.origin)
        c.op("m:subspace", "SPACE", q, f"#{raw.linear_subspace_base.weight!r}", "!T", save=f"L_Fit{k}", mode="k")
        c.op("c:AffineSubspace", "", org, f"L_Fit{k}", save=f"Fit{k}")
    c.op("f:AffineSubspace.create_from_points", "", "SPACE", "[pp0]", "%2")
    c.op("f:AffineSubspace.create_from_points", "", "SPACE", "[]", "%1")
    names = ["La", "Lb", "Lc", "Pa", "Hy", "Pt", "Full", "Fit2", "Fit1"]
    for a in names:
        c.op("p:origin", a)
        c.op("p:linear_subspace_base", a)
        c.op("p:ambient_dimension", a)
        c.op("p:subspace_dimension", a)
        c.op("m:__repr__", a, mop="m:toString")
        c.op("m:to_local_coordinates", a, x)
        c.op("m:project", a, x)
        c.op("m:distance_to", a, x)
        c.op("m:contains", a, x)
        c.op("m:contains", a, "o1")
        c.op("m:translate", a, o2)
        c.op("m:transform", a, c.put(f"R_{a}", rotation_matrix(n)), o1)
        c.op("m:hodge_dual", a)
    c.op("p:dimensions", c.op("p:base_space_base", "La", save="bsb", mode="k"))
    for a in ["La", "Pa", "Fit2"]:
        k = int(c.env[a].subspace_dimension)
        loc = c.put(f"loc_{a}", rng.uniform(-1, 1, k))
        c.op("m:to_global_coordinates", a, loc)
        c.op("m:project_clamped", a, x, c.put(f"lo_{a}", -0.3 * np.ones(k)), c.put(f"hi_{a}", 0.2 * np.ones(k)))
        c.op("m:to_global_coordinates", a, bad)
    pairs = [("La", "Lb"), ("La", "Lc"), ("Lb", "Lc"), ("La", "Pa"), ("Pa", "Hy"), ("Hy", "La"), ("Pt", "Pa"),
             ("Pt", "Pt"), ("Fit2", "Fit1"), ("Full", "Pa"), ("La", "La")]
    for a, b in pairs:
        c.op("m:distance_to", a, b)
        c.op("m:contains", a, b)
        c.op("m:intersection", a, b, mode="u")   # meet orientation comes from SVD singular vectors
        c.op("m:join", a, b)
        c.op("m:is_parallel_to", a, b)
        c.op("m:is_parallel_to", a, b, "#0.5")
        c.op("m:is_orthogonal_to", a, b)
        c.op("m:is_orthogonal_to", a, b, "#1.5")
    return c


# ------------------------------------------------------------------ CGA (Witt; the canonical case covers the components)

ATT_WEIGHTS = [1.5, -0.8, 2.0, 0.6, -1.25]


def cga_env(c, n):
    c.op("p:euclidean_space_base", "SPACE", save="E", mode="k")
    c.op("p:minkowski_space_base", "SPACE", save="M", mode="k")
    pts = {}
    for i in range(1, 5):
        pts[i] = c.put(f"p{i}", rng.uniform(-2, 2, n))
    c.put("cen", rng.uniform(-1.5, 1.5, n))
    c.put("cen2", rng.uniform(-1.5, 1.5, n))
    c.put("probe", rng.uniform(-2, 2, n))
    c.put("nrm", rng.uniform(-1, 1, n))
    c.put("unrm", c.env["nrm"] / np.linalg.norm(c.env["nrm"]))
    c.put("tv", rng.uniform(-1, 1, n))
    c.put("zero", np.zeros(n))
    c.put("bad", np.ones(n + 1))
    for k in range(n + 1):
        put_blade(c, "E", f"A{k}", n, k, ATT_WEIGHTS[k])
    return pts


def cga_encoders(c, n):
    """Encoders: one blade per kind, encoding and attitude grade."""
    c.op("m:point", "SPACE", "p1", save="pt")
    c.op("m:point", "SPACE", "p2", "#2.5", save="ptw")
    c.op("m:point", "SPACE", "bad")
    c.op("m:ipns_hyper_sphere", "SPACE", "cen", "#2.0", save="hs")
    c.op("m:ipns_hyper_sphere", "SPACE", "cen2", "#-1.5", "#0.5", save="hsi")
    c.op("m:ipns_hyper_sphere", "SPACE", "cen", "#0.0", save="hs0")
    c.op("m:ipns_hyper_sphere", "SPACE", "bad", "#1.0")
    c.op("m:ipns_hyper_sphere", "SPACE", "cen", "#inf")
    c.op("m:ipns_hyper_plane", "SPACE", "nrm", "#0.7", save="hp")
    c.op("m:ipns_hyper_plane", "SPACE", "unrm", "#-1.2", "#2.0", save="hpw")
    c.op("m:ipns_hyper_plane", "SPACE", "bad", "#0.7")
    c.op("m:ipns_hyper_plane", "SPACE", "nrm", "#nan")
    c.op("m:opns_round_seed", "SPACE", "cen", "#1.3", save="seed")
    c.op("m:opns_round_seed", "SPACE", "cen", "#1.3", "#-2.0")
    c.op("m:opns_round_seed", "SPACE", "bad", "#1.3")
    c.op("m:eo", "SPACE")
    c.op("m:eo", "SPACE", "#2.0")
    c.op("m:ei", "SPACE")
    c.op("m:ei", "SPACE", "#-0.5")
    c.op("m:euclidean_pseudoscalar", "SPACE")
    c.op("m:euclidean_pseudoscalar", "SPACE", "#3.0")
    for k in range(n + 1):
        a = f"A{k}"
        c.op("m:euclidean_subspace", "SPACE", a, save=f"es{k}")
        c.op("m:euclidean_subspace", "SPACE", a, "!T")
        c.op("m:get_cga_euclidean_part", "SPACE", f"es{k}")
        c.op("m:opns_direction", "SPACE", a, save=f"od{k}")
        c.op("m:opns_direction", "SPACE", a, "#-2.0")
        c.op("m:opns_flat", "SPACE", "cen", a, save=f"of{k}")
        c.op("m:opns_flat", "SPACE", "cen2", a, "#0.5")
        c.op("m:opns_tangent", "SPACE", "cen", a, save=f"ot{k}")
        c.op("m:opns_tangent", "SPACE", "cen2", a, "#3.0")
        c.op("m:opns_round", "SPACE", "cen", a, "#1.7", save=f"or{k}")
        c.op("m:opns_round", "SPACE", "cen2", a, "#-0.8", save=f"ori{k}")
        c.op("m:opns_round", "SPACE", "cen2", a, "#2.2", "#-1.5")
        c.op("m:ipns_direction", "SPACE", a, save=f"id{k}")
        c.op("m:ipns_direction", "SPACE", a, "#0.5")
        c.op("m:ipns_flat", "SPACE", "cen", a, save=f"if{k}")
        c.op("m:ipns_flat", "SPACE", "cen2", a, "#2.0")
        c.op("m:ipns_tangent", "SPACE", "cen", a, save=f"it{k}")
        c.op("m:ipns_tangent", "SPACE", "cen2", a, "#-1.0")
        c.op("m:ipns_round", "SPACE", "cen", a, "#1.7", save=f"ir{k}")
        c.op("m:ipns_round", "SPACE", "cen2", a, "#-0.8", save=f"iri{k}")
        c.op("m:ipns_round", "SPACE", "cen2", a, "#2.2", "#1.5")
        c.op("m:ipns_flat_from_normal", "SPACE", "#0.6", a, save=f"ifn{k}")
        c.op("m:ipns_flat_from_normal", "SPACE", "#-0.6", a, "#2.0")
    pts_all = [f"p{i}" for i in range(1, n + 2) if i <= 4]
    for m in range(1, len(pts_all) + 1):
        sel = ",".join(pts_all[:m])
        c.op("m:opns_flat_from_points", "SPACE", "E", f"*[{sel}]")
        c.op("m:ipns_flat_from_points", "SPACE", "E", f"*[{sel}]")
        c.op("m:opns_real_round", "SPACE", "E", f"*[{sel}]")
        c.op("m:opns_imaginary_round", "SPACE", "E", f"*[{sel}]")
        c.op("m:ipns_real_round", "SPACE", "E", f"*[{sel}]")
        c.op("m:ipns_imaginary_round", "SPACE", "E", f"*[{sel}]")


PREDICATES = ["is_direction", "is_flat", "is_tangent", "is_point_or_hyper_sphere", "is_round", "is_round_or_tangent",
              "is_opns_direction", "is_opns_hyper_plane", "is_opns_flat", "is_opns_tangent", "is_opns_hyper_sphere",
              "is_opns_point_or_hyper_sphere", "is_opns_round", "is_opns_round_or_tangent", "is_ipns_direction",
              "is_ipns_hyper_plane", "is_ipns_flat", "is_ipns_tangent", "is_ipns_hyper_sphere",
              "is_ipns_point_or_hyper_sphere", "is_ipns_round", "is_ipns_round_or_tangent", "is_hyper_plane",
              "get_opns_blade_kind", "get_ipns_blade_kind", "get_blade_kind"]


def blade_names(n):
    names = ["pt", "ptw", "hs", "hsi", "hs0", "hp", "hpw", "seed"]
    for k in range(n + 1):
        names += [f"od{k}", f"of{k}", f"ot{k}", f"or{k}", f"ori{k}", f"id{k}", f"if{k}", f"it{k}", f"ir{k}", f"iri{k}", f"ifn{k}"]
    return names


def cga_decoders(c, n):
    S = "SPACE"
    # generic decoders on every blade
    for b in blade_names(n):
        for p in PREDICATES:
            c.op(f"m:{p}", S, b)
        for f in ["decode_blade_weight", "normalize_blade", "decode_direction_weight", "decode_tangent_weight",
                  "decode_round_weight", "decode_flat_weight", "normalize_direction", "normalize_flat",
                  "normalize_tangent", "normalize_round"]:
            c.op(f"m:{f}", S, b, mode="l")
    opns_kind = {"od": "direction", "of": "flat", "ot": "tangent", "or": "round", "ori": "round"}
    ipns_kind = {"id": "direction", "if": "flat", "it": "tangent", "ir": "round", "iri": "round", "ifn": "flat"}
    for enc_name, kinds in (("opns", opns_kind), ("ipns", ipns_kind)):
        for prefix, kind in kinds.items():
            for k in range(n + 1):
                b = f"{prefix}{k}"
                decode_one(c, n, enc_name, kind, b, k)
    # hyperplanes and hyperspheres
    for b in ["hp", "hpw", f"if{n - 1}"]:
        decode_hyper_plane(c, "ipns", b)
    for b in [f"of{n - 1}"]:
        decode_hyper_plane(c, "opns", b)
    for b in ["hs", "hsi", "hs0", "pt", "ptw", f"ir{n}"]:
        decode_hyper_sphere(c, "ipns", b)
    for b in [f"or{n}", f"ori{n}"]:
        decode_hyper_sphere(c, "opns", b)
    c.op("m:decode_vga_direction", S, "es1")
    c.op("m:decode_vga_direction", S, f"es{n}")


def decode_one(c, n, enc_name, kind, b, k):
    S = "SPACE"
    e = enc_name
    sv = f"C_{b}"
    c.op(f"m:decode_{e}_{kind}", S, b, save=sv if kind != "flat" else "", mode="l")
    c.op(f"m:decode_{e}_blade", S, b, mode="l")
    c.op(f"m:decode_{e}_blade_weight", S, b, mode="l")
    c.op(f"m:decode_{e}_blade_center", S, b, mode="l")
    c.op(f"m:decode_{e}_blade_squared_radius", S, b, mode="l")
    for part in ["cga_attitude", "vga_attitude", "cga_normal", "vga_normal"]:
        c.op(f"m:decode_{e}_{kind}_{part}", S, b, mode="l")
        c.op(f"m:decode_{e}_blade_{part}", S, b, mode="l")
    c.op(f"m:decode_{e}_{kind}_weight", S, b, mode="l")
    c.op(f"m:normalize_{e}_{kind}", S, b, mode="l")
    c.op(f"m:normalize_{e}_blade", S, b, mode="l")
    c.op(f"m:is_same_{e}_{kind}", S, b, b)
    c.op(f"m:is_same_{e}_blade", S, b, b, "!T")
    c.op(f"m:is_same_{e}_{kind}", S, b, b, "!F", "#1e-9")
    c.op(f"m:is_same_{e}_{kind}", S, b, f"{'or' if kind != 'round' else 'of'}{k}")
    if kind == "direction":
        c.op(f"m:{e}_direction_to_flat", S, b, "cen2", mode="l")
        c.op(f"m:{e}_direction_to_tangent", S, b, "cen2", mode="l")
        c.op(f"m:{e}_direction_to_round", S, b, "cen2", "#0.9", mode="l")
    elif kind == "flat":
        c.op(f"m:decode_{e}_flat", S, b, save=sv, mode="l")
        c.op(f"m:decode_{e}_flat", S, b, "probe", mode="l")
        c.op(f"m:decode_{e}_flat_center", S, b, mode="l")
        c.op(f"m:decode_{e}_flat_center", S, b, "probe", mode="l")
        c.op(f"m:decode_{e}_blade_center", S, b, "probe", mode="l")
        c.op(f"m:decode_{e}_blade", S, b, "probe", mode="l")
        c.op(f"m:decode_{e}_flat_simplex_points", S, b, mode="l")
        c.op(f"m:{e}_flat_contains_point", S, b, "cen")
        c.op(f"m:{e}_flat_contains_point", S, b, "probe")
        c.op(f"m:{e}_flat_distance_to_point", S, b, "probe", mode="l")
        c.op(f"m:{e}_flat_to_direction", S, b, mode="l")
        c.op(f"m:{e}_flat_to_tangent", S, b, mode="l")
        c.op(f"m:{e}_flat_to_tangent", S, b, "probe", mode="l")
        c.op(f"m:{e}_flat_to_round", S, b, "#0.5", mode="l")
        c.op(f"m:{e}_flat_to_round", S, b, "#0.5", "probe", mode="l")
    elif kind == "tangent":
        c.op(f"m:decode_{e}_tangent_center", S, b, mode="l")
        c.op(f"m:{e}_tangent_distance_to_point", S, b, "probe", mode="l")
        c.op(f"m:{e}_tangent_to_direction", S, b, mode="l")
        c.op(f"m:{e}_tangent_to_flat", S, b, mode="l")
        c.op(f"m:{e}_tangent_to_round", S, b, "#0.75", mode="l")
    elif kind == "round":
        c.op(f"m:decode_{e}_round_center", S, b, mode="l")
        c.op(f"m:decode_{e}_round_squared_radius", S, b, mode="l")
        c.op(f"m:decode_{e}_round_center_and_squared_radius", S, b, mode="l")
        c.op(f"m:decode_{e}_round_simplex_points", S, b, mode="l")
        c.op(f"m:{e}_round_contains_point", S, b, "cen")
        c.op(f"m:{e}_round_contains_point", S, b, "probe")
        c.op(f"m:{e}_round_distance_to_point", S, b, "probe", mode="l")
        c.op(f"m:{e}_round_to_direction", S, b, mode="l")
        c.op(f"m:{e}_round_to_flat", S, b, mode="l")
        c.op(f"m:{e}_round_to_tangent", S, b, mode="l")


def decode_hyper_plane(c, e, b):
    S = "SPACE"
    c.op(f"m:decode_{e}_hyper_plane", S, b, mode="l")
    c.op(f"m:decode_{e}_hyper_plane", S, b, "probe", mode="l")
    c.op(f"m:decode_{e}_hyper_plane_center", S, b, mode="l")
    c.op(f"m:decode_{e}_hyper_plane_center", S, b, "probe", mode="l")
    c.op(f"m:decode_{e}_hyper_plane_weight", S, b, mode="l")
    for part in ["cga_attitude", "vga_attitude", "cga_normal", "vga_normal"]:
        c.op(f"m:decode_{e}_hyper_plane_{part}", S, b, mode="l")


def decode_hyper_sphere(c, e, b):
    S = "SPACE"
    c.op(f"m:decode_{e}_hyper_sphere", S, b, mode="l")
    c.op(f"m:decode_{e}_hyper_sphere_center", S, b, mode="l")
    c.op(f"m:decode_{e}_hyper_sphere_squared_radius", S, b, mode="l")
    c.op(f"m:decode_{e}_hyper_sphere_weight", S, b, mode="l")
    c.op(f"m:decode_{e}_hyper_sphere_weight_and_center", S, b, mode="l")
    c.op(f"m:decode_{e}_hyper_sphere_center_and_squared_radius", S, b, mode="l")
    for part in ["cga_attitude", "vga_attitude", "cga_normal", "vga_normal"]:
        c.op(f"m:decode_{e}_hyper_sphere_{part}", S, b, mode="l")


def components_ops(c, n, cls_name):
    """Every member of CGaBladeComponents on decoded components."""
    comps = [x for x in c.env if x.startswith("C_") and isinstance(c.env[x], CGaBladeComponents)]
    props = ["kind", "center", "squared_radius", "signed_radius", "real_radius", "is_direction", "is_flat",
             "is_tangent", "is_round", "is_real_round", "is_imaginary_round"]
    for x in comps:
        for p in props:
            c.op(f"p:{p}", x, mode="l")
        c.op("p:dimensions", c.op("p:euclidean_space_base", x, save="tmpE", mode="k"))
        c.op("p:dimensions", c.op("p:minkowski_space_base", x, save="tmpM", mode="k"))
        c.op("p:zero", c.op("p:tolerances", x, save="tmpT", mode="k"))
        c.op("p:euclidean_space_base", c.op("p:cga_space", x, save="tmpS", mode="k"), save="tmpSE", mode="k")
        c.op("p:dimensions", "tmpSE")
        c.op("m:is_valid", x)
        c.op("m:get_weight", x, mode="l")
        c.op("m:normalize", x, mode="l")
        for f in ["get_vga_attitude", "get_cga_attitude", "get_vga_normal", "get_cga_normal"]:
            c.op(f"m:{f}", x, mode="l")
            c.op(f"m:{f}", x, "!T", mode="l")
        for f in ["get_opns_direction_blade", "get_opns_tangent_blade", "get_opns_flat_blade", "get_opns_round_blade",
                  "get_ipns_direction_blade", "get_ipns_tangent_blade", "get_ipns_flat_blade", "get_ipns_round_blade"]:
            c.op(f"m:{f}", x, mode="l")
        c.op("m:get_opns_round_blade", x, "#1.1", mode="l")
        c.op("m:get_ipns_round_blade", x, "#-1.1", mode="l")
        c.op("m:get_point_pair_endpoints", x, mode="l", nout=2)
        c.op("m:get_supporting_simplex_points", x, mode="l")
        c.op("m:get_supporting_simplex_points", x, "#2.0", mode="l")
        c.op("m:get_supporting_simplex_points", x, "#inf")
        for m in [1, 2, 3, 4, 5, 7]:
            c.op("m:get_supporting_points", x, f"%{m}", mode="l")
        c.op("m:get_supporting_points", x, "%6", "#0.5", mode="l")
        c.op("m:get_supporting_points", x, "%0")
        c.op("m:get_supporting_points", x, "%3", "#nan")
        c.op("m:__str__", x, mode="l")
        c.op("m:__repr__", x, mode="l")
    # comparisons between components
    pairs = list(zip(comps, comps[1:] + comps[:1]))[:12] + [(x, x) for x in comps[:6]]
    for a, b in pairs:
        c.op("m:is_same_as", a, b)
        c.op("m:is_same_as", a, b, "#1e-9")
        c.op("m:is_same_as", a, b, "!T", "#1e-9")
        c.op("m:is_same_as_unoriented", a, b)
        c.op("m:is_same_as_unoriented", a, b, "!T")
        c.op("m:is_attitude_same_as", a, "A1")
        c.op("m:is_attitude_same_as", a, "A2" if n >= 2 else "A1", "!T")
    c.op("m:is_attitude_same_as", comps[0], "~")
    # factories of the three classes
    for cls in ["CGaBladeComponents", cls_name]:
        c.op(f"f:{cls}.direction_from_attitude", "", "SPACE", "A1", save=f"F1_{cls}")
        c.op(f"f:{cls}.direction_from_normal", "", "SPACE", "A1")
        c.op(f"f:{cls}.flat_from_attitude", "", "SPACE", "A1", "cen")
        c.op(f"f:{cls}.flat_from_normal", "", "SPACE", "A1", "cen")
        c.op(f"f:{cls}.tangent_from_attitude", "", "SPACE", "A1", "cen")
        c.op(f"f:{cls}.tangent_from_normal", "", "SPACE", "A1", "cen")
        c.op(f"f:{cls}.round_from_attitude", "", "SPACE", "A1", "cen", "#2.5", save=f"F2_{cls}")
        c.op(f"f:{cls}.round_from_normal", "", "SPACE", "A1", "cen", "#-2.5")
        c.op("m:normalize", f"F2_{cls}")
        c.op("m:__repr__", f"F2_{cls}")
    c.op(f"c:{cls_name}", "", "SPACE", "&ROUND", "A1", "!T", "cen", "#1.5", save="Craw")
    c.op("m:is_valid", "Craw")
    c.op(f"c:{cls_name}", "", "SPACE", "&FLAT", "A1", "!T", "cen", "#1.5", save="Cbad")
    c.op("m:is_valid", "Cbad")
    c.op(f"c:{cls_name}", "", "SPACE", "&ROUND", "A1", "!T", "cen", "#inf", save="Cinf")
    c.op("m:is_valid", "Cinf")
    c.op("m:get_point_pair_endpoints", "Craw", nout=2)
    c.op(f"c:{cls_name}", "", "SPACE", "&ROUND", "A1", "!T", "cen", "#-1.5", save="Cimg")
    c.op("m:get_point_pair_endpoints", "Cimg", nout=2)
    c.op(f"c:{cls_name}", "", "SPACE", "&TANGENT", "A1", "!F", "cen", "#0.0", save="Ctan")
    c.op("m:get_point_pair_endpoints", "Ctan", nout=2)
    c.op(f"c:{cls_name}", "", "SPACE", "&UNDEFINED", "A2" if n >= 2 else "A1", "!F", "cen", "#0.0", save="Cund")
    c.op("m:__str__", "Cund")
    c.op("m:is_valid", "Cund")


def cga_transforms(c, n):
    S = "SPACE"
    c.op("m:translation", S, "tv", save="Tr")
    c.op("m:translation", S, "zero")
    c.op("m:transversion", S, "tv")
    c.op("m:transversion", S, "zero")
    c.op("m:scaling", S, "#2.0", save="Sc")
    c.op("m:scaling", S, "#1.0")
    c.op("m:scaling", S, "#-1.0")
    c.op("m:scaling", S, "cen", "#2.0")
    c.op("m:scaling", S, "cen", "#1.0")
    c.op("m:scaling", S, "cen", "#-2.0")
    c.op("m:scaling", S, "bad", "#2.0")
    rot = c.put("Rot", rotation_matrix(n))
    c.op("m:euclidean_rotation", S, rot, save="ER")
    c.op("m:euclidean_rotation", S, c.put("RotBad", np.eye(n + 1)))
    c.put("EN", rng.standard_normal((n, 2)))
    for s in [1.0, 2.0, -1.5, -1.0, 0.0]:
        name = c.op("m:similitude", "E", "EN", f"#{s}", save=f"ES{len(c.data)}_{int(s * 10) + 100}", mode="k")
        c.op("m:euclidean_similitude", S, name)
    c.op("m:similitude", "E", c.put("EN0", np.zeros((n, 0))), "#1.0", save="ESid", mode="k")
    c.op("m:euclidean_similitude", S, "ESid")
    c.op("m:origin_hyper_plane_reflection", S, "nrm")
    c.op("m:origin_hyper_plane_reflection", S, "bad")
    c.op("m:spherical_inversion", S, "cen", "#2.0")
    c.op("m:origin_reflection", S)
    c.op("m:hyper_plane_reflection", S, "nrm", "#0.7")
    c.op("m:hyper_plane_reflection", S, "bad", "#0.7")
    c.op("m:point_reflection", S, "p1")
    c.op("m:point_reflection", S, "bad")
    c.op("m:translation_from_points", S, "p1", "p2")
    c.op("m:translation_from_points", S, "p1", "bad")
    c.op("m:dilation", S, "#1.5", "cen", save="Di")
    c.op("m:dilation", S, "#1.0", "cen")
    c.op("m:dilation", S, "#-1.5", "cen")
    c.op("m:dilation", S, "#1.5", "bad")
    c.op("m:loxodromic_transformation", S, "p1", "p2", "#0.7")
    c.op("m:loxodromic_transformation", S, "p1", "p2", "#0.0")
    c.op("m:loxodromic_transformation", S, "p1", "p1", "#0.7")
    c.op("m:loxodromic_transformation", S, "p1", "bad", "#0.7")
    c.op("m:loxodromic_transformation", S, "unrm", "#1.2", "#1.5")
    c.op("m:loxodromic_transformation", S, "unrm", "#0.0", "#1.5")
    c.op("m:loxodromic_transformation", S, "unrm", "#1.2", "#1.0")
    c.op("m:loxodromic_transformation", S, "zero", "#1.2", "#1.5")
    c.op("m:loxodromic_transformation", S, "unrm", "#1.2", "#-1.5")
    c.op("m:musical_isomorphism", S)
    c.op("m:musical_isomorphism_matrix", S)
    c.op("m:pga_translation", S, "tv")
    c.op("m:pga_translation_from_points", S, "p1", "p2")
    c.op("m:pga_translation_from_points", S, "p1", "bad")
    c.op("m:pga_hyper_plane_reflection", S, "nrm", "#0.7")
    c.op("m:pga_origin_hyper_plane_reflection", S, "nrm")
    c.op("m:pga_point_reflection", S, "p1")
    c.op("m:pga_euclidean_rotation", S, rot)
    gn = c.put("gn", np.eye(n)[0] * 2.0)
    c.op("m:pga_glide_reflection", S, gn, "#0.3", c.put("gt", np.eye(n)[1] * 1.7))
    c.op("m:pga_glide_reflection", S, gn, "#0.3", "zero")
    c.op("m:pga_glide_reflection", S, gn, "#0.3", gn)
    c.op("m:pga_glide_reflection", S, "zero", "#0.3", "gt")
    c.op("m:pga_glide_reflection", S, "bad", "#0.3", "gt")
    c.op("m:pga_motor_to_align_planes", S, gn, "#0.5", c.put("nb", np.eye(n)[1] * 0.5), "#-0.25")
    c.op("m:pga_motor_to_align_planes", S, gn, "#0.5", c.put("nma", -np.eye(n)[0]), "#1.5")
    c.op("m:pga_motor_to_align_planes", S, "nrm", "#1.0", "nb", "#2.0")
    c.op("m:pga_motor_to_align_planes", S, "zero", "#1.0", "nb", "#2.0")
    c.op("m:pga_motor_to_align_planes", S, "bad", "#1.0", "nb", "#2.0")
    c.op("c:PolarAngle", "", "#1.1", save="pa")
    if n >= 2:
        plane = "A2"
        c.op("m:euclidean_rotation_from_plane_angle", S, plane, "#0.5", save="RPl")
        c.op("m:euclidean_rotation_from_plane_angle", S, plane, "pa")
        c.op("m:euclidean_rotation_from_plane_angle", S, plane, "#0.0")
        c.op("m:euclidean_rotation_from_plane_angle", S, "A1", "#0.5")
        c.op("m:euclidean_rotation_from_plane_angle", S, "p1", "p2", "#0.5")
        c.op("m:euclidean_rotation_from_plane_angle", S, "p1", "p1", "#0.5")
        c.op("m:euclidean_rotation_from_plane_angle", S, "zero", "p1", "#0.5")
        c.op("m:euclidean_rotation_from_plane_angle", S, "p1", "p2", "#0.0")
        c.op("m:euclidean_rotation_from_plane_angle", S, "p1", "bad", "#0.5")
        c.op("m:pga_euclidean_rotation_from_plane_angle", S, plane, "#0.5")
        c.op("m:pga_euclidean_rotation_from_plane_angle", S, "p1", "p2", "#0.5")
        c.op("m:scaled_rigid_body_motion", S, "#1.5", "tv", plane, "#0.4", "#0.6", save="SR")
        c.op("m:scaled_rigid_body_motion", S, "#1.0", "zero", plane, "#0.4", "#0.0")
        c.op("m:scaled_rigid_body_motion", S, "#1.0", "tv", plane, "#0.4", "pa")
        c.op("m:scaled_rigid_body_motion", S, "#-1.0", "tv", plane, "#0.4", "#0.6")
        c.op("m:scaled_rigid_body_motion", S, "#1.5", "bad", plane, "#0.4", "#0.6")
        c.op("m:scaled_rigid_body_motion", S, "#1.5", "tv", "A1", "#0.4", "#0.6")
        c.op("m:scaled_rigid_body_motion", S, "#1.5", "tv", plane, "#inf", "#0.6")
        c.op("m:pga_rigid_body_motion", S, "tv", plane, "#0.4", "#0.6")
        hyper = f"A{n - 1}"
        c.op("m:circle_reflection", S, "cen", "#2.0", hyper, "#0.3")
        c.op("m:circle_reflection", S, "cen", "#2.0", "A1", "#0.3")
        c.op("m:circle_reflection", S, "bad", "#2.0", hyper, "#0.3")
        c.op("m:circle_reflection", S, "cen", "#2.0", "A0", "#0.3")
        c.op("m:circular_rotation", S, "cen", "#2.0", hyper, "#0.3", "#0.5", save="CR")
        c.op("m:circular_rotation", S, "cen", "#2.0", "A1", "#0.3", "pa")
        c.op("m:circular_rotation", S, "cen", "#-2.0", hyper, "#0.3", "#0.5")
        c.op("m:circular_rotation", S, "cen", "#0.5", hyper, "#9.0", "#0.5")
        c.op("m:circular_rotation", S, "cen", "#2.0", hyper, "#0.3", "#0.0")
        c.op("m:circular_rotation", S, "bad", "#2.0", hyper, "#0.3", "#0.5")
        c.op("m:circular_rotation", S, "cen", "#1.5", "nrm", "#0.5")
        c.op("m:circular_rotation", S, "cen", "#0.0", "nrm", "#0.5")
        c.op("m:circular_rotation", S, "cen", "#1.5", "zero", "#0.5")
        c.op("m:circular_rotation", S, "cen", "#1.5", "bad", "#0.5")
    for nm in ["euclidean_rotation_2d", "pga_euclidean_rotation_2d"]:
        c.op(f"m:{nm}", S, "#0.8")
    for nm in ["euclidean_rotation_around_point_2d", "pga_euclidean_rotation_around_point_2d"]:
        c.op(f"m:{nm}", S, "p1", "#0.8")
    axis = c.put("axis", [0.3, -0.5, 0.8])
    for nm in ["euclidean_rotation_3d", "pga_euclidean_rotation_3d", "euclidean_rotation_from_axis_angle_3d",
               "pga_euclidean_rotation_from_axis_angle_3d"]:
        c.op(f"m:{nm}", S, axis, "#0.8")
    for nm in ["euclidean_rotation_around_axis_3d", "pga_euclidean_rotation_around_axis_3d"]:
        c.op(f"m:{nm}", S, c.put(f"ap{nm[:3]}", np.r_[0.5, -1.0, 2.0]), axis, "#0.8")
    for nm in ["screw_motion_3d", "pga_screw_motion_3d"]:
        c.op(f"m:{nm}", S, "ap" + "euc", axis, "#0.8", "#1.5")
    q = c.put("q", [0.9, 0.1, -0.3, 0.2])
    for nm in ["euclidean_rotation_from_quaternion_3d", "pga_euclidean_rotation_from_quaternion_3d"]:
        c.op(f"m:{nm}", S, q)
    c.op("f:DualQuaternion.from_rotation_translation", "", q, c.put("t3", [0.3, -1.2, 2.0]), save="dq")
    for nm in ["motor_from_dual_quaternion_3d", "pga_motor_from_dual_quaternion_3d"]:
        c.op(f"m:{nm}", S, "dq")
    c.op("m:pga_line_reflection_3d", S, "apeuc", axis)
    if n == 2:
        c.op("m:euclidean_rotation_2d", S, "#0.0")
        c.op("m:euclidean_rotation_2d", S, "pa")
        c.op("m:euclidean_rotation_around_point_2d", S, "p2", "pa")
        c.op("m:euclidean_rotation_around_point_2d", S, "p2", "#0.0")
    if n == 3:
        c.op("m:euclidean_rotation_3d", S, axis, "#0.0")
        c.op("m:euclidean_rotation_3d", S, "zero", "#0.5")
        c.op("m:euclidean_rotation_3d", S, axis, "pa")
        for ax in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.2, 0.9, -0.1], [-0.7, 0.1, 0.2]):
            c.op("m:euclidean_rotation_3d", S, c.put(f"ax{len(c.data)}", ax), "#1.3")
        c.op("m:screw_motion_3d", S, "apeuc", axis, "#0.8", "#0.0")
        c.op("m:screw_motion_3d", S, "apeuc", axis, "#0.0", "#1.5")
        c.op("m:screw_motion_3d", S, "apeuc", axis, "#0.0", "#0.0")
        c.op("m:screw_motion_3d", S, "apeuc", "zero", "#0.8", "#1.5")
        c.op("m:euclidean_rotation_from_quaternion_3d", S, c.put("q0", np.zeros(4)))
        c.op("m:euclidean_rotation_from_quaternion_3d", S, c.put("qid", [2.0, 0.0, 0.0, 0.0]))
        c.op("m:euclidean_rotation_from_quaternion_3d", S, c.put("qnan", [np.nan, 0.0, 0.0, 1.0]))
        c.op("m:pga_line_reflection_3d", S, "apeuc", "zero")
    # versors acting on blades, then decoded
    for v in ["Tr", "Sc", "ER", "Di"] + (["RPl", "SR", "CR"] if n >= 2 else []):
        c.op("m:map_subspace", v, "pt", save=f"pt_{v}", mode="l")
        c.op("m:decode_ipns_hyper_sphere", S, f"pt_{v}", mode="l")
        c.op("m:map_subspace", v, f"or{min(2, n)}", save=f"or_{v}", mode="l")
        c.op("m:decode_opns_round", S, f"or_{v}", mode="l")
        c.op("m:map_subspace", v, f"if{min(1, n)}", save=f"if_{v}", mode="l")
        c.op("m:decode_ipns_flat", S, f"if_{v}", mode="l")


def witt_specific(c, n):
    S = "SPACE"
    c.op("m:__repr__", S, mop="m:toString")
    c.op("f:WittCGaGeometricSpace.create", "", f"%{n}", save="wB", mode="k")
    c.op("f:WittCGaGeometricSpace.create", "", "E", save="wC", mode="k")
    c.op("f:WittCGaGeometricSpace.create", "", "M", save="wD", mode="k")
    c.op("f:WittCGaGeometricSpace.create", "", "M", "E", save="wE", mode="k")
    c.op("c:WittCGaGeometricSpace", "", "M", "E", save="wF", mode="k")
    for s in ["wB", "wC", "wD", "wE", "wF"]:
        c.op("m:point", s, "p1")
    c.op("f:WittQuadraticSpace.witt", "", f"%{n + 2}", "%0", save="Mbad", mode="k")
    c.op("c:WittCGaGeometricSpace", "", "Mbad", "E")
    c.op("f:WittQuadraticSpace.witt", "", f"%{n}", "%2", save="Mbad2", mode="k")
    c.op("c:WittCGaGeometricSpace", "", "Mbad2", "E")
    c.op("f:EuclideanQuadraticSpace.euclidean", "", f"%{n + 1}", save="Ebig", mode="k")
    c.op("c:WittCGaGeometricSpace", "", "M", "Ebig")
    c.op("c:WittCGaGeometricSpace", "", "~", "E")
    # private layout hooks of the Witt class
    v = c.put("cgav", rng.uniform(-1, 1, n + 2))
    c.op("m:_eo_coefficient", S, v)
    c.op("m:_euclidean_coordinates", S, v)
    c.op("m:_conformal_vector", S, "cen", "#1.5")
    c.op("m:_check_point", S, "cen")
    c.op("m:_check_point", S, "bad")
    c.op("m:_center_column", S, "cen", "#0.5")
    c.op("m:_translated_columns", S, "cen", c.put("Qa", orthonormal(n, min(2, n))))
    c.op("m:_minkowski_inner", S, v, c.put("cgaw", rng.uniform(-1, 1, n + 2)), f"%{n + 2}")
    c.op("m:_point_vector", S, "p1")
    c.op("m:_point_vector", S, "bad")
    c.op("m:_euclidean_norm_of_vector", S, "hp")
    c.op("m:decode_ipns_hyper_sphere_weight", S, "ptw")
    for b in ["pt", "hp", "od1", "of1", "or1", "ot1", "if1", "id1"]:
        c.op("m:_is_ei_wedge_zero", S, b)
        c.op("m:_is_ei_contraction_zero", S, b)
    s_hp = c.put("s_hp", c.env["hp"].to_vector())
    c.op("m:_ipns_hyper_plane_vga_normal_core", S, s_hp)
    c.op("m:_ipns_hyper_plane_center_core", S, s_hp, "~")
    c.op("m:_ipns_hyper_plane_center_core", S, s_hp, "probe")
    c.op("m:_ipns_hyper_plane_center_core", S, s_hp, "bad")
    c.op("m:_ipns_hyper_plane_vga_normal_core", S, c.put("s_deg", np.r_[0.0, 1.0, np.zeros(n)]))
    c.op("m:_ipns_hyper_plane_center_core", S, "s_deg", "~")
    c.op("m:_try_decode_ipns_hyper_sphere_core", S, c.put("s_hs", c.env["hsi"].to_vector()))
    c.op("m:_try_decode_ipns_hyper_sphere_core", S, "s_deg")
    c.op("m:_sim", S, c.put("simN", np.column_stack([c.env[v], c.env["cgaw"]])))
    c.op("m:_identity", S)


def cga_case(name, kind, n, full=True):
    space = WittCGaGeometricSpace.create(n) if kind == "witt" else CanonicalCGaGeometricSpace.create(n)
    c = Case(name, kind, [n], space)
    cga_env(c, n)
    cga_encoders(c, n)
    cga_decoders(c, n)
    comps_cls = "WittCGaBladeComponents" if kind == "witt" else "CanonicalCGaBladeComponents"
    components_ops(c, n, comps_cls)
    if full:
        cga_transforms(c, n)
        witt_specific(c, n)
    return c


def main(path):
    cases = [misc_case(), pga_case(2), pga_case(3), affine_case(3), affine_case(4),
             cga_case("witt2", "witt", 2), cga_case("witt3", "witt", 3), cga_case("witt4", "witt", 4),
             cga_case("can3", "canonical", 3, full=False)]
    out = {c.name: c.to_mat() for c in cases}
    # coverage of the public members
    used = set()
    for c in cases:
        for r in c.rows:
            used.add(r[1].split(":", 1)[1].split(".")[-1])
    for cls in [WittCGaGeometricSpace, PGaGeometricSpace, AffineSubspace, CGaBladeComponents, DualQuaternion, PolarAngle]:
        missing = [m for m in dir(cls) if not m.startswith("_") and m not in used]
        if missing:
            print(f"{cls.__name__}: not covered: {missing}")
    sio.savemat(path, out, oned_as="column", long_field_names=True, do_compression=True)
    for c in cases:
        errs = sum(1 for e in c.res if e["t"] == "e")
        print(f"{c.name}: {len(c.rows)} operations ({errs} errors)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tests/data_geometry_basics.mat")
