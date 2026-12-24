"""Differential-test scenarios: exercise every public method of the space, subspace, bivector and
similitude classes of a NuGApy space and record the results for the MATLAB replayer.

    ../.venv/bin/python -I tools/difftest/scenarios.py <out_dir> [family ...]

Arguments are chosen from the parameter names (with per-method overrides); methods whose
arguments cannot be chosen are listed in <out_dir>/uncovered.txt. Random inputs are drawn in
Python and sent to MATLAB as literal arrays, so both sides see the same numbers.
"""

from __future__ import annotations

import inspect
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recorder import Recorder, fingerprint  # noqa: E402

import nuga  # noqa: E402


class Idx(int):
    """A 0-based Python index; the recorder sends it 1-based."""


SKIP_PARAMS = {"rng", "min_value", "max_value", "lo", "hi", "predicate", "rotation_planes", "blade_terms",
               "null_normal_message", "vectors", "space", "tolerances", "dimensions",
               "positive_dimensions", "negative_dimensions", "orthogonal_matrix", "ignore_orientation",
               "values", "basis_vectors"}
SKIP_METHODS = {"enumerate_indexed", "basis_subspaces", "from_column_vectors", "from_vectors", "from_points",
                "subspace_from_blade_terms", "filter_basis_vectors", "rotate_using", "get_karcher_mean",
                "get_frechet_variance", "composite_rotation", "composite_reflection", "direct_sum",
                "to_euclidean_space", "to_canonical_space", "to_sylvester_space", "to_witt_space"}


def fixtures(rec: Recorder, S, rng: np.random.Generator) -> dict:
    """Objects and literal arrays every scenario uses, created through recorded steps."""
    n = S.dimensions
    F: dict = {"n": n, "S": S}
    F["vec"] = [rng.uniform(-1.0, 1.0, n) for _ in range(3)]
    F["mat"] = rng.uniform(-1.0, 1.0, (n, n))
    F["frames"] = [rng.uniform(-1.0, 1.0, (n, min(2, n))) for _ in range(2)]
    skew = rng.uniform(-1.0, 1.0, (n, n))
    F["skew"] = [0.5 * (skew - skew.T)]
    skew = rng.uniform(-1.0, 1.0, (n, n))
    F["skew"].append(0.5 * (skew - skew.T))
    F["subs"] = {}
    for k in range(n + 1):
        basis = rng.uniform(-1.0, 1.0, (n, k))
        F["subs"][k] = [rec.call(S, "subspace", basis, float(rng.uniform(0.5, 2.0))),
                        rec.call(S, "subspace", rng.uniform(-1.0, 1.0, (n, k)), float(rng.uniform(-2.0, -0.5)))]
    F["biv"] = [rec.call(S, "bivector", F["skew"][0]), rec.call(S, "bivector", F["skew"][1])]
    # metric isometries and rotors from Python's own random similitudes (sent as literal arrays)
    k = min(n, 3)
    sim_py = S.random_similitude(rng, k)
    normals = np.array(sim_py.reflection_vectors_matrix)
    F["normals"] = normals
    F["sim"] = [rec.call(S, "similitude", normals, 1.3)]
    sim2 = S.random_similitude(rng, min(n, 2))
    F["sim"].append(rec.call(S, "similitude", np.array(sim2.reflection_vectors_matrix), 0.9))
    F["iso"] = np.array(sim_py.get_isometry_matrix())
    F["simm"] = 1.7 * F["iso"]
    b = S.bivector(F["skew"][0] * 0.3)
    F["rotor"] = np.array(b.exp_as_matrix()) if hasattr(b, "exp_as_matrix") else _skew_exp(F["skew"][0] * 0.3)
    F["gen"] = np.array(b.get_isometry_generator_matrix())
    if hasattr(S, "similitude_from_bivector_coefficients_matrix"):
        rot = S.similitude_from_bivector_coefficients_matrix(F["skew"][0] * 0.3)
    else:
        rot = S.similitude_from_bivector_matrix(F["skew"][0] * 0.3)
    if rot is not None:
        F["rot"] = rec.call(S, "similitude", np.array(rot.reflection_vectors_matrix), 1.0)
    return F


def _skew_exp(k):
    from scipy.linalg import expm
    return expm(k)


def grade2(F):
    return F["subs"][min(2, F["n"])]


# ----------------------------------------------------------------- argument choice

def space_arg(method: str, p: str, F: dict, count: dict):
    n = F["n"]
    over = {
        ("is_isometry", "matrix"): F["iso"], ("is_metric_isometry", "matrix"): F["iso"],
        ("is_isometry_map", "matrix"): F["iso"], ("is_anti_isometry", "matrix"): F["iso"],
        ("is_anti_isometry_map", "matrix"): F["iso"], ("is_bivector_exp", "matrix"): F["rotor"],
        ("is_isometry_in_exp_image", "isometry"): F["rotor"],
        ("similitude_from_isometry_matrix", "matrix"): F["iso"],
        ("is_similarity", "matrix"): F["simm"], ("is_similarity_map", "matrix"): F["simm"],
        ("similitude_from_similarity_matrix", "matrix"): F["simm"],
        ("estimate_similarity_scale", "matrix"): F["simm"], ("estimate_similarity_scale_squared", "matrix"): F["simm"],
        ("get_similarity_map_ratio", "matrix"): F["simm"],
        ("is_skew_symmetric", "matrix"): F["gen"], ("is_metric_skew_symmetric", "matrix"): F["gen"],
        ("similitude_from_bivector_coefficients_matrix", "bivector"): F["skew"][0],
        ("similitude_from_bivector_isometry_generator_matrix", "bivector"): F["gen"],
        ("similitude_from_bivector_matrix", "bivector"): F["skew"][0],
        ("similitude_from_bivector", "bivector"): grade2(F)[0],
        ("bivector_isometry_generator_from_coefficients_matrix", "bivector"): F["skew"][0],
        ("bivector_coefficients_from_isometry_generator_matrix", "bivector"): F["gen"],
        ("validate_frame_pair", "a"): F["frames"][0], ("validate_frame_pair", "b"): F["frames"][1],
        ("is_orthonormal", "basis"): F["iso"][:, : min(2, n)], ("is_metric_orthonormal", "basis"): F["iso"][:, : min(2, n)],
    }
    if (method, p) in over:
        return over[(method, p)]
    if p in ("v", "u", "vector", "a", "b", "normal", "x", "v1", "v2"):
        i = count.setdefault("vec", 0)
        count["vec"] = i + 1
        return F["vec"][i % 3]
    if p in ("matrix", "linear_map", "map_matrix"):
        return F["mat"]
    if p in ("frame_a", "frame_b", "basis_matrix", "basis", "frame", "columns", "cols", "column_vector_matrix",
             "source_basis", "target_basis", "source", "target"):
        i = count.setdefault("frame", 0)
        count["frame"] = i + 1
        return F["frames"][i % 2]
    if p == "rows":
        return F["frames"][0].T
    if p in ("weight", "scaling_factor", "scale"):
        return 1.3
    if p in ("i", "j", "index"):
        return Idx(count.setdefault("idx", 0))
    if p == "grade":
        return min(2, n)
    if p == "k":
        return 1
    if p in ("coefficient_matrix", "bivector_matrix", "bivector"):
        return F["skew"][0]
    if p in ("generator", "ig_matrix"):
        return F["gen"]
    if p == "rotor":
        return F["rotor"]
    if p == "isometry":
        return F["iso"]
    if p == "similitude":
        return F.get("rot", F["sim"][0])
    if p == "subspace":
        return grade2(F)[0]
    if p == "blades":
        return [grade2(F)[0], grade2(F)[1]]
    if p == "metric":
        return F["S"]
    if p == "normal_vectors":
        return F["normals"]
    if p in ("xy", "xz", "yz", "scalar123"):
        return 0.6
    if p == "pseudo":
        return True
    if p == "sign":
        return 1.0
    if p in ("weights", "basis_subscripts"):
        return None
    if p == "points":
        return [F["vec"][0], F["vec"][1], F["vec"][2]]
    if p == "subspace_dimension":
        return 1
    if p == "plane":
        return grade2(F)[0]
    if p == "angle":
        return 0.4
    if p in ("m", "column_vector_matrix"):
        return F["frames"][0]
    if p == "other":
        return F["S"]
    if p == "assume_orthonormal":
        return False
    raise KeyError(p)


def subspace_arg(method: str, p: str, F: dict, count: dict, me, other_grade: int):
    n = F["n"]
    k = me.subspace_dimensions
    same = F["subs"][k][1]
    diff = F["subs"][other_grade][0]
    if p in ("other", "subspace2", "target", "new_subspace", "reflected"):
        return same if count.get("variant", 0) == 0 else diff
    if p in ("subspace", "projected", "rejected"):
        return diff
    if p == "mirror":
        return F["subs"][max(n - 1, 0)][0] if count.get("variant", 0) == 0 else diff
    if p == "subspaces":
        return [F["subs"][k][1], F["subs"][k][0]]
    if p == "others":
        return [diff]
    if p in ("vector", "v", "normal", "normal_vector", "world_vector"):
        i = count.setdefault("vec", 0)
        count["vec"] = i + 1
        return F["vec"][i % 3]
    if p == "local_vector":
        return F["vec"][0][:k]
    if p in ("scalar", "weight", "scaling_factor", "factor", "new_scale"):
        return 0.7
    if p == "t":
        return 0.3
    if p == "k":
        return min(1, k)
    if p == "index":
        return Idx(0)
    if p in ("column_vectors", "columns"):
        return F["frames"][0]
    if p in ("linear_map", "map_matrix"):
        return F["iso"]
    if p == "a":
        return F["mat"]
    if p == "b":
        return F["vec"][1]
    if p in ("weights", "tolerance", "basis_subscripts"):
        return None
    if p == "max_iterations":
        return 30
    if p == "grade":
        return min(2, n)
    if p in ("target_basis", "projection_basis"):
        return F["frames"][1][:, :k] if k <= F["frames"][1].shape[1] else F["frames"][1]
    raise KeyError(p)


def bivector_arg(method: str, p: str, F: dict, count: dict):
    if method == "solve_support" and p == "y":
        return F["vec"][2]
    if p in ("other", "b2", "y"):
        return F["biv"][1]
    if p in ("vector", "v", "normal"):
        i = count.setdefault("vec", 0)
        count["vec"] = i + 1
        return F["vec"][i % 3]
    if p == "t":
        return 0.3
    if p == "m":
        return 4 if method == "apply_exponential_via_krylov" else F["iso"]
    if p in ("scaling_factor", "scalar", "s"):
        return 0.8
    if p == "subspace":
        return grade2(F)[0]
    raise KeyError(p)


def similitude_arg(method: str, p: str, F: dict, count: dict):
    if p == "subspace":
        return grade2(F)[0]
    if p in ("other", "transformation"):
        return F["sim"][1]
    if p in ("index", "i"):
        return Idx(0)
    if p == "bivector":
        return F["biv"][0]
    if p == "m":
        return F["frames"][0]
    if p in ("vector", "normal"):
        return F["vec"][0]
    if p == "s":
        return 1.7
    raise KeyError(p)


# ------------------------------------------------------------------------ explorer

def public_methods(obj):
    cls = type(obj)
    for name in sorted(dir(cls)):
        if name.startswith("_") or name in SKIP_METHODS or name.endswith("_in_place"):
            continue
        attr = inspect.getattr_static(cls, name)
        if isinstance(attr, property) or type(attr).__name__ == "cached_property":
            yield name, "property", None
        elif isinstance(attr, (classmethod, staticmethod)):
            continue
        elif callable(attr):
            yield name, "method", inspect.signature(getattr(obj, name))


def explore(rec: Recorder, obj, chooser, uncovered: set, label: str, variants: int = 1):
    for name, kind, sig in public_methods(obj):
        if kind == "property":
            rec.prop(obj, name)
            continue
        for variant in range(variants):
            count = {"variant": variant}
            args, kwargs, ok = [], {}, True
            for p in sig.parameters.values():
                if p.kind == p.VAR_KEYWORD:
                    continue
                if p.name in SKIP_PARAMS:
                    if p.default is inspect.Parameter.empty:
                        ok = False
                        break
                    continue
                try:
                    v = chooser(name, p.name, F_CURRENT, count)
                except KeyError:
                    if p.default is inspect.Parameter.empty and p.kind != p.VAR_POSITIONAL:
                        ok = False
                        break
                    continue
                if p.kind == p.VAR_POSITIONAL:
                    args.extend(v if isinstance(v, list) else [v])
                elif p.kind == p.KEYWORD_ONLY:
                    kwargs[p.name] = v
                else:
                    args.append(v)
            if not ok:
                uncovered.add(f"{label}.{name}")
                break
            rec.call(obj, name, *args, **kwargs)
            if variants == 1:
                break


F_CURRENT: dict = {}


def run_space(rec: Recorder, S, rng, uncovered: set):
    global F_CURRENT
    F = fixtures(rec, S, rng)
    F_CURRENT = F
    n = F["n"]
    explore(rec, S, space_arg, uncovered, type(S).__name__)
    for k in sorted({0, 1, min(2, n), max(n - 1, 0), n}):
        me = F["subs"][k][0]
        other_grade = 1 if k != 1 else min(2, n)
        explore(rec, me, lambda m, p, F_, c: subspace_arg(m, p, F_, c, me, other_grade), uncovered,
                f"{type(me).__name__}[k={k}]", variants=2)
    explore(rec, F["biv"][0], bivector_arg, uncovered, type(F["biv"][0]).__name__)
    explore(rec, F["sim"][0], similitude_arg, uncovered, type(F["sim"][0]).__name__)
    if "rot" in F:
        explore(rec, F["rot"], similitude_arg, uncovered, type(F["rot"]).__name__ + "[rotation]")


# ------------------------------------------------------------------- recorder patch

_orig_encode_arg = Recorder._encode_arg


def _encode_arg(self, a):
    if isinstance(a, Idx):
        return {"int": int(a) + 1}
    return _orig_encode_arg(self, a)


Recorder._encode_arg = _encode_arg


FAMILIES = {
    "grassmann": [("GrassmannSpace", "grassmann", (n,)) for n in (2, 3, 4, 5)],
    "euclidean": [("EuclideanQuadraticSpace", "euclidean", (n,)) for n in (2, 3, 4, 5)],
    "canonical": [("CanonicalQuadraticSpace", "canonical", (np.array(d, dtype=float),))
                  for d in ([1, 1], [1, -1, 1], [1, 1, 1, -1], [-1, -1, -1], [1, 0, 1, -1], [1, -1, 1, -1, 1])],
    "sylvester": [("SylvesterQuadraticSpace", "minkowski", (4,)), ("SylvesterQuadraticSpace", "euclidean", (3,)),
                  ("SylvesterQuadraticSpace", "semi_euclidean", (2, 2)), ("SylvesterQuadraticSpace", "galilean", (4,))],
    "witt": [("WittQuadraticSpace", "witt", (p, q)) for p, q in ((1, 1), (2, 1), (3, 1), (2, 2), (3, 2))]
             + [("WittQuadraticSpace", "euclidean", (3,))],
}


def main():
    out_dir = sys.argv[1]
    families = sys.argv[2:] or list(FAMILIES)
    os.makedirs(out_dir, exist_ok=True)
    uncovered: set = set()
    for fam in families:
        for i, (cls, factory, args) in enumerate(FAMILIES[fam]):
            rng = np.random.default_rng(1000 + 17 * i)
            title = f"{cls}.{factory}{tuple(a.tolist() if isinstance(a, np.ndarray) else a for a in args)}"
            rec = Recorder(title)
            S = rec.static(cls, factory, *args)
            run_space(rec, S, rng, uncovered)
            path = os.path.join(out_dir, f"{fam}_{i + 1:02d}.json")
            rec.save(path)
            errors = sum(1 for s in rec.steps if s["error"])
            print(f"{path}: {len(rec.steps)} steps ({errors} Python errors)  {title}")
    with open(os.path.join(out_dir, "uncovered.txt"), "w") as f:
        f.write("\n".join(sorted(uncovered)) + "\n")
    print(f"uncovered methods: {len(uncovered)} (see uncovered.txt)")


if __name__ == "__main__":
    main()
