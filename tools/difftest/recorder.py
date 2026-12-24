"""Differential-test recorder: runs NuGApy calls and writes them, with their results, as JSON
that the MATLAB replayer (tests/difftest/replayDiff.m) executes and compares.

Every float travels as the base64 of its IEEE-754 bytes (column-major for matrices), so the
MATLAB side sees exactly the inputs Python used. Objects are compared through fingerprints that do
not depend on the choice of basis:

  subspace   -> grade and the Plücker coordinates weight * det(B[I, :]) for every index set I
  bivector   -> coefficient matrix
  similitude -> similarity matrix and scaling factor
  space      -> dimensions and metric matrix

Usage (see scenarios.py):

    rec = Recorder("grassmann n=4")
    S = rec.static("GrassmannSpace", "grassmann", 4)
    A = rec.call(S, "subspace", basis, 0.7)
    rec.call(A, "ga_dual")
    rec.save("out.json")
"""

from __future__ import annotations

import base64
import inspect
import json
from itertools import combinations

import numpy as np


def _arr(a) -> dict:
    a = np.asarray(a, dtype=np.float64)
    return {"array": base64.b64encode(np.asfortranarray(a).tobytes(order="F")).decode("ascii"),
            "shape": list(a.shape)}


def _is_subspace(x) -> bool:
    return hasattr(x, "basis_matrix") and hasattr(x, "weight") and hasattr(x, "subspace_dimensions")


def _is_bivector(x) -> bool:
    return hasattr(x, "coefficients_matrix") and hasattr(x, "base_space")


def _is_similitude(x) -> bool:
    return hasattr(x, "reflection_vectors_matrix") and hasattr(x, "scaling_factor")


def _is_space(x) -> bool:
    return hasattr(x, "dimensions") and (hasattr(x, "metric_matrix") or hasattr(x, "get_metric_matrix")) \
        and not _is_subspace(x) and not _is_bivector(x) and not _is_similitude(x)


def plucker(basis: np.ndarray, weight: float) -> np.ndarray:
    n, k = basis.shape
    if k == 0:
        return np.array([weight])
    return np.array([weight * np.linalg.det(basis[list(idx), :]) for idx in combinations(range(n), k)])


def fingerprint(x):
    if _is_subspace(x):
        b = np.asarray(x.basis_matrix, dtype=float)
        return {"object": "subspace", "grade": int(x.subspace_dimensions),
                "plucker": _arr(plucker(b, float(x.weight)))}
    if _is_bivector(x):
        return {"object": "bivector", "coefficients": _arr(x.coefficients_matrix)}
    if _is_similitude(x):
        return {"object": "similitude", "matrix": _arr(x.get_similarity_matrix()),
                "scale": _arr(float(x.scaling_factor))}
    if _is_space(x):
        m = x.metric_matrix if hasattr(x, "metric_matrix") else x.get_metric_matrix()
        return {"object": "space", "dims": int(x.dimensions), "metric": _arr(m)}
    return None


def encode(x):
    """Encode a Python result for comparison."""
    fp = fingerprint(x)
    if fp is not None:
        return fp
    if x is None:
        return {"none": True}
    if isinstance(x, (bool, np.bool_)):
        return {"bool": bool(x)}
    if isinstance(x, (int, np.integer)):
        return {"int": int(x)}
    if isinstance(x, (float, np.floating)):
        return _arr(float(x))
    if isinstance(x, (complex, np.complexfloating)):
        return {"complex": [_arr(x.real), _arr(x.imag)]}
    if isinstance(x, str):
        return {"str": x}
    if isinstance(x, np.ndarray):
        if np.iscomplexobj(x):
            return {"unsupported": "complex ndarray"}
        return _arr(x)
    if isinstance(x, tuple):
        return {"tuple": [encode(v) for v in x]}
    if isinstance(x, list):
        if not x:
            return {"emptylist": True}
        if all(isinstance(v, (float, int, np.floating, np.integer)) and not isinstance(v, bool) for v in x):
            return _arr(np.array(x, dtype=float))
        if all(isinstance(v, np.ndarray) and v.ndim == 1 for v in x) and len({v.shape for v in x}) == 1:
            return _arr(np.column_stack(x))
        if all(fingerprint(v) is not None for v in x):
            return {"list": [encode(v) for v in x]}
        return {"unsupported": "list of " + type(x[0]).__name__}
    if isinstance(x, dict):
        if not x:
            return {"emptydict": True}
        keys = list(x.keys())
        if all(isinstance(k, (complex, float, int)) for k in keys):
            return {"eigdict": [{"key": [_arr(complex(k).real), _arr(complex(k).imag)], "value": encode(v)}
                                for k, v in x.items()]}
        if all(isinstance(k, tuple) for k in keys):
            return {"bladedict": [{"indices": [int(i) + 1 for i in k], "value": _arr(float(v))}
                                  for k, v in x.items()]}
        return {"unsupported": "dict"}
    return {"unsupported": type(x).__name__}


class Recorder:
    def __init__(self, title: str, rtol: float = 1e-9):
        self.title = title
        self.rtol = rtol
        self.steps: list[dict] = []
        self._refs: dict[int, tuple[int, int]] = {}   # id(obj) -> (step id, tuple item or 0)
        self._keep: list = []                          # keep objects alive so id() stays unique

    # ----------------------------------------------------------------- args
    def _encode_arg(self, a):
        key = id(a)
        if key in self._refs:
            sid, item = self._refs[key]
            return {"ref": sid, "item": item}
        if fingerprint(a) is not None:
            raise ValueError("argument object was not produced by a recorded step")
        if a is None:
            return {"none": True}
        if isinstance(a, (bool, np.bool_)):
            return {"bool": bool(a)}
        if isinstance(a, (int, np.integer)):
            return {"int": int(a)}
        if isinstance(a, (float, np.floating)):
            return _arr(float(a))
        if isinstance(a, np.ndarray):
            return _arr(a)
        if isinstance(a, str):
            return {"str": a}
        if isinstance(a, (list, tuple)):
            if a and all(fingerprint(v) is not None for v in a):
                return {"list": [self._encode_arg(v) for v in a]}
            if a and all(isinstance(v, np.ndarray) and v.ndim == 1 for v in a):
                return _arr(np.column_stack(a))
            return _arr(np.asarray(a, dtype=float))
        raise ValueError(f"cannot encode argument of type {type(a).__name__}")

    def _bind(self, fn, args, kwargs):
        """Positional MATLAB arguments (defaults filled in) plus name-value pairs for keyword-only ones."""
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return [self._encode_arg(a) for a in args], []
        bound = sig.bind(*args, **kwargs)
        pos, nv = [], []
        params = [p for p in sig.parameters.values() if p.name not in ("self", "cls")]
        last = -1
        for i, p in enumerate(params):
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.name in bound.arguments:
                last = i
        for i, p in enumerate(params):
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD):
                if i > last:
                    continue
                v = bound.arguments[p.name] if p.name in bound.arguments else p.default
                pos.append(self._encode_arg(v))
            elif p.kind == p.VAR_POSITIONAL:
                pos.extend(self._encode_arg(v) for v in bound.arguments.get(p.name, ()))
            elif p.kind == p.KEYWORD_ONLY and p.name in bound.arguments:
                camel = "".join(w[:1].upper() + w[1:] for w in p.name.split("_"))
                nv.append({"name": camel, "value": self._encode_arg(bound.arguments[p.name])})
        return pos, nv

    # ---------------------------------------------------------------- steps
    def _record(self, kind, cls, target, name, fn, args, kwargs, tol=None):
        sid = len(self.steps) + 1
        pos, nv = self._bind(fn, args, kwargs) if kind != "property" else ([], [])
        step = {"id": sid, "kind": kind, "cls": cls, "target": target, "name": name,
                "args": pos, "namevalue": nv, "nout": 1, "result": None, "error": None,
                "rtol": self.rtol if tol is None else tol}
        try:
            res = fn(*args, **kwargs) if kind != "property" else fn
        except Exception as e:  # noqa: BLE001 - every library error is part of the contract
            step["error"] = {"type": type(e).__name__, "message": str(e)}
            self.steps.append(step)
            return None
        if isinstance(res, tuple):
            step["nout"] = len(res)
            for i, v in enumerate(res):
                if fingerprint(v) is not None:
                    self._refs[id(v)] = (sid, i + 1)
                    self._keep.append(v)
        elif fingerprint(res) is not None:
            self._refs[id(res)] = (sid, 1)
            self._keep.append(res)
        step["result"] = encode(res)
        self.steps.append(step)
        return res

    def static(self, cls_name: str, method: str, *args, tol=None, **kwargs):
        import nuga
        cls = getattr(nuga, cls_name, None)
        if cls is None:
            import nuga.geometry as g
            cls = getattr(g, cls_name)
        fn = getattr(cls, method)
        return self._record("static", cls_name, 0, method, fn, args, kwargs, tol)

    def call(self, obj, method: str, *args, tol=None, **kwargs):
        sid, item = self._refs[id(obj)]
        fn = getattr(obj, method)
        target = {"ref": sid, "item": item}
        return self._record("method", type(obj).__name__, target, method, fn, args, kwargs, tol)

    def prop(self, obj, name: str, tol=None):
        sid, item = self._refs[id(obj)]
        target = {"ref": sid, "item": item}
        try:
            value = getattr(obj, name)
        except Exception as e:  # noqa: BLE001
            value = e
        if isinstance(value, Exception):
            step = {"id": len(self.steps) + 1, "kind": "property", "cls": type(obj).__name__, "target": target,
                    "name": name, "args": [], "namevalue": [], "nout": 1, "result": None,
                    "error": {"type": type(value).__name__, "message": str(value)}, "rtol": self.rtol}
            self.steps.append(step)
            return None
        return self._record("property", type(obj).__name__, target, name, value, (), {}, tol)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"title": self.title, "steps": self.steps}, f)
