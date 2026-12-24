"""Reference data for tests/QuadraticBivectorSimilitudeTest.m.

QuadraticBivector (Euclidean, Canonical, Sylvester, Witt families) and QuadraticSimilitude on
Euclidean, canonical (definite, indefinite and degenerate), Sylvester (diagonal and general
symmetric metrics) and Witt spaces, from explicit inputs that are saved with the results.

Non-unique objects are stored as invariants: blade decompositions as the bivector rebuilt from the
blades (sum of w * (u v' - v u')), subspaces as weighted Pluecker coordinates, plane lists as
counts, sorted |weights| and the rebuilt bivector. Errors are stored as ``<tag>_<name>_err`` (the
Python exception class name).

Run with the NuGApy venv:
  ../.venv/bin/python -I tools/reference/gen_quadratic_bivector_similitude.py tests/data_quadratic_bivector_similitude.mat
"""
import itertools
import sys

import numpy as np
import scipy.io as sio

from nuga.bivectors import canonical as BC
from nuga.bivectors import quadratic as BQ
from nuga.spaces.canonical import CanonicalQuadraticSpace
from nuga.spaces.euclidean import EuclideanQuadraticSpace
from nuga.spaces.sylvester import SylvesterQuadraticSpace
from nuga.spaces.witt import WittQuadraticSpace

out = {}
rng = np.random.default_rng(20261210)


def skew(n, scale=1.0):
    a = rng.uniform(-1.0, 1.0, (n, n)) * scale
    return a - a.T


def pluecker(sub):
    """Weighted Pluecker coordinates over the lexicographic k-subsets of rows."""
    q = sub.basis_matrix
    n, k = q.shape
    if k == 0:
        return np.array([sub.weight])
    return np.array([np.linalg.det(q[list(rows), :]) * sub.weight for rows in itertools.combinations(range(n), k)])


def rebuild_blades(subs, n):
    """Sum of the bivectors w * (u v' - v u') of a list of weighted 2-blades."""
    r = np.zeros((n, n))
    for s in subs:
        q = s.basis_matrix
        r += (np.outer(q[:, 0], q[:, 1]) - np.outer(q[:, 1], q[:, 0])) * s.weight
    return r


def rebuild_planes(planes, n):
    r = np.zeros((n, n))
    for u1, u2, w in planes:
        r += (np.outer(u1, u2) - np.outer(u2, u1)) * w
    return r


def put(prefix, **kw):
    for k, v in kw.items():
        if isinstance(v, (bool, np.bool_)):
            v = float(v)
        out[f"{prefix}_{k}"] = v


def rec(prefix, name, fn):
    """Store fn() as <prefix>_<name>, or the exception class name as <prefix>_<name>_err."""
    try:
        v = fn()
    except Exception as exc:  # noqa: BLE001
        out[f"{prefix}_{name}_err"] = type(exc).__name__
        return None
    put(prefix, **{name: v})
    return v


def metric_norm_ratio(m, v):
    return abs(v @ m @ v) / (v @ v)


def non_null_columns(m, n, k, scale_col=None):
    """k random columns with |<n,n>_M| / |n|^2 > 0.05 (so the reflections are well defined)."""
    cols = []
    while len(cols) < k:
        v = rng.standard_normal(n)
        if metric_norm_ratio(m, v) > 0.05:
            cols.append(v)
    a = np.column_stack(cols)
    if scale_col is not None:
        a[:, scale_col] *= 2.0 ** 40
    return a


def null_vector(m):
    """A null vector of M (None for definite metrics)."""
    w, q = np.linalg.eigh(m)
    tol = 1e-12 * max(1.0, np.max(np.abs(w)))
    zero = np.where(np.abs(w) <= tol)[0]
    if zero.size:
        return q[:, zero[0]]
    pos, neg = np.where(w > tol)[0], np.where(w < -tol)[0]
    if pos.size and neg.size:
        return q[:, pos[0]] / np.sqrt(w[pos[0]]) + q[:, neg[0]] / np.sqrt(-w[neg[0]])
    return None


SPACES = [
    ("E2", "euclidean", np.array([2.0]), lambda: EuclideanQuadraticSpace.euclidean(2)),
    ("E3", "euclidean", np.array([3.0]), lambda: EuclideanQuadraticSpace.euclidean(3)),
    ("E4", "euclidean", np.array([4.0]), lambda: EuclideanQuadraticSpace.euclidean(4)),
    ("E5", "euclidean", np.array([5.0]), lambda: EuclideanQuadraticSpace.euclidean(5)),
    ("C1", "canonical", np.array([1.0, -1.0, 1.0]), None),
    ("C2", "canonical", np.array([1.0, 1.0, 1.0, -1.0]), None),
    ("C3", "canonical", np.array([1.0, 0.0, 1.0, -1.0]), None),
    ("C4", "canonical", np.array([-1.0, -1.0, -1.0]), None),
    ("C5", "canonical", np.array([1.0, -1.0, 1.0, -1.0, 1.0]), None),
    ("C6", "canonical", np.array([1.0, 1.0, -1.0, -1.0]), None),
    ("C7", "canonical", np.array([0.0, 1.0, -1.0, 0.0, 1.0]), None),
    ("C8", "canonical", np.array([-1.0, 1.0]), None),
    ("S1", "sylvester_minkowski", np.array([4.0]), lambda: SylvesterQuadraticSpace.minkowski(4)),
    ("S2", "sylvester_semi_euclidean", np.array([2.0, 2.0]), lambda: SylvesterQuadraticSpace.semi_euclidean(2, 2)),
    ("S3", "sylvester_galilean", np.array([4.0]), lambda: SylvesterQuadraticSpace.galilean(4)),
    ("S4", "sylvester_matrix", None, None),
    ("S5", "sylvester_matrix", None, None),
    ("W1", "witt", np.array([1.0, 1.0]), lambda: WittQuadraticSpace.witt(1, 1)),
    ("W2", "witt", np.array([2.0, 1.0]), lambda: WittQuadraticSpace.witt(2, 1)),
    ("W3", "witt", np.array([3.0, 1.0]), lambda: WittQuadraticSpace.witt(3, 1)),
    ("W4", "witt", np.array([2.0, 2.0]), lambda: WittQuadraticSpace.witt(2, 2)),
    ("W5", "witt", np.array([3.0, 2.0]), lambda: WittQuadraticSpace.witt(3, 2)),
]

# general symmetric metrics for the Sylvester spaces: indefinite 4x4 and degenerate 4x4
q4, _ = np.linalg.qr(rng.standard_normal((4, 4)))
M_S4 = q4 @ np.diag([2.0, -0.5, 1.5, -3.0]) @ q4.T
M_S4 = 0.5 * (M_S4 + M_S4.T)
q5, _ = np.linalg.qr(rng.standard_normal((4, 4)))
M_S5 = q5 @ np.diag([1.0, 0.0, 2.5, -1.25]) @ q5.T
M_S5 = 0.5 * (M_S5 + M_S5.T)


def make_space(tag, kind, args):
    if kind == "canonical":
        return CanonicalQuadraticSpace.canonical(args)
    if tag == "S4":
        return SylvesterQuadraticSpace.sylvester(M_S4)
    if tag == "S5":
        return SylvesterQuadraticSpace.sylvester(M_S5)
    raise KeyError(tag)


# ------------------------------------------------------------------ module helpers
noisy = skew(5) + 1e-13 * rng.standard_normal((5, 5))
out["h_noisy"] = noisy
out["h_exactskew"] = BQ.to_exact_skew_dense(noisy)
ha, hb = rng.standard_normal((5, 5)), rng.standard_normal((5, 5))
hb[0, 0] = 1e300  # exercises the non-finite TwoProduct error term
out["h_a"], out["h_b"] = ha, hb
out["h_nht"] = BQ.negative_half_trace_of_product(ha, hb)
out["h_nht2"] = BQ.negative_half_trace_of_product(noisy, noisy.T)
sym = rng.standard_normal((5, 5))
sym = sym + sym.T
w_j, v_j = BC._jacobi_eigen(sym)
out["h_sym"], out["h_jw"], out["h_jv"] = sym, w_j, v_j
vals = np.array([3.0, 1.0, 1.0 + 1e-12, -2.0, 3.0 - 5e-13, 0.5])
out["h_cvals"] = vals
out["h_cluster"] = np.array(BC._cluster_values(vals.tolist(), 1e-9))
pa, pb = rng.standard_normal(5), rng.standard_normal(5)
e1, e2, wp = BC._try_orthonormal_plane(pa, pb, 0.7, 1e-9)
out["h_pa"], out["h_pb"], out["h_pe1"], out["h_pe2"], out["h_pw"] = pa, pb, e1, e2, wp
out["h_pnone"] = float(BC._try_orthonormal_plane(pa, 2.0 * pa, 0.7, 1e-9) is None)
for tag, eta in (("md1", [1.0, -1.0, 1.0, -1.0]), ("md2", [1.0, 1.0, -1.0, 0.0, 1.0]), ("md3", [0.0, 1.0, -1.0, 0.0, 1.0])):
    eta = np.array(eta)
    c = skew(eta.size)
    planes = BC._try_decompose_metric_commuting(c, eta, float(np.linalg.norm(c)))
    out[f"h_{tag}_c"], out[f"h_{tag}_eta"] = c, eta
    out[f"h_{tag}_none"] = float(planes is None)
    if planes is not None:
        out[f"h_{tag}_count"] = float(len(planes))
        out[f"h_{tag}_rebuild"] = rebuild_planes(planes, eta.size)

tags, kinds, argsl = [], [], []
for tag, kind, args, factory in SPACES:
    S = factory() if factory else make_space(tag, kind, args)
    if kind == "sylvester_matrix":
        args = M_S4 if tag == "S4" else M_S5
    tags.append(tag)
    kinds.append(kind)
    out[f"{tag}_args"] = np.atleast_2d(args) if args.ndim == 2 else args
    p = tag
    n = S.dimensions
    m = np.array(S.metric_matrix)
    put(p, kind=kind, n=float(n), metric=m)

    # ------------------------------------------------------------ bivectors
    c1, c2 = skew(n, 0.8), skew(n, 0.8)
    u, v = rng.standard_normal(n), rng.standard_normal(n)
    cs = np.outer(u, v) - np.outer(v, u)
    x = rng.standard_normal(n)
    put(p, c1=c1, c2=c2, cs=cs, x=x)
    b1, b2, bs = S.bivector(c1), S.bivector(c2), S.bivector(cs)
    put(p, cls=type(b1).__name__, b1c=b1.coefficients_matrix, gen=b1.generator_matrix,
        iso=b1.get_isometry_generator_matrix(), twoform=b1.get_2form_matrix(), repr=repr(b1))
    # arithmetic
    put(p, plus=(b1 + b2).coefficients_matrix, minus=(b1 - b2).coefficients_matrix,
        mul=(b1 * 2.5).coefficients_matrix, rmul=(-0.75 * b1).coefficients_matrix,
        div=(b1 / 3.0).coefficients_matrix, neg=(-b1).coefficients_matrix)
    rec(p, "normalize", lambda: b1.normalize().coefficients_matrix)
    t = S.bivector(c1)
    t.add_in_place(b2)
    put(p, ipadd=t.coefficients_matrix, ipaddgen=t.generator_matrix)
    t.subtract_in_place(bs)
    put(p, ipsub=t.coefficients_matrix)
    t.scale_in_place(-0.5)
    put(p, ipscale=t.coefficients_matrix, ipscalens=t.norm_squared())
    t.normalize_in_place()
    put(p, ipnorm=t.coefficients_matrix)
    # norms
    put(p, ns=b1.norm_squared(), mag=b1.magnitude(), qbn=b1.quad_blade_norm_squared(),
        qbns=bs.quad_blade_norm_squared(), ip=b1.inner_product(b2), md=b1.metric_distance_to(b2),
        ed=b1.euclidean_distance_to(b2), gd=b1.get_distance_to(b2), kf=b1.killing_form(b2),
        nss=bs.norm_squared())
    d = b1.get_ga_basis_scalar_dictionary(2.0)
    put(p, dictv=np.array(list(d.values())), dictk=np.array([[i + 1, j + 1] for i, j in d.keys()], dtype=float))
    ds, dl = b1.determinant()
    fs, fl = b1.pfaffian()
    put(p, dets=float(ds), detl=dl, pfs=float(fs), pfl=fl, pfv=b1.pfaffian_value(), pfvs=bs.pfaffian_value())
    near = S.bivector(cs + 1e-7 * c1)
    put(p, simple1=b1.is_simple_blade(), simples=bs.is_simple_blade(), simplenear=near.is_simple_blade())
    can = b1.get_canonical_subspaces()
    put(p, canw=np.array([s.weight for s in can]), canpl=np.column_stack([pluecker(s) for s in can]))
    # decompositions (invariants only)
    for nm, fn in (("dec", b1.decompose_to_blades), ("inv", b1.get_invariant_subspaces),
                   ("comm", b1.get_commuting_subspaces), ("decs", bs.decompose_to_blades)):
        subs = fn()
        put(p, **{f"{nm}count": float(len(subs)), f"{nm}rebuild": rebuild_blades(subs, n)})
    if hasattr(b1, "canonical_plane_list"):
        pl = b1.canonical_plane_list
        put(p, plcount=float(len(pl)), plrebuild=rebuild_planes(pl, n),
            plabsw=np.sort(np.abs(np.array([w for _, _, w in pl], dtype=float))))
    if type(b1).__name__ == "EuclideanBivector":
        sr = b1.get_schur_reduction()
        put(p, schurrates=np.sort(np.array(sr.rates, dtype=float)), det1=b1.is_simple_blade_deterministic(),
            detsd=bs.is_simple_blade_deterministic(), detnear=near.is_simple_blade_deterministic(),
            detneartol=near.is_simple_blade_deterministic(1e-6), aecf=b1.apply_exponential_closed_form(4.0, x),
            schurfwd=sr.q.T @ x)
    # exponentials
    half = S.bivector(0.5 * c1)
    rec(p, "expsim", lambda: b1.exp().get_similarity_matrix())
    rec(p, "expm", b1.exp_as_matrix)
    rec(p, "cay", b1.get_cayley_transform_rotor)
    rec(p, "aes", lambda: b1.apply_exponential(0.3, x))
    rec(p, "aeb", lambda: b1.apply_exponential(4.0, x))
    rec(p, "aet", lambda: b1.apply_exponential_via_taylor(x))
    rec(p, "kry", lambda: b1.apply_exponential_via_krylov(x, 0.7, n))
    rec(p, "kry2", lambda: b1.apply_exponential_via_krylov(x, 0.7, 2))
    rec(p, "halfexp", half.exp_as_matrix)
    # Lie algebra
    put(p, comm=b1.commutator(b2).coefficients_matrix, adj=b1.adjoint_action(b2).coefficients_matrix,
        bch=(b1 * 0.2).bch_combinator(b2 * 0.3).coefficients_matrix)
    rec(p, "slerp", lambda: half.slerp(S.bivector(0.5 * c2), 0.3).coefficients_matrix)
    put(p, slerp0=half.slerp(b2, 0.0).coefficients_matrix, slerp1=half.slerp(b2, 1.0).coefficients_matrix)
    # maps
    mm = rng.standard_normal((n, n))
    nrm = non_null_columns(m, n, 1)[:, 0]
    subb = rng.standard_normal((n, max(1, n // 2)))
    nsim = non_null_columns(m, n, 2)
    put(p, mm=mm, nrm=nrm, subb=subb, nsim=nsim, mapusing=b1.map_using(mm).coefficients_matrix,
        mapusingsim=b1.map_using(S.similitude(nsim, 1.3)).coefficients_matrix,
        refhyp=b1.reflect_in_hyperplane(nrm).coefficients_matrix)
    rec(p, "refsub", lambda: b1.reflect_in_subspace(S.subspace(subb)).coefficients_matrix)
    # vector applications
    put(p, am=b1.apply_matrix(x), lc=b1.left_contraction_with_vector(x), rc=b1.right_contraction_with_vector(x))
    rec(p, "proj", lambda: b1.project_vector(x))
    rec(p, "rej", lambda: b1.rejection_of_vector(x))
    rec(p, "solve", lambda: b1.solve_support(b1.apply_matrix(x)))
    rec(p, "projs", lambda: bs.project_vector(x))
    rec(p, "solves", lambda: bs.solve_support(bs.apply_matrix(x)))
    # a rank-deficient non-simple bivector (n >= 5): support projector / range solver paths
    if n >= 5:
        w1, w2, w3, w4 = (rng.standard_normal(n) for _ in range(4))
        cr = np.outer(w1, w2) - np.outer(w2, w1) + np.outer(w3, w4) - np.outer(w4, w3)
        br = S.bivector(cr)
        put(p, cr=cr)
        rec(p, "projr", lambda: br.project_vector(x))
        rec(p, "solver", lambda: br.solve_support(br.apply_matrix(x)))
        rec(p, "rejr", lambda: br.rejection_of_vector(x))

    # ------------------------------------------------------------ similitudes
    n3 = non_null_columns(m, n, 3, scale_col=1)
    n4 = non_null_columns(m, n, 4)
    vecm = rng.standard_normal((n, 3))
    put(p, N3=n3, N4=n4, vecm=vecm)
    g3, g4 = S.similitude(n3, 1.7), S.similitude(n4, 1.3)
    put(p, gcls=type(g3).__name__, g3sim=g3.get_similarity_matrix(), g3iso=g3.get_isometry_matrix(),
        g4sim=g4.get_similarity_matrix(), g3unit=g3._unit, g3co=g3._conormals, g3nsq=g3._norms_sq,
        compose=(g3 * g4).get_similarity_matrix(), inverse=g3.get_inverse().get_similarity_matrix(),
        divide=(g4 / g3).get_similarity_matrix(), mapv=g3.map_vector(x), mapcols=g3.map_column_vectors(vecm),
        mapbiv=g3.map_bivector(b1).coefficients_matrix, mapsim=g3.map_similitude(g4).get_similarity_matrix(),
        normrefl=g3.normalize_reflections().reflection_vectors_matrix,
        refhypn=g3.reflect_in_hyperplane(nrm).reflection_vectors_matrix,
        withs=g3.with_scaling_factor(0.5).get_similarity_matrix(), g3repr=repr(g3), g4repr=repr(g4))
    rec(p, "refsubn", lambda: g3.reflect_in_subspace(S.subspace(subb)).reflection_vectors_matrix)
    msub = S.subspace(subb, 1.5)
    rec(p, "mapsub", lambda: pluecker(g3.map_subspace(msub)))
    rec(p, "mapsub4", lambda: pluecker(g4.map_subspace(msub)))
    put(p, g3rot=g3.is_rotation(), g4rot=g4.is_rotation(), g4srot=g4.is_scaled_rotation(),
        g3ident=g3.is_in_identity_component(), g4ident=g4.is_in_identity_component(),
        g3neg=float(g3.count_negative_norm_reflections()), g4neg=float(g4.count_negative_norm_reflections()),
        g3hlog=g3.has_bivector_logarithm(), g4hlog=g4.has_bivector_logarithm(), g3proper=g3.is_proper_rotation)
    rec(p, "g3angle", g3.get_primary_rotation_angle)
    rec(p, "g4angle", g4.get_primary_rotation_angle)
    rec(p, "g4logm", g4.get_logarithm_matrix)
    rec(p, "g3logm", g3.get_logarithm_matrix)
    rec(p, "invsub", lambda: g4.is_invariant_subspace(msub))
    # a rotation from a bivector exponential and its logarithm
    small = S.bivector(0.3 * c1)
    rot = small.exp()
    put(p, rotsim=rot.get_similarity_matrix(), rotnormals=rot.reflection_vectors_matrix)
    rot2 = S.similitude(np.array(rot.reflection_vectors_matrix), 1.0)
    put(p, rotrot=rot2.is_rotation(), rotident=rot2.is_in_identity_component(), rothlog=rot2.has_bivector_logarithm())
    rec(p, "rotlogm", rot2.get_logarithm_matrix)
    rec(p, "rotlogb", lambda: rot2.get_logarithm_bivector().coefficients_matrix)
    rec(p, "rotangle", rot2.get_primary_rotation_angle)
    # errors
    bad = np.array(n4)
    bad[0, 2] = np.nan
    rec(p, "errnan", lambda: S.similitude(bad, 1.0))
    zero = np.array(n4)
    zero[:, 1] = 0.0
    rec(p, "errzero", lambda: S.similitude(zero, 1.0))
    rec(p, "errrows", lambda: S.similitude(np.ones((n + 1, 2)), 1.0))
    rec(p, "errscale", lambda: S.similitude(n4, np.inf))
    nv = null_vector(m)
    if nv is not None:
        withnull = np.column_stack([n4[:, 0], nv])
        put(p, nullnormals=withnull)
        rec(p, "errnull", lambda: S.similitude(withnull, 1.0))

out["space_tags"] = np.array(tags, dtype=object)
out["space_kinds"] = np.array(kinds, dtype=object)
sio.savemat(sys.argv[1], out, oned_as="column")
print("wrote", sys.argv[1], len(out), "arrays")
