"""Reference data for tests/TutorialTest.m (the MATLAB port of the NuGApy tutorial notebook).

The generator executes the code cells of NuGApy/NuGApy_Complete_Tutorial.ipynb in order, with
matplotlib replaced by a stub (no figure is drawn; matplotlib need not be installed). Right after a
cell has run, it evaluates the checks attached to that cell. A check has

- a Python expression, evaluated in the notebook namespace: its value, at full precision, is the
  reference;
- a MATLAB expression that computes the same quantity in the workspace of the tutorial script
  (NuGA-MATLAB/tutorial/<part>.m) once the script has run;
- the texts that the notebook's *stored* output prints for that value. The generator asserts that
  every text occurs in the stored output of the cell, so each reference value is tied to the
  notebook as distributed, not only to a fresh execution.

Only deterministic results are checked: values that do not depend on random input (NumPy and
MATLAB random streams differ), or that do not depend on the draw (e.g. a sphere recovered exactly
from random points). Signs that LAPACK chooses (eigenvector and singular-vector columns) are
compared through absolute values (kind "abs").

Check kinds: "num" (numbers, relative tolerance rtol on the largest reference entry plus atol),
"abs" (same on absolute values), "bool", "text" (exact string), "error" (identifier
"nuga:<PythonException>" and message), "error_id" (identifier only: the message quotes a 0-based
index in Python and a 1-based one in MATLAB).

Run from the project root:  .venv/bin/python -I NuGA-MATLAB/tools/reference/gen_tutorial.py
Output: NuGA-MATLAB/tests/data_tutorial.json
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import types
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
NOTEBOOK = ROOT / "NuGApy" / "NuGApy_Complete_Tutorial.ipynb"
OUTPUT = ROOT / "NuGA-MATLAB" / "tests" / "data_tutorial.json"

RTOL = 1e-10
ATOL = 1e-12


# ----------------------------------------------------------------------------- matplotlib stub
class _Stub:
    """Accepts any attribute access, call, indexing or iteration (two items, for fig, ax = ...)."""

    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return _Stub()

    def __getattr__(self, name):
        return _Stub()

    def __getitem__(self, key):
        return _Stub()

    def __iter__(self):
        return iter([_Stub(), _Stub()])


def _install_matplotlib_stub():
    for name in ("matplotlib", "matplotlib.pyplot", "matplotlib.colors", "mpl_toolkits",
                 "mpl_toolkits.mplot3d", "mpl_toolkits.mplot3d.art3d"):
        module = types.ModuleType(name)
        module.__getattr__ = lambda attr: _Stub()  # PEP 562 module-level __getattr__
        sys.modules[name] = module


# ----------------------------------------------------------------------------- checks
CHECKS = []


def check(cell, part, cid, py, matlab, printed, kind="num", rtol=RTOL, atol=ATOL):
    """Register a check of notebook cell `cell`, ported in tutorial/<part>.m."""
    CHECKS.append(dict(cell=cell, part=part, id=cid, py=py, matlab=matlab,
                       printed=[printed] if isinstance(printed, str) else list(printed),
                       kind=kind, rtol=rtol, atol=atol))


P1, P2, P3, P4 = "NuGA_Tutorial_Part1", "NuGA_Tutorial_Part2", "NuGA_Tutorial_Part3", "NuGA_Tutorial_Part4"
P5, P6, P7, P8 = "NuGA_Tutorial_Part5", "NuGA_Tutorial_Part6", "NuGA_Tutorial_Part7", "NuGA_Tutorial_Part8"
P9 = "NuGA_Tutorial_Part9"

# ---- Part I: quadratic spaces
FAM = "list(metric_families.values())"
check(4, P1, "s01_family_diagonals", f"np.concatenate([s.get_metric_matrix_diagonal() for s in {FAM}])",
      "cell2mat(cellfun(@(s) s.getMetricMatrixDiagonal(), familySpaces(:), 'UniformOutput', false))",
      ["diag=[1. 1. 1.]", "diag=[ 1.  1.  1. -1.]", "diag=[ 1. -1. -1. -1.]", "diag=[-1. -1. -1.]"])
check(4, P1, "s01_family_ranks", f"[s.metric_rank for s in {FAM}]", "cellfun(@(s) s.MetricRank, familySpaces)",
      ["rank=3", "rank=4"])
check(4, P1, "s01_family_degenerate", f"[bool(s.is_degenerate) for s in {FAM}]",
      "cellfun(@(s) s.IsDegenerate, familySpaces)", ["degenerate=True", "degenerate=False"], "bool")
check(4, P1, "s01_family_definite", f"[bool(s.is_definite) for s in {FAM}]",
      "cellfun(@(s) s.IsDefinite, familySpaces)", ["definite=True", "definite=False"], "bool")
check(4, P1, "s01_family_minkowski", f"[bool(s.is_minkowski) for s in {FAM}]",
      "cellfun(@(s) s.IsMinkowski, familySpaces)", ["minkowski=True"], "bool")
check(4, P1, "s01_family_galilean", f"[bool(s.is_galilean) for s in {FAM}]",
      "cellfun(@(s) s.IsGalilean, familySpaces)", ["galilean=True"], "bool")
check(5, P1, "s01_from_signature", "mixed.get_metric_matrix_diagonal()", "mixedSignature.getMetricMatrixDiagonal()",
      "from_signature(2,1,1): [ 1.  1. -1.  0.]")
check(5, P1, "s01_from_signature_flags", "[mixed.dimensions, bool(mixed.is_degenerate)]",
      "[mixedSignature.Dimensions, mixedSignature.IsDegenerate]", "dimensions = 4 | degenerate = True")
check(5, P1, "s01_grassmann_metric", "engine.get_metric_matrix()", "engine.getMetricMatrix()",
      "GrassmannSpace identity metric")
check(7, P1, "s02_minkowski_products", "[mink2.inner_product(u, v), mink2.norm_squared(u)]",
      "[mink2.innerProduct(u, v), mink2.normSquared(u)]", ["<u,v>_M      = -1.0", "q(u) = <u,u> = 3.0"])
check(7, P1, "s02_null_tests",
      "[mink2.is_null_vector(np.array([1.0, 1.0])), mink2.is_null_vector(np.array([1.0, 0.5])),"
      " gal3.is_null_vector(np.array([0.0, 0.0, 1.0])), gal3.is_null_vector(np.array([1.0, 0.0, 0.0]))]",
      "[mink2.isNullVector([1; 1]), mink2.isNullVector([1; 0.5]), gal3.isNullVector([0; 0; 1]),"
      " gal3.isNullVector([1; 0; 0])]",
      ["null (1,1)?   True", "null (1,0.5)? False", "radical vector e3 null? True | non-radical e1 null? False"],
      "bool")
check(8, P1, "s02_sta_metric", "[sta.inner_product(u4, v4), sta.norm_squared(u4), sta.norm(u4),"
      " sta.distance_squared(u4, v4), sta.norm_squared(light)]",
      "[sta.innerProduct(u4, v4), sta.normSquared(u4), sta.norm(u4), sta.distanceSquared(u4, v4),"
      " sta.normSquared(light)]",
      ["<u, v>      = -1.0", "||u||^2     = -4.0", "||u||       = 2.0", "dist^2(u,v) = -1.0", "q = 0.0"])
check(8, P1, "s02_sta_null", "sta.is_null_vector(light)", "sta.isNullVector(light)",
      "is_null((1,0,0,1)) = True", "bool")
check(8, P1, "s02_covector", "sta.get_metric_weighted_vector(u4)", "sta.getMetricWeightedVector(u4)",
      "M @ u = [ 1.  2.  0. -3.]")
check(12, P1, "s04_tolerance_text", "repr(default_tol)", "defaultTol.toString()",
      "default set for n=3: NumericalLinearAlgebraTolerances(dimensions=3, zero=1e-12, geometric=1e-09,"
      " equivalence=1e-10, convergence=1e-13, rank=1e-10)", "text")
check(12, P1, "s04_tolerance_defaults",
      "[default_tol.zero, default_tol.geometric, default_tol.equivalence, default_tol.convergence,"
      " default_tol.rank, Tolerances.from_dimensions(4).metric_check_tolerance(4)]",
      "[defaultTol.Zero, defaultTol.Geometric, defaultTol.Equivalence, defaultTol.Convergence, defaultTol.Rank,"
      " nuga.NumericalLinearAlgebraTolerances.fromDimensions(4).metricCheckTolerance(4)]",
      ["1e-12 1e-09 1e-10 1e-13 1e-10", "metric_check_tolerance(4): 1e-09"], atol=0.0)
check(12, P1, "s04_near_null_q", "mink2.norm_squared(near_null)", "nearNullQ",
      "q(near_null) = -2.0000001011677345e-07", atol=0.0)
check(12, P1, "s04_tolerance_null_tests",
      "[strict.is_null_vector(near_null), loose.is_null_vector(near_null), big_zero.is_null_vector(near_null4),"
      " sta.is_null_vector(near_null4)]",
      "[strict.isNullVector(nearNull), loose.isNullVector(nearNull), bigZero.isNullVector(nearNull4),"
      " sta.isNullVector(nearNull4)]",
      ["null with default tolerances? False", "null with widened equivalence? True",
       "is_null with zero=0.5   : True", "is_null with zero=1e-12 : False"], "bool")

# ---- Part II: subspaces (blades)
check(14, P2, "s05_plane", "[plane.subspace_dimensions, plane.weight]", "[plane.SubspaceDimensions, plane.Weight]",
      "plane: grade 2 | weight (area) = 1.0")
check(14, P2, "s05_plane_basis", "plane.basis_matrix", "plane.BasisMatrix", "orthonormal basis Q:")
check(14, P2, "s05_vector_blade", "np.concatenate([[xvec.weight], xvec.to_vector()])",
      "[xvec.Weight; xvec.toVector()]", "vector blade: weight = 2.0 | to_vector = [0. 0. 2.]")
check(14, P2, "s05_vector_text", "str(u)", "uBlade.toString()", "vector u: <1> | grade 1 | weight 1.0", "text")
check(14, P2, "s05_nonunit_vector", "np.concatenate([[A.weight], A.basis_matrix.ravel()])",
      "[A.Weight; A.BasisMatrix]", ["A: |w| = 3.741657", "direction = [ 0.8018 -0.2673  0.5345]"])
check(14, P2, "s05_dependent_and_zero",
      "[dependent.subspace_dimensions, dependent.weight, zero_col.subspace_dimensions, zero_col.weight]",
      "[dependent.SubspaceDimensions, dependent.Weight, zeroCol.SubspaceDimensions, zeroCol.Weight]",
      ["dependent columns -> grade 1 | weight = 2.236068", "zero column -> grade 0 | weight 0.0"])
check(14, P2, "s05_scalar_text", "str(e3.scalar(2.5))", "e3.scalar(2.5).toString()", "scalar(2.5): 2.5", "text")
check(14, P2, "s05_pseudoscalar_grade", "e3.pseudoscalar(1.0).subspace_dimensions",
      "e3.pseudoscalar(1.0).SubspaceDimensions", "pseudoscalar(1.0) has grade 3")
check(15, P2, "s05_parallelogram_weight", "S.weight", "S.Weight", "blade weight = 3.090696 | |A x B| = 3.090696")
for k, (a, b, txt) in enumerate([("P1", "P2", "P1 vs P2 (swapped)     -> {'same span': True, 'negative': True,"
                                                " 'same unoriented': True}"),
                                  ("P1", "P3", "P1 vs P3 (weight 4)    -> {'same span': True,"
                                               " 'same oriented span': True}"),
                                  ("P1", "P4", "P1 vs P4 (yz)          -> none of the five")]):
    check(18, P2, f"s06_sameness_{a}_{b}", f"[bool(x) for x in sameness({a}, {b}).values()]",
          f"[{a}.isSameSpan({b}), {a}.isSameOrientedSpan({b}), {a}.isSameSubspace({b}),"
          f" {a}.isNegativeSubspace({b}), {a}.isSameUnorientedSubspace({b})]", txt, "bool")
check(18, P2, "s06_relative_scale", "P1.get_relative_scale(P3)", "P1.getRelativeScale(P3)",
      "relative scale: P1 = lambda * P3 with lambda = 0.25")
check(18, P2, "s06_containment",
      "[plane.contains_vector(np.array([3.0, -1.0, 0.0])), plane.contains_vector(np.array([3.0, -1.0, 1.0])),"
      " P1.contains(e3.subspace(np.array([[1.0], [1.0], [0.0]]))), P1.contains_vector(e3_),"
      " P1.is_orthogonal_to(e3.vector(0.0, 0.0, 1.0)), P1.is_orthogonal_to(P4)]",
      "[plane.containsVector([3; -1; 0]), plane.containsVector([3; -1; 1]), P1.contains(e3.subspace([1; 1; 0])),"
      " P1.containsVector(I3(:, 3)), P1.isOrthogonalTo(e3.vector(0, 0, 1)), P1.isOrthogonalTo(P4)]",
      ["contains (3,-1,0) : True", "contains (3,-1,1) : False", "P1 contains the line (1,1,0)? True",
       "P1 contains e3?               False", "P1 orthogonal to e3 axis?     True",
       "P1 orthogonal to P4?          False"], "bool")
check(18, P2, "s06_isoclinic_angles",
      "np.concatenate([P12.get_principal_angles(tilted_plane(0.3, 0.3)),"
      " P12.get_principal_angles(tilted_plane(0.3, 0.7))])", "[anglesEqual; anglesUnequal]",
      ["angles to (0.3, 0.3)-tilted plane: [0.3 0.3]", "angles to (0.3, 0.7)-tilted plane: [0.3 0.7]"])
check(18, P2, "s06_isoclinic_flags",
      "[P12.is_isoclinic_to(tilted_plane(0.3, 0.3)), P12.is_isoclinic_to(tilted_plane(0.3, 0.7))]",
      "isoclinicFlags",
      ["-> isoclinic: True", "-> isoclinic: False"], "bool")
check(20, P2, "s07_outer_products",
      "[ab.subspace_dimensions, ab.weight, (a ^ b ^ c).weight, (a ^ a).weight, volume.subspace_dimensions,"
      " volume.weight, (plane ^ plane).weight]",
      "[ab.SubspaceDimensions, ab.Weight, va.gaOp(vb).gaOp(vc).Weight, va.gaOp(va).Weight,"
      " volume3.SubspaceDimensions, volume3.Weight, plane.gaOp(plane).Weight]",
      ["a ^ b : grade 2 | weight 1.0", "a ^ b ^ c : weight (volume) = 1.0", "a ^ a is the zero blade? True",
       "plane ^ (2 e3): grade 3 | weight 2.0", "outer with itself: 0.0 (zero blade)"])
check(20, P2, "s07_scalar_products", "[a.ga_sp(a).weight, a.ga_sp(ab).weight, plane.ga_sp(plane).weight]",
      "[va.gaSp(va).Weight, va.gaSp(ab).Weight, plane.gaSp(plane).Weight]",
      ["a * a (scalar product) = 1.0", "a * (a ^ b) is zero (grades differ): True", "plane * plane = -1.0"])
check(20, P2, "s07_contractions",
      "np.concatenate([a.left_contraction(ab).to_vector(), ab.right_contraction(b).to_vector(),"
      " [a.left_contraction(c).weight, c.left_contraction(volume).subspace_dimensions,"
      " c.left_contraction(volume).weight, plane.left_contraction(volume).subspace_dimensions]])",
      "[va.leftContraction(ab).toVector(); ab.rightContraction(vb).toVector(); va.leftContraction(vc).Weight;"
      " zVolume.SubspaceDimensions; zVolume.Weight; plane.leftContraction(volume3).SubspaceDimensions]",
      ["a _| (a ^ b) = [0. 1. 0.] (= b)", "(a ^ b) _| b = [ 1. -0. -0.] (= a)",
       "a _| c (orthogonal) weight = 0.0", "z _| volume   : grade 2 | weight 2.0", "plane _| volume: grade 1"])
check(22, P2, "s08_involution_signs",
      "[[e4.subspace(E4[:, :k], weight=2.0).ga_reverse().weight / 2.0,"
      " e4.subspace(E4[:, :k], weight=2.0).ga_grade_involution().weight / 2.0,"
      " e4.subspace(E4[:, :k], weight=2.0).ga_clifford_conjugate().weight / 2.0] for k in range(5)]",
      "involutionSigns", [" 2 |   2   |      -1      |        +1        |      -1",
                          " 3 |   3   |      -1      |        -1        |      +1"])
check(22, P2, "s08_inverse", "np.concatenate([inv_v2.basis_matrix.ravel(), [inv_v2.weight, v2.ga_sp(inv_v2).weight]])",
      "[invV2.BasisMatrix; invV2.Weight; v2.gaSp(invV2).Weight]",
      ["inverse of 2 e1 has basis [1. 0. 0. 0.] weight 0.5", "check  (2 e1) * inverse = scalar 1.0"])
check(22, P2, "s08_duals",
      "np.concatenate([plane_xy.hodge_dual().to_vector(), plane_xy.complement().to_vector(),"
      " [plane_xy.ga_undual().weight, plane_xy.ga_dual().weight,"
      " plane_xy.subspace_dimensions + plane_xy.dual_subspace_dimensions, (plane ^ n_dual).weight]])",
      "[planeXY.hodgeDual().toVector(); planeXY.complement().toVector(); planeXY.gaUndual().Weight;"
      " planeXY.gaDual().Weight; planeXY.SubspaceDimensions + planeXY.DualSubspaceDimensions;"
      " plane.gaOp(nDual).Weight]",
      ["Hodge dual of the xy-plane : [0. 0. 1.]", "complement of the xy-plane : [0. 0. 1.]",
       "undual weight, dual weight : -1.0 1.0", "dimension check: k + (n - k) = 3",
       "(plane ^ dual).weight   : 1.0"])
check(24, P2, "s09_join_meet",
      "[join.subspace_dimensions, meet.subspace_dimensions, P.symmetric_difference(Q).subspace_dimensions,"
      " j1.subspace_dimensions, m1.subspace_dimensions, line_x.meet(line_y).subspace_dimensions]",
      "[joinPQ.SubspaceDimensions, meetPQ.SubspaceDimensions, Pxy.symmetricDifference(Qtilt).SubspaceDimensions,"
      " j1.SubspaceDimensions, m1.SubspaceDimensions, lineX.meet(lineY).SubspaceDimensions]",
      ["join grade: 3 | meet grade: 1", "symmetric difference grade: 2", "join(x-line, yz-plane) grade : 3",
       "meet(x-line, yz-plane) grade : 0", "meet(x-line, y-line) grade   : 0"])
check(24, P2, "s09_meet_direction", "meet.basis_matrix.ravel()", "meetPQ.BasisMatrix",
      "meet direction: [1. 0. 0.]", "abs")
check(24, P2, "s09_quotient", "quotient.to_vector()", "quotient.toVector()",
      "quotient of xy-plane by e1: [ 0. -1.  0.]")
check(27, P2, "s10_sums",
      "np.concatenate([[s.weight], v_sum.to_vector(), [v_sum.weight, mixed.subspace_dimensions, mixed.weight]])",
      "[sumParallel.Weight; vSum.toVector(); vSum.Weight; mixedSum.SubspaceDimensions; mixedSum.Weight]",
      ["weight of sum of parallel planes: 7.0", "e1 + e2 -> [1. 1. 0.]  weight 1.414213562373",
       "xy-plane + yz-plane (grade n-1): grade 2 | weight 1.414213562373"])
check(27, P2, "s10_sum_error", "error_of(lambda: e4.basis_subspace(0, 1) + e4.basis_subspace(2, 3))",
      "{sumError.identifier, sumError.message}",
      "e12 + e34 in R^4 raises RuntimeError: Subspaces are not parallel. Addition would result in a"
      " mathematically invalid or mixed-grade structure.", "error")
check(29, P2, "s11_projection_r2", "np.concatenate([proj, rej, refl])", "[proj; rej; refl]",
      ["projection  P v = [1. 1.]", "rejection   (I-P) v = [ 1. -1.]", "reflection  (2P-I) v = [0. 2.]"])
check(30, P2, "s11_projection_r3",
      "np.concatenate([pj, rj, diag_line.reflect_vector(p3), plane.reflect_vector(p3)])",
      "[pj; rj; diagLine.reflectVector(p3); plane.reflectVector(p3)]",
      ["projection  : [2. 2. 0.]", "rejection   : [ 1. -1.  2.]", "reflection in line  : [ 1.  3. -2.]",
       "reflection in plane : [ 3.  1. -2.]"])
check(30, P2, "s11_projection_matrix", "plane.get_projection_matrix()", "plane.getProjectionMatrix()",
      "projection matrix P:")
check(30, P2, "s11_reflection_matrix", "plane.get_reflection_matrix()", "plane.getReflectionMatrix()",
      "reflection matrix R = 2P - I:")
check(31, P2, "s11_minkowski_projection", "pz", "pz",
      "projection of (0,1) onto the spacelike line: [-0.6667 -0.3333]")
check(32, P2, "s11_hyperplane_reflection", "mirrored.basis_matrix", "mirrored.BasisMatrix",
      "plane reflected in hyperplane x+y=0:")
check(34, P2, "s12_principal_angles", "np.asarray(plane.get_principal_angles(tilted))", "tiltAngles",
      "angles to tilted plane: [0.0, 0.523599]")
check(34, P2, "s12_distances",
      "[plane.get_gap_distance(tilted), plane.get_chordal_distance(tilted), plane.get_geodesic_distance(tilted),"
      " plane.get_blade_distance(tilted), plane.get_volume_overlap(tilted)]",
      "[tiltDistances, plane.getBladeDistance(tilted), plane.getVolumeOverlap(tilted)]",
      ["gap / chordal / geodesic: 0.5 0.5 0.37024", "blade distance        : 0.517638",
       "volume overlap        : 0.866025"])
check(37, P2, "s13_slerp_lines",
      "np.array([Lx.slerp(Ly, t).basis_matrix.ravel() for t in (0.0, 0.25, 0.5, 0.75, 1.0)])",
      "slerpDirections'", ["t = 0.25:  direction = [0.9239 0.3827 0.    ]",
                           "t = 0.50:  direction = [0.7071 0.7071 0.    ]"])
check(37, P2, "s13_karcher_two_lines", "mean2.basis_matrix.ravel()", "mean2.BasisMatrix",
      "mean of (1,0,0) and (0.9,0.35,0.2)/|.|: [0.9779 0.1815 0.1037]", "abs")
check(37, P2, "s13_karcher_angles",
      "np.concatenate([mean2.get_principal_angles(Lx), mean2.get_principal_angles(Lz)])", "mean2Angles",
      "angles of mean to both inputs: [0.2106] [0.2106]")
check(46, P2, "s15_sphere_from_random_points", "np.concatenate([c_fit, [r_fit]])", "[cFit; rFit]",
      ["fitted centre: [ 1.  -0.5  2. ]", "fitted radius: 2.0"])
check(46, P2, "s15_sphere_unit_points",
      "np.concatenate([[sphere_dir.subspace_dimensions], sphere_c, [sphere_r]])",
      "[sphereDir.SubspaceDimensions; sphereC; sphereR]",
      ["sphere direction blade: grade 3", "least-squares centre    : [0. 0. 0.]  radius 1.0"])

# ---- Part III: other metric layouts
check(49, P3, "s16_sylvester_signs", "syl.base_metric_space.get_metric_matrix_diagonal()", "etaSyl",
      "canonical signs eta : [-1.  1.  1.]")
check(49, P3, "s16_sylvester_scalings", "syl.squared_scaling_vector", "sSq",
      "squared scalings s  : [1.3028 2.3028 3.    ]")
check(49, P3, "s16_sylvester_flags", "[syl.is_definite, syl.is_euclidean, syl.is_minkowski]",
      "[syl.IsDefinite, syl.IsEuclidean, syl.IsMinkowski]",
      "definite = False | Euclidean = False | Minkowski = False", "bool")
check(49, P3, "s16_sylvester_frame", "syl.orthogonal_frame", "Qo", "orthogonal frame Q:", "abs")
check(50, P3, "s16_base_inner_products",
      "[syl.inner_product(x_pt, y_pt), syl.base_metric_space.inner_product(xb, yb)]",
      "[syl.innerProduct(xPt, yPt), syl.BaseMetricSpace.innerProduct(xb, yb)]",
      ["<x,y>_g                = 4.5", "<Tx,Ty> in base space  = 4.5"])
check(50, P3, "s16_diagonal_metric", "diag_space.get_metric_matrix()", "diagSpace.getMetricMatrix()",
      "diagonal([1,-2,0]) metric:")
check(51, P3, "s16_conjugated_isometry", "syl.is_metric_isometry(R_user)", "syl.isMetricIsometry(RUser)",
      "conjugated matrix is an isometry of M: True", "bool")
check(51, P3, "s16_bivector_to_user", "Cb", "Cb", "bivector mapped to user coords:", "abs")
check(53, P3, "s17_gram_after", "B.T @ g @ B", "Borth' * g * Borth", "Gram after (diagonal in the same metric):",
      atol=1e-11)
check(55, P3, "s18_witt_metric", "w21.metric_matrix", "w21.MetricMatrix", "Witt metric (2,1):")
check(55, P3, "s18_witt_counts", "[w21.null_pair_count, w21.tail_dimensions, w21.tail_sign]",
      "[w21.NullPairCount, w21.TailDimensions, w21.TailSign]",
      "null pairs: 1 | tail dimensions: 1 | tail sign: 1.0")
check(55, P3, "s18_witt_null_tests",
      "[w21.is_null_vector(np.array([1.0, 0.0, 0.0])), w21.is_null_vector(np.array([1.0, 1.0, 0.0])),"
      " w21.is_null_vector(np.array([1.0, -1.0, 0.0]))]",
      "[w21.isNullVector([1; 0; 0]), w21.isNullVector([1; 1; 0]), w21.isNullVector([1; -1; 0])]",
      ["e1 null?       True", "(1,1,0) null?  False", "(1,-1,0) null? False"], "bool")
check(55, P3, "s18_canonical_diagonal", "D", "D", "canonical diagonal D: [ 1.  1. -1.]")
check(55, P3, "s18_witt_inner_products",
      "[w21.inner_product(xw, yw), w21.canonical_space.inner_product(w21.map_vector_to_canonical(xw),"
      " w21.map_vector_to_canonical(yw))]",
      "[w21.innerProduct(xw, yw), w21.CanonicalSpace.innerProduct(w21.mapVectorToCanonical(xw),"
      " w21.mapVectorToCanonical(yw))]", ["<x,y> Witt      = 4.5", "<x,y> canonical = 4.5"])
check(56, P3, "s18_witt_minkowski_metric", "w.get_metric_matrix()", "wmk4.getMetricMatrix()", "metric matrix:")
check(56, P3, "s18_witt_minkowski_values",
      "[w.null_pair_count, w.tail_dimensions, w.tail_sign, w.inner_product(u, v), w.norm_squared(u),"
      " w.norm_squared(v)]",
      "[wmk4.NullPairCount, wmk4.TailDimensions, wmk4.TailSign, wmk4.innerProduct(uw, vw), wmk4.normSquared(uw),"
      " wmk4.normSquared(vw)]",
      ["null pairs r = 1  tail t = 2  tail sign = 1.0", "<u, v> = 1.0   <u, u> = 0.0   <v, v> = 0.0"])
check(56, P3, "s18_witt_to_canonical", "xc", "uCanonical", "u in canonical coordinates: [0.7071 0.     0.     0.7071]")
check(58, P3, "s19_witt_plane_q",
      "[w.norm_squared(np.pad(vec, (0, 2))) for vec in [np.array([1.0, 0.0]), np.array([2.0, 0.5]),"
      " np.array([1.0, 1.0])]]", "wittPlaneQ",
      ["q(np.float64(1.0), np.float64(0.0)) = 0", "q(np.float64(2.0), np.float64(0.5)) = 2"])
check(60, P3, "s20_witt_converter_vector", "v_m", "vM", "Witt e0 -> canonical coordinates: [0.7071 0.     0.     0.7071]")
check(60, P3, "s20_witt_converter_subspace", "[sc.subspace_dimensions, sc.weight]", "[sc.SubspaceDimensions, sc.Weight]",
      "subspace converted: 2 1.0")
check(60, P3, "s20_witt_converter_bivector", "wc.witt_to_metric_bivector_coefficients(Cw)", "CwMetric",
      "bivector coefficients (C -> S C S^T):")
check(61, P3, "s20_inertia_diagonal", "inertia.inertia_space_base.get_metric_matrix_diagonal()",
      "inertia.InertiaSpaceBase.getMetricMatrixDiagonal()", "inertia form diagonal: [-1.  1.  1.]")
check(61, P3, "s20_diagonal_converter_error", "error_of(lambda: SymmetricToDiagonalConverter(syl))",
      "{diagonalConverterError.identifier, diagonalConverterError.message}",
      "RuntimeError: The metric eigenvalues must be -1, 0 or +1; use SymmetricToInertiaConverter for other"
      " metrics.", "error")
check(62, P3, "s20_bilinear_inner_products",
      "[source.inner_product(p_src, q_src), target.inner_product(bil.to_target(p_src), bil.to_target(q_src))]",
      "[source.innerProduct(pSrc, qSrc), target.innerProduct(bil.toTarget(pSrc), bil.toTarget(qSrc))]",
      ["source inner product : -4.5", "target inner product : -4.5"], rtol=1e-9)
check(62, P3, "s20_bilinear_isometry", "bil.is_isometry", "bil.IsIsometry", "is_isometry: True", "bool")

# ---- Part IV: bivectors and the Lie algebra
check(64, P4, "s21_rotation_generator", "B_rot.generator_matrix", "BRot.GeneratorMatrix", "generator L = C M:")
check(64, P4, "s21_boost_generator", "L_boost", "LBoost", "[[0. 1.]\n [1. 0.]]")
check(65, P4, "s21_outer_product_coefficients", "Bxy.coefficients_matrix", "Bxy.CoefficientsMatrix", "C of e1^e2:")
check(65, P4, "s21_outer_product_norms", "[Bxy.norm_squared(), Bxy.magnitude()]",
      "[Bxy.normSquared(), Bxy.magnitude()]", "<B,B> = 1.0  magnitude = 1.0")
check(65, P4, "s21_boost_plane_generator", "boost_plane.generator_matrix", "boostPlane.GeneratorMatrix",
      "boost L = C M (time axis is last, eta = (1,1,1,-1)):")
check(67, P4, "s22_structure_constants", "(Jx.commutator(Jy) + Jz).coefficients_matrix",
      "JxyPlusJz.CoefficientsMatrix", "[Jx, Jy] + Jz  (should be 0):")
check(67, P4, "s22_commutator", "X3.commutator(Y3).coefficients_matrix", "X3.commutator(Y3).CoefficientsMatrix",
      "[X,Y] from the library:")
check(67, P4, "s22_killing_ratios", "ratios", "killingRatios", "Killing form / trace form for each pair: [1. 1. 1. 1.]")
check(67, P4, "s22_killing_form", "Jx.killing_form(Jx)", "Jx.killingForm(Jx)", "K(Jx, Jx) = -2.0")
check(68, P4, "s22_bch_exponents", "[slope_first, slope_bch]", "[slopeFirst(1), slopeBch(1)]",
      "fitted error exponent: first order X+Y -> 2.00, bch_combinator -> 5.00", atol=5e-3)
check(70, P4, "s23_simple_flags",
      "[simple.is_simple_blade(), B_simple.is_simple_blade(), B_double.is_simple_blade(),"
      " double_rot.is_simple_blade(), simple2.is_simple_blade()]",
      "[simpleB.isSimpleBlade(), BSimple.isSimpleBlade(), BDouble.isSimpleBlade(), doubleRot.isSimpleBlade(),"
      " simple2.isSimpleBlade()]",
      ["is_simple = True", "two planes:          is_simple = False", "double rotation: simple? False",
       "simple blade: simple? True"], "bool")
check(70, P4, "s23_pfaffians",
      "[B_double.pfaffian_value(), np.linalg.det(B_double.coefficients_matrix), double_rot.pfaffian_value(),"
      " double_rot.magnitude(), simple2.pfaffian_value()]",
      "[BDouble.pfaffianValue(), det(BDouble.CoefficientsMatrix), doubleRot.pfaffianValue(),"
      " doubleRot.magnitude(), simple2.pfaffianValue()]",
      ["Pfaffian of the two-plane bivector: 1.0", "Pf(C)^2 == det C: 1.0 == 1.0", "Pfaffian = 2.0",
       "|B| = 2.236067977", "Pfaffian = 0.0"])
check(70, P4, "s23_plane_rates",
      "np.concatenate([[float(p[2]) for p in B_double.canonical_plane_list],"
      " [float(p[2]) for p in double_rot.canonical_plane_list]])",
      "[[doublePlanes.W], [doubleRotPlanes.W]]",
      ["canonical plane coefficients of B_double: [2.0, 0.5]", "rate w = 1.0", "rate w = 2.0"])
check(70, P4, "s23_plane_vectors",
      "np.array([np.concatenate([p[0], p[1]]) for p in double_rot.canonical_plane_list])",
      "[doubleRotPlanes(1).U1(:)', doubleRotPlanes(1).U2(:)'; doubleRotPlanes(2).U1(:)', doubleRotPlanes(2).U2(:)']",
      ["plane: u = [1. 0. 0. 0.], v = [0. 1. 0. 0.]", "plane: u = [0. 0. 1. 0.], v = [0. 0. 0. 1.]"], "abs")
check(70, P4, "s23_decomposed_blades",
      "[[b.subspace_dimensions, b.weight] for b in simple2.decompose_to_blades()]",
      "[simple2Blades{1}.SubspaceDimensions, simple2Blades{1}.Weight]", "decomposed to blades: [(2, 2.0)]")
check(74, P4, "s24_boost_exponential", "B_boost.apply_exponential(eta, np.array([1.0, 0.0]))", "boostedE1",
      "Minkowski bivector apply_exponential(eta, e1) = [1.4331 1.0265]")
check(79, P4, "s24_boost_matrix", "m_boost", "mBoost", "[[ 1.1276  0.      0.     -0.5211]")
check(79, P4, "s24_boost_properties", "[boost.is_proper_rotation, boost.count]", "[boost.IsProperRotation, boost.Count]",
      "proper rotation    : True  reflections: 2")
check(79, P4, "s24_boosted_event", "boost.map_vector(event)", "boostedEvent",
      "boosted event      : [ 2.2553  0.      0.     -1.0422]")
check(82, P4, "s25_slerp_flags",
      "[np.allclose(B_xy.slerp(B_yz, 0.0).coefficients_matrix, B_xy.coefficients_matrix),"
      " np.allclose(B_xy.slerp(B_yz, 1.0).coefficients_matrix, B_yz.coefficients_matrix), mid.is_simple_blade()]",
      "[norm(BXY.slerp(BYZ, 0.0).CoefficientsMatrix - BXY.CoefficientsMatrix, 'fro') < 1e-12,"
      " norm(BXY.slerp(BYZ, 1.0).CoefficientsMatrix - BYZ.CoefficientsMatrix, 'fro') < 1e-12,"
      " midBivector.isSimpleBlade()]",
      ["slerp at t=0 reproduces B_xy: True", "slerp at t=1 reproduces B_yz: True", "midpoint is simple: True"],
      "bool")

# ---- Part V: similitudes
check(85, P5, "s27_composed_rotation", "[Rc.is_rotation(), Rc.is_proper_rotation]",
      "[Rc.isRotation(), Rc.IsProperRotation]", "composition is a rotation: True | proper: True", "bool")
check(85, P5, "s27_rotation_angle", "angle_c", "angleC", "rotation angle from the matrix: 1.2")
check(85, P5, "s27_composed_matrix", "Mc", "Mc", "matrix equals M_b @ M_a (a applied first): True")
check(86, P5, "s27_reflection_image", "S.map_vector(np.array([2.0, 0.0, 1.0]))", "Sx.mapVector([2; 0; 1])",
      "S(2, 0, 1) = [ 0. -2.  1.]")
check(86, P5, "s27_rotation_images",
      "np.concatenate([(r2 * r1).map_vector(np.array([1.0, 0, 0])), (r1 * r1).map_vector(np.array([1.0, 0, 0])),"
      " (r1 * r1 * r1 * r1).map_vector(np.array([1.0, 0, 0])), comp.map_vector(np.array([1.0, 0, 0]))])",
      "[r21.mapVector([1; 0; 0]); r11.mapVector([1; 0; 0]); r1111.mapVector([1; 0; 0]); comp.mapVector([1; 0; 0])]",
      ["(r2 * r1) e1 = [0. 0. 1.]", "(r1 * r1) e1 = [-1.  0.  0.]", "(r1 * r1 * r1 * r1) e1 = [1. 0. 0.]",
       "composite rotation e1 -> [0.5    0.6124 0.6124]"])
check(86, P5, "s27_r1_properties", "[r1.get_primary_rotation_angle(), r1.count, float(r1.is_proper_rotation)]",
      "[r1.getPrimaryRotationAngle(), r1.Count, r1.IsProperRotation]",
      "r1: primary angle = 1.570796326795  reflections = 2  proper = True")
check(89, P5, "s28_outermorphism_scales",
      "[S2.scaling_factor, abs(P3_mapped.weight), big_cube.weight, refl_map.norm_squared() / Bxy.norm_squared()]",
      "[S2.ScalingFactor, abs(P3Mapped.Weight), bigCube.Weight, BxyMapped.normSquared() / Bxy.normSquared()]",
      ["scaling factor: 2.0", "plane weight before and after: 1.0 4.0", "pseudoscalar weight under scale 2: 8.0",
       "bivector norm scales by s^2: 16.0"])
check(91, P5, "s29_rotation_log", "r1.get_logarithm_matrix()", "r1.getLogarithmMatrix()",
      "log of r1 (generator matrix):")
check(91, P5, "s29_rotation_log_bivector", "lb.coefficients_matrix", "logR1.CoefficientsMatrix", "as a bivector:")
check(91, P5, "s29_rotation_eigenvalues", "np.array([[z.real for z in eigs], [z.imag for z in eigs]])",
      "[real(rot3dValues); imag(rot3dValues)]",
      "eigenvalues of 2 rad rotation: ['-0.416147-0.909297j', '-0.416147+0.909297j', '1.000000+0.000000j']")
check(91, P5, "s29_invariant_planes",
      "[p.subspace_dimensions for p in rot3d.get_invariant_bivector_subspaces()]",
      "cellfun(@(p) p.SubspaceDimensions, invariantPlanes)", "invariant plane (rotation plane) grade: 2")
check(91, P5, "s29_identity_component_r1", "[r1.is_in_identity_component(), r1.has_bivector_logarithm()]",
      "[r1.isInIdentityComponent(), r1.hasBivectorLogarithm()]", "in identity component : True  has log: True",
      "bool")
check(92, P5, "s29_identity_component",
      "[Rot2.is_in_identity_component(), Refl2.is_in_identity_component(), Rot2.has_bivector_logarithm(),"
      " mink2.is_isometry(B_eta), Boost.is_in_identity_component()]",
      "[Rot2.isInIdentityComponent(), Refl2.isInIdentityComponent(), Rot2.hasBivectorLogarithm(),"
      " mink2.isIsometry(BEta), Boost.isInIdentityComponent()]",
      ["rotation in identity component: True | reflection: False", "rotation has a logarithm: True",
       "boost is an isometry of diag(1,-1): True", "boost in identity component: True"], "bool")
check(92, P5, "s29_rotation2_log", "Rot2.get_logarithm_bivector().coefficients_matrix",
      "Rot2.getLogarithmBivector().CoefficientsMatrix", "log of the rotation (coefficients):")
check(92, P5, "s29_boost_log", "Boost.get_logarithm_matrix()", "boostLog", "logarithm matrix:")
check(94, P5, "s30_eigenvalue_moduli",
      "np.concatenate([np.abs(eig_rot), np.sort(np.real(eig_boost))])", "[abs(eigRot), sort(real(eigBoost))]",
      ["moduli: [1. 1. 1.]", "boost eigenvalues   : [0.4066+0.j 2.4596+0.j]"])
check(96, P5, "s31_scaled_reflection",
      "np.concatenate([scaled.map_vector(np.array([1.0, 1.0, 0.0])),"
      " scaled.get_inverse().map_vector(np.array([-2.0, 2.0, 0.0])), [scaled.scaling_factor]])",
      "[scaled.mapVector([1; 1; 0]); scaled.getInverse().mapVector([-2; 2; 0]); scaled.ScalingFactor]",
      ["2 * reflection applied to (1,1,0): [-2.  2.  0.]", "scale s = 2.0  inverse undoes it: [1. 1. 0.]"])
check(96, P5, "s31_scaled_flags", "[scaled.is_scaled_rotation(), scaled.is_rotation()]",
      "[scaled.isScaledRotation(), scaled.isRotation()]", "is a scaled rotation: False  is a rotation: False", "bool")
check(96, P5, "s31_similarity_test", "list(e3.is_similarity(scaled.get_similarity_matrix()))",
      "[isSim, simSigma]", "similarity test of sR: (True, 4.0)")
check(97, P5, "s31_versors_from_matrices",
      "np.concatenate([[back.count, sim.scaling_factor], sim.map_vector(np.array([1.0, 0, 0]))])",
      "[back.Count; simFromMatrix.ScalingFactor; simFromMatrix.mapVector([1; 0; 0])]",
      ["recovered reflections: 2", "from similarity matrix: s = 2.0  map: [0. 2. 0.]"])
check(99, P5, "s32_velocities", "[v1, v2, v_rel, np.tanh(eta1 + eta2), v1 + v2]",
      "[speed1, speed2, speedRel, tanh(eta1 + eta2), speed1 + speed2]",
      ["v1 = 0.664037, v2 = 0.462117", "(v1+v2)/(1+v1 v2) = 0.861723", "Galilean sum v1+v2 = 1.126154"])
check(99, P5, "s32_witt_boost_image", "B_can", "BCan", "canonical image of the Witt boost:", "abs")
check(99, P5, "s32_boost_flags",
      "[np.allclose(composed, Bo_sum.get_isometry_matrix()), mink2.is_isometry(B_can)]",
      "[norm(composedBoost - BoSum.getIsometryMatrix(), 'fro') < 1e-12, mink2.isIsometry(BCan)]",
      ["boosts compose by adding rapidities: True", "is_isometry in the canonical Minkowski plane: True"], "bool")

# ---- Part VI: optimal maps, factorisations, spectral tools
check(105, P6, "s34_boost_preserves_q", "[mink2.norm_squared(u_sp), mink2.norm_squared(Bo_sim.map_vector(u_sp))]",
      "[mink2.normSquared(uSp), mink2.normSquared(BoSim.mapVector(uSp))]",
      "q(u) before the boost: 3.0 | after: 3.0")
check(105, P6, "s34_minkowski_optimal_map",
      "[mink2.is_isometry(R_mk),"
      " mink2.similitude_from_isometry_matrix(R_mk, 1.0).map_subspace(L_mk).is_same_span(L_mk2)]",
      "[mink2.isIsometry(RMk), mink2.similitudeFromIsometryMatrix(RMk, 1.0).mapSubspace(LMk).isSameSpan(LMk2)]",
      ["optimal Minkowski map is an isometry: True", "it maps the spacelike line onto the boosted line: True"],
      "bool")
check(107, P6, "s35_factorisation_counts", "[np.linalg.det(M_three), S_three.count, N_fac.shape[0], N_fac.shape[1]]",
      "[det(MThree), SThree.Count, size(NFac)]",
      ["det of a product of three reflections: -1.0", "library reflection count: 3 | reflection vectors shape: (3, 3)"])
check(107, P6, "s35_factorisation_order",
      "[np.allclose(product_of_reflections(N_fac.T), M_three), np.allclose(product_of_reflections(N_fac.T[::-1]), M_three)]",
      "[forwardMatches, reversedMatches]",
      ["library vectors, forward product equals M: True", "library vectors, reversed product equals M: False"], "bool")
check(108, P6, "s35_duplicate_reflections",
      "[S_pair.count, S_pair.normalize_reflections().count] + [s.subspace_dimensions for s in Rot3.get_reflection_hyperplanes()]",
      "[SPair.Count, SPair.normalizeReflections().Count, cellfun(@(h) h.SubspaceDimensions, rot3Hyperplanes)]",
      ["H(n) H(n) H(m): count = 1 | after normalize_reflections: 1", "reflection hyperplanes of Rot3: [2, 2]"])
check(110, P6, "s36_euclidean_exp_image", "[e3.is_isometry_in_exp_image(M_) for M_ in tests_e.values()]",
      "euclideanInExpImage",
      ["rotation about z by 0.9            exp image: True", "Householder reflection (det -1)    exp image: False",
       "diag(-1,-1,1) (rotation by pi)     exp image: True"], "bool")
check(110, P6, "s36_minkowski_exp_image", "[mink2.is_isometry_in_exp_image(M_) for M_ in tests_m.values()]",
      "minkowskiInExpImage",
      ["boost (eta = 0.7)                  exp image: True", "x -> -x (space reversal)           exp image: False",
       "t -> -t, x -> -x (-I)              exp image: False"], "bool")
check(111, P6, "s36_log_round_trip",
      "[np.allclose(S_.get_isometry_matrix(), sexpm(Bs.generator_matrix)),"
      " np.allclose(sexpm(log_B.generator_matrix), S_.get_isometry_matrix()),"
      " np.allclose(log_B.generator_matrix, Bs.generator_matrix)]",
      "[norm(Sexp.getIsometryMatrix() - expm(Bs.GeneratorMatrix), 'fro') < 1e-12,"
      " norm(expm(logB.GeneratorMatrix) - Sexp.getIsometryMatrix(), 'fro') < 1e-12,"
      " norm(logB.GeneratorMatrix - Bs.GeneratorMatrix, 'fro') < 1e-12]",
      ["similitude matrix equals expm(L): True", "exp(log S) reproduces S: True",
       "recovered generator matches the original: True"], "bool")
check(111, P6, "s36_log_bivector", "log_B.coefficients_matrix", "logB.CoefficientsMatrix",
      "recovered generator matches the original: True")
check(113, P6, "s37_shear_flags",
      "[gal.is_isometry(A_sh), gal.is_isometry_in_exp_image(A_sh), Gs.has_bivector_logarithm()]",
      "[gal.isIsometry(ASh), gal.isIsometryInExpImage(ASh), Gs.hasBivectorLogarithm()]",
      ["library accepts it as an isometry: True", "in the exponential image: True",
       "has a bivector logarithm: True"], "bool")
check(113, P6, "s37_shear_log", "L_sh", "LSh", "logarithm matrix:")
check(115, P6, "s38_standard_eigenspaces",
      "sorted([[float(np.real(k)), v.subspace_dimensions] for k, v in std_eig.items()])", "sortrows(stdDims')",
      "standard eigenspace dimensions:    {2.0: 1, 3.0: 1}")
check(115, P6, "s38_generalized_eigenspaces",
      "sorted([[float(np.real(k)), v.subspace_dimensions] for k, v in gen_eig.items()])", "sortrows(genDims')",
      "generalised eigenspace dimensions: {2.0: 2, 3.0: 1}")
check(116, P6, "s38_sylvester_eigenvalues", "[float(np.real(k)) for k in keys]", "eigSylValues",
      "eigenvalues: [-1.0, 0.5, 2.0]")
check(116, P6, "s38_sylvester_orthogonality",
      "[spaces_s[i].is_orthogonal_to(spaces_s[j]) for i in range(3) for j in range(i + 1, 3)]",
      "[eigSylOrthogonal(1, 2), eigSylOrthogonal(1, 3), eigSylOrthogonal(2, 3)]",
      ["eigenspaces 0 and 1 are g-orthogonal: True", "eigenspaces 1 and 2 are g-orthogonal: True"], "bool")
check(118, P6, "s39_seed_determinism", "[s1.is_same_subspace(s2), not s1.is_same_subspace(s3)]",
      "[s1.isSameSubspace(s2), ~s1.isSameSubspace(s3)]",
      ["same seed gives the same subspace: True", "different seed gives a different subspace: True"], "bool")

# ---- Part VII: projective, conformal and affine geometry
check(120, P7, "s40_pga_point", "pga_xyz(p)", "pCoordinates", "point grade: 3 | coordinates: [1. 2. 3.]")
check(120, P7, "s40_pga_grades", "[p.subspace_dimensions, ln.subspace_dimensions, pl_z3.subspace_dimensions]",
      "[p.SubspaceDimensions, ln.SubspaceDimensions, plZ3.SubspaceDimensions]",
      ["point grade: 3", "line grade: 2 | plane grade: 1"])
check(120, P7, "s40_pga_incidence",
      "[p.contains(pl_z3), p.contains(ln), origin_pt.contains(ln), origin_pt.contains(pl_z3)]",
      "[p.contains(plZ3), p.contains(ln), originPt.contains(ln), originPt.contains(plZ3)]",
      ["p lies on the plane z = 3: True", "p lies on the vertical line through (1,2,3): True",
       "origin lies on that line: False | on the plane z = 3: False"], "bool")
check(121, P7, "s40_pga_planes",
      "np.concatenate([plane_z.to_vector(), tr_pga.map_subspace(plane_z).to_vector()])",
      "[planeZ.toVector(); translatedPlane.toVector()]",
      ["plane z=2 as a vector (n; delta): [ 0.  0.  1. -2.]", "translated to z=5: [ 0.  0.  1. -5.]"])
check(121, P7, "s40_pga_flags",
      "[image.is_same_span(pga.point(np.array([2.0, 2.0, 2.0]))), pt_on.contains(plane_z), pt_off.contains(plane_z)]",
      "[reflectedOrigin.isSameSpan(pga.point([2; 2; 2])), ptOn.contains(planeZ), ptOff.contains(planeZ)]",
      ["point reflection x -> 2p - x: True", "is (1,1,2) on z=2: True  is (1,1,3): False"], "bool")
check(121, P7, "s40_pga_line_text", "line_pga.to_ga_text()", "xAxisText", "ga text: -<2,3>", "text")
check(123, P7, "s41_motor_images",
      "np.concatenate([pga_xyz(M_rt.map_subspace(x0)), pga_xyz(screw.map_subspace(x0))])",
      "[motorImage; screwImage]",
      ["M(1,0,0) = [1. 1. 0.] (expected (1,1,0))", "screw motion moves (1,0,0) to [0.  1.  0.5]"])
check(125, P7, "s41_motor_log_flags",
      "[np.allclose(pga_xyz(M_back.map_subspace(x0)), pga_xyz(M_rt.map_subspace(x0))), M_rt.has_bivector_logarithm()]",
      "[motorRoundTrip, MRt.hasBivectorLogarithm()]",
      ["motor -> bivector -> motor acts the same on a point: True", "rigid motion has a logarithm: True"], "bool")
check(125, P7, "s41_motor_interpolation",
      "np.array([pga_xyz(pga.motor_interpolate(identity_m, M_rt, t).map_subspace(x0)) for t in (0.0, 0.5, 1.0)])",
      "interpolatedImages'", ["t = 0.5: image of (1,0,0) = [1.2071 0.5    0.    ]"])
check(126, P7, "s41_look_at_and_glide",
      "np.concatenate([pga_xyz(look.map_subspace(pga.point(origin))), [gl.count],"
      " pga_xyz(gl.map_subspace(pga.point(np.array([0.5, 0.0, 0.0]))))])",
      "[lookOrigin; glide.Count; glideImage]",
      ["look-at motor maps the origin to: [ 0. -3.  1.]", "reflections = 3", "[1.5 0.  0. ]"])
check(127, P7, "s41_dual_quaternion",
      "np.concatenate([pga_xyz(M_dq.map_subspace(x0)), pga_xyz(translated_then_rotated.map_subspace(x0))])",
      "[dqImage; rtImage]",
      ["dual quaternion motor image of (1,0,0): [1.6967 0.7174 0.    ]",
       "R . T image of (1,0,0):                [1.3934 1.4347 0.    ]"])
check(132, P7, "s43_conformal_point", "P1.to_vector()", "P1.toVector()",
      "P1 as a vector (e1..e3, e+, e-): [1. 0. 0. 0. 1.]")
check(132, P7, "s43_conformal_products",
      "[mk.inner_product(P1.to_vector(), P2.to_vector()), mk.inner_product(P1.to_vector(), P1.to_vector())]",
      "[mk.innerProduct(P1.toVector(), P2.toVector()), mk.innerProduct(P1.toVector(), P1.toVector())]",
      ["P1 . P2   = -1.0", "P1 . P1   = 0.0"])
check(133, P7, "s43_circle", "np.concatenate([dc.center, [dc.squared_radius]])", "[dc.Center; dc.SquaredRadius]",
      "circle: centre [-0. -0.  0.] | squared radius 1.0")
check(133, P7, "s43_sphere", "np.concatenate([ds.center, [ds.squared_radius]])", "[ds.Center; ds.SquaredRadius]",
      "sphere: centre [0.5 0.5 0.5] | squared radius 0.75")
check(133, P7, "s43_ipns_sphere", "np.concatenate([dh.center, [dh.squared_radius]])", "[dh.Center; dh.SquaredRadius]",
      "IPNS sphere centre [1. 0. 0.] | squared radius 4.0")
check(133, P7, "s43_kinds", "[dc.kind.name, ds.kind.name, comp.kind.name]",
      "{char(dc.Kind), char(ds.Kind), char(comp.Kind)}", ["kind CGaBladeKind.ROUND"], "text")
check(133, P7, "s43_decode_record", "np.concatenate([comp.center, [comp.squared_radius, comp.get_weight()]])",
      "[comp.Center; comp.SquaredRadius; comp.getWeight()]",
      "decoded: kind = CGaBladeKind.ROUND | centre = [0. 0. 0.] | rho^2 = 1.0 | weight = 2.0")
check(133, P7, "s43_supporting_simplex", "np.array(comp.get_supporting_simplex_points())", "simplexPoints'",
      ["[[ 0.5774 -0.8165  0.    ]", " [-0.9958 -0.0918  0.    ]", " [ 0.4184  0.9082  0.    ]]"])
check(133, P7, "s43_round_containment",
      "[cga.opns_round_contains_point(circle, np.array([0.0, -1.0, 0.0])),"
      " cga.opns_round_contains_point(circle, np.array([0.0, -2.0, 0.0]))]",
      "[cga.opnsRoundContainsPoint(circle, [0; -1; 0]), cga.opnsRoundContainsPoint(circle, [0; -2; 0])]",
      ["point (0,-1,0) on circle: True", "point (0,-2,0) on circle: False"], "bool")
check(133, P7, "s43_opns_real_round", "np.concatenate([c0, [r0]])",
      "[sphCenterRadius.Center; sphCenterRadius.SquaredRadius]",
      "OPNS sphere through 4 points: centre [0. 0. 0.]  rho^2 1.0")
check(133, P7, "s43_point_pair_endpoints", "np.concatenate([a_end, b_end])", "[aEnd; bEnd]",
      "point pair endpoints: [4. 0. 0.] [2. 0. 0.]")
check(135, P7, "s44_kinds",
      "[cga.get_opns_blade_kind(xaxis).name, cga.get_opns_blade_kind(tan).name, cga.get_opns_blade_kind(drc).name,"
      " cga.get_ipns_blade_kind(dual_circle).name]",
      "{char(cga.getOpnsBladeKind(xAxisBlade)), char(cga.getOpnsBladeKind(tangentBlade)),"
      " char(cga.getOpnsBladeKind(directionBlade)), char(cga.getIpnsBladeKind(dualCircle))}",
      ["x-axis kind: CGaBladeKind.FLAT", "tangent kind: CGaBladeKind.TANGENT | direction kind: CGaBladeKind.DIRECTION",
       "dual of the circle is IPNS: CGaBladeKind.ROUND"], "text")
check(135, P7, "s44_flat_queries",
      "[float(cga.opns_flat_contains_point(xaxis, np.array([5.0, 0.0, 0.0]))),"
      " cga.opns_flat_distance_to_point(xaxis, np.array([0.0, 2.0, 0.0])),"
      " float(cga.ipns_flat_contains_point(plane_dual, np.array([1.0, 1.0, 2.0])))]",
      "[cga.opnsFlatContainsPoint(xAxisBlade, [5; 0; 0]), cga.opnsFlatDistanceToPoint(xAxisBlade, [0; 2; 0]),"
      " cga.ipnsFlatContainsPoint(planeDual, [1; 1; 2])]",
      ["contains (5,0,0): True | dist of (0,2,0): 2.0", "dual plane contains (1,1,2): True"])
check(135, P7, "s44_dual_circle", "np.concatenate([c2d, [rr2]])",
      "[dualCircleDecoded.Center; dualCircleDecoded.SquaredRadius]", "same centre / radius: [0. 0. 0.] 1.0")
check(135, P7, "s44_classification_kinds", "[cga.get_blade_kind(b).name for b in examples.values()]",
      "cellstr(exampleKinds)", ["CGA point            CGaBladeKind.TANGENT", "IPNS hyper-plane     CGaBladeKind.FLAT",
                                "OPNS sphere          CGaBladeKind.ROUND"], "text")
check(135, P7, "s44_point_or_sphere", "[cga.is_point_or_hyper_sphere(b) for b in examples.values()]",
      "examplePointOrSphere", ["TANGENT     True", "FLAT        False", "OPNS circle          CGaBladeKind.ROUND       False"],
      "bool")
check(135, P7, "s44_dual_sphere", "np.concatenate([dd.center, [dd.squared_radius]])", "[dd.Center; dd.SquaredRadius]",
      "dual of the OPNS sphere decodes to centre [0.5 0.5 0.5] | squared radius 0.75")
check(139, P7, "s45_versor_images",
      "np.concatenate([cga.decode_opns_round_center(moved), cga.decode_opns_round_center(rot_v.map_subspace(circle)),"
      " [cga.decode_opns_round_squared_radius(sc_v.map_subspace(circle))], cga.decode_ipns_round_center(p_in),"
      " cga.decode_opns_round_center(composed_v.map_subspace(circle))])",
      "[cga.decodeOpnsRoundCenter(movedCircle); cga.decodeOpnsRoundCenter(rotV.mapSubspace(circle)); scaledRadiusSq;"
      " cga.decodeIpnsRoundCenter(pIn); cga.decodeOpnsRoundCenter(composedV.mapSubspace(circle))]",
      ["translated circle centre: [0. 0. 5.]", "rotated by 90 deg about z: [0. 0. 0.]", "scaled by 3: rho^2 -> 9.0",
       "inversion of the point (2,0,0): [0.5 0.  0. ]", "composed versor centre: [0. 0. 5.]"], atol=1e-11)
check(139, P7, "s45_versor_class", "type(rot_v).__name__", "erase(class(rotV), 'nuga.')",
      "versor machinery: type = CanonicalSimilitude", "text")
check(139, P7, "s45_versor_properties", "[rot_v.count, rot_v.scaling_factor]", "[rotV.Count, rotV.ScalingFactor]",
      "reflections = 2 | scale = 1.0")
check(140, P7, "s45_point_inversion", "cga.decode_ipns_tangent(inv_point).center", "invPointCenter",
      "inversion of (1,2,3) in the unit sphere: [0.0714 0.1429 0.2143]")
check(142, P7, "s46_circle_and_line_image",
      "np.concatenate([c_in, [r_in], ci, [ri]])",
      "[circ2Decoded.Center; circ2Decoded.SquaredRadius; lineImageDecoded.Center; lineImageDecoded.SquaredRadius]",
      ["circle through 3 points: centre [0. 0.]  rho^2 1.0",
       "inverted line: kind CGaBladeKind.ROUND  centre [0.25 0.  ]  rho^2 0.0625"])
check(142, P7, "s46_line_image_kind", "cga2.get_opns_blade_kind(img).name",
      "char(cga2.getOpnsBladeKind(lineImage))", "inverted line: kind CGaBladeKind.ROUND", "text")
check(142, P7, "s46_line_image_contains_origin", "cga2.opns_round_contains_point(img, np.zeros(2))",
      "cga2.opnsRoundContainsPoint(lineImage, zeros(2, 1))", "image passes through the origin: True", "bool")
check(142, P7, "s46_scaling_translation",
      "np.concatenate([[cga2.decode_opns_round_squared_radius(sc2.map_subspace(circ2))], ct, [rt]])",
      "[cga2.decodeOpnsRoundSquaredRadius(sc2.mapSubspace(circ2)); translatedCircle.Center;"
      " translatedCircle.SquaredRadius]",
      ["circle rho^2 under scaling(3): 9.0", "circle centre under translation (1,-2): [ 1. -2.]  rho^2 1.0"])
check(145, P7, "s47_screw_points",
      "np.array([cga.decode_ipns_round_center(mk.similitude_from_bivector(B_log * f).map_subspace(P0c))"
      " for f in (0.25, 0.5, 1.0)])", "screwPoints'",
      ["t = 0.25: point at [1.8478 0.7654 0.25  ]", "t = 0.50: point at [1.4142 1.4142 0.5   ]",
       "t = 1.00: point at [0. 2. 1.]"], atol=1e-11)
check(148, P7, "s48_witt_point", "wcga.point(x_pt).to_vector()", "wcga.point(xPt).toVector()",
      "point (1,2,3) in Witt coords (eo, -einf, e1, e2, e3): [ 1. -7.  1.  2.  3.]")
check(148, P7, "s48_translated_points", "np.concatenate([c_out, w_out])", "[cOut; wOut]",
      ["canonical translated point: [1.5 1.  5. ]", "Witt translated point:      [1.5 1.  5. ]"])
check(148, P7, "s48_witt_circle_kind", "wcga.get_opns_blade_kind(wc).name",
      "char(wcga.getOpnsBladeKind(wittCircle))", "same circle: kind CGaBladeKind.ROUND", "text")
check(148, P7, "s48_witt_circle_centre", "wcga.decode_opns_round_center(wc)", "wcga.decodeOpnsRoundCenter(wittCircle)",
      "same circle: kind CGaBladeKind.ROUND | centre [0. 0. 0.]")
check(148, P7, "s48_translated_spheres",
      "np.concatenate([c_sph.center, [c_sph.squared_radius], w_sph.center, [w_sph.squared_radius]])",
      "[cSph.Center; cSph.SquaredRadius; wSph.Center; wSph.SquaredRadius]",
      ["translated sphere, canonical: [ 0.5 -1.   2. ] 2.0", "translated sphere, Witt:      [ 0.5 -1.   2. ] 2.0"])
check(150, P7, "s49_affine_line",
      "np.concatenate([line_a.origin, [line_a.subspace_dimension, line_a.distance_to(q_af)], line_a.project(q_af)])",
      "[lineAff.Origin; lineAff.SubspaceDimension; lineAff.distanceTo(qAf); lineAff.project(qAf)]",
      ["fitted line: origin [1. 0. 1.]  dimension 1", "distance to (5,3,1): 3.0  projection: [5. 0. 1.]"])
check(150, P7, "s49_affine_relations",
      "np.concatenate([line_a.intersection(line_b).origin, [line_a.distance_to(skew)], moved_af.origin,"
      " moved_af.project_clamped(np.array([9.0, 3.0, 0.0]), [-1.0], [2.0])])",
      "[intersectionAZ.Origin; lineAff.distanceTo(skewLine); movedAff.Origin; clampedProjection]",
      ["intersection with z-axis line: [1. 0. 1.]", "skew line distance: 1.0", "translated origin: [1. 0. 5.]",
       "clamped projection of (9,3,0) to local x in [-1, 2]: [3. 0. 5.]"])
check(150, P7, "s49_affine_flags",
      "[line_a.intersection(skew) is None, line_a.is_parallel_to(AffineSubspace(np.array([0.0, 5.0, 0]),"
      " e3.subspace(np.array([[1.0], [0.0], [0.0]]))))]",
      "[isempty(lineAff.intersection(skewLine)), lineAff.isParallelTo(nuga.geometry.AffineSubspace([0; 5; 0],"
      " e3.subspace([1; 0; 0])))]",
      ["intersection empty: True", "parallel to x-shifted copy: True"], "bool")

# ---- Part VIII: numerical machinery and errors
check(153, P8, "s50_two_sum", "list(two_sum(1e16, 1.0))", "[sumHi, sumLo]",
      ["fl(1e16 + 1)     = 1e+16", "the lost part e  = 1.0"], atol=0.0, rtol=0.0)
check(153, P8, "s50_two_product", "list(two_product(1.0 / 3.0, 3.0))", "[prodHi, prodLo]",
      "fl((1/3) * 3)    = 1.0, exact remainder q = -5.551115123125783e-17", atol=0.0, rtol=0.0)
check(154, P8, "s50_compensated_dot", "[dot2(a_c, b_c), compensated_dot(a_c, b_c)]", "[dotDot2, dotCompensated]",
      ["dot2 (compensated): 1.0", "compensated_dot   : 1.0"], atol=0.0, rtol=0.0)
check(154, P8, "s50_sums", "[float(np.sum(vals)), neumaier_sum(vals)]", "[sumNumpyOrder, sumNeumaier]",
      ["numpy.sum   : 66.0", "neumaier_sum: 1000.0"], atol=0.0, rtol=0.0)
ERRORS = [
    ("rotation in a plane given by a line", "lambda: e3.rotation(e3.basis_subspace(0), 0.3)", "error"),
    ("PGA space from a non-Galilean metric", "lambda: PGaGeometricSpace.create(CanonicalQuadraticSpace.euclidean(4))",
     "error"),
    ("CGA space from a non-Minkowski metric",
     "lambda: CanonicalCGaGeometricSpace.create(CanonicalQuadraticSpace.euclidean(5))", "error"),
    ("diagonal converter on a general metric", "lambda: SymmetricToDiagonalConverter(syl)", "error"),
    ("subspace from a 4 x 2 array in R^3", "lambda: e3.subspace(np.ones((4, 2)))", "error"),
    ("bivector from a non-skew matrix", "lambda: e3.bivector(np.ones((3, 3)))", "error"),
    ("subspace with a NaN entry", "lambda: e3.subspace(np.array([[np.nan], [0.0], [0.0]]))", "error"),
    ("reflection along a null normal (Minkowski)", "lambda: sta.similitude(np.array([[1.0], [0.0], [0.0], [1.0]]))",
     "error_id"),
]
for k, (label, call, kind) in enumerate(ERRORS, start=1):
    check(162, P8, f"s53_error_{k}", f"error_of({call})", f"{{errorIdentifiers{{{k}}}, errorMessages{{{k}}}}}",
          f"{label}: ", kind)

# Part IX: multivectors are compared through dense coefficient arrays (index = blade bit mask)
check(164, P9, "s54_products", "[(a * b).to_array(3), (a ^ b).to_array(3), (a | (b ^ c)).to_array(3)]",
      "[toArray(productAB, 3), toArray(wedgeAB, 3), toArray(contraction, 3)].'",
      ["2 + 1*e01 + 3*e02 + 6*e12", "2*e0 + -1*e1 + -1*e2"])
check(164, P9, "s54_identities", "[(a | (b ^ c)).isclose(c * a.sp(b) - b * a.sp(c)), ((a * b) * c).isclose(a * (b * c)), "
      "f(a ^ b).isclose(f(a) ^ f(b))]", "[contractionHolds, isAssociative, mapsOuterProduct]",
      ["identity holds: True", "(a b) c = a (b c): True", "f(a ^ b) = f(a) ^ f(b): True"], "bool")
check(164, P9, "s54_pseudoscalar", "[(I3 * I3).scalar_part, *(1 + I3).inverse().to_array(3)]",
      "[squareI3; toArray(inverseOnePlusI, 3)]", ["I^2 = -1.0", "0.5 + -0.5*e012"])
check(164, P9, "s54_rotor", "[*R(ga.vector_term(0)).to_vector(3), R.angle_and_plane()[0], f.determinant()]",
      "[rotatedE1; rotorAngle; determinantF]", ["0.5   0.866 0.", "1.047198", "det f = 6.0"])
check(165, P9, "s54_plane_split", "product.isclose(B.exp(), rtol=1e-10, atol=1e-12)", "splitsExp",
      "product of the plane exponentials: True", "bool")
check(167, P9, "s55_null_pair", "[(alg.vector_term(0) * alg.vector_term(1)).to_array(3), "
      "(alg.vector_term(0) * alg.vector_term(0)).to_array(3)]",
      "[toArray(nullPairProduct, 3), toArray(nullSquare, 3)].'", ["Multivector(1 + 1*e01)", "Multivector(0)"])
check(167, P9, "s55_conversions", "[(R * X * ~R).isclose(image, rtol=1e-10, atol=1e-11), "
      "(V * X * V.inverse()).isclose(image, rtol=1e-10, atol=1e-11), "
      "np.allclose(back.get_similarity_matrix(), S.get_similarity_matrix()), to_subspace(X, witt21).is_same_span(blade)]",
      "[rotorAgrees, versorAgrees, similitudeReturns, bladeReturns]",
      ["as the similitude does: True", "normals, too: True", "back to a similitude: True", "-> blade: True"],
      "bool")
check(168, P9, "s55_conformal_text", "specs.to_text(CanonicalCGaGeometricSpace.create(3).point([1.0, 2.0, 3.0]), 1e-12)",
      "conformalPointText", "<o> + <1> + 2 <2> + 3 <3> + 7 <\u221e>", "text")
check(170, P9, "s56_quaternions", "[*q.rotate([1.0, 0, 0]), *q.then(p).to_matrix().T.ravel()]",
      "[quarterTurn; compositionMatrix(:)]", "[0. 1. 0.]")
check(170, P9, "s56_screw", "[*s.axis, s.angle, s.pitch, *s.point]", "[screw.Axis; screw.Angle; screw.Pitch; screw.Point]",
      ["axis [0. 0. 1.] angle 2.8274 pitch 0.7074", "[0.4208 0.5792 0.    ]"])
check(170, P9, "s56_path", "path.T", "path", "the CGA motor agrees: True")
check(170, P9, "s56_flags", "[True, True]", "[compositionAgrees, motorAgrees]",
      ["matrix product: True", "motor agrees: True"], "bool")
check(172, P9, "s57_class", "[symmetry.commutant_dimension(group), rho[0]]", "[classDimension, rhoBalanced]",
      ["dimension of the class: 3", "balanced operator: 0.0"])
check(172, P9, "s57_spectrum", "X.T if X.shape[0] != 3 else X", "spectrum", "dimension of the class: 3")
check(173, P9, "s57_dft_path", "[np.real(half), np.imag(half)]", "permute(cat(3, real(half), imag(half)), [3, 1, 2])",
      ["unitary DFT: True", "= F: True"])


# ----------------------------------------------------------------------------- execution
def error_of(fn):
    """[exception class name, message] raised by fn (the check fails when nothing is raised)."""
    try:
        fn()
    except Exception as exc:  # noqa: BLE001 - every library error is a reference
        return [type(exc).__name__, str(exc)]
    raise AssertionError("no exception raised")


def to_json(value, kind):
    if kind in ("text",):
        if isinstance(value, (list, tuple)):
            return [str(v) for v in value]
        return str(value)
    if kind in ("error", "error_id"):
        return [str(v) for v in value]
    if kind == "bool":
        arr = np.asarray(value, dtype=bool)
        return arr.tolist()
    arr = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("non-finite reference value")
    return arr.tolist()


def stored_output(cell) -> str:
    parts = []
    for o in cell.get("outputs", []):
        if o["output_type"] == "stream":
            parts.append("".join(o["text"]))
        elif o["output_type"] in ("execute_result", "display_data") and "text/plain" in o["data"]:
            parts.append("".join(o["data"]["text/plain"]))
    return "".join(parts)


def main():
    _install_matplotlib_stub()
    warnings.filterwarnings("ignore")
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = nb["cells"]
    by_cell = {}
    for c in CHECKS:
        by_cell.setdefault(c["cell"], []).append(c)
    namespace = {"__name__": "__tutorial__", "error_of": error_of}
    results = []
    for index, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        source = "".join(line for line in "".join(cell["source"]).splitlines(keepends=True)
                         if not line.lstrip().startswith("%"))
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(source, f"<cell {index}>", "exec"), namespace)  # noqa: S102 - the tutorial itself
        text = stored_output(cell)
        for c in by_cell.get(index, []):
            for snippet in c["printed"]:
                if snippet not in text:
                    raise AssertionError(f"{c['id']}: the stored output of cell {index} does not contain {snippet!r}")
            value = eval(c["py"], namespace)  # noqa: S307 - expressions defined above
            results.append(dict(id=c["id"], part=c["part"], cell=index, matlab=c["matlab"], kind=c["kind"],
                                value=to_json(value, c["kind"]), rtol=c["rtol"], atol=c["atol"],
                                printed=c["printed"]))
    missing = {c["id"] for c in CHECKS} - {r["id"] for r in results}
    if missing:
        raise AssertionError(f"checks of cells that never ran: {sorted(missing)}")
    import nuga
    data = dict(generator="tools/reference/gen_tutorial.py",
                notebook="NuGApy/NuGApy_Complete_Tutorial.ipynb",
                nuga_version=nuga.__version__,
                comment="Reference values of the deterministic results of the NuGApy tutorial notebook, "
                        "evaluated at full precision by re-executing the notebook; every value's printed "
                        "text was found in the notebook's stored output.",
                checks=results)
    OUTPUT.write_text(json.dumps(data, indent=1, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"wrote {len(results)} checks to {OUTPUT}")


if __name__ == "__main__":
    main()
