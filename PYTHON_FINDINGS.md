# NuGApy findings from the MATLAB port

Behaviour of NuGApy that was found while porting or testing. The MATLAB port reproduces it, so nothing here is a MATLAB
difference unless it says so. These are candidates for review in NuGApy (and C#, where the code is shared).

The list was made with NuGApy 0.5.0.dev0. It was checked again when the port moved to version 0.6.1: what is fixed there
moved to section 6, and section 7 has the new findings. The entries about the validation suites that were not checked
again keep their old numbers of trials and seeds.

## 1. Benchmarks that fail in NuGApy itself

| Where | What fails | Cause |
|---|---|---|
| `validations/grassmann_space.py`, cross-representation benchmark | 12, 18, 24, 30 bit mismatches for n = 2..5 | Not analysed yet. MATLAB fails it the same way. |
| `validations/canonical_space.py`, "Kernel Determinism" and "Representation Consistency vs Sylvester" | Fail for every non-Euclidean space: 44 lines at dims 2..5 | Not analysed yet. MATLAB fails the same 44 lines. CanonicalSpace is in the acceptance set. |
| `validations/quadratic_bivector_suite.py`, "Commuting frame bivectors" | Error 3 on metrics with 2 radical axes (Python: 17 of 40 seeds on `[1,0,-1,-1,0]`) | Not analysed yet. The degenerate test space has a random diagonal, so whether a run fails depends on how many radical axes the draw gives. |
| BCH order estimate at d2 | Python 3.59 in one run | In 2-D all bivectors commute, so the estimated order is a ratio of round-off errors. The benchmark is not meaningful at d2. |
| Euclidean bit identity across representations at d5 | 3 mismatches in one Python run | Not analysed; MATLAB gave 0 with its own random stream. |
| `validations/sylvester_space.py`, n = 2 "Ill-Conditioned" Newton frame rotation | Fails in Python (confirmed by replaying the inputs through NuGApy) | Not analysed; ill-conditioned test space. |
| `validations/sylvester_subspace.py`, Dense Negative Definite n = 3 "Metric principal angles" | Python fails it at 2 of 40 seeds (max 1.39e-7 vs tolerance 1e-7) | Angle accuracy near the tolerance; the suite's angle and distance lines fail at a few percent of seeds. |

### PseudoEuclidean acceptance run (1000 trials, seed 42)

The MATLAB port passes the 1e-7 criterion (BCH rows excluded, as in the Python CLI) at (3,1) and
(4,2). At (5,5) one benchmark fails, in one trial: **Log-Exp Roundtrip** (errors 0.18 / 0.36 /
0.78 for the Witt / Diagonal / Quadratic representations, trial 987).

The cause is the benchmark, not the port:
- **The draw is unbounded.** The rotor comes from `random_bivector().normalize() * 0.1`. `normalize` divides by an indefinite norm, so a nearly null draw yields a large bivector: here ‖C‖_F = 37, with rotor eigenvalues up to 3.2e5.
- **NuGApy fails the same way.** On the identical bivector it gives errors of the same order (0.088 / 0.59 / 1.89). Python's own seed-42 stream happened not to draw such a case.
- **To reproduce:** run `python -I tools/findings/pseudo_euclidean_logexp_repro.py tools/findings/pseudo_euclidean_logexp_5_5_trial987.mat`.
- **The failure is rare.** 3000 further MATLAB trials at (5,5) give a maximum of 1.5e-9.

**Hyperplane Reflection** has the same kind of conditioning: the normal only needs |⟨n,n⟩| > 10·zero tolerance. At 2000 trials Python itself reaches a maximum of 45 at (1,2), 6e-7 at (2,3) and 1.9e-7 at (3,1).

Suggestion: bound both draws, for example by rejecting normals or bivectors whose indefinite norm is below a fraction of their Euclidean norm, as the similitude suites already do with `MIN_NORM_RATIO`. That would make the acceptance criterion deterministic across random streams.

## 2. Missing or inconsistent checks

- **Spaces:**
  - `determinant_data` ignores `zero_tolerance`.
  - The canonical `get_metric_weighted_vector` relies on broadcasting, so a length-1 vector is accepted (MATLAB raises `nuga:ValueError`).
  - The non-Euclidean Newton core of the optimal frame maps does not validate the frames.
- **Bivectors:**
  - `has_bivector_logarithm` returns true for any definite metric without checking.
- **Geometry (CGA):**
  - `is_point_metric_orthogonal_to` returns true for scalars.
  - Witt `_is_ei_wedge_zero` uses the geometric tolerance, while the canonical version uses the geometric tolerance × √2.
  - `ipns_flat_from_normal`: the distance shifts only the first normal hyperplane.
  - `get_plane_unit_normal` with n = 2: a grade-1 blade matches `n - 1` first, so it is treated as the line.
- **Validations:**
  - `grassmann_checks.input_validation_errors` checks `similitude_from_bivector_matrix(dense)` twice.
  - `quadratic_space_validations`: the known C# defect in `metric_matrix_determinant_correct` depends on the sign of rounding noise on the dense Galilean and degenerate spaces, so it can fire in one implementation and not the other.
  - `witt_metric_converter_validations`: Minkowski(3,1) "Bivector Exp" gives 8e-8 in Python against 1.5e-14 in MATLAB (one run; not analysed).
  - `sylvester_space.py`: the bound canonical `run_optimal_frame_rotation_via_newton_benchmark` is overridden by a later `def` in the same class.
  - `witt_bivector.py`: the triangle inequality runs only when every diagonal entry of M is > 0, so in practice only for the Euclidean spaces (null pairs have 0 on the diagonal).
  - Witt subspace SetSpace has no span check; the Sylvester one has.
  - Witt similitude falls back to the identity on any exception.
  - Sylvester similitude's `random_well_conditioned_normal` fallback applies no random sign, unlike the space evaluator's version.
  - `canonical_cga_validations.validate_transversion_versor` runs one iteration, prints `"nn, kk => -1"` instead of failing, and computes blades it never uses.
  - `canonical_cga_validations.validate_rotation_versor` checks nothing for n > 3 (but still consumes a random draw).
  - `validate_ipns_points` computes the CGA texts even when not verbose; on the Witt space this makes it fail.
  - `validate_origin_reflection` adds an ndarray to a subspace and reads the sum through NumPy's sequence protocol; it passes only when the sum is the zero subspace.
  - Unused computations that still consume random numbers: `validate_factor_out_vector` (centre, radius, attitude), `validate_hyper_plane_reflection_versor` (`mirror_point`), `validate_point_plane_distance` (point and versor).
  - CGA implementation comparison: "Stress: far from origin" scores 2.0 on every trial, for both backends.
  - CGA accuracy evaluators: the screw-motion, PGA screw-motion, PGA rotation-around-axis and PGA line-reflection benchmarks read the mapped coordinates without dividing by the e_o weight; both dual-quaternion motor benchmarks use only the identity rotation; the dilation-versor benchmark silently skips its distance check near the origin.
  - The standard eigenspaces benchmark has `expected = 1 if n >= 2 else 1`.

- `quadratic_similitudes_witt._non_null_column_of_sign` can never find the opposite sign in the
  Euclidean and anti-Euclidean spaces, so it loops 1000 times per call and `_null_normal_vector`
  returns None. This makes these evaluators very slow on definite metrics.
- `quadratic_bivectors_witt._index_errors` counts the same `o[i]` vs `w[i]` mismatch three times;
  `witt_metric_quadratic_validations.Report.merge` overwrites keys merged twice but appends their
  failures again; `validate_similitude_binary_quadratic` and `validate_similitude_map_quadratic`
  draw random values whose results are discarded.
- `quadratic_subspaces_witt`: the `get_gap_distance` rounding noise (√ of 1 − mc² when two
  hyperplanes share a plane) can push the "Subspace Invariants, Distances & Angles" row over 1e-7
  in Python itself (seed 2, 40 trials, Witt(1,3): 1.17e-7). `_bivector_construction_errors` passes
  skew *coefficients* to `bivector_from_isometry_generator_matrix`. Neither Witt cross evaluator
  overrides `compared_names` (the base raises NotImplementedError). "ToMetricSpace() metric" compares a
  rounded product H·M_C·Hᵀ with the Witt metric bit by bit, so 7 layout rows of the suite are flagged
  in Python. The port compares the canonical spaces, as NuGA.NET does.
- `similitudes_oracle`:
  - **mpmath `logm` fails in the oracle itself.** It raises `NoConvergence` on the rotor of Lorentzian(1,2), trial 1, which makes it an oracle failure in Python. MATLAB's vpa `logm` converges there.
  - **The eigen oracle reports an impossible multiplicity.** On a near-null reflection (condition about 1e13), Python's `EigenOracle` gives a total algebraic multiplicity of 5 for n = 3.
  - **Logarithms of near-null similitudes fail at random.** On indefinite metrics the library raises "Logarithm of the isometry is not finite" intermittently, in both languages. Which representation trips depends on BLAS/`logm` rounding; over 240 Python trials, every contestant fails these rows at least once.
- `spaces_oracle`: the "Signature flags" truth always expects `is_pseudo_euclidean` true and
  `is_galilean`/`is_degenerate` false, and the "Representation tags" truth is always
  `flags(True, True)`, whatever the space; the API coverage report counts `ToGaLaTeX` as uncovered
  because of the snake-case mapping `to_ga_la_te_x` (96/105 instead of 97/105).
- `subspaces_oracle`:
  - **`GaExp`** raises `ValueError: weight` on wide-range bivectors in indefinite metrics.
  - **`generate`** raises a shape mismatch when stratum 1 takes the null-basis case with k = n, because `null_basis` has rank n − 1. The trial counts as a generation failure.
  - **mpmath's `det`** returns 0 for badly scaled matrices (a unit column next to a 1e56 column). The Plücker product in `factor_truth` is then 0, which gives a ZeroDivisionError and an oracle failure in wide-range trials. The MATLAB port reproduces mpmath's rule in `DDMatrix.determinant`.

## 3. Results that depend on LAPACK rounding

These are correct, but not reproducible across NumPy builds, and the MATLAB tests compare them
through invariants:
- **Optimal frame maps (`get_optimal_frame_*`):** frames with k < n − 1 columns (or k = n − 1 for an isometry) have no unique answer. NuGApy itself returns different matrices for identical inputs (difftest euclidean_03, steps 58 and 59).
- **`CanonicalQuadraticSpace._from_metric_matrix`:** column signs are normalised only inside the "frame not orthogonal" branch, so Q's signs and its basis for repeated eigenvalues come from LAPACK.
- **Blade orientation from the SVD:** `GrassmannSubspace.meet` and `from_points` take their orientation from the signs of the SVD singular vectors (this affects `AffineSubspace.intersection` and `create_from_points`).

## 4. Other observations

- `get_gap_distance` can return 0 for two different definite blades when the residual has the opposite signature (CGA 5-D case).
- **Degenerate metrics:** coefficients that pair two null directions do not enter L = C·M, so `log(exp(B))` loses them.
- **`_jacobi_eigen`:** overflows `theta²` on tiny off-diagonal entries (NumPy warns).
- **`INV_SQRT2`:** the two constants differ by one ulp.
- **`get_eigenvectors`:** the complex vectors have norm 1/√2 per part.
- **Blade-term keys:** they are sorted without a permutation sign.
- **`random_orthonormal_matrix`:** it ignores `min_value` and `max_value`, as in C#.

## 5. Tutorial notebook text (`NuGApy_Complete_Tutorial.ipynb`)

The code is right; the prose is not. The MATLAB tutorial port has the corrected text.
1. **Part V intro:** the formula `R = H(n_{k-1})…H(n_0)` contradicts "the last column acts first". The code computes `H(c_1)…H(c_k)`, and §35 confirms that order.
2. **§2 and §50:** these say that metric quantities use compensated kernels, and they label `e101.inner_product` as "nuga dot2". In fact the Euclidean, Sylvester and Witt inner products use the fixed lane-order dot; only the indefinite canonical metric uses Dot2. "nuga matches the exactly rounded result" holds by chance for the notebook's data. An ill-conditioned dot product shows the difference: plain sum relative error 2.2, lane-order sum 1.0, Dot2 6.4e-16.
3. **§16:** "M is stored exactly: True" relies on `np.allclose`. M is reproduced to 4.4e-16, not exactly.
4. **§20:** the bilinear-converter comment reverses the direction. A is an isometry from (V, M1) to (V, M2).
5. **§18:** ⟨u, v⟩ = 1 needs the 1/√2 normalisation of the null pair.

## 6. Fixed in NuGApy 0.6.1

- `complement` of a blade of full grade now carries the sign of the determinant of its basis, so the "Complement" lines pass.
- `basis_vector` raises `IndexError` in every family, and the Euclidean `get_metric_weighted_vector` checks the length.
- `SylvesterQuadraticSpace.semi_euclidean` explains why it rejects p = 0 or q = 0.
- `is_same_metric` is symmetric, and `is_pseudo_euclidean` agrees between the Euclidean and the Grassmann space.
- Principal angles in indefinite metrics are sorted, in descending order.
- Random bivectors in neutral signatures such as diag(1, -1, 1, -1) split into commuting planes by a spectral method.
- `similitude_from_bivector` uses its `scaling_factor` for bivector objects too.
- `killing_form` and `euclidean_distance_to` raise `ValueError` for bivectors of different metrics.
- `scaling`, `translation`, `transversion`, `pga_motor_from_dual_quaternion_3d` and `loxodromic_transformation` check their
  arguments, with the same messages in both CGA layouts.
- `python -m nuga.validations bivectors-oracle` (and the subspace and similitude oracles) run from the command line.

## 7. New findings in NuGApy 0.6.1

- **Decoding a blade that is no round.** Decoding a blade of grade n + 2, the whole conformal space, as a round raises a
  bare NumPy `LinAlgError` ("Singular matrix"). The port raises `nuga:RuntimeError` with a message that names the cause.
- **"ToMetricSpace() metric" compares bits.** The cross-representation suite of the Witt spaces compares a rounded product
  with the stored metric bit by bit, and flags 7 layout rows. See section 2.
- **Limit of the port.** NuGApy has no limit on the number of basis vectors of a sparse multivector. The bit masks of the
  port allow 64.
