# Changelog

## 0.15.0 (28 December 2026)

This version has the capabilities of NuGApy 0.15.0 and NuGA.NET 0.15.0.

- **`nuga.calculus.IntegrationDomain`** is an oriented curve, surface or solid, from a formula or from a mesh of flat pieces, with
  `boundary` and `cone`. `integrate`, `integrateDirected`, `measure`, `directedMeasure` and `moments` use a fixed order, and
  `integrateAdaptive` and `integrateDirectedAdaptive` give an error estimate.
- **`nuga.forms.AlternatingForm`** holds linear forms and forms of higher degree, with the wedge product, the pullback, the Hodge
  dual, and conversions to multivectors and bilinear forms.
- **`nuga.forms.DifferentialForm`** has the exterior derivative, the codifferential, the Laplacian, the pullback along a map, the
  integral over a domain, `isClosed` and `potential`.
- **Nested derivatives**: a function for `nuga.calculus.Operators` can use these operators itself.
- Tutorial part 13, and the test class `IntegrationTest`. This version was tested with GNU Octave. Please run `runAllTests` once
  in MATLAB.

## 0.14.0 (28 December 2026)

This version has the capabilities of NuGApy 0.14.0 and NuGA.NET 0.14.0.

- **`nuga.forms.BilinearForm`** holds an inertia, a stiffness, a weight or another number that is linear in two vectors, in every
  space. It has rank, signature, radical, values for blades, pull-back, conversions to operators, bivectors and spaces,
  `principalAxes` (also for `K v = λ M v`) and `nearestPositive`.
- **Equations**: `f \ y` (or `solve`) and `solveLeastSquares` are more accurate than an inverse map.
- **Flows that depend on the time**: `OuterDerivation.magnusExp` and `magnusExpOfSamples`, and the option `'ConingCorrection'` of
  the `InertialFilter`.
- **Uncertainty**: `subspaceCovariance` of a fitted map gives the image of a blade with its covariance.
- **Also new**: `mean`, `distanceToIsometry`, `smallestGain`, `conditionNumber` for a grade, `volumePreservingPart`,
  `boostAndRotation`, `getOrder`, `isFiniteOrder`, `conjugateBy` and `randomWithSingularValues`.
- Two new sections in tutorial part 12, the test class `FormTest`, and new tests in `OutermorphismTest`. This version was tested
  with GNU Octave. Please run `runAllTests` once in MATLAB.

## 0.13.1 (27 December 2026)

Corrections of the tests after a run of version 0.13.0 in MATLAB R2024b. The library code is the same as in 0.13.0.

- `OutermorphismTest` did not load in MATLAB because of a syntax error, and `ReadyFiltersTest` did not load because its method
  `run` had the name of a sealed method of MATLAB. Both are corrected.
- `GeometryBasicsTest`: three expected results were from an older NuGApy. They are for `reflection` of a PGA point and a PGA line,
  which changed in 0.10.1. The results of the library were right.
- `OutermorphismTest`: one check gave three values to `verifyTrue`, and two limits were too narrow for some random numbers.
- The tests no longer leave the old random number generators of MATLAB turned on, which made `rng(...)` an error after the tests.
- `runAllTests` names the test classes that MATLAB could not load in its last lines. Before, there was only a warning at the start.
- The corrections were tested with GNU Octave. Please run `runAllTests` again in MATLAB.

## 0.13.0 (27 December 2026)

This version has the capabilities of NuGApy 0.13.0 and NuGA.NET 0.13.0. It also has the additions of their version 0.12.0,
which was not released for MATLAB.

- **`nuga.outermorphisms`**: `Outermorphism` is a linear map between two quadratic spaces, for vectors, blades, bivectors,
  multivectors and derivatives. It has factories for similitudes, reflections, projections, frames, embeddings, direct sums and
  changes of coordinates, and an adjoint for the metrics of both spaces. `OperatorOutermorphism` is a map of a space to itself.
- **Decompositions**: `singularValueDecomposition`, `polarDecomposition`, `pseudoinverse`, `lowRankApproximation`.
- **Flows**: `OuterDerivation` with `exp`, `rateOf` and `commutator`; `log`, `fractionalPower` and `interpolate` of a map.
- **Classification and invariants**: `isAutomorphism`, `isIsometry`, `isSimilitude` and 15 more tests, `classify`,
  `determinant`, `signAndLogDeterminant`, `adjugate`, `volumeFactor`, `characteristicCoefficients`, `symmetricPart`,
  `skewBivector`, `restrict`.
- **Conversion to similitudes**: `toSimilitude` works for one space, and for two spaces with the same metric matrix.
  `nearestSimilitude` gives the closest one.
- **`nuga.geometry`**: `PGaProjectiveMap`, with `affineMap`, `homography`, `pinholeCamera` and `motorMap` of `PGaGeometricSpace`.
- **`nuga.estimation`**: `ProjectiveMapFit` finds linear maps, affine maps, homographies and cameras from points and lines, with
  robust losses and the uncertainty of the result.
- **`nuga.filtering`**: camera measurements of points and lines for a `MotorFilter`. **`nuga.symmetry`**: a Clarke transform as
  an outermorphism.
- Tutorial part 12, and the test class `OutermorphismTest`. This version was tested with GNU Octave. Please run `runAllTests`
  once in MATLAB.

## 0.11.0 (26 December 2026)

This version has the capabilities of NuGApy 0.11.0 and NuGA.NET 0.11.0.

- **Robust updates.** `nuga.filtering.HuberLoss` and `StudentTLoss` give wrong measurements a small weight, with the option
  `'Loss'` of the filters and of `update`. The result of an update has the property `Weights`.
- **Unknown noise.** A `nuga.filtering.NoiseEstimate` takes the place of a noise covariance, and the filter improves it with
  each measurement. `NoiseEstimate.fit` finds the noise with the largest likelihood for recorded data.
- **Fixed:** with a completely unknown start, a direction that no sensor had shown yet could get a wrong covariance, because of
  rounding errors.
- **Fixed:** if the noise of a step depends on the state, `KalmanFilter.smooth` stopped slightly beside the most probable
  path. This happens in `MotorFilter.predictMotion` for a motion of the other side.
- **Changed:** `KalmanFilter.smooth` has at most 50 iterations instead of 20.
- Two new sections in tutorial part 11, and the test class `RobustFiltersTest`. This version was tested with GNU Octave.
  Please run `runAllTests` once in MATLAB.

## 0.10.1 (26 December 2026)

This version has the capabilities of NuGApy 0.10.1 and NuGA.NET 0.10.1.

- **`nuga.calculus`**: derivatives of functions of multivectors to any order; derivatives of functions of vectors, bivectors,
  blades and similitudes; geodesics of subspaces; the condition of the exponential and the logarithm; curved surfaces.
- **`nuga.geometry`**: `PGaCalculus` and `CGaCalculus` for points, lines, planes, circles, spheres and motions with rates;
  `decodeMotion`, `encodeMotion`, and the velocity fields of rigid motions, similarities and conformal maps.
- **`nuga.estimation`**: fits of flats, circles, spheres, motors, similarities and conformal maps, and a least-squares solver
  for versors.
- **`nuga.filtering`**: Kalman filters for vectors, versors, subspaces, poses with inertial sensors, circles and spheres;
  smoothers, steady states and consistency tests; filters for systems with a symmetry, for rotating frames and for polyphase
  signals; Wiener filters; uncertain ellipses.
- **`nuga.symmetry`**: `ModeDecomposition` for any group, `StateSpaceModel` and `StabilityMargin`, and the groups
  `phasePermutations` and `dualThreePhase`.
- **Results that change.** `reflection` of a PGA flat now gives the reflection in the flat itself, as in NuGApy 0.8.1. Before,
  it used the metric dual, which is a different flat for points and lines.
- Tutorial parts 10 and 11, and eight new test classes with 189 shared reference cases. This version was tested with GNU
  Octave. Please run `runAllTests` once in MATLAB.

## 0.6.2 (24 December 2026)

This version follows NuGApy 0.6.2.

- **Fewest reflections.** A similitude that is built from an isometry matrix, or from a bivector, now has the smallest
  possible number of reflections. This number is at most the dimension n. Before, it could have up to 2n in indefinite and
  degenerate metrics. The only exception is a translation along a null direction in the signature (1, 1, 1), which needs
  four. Rounding errors can also add reflections for translations of a length near 1e6. The help of
  `nuga.kernels.Reflections` describes the method.
- **More accurate.** The kernel compares the product of the reflections with the matrix, and it keeps the most accurate
  factorization.
- **Results that change.** `ReflectionVectorsMatrix` of these similitudes has other columns than before. Their product, the
  isometry, is the same.
- `nuga.kernels.Reflections.factorizeIsometryIntoReflections` has an optional fourth argument, `nullTolerance`. The error
  for a matrix that is not an isometry has a new text.
- New test class `ReflectionCountTest`. The isometry factorization check of `nuga.validations.GrassmannChecks` also
  checks that there are at most n reflections.

### Corrections to 0.6.2 (24 December 2026)

- **Syntax that MATLAB rejects.** `Multivector.m`, `ConformalSpace.m` and `DualQuaternion.m` called a method directly on an
  expression in parentheses, such as `(a + b).op(c)`. MATLAB stopped with "Invalid use of operator" and could not load
  these classes. The six places now use an intermediate variable. The results are the same.
- **No false alarms.** The least-squares subspaces and the decoding of rounds solve a nearly singular system on purpose.
  They no longer print the MATLAB warning "Matrix is close to singular". The results are the same.
- **Tests.** Five test classes compared results that rounding errors decide: an angle of 0, one of several equivalent
  lists of reflections, a check with a tolerance below `eps`, and difficult inputs where NuGApy or its reference fails.
  They now compare what is well defined.
- `runAllTests` writes its output to `runAllTests_log.txt`.

## 0.6.1 (24 December 2026)

This version follows NuGApy 0.6.1, which was synchronized with NuGA.NET in December 2026. The previous version followed
NuGApy 0.5.0.dev0.

### New

- **`nuga.algebra`**: sparse multivectors of any grade in any metric, with all products, inverses, duals, exponentials and
  functions; rotors, versors and scaling rotors; outermorphisms, projectors, frames and a small conformal model;
  conversions to and from subspaces, bivectors and similitudes. One object holds N multivectors.
- **`nuga.linalg`**: `Quaternion` and `DualQuaternion` (N items in one object), planar rotations, hyperplane reflections,
  directional scalings, and factorizations of matrices into them.
- **`nuga.symmetry`**: symmetry groups, projection of operators on the class that commutes with a group, symmetrical
  components, circulant and convolution operators, the DFT as a rotation, polarization, steered convolution, passivity.
- **`nuga.signals`**: polar rotations of vector samples, vector-valued convolution, planar Fourier transforms.
- `nuga.QuadraticSpaceBasisSpecs` writes blades in a display basis, for example in `e_o` and `e_inf`.
- The property `Signature` of every space, and factories with the same names in all families.
- Tutorial Part IX, and examples in the help of the main classes.

### More accurate

- Determinants are kept as mantissa and exponent (`nuga.kernels.DeterminantData`). They no longer lose digits or overflow.
- Reciprocal frames, projections near null directions, `decompose`, frame isometries and `alignBases` no longer square the
  condition number of the input.
- Logarithms of rotations come from the invariant planes, also for angles near pi. Small isometries and boosts have
  closed forms.
- Bivectors in indefinite metrics split into commuting planes with a spectral method.
- Rounds and tangents far from the origin keep their centre and radius.

### Results that change

- **Weights in frame alignment.** The Euclidean members now minimize the sum of `w(i) * |R*a(i) - b(i)|^2`. The previous
  version used `w(i)^2`. To get the old result, square the weights.
- **`CanonicalQuadraticSpace.canonical`** accepts only -1, 0 and +1 on the diagonal. Use `SylvesterQuadraticSpace` for other
  values.
- **Principal angles** in indefinite metrics are returned in descending order.
- **`complement`** of a blade of full grade has the sign of the determinant of its basis.
- Several functions raise an error for arguments that they accepted silently before. `PYTHON_FINDINGS.md`, section 6,
  has the list.
- The space, subspace, bivector and similitude validation suites use the display tolerance 1e-6, as in NuGApy.

### Design

- The new packages are written with matrix and page operations instead of loops over objects.
- Element loops in the canonical, Grassmann and quadratic classes became matrix expressions. The kernels whose operation
  order is part of the contract stay sequential.
- Every class, method, nested function and local function has a help line, apart from property getters and one-line functions.

### Tests

- New: `LinalgTest`, `AlgebraTest`, `SymmetryTest`, `SignalsTest`, and Part IX in `TutorialTest`.
- All reference data were made again with NuGApy 0.6.1.

## 0.5.0.dev0 (9 December 2026)

First MATLAB port, of NuGApy commit `0314cc208bfc`.
