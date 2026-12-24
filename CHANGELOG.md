# Changelog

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
