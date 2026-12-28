# NuGA-MATLAB: porting conventions (NuGApy -> MATLAB)

The MATLAB port follows **NuGApy** (`src/nuga` of https://github.com/ga-explorer/NuGApy, version 0.15.0) as the
source of truth: same classes, same algorithms, same operation order where the Python code documents
it. Section 11 has the rules of the packages that came with 0.6.1, which are written for MATLAB and are not
line-by-line ports.

Target: MATLAB R2024a or later, no toolboxes.

## 1. Layout

```
NuGA-MATLAB/
  +nuga/                         package; users write `import nuga.*`
    NumericalLinearAlgebraTolerances.m, QuadraticSpaceMetricMatrixKind.m
    GrassmannSpace.m, GrassmannSubspace.m, GrassmannBivector.m, GrassmannSimilitude.m
    BladeFactoryMixin.m, EigenspaceMixin.m
    QuadraticSpaceBase.m, QuadraticSpace.m, QuadraticSubspace.m, QuadraticBivector.m,
    QuadraticSimilitude.m, PlaneExponential.m, PlaneExponentialKind.m
    Euclidean*.m, Canonical*.m, Sylvester*.m, Witt*.m   (space, subspace, bivector, similitude)
    +kernels/   Utils.m, Linalg.m, Accuracy.m, Reflections.m, DeterminantData.m,
                OrthogonalMatrixDecomposition.m   (classes of static methods, except DeterminantData)
    +algebra/, +linalg/, +symmetry/, +signals/   (see section 11)
    +outermorphisms/, +forms/, +calculus/, +estimation/, +filtering/
    +converters/, +geometry/, +validations/
  tests/      matlab.unittest tests
  tools/      Python scripts that generate reference data from NuGApy
```

One Python module maps to one MATLAB file. Module-level helper functions of a class module
(for example `analyze_spectrum` in `spaces/grassmann.py`) become `Static, Hidden` methods of that
module's class (`nuga.GrassmannSpace.analyzeSpectrum`). Pure-function modules (`kernels/*.py`)
become classes of static methods (`nuga.kernels.Utils.dot`).

**Inside the package every reference to another package member must be fully qualified**
(`nuga.GrassmannSubspace(...)`, `nuga.kernels.Utils.dot(a, b)`). MATLAB does not resolve
unqualified names of the same package.

## 2. Names

| Python | MATLAB |
|---|---|
| class `GrassmannSpace` | class `nuga.GrassmannSpace` (same name) |
| `@property` / `@cached_property` `metric_matrix` | property `MetricMatrix` (UpperCamelCase) |
| class constant attribute (`is_degenerate = False`) | property `IsDegenerate` |
| method `get_metric_gram_matrix` | method `getMetricGramMatrix` (lowerCamelCase) |
| `@classmethod`/`@staticmethod` `euclidean` | `Static` method `euclidean` |
| private `_cross_gram` | `Hidden` public method `crossGram` (if it collides with a public name: `crossGramInternal`) |
| module function `determinant_data` | `Static, Hidden` method `determinantData` of the module's class |
| alias `is_metric_isometry = is_isometry` | a one-line method `isMetricIsometry` that calls `isIsometry` |
| acronyms in names: `ga_op`, `to_ga_text`, `ipns_flat` | `gaOp`, `toGaText`, `ipnsFlat` (only the first letter of each word changes) |

The mapping is mechanical, so code written in parallel by different people links up: to call a
member of another class, look at its Python definition — `@property` means a MATLAB property
(`obj.BasisMatrix`), anything else a method (`obj.basisVector(i)`).

Private Python members become `Hidden` (not `protected`/`private`): Python does not enforce
privacy and the code calls `_helpers` across classes.

## 3. Classes

- **Handle classes** (`classdef X < handle`). Objects are immutable from outside: stored
  properties use `SetAccess = protected`. Python methods that mutate `self` (e.g.
  `QuadraticBivector.add_in_place`) mutate the handle object the same way and return nothing.
  Python helpers that mutate an *array* argument in place return the new array instead (MATLAB
  arrays are values): `a = f(a, ...)`.
- **Stored vs dependent.** A Python property that just returns a private field becomes a stored
  property (`SetAccess = protected`). A computed property becomes `Dependent` with a `get.` method.
  A `@cached_property` becomes a `Dependent` property backed by a `Hidden, Transient` cache
  property filled on first access.
- **Overriding properties.** MATLAB cannot override a `get.` method in a subclass, and a subclass
  cannot redeclare a superclass property. When a Python property is overridden in a subclass:
  - if the Python base declares it abstract, declare it `Abstract` in the MATLAB base and define it
    (with its `get.` method) in each subclass;
  - otherwise the base declares it `Dependent` with `get.Foo(obj)` returning `obj.fooImpl()`, and
    subclasses override the `Hidden` method `fooImpl`.
- **Mixins.** `QuadraticSpace < nuga.QuadraticSpaceBase & nuga.BladeFactoryMixin & nuga.EigenspaceMixin`
  (all handle). Mixins do not declare `Dimensions`/`Tolerances`; they use them through `obj`.
- **Operators.** `__add__` -> `plus`, `__sub__` -> `minus`, `__neg__` -> `uminus`, `__pos__` -> `uplus`,
  `__mul__`/`__rmul__` by a scalar -> `mtimes` and `times` (accept scalar on either side),
  `__truediv__` by a scalar -> `mrdivide` and `rdivide`. `__xor__`, `__invert__`, `__len__`,
  `__getitem__`, `__iter__` are not overloaded (use the named methods). A Python method literally
  named `times`/`divide`/`negative` keeps its name (in MATLAB `times` *is* `.*`, same meaning).
- `__eq__` -> `eq` (only where Python defines it); `__repr__`/`__str__` -> `toString(obj)` returning
  the same text, plus `disp(obj)` that prints it.
- Constructors keep the Python signature, with defaults handled by `nargin`/`arguments`.

## 4. Values and types

| Python | MATLAB |
|---|---|
| 1-D ndarray (vector) | **column** vector (n x 1); accept row or column on input (`x(:)`) |
| 2-D ndarray | same matrix |
| float / int | double scalar |
| bool | logical scalar |
| `None` | `[]` (test with `isempty`) |
| tuple return `(a, b)` | multiple outputs `[a, b] = f(...)`, same order (also NamedTuples) |
| `list[float]` | column vector |
| index tuple (IndexSet) `(0, 2)` | row vector of **1-based** indices `[1 3]` |
| list of vectors | n x k matrix with the vectors as columns |
| list of objects | 1 x k cell array |
| list of tuples, e.g. planes `(u1, u2, w)` | struct array, fields named after the tuple items in UpperCamelCase (`U1`, `U2`, `W`) |
| `dict[complex, subspace]` (eigenspaces) | struct array with fields `Eigenvalue` (complex scalar) and `Subspace`, in Python insertion order |
| `dict[tuple, float]` (blade terms) | struct array with fields `Indices` (1-based row) and `Value` |
| `*args` | `varargin` |
| keyword-only argument `weight=1.0` | trailing name-value pair `'Weight', w` |
| optional positional argument | optional positional argument, same order and default |
| dataclass (internal) | struct with UpperCamelCase fields |
| `Enum` | MATLAB `enumeration` class, same member names (UPPER_CASE kept) |

**All indices are 1-based** in the MATLAB API and internally: basis vectors, blade index sets,
`metricMatrixItem(i, j)`, `basisVector(i)`, row/column counts like `zeroOutFirstRows(k)` keep their
meaning (a count, not an index). GA text output must be identical to Python's (e.g. `e1^e3`).

## 5. Errors

`error('nuga:<PythonExceptionName>', message, ...)` with the Python exception class name:
`nuga:ValueError`, `nuga:RuntimeError`, `nuga:IndexError`, `nuga:NotImplementedError`,
`nuga:OverflowError`, `nuga:LinAlgError`, `nuga:TypeError`, `nuga:ZeroDivisionError`.
Keep the Python message text. Where Python catches an exception type, catch by identifier
(`strcmp(ME.identifier, 'nuga:RuntimeError')`), and rethrow anything else.
A Python `except` of a base class also catches its subclasses, so catch every identifier of the
family: `ValueError` -> {ValueError, LinAlgError, StatisticsError}; `RuntimeError` ->
{RuntimeError, NotImplementedError}; `ArithmeticError` -> {ZeroDivisionError, OverflowError};
`LookupError` -> {IndexError, KeyError}; `Exception` -> any `nuga:` error (and MATLAB errors the
Python code would also see as exceptions).
Python `numpy.linalg.LinAlgError` raised by NumPy itself (singular `solve`, non-converging SVD) has no
MATLAB counterpart (MATLAB warns and returns Inf/NaN): where the Python code relies on it, test the
condition explicitly and raise `nuga:LinAlgError`. Silence MATLAB's singular-matrix warnings only
where Python does not care.

## 6. Numerics

The rule is: **same algorithm, same operation order, same thresholds.**

- **Fixed lane order kernels.** Use `nuga.kernels.Utils.dot`, `laneReduce`, `symmetricGram`,
  `crossProduct`, `symmetricCongruenceLane`, `symmetricMultiply` exactly where Python uses them.
  They are bit-identical to NumPy (tested). Where Python uses `@`/`np.dot`/`np.sum`, use `*`/`sum`
  (BLAS order; results agree to rounding, not bit for bit).
- **FMA.** MATLAB has no general FMA. Replace every `math.fma(a, b, c)` by
  `nuga.kernels.Utils.fma(a, b, c)` (Dekker product + TwoSum: exact for the error-free pattern
  `fma(a, b, -a*b)`, otherwise within one rounding). `nuga.kernels.Utils.twoProduct` gives the
  pair `(a*b, exact error)`.
- `np.sum` inside a compensated kernel: `nuga.kernels.Utils.numpySum` (NumPy's pairwise order).
  Elsewhere plain `sum`.
- **Non-unique results.** Where the mathematical result is not unique, NumPy and MATLAB may
  legitimately return different matrices: SVD/eigen bases of repeated or zero singular values, the
  orthogonal complement in Procrustes maps of k < n frames, Schur bases. Never "fix" the port to
  match such bits; compare invariants (the map's action on the frames, projectors).
- **NumPy/SciPy -> MATLAB**

| Python | MATLAB | Watch out |
|---|---|---|
| `np.linalg.svd(a)` (full_matrices=True) | `[U, S, V] = svd(a)`; `s = diag(S)` | Python returns `vt` = `V'`; `vt[r:].T` is `V(:, r+1:end)` |
| `np.linalg.svd(a, full_matrices=False)` | `svd(a, 'econ')` | |
| `np.linalg.svd(a, compute_uv=False)` | `svd(a)` | |
| `np.linalg.eigh(g)` | `nuga.kernels.Utils.eigh(g)` | symmetrises, sorts ascending |
| `np.linalg.eigvalsh` | `sort(eig((g+g')/2))` | |
| `np.linalg.eig`, `eigvals` | `eig` | order differs: never rely on it |
| `np.linalg.qr(a)` (reduced) | `[Q, R] = qr(a, 'econ')` | for square `a` same as `qr(a)` |
| `np.linalg.solve(a, b)` | `a \ b` | check singularity if Python relies on LinAlgError |
| `np.linalg.pinv(a)` (rcond=1e-15) | `nuga.kernels.Utils.pinv(a)` | MATLAB's default tolerance differs |
| `np.linalg.lstsq(a, b)` | `nuga.kernels.Utils.lstsq(a, b)` | minimum-norm solution |
| `np.linalg.det`, `slogdet` | `det`, `nuga.kernels.Utils.slogdet` | |
| `np.linalg.norm(x)` (vector or matrix) | `norm(x)` for vectors, `norm(x, 'fro')` for matrices | numpy's default for 2-D is **Frobenius**, MATLAB's is spectral |
| `np.linalg.norm(x, 2)` on a matrix | `norm(x, 2)` | |
| `np.linalg.cholesky` | `chol(a, 'lower')` | |
| `scipy.linalg.expm`, `logm` | `expm`, `logm` | |
| `scipy.linalg.schur(a, output='real')` | `[Q, T] = schur(a, 'real')` | Python returns `(T, Q)` |
| LAPACK `dtrsen` | `ordschur` (see `nuga.kernels.Linalg.orderRealSchur`) | |
| `np.cbrt(x)` | `nthroot(x, 3)` | `x^(1/3)` is complex for x < 0 |
| `np.sign` | `sign` | both give 0 at 0 |
| `np.argmax` | `[~, i] = max(...)` | both return the first maximum |
| `np.sort` / `sorted` | `sort` | both stable |
| `x // y`, `x % y` | `floor(x / y)`, `mod(x, y)` | `mod` follows the sign of y like Python |
| `math.isfinite`, `math.isnan` | `isfinite`, `isnan` | |
| `math.atan2`, `math.hypot` | `atan2`, `hypot` | |
| `np.outer(a, b)` | `a(:) * b(:).'` or `a(:) .* b(:).'` | |
| `cs_exp/cs_cosh/cs_sinh` | `exp/cosh/sinh` | MATLAB already returns ±Inf on overflow |
| `0.0 + x` to clear signed zeros | `x + 0` | keep it where Python does it |

- Tolerances come from `nuga.NumericalLinearAlgebraTolerances` (`Zero`, `Geometric`,
  `Equivalence`, `Convergence`, `Rank`, `Dimensions`, `metricCheckTolerance(n)`).

## 7. Random numbers

Python `rng: numpy.random.Generator` -> MATLAB `RandStream` (optional argument; default
`RandStream.getGlobalStream()`). `rng.random(n)` -> `rand(rs, n, 1)`;
`rng.uniform(lo, hi, size)` -> `lo + (hi - lo) * rand(rs, size...)`; `rng.uniform(lo, hi)` (scalar)
-> `lo + (hi - lo) * rand(rs)`; `rng.standard_normal((n, k))` -> `randn(rs, n, k)`;
`rng.integers(lo, hi)` -> `randi(rs, [lo, hi - 1])`. The streams differ from NumPy's, so random
objects are not comparable across languages; tests feed explicit inputs instead.

## 8. Documentation

Each class gets an H1 line and a short description taken from the Python docstring; each public
method gets a one-line help comment (more if the Python docstring explains a contract). MATLAB help
format (`%` comments right after the `function` line).

## 9. Testing a port

- Quick checks: `matlab -batch "addpath('<NuGA-MATLAB>'); <statements>"`.
- Reference values: a Python script run with `../.venv/bin/python -I` (NuGApy is importable there)
  computes results and saves them with `scipy.io.savemat(file, dict, oned_as='column')`; the
  MATLAB test loads them and compares. Compare to ~1e-12 relative (BLAS/LAPACK differ in the last
  bits), bit for bit only where Python documents a fixed lane order.
- Never compare eigenvector signs or bases of repeated eigenvalues directly: compare projectors,
  Plücker coordinates or other invariants (as the Python validations do).

## 10. Decisions made while porting (read before extending a class)

- A module function whose name collides with a public method of its class gets the `Internal`
  suffix, like private members: `bivectors/grassmann.py::pfaffian` ->
  `nuga.GrassmannBivector.pfaffianInternal(c, zeroThreshold)`; `_validate_frame_pair` ->
  `validateFramePairInternal`.
- Python `-1` "no position" markers in internal structs become `0` (e.g. `SpectralEntry.Start`).
- Python `None` returns become `[]` (`tryLeadingInvariantSubspace` returns `[basis, t11]`, both
  `[]` for None; `factorizeIsometryToNormals` returns `[]` for the identity).
- `GrassmannSimilitude` has a zero-argument constructor path: subclasses (`QuadraticSimilitude`)
  call it and then set `BaseSpace`, `ReflectionVectorsMatrix`, `ScalingFactor` and the Hidden
  protected `Unit`, `Conormals`, `NormsSq` (k x 1). Similitude `*` and `/` compose.
- `GrassmannBivector.seedProbeSigns(count)` reproduces NumPy's `default_rng(0x5EED)` probe signs
  used by `is_simple_blade` (bit-identical); reuse it in `QuadraticBivector`.
- Struct field names: `enumerateIndexed` -> `I`, `J`, `Value`; `getEigenvectors` -> `Eigenvalue`,
  `Eigenvector`; `getGaBasisScalarDictionary` -> `Indices`, `Value`; eigenspace dictionaries ->
  `Eigenvalue`, `Subspace`; skew planes -> `U1`, `U2`, `W`.
- `vector(x1, x2, ...)` with scalars means coordinates; a weight is passed as `vector(v, w)` with a
  non-scalar `v`, or as `'Weight', w`. Points are matrix columns or a cell array of vectors.
  `compositeRotation` accepts a struct array (`Plane`, `Angle`), `{plane, angle}` cells or
  alternating arguments. `rng` arguments are optional and default to the global stream.
- `PlaneExponential` is a value class (fields `Kind`, `N1u`, ..., `F2`).
- Error messages quote 1-based indices.
- Private Python fields: `GrassmannSubspace._space` -> Hidden stored property `Space`; `_basis`,
  `_weight` -> `BasisMatrix`, `Weight`. Check the MATLAB base class for the exact field names
  before writing a subclass.
- `GrassmannSubspace` properties that `QuadraticSubspace` overrides are Dependent and read Hidden
  hook methods: `baseSpaceImpl`, `baseGrassmannSpaceImpl`, `metricEntryScaleImpl` (behind Hidden
  `MetricEntryScale`), `metricGramMatrixImpl`, `weightedMetricGramMatrixImpl`. Override the hook,
  never redeclare the property.
- `toString` returns Python's `__str__` text; `__repr__` (when both exist) is the Hidden `repr`.
- `divide` by 0 raises `nuga:ZeroDivisionError`; out-of-range indices raise `nuga:IndexError`.
- `diag` of a 1 x k or k x 1 matrix builds a matrix in MATLAB: to extract singular values of a full
  `svd`, use `S(sub2ind(size(S), 1:r, 1:r))` (or `nuga.GrassmannSubspace.diagOf`).
- Tuple-valued properties are rows: `MetricMatrixDeterminant = [sign, logAbs, value]` (spaces),
  `MetricGramMatrixDeterminant = [sign, logAbs]` (subspaces).
- Python abstract properties are `(Abstract, Dependent, SetAccess = protected)` in the base class
  and get `get.` methods in the concrete class.
- Python classmethod factories that build `cls(...)` are redeclared in every subclass that must
  return its own type (`fromColumnVectors`, `fromVectors`, `fromPoints`); `_subspace_type`
  returns a class name, used through `feval`.
- Converter and space private fields are Hidden properties; names that clash with a public
  property get `Internal` (`tolerancesInternal`, `formatNumberInternal`, `IsEuclideanInternal`).
- Python caches are Hidden Transient `*Cache` properties where `[]` means "not computed";
  mutating methods clear them via the overridable `invalidateCaches`.
- `*_in_place` methods on arrays return the updated array; on handle objects they mutate `obj`
  and return nothing. MATLAB-only argument checks raise the NumPy error type (`nuga:IndexError`
  instead of silently growing a matrix, `nuga:LinAlgError` for an exactly singular `inv`/`solve`,
  `nuga:TypeError` where Python's `float()` would fail).
- `SchurReduction` is a struct (`Q`, `Rates`); its methods are Static Hidden helpers of
  `QuadraticBivector`. Plane lists are struct arrays (`U1`, `U2`, `W`), `[]` for None.
- `_eoi_terms` returns a struct array (`Indices`, `Value`).
- Python classmethods / staticmethods that a subclass overrides and that other class methods call
  through `cls` (CGA column writers `_write_*`, `_minkowski_inner`) are ordinary Hidden methods,
  so the call dispatches to the subclass; class attributes that name a type (`_components`)
  become a Hidden method returning the class name (`componentsType`), used via `feval`.
- NamedTuples become structs built by Static Hidden factories that own the field names
  (`centerAndSquaredRadius` -> `Center`, `SquaredRadius`; `weightAndCenter` -> `Weight`, `Center`).
- NumPy slicing/broadcasting that MATLAB would silently grow or reshape is checked explicitly
  (`CGaGeometricSpaceCore.npAssign`, `headRows`, `needLength`, `npSubtract`): reuse these helpers.
- Never name a local function, nested function or Static helper after a MATLAB operator function
  (`plus`, `minus`, `times`, `le`, `lt`, `eq`, `and`, ...) or a common builtin (`print`, `run`,
  `diag`, `min`, `error`): inside the file it shadows the operator or builtin. Use `...Internal`.
- `@() error(...)` used where a value is requested raises `MATLAB:maxlhs`, not the intended error:
  write a nested function that calls `error` instead.
- Oracle validations keep trial numbers, stratum and home codes 0-based (they are seeds and report
  labels, as in Python); every other index is 1-based. Index arrays with `stratum + 1`.
- Oracle validations (`+nuga/+validations`, `DD`, `DDMatrix` and their users) need the Symbolic Math
  Toolbox (`vpa`, 34 digits ~ 106 bits); `DD.usePrecision()` sets and restores `digits`. The
  library and every other validation must not depend on any toolbox.

## 11. The packages `algebra`, `linalg`, `symmetry` and `signals`, and vectorized code

These packages follow NuGApy in names, conventions and results. Inside, they are written for MATLAB:

- **Value classes that hold N items.** `Multivector`, `Rotor`, `Versor`, `Quaternion`, `DualQuaternion` and
  `PolarDecomposition` keep one column per item. An object with one item combines with an object of N items (implicit
  expansion). Python needs a list of objects for the same data.
- **Pages.** One matrix per frequency, sample or angle is an n x n x T array. Products over all pages use one reshaped
  matrix product (`nuga.symmetry.Kernels.pageMultiply`) or implicit expansion.
- **Signals are channels x time** (N x T). NuGApy uses (T, N). Column-major `x(:)` therefore equals `x.ravel()` in NuGApy,
  and an operator on whole signals is the same matrix in both.
- **Multivectors.** `Blades` is a sorted K x 1 `uint64` vector of bit masks (bit i-1 is e_i) and `Values` is K x N.
  Products build all pairs of blades with bit operations and add equal blades with `accumarray`. The limit is 64 basis
  vectors. A new operation should go through `GeometricAlgebra.productTerms`.
- **Operators.** `*`, `^`, `|`, `~`, `'` are overloaded for multivectors only. `|` has a lower precedence than `+`, so
  write `(a | b) + c`.
- **Numbers that name something** (harmonics, sequences, eigenvalue exponents) start at 0. Positions in arrays, basis
  indices and the `'Reference'` axis of `nuga.signals` start at 1.
- **Options** are name-value pairs in UpperCamelCase.

Rules for the older classes:

- A loop over the entries, rows or columns of a matrix is written as a matrix expression, unless the order of the
  operations is part of the contract. That is the case in the lane-order kernels of `nuga.kernels.Utils` and in
  Gram-Schmidt steps. Their comments say so.
- `nuga.kernels.Reflections` uses fixed directions where NuGApy draws random ones, and its Schur forms depend on LAPACK.
  The tests therefore compare the number of the normals and their product with NuGApy, not the normals.
- After such a change, replay the recorded sessions (`runAllTests('DiffTest')`) before anything else.

GNU Octave accepts code that MATLAB does not load or that fails in MATLAB:

- `(a * b).inverse()` is a syntax error in MATLAB. Write `inverse(a * b)`, or use a variable. `f(x).inverse()` is allowed.
- A test class must not have a method with the name of a sealed method of `matlab.unittest.TestCase`, such as `run` or `log`.
- `verifyTrue` needs one logical value, not an array.
- Tests with random numbers start with `tc.seed(k)` of `CaseReplayTestCase`, which restores the generator of the user. MATLAB
  and Octave draw different numbers for the same seed, so a limit must not depend on the seed.

## 12. Help text and comments

- Every class has a help block: what it is, its conventions, how to create it, an example, and `See also`.
- Every method and function starts with a line `%NAME What it does.` in upper case, so `help` finds it. This includes
  nested and local functions. Property getters and one-line functions need none.
- Comments inside a function explain why: the reason for a formula, a threshold or an order of operations.
