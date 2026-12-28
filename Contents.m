% NuGA-MATLAB: numerical geometric algebra over real quadratic spaces of any signature
% Version 0.15.0 (MATLAB port of NuGApy 0.15.0) 28-Dec-2026
%
% Put this folder on the path; the classes are in the package nuga (+nuga).
%
% Tolerances and plane exponentials (package nuga)
%   nuga.NumericalLinearAlgebraTolerances - Tolerance set used by every space (Zero, Geometric, Equivalence, ...).
%   nuga.PlaneExponential                 - The exponential of a 2-blade generator in any metric.
%   nuga.PlaneExponentialKind             - How PlaneExponential.analyze writes the exponential.
%   nuga.QuadraticSpaceMetricMatrixKind   - How a quadratic space stores its metric matrix.
%   nuga.QuadraticSpaceBasisSpecs         - Labels of a display basis, with text and LaTeX output (e_o, e_inf, ...).
%
% Grassmann family: the identity-metric engine (package nuga)
%   nuga.GrassmannSpace         - Grassmann space of dimension n, metric M = I.
%   nuga.GrassmannSubspace      - Weighted k-dimensional subspace (blade) of a Grassmann space.
%   nuga.GrassmannBivector      - Bivector of a Grassmann space.
%   nuga.GrassmannSimilitude    - Similitude of a Grassmann space: reflection normals and a scale.
%
% Generic quadratic layer (package nuga)
%   nuga.QuadraticSpaceBase     - Representation-independent part of a quadratic space.
%   nuga.QuadraticSpace         - Generic layer of the Euclidean, Canonical, Sylvester and Witt spaces.
%   nuga.QuadraticSubspace      - Blade of a quadratic space with a symmetric metric M.
%   nuga.QuadraticBivector      - Bivector of a quadratic space (generator L = C*M).
%   nuga.QuadraticSimilitude    - Scaled product of metric reflections.
%
% Euclidean family, M = I (package nuga)
%   nuga.EuclideanQuadraticSpace - Euclidean quadratic space.
%   nuga.EuclideanSubspace       - Blade of a Euclidean space.
%   nuga.EuclideanBivector       - Bivector of a Euclidean space.
%   nuga.EuclideanSimilitude     - Similitude of a Euclidean space.
%
% Canonical family, M = diag(eta), eta in {-1, 0, +1} (package nuga)
%   nuga.CanonicalQuadraticSpace - Diagonal metric of any signature, degenerate allowed.
%   nuga.CanonicalSubspace       - Blade of a canonical space.
%   nuga.CanonicalBivector       - Bivector of a canonical space.
%   nuga.CanonicalSimilitude     - Similitude of a canonical space.
%
% Sylvester family, M = Q*diag(s.*eta)*Q' (package nuga)
%   nuga.SylvesterQuadraticSpace - General symmetric metric through its inertia factorisation.
%   nuga.SylvesterSubspace       - Blade of a Sylvester space.
%   nuga.SylvesterBivector       - Bivector of a Sylvester space.
%   nuga.SylvesterSimilitude     - Similitude of a Sylvester space.
%
% Witt family, signature (p, q) as null pairs and a definite tail (package nuga)
%   nuga.WittQuadraticSpace     - Non-degenerate metric of signature (p, q) in the Witt basis.
%   nuga.WittSubspace           - Blade of a Witt space.
%   nuga.WittBivector           - Bivector of a Witt space.
%   nuga.WittSimilitude         - Similitude of a Witt space.
%
% Kernels (package nuga.kernels, classes of static methods)
%   nuga.kernels.Utils          - Fixed lane-order and compensated dot products and sums, eigh, pinv, lstsq.
%   nuga.kernels.Accuracy       - Error-free transforms (twoSum, twoProduct), Dot2, versor kernels.
%   nuga.kernels.Linalg         - Real Schur forms, skew exponentials and logarithms, Procrustes maps.
%   nuga.kernels.Reflections    - Factorisation of an isometry into reflections.
%   nuga.kernels.DeterminantData - Determinants as mantissa and exponent, without overflow.
%   nuga.kernels.OrthogonalMatrixDecomposition - Invariant planes and logarithms of orthogonal matrices.
%
% Linear maps between spaces (package nuga.outermorphisms)
%   nuga.outermorphisms.Outermorphism          - A linear map between two spaces, for vectors, blades, bivectors and multivectors.
%   nuga.outermorphisms.OperatorOutermorphism  - A map of a space to itself, with powers, logarithm, invariants and tests.
%   nuga.outermorphisms.OutermorphismSvd       - The singular value decomposition for the metrics of both spaces.
%   nuga.outermorphisms.PolarDecomposition     - A map as an isometry after a stretch.
%   nuga.outermorphisms.OuterDerivation        - The velocity of a linear flow; its exponential is an outermorphism.
%
% Forms (package nuga.forms)
%   nuga.forms.BilinearForm    - An inertia, a stiffness, a weight or another number that is linear in two vectors.
%   nuga.forms.PrincipalAxes   - The principal values and axes of a symmetric form, such as the modes of a vibration.
%   nuga.forms.AlternatingForm - A linear form, or a number for k vectors that changes its sign when two of them change places.
%   nuga.forms.DifferentialForm - An alternating form at every point, with derivatives and integrals.
%
% Full multivectors (package nuga.algebra; one object holds N multivectors)
%   nuga.algebra.GeometricAlgebra - A metric plus the factories of its multivectors.
%   nuga.algebra.Multivector      - Sparse multivectors with all products, inverses, duals and functions.
%   nuga.algebra.Rotor            - Even unit versors; also ScalingRotor and Versor.
%   nuga.algebra.Outermorphism    - Extension of a linear map to all grades; also LinearMap and MapSequence.
%   nuga.algebra.Projector        - Projection on a blade; also Reflector and BladeSubspace.
%   nuga.algebra.VectorFrame      - Lists of vectors, reciprocal frames; also GramSchmidtFrame.
%   nuga.algebra.ConformalSpace   - A small conformal model on multivectors.
%   nuga.algebra.BivectorAlgorithms - Invariant planes and exponentials of bivectors.
%   nuga.algebra.Convert          - To and from subspaces, bivectors and similitudes.
%   nuga.algebra.Basis            - Basis blades as bit masks, and the signs of their products.
%
% Rotations and linear maps (package nuga.linalg)
%   nuga.linalg.Quaternion        - N quaternions as rotors of 3-D space.
%   nuga.linalg.DualQuaternion    - N rigid motions, points, lines or planes of 3-D space.
%   nuga.linalg.PlanarRotation    - Rotation in one plane of R^n.
%   nuga.linalg.HyperplaneReflection, nuga.linalg.DirectionalScaling - Other elementary maps.
%   nuga.linalg.MapSequence       - Maps applied in turn, and factorizations of matrices into them.
%
% Operators that commute with a symmetry (package nuga.symmetry; signals are N x T)
%   nuga.symmetry.Groups          - Named groups: cyclic shifts, quarter turn, rotations, time shifts, ...
%   nuga.symmetry.Operators       - Projection on a symmetry class and the distance rho from it.
%   nuga.symmetry.OperatorClass, nuga.symmetry.Commutant - The class, its basis and its dimension.
%   nuga.symmetry.Transforms      - Unitary DFTs over channels and time, analytic signals.
%   nuga.symmetry.SequenceTransform, ClarkeTransform, SparseSequenceRealization - Symmetrical components.
%   nuga.symmetry.CirculantOperator, ConvolutionOperator, SteeredConvolution - Equivariant operators.
%   nuga.symmetry.DftCartanStructure, SpinLift, RealifiedDftRotor - The DFT as a rotation.
%   nuga.symmetry.Polarization, PolarizedHarmonicSpectrum, TimeFrequency - Ellipses and circles in signals.
%   nuga.symmetry.Passivity, MemorylessPassivity, BalancedStability - Certificates from a symmetry.
%   nuga.symmetry.ModeDecomposition - The modes of any group.
%   nuga.symmetry.StateSpaceModel, StabilityMargin - Causal passivity and safe perturbations.
%
% Vector signals (package nuga.signals; signals are n x T)
%   nuga.signals.VectorSignals      - Vector-valued convolution and Fourier transforms.
%   nuga.signals.PolarDecomposition - Lengths, angles and rotation planes of the samples.
%
% Derivatives and integrals (package nuga.calculus)
%   nuga.calculus.Operators              - Derivatives of functions of multivectors.
%   nuga.calculus.SpaceOperators         - Derivatives of functions of vectors, bivectors, blades and similitudes of the quadratic spaces.
%   nuga.calculus.ScalarJet              - A number that carries its derivatives.
%   nuga.calculus.MultivectorJet         - A multivector that carries its derivatives.
%   nuga.calculus.VectorTangent          - A vector of a quadratic space and its rates.
%   nuga.calculus.BivectorTangent        - A bivector of a quadratic space and the rates of its coefficient matrix.
%   nuga.calculus.SubspaceTangent        - A blade w q_1 ^ ... ^ q_k and its rates.
%   nuga.calculus.SimilitudeTangent      - A similitude S = s R and its rates: S' = (sigma + W M) S.
%   nuga.calculus.Geodesics              - Geodesics between the subspaces of a space with a positive definite metric, with derivatives.
%   nuga.calculus.Sensitivity            - How errors of the arguments change the exponential and the logarithm of bivectors.
%   nuga.calculus.VectorManifold         - A curved surface of any dimension in the vectors of a geometric algebra.
%   nuga.calculus.ManifoldPoint          - The tangent space and the curvature of a surface at one point.
%   nuga.calculus.IntegrationDomain      - An oriented curve, surface or solid, or a mesh, and integrals over it.
%   nuga.calculus.Moments                - The mass, the centroid and the inertia of a domain.
%   nuga.calculus.QuadratureRule         - The points and weights of the integrals.
%
% Fits (package nuga.estimation)
%   nuga.estimation.TransformationFit      - Least-squares fits of motors, similarities and conformal maps to measured objects.
%   nuga.estimation.FittedObjects          - Flats, rounds and subspaces fitted to data points, with derivatives by the points.
%   nuga.estimation.ProjectiveMapFit       - Fits of linear maps, affine maps, homographies and cameras to points and lines.
%   nuga.estimation.MapFitResult           - A fitted map, the weights of the data and the uncertainty of the map.
%   nuga.estimation.LeastSquares           - The Levenberg-Marquardt method for unknowns that live in a group.
%
% Kalman filters (package nuga.filtering)
%   nuga.filtering.LinearKalmanFilter     - The Kalman filter for x' = F x + c + w and z = H x + c + v.
%   nuga.filtering.Covariance             - A covariance as a square root S with P = S S', and directions about which nothing is known.
%   nuga.filtering.UpdateGeometry         - A linear measurement as vectors and a blade of a Euclidean space.
%   nuga.filtering.FilterStep             - A measurement and then a step in time as a linear relation between the blades of covariances.
%   nuga.filtering.SteadyResponse         - The transfer matrices of a filter in its steady state.
%   nuga.filtering.SpectralFilters        - Filters as functions of the frequency: Wiener filters and spectra (static methods).
%   nuga.filtering.Consistency            - Tests that tell whether the covariance of a filter agrees with its errors.
%   nuga.filtering.KalmanFilter           - The Kalman filter for the states of a nuga.filtering.StateSpace.
%   nuga.filtering.Gaussian               - A state together with the covariance of its small changes.
%   nuga.filtering.HuberLoss              - Normal errors up to a distance. A more distant group of numbers pulls with a constant force.
%   nuga.filtering.StudentTLoss           - Errors with Student's t distribution. A very distant group has almost no influence.
%   nuga.filtering.RobustLoss             - The base class of the losses, for updates that wrong measurements cannot spoil.
%   nuga.filtering.NoiseEstimate          - A noise covariance that a filter estimates, while it runs or for recorded data.
%   nuga.filtering.StateMeasurement       - A measured value of a function of the state.
%   nuga.filtering.VectorStates           - Vectors, whose changes are added.
%   nuga.filtering.VersorStates           - The versors that are products of exponentials of some bivectors.
%   nuga.filtering.SubspaceStates         - Subspaces of one dimension in a space with a positive definite metric.
%   nuga.filtering.ProductStates          - Several states together, as a cell row.
%   nuga.filtering.MotorStates            - The transformations of a group as versors of PGA or CGA.
%   nuga.filtering.MotorFilter            - The Kalman filter for a versor X that takes the coordinates of a body to those of the world.
%   nuga.filtering.InertialFilter         - The Kalman filter for a body with sensors for its angular velocity and its acceleration.
%   nuga.filtering.RoundFilter            - The Kalman filter for a circle or a sphere that moves with known or uncertain motions.
%   nuga.filtering.SubspaceMotionFilter   - The Kalman filter for a subspace that turns with a slowly changing velocity.
%   nuga.filtering.SymmetricKalmanFilter  - The linear Kalman filter of a system with a symmetry, as one small filter for each mode.
%   nuga.filtering.CovarianceSymmetry     - The symmetry of covariances: averages, distances, a statistical test and filters with averaged noise.
%   nuga.filtering.RotatingFrameFilter    - A Kalman filter for a system whose matrices are constant in a frame that turns by the same rotation in each step.
%   nuga.filtering.PolyphaseTracker       - Follows the phasors of chosen sequences and harmonics of a polyphase signal, sample by sample.
%   nuga.filtering.UncertainEllipse       - The ellipse of an uncertain phasor, with the errors of its shape and position.
%   nuga.filtering.PoseSymmetry           - The symmetry of the error of a pose that is measured with a set of points.
%
% Converters (package nuga.converters)
%   nuga.converters.WittMetricConverter           - Exact Witt <-> canonical <-> Sylvester coordinates.
%   nuga.converters.SymmetricToInertiaConverter   - Sylvester space to its inertia form diag(+1, -1, 0).
%   nuga.converters.SymmetricToDiagonalConverter  - Sylvester space with eigenvalues in {-1, 0, +1} to canonical.
%   nuga.converters.SymmetricToEuclideanConverter - Sylvester space with unit eigenvalues to Euclidean.
%   nuga.converters.BilinearSpaceConverter        - Linear change of coordinates between Sylvester spaces.
%
% Geometry (package nuga.geometry)
%   nuga.geometry.PGaGeometricSpace          - Projective GA over a Galilean space: points, planes, motors.
%   nuga.geometry.PGaProjectiveMap           - Affine maps, homographies and cameras for points, lines and planes.
%   nuga.geometry.CanonicalCGaGeometricSpace - Conformal GA in the canonical layout (e1..en, e+, e-).
%   nuga.geometry.WittCGaGeometricSpace      - Conformal GA in the Witt layout (eo, -einf, e1..en).
%   nuga.geometry.CGaGeometricSpaceCore      - Shared CGA encoders, decoders, predicates and versors.
%   nuga.geometry.CGaBladeComponents         - Decoded CGA blade: kind, attitude, centre, squared radius.
%   nuga.geometry.CGaBladeKind               - Kind of a CGA blade: DIRECTION, TANGENT, FLAT, ROUND.
%   nuga.geometry.AffineSubspace             - Affine flat: origin plus a Euclidean linear subspace.
%   nuga.geometry.DualQuaternion             - Dual quaternion of a rigid motion (scalar class of the motors).
%   nuga.geometry.ConformalRounds            - Accurate centres and radii of rounds and tangents.
%   nuga.geometry.PGaCalculus, CGaCalculus   - Points, planes, rounds and motions with rates.
%   nuga.geometry.EuclideanMotion, RigidVelocity, VelocityField - Motions and their velocities.
%
% Validations (package nuga.validations; entry points of the NuGApy suites)
%   runValidations                                                     - python -m nuga.validations: run any suite by name.
%   GrassmannSpaceAccuracyEvaluator.runFullBenchmarks                  - grassmann.
%   <Family><Kind>AccuracyEvaluator.runFullBenchmarks                  - {euclidean,canonical,sylvester,witt}-{space,subspace,bivector,similitude}.
%   PseudoEuclideanAccuracyEvaluator.runPseudoEuclidean                - pseudo-euclidean.
%   WittSpaceRobustnessEvaluator                                       - witt-robustness (runFullEvaluation per signature).
%   RotorPipelineTracer.trace                                          - rotor-tracer.
%   WittMetricConverterValidations.validateAll                         - witt-converter.
%   EuclideanValidations.validateAll                                   - euclidean-validations.
%   QuadraticSpaceValidations.validateAll                              - quadratic-space-validations.
%   WittMetricQuadraticValidations.runWittMetricQuadratic              - witt-metric-quadratic.
%   EuclideanMetricQuadraticValidations.runEuclideanMetricQuadratic    - euclidean-metric-quadratic.
%   Quadratic<Kind>s<Reference>AccuracyEvaluator.runCross<Kind>s<Reference> - cross-{spaces,subspaces,bivectors,similitudes}-{witt,euclidean}.
%   {Spaces,Subspaces,Bivectors,Similitudes}AccuracyEvaluator.runFullBenchmarks - *-oracle (Symbolic Math Toolbox).
%   CGaGeometricSpaceValidations.runCgaGeometricSpaceValidations       - cga-geometric-space-validations.
%   CanonicalCGaValidations.runCanonicalCgaValidations                 - canonical-cga-validations.
%   CanonicalCGaAccuracyEvaluator.runCanonicalCgaAccuracy              - canonical-cga-accuracy.
%   WittCGaAccuracyEvaluator.runWittCgaAccuracy                        - witt-cga-accuracy.
%   CGaImplementationComparisonEvaluator.runCgaComparison              - cga-comparison.
%
% Tests and tutorial
%   runAllTests                 - Run the matlab.unittest suite in tests/ (optionally filtered by name).
%   tutorial/NuGA_Tutorial.m    - The tutorial (Parts 1-11 in tutorial/NuGA_Tutorial_Part<k>.m).
%
% See README.md, CHANGELOG.md, PORTING_CONVENTIONS.md and PYTHON_FINDINGS.md.
