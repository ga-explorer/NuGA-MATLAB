classdef CanonicalSpaceAccuracyEvaluator < nuga.validations.CanonicalEvaluatorBase
    %CANONICALSPACEACCURACYEVALUATOR Accuracy benchmarks of one canonical (diagonal) quadratic space.
    %   Port of validations/canonical_space.py (C# CanonicalSpaceAccuracyEvaluator). One evaluator
    %   per named diagonal space of nuga.validations.CanonicalEvaluatorBase.getSpaces. Benchmarks
    %   run in the C# RunFullBenchmark order and keep the C# result titles. The
    %   representation-consistency benchmark compares against nuga.SylvesterQuadraticSpace.diagonal(eta).
    %
    %   ev = nuga.validations.CanonicalSpaceAccuracyEvaluator(space, spaceName, trials = 1000, seed = 42, verbose = false)
    %   results = ev.runFullBenchmark();
    %   results = nuga.validations.CanonicalSpaceAccuracyEvaluator.runFullBenchmarks(dims, trials, seed, verbose)
    %
    %   Reuse by other evaluators (Python "run_x = CanonicalSpaceAccuracyEvaluator.run_x"):
    %   the body of every benchmark and helper is the Static, Hidden method <name>On(ev, ...),
    %   and the instance method <name>(obj, ...) only calls it. A Sylvester or Witt evaluator
    %   that borrows a benchmark calls nuga.validations.CanonicalSpaceAccuracyEvaluator.<name>On(obj).
    %   The bodies reach everything through ev (Space, N, Trials, Random, Reference, M, Diag,
    %   printResults and the helpers rv, rm, isometryError, metricReflection,
    %   randomNonNullNormal, randomMetricIsometry, randomProperRotation, defectiveMap,
    %   randomBivector, eigen), so the borrowing class's own overrides (M, isometryError,
    %   randomBivector, eigen, ...) are used, as in Python.
    %
    %   Porting notes
    %   - Python chk (module quadratic_checks) is nuga.validations.QuadraticChecks; its
    %     functions are called through an instance (chk = nuga.validations.QuadraticChecks()).
    %     The class attribute chk = chk is not ported: no body reads self.chk.
    %   - _fro is the file-local function fro; bit_mismatches is the Static method bitMismatches.
    %   - Python tuples are multiple outputs; eigenspace dictionaries struct arrays
    %     (Eigenvalue, Subspace); blade terms struct arrays (Indices, Value); indices 1-based.

    properties (Dependent)
        Diag    % metric diagonal of the space (column)
        M       % metric matrix of the space
    end

    methods
        function obj = CanonicalSpaceAccuracyEvaluator(varargin)
            %CANONICALSPACEACCURACYEVALUATOR CanonicalSpaceAccuracyEvaluator(space, spaceName, trials = 1000, seed = 42, verbose = false)
            obj@nuga.validations.CanonicalEvaluatorBase(varargin{:});
        end

        function list = benchmarks(obj)
            %BENCHMARKS The benchmarks in the C# RunFullBenchmark order (cell of function handles).
            list = {
                @() obj.runMetricPropertiesBenchmark()
                @() obj.runMetricMatrixDiagonalBenchmark()
                @() obj.runMetricMatrixInverseBenchmark()
                @() obj.runMetricMatrixDeterminantBenchmark()
                @() obj.runInnerProductFormulaBenchmark()
                @() obj.runNormSquaredBenchmark()
                @() obj.runDistanceSquaredBenchmark()
                @() obj.runDistanceNormRelationBenchmark()
                @() obj.runNullVectorDetectionBenchmark()
                @() obj.runBasisVectorBenchmark()
                @() obj.runBasisColumnVectorsBenchmark()
                @() obj.runConcatenateBasesBenchmark()
                @() obj.runMetricWeightedVectorBenchmark()
                @() obj.runMetricWeightedColumnsBenchmark()
                @() obj.runMetricGramMatrixBenchmark()
                @() obj.runReciprocalFrameBenchmark()
                @() obj.runMetricOrthonormalityBenchmark()
                @() obj.runAlignBasesBenchmark()
                @() obj.runIsometryMapBenchmark()
                @() obj.runIsometryMapRejectionBenchmark()
                @() obj.runAntiIsometryMapBenchmark()
                @() obj.runAntiIsometryMapRobustnessBenchmark()
                @() obj.runSimilarityMapRatioBenchmark()
                @() obj.runSimilarityMapRatioRobustnessBenchmark()
                @() obj.runEstimateSimilarityScaleBenchmark()
                @() obj.runExpImageDecisionBenchmark()
                @() obj.runOptimalFrameRotationBenchmark()
                @() obj.runOptimalSubspaceRotationBenchmark()
                @() obj.runOptimalFrameRotationViaNewtonBenchmark()
                @() obj.runOptimalFrameMapsBenchmark()
                @() obj.runScalarAndPseudoscalarBenchmark()
                @() obj.runSubspaceAndVectorBenchmark()
                @() obj.runHyperplaneFromEuclideanNormalBenchmark()
                @() obj.runBivectorSubspaceFromMatrixBenchmark()
                @() obj.runSimilitudeFromBivectorMatrixBenchmark()
                @() obj.runSimilitudeFromIsometryMatrixBenchmark()
                @() obj.runIsometryFactorizationStressBenchmark()
                @() obj.runSimilitudeFromSimilarityMatrixBenchmark()
                @() obj.runSimilitudeFromBivectorBenchmark()
                @() obj.runPlaneExponentialBranchesBenchmark()
                @() obj.runIdentitySimilitudeBenchmark()
                @() obj.runBivectorFromRotorMatrixRoundtripBenchmark()
                @() obj.runBivectorFromRotorSimilitudeBenchmark()
                @() obj.runBivectorGeneratorConversionBenchmark()
                @() obj.runStandardEigenspacesBenchmark()
                @() obj.runInvariantEigenspacesBenchmark()
                @() obj.runGeneralizedEigenspacesBenchmark()
                @() obj.runMetricCoordinateTransformBenchmark()
                @() obj.runGaTextAndLatexBenchmark()
                @() obj.runValidityAndMatrixItemsBenchmark()
                @() obj.runMetricMatrixAccessorConsistencyBenchmark()
                @() obj.runInversePseudoscalarWeightBenchmark()
                @() obj.runSameMetricBenchmark()
                @() obj.runSimilarityMapDetectionBenchmark()
                @() obj.runZeroSubspacesBenchmark()
                @() obj.runBasisSubspacesBenchmark()
                @() obj.runSubspaceFromRowsColumnsEnumerableBenchmark()
                @() obj.runSubspaceFromDictionaryBenchmark()
                @() obj.runBivectorAndMultivectorBenchmark()
                @() obj.runRandomGeneratorsBenchmark()
                @() obj.runRandomGeneratorContractsBenchmark()
                @() obj.runStorageKindBenchmark()
                @() obj.runTolerancesValidityBenchmark()
                @() obj.runVectorFromDoubleArrayBenchmark()
                @() obj.runBasisSubspaceParamsBenchmark()
                @() obj.runSimilitudeWithNormalsBenchmark()
                @() obj.runDerivedPropertiesBenchmark()
                @() obj.runSameMetricDifferentMetricsBenchmark()
                @() obj.runInputValidationContractsBenchmark()
                @() obj.runKernelDeterminismBenchmark()
                @() obj.runStoragePathConsistencyBenchmark()
                @() obj.runRepresentationConsistencyBenchmark()
                }.';
        end

        % ------------------------------------------------------------------------- helpers
        function d = get.Diag(obj)
            d = double(obj.Space.MetricMatrixDiagonal);
            d = d(:);
        end

        function m = get.M(obj)
            m = double(obj.Space.MetricMatrix);
        end
    end

    % Instance methods: each calls its Static, Hidden body <name>On (see the class help).
    methods (Hidden)
        function v = rv(obj, n)
            %RV Random vector with entries in [-1, 1) (length N by default).
            if nargin < 2, n = []; end
            v = nuga.validations.CanonicalSpaceAccuracyEvaluator.rvOn(obj, n);
        end

        function m = rm(obj, rows, cols)
            %RM Random rows x cols matrix with entries in [-1, 1).
            m = nuga.validations.CanonicalSpaceAccuracyEvaluator.rmOn(obj, rows, cols);
        end

        function e = isometryError(obj, r)
            %ISOMETRYERROR ||R'MR - M||_F / max(1, ||R||_F^2).
            e = nuga.validations.CanonicalSpaceAccuracyEvaluator.isometryErrorOn(obj, r);
        end

        function h = metricReflection(obj, w)
            %METRICREFLECTION I - (2 / w'Mw) w (Mw)'.
            h = nuga.validations.CanonicalSpaceAccuracyEvaluator.metricReflectionOn(obj, w);
        end

        function w = randomNonNullNormal(obj, ratio)
            %RANDOMNONNULLNORMAL Random vector with |<w, w>_M| >= ratio * w'w (fallback: a non-radical axis).
            w = nuga.validations.CanonicalSpaceAccuracyEvaluator.randomNonNullNormalOn(obj, ratio);
        end

        function r = randomMetricIsometry(obj)
            %RANDOMMETRICISOMETRY Product of min(N, 3) random metric reflections.
            r = nuga.validations.CanonicalSpaceAccuracyEvaluator.randomMetricIsometryOn(obj);
        end

        function q = randomProperRotation(obj)
            %RANDOMPROPERROTATION Random orthogonal matrix with det > 0.
            q = nuga.validations.CanonicalSpaceAccuracyEvaluator.randomProperRotationOn(obj);
        end

        function m = defectiveMap(obj)
            %DEFECTIVEMAP Q*J*Q' with a 2 x 2 Jordan block at 0.5 and the eigenvalues 2, 3, ...
            m = nuga.validations.CanonicalSpaceAccuracyEvaluator.defectiveMapOn(obj);
        end

        function b = randomBivector(obj)
            %RANDOMBIVECTOR Space.randomBivector(Random.Generator).
            b = nuga.validations.CanonicalSpaceAccuracyEvaluator.randomBivectorOn(obj);
        end

        function eigen(obj, fn, errorFn, expectedDim, title, suffix)
            %EIGEN Shared body of the three eigenspace benchmarks (random maps and the defective map).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.eigenOn(obj, fn, errorFn, expectedDim, title, suffix);
        end
    end

    methods
        function runMetricPropertiesBenchmark(obj)
            %RUNMETRICPROPERTIESBENCHMARK Metric Properties Consistency.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runMetricPropertiesBenchmarkOn(obj);
        end

        function runMetricMatrixDiagonalBenchmark(obj)
            %RUNMETRICMATRIXDIAGONALBENCHMARK Metric Matrix Diagonal Structure.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runMetricMatrixDiagonalBenchmarkOn(obj);
        end

        function runMetricMatrixInverseBenchmark(obj)
            %RUNMETRICMATRIXINVERSEBENCHMARK Metric Matrix Inverse (inverse / Penrose conditions).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runMetricMatrixInverseBenchmarkOn(obj);
        end

        function runMetricMatrixDeterminantBenchmark(obj)
            %RUNMETRICMATRIXDETERMINANTBENCHMARK Metric Determinant Data.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runMetricMatrixDeterminantBenchmarkOn(obj);
        end

        function runInnerProductFormulaBenchmark(obj)
            %RUNINNERPRODUCTFORMULABENCHMARK Inner Product Formula.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runInnerProductFormulaBenchmarkOn(obj);
        end

        function runNormSquaredBenchmark(obj)
            %RUNNORMSQUAREDBENCHMARK Norm Squared Consistency.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runNormSquaredBenchmarkOn(obj);
        end

        function runDistanceSquaredBenchmark(obj)
            %RUNDISTANCESQUAREDBENCHMARK Distance Squared Formula.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runDistanceSquaredBenchmarkOn(obj);
        end

        function runDistanceNormRelationBenchmark(obj)
            %RUNDISTANCENORMRELATIONBENCHMARK Distance/Norm Relation.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runDistanceNormRelationBenchmarkOn(obj);
        end

        function runNullVectorDetectionBenchmark(obj)
            %RUNNULLVECTORDETECTIONBENCHMARK Null Vector Detection (wrong decisions per trial).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runNullVectorDetectionBenchmarkOn(obj);
        end

        function runBasisVectorBenchmark(obj)
            %RUNBASISVECTORBENCHMARK Basis Vector Structure.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runBasisVectorBenchmarkOn(obj);
        end

        function runBasisColumnVectorsBenchmark(obj)
            %RUNBASISCOLUMNVECTORSBENCHMARK Basis Column Vectors Structure.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runBasisColumnVectorsBenchmarkOn(obj);
        end

        function runConcatenateBasesBenchmark(obj)
            %RUNCONCATENATEBASESBENCHMARK Concatenate Bases.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runConcatenateBasesBenchmarkOn(obj);
        end

        function runMetricWeightedVectorBenchmark(obj)
            %RUNMETRICWEIGHTEDVECTORBENCHMARK Metric-Weighted Vector.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runMetricWeightedVectorBenchmarkOn(obj);
        end

        function runMetricWeightedColumnsBenchmark(obj)
            %RUNMETRICWEIGHTEDCOLUMNSBENCHMARK Metric-Weighted Columns.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runMetricWeightedColumnsBenchmarkOn(obj);
        end

        function runMetricGramMatrixBenchmark(obj)
            %RUNMETRICGRAMMATRIXBENCHMARK Metric Gram Matrix.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runMetricGramMatrixBenchmarkOn(obj);
        end

        function runReciprocalFrameBenchmark(obj)
            %RUNRECIPROCALFRAMEBENCHMARK Reciprocal Frame (non-degenerate metrics).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runReciprocalFrameBenchmarkOn(obj);
        end

        function runMetricOrthonormalityBenchmark(obj)
            %RUNMETRICORTHONORMALITYBENCHMARK Metric Orthonormality (reference Gram-Schmidt; both predicates).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runMetricOrthonormalityBenchmarkOn(obj);
        end

        function runAlignBasesBenchmark(obj)
            %RUNALIGNBASESBENCHMARK Align Bases (isometry + alignment + mapping error).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runAlignBasesBenchmarkOn(obj);
        end

        function runIsometryMapBenchmark(obj)
            %RUNISOMETRYMAPBENCHMARK IsIsometryMap accepts exp / reflections / permutations, rejects (1+1e-3)R.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runIsometryMapBenchmarkOn(obj);
        end

        function runIsometryMapRejectionBenchmark(obj)
            %RUNISOMETRYMAPREJECTIONBENCHMARK IsIsometryMap on random matrix (false-positive).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runIsometryMapRejectionBenchmarkOn(obj);
        end

        function runAntiIsometryMapBenchmark(obj)
            %RUNANTIISOMETRYMAPBENCHMARK Anti-Isometry (rejects +-I, accepts the +- axis swap for p = q).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runAntiIsometryMapBenchmarkOn(obj);
        end

        function runAntiIsometryMapRobustnessBenchmark(obj)
            %RUNANTIISOMETRYMAPROBUSTNESSBENCHMARK Anti-Isometry Robustness (exception rate).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runAntiIsometryMapRobustnessBenchmarkOn(obj);
        end

        function runSimilarityMapRatioBenchmark(obj)
            %RUNSIMILARITYMAPRATIOBENCHMARK Similarity Map Ratio (relative residual + sigma error).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runSimilarityMapRatioBenchmarkOn(obj);
        end

        function runSimilarityMapRatioRobustnessBenchmark(obj)
            %RUNSIMILARITYMAPRATIOROBUSTNESSBENCHMARK Similarity Map Ratio (NaN rate).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runSimilarityMapRatioRobustnessBenchmarkOn(obj);
        end

        function runEstimateSimilarityScaleBenchmark(obj)
            %RUNESTIMATESIMILARITYSCALEBENCHMARK Estimate Similarity Scale.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runEstimateSimilarityScaleBenchmarkOn(obj);
        end

        function runExpImageDecisionBenchmark(obj)
            %RUNEXPIMAGEDECISIONBENCHMARK IsBivectorExp decisions.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runExpImageDecisionBenchmarkOn(obj);
        end

        function runOptimalFrameRotationBenchmark(obj)
            %RUNOPTIMALFRAMEROTATIONBENCHMARK Optimal Frame Rotation (positive-definite metrics).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runOptimalFrameRotationBenchmarkOn(obj);
        end

        function runOptimalSubspaceRotationBenchmark(obj)
            %RUNOPTIMALSUBSPACEROTATIONBENCHMARK Optimal Subspace Rotation (positive-definite metrics).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runOptimalSubspaceRotationBenchmarkOn(obj);
        end

        function runOptimalFrameRotationViaNewtonBenchmark(obj)
            %RUNOPTIMALFRAMEROTATIONVIANEWTONBENCHMARK Optimal Frame Rotation via Newton (pseudo-Euclidean metrics).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runOptimalFrameRotationViaNewtonBenchmarkOn(obj);
        end

        function runOptimalFrameMapsBenchmark(obj)
            %RUNOPTIMALFRAMEMAPSBENCHMARK Optimal Frame Rotation/Isometry (+ViaNewton) reconstruction.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runOptimalFrameMapsBenchmarkOn(obj);
        end

        function runScalarAndPseudoscalarBenchmark(obj)
            %RUNSCALARANDPSEUDOSCALARBENCHMARK Scalar & Pseudoscalar Construction.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runScalarAndPseudoscalarBenchmarkOn(obj);
        end

        function runSubspaceAndVectorBenchmark(obj)
            %RUNSUBSPACEANDVECTORBENCHMARK Subspace & Vector Construction.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runSubspaceAndVectorBenchmarkOn(obj);
        end

        function runHyperplaneFromEuclideanNormalBenchmark(obj)
            %RUNHYPERPLANEFROMEUCLIDEANNORMALBENCHMARK Hyperplane From Euclidean Normal.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runHyperplaneFromEuclideanNormalBenchmarkOn(obj);
        end

        function runBivectorSubspaceFromMatrixBenchmark(obj)
            %RUNBIVECTORSUBSPACEFROMMATRIXBENCHMARK Bivector Subspace From Matrix.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runBivectorSubspaceFromMatrixBenchmarkOn(obj);
        end

        function runSimilitudeFromBivectorMatrixBenchmark(obj)
            %RUNSIMILITUDEFROMBIVECTORMATRIXBENCHMARK Similitude From Bivector Isometry Generator Matrix.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runSimilitudeFromBivectorMatrixBenchmarkOn(obj);
        end

        function runSimilitudeFromIsometryMatrixBenchmark(obj)
            %RUNSIMILITUDEFROMISOMETRYMATRIXBENCHMARK Similitude From Isometry Matrix Roundtrip.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runSimilitudeFromIsometryMatrixBenchmarkOn(obj);
        end

        function runIsometryFactorizationStressBenchmark(obj)
            %RUNISOMETRYFACTORIZATIONSTRESSBENCHMARK Isometry Factorization Stress (+ contract for degenerate metrics).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runIsometryFactorizationStressBenchmarkOn(obj);
        end

        function runSimilitudeFromSimilarityMatrixBenchmark(obj)
            %RUNSIMILITUDEFROMSIMILARITYMATRIXBENCHMARK Similitude From Similarity Matrix.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runSimilitudeFromSimilarityMatrixBenchmarkOn(obj);
        end

        function runSimilitudeFromBivectorBenchmark(obj)
            %RUNSIMILITUDEFROMBIVECTORBENCHMARK Similitude From Bivector Subspace.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runSimilitudeFromBivectorBenchmarkOn(obj);
        end

        function runPlaneExponentialBranchesBenchmark(obj)
            %RUNPLANEEXPONENTIALBRANCHESBENCHMARK Similitude From Bivector, every PlaneExponential branch.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runPlaneExponentialBranchesBenchmarkOn(obj);
        end

        function runIdentitySimilitudeBenchmark(obj)
            %RUNIDENTITYSIMILITUDEBENCHMARK Identity Similitude.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runIdentitySimilitudeBenchmarkOn(obj);
        end

        function runBivectorFromRotorMatrixRoundtripBenchmark(obj)
            %RUNBIVECTORFROMROTORMATRIXROUNDTRIPBENCHMARK Bivector From Rotor Matrix Roundtrip.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runBivectorFromRotorMatrixRoundtripBenchmarkOn(obj);
        end

        function runBivectorFromRotorSimilitudeBenchmark(obj)
            %RUNBIVECTORFROMROTORSIMILITUDEBENCHMARK Similitude From Bivector Coefficients Matrix and its log.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runBivectorFromRotorSimilitudeBenchmarkOn(obj);
        end

        function runBivectorGeneratorConversionBenchmark(obj)
            %RUNBIVECTORGENERATORCONVERSIONBENCHMARK Bivector <-> Generator Conversion.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runBivectorGeneratorConversionBenchmarkOn(obj);
        end

        function runSimilitudeWithNormalsBenchmark(obj)
            %RUNSIMILITUDEWITHNORMALSBENCHMARK Similitude With Normals.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runSimilitudeWithNormalsBenchmarkOn(obj);
        end

        function runStandardEigenspacesBenchmark(obj)
            %RUNSTANDARDEIGENSPACESBENCHMARK Standard Eigenspaces (random and defective maps).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runStandardEigenspacesBenchmarkOn(obj);
        end

        function runInvariantEigenspacesBenchmark(obj)
            %RUNINVARIANTEIGENSPACESBENCHMARK Invariant Eigenspaces (random and defective maps).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runInvariantEigenspacesBenchmarkOn(obj);
        end

        function runGeneralizedEigenspacesBenchmark(obj)
            %RUNGENERALIZEDEIGENSPACESBENCHMARK Generalized Eigenspaces (random and defective maps).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runGeneralizedEigenspacesBenchmarkOn(obj);
        end

        function runMetricCoordinateTransformBenchmark(obj)
            %RUNMETRICCOORDINATETRANSFORMBENCHMARK Metric Coordinate Transform (L'L = M; [] if not positive definite).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runMetricCoordinateTransformBenchmarkOn(obj);
        end

        function runGaTextAndLatexBenchmark(obj)
            %RUNGATEXTANDLATEXBENCHMARK ToGaText / ToGaLaTeX.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runGaTextAndLatexBenchmarkOn(obj);
        end

        function runValidityAndMatrixItemsBenchmark(obj)
            %RUNVALIDITYANDMATRIXITEMSBENCHMARK Validity & Metric Matrix Items.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runValidityAndMatrixItemsBenchmarkOn(obj);
        end

        function runMetricMatrixAccessorConsistencyBenchmark(obj)
            %RUNMETRICMATRIXACCESSORCONSISTENCYBENCHMARK Metric Matrix Accessor Consistency.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runMetricMatrixAccessorConsistencyBenchmarkOn(obj);
        end

        function runInversePseudoscalarWeightBenchmark(obj)
            %RUNINVERSEPSEUDOSCALARWEIGHTBENCHMARK Inverse Pseudoscalar Weight (vs +-1/prod(eta)).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runInversePseudoscalarWeightBenchmarkOn(obj);
        end

        function runSameMetricBenchmark(obj)
            %RUNSAMEMETRICBENCHMARK Same-Metric Reflexivity.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runSameMetricBenchmarkOn(obj);
        end

        function runSimilarityMapDetectionBenchmark(obj)
            %RUNSIMILARITYMAPDETECTIONBENCHMARK Similarity Map Detection.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runSimilarityMapDetectionBenchmarkOn(obj);
        end

        function runZeroSubspacesBenchmark(obj)
            %RUNZEROSUBSPACESBENCHMARK ScalarZero / VectorZero.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runZeroSubspacesBenchmarkOn(obj);
        end

        function runBasisSubspacesBenchmark(obj)
            %RUNBASISSUBSPACESBENCHMARK Basis Subspaces Structure.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runBasisSubspacesBenchmarkOn(obj);
        end

        function runSubspaceFromRowsColumnsEnumerableBenchmark(obj)
            %RUNSUBSPACEFROMROWSCOLUMNSENUMERABLEBENCHMARK Subspace From Rows/Columns/Enumerable.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runSubspaceFromRowsColumnsEnumerableBenchmarkOn(obj);
        end

        function runSubspaceFromDictionaryBenchmark(obj)
            %RUNSUBSPACEFROMDICTIONARYBENCHMARK Subspace From Empty Dictionary and From Blade Terms.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runSubspaceFromDictionaryBenchmarkOn(obj);
        end

        function runBivectorAndMultivectorBenchmark(obj)
            %RUNBIVECTORANDMULTIVECTORBENCHMARK Bivector & Multivector Construction.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runBivectorAndMultivectorBenchmarkOn(obj);
        end

        function runRandomGeneratorsBenchmark(obj)
            %RUNRANDOMGENERATORSBENCHMARK Random Generators.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runRandomGeneratorsBenchmarkOn(obj);
        end

        function runRandomGeneratorContractsBenchmark(obj)
            %RUNRANDOMGENERATORCONTRACTSBENCHMARK Random Generator Contracts.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runRandomGeneratorContractsBenchmarkOn(obj);
        end

        function runStorageKindBenchmark(obj)
            %RUNSTORAGEKINDBENCHMARK Storage Kind Is Diagonal.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runStorageKindBenchmarkOn(obj);
        end

        function runTolerancesValidityBenchmark(obj)
            %RUNTOLERANCESVALIDITYBENCHMARK Tolerances Validity.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runTolerancesValidityBenchmarkOn(obj);
        end

        function runVectorFromDoubleArrayBenchmark(obj)
            %RUNVECTORFROMDOUBLEARRAYBENCHMARK Vector From Double Array.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runVectorFromDoubleArrayBenchmarkOn(obj);
        end

        function runBasisSubspaceParamsBenchmark(obj)
            %RUNBASISSUBSPACEPARAMSBENCHMARK Basis Subspace From Indices.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runBasisSubspaceParamsBenchmarkOn(obj);
        end

        function runDerivedPropertiesBenchmark(obj)
            %RUNDERIVEDPROPERTIESBENCHMARK Derived Boolean Properties.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runDerivedPropertiesBenchmarkOn(obj);
        end

        function runSameMetricDifferentMetricsBenchmark(obj)
            %RUNSAMEMETRICDIFFERENTMETRICSBENCHMARK Different Metrics Rejected.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runSameMetricDifferentMetricsBenchmarkOn(obj);
        end

        function runInputValidationContractsBenchmark(obj)
            %RUNINPUTVALIDATIONCONTRACTSBENCHMARK Input Validation Contracts (unmet expectations).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runInputValidationContractsBenchmarkOn(obj);
        end

        function runKernelDeterminismBenchmark(obj)
            %RUNKERNELDETERMINISMBENCHMARK Kernel Determinism (bit mismatches vs documented lane order).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runKernelDeterminismBenchmarkOn(obj);
        end

        function runStoragePathConsistencyBenchmark(obj)
            %RUNSTORAGEPATHCONSISTENCYBENCHMARK Storage Paths: dense vs sparse.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runStoragePathConsistencyBenchmarkOn(obj);
        end

        function runRepresentationConsistencyBenchmark(obj)
            %RUNREPRESENTATIONCONSISTENCYBENCHMARK Representation Consistency vs Sylvester.Diagonal(eta).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runRepresentationConsistencyBenchmarkOn(obj);
        end
    end

    % =========================================================================== module functions
    methods (Static)
        function x = bitMismatches(a, b)
            %BITMISMATCHES Number of differing entries (NaN counts), or 1 + max(numel) when the shapes differ.
            a = double(a);
            b = double(b);
            if ~isequal(size(a), size(b))
                x = 1.0 + max(numel(a), numel(b));
                return;
            end
            x = double(sum(a(:) ~= b(:)));
        end

        function results = runFullBenchmarks(dimensionsList, trials, seed, verbose, minDimensions, maxDimensions)
            %RUNFULLBENCHMARKS Every canonical test space of every dimension; returns the results (cell).
            %   runFullBenchmarks(dimensionsList = [] (minDimensions:maxDimensions), trials = 1000,
            %   seed = 42, verbose = true, minDimensions = 2, maxDimensions = 11)
            if nargin < 2 || isempty(trials), trials = 1000; end
            if nargin < 3 || isempty(seed), seed = 42; end
            if nargin < 4 || isempty(verbose), verbose = true; end
            if nargin < 5 || isempty(minDimensions), minDimensions = 2; end
            if nargin < 6 || isempty(maxDimensions), maxDimensions = 11; end
            if nargin < 1 || isempty(dimensionsList)
                dims = minDimensions:maxDimensions;
            else
                dims = double(dimensionsList(:).');
            end
            results = {};
            for n = dims
                [names, spaces] = nuga.validations.CanonicalSpaceAccuracyEvaluator.spaceList(n, seed);
                for t = 1:numel(spaces)
                    ev = nuga.validations.CanonicalSpaceAccuracyEvaluator(spaces{t}, names{t}, trials, seed, verbose);
                    results = [results, ev.runFullBenchmark()]; %#ok<AGROW>
                end
            end
        end
    end

    methods (Static, Hidden)
        function [names, spaces] = spaceList(n, seed)
            %SPACELIST Names and spaces of CanonicalEvaluatorBase.getSpaces(n, n, seed) as two cells.
            [names, spaces] = nuga.validations.CanonicalSpaceAccuracyEvaluator.unpackSpaces( ...
                nuga.validations.CanonicalEvaluatorBase.getSpaces(n, n, seed));
        end

        function [names, spaces] = unpackSpaces(configs)
            %UNPACKSPACES (name, space) pairs (struct array Name/Space or cell of pairs) as two cells.
            if isstruct(configs)
                names = {configs.Name};
                spaces = {configs.Space};
            else
                names = cell(1, numel(configs));
                spaces = cell(1, numel(configs));
                for t = 1:numel(configs)
                    names{t} = configs{t}{1};
                    spaces{t} = configs{t}{2};
                end
            end
        end

        % ------------------------------------------------------------------------- helpers
        function v = rvOn(ev, n)
            %RVON Body of rv.
            if nargin < 2 || isempty(n)
                n = ev.N;
            end
            v = ev.Random.realVector(n);
        end

        function m = rmOn(ev, rows, cols)
            %RMON Body of rm.
            m = ev.Random.realMatrix(rows, cols);
        end

        function e = isometryErrorOn(ev, r)
            %ISOMETRYERRORON Body of isometryError.
            m = ev.M;
            e = fro(r.' * m * r - m) / max(1.0, fro(r) ^ 2);
        end

        function h = metricReflectionOn(ev, w)
            %METRICREFLECTIONON Body of metricReflection.
            w = w(:);
            mw = ev.M * w;
            q = w.' * mw;
            h = eye(ev.N) - (2.0 / q) * (w * mw.');
        end

        function w = randomNonNullNormalOn(ev, ratio)
            %RANDOMNONNULLNORMALON Body of randomNonNullNormal.
            for t = 1:1000 %#ok<FORPF>
                w = ev.rv();
                e = w.' * w;
                if e > 0.0 && abs(ev.Space.normSquared(w)) >= ratio * e
                    return;
                end
            end
            for i = 1:ev.N
                if ev.Space.metricMatrixDiagonalItem(i) ~= 0.0
                    w = double(ev.Space.basisVector(i));
                    return;
                end
            end
            error('nuga:RuntimeError', 'The metric has no non-null direction.');
        end

        function result = randomMetricIsometryOn(ev)
            %RANDOMMETRICISOMETRYON Body of randomMetricIsometry.
            result = eye(ev.N);
            for t = 1:min(ev.N, 3)
                result = result * ev.metricReflection(ev.randomNonNullNormal(0.5));
            end
        end

        function q = randomProperRotationOn(ev)
            %RANDOMPROPERROTATIONON Body of randomProperRotation.
            q = ev.Random.orthogonalMatrix(ev.N);
            if det(q) < 0.0
                q(:, 1) = -q(:, 1);
            end
        end

        function m = defectiveMapOn(ev)
            %DEFECTIVEMAPON Body of defectiveMap.
            n = ev.N;
            j = zeros(n, n);
            j(1, 1) = 0.5;
            if n >= 2
                j(2, 2) = 0.5;
                j(1, 2) = 1.0;
            end
            for i = 3:n
                j(i, i) = i - 1;    % Python j[i, i] = i for the 0-based i = 2, 3, ...
            end
            q = ev.Random.orthogonalMatrix(n);
            m = q * j * q.';
        end

        function b = randomBivectorOn(ev)
            %RANDOMBIVECTORON Body of randomBivector.
            b = ev.Space.randomBivector(ev.Random.Generator);
        end

        function eigenOn(ev, fn, errorFn, expectedDim, title, suffix)
            %EIGENON Body of eigen.
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            d = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                try
                    a = ev.rm(ev.N, ev.N);
                    s.add(errorFn(a, fn(a)));
                catch
                    s.add(10.0);
                end
                try
                    dm = ev.defectiveMap();
                    res = fn(dm);
                    err = errorFn(dm, res);
                    err = err + double(chk.eigenspaceDimensionAt(res, 0.5) ~= expectedDim);
                    d.add(err);
                catch
                    d.add(10.0);
                end
            end
            ev.printResults(sprintf('%s (random maps: %s)', title, suffix), s);
            ev.printResults(sprintf('%s (defective map: %s)', title, suffix), d);
        end

        % ======================================================================= metric data
        function runMetricPropertiesBenchmarkOn(ev)
            %RUNMETRICPROPERTIESBENCHMARKON Body of runMetricPropertiesBenchmark.
            sp = ev.Space;
            dg = ev.Diag;
            tol = sp.Tolerances;
            n = ev.N;
            s = nuga.validations.DataStatistics();
            err = double(~sp.IsDiagonal);
            err = err + double(sp.IsEuclidean ~= all(abs(dg - 1.0) < tol.Equivalence));
            if n >= 2
                headOne = all(abs(dg(1:n - 1) - 1.0) < tol.Equivalence);
                minkowski = headOne && abs(dg(n) + 1.0) < tol.Equivalence;
                galilean = headOne && abs(dg(n)) < tol.Equivalence;
                err = err + double(sp.IsMinkowski ~= minkowski);
                err = err + double(sp.IsGalilean ~= galilean);
            end
            allPos = all(dg > tol.Zero);
            allNeg = all(dg < -tol.Zero);
            rnk = sum(abs(dg) > tol.Zero);
            err = err + double(sp.IsPositiveDefinite ~= allPos);
            err = err + double(sp.IsNegativeDefinite ~= allNeg);
            err = err + double(sp.IsDefinite ~= (allPos || allNeg));
            err = err + double(sp.IsPseudoEuclidean ~= (rnk == n));
            err = err + double(sp.MetricRank ~= rnk);
            err = err + abs(sp.MetricEntryScale - double(rnk > 0));
            dt = sp.MetricMatrixDeterminant;
            err = err + double(sp.IsDegenerate ~= (abs(dt(3)) < tol.Rank));
            err = err + double(sp.IsNonEuclidean ~= ~sp.IsEuclidean);
            err = err + double(sp.IsNonEuclideanDiagonal ~= (sp.IsDiagonal && ~sp.IsEuclidean));
            err = err + double(~isequal(sp.IsNonDiagonal, false));   % Python "is False"
            s.add(err);
            ev.printResults('Metric Properties Consistency', s);
        end

        function runMetricMatrixDiagonalBenchmarkOn(ev)
            %RUNMETRICMATRIXDIAGONALBENCHMARKON Body of runMetricMatrixDiagonalBenchmark.
            s = nuga.validations.DataStatistics();
            m = ev.M;
            dg = ev.Diag;
            n = ev.N;
            err = double(~isequal(size(m), [n, n]));
            for i = 1:n
                for j = 1:n
                    if i == j
                        err = err + abs(m(i, j) - dg(i));
                    else
                        err = err + abs(m(i, j) - 0.0);
                    end
                end
            end
            s.add(err);
            ev.printResults('Metric Matrix Diagonal Structure', s);
        end

        function runMetricMatrixInverseBenchmarkOn(ev)
            %RUNMETRICMATRIXINVERSEBENCHMARKON Body of runMetricMatrixInverseBenchmark.
            s = nuga.validations.DataStatistics();
            m = ev.M;
            p = double(ev.Space.MetricMatrixInverse);
            if ~ev.Space.IsDegenerate
                err = fro(m * p - eye(ev.N));
            else
                mp = m * p;
                pm = p * m;
                err = fro(mp * m - m) + fro(pm * p - p) + fro(mp - mp.') + fro(pm - pm.');
            end
            s.add(err);
            ev.printResults('Metric Matrix Inverse (inverse / Penrose conditions)', s);
        end

        function runMetricMatrixDeterminantBenchmarkOn(ev)
            %RUNMETRICMATRIXDETERMINANTBENCHMARKON Body of runMetricMatrixDeterminantBenchmark.
            s = nuga.validations.DataStatistics();
            dt = ev.Space.MetricMatrixDeterminant;
            logAbs = dt(2);
            value = dt(3);
            if value ~= 0.0
                valueInverse = 1.0 / value;
            else
                valueInverse = Inf;
            end
            expected = det(ev.M);
            err = abs(value - expected);
            if abs(expected) > ev.Space.Tolerances.Zero
                err = err + abs(valueInverse - 1.0 / expected);
                err = err + abs(logAbs - log(abs(expected)));
            elseif ~isinf(valueInverse)
                err = err + 1.0;
            end
            s.add(err);
            ev.printResults('Metric Determinant Data', s);
        end

        function runInnerProductFormulaBenchmarkOn(ev)
            %RUNINNERPRODUCTFORMULABENCHMARKON Body of runInnerProductFormulaBenchmark.
            s = nuga.validations.DataStatistics();
            dg = ev.Diag;
            for t = 1:ev.Trials
                u = ev.rv();
                v = ev.rv();
                expected = 0.0;
                for i = 1:ev.N
                    expected = expected + u(i) * v(i) * dg(i);
                end
                s.add(abs(ev.Space.innerProduct(u, v) - expected));
            end
            ev.printResults('Inner Product Formula', s);
        end

        function runNormSquaredBenchmarkOn(ev)
            %RUNNORMSQUAREDBENCHMARKON Body of runNormSquaredBenchmark.
            s = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                v = ev.rv();
                s.add(abs(ev.Space.normSquared(v) - ev.Space.innerProduct(v, v)));
            end
            ev.printResults('Norm Squared Consistency', s);
        end

        function runDistanceSquaredBenchmarkOn(ev)
            %RUNDISTANCESQUAREDBENCHMARKON Body of runDistanceSquaredBenchmark.
            s = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                u = ev.rv();
                v = ev.rv();
                d = u - v;
                s.add(abs(ev.Space.distanceSquared(u, v) - ev.Space.innerProduct(d, d)));
            end
            ev.printResults('Distance Squared Formula', s);
        end

        function runDistanceNormRelationBenchmarkOn(ev)
            %RUNDISTANCENORMRELATIONBENCHMARKON Body of runDistanceNormRelationBenchmark.
            s = nuga.validations.DataStatistics();
            sp = ev.Space;
            for t = 1:ev.Trials
                u = ev.rv();
                v = ev.rv();
                dErr = abs(sp.distance(u, v) - sqrt(abs(sp.distanceSquared(u, v))));
                nErr = abs(sp.norm(u) - sqrt(abs(sp.normSquared(u))));
                s.add(dErr + nErr);
            end
            ev.printResults('Distance/Norm Relation', s);
        end

        function runNullVectorDetectionBenchmarkOn(ev)
            %RUNNULLVECTORDETECTIONBENCHMARKON Body of runNullVectorDetectionBenchmark.
            s = nuga.validations.DataStatistics();
            sp = ev.Space;
            dg = ev.Diag;
            n = ev.N;
            zeroTol = sp.Tolerances.Zero;
            equivalence = sp.Tolerances.Equivalence;
            positive = firstIndex(dg > 0.0);        % 0 = none (Python -1)
            negative = firstIndex(dg < 0.0);
            nonRadical = firstIndex(dg ~= 0.0);
            radicals = reshape(find(dg == 0.0), 1, []);
            for t = 1:ev.Trials
                m = double(~sp.isNullVector(zeros(n, 1)));
                v = ev.rv();
                m = m + double(~sp.isNullVector(v / norm(v) * (0.5 * zeroTol)));
                if nonRadical > 0
                    tiny = zeros(n, 1);
                    tiny(nonRadical) = 2.0 * zeroTol;
                    m = m + double(sp.isNullVector(tiny));
                end
                for r = radicals
                    m = m + double(~sp.isNullVector(sp.basisVector(r)));
                end
                if positive > 0 && negative > 0
                    light = zeros(n, 1);
                    light(positive) = 1.0;
                    light(negative) = 1.0;
                    m = m + double(~sp.isNullVector(light));
                    off = zeros(n, 1);
                    off(positive) = 1.0;
                    off(negative) = 1.01;
                    m = m + double(sp.isNullVector(off));
                end
                e = v.' * v;
                expected = e <= zeroTol * zeroTol || abs(sp.normSquared(v)) <= equivalence * sp.MetricEntryScale * e;
                m = m + double(sp.isNullVector(v) ~= expected);
                s.add(m);
            end
            ev.printResults('Null Vector Detection (wrong decisions per trial)', s);
        end

        % ============================================================================= bases
        function runBasisVectorBenchmarkOn(ev)
            %RUNBASISVECTORBENCHMARKON Body of runBasisVectorBenchmark.
            s = nuga.validations.DataStatistics();
            err = 0.0;
            for i = 1:ev.N
                e = double(ev.Space.basisVector(i));
                err = err + double(size(e, 1) ~= ev.N);
                for j = 1:ev.N
                    err = err + abs(e(j) - double(j == i));
                end
            end
            s.add(err);
            ev.printResults('Basis Vector Structure', s);
        end

        function runBasisColumnVectorsBenchmarkOn(ev)
            %RUNBASISCOLUMNVECTORSBENCHMARKON Body of runBasisColumnVectorsBenchmark.
            s = nuga.validations.DataStatistics();
            indices = 1:min(ev.N, 3);
            mat = double(ev.Space.basisColumnVectors(indices));
            err = double(size(mat, 1) ~= ev.N) + double(size(mat, 2) ~= numel(indices));
            for c = 1:numel(indices)
                idx = indices(c);
                for r = 1:ev.N
                    err = err + abs(mat(r, c) - double(r == idx));
                end
            end
            s.add(err);
            ev.printResults('Basis Column Vectors Structure', s);
        end

        function runConcatenateBasesBenchmarkOn(ev)
            %RUNCONCATENATEBASESBENCHMARKON Body of runConcatenateBasesBenchmark.
            s = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                kMax = min(ev.N, 4);
                subs = cell(1, kMax);
                for k = 1:kMax
                    subs{k} = ev.Space.subspace(ev.Random.orthogonalMatrix(ev.N, k), 1.0, true);
                end
                combined = ev.Space.concatenateBases(subs{:});
                err = 0.0;
                offset = 0;
                for c = 1:numel(subs)
                    sub = subs{c};
                    k = sub.SubspaceDimensions;
                    err = err + sum(abs(combined(:, offset + 1:offset + k) - sub.BasisMatrix), 'all');
                    offset = offset + k;
                end
                s.add(err);
            end
            ev.printResults('Concatenate Bases', s);
        end

        function runMetricWeightedVectorBenchmarkOn(ev)
            %RUNMETRICWEIGHTEDVECTORBENCHMARKON Body of runMetricWeightedVectorBenchmark.
            s = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                v = ev.rv();
                w = ev.Space.getMetricWeightedVector(v);
                s.add(norm(w(:) - ev.M * v));
            end
            ev.printResults('Metric-Weighted Vector', s);
        end

        function runMetricWeightedColumnsBenchmarkOn(ev)
            %RUNMETRICWEIGHTEDCOLUMNSBENCHMARKON Body of runMetricWeightedColumnsBenchmark.
            s = nuga.validations.DataStatistics();
            cols = min(ev.N, 5);
            for t = 1:ev.Trials
                b = ev.rm(ev.N, cols);
                s.add(fro(ev.Space.getMetricWeightedColumnVectors(b) - ev.M * b));
            end
            ev.printResults('Metric-Weighted Columns', s);
        end

        function runMetricGramMatrixBenchmarkOn(ev)
            %RUNMETRICGRAMMATRIXBENCHMARKON Body of runMetricGramMatrixBenchmark.
            s = nuga.validations.DataStatistics();
            cols = min(ev.N, 4);
            for t = 1:ev.Trials
                b = ev.rm(ev.N, cols);
                s.add(fro(ev.Space.getMetricGramMatrix(b) - b.' * ev.M * b));
            end
            ev.printResults('Metric Gram Matrix', s);
        end

        function runReciprocalFrameBenchmarkOn(ev)
            %RUNRECIPROCALFRAMEBENCHMARKON Body of runReciprocalFrameBenchmark.
            if ev.Space.IsDegenerate
                return;
            end
            s = nuga.validations.DataStatistics();
            cols = min(ev.N, 4);
            for t = 1:ev.Trials
                a = ev.rm(ev.N, cols);
                rec = ev.Space.getReciprocalFrame(a);
                s.add(fro(a.' * ev.M * rec - eye(cols)));
            end
            ev.printResults('Reciprocal Frame', s);
        end

        function runMetricOrthonormalityBenchmarkOn(ev)
            %RUNMETRICORTHONORMALITYBENCHMARKON Body of runMetricOrthonormalityBenchmark.
            ref = ev.Reference;
            if ref.Rank == 0
                return;
            end
            s = nuga.validations.DataStatistics();
            k = min(ref.Rank, 3);
            metric = ref.Metric;
            for t = 1:ev.Trials
                ortho = ev.rm(ev.N, k);
                signs = zeros(k, 1);
                nullPivot = false;
                for j = 1:k
                    for pass = 1:2 %#ok<FORPF>
                        for i = 1:j - 1
                            if signs(i) == 0.0
                                continue;
                            end
                            ci = ortho(:, i);
                            projection = (ortho(:, j).' * (metric * ci)) / signs(i);
                            ortho(:, j) = ortho(:, j) - projection * ci;
                        end
                    end
                    cj = ortho(:, j);
                    ns = cj.' * (metric * cj);
                    if abs(ns) <= 1e-8 * (cj.' * cj)
                        nullPivot = true;
                        continue;
                    end
                    signs(j) = sign(ns);
                    ortho(:, j) = ortho(:, j) * (1.0 / sqrt(abs(ns)));
                end
                gram = ev.Space.getMetricGramMatrix(ortho);
                err = fro(gram - diag(signs)) / max(1.0, fro(ortho) ^ 2);
                if ~nullPivot
                    err = err + double(~ev.Space.isMetricPseudoOrthonormal(ortho));
                    err = err + double(ev.Space.isMetricOrthonormal(ortho) ~= all(signs > 0.0));
                    perturbed = ortho;
                    perturbed(:, 1) = perturbed(:, 1) * 1.01;
                    err = err + double(ev.Space.isMetricPseudoOrthonormal(perturbed));
                    err = err + double(ev.Space.isMetricOrthonormal(perturbed));
                end
                s.add(err);
            end
            ev.printResults('Metric Orthonormality (reference Gram–Schmidt; Gram + both predicates, accept and reject)', s);
        end

        function runAlignBasesBenchmarkOn(ev)
            %RUNALIGNBASESBENCHMARKON Body of runAlignBasesBenchmark.
            if ~ev.Space.IsPseudoEuclidean
                return;
            end
            s = nuga.validations.DataStatistics();
            n = ev.N;
            k = min(n, 3);
            for t = 1:ev.Trials
                try
                    big = ev.randomBivector() * 1.5;
                    e = big.expAsMatrix();
                    source = e(:, 1:k);
                    small = ev.randomBivector() * 0.1;
                    target = small.expAsMatrix() * source;
                    [aligned, mp] = ev.Space.alignBases(source, target);
                    aligned = double(aligned);
                    mp = double(mp);
                    err = 0.0;
                    err = err + double(size(aligned, 1) ~= n);
                    err = err + double(size(aligned, 2) ~= k);
                    err = err + double(size(mp, 1) ~= n);
                    % Deviation (see PORTING_NOTES): the Euclidean branch returns the n x n map S itself
                    % (aligned = S*source), so it is scored directly rather than read as reflection normals.
                    tm = mp;
                    if size(tm, 2) ~= n
                        err = err + 1.0;
                    else
                        tn = fro(target);
                        err = err + ev.isometryError(tm);
                        err = err + fro(aligned - target) / tn;
                        err = err + fro(tm * source - aligned) / tn;
                    end
                    s.add(err);
                catch
                    s.add(10.0);
                end
            end
            ev.printResults('Align Bases (isometry + alignment + mapping error)', s);
        end

        % ======================================================================== isometries
        function runIsometryMapBenchmarkOn(ev)
            %RUNISOMETRYMAPBENCHMARKON Body of runIsometryMapBenchmark.
            ref = ev.Reference;
            if ref.Rank == 0
                return;
            end
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                [~, l] = chk.randomGenerator(ref, ev.Random, 0.5);
                rotor = chk.referenceExp(l);
                reflections = chk.randomReflectionProduct(ref, ev.Random, 1 + ev.Random.next(min(3, ref.Rank)), 0.25);
                permutation = chk.signedPermutationIsometry(ref, ev.Random);
                err = double(~ev.Space.isIsometryMap(rotor));
                err = err + double(~ev.Space.isIsometryMap(reflections));
                err = err + double(~ev.Space.isIsometryMap(permutation));
                err = err + double(ev.Space.isIsometryMap((1.0 + 1e-3) * rotor));
                s.add(err);
            end
            ev.printResults('IsIsometryMap (accepts exp / reflections / permutations, rejects (1+1e-3)·R)', s);
        end

        function runIsometryMapRejectionBenchmarkOn(ev)
            %RUNISOMETRYMAPREJECTIONBENCHMARKON Body of runIsometryMapRejectionBenchmark.
            if ev.Reference.Rank == 0
                return;
            end
            s = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                s.add(double(ev.Space.isIsometryMap(ev.rm(ev.N, ev.N))));
            end
            ev.printResults('IsIsometryMap on random matrix (false-positive)', s);
        end

        function runAntiIsometryMapBenchmarkOn(ev)
            %RUNANTIISOMETRYMAPBENCHMARKON Body of runAntiIsometryMapBenchmark.
            ref = ev.Reference;
            if ref.Rank == 0
                return;
            end
            s = nuga.validations.DataStatistics();
            identity = eye(ev.N);
            err = double(ev.Space.isAntiIsometryMap(-1.0 * identity));
            err = err + double(ev.Space.isAntiIsometryMap(identity));
            if ref.PositiveCount == ref.NegativeCount
                swap = zeros(ev.N, ev.N);
                for t = 1:min(numel(ref.PositiveAxes), numel(ref.NegativeAxes))   % Python zip
                    a = ref.PositiveAxes(t);
                    b = ref.NegativeAxes(t);
                    swap(a, b) = 1.0;
                    swap(b, a) = 1.0;
                end
                for z = ref.RadicalAxes
                    swap(z, z) = 1.0;
                end
                err = err + double(~ev.Space.isAntiIsometryMap(swap));
                err = err + double(ev.Space.isIsometryMap(swap));
            end
            s.add(err);
            ev.printResults('Anti-Isometry (rejects ±I, accepts the ± axis swap for p = q)', s);
        end

        function runAntiIsometryMapRobustnessBenchmarkOn(ev)
            %RUNANTIISOMETRYMAPROBUSTNESSBENCHMARKON Body of runAntiIsometryMapRobustnessBenchmark.
            s = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                try
                    ev.Space.isAntiIsometryMap(ev.rm(ev.N, ev.N));
                    s.add(0.0);
                catch
                    s.add(1.0);
                end
            end
            ev.printResults('Anti-Isometry Robustness (exception rate)', s);
        end

        function runSimilarityMapRatioBenchmarkOn(ev)
            %RUNSIMILARITYMAPRATIOBENCHMARKON Body of runSimilarityMapRatioBenchmark.
            s = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                scale = 1.0 + ev.Random.nextDouble();
                sq = scale * scale;
                q = ev.randomMetricIsometry();
                qNormSq = max(1.0, fro(q) ^ 2);
                [residual, sigma] = ev.Space.getSimilarityMapRatio(scale * q);
                s.add(residual / (sq * qNormSq) + abs(sigma - sq) / sq);
            end
            ev.printResults('Similarity Map Ratio (relative residual + |σ-scale²|/scale²)', s);
        end

        function runSimilarityMapRatioRobustnessBenchmarkOn(ev)
            %RUNSIMILARITYMAPRATIOROBUSTNESSBENCHMARKON Body of runSimilarityMapRatioRobustnessBenchmark.
            s = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                [~, sigma] = ev.Space.getSimilarityMapRatio(ev.rm(ev.N, ev.N));
                s.add(double(isnan(sigma)));
            end
            ev.printResults('Similarity Map Ratio (NaN rate)', s);
        end

        function runEstimateSimilarityScaleBenchmarkOn(ev)
            %RUNESTIMATESIMILARITYSCALEBENCHMARKON Body of runEstimateSimilarityScaleBenchmark.
            s = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                scale = 1.0 + ev.Random.nextDouble();
                sq = scale * scale;
                m = scale * ev.randomMetricIsometry();
                est = ev.Space.estimateSimilarityScale(m);
                estSq = ev.Space.estimateSimilarityScaleSquared(m);
                s.add(abs(est - scale) / scale + abs(estSq - sq) / sq);
            end
            ev.printResults('Estimate Similarity Scale (|s-est|/s + |s²-est²|/s²)', s);
        end

        function runExpImageDecisionBenchmarkOn(ev)
            %RUNEXPIMAGEDECISIONBENCHMARKON Body of runExpImageDecisionBenchmark.
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                try
                    s.add(chk.expImageDecisionErrors(ev.Space, ev.Reference, ev.Random));
                catch
                    s.add(10.0);
                end
            end
            ev.printResults('IsBivectorExp (identity component, real-log, radical-fixing decisions)', s);
        end

        % ================================================================= optimal rotations
        function runOptimalFrameRotationBenchmarkOn(ev)
            %RUNOPTIMALFRAMEROTATIONBENCHMARKON Body of runOptimalFrameRotationBenchmark.
            if ~ev.Space.IsPositiveDefinite
                return;
            end
            s = nuga.validations.DataStatistics();
            proper = nuga.validations.DataStatistics();
            k = min(ev.N, 5);
            for t = 1:ev.Trials
                a = ev.rm(ev.N, k);
                b = ev.randomProperRotation() * a;
                r = ev.Space.getOptimalFrameRotationMatrix(a, b);
                s.add(ev.isometryError(r) + fro(r * a - b) / max(1.0, fro(b)));
                proper.add(double(~(det(r) > 0.0)));
            end
            ev.printResults('Optimal Frame Rotation (isometry + reconstruction error)', s);
            ev.printResults('Optimal Frame Rotation (improper result rate, det ≤ 0)', proper);
        end

        function runOptimalSubspaceRotationBenchmarkOn(ev)
            %RUNOPTIMALSUBSPACEROTATIONBENCHMARKON Body of runOptimalSubspaceRotationBenchmark.
            if ~ev.Space.IsPositiveDefinite
                return;
            end
            s = nuga.validations.DataStatistics();
            proper = nuga.validations.DataStatistics();
            k = min(ev.N, 3);
            for t = 1:ev.Trials
                a = ev.rm(ev.N, k);
                b = ev.rm(ev.N, k);
                r = ev.Space.getOptimalSubspaceRotationMatrix(a, b);
                ra = r * a;
                span = fro(ra - b * (nuga.kernels.Utils.pinv(b) * ra)) / fro(a);
                s.add(ev.isometryError(r) + span);
                proper.add(double(~(det(r) > 0.0)));
            end
            ev.printResults('Optimal Subspace Rotation (isometry + span-mapping error)', s);
            ev.printResults('Optimal Subspace Rotation (improper result rate, det ≤ 0)', proper);
        end

        function runOptimalFrameRotationViaNewtonBenchmarkOn(ev)
            %RUNOPTIMALFRAMEROTATIONVIANEWTONBENCHMARKON Body of runOptimalFrameRotationViaNewtonBenchmark.
            if ~ev.Space.IsPseudoEuclidean
                return;
            end
            s = nuga.validations.DataStatistics();
            proper = nuga.validations.DataStatistics();
            k = min(ev.N, 4);
            for t = 1:ev.Trials
                try
                    err = 0.0;
                    improper = 0.0;
                    if ev.Space.IsEuclidean
                        weight = 0.5;
                    else
                        weight = 1.0;
                    end
                    if ev.Space.IsEuclidean
                        a1 = ev.rm(ev.N, k);
                        b1 = ev.rm(ev.N, k);
                        r1 = ev.Space.getOptimalFrameRotationMatrixViaNewton(a1, b1);
                        err = err + ev.isometryError(r1);
                        if ~(det(r1) > 0.0)
                            improper = improper + weight;
                        end
                    end
                    a2 = ev.rm(ev.N, k);
                    small = ev.randomBivector() * 0.1;
                    b2 = small.expAsMatrix() * a2;
                    r2 = ev.Space.getOptimalFrameRotationMatrixViaNewton(a2, b2);
                    err = err + ev.isometryError(r2);
                    err = err + fro(r2 * a2 - b2) / max(1.0, fro(b2));
                    if ~(det(r2) > 0.0)
                        improper = improper + weight;
                    end
                    s.add(err);
                    proper.add(improper);
                catch
                    s.add(10.0);
                    proper.add(1.0);
                end
            end
            ev.printResults('Optimal Frame Rotation via Newton (isometry + reconstruction error)', s);
            ev.printResults('Optimal Frame Rotation via Newton (improper result rate, det ≤ 0)', proper);
        end

        function runOptimalFrameMapsBenchmarkOn(ev)
            %RUNOPTIMALFRAMEMAPSBENCHMARKON Body of runOptimalFrameMapsBenchmark.
            if ~ev.Reference.IsNonDegenerate
                return;
            end
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            improper = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                [e, i] = chk.optimalFrameMapsError(ev.Space, ev.Reference, ev.Random);
                s.add(e);
                improper.add(i);
            end
            ev.printResults('Optimal Frame Rotation/Isometry (+ViaNewton) reconstruction', s);
            ev.printResults('Optimal Frame Rotation/Isometry (improper rotation rate)', improper);
        end

        % ================================================================== subspace creation
        function runScalarAndPseudoscalarBenchmarkOn(ev)
            %RUNSCALARANDPSEUDOSCALARBENCHMARKON Body of runScalarAndPseudoscalarBenchmark.
            s = nuga.validations.DataStatistics();
            scalar = ev.Space.scalar(2.5);
            err = double(scalar.SubspaceDimensions ~= 0) + abs(scalar.Weight - 2.5);
            ps = ev.Space.pseudoscalar(3.0);
            err = err + double(ps.SubspaceDimensions ~= ev.N) + abs(ps.Weight - 3.0);
            err = err + fro(ps.BasisMatrix - eye(ev.N));
            s.add(err);
            ev.printResults('Scalar & Pseudoscalar Construction', s);
        end

        function runSubspaceAndVectorBenchmarkOn(ev)
            %RUNSUBSPACEANDVECTORBENCHMARKON Body of runSubspaceAndVectorBenchmark.
            s = nuga.validations.DataStatistics();
            k = min(ev.N, 3);
            for t = 1:ev.Trials
                v = ev.rv();
                vec = ev.Space.vector(v, 'Weight', 2.0);
                err = double(vec.SubspaceDimensions ~= 1);
                err = err + abs(vec.Weight - 2.0 * norm(v));
                err = err + abs(norm(vec.BasisMatrix(:, 1)) - 1.0);
                sub = ev.Space.subspace(ev.rm(ev.N, k), 1.5);
                err = err + double(sub.SubspaceDimensions ~= k);
                cols = sub.BasisMatrix;
                for i = 1:k
                    for j = i:k
                        err = err + abs(cols(:, i).' * cols(:, j) - double(i == j));
                    end
                end
                s.add(err);
            end
            ev.printResults('Subspace & Vector Construction', s);
        end

        function runHyperplaneFromEuclideanNormalBenchmarkOn(ev)
            %RUNHYPERPLANEFROMEUCLIDEANNORMALBENCHMARKON Body of runHyperplaneFromEuclideanNormalBenchmark.
            s = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                normal = ev.rv();
                hyper = ev.Space.hyperplaneFromEuclideanNormal(normal, 2.0);
                err = double(hyper.SubspaceDimensions ~= ev.N - 1);
                err = err + sum(abs(normal.' * hyper.BasisMatrix));
                err = err + abs(hyper.Weight - 2.0 * norm(normal));
                s.add(err);
            end
            ev.printResults('Hyperplane From Euclidean Normal', s);
        end

        function runBivectorSubspaceFromMatrixBenchmarkOn(ev)
            %RUNBIVECTORSUBSPACEFROMMATRIXBENCHMARKON Body of runBivectorSubspaceFromMatrixBenchmark.
            s = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                biv = ev.Space.randomBivectorSubspace(ev.Random.Generator);
                sub = ev.Space.bivectorSubspaceFromMatrix(biv.getBivectorMatrix());
                err = double(sub.SubspaceDimensions ~= 2);
                err = err + fro(sub.getBivectorMatrix() - biv.getBivectorMatrix());
                err = err + abs(sub.Weight ^ 2 * det(biv.MetricGramMatrix) - biv.magnitudeSquared());
                s.add(err);
            end
            ev.printResults('Bivector Subspace From Matrix', s);
        end

        % ======================================================================= similitudes
        function runSimilitudeFromBivectorMatrixBenchmarkOn(ev)
            %RUNSIMILITUDEFROMBIVECTORMATRIXBENCHMARKON Body of runSimilitudeFromBivectorMatrixBenchmark.
            ref = ev.Reference;
            if ref.Rank == 0
                return;
            end
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                try
                    [~, l] = chk.randomGenerator(ref, ev.Random, 0.3);
                    expected = chk.referenceExp(l);
                    sim = ev.Space.similitudeFromBivectorIsometryGeneratorMatrix(l);
                    r = sim.getSimilarityMatrix();
                    err = fro(r - expected) / max(1.0, fro(expected));
                    err = err + chk.isometryError(ref, r);
                    err = err + abs(sim.ScalingFactor - 1.0);
                    s.add(err);
                catch
                    s.add(10.0);
                end
            end
            ev.printResults('Similitude From Bivector Isometry Generator Matrix (‖R - exp(L)‖, all signatures)', s);
        end

        function runSimilitudeFromIsometryMatrixBenchmarkOn(ev)
            %RUNSIMILITUDEFROMISOMETRYMATRIXBENCHMARKON Body of runSimilitudeFromIsometryMatrixBenchmark.
            ref = ev.Reference;
            if ref.Rank == 0
                return;
            end
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                try
                    [~, l] = chk.randomGenerator(ref, ev.Random, 0.3);
                    r = chk.referenceExp(l);
                    r2 = ev.Space.similitudeFromIsometryMatrix(r, 1.0).getSimilarityMatrix();
                    s.add(fro(r - r2) / max(1.0, fro(r) ^ 2));
                catch
                    s.add(10.0);
                end
            end
            ev.printResults('Similitude From Isometry Matrix Roundtrip (all signatures)', s);
        end

        function runIsometryFactorizationStressBenchmarkOn(ev)
            %RUNISOMETRYFACTORIZATIONSTRESSBENCHMARKON Body of runIsometryFactorizationStressBenchmark.
            ref = ev.Reference;
            if ref.Rank == 0
                return;
            end
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            for trial = 0:ev.Trials - 1     % the 0-based trial is the case index, as in Python
                s.add(chk.isometryFactorizationError(ev.Space, ref, ev.Random, trial));
            end
            ev.printResults('Isometry Factorization Stress (reconstruction + parity; 10 = exception)', s);
            if ref.RadicalCount > 0
                contract = nuga.validations.DataStatistics();
                contract.add(chk.factorizationContractErrors(ev.Space, ref));
                ev.printResults('Isometry Factorization Contract (non-radical-fixing isometries throw InvalidOperationException)', contract);
            end
        end

        function runSimilitudeFromSimilarityMatrixBenchmarkOn(ev)
            %RUNSIMILITUDEFROMSIMILARITYMATRIXBENCHMARKON Body of runSimilitudeFromSimilarityMatrixBenchmark.
            ref = ev.Reference;
            if ref.Rank == 0
                return;
            end
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                try
                    scale = 0.5 + 1.5 * ev.Random.nextDouble();
                    [~, l] = chk.randomGenerator(ref, ev.Random, 0.3);
                    m = scale * chk.referenceExp(l);
                    sim = ev.Space.similitudeFromSimilarityMatrix(m);
                    err = fro(m - sim.getSimilarityMatrix()) / fro(m);
                    err = err + abs(sim.ScalingFactor - scale) / scale;
                    s.add(err);
                catch
                    s.add(10.0);
                end
            end
            ev.printResults('Similitude From Similarity Matrix (all signatures, relative)', s);
        end

        function runSimilitudeFromBivectorBenchmarkOn(ev)
            %RUNSIMILITUDEFROMBIVECTORBENCHMARKON Body of runSimilitudeFromBivectorBenchmark.
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            scale = 1.5;
            g = ev.Random.Generator;
            for t = 1:ev.Trials
                try
                    u = ev.Space.randomVector(g);
                    v = ev.Space.randomVector(g);
                    sub = ev.Space.bivectorSubspace(u.BasisMatrix(:, 1), v.BasisMatrix(:, 1), 2.0);
                    sim = ev.Space.similitudeFromBivector(sub, scale);
                    r = sim.getSimilarityMatrix();
                    a = sub.BasisMatrix(:, 1);
                    b = sub.BasisMatrix(:, 2);
                    c = sub.Weight * (a * b.' - b * a.');
                    exponential = chk.referenceExp(c * ev.M);
                    err = fro(r - scale * exponential) / (scale * max(1.0, fro(exponential)));
                    err = err + abs(sim.ScalingFactor - scale);
                    s.add(err);
                catch
                    s.add(10.0);
                end
            end
            ev.printResults('Similitude From Bivector Subspace (‖R - s·exp(CM)‖)', s);
        end

        function runPlaneExponentialBranchesBenchmarkOn(ev)
            %RUNPLANEEXPONENTIALBRANCHESBENCHMARKON Body of runPlaneExponentialBranchesBenchmark.
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                s.add(chk.planeExponentialBranchesError(ev.Space, ev.Reference, ev.Random));
            end
            ev.printResults('Similitude From Bivector — every PlaneExponential branch (worst case per trial)', s);
        end

        function runIdentitySimilitudeBenchmarkOn(ev)
            %RUNIDENTITYSIMILITUDEBENCHMARKON Body of runIdentitySimilitudeBenchmark.
            s = nuga.validations.DataStatistics();
            f = 2.435;
            sim = ev.Space.identitySimilitude(f);
            s.add(fro(sim.getSimilarityMatrix() - f * eye(ev.N)) + abs(sim.ScalingFactor - f));
            ev.printResults('Identity Similitude', s);
        end

        function runBivectorFromRotorMatrixRoundtripBenchmarkOn(ev)
            %RUNBIVECTORFROMROTORMATRIXROUNDTRIPBENCHMARKON Body of runBivectorFromRotorMatrixRoundtripBenchmark.
            ref = ev.Reference;
            if ref.Rank == 0
                return;
            end
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            p = ref.RadicalProjector;
            for t = 1:ev.Trials
                try
                    [c, l] = chk.randomGenerator(ref, ev.Random, 0.2);
                    r = chk.referenceExp(l);
                    recovered = ev.Space.bivectorFromRotorMatrix(r).CoefficientsMatrix;
                    expected = c - p * c * p;
                    err = fro(chk.referenceExp(recovered * ref.Metric) - r) / fro(r);
                    err = err + fro(recovered - expected) / fro(c);
                    s.add(err);
                catch
                    s.add(10.0);
                end
            end
            ev.printResults('Bivector From Rotor Matrix Roundtrip (all signatures; radical–radical part excluded)', s);
        end

        function runBivectorFromRotorSimilitudeBenchmarkOn(ev)
            %RUNBIVECTORFROMROTORSIMILITUDEBENCHMARKON Body of runBivectorFromRotorSimilitudeBenchmark.
            ref = ev.Reference;
            if ref.Rank == 0
                return;
            end
            chk = nuga.validations.QuadraticChecks();
            expS = nuga.validations.DataStatistics();
            logS = nuga.validations.DataStatistics();
            p = ref.RadicalProjector;
            for t = 1:ev.Trials
                [c, l] = chk.randomGenerator(ref, ev.Random, 0.2);
                expected = chk.referenceExp(l);
                try
                    sim = ev.Space.similitudeFromBivectorCoefficientsMatrix(c);
                    r = sim.getSimilarityMatrix();
                    expS.add(fro(r - expected) / fro(expected) + abs(sim.ScalingFactor - 1.0));
                    recovered = ev.Space.bivectorFromRotorSimilitude(sim).CoefficientsMatrix;
                    err = fro(chk.referenceExp(recovered * ref.Metric) - expected) / fro(expected);
                    err = err + fro(recovered - (c - p * c * p)) / fro(c);
                    logS.add(err);
                catch
                    expS.add(10.0);
                    logS.add(10.0);
                end
            end
            ev.printResults('Similitude From Bivector Coefficients Matrix (‖R - exp(CM)‖, relative)', expS);
            ev.printResults('Bivector From Rotor Similitude (coefficients + exp roundtrip, relative)', logS);
        end

        function runBivectorGeneratorConversionBenchmarkOn(ev)
            %RUNBIVECTORGENERATORCONVERSIONBENCHMARKON Body of runBivectorGeneratorConversionBenchmark.
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                s.add(chk.generatorConversionError(ev.Space, ev.Reference, ev.Random));
            end
            ev.printResults('Bivector ↔ Generator Conversion (C·M, projection, radical loss, rotor log)', s);
        end

        function runSimilitudeWithNormalsBenchmarkOn(ev)
            %RUNSIMILITUDEWITHNORMALSBENCHMARKON Body of runSimilitudeWithNormalsBenchmark.
            ref = ev.Reference;
            if ref.Rank == 0
                return;
            end
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            k = min(ev.N, 3);
            scale = 1.5;
            for t = 1:ev.Trials
                try
                    normals = zeros(ev.N, k);
                    product = eye(ev.N);
                    for c = 1:k
                        normal = chk.randomNonNullNormal(ref, ev.Random, 1e-3);
                        normals(:, c) = normal;
                        product = product * chk.referenceReflection(ref, normal);
                    end
                    sim = ev.Space.similitude(normals, scale);
                    r = sim.getSimilarityMatrix();
                    err = fro(r - scale * product) / (scale * max(1.0, fro(product)));
                    err = err + chk.isometryError(ref, r / scale);
                    err = err + abs(sim.ScalingFactor - scale);
                    s.add(err);
                catch
                    s.add(10.0);
                end
            end
            ev.printResults('Similitude With Normals (‖R - s·ΠH(nᵢ)‖, all signatures)', s);
        end

        % ======================================================================= eigenspaces
        function runStandardEigenspacesBenchmarkOn(ev)
            %RUNSTANDARDEIGENSPACESBENCHMARKON Body of runStandardEigenspacesBenchmark.
            sp = ev.Space;
            ev.eigen(@(a) sp.getStandardEigenspaces(a), @nuga.validations.QuadraticChecks.standardEigenspaceError, ...
                1, 'Standard Eigenspaces', 'structure + residual');
        end

        function runInvariantEigenspacesBenchmarkOn(ev)
            %RUNINVARIANTEIGENSPACESBENCHMARKON Body of runInvariantEigenspacesBenchmark.
            sp = ev.Space;
            ev.eigen(@(a) sp.getInvariantEigenspaces(a), @nuga.validations.QuadraticChecks.generalizedEigenspaceError, ...
                2, 'Invariant Eigenspaces', 'structure + invariance');
        end

        function runGeneralizedEigenspacesBenchmarkOn(ev)
            %RUNGENERALIZEDEIGENSPACESBENCHMARKON Body of runGeneralizedEigenspacesBenchmark.
            sp = ev.Space;
            ev.eigen(@(a) sp.getGeneralizedEigenspaces(a), @nuga.validations.QuadraticChecks.generalizedEigenspaceError, ...
                2, 'Generalized Eigenspaces', 'structure + invariance');
        end

        % ================================================================== metric accessors
        function runMetricCoordinateTransformBenchmarkOn(ev)
            %RUNMETRICCOORDINATETRANSFORMBENCHMARKON Body of runMetricCoordinateTransformBenchmark.
            s = nuga.validations.DataStatistics();
            lt = ev.Space.getMetricCoordinateTransform();
            if ev.Space.IsPositiveDefinite
                if isempty(lt) || ~isequal(size(lt), [ev.N, ev.N])
                    err = 1.0;
                else
                    lt = double(lt);
                    err = fro(lt.' * lt - ev.Reference.Metric);
                    for i = 1:ev.N
                        err = err + abs(lt(i, i) - sqrt(ev.Reference.Signs(i)));
                    end
                end
            else
                err = double(~isempty(lt));
            end
            s.add(err);
            ev.printResults('Metric Coordinate Transform (LᵀL = M; null if not positive definite)', s);
        end

        function runGaTextAndLatexBenchmarkOn(ev)
            %RUNGATEXTANDLATEXBENCHMARKON Body of runGaTextAndLatexBenchmark.
            s = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                v = ev.rv();
                err = 0.0;
                try
                    ev.Space.toGaText(v);
                catch
                    err = err + 1.0;
                end
                try
                    ev.Space.toGaLatex(v);
                catch
                    err = err + 1.0;
                end
                s.add(err);
            end
            ev.printResults('ToGaText / ToGaLaTeX', s);
        end

        function runValidityAndMatrixItemsBenchmarkOn(ev)
            %RUNVALIDITYANDMATRIXITEMSBENCHMARKON Body of runValidityAndMatrixItemsBenchmark.
            s = nuga.validations.DataStatistics();
            dg = ev.Diag;
            err = double(~ev.Space.isValid());
            for i = 1:ev.N
                err = err + abs(ev.Space.metricMatrixDiagonalItem(i) - dg(i));
                for j = 1:ev.N
                    if i == j
                        err = err + abs(ev.Space.metricMatrixItem(i, j) - dg(i));
                    else
                        err = err + abs(ev.Space.metricMatrixItem(i, j) - 0.0);
                    end
                end
            end
            s.add(err);
            ev.printResults('Validity & Metric Matrix Items', s);
        end

        function runMetricMatrixAccessorConsistencyBenchmarkOn(ev)
            %RUNMETRICMATRIXACCESSORCONSISTENCYBENCHMARKON Body of runMetricMatrixAccessorConsistencyBenchmark.
            s = nuga.validations.DataStatistics();
            ref = ev.Reference;
            metricCopy = double(ev.Space.getMetricMatrix());
            inverseCopy = double(ev.Space.getMetricMatrixInverse());
            err = fro(metricCopy - ev.Space.MetricMatrix);
            err = err + fro(inverseCopy - ev.Space.MetricMatrixInverse);
            err = err + fro(inverseCopy - ref.MetricPseudoInverse);
            metricNow = ev.Space.MetricMatrix;
            original = metricNow(1, 1);
            metricCopy(1, 1) = original + 7.0; %#ok<NASGU>
            inverseCopy(1, 1) = original + 7.0; %#ok<NASGU>
            metricNow = ev.Space.MetricMatrix;
            inverseNow = ev.Space.MetricMatrixInverse;
            err = err + double(metricNow(1, 1) ~= original);
            err = err + double(inverseNow(1, 1) ~= ref.MetricPseudoInverse(1, 1));
            s.add(err);
            ev.printResults('Metric Matrix Accessor Consistency (copies, pseudo-inverse, independence)', s);
        end

        function runInversePseudoscalarWeightBenchmarkOn(ev)
            %RUNINVERSEPSEUDOSCALARWEIGHTBENCHMARKON Body of runInversePseudoscalarWeightBenchmark.
            s = nuga.validations.DataStatistics();
            dt = 1.0;
            signs = ev.Reference.Signs;
            for i = 1:numel(signs)
                dt = dt * signs(i);
            end
            weight = ev.Space.inversePseudoscalarWeight();
            if dt == 0.0
                s.add(double(~isinf(weight)));
            else
                if nuga.kernels.Utils.reverseIsNegativeOfGrade(ev.N)
                    expected = -1.0 / dt;
                else
                    expected = 1.0 / dt;
                end
                s.add(abs(weight - expected));
            end
            ev.printResults('Inverse Pseudoscalar Weight (vs ±1/Πη)', s);
        end

        function runSameMetricBenchmarkOn(ev)
            %RUNSAMEMETRICBENCHMARKON Body of runSameMetricBenchmark.
            s = nuga.validations.DataStatistics();
            s.add(double(~ev.Space.isSameMetric(ev.Space)));
            ev.printResults('Same-Metric Reflexivity', s);
        end

        function runSimilarityMapDetectionBenchmarkOn(ev)
            %RUNSIMILARITYMAPDETECTIONBENCHMARKON Body of runSimilarityMapDetectionBenchmark.
            ref = ev.Reference;
            if ref.Rank == 0
                return;
            end
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            n = ev.N;
            for t = 1:ev.Trials
                [ok, sigma] = ev.Space.isSimilarityMap(2.0 * eye(n));
                err = double(~ok);
                if isnan(sigma)
                    err = err + 1.0;
                else
                    err = err + abs(sigma - 4.0) / 4.0;
                end
                scale = 0.5 + 1.5 * ev.Random.nextDouble();
                h = chk.randomReflectionProduct(ref, ev.Random, 1 + ev.Random.next(min(3, ref.Rank)), 0.5);
                [ok2, sigma2] = ev.Space.isSimilarityMap(scale * h);
                err = err + double(~ok2);
                err = err + abs(sigma2 - scale * scale) / (scale * scale);
                [ok3, ~] = ev.Space.isSimilarityMap(ev.rm(n, n));
                err = err + double(ok3);
                s.add(err);
            end
            ev.printResults('Similarity Map Detection (2·I, s·H accepted with σ; random rejected)', s);
        end

        % ================================================================== utility subspaces
        function runZeroSubspacesBenchmarkOn(ev)
            %RUNZEROSUBSPACESBENCHMARKON Body of runZeroSubspacesBenchmark.
            s = nuga.validations.DataStatistics();
            sz = ev.Space.scalarZero();
            err = double(sz.SubspaceDimensions ~= 0) + abs(sz.Weight);
            vz = ev.Space.vectorZero();
            err = err + double(vz.SubspaceDimensions ~= 0) + abs(vz.Weight);
            s.add(err);
            ev.printResults('ScalarZero / VectorZero', s);
        end

        function runBasisSubspacesBenchmarkOn(ev)
            %RUNBASISSUBSPACESBENCHMARKON Body of runBasisSubspacesBenchmark.
            s = nuga.validations.DataStatistics();
            sp = ev.Space;
            err = double(sp.basisSubspace(1).SubspaceDimensions ~= 1);
            if ev.N >= 2
                err = err + double(sp.basisSubspace(1, 2).SubspaceDimensions ~= 2);
            end
            err = err + double(numel(sp.basisSubspaces()) ~= 2 ^ ev.N);
            if ev.N >= 2
                list = sp.basisSubspaces(2);
                for t = 1:numel(list)
                    err = err + double(list{t}.SubspaceDimensions ~= 2);
                end
            end
            s.add(err);
            ev.printResults('Basis Subspaces Structure', s);
        end

        function runSubspaceFromRowsColumnsEnumerableBenchmarkOn(ev)
            %RUNSUBSPACEFROMROWSCOLUMNSENUMERABLEBENCHMARKON Body of runSubspaceFromRowsColumnsEnumerableBenchmark.
            s = nuga.validations.DataStatistics();
            k = min(ev.N, 2);
            for t = 1:ev.Trials
                m = ev.rm(ev.N, k);
                err = double(ev.Space.subspaceFromColumns(m).SubspaceDimensions ~= k);
                err = err + double(ev.Space.subspaceFromRows(m.').SubspaceDimensions ~= k);
                err = err + double(ev.Space.subspace(num2cell(m, 1)).SubspaceDimensions ~= k);
                s.add(err);
            end
            ev.printResults('Subspace From Rows/Columns/Enumerable', s);
        end

        function runSubspaceFromDictionaryBenchmarkOn(ev)
            %RUNSUBSPACEFROMDICTIONARYBENCHMARKON Body of runSubspaceFromDictionaryBenchmark.
            chk = nuga.validations.QuadraticChecks();
            empty = nuga.validations.DataStatistics();
            sub = ev.Space.subspace(struct('Indices', {}, 'Value', {}));   % Python {}
            empty.add(double(sub.SubspaceDimensions ~= 0) + abs(sub.Weight));
            ev.printResults('Subspace From Empty Dictionary', empty);
            trials = min(ev.Trials, 20 * (ev.N + 1));
            s = nuga.validations.DataStatistics();
            for trial = 0:trials - 1
                s.add(chk.bladeTermsError(ev.Space, ev.Random, mod(trial, ev.N + 1)));
            end
            ev.printResults('Subspace From Blade Terms (Plücker coordinates reproduced, all grades)', s);
        end

        function runBivectorAndMultivectorBenchmarkOn(ev)
            %RUNBIVECTORANDMULTIVECTORBENCHMARKON Body of runBivectorAndMultivectorBenchmark.
            s = nuga.validations.DataStatistics();
            sp = ev.Space;
            g = ev.Random.Generator;
            for t = 1:ev.Trials
                err = fro(sp.zeroBivector().CoefficientsMatrix);
                ub = sp.randomVector(g).BasisMatrix;
                u = ub(:, 1);
                vb = sp.randomVector(g).BasisMatrix;
                v = vb(:, 1);
                wedge = u * v.' - v * u.';
                err = err + fro(sp.bivectorFromOuterProduct(u, v).CoefficientsMatrix - wedge);
                sub = sp.bivectorSubspace(u, v);
                a = sub.BasisMatrix(:, 1);
                b = sub.BasisMatrix(:, 2);
                expected = sub.Weight * (a * b.' - b * a.');
                err = err + fro(sp.bivectorFromSubspace(sub).CoefficientsMatrix - expected);
                err = err + fro(sp.bivectorFromSubspaceSum({sub, sub}).CoefficientsMatrix - 2.0 * expected);
                if ev.N == 2
                    err = err + double(sp.bivectorSubspace2d(2.0).SubspaceDimensions ~= 2);
                end
                if ev.N == 3
                    err = err + double(sp.bivectorSubspace3d(1.0, 2.0, 3.0).SubspaceDimensions ~= 2);
                    err = err + double(sp.trivector3d(5.0).SubspaceDimensions ~= 3);
                end
                s.add(err);
            end
            ev.printResults('Bivector & Multivector Construction (coefficient deviations)', s);
        end

        % ===================================================================== random & misc
        function runRandomGeneratorsBenchmarkOn(ev)
            %RUNRANDOMGENERATORSBENCHMARKON Body of runRandomGeneratorsBenchmark.
            s = nuga.validations.DataStatistics();
            sp = ev.Space;
            g = ev.Random.Generator;
            for t = 1:ev.Trials
                err = double(sp.randomScalar(g).SubspaceDimensions ~= 0);
                err = err + double(sp.randomVector(g).SubspaceDimensions ~= 1);
                if ev.N >= 2
                    err = err + double(sp.randomBivectorSubspace(g).SubspaceDimensions ~= 2);
                end
                if ev.N >= 1
                    err = err + double(sp.randomHyperplane(g).SubspaceDimensions ~= ev.N - 1);
                end
                k = min(ev.N, 3);
                err = err + double(sp.randomSubspace(k, g).SubspaceDimensions ~= k);
                s.add(err);
            end
            ev.printResults('Random Generators', s);
        end

        function runRandomGeneratorContractsBenchmarkOn(ev)
            %RUNRANDOMGENERATORCONTRACTSBENCHMARKON Body of runRandomGeneratorContractsBenchmark.
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                s.add(chk.randomGeneratorsError(ev.Space, ev.Reference, ev.Random));
            end
            ev.printResults('Random Generator Contracts (metric-skew, isometry, RandomSimilitude; 10 = exception)', s);
        end

        function runStorageKindBenchmarkOn(ev)
            %RUNSTORAGEKINDBENCHMARKON Body of runStorageKindBenchmark.
            s = nuga.validations.DataStatistics();
            s.add(double(ev.Space.MetricMatrixKind ~= nuga.QuadraticSpaceMetricMatrixKind.DIAGONAL));
            ev.printResults('Storage Kind Is Diagonal', s);
        end

        function runTolerancesValidityBenchmarkOn(ev)
            %RUNTOLERANCESVALIDITYBENCHMARKON Body of runTolerancesValidityBenchmark.
            s = nuga.validations.DataStatistics();
            t = ev.Space.Tolerances;
            if isempty(t)
                s.add(1.0);
            else
                s.add(double(~t.isValid()));
            end
            ev.printResults('Tolerances Validity', s);
        end

        function runVectorFromDoubleArrayBenchmarkOn(ev)
            %RUNVECTORFROMDOUBLEARRAYBENCHMARKON Body of runVectorFromDoubleArrayBenchmark.
            s = nuga.validations.DataStatistics();
            n = ev.N;
            for t = 1:ev.Trials
                err = 0.0;
                array = zeros(n, 1);
                for i = 1:n
                    array(i) = ev.Random.nextDouble();
                end
                sub = ev.Space.vector(array);
                nrm = sqrt(sum(array .* array));
                if nrm > ev.Space.Tolerances.Zero
                    err = err + double(sub.SubspaceDimensions ~= 1);
                    err = err + abs(sub.BasisMatrix(:, 1).' * (array / nrm) - 1.0);
                else
                    err = err + double(sub.SubspaceDimensions ~= 0);
                end
                if n >= 2
                    sub2 = ev.Space.vector(array(1:n - 1));
                    err = err + double(sub2.SubspaceDimensions ~= 1);
                    err = err + abs(sub2.BasisMatrix(n, 1));
                end
                err = err + double(ev.Space.vector().SubspaceDimensions ~= 0);
                s.add(err);
            end
            ev.printResults('Vector From Double Array', s);
        end

        function runBasisSubspaceParamsBenchmarkOn(ev)
            %RUNBASISSUBSPACEPARAMSBENCHMARKON Body of runBasisSubspaceParamsBenchmark.
            s = nuga.validations.DataStatistics();
            n = ev.N;
            indices = unique([1, floor(n / 2) + 1, n], 'stable');   % Python dict.fromkeys([0, n // 2, n - 1])
            sub = ev.Space.basisSubspace(indices);
            err = double(sub.SubspaceDimensions ~= numel(indices));
            if sub.SubspaceDimensions == numel(indices)
                basis = sub.BasisMatrix;
                for r = 1:n
                    for c = 1:numel(indices)
                        err = err + abs(basis(r, c) - double(r == indices(c)));
                    end
                end
            end
            s.add(err);
            ev.printResults('Basis Subspace From Indices', s);
        end

        function runDerivedPropertiesBenchmarkOn(ev)
            %RUNDERIVEDPROPERTIESBENCHMARKON Body of runDerivedPropertiesBenchmark.
            sp = ev.Space;
            s = nuga.validations.DataStatistics();
            err = double(sp.IsNonEuclidean ~= ~sp.IsEuclidean);
            err = err + double(sp.IsNonEuclideanDiagonal ~= (sp.IsDiagonal && ~sp.IsEuclidean));
            err = err + double(sp.IsNonDiagonal ~= ~sp.IsDiagonal);
            s.add(err);
            ev.printResults('Derived Boolean Properties', s);
        end

        function runSameMetricDifferentMetricsBenchmarkOn(ev)
            %RUNSAMEMETRICDIFFERENTMETRICSBENCHMARKON Body of runSameMetricDifferentMetricsBenchmark.
            if ev.N == 0
                return;
            end
            s = nuga.validations.DataStatistics();
            dg = ev.Diag;
            if dg(1) == 0.0
                dg(1) = 1.0;
            else
                dg(1) = -dg(1);
            end
            other = nuga.CanonicalQuadraticSpace.canonical(dg);
            s.add(double(ev.Space.isSameMetric(other)));
            ev.printResults('Different Metrics Rejected', s);
        end

        function runInputValidationContractsBenchmarkOn(ev)
            %RUNINPUTVALIDATIONCONTRACTSBENCHMARKON Body of runInputValidationContractsBenchmark.
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            try
                s.add(chk.inputValidationErrors(ev.Space, ev.Reference, ev.Random));
            catch
                s.add(100.0);
            end
            ev.printResults('Input Validation Contracts (unmet expectations)', s);
        end

        function runKernelDeterminismBenchmarkOn(ev)
            %RUNKERNELDETERMINISMBENCHMARKON Body of runKernelDeterminismBenchmark.
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            eta = double(ev.Reference.Signs(:));
            applyMetric = @(x) eta .* reshape(double(x), [], 1);
            for t = 1:ev.Trials
                s.add(chk.kernelDeterminismMismatches(ev.Space, applyMetric, ev.Random));
            end
            ev.printResults('Kernel Determinism (bit mismatches vs documented lane order)', s);
        end

        function runStoragePathConsistencyBenchmarkOn(ev)
            %RUNSTORAGEPATHCONSISTENCYBENCHMARKON Body of runStoragePathConsistencyBenchmark.
            chk = nuga.validations.QuadraticChecks();
            mism = nuga.validations.DataStatistics();
            dev = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                try
                    [m, d] = chk.storagePathConsistency(ev.Space, ev.Random);
                    mism.add(m);
                    dev.add(d);
                catch
                    mism.add(10.0);
                    dev.add(10.0);
                end
            end
            ev.printResults('Storage Paths: dense vs sparse (bit mismatches)', mism);
            ev.printResults('Storage Paths: generator C·M dense vs sparse (relative deviation)', dev);
        end

        function runRepresentationConsistencyBenchmarkOn(ev)
            %RUNREPRESENTATIONCONSISTENCYBENCHMARKON Body of runRepresentationConsistencyBenchmark.
            ref = ev.Reference;
            if ref.Rank == 0
                return;
            end
            chk = nuga.validations.QuadraticChecks();
            sp = ev.Space;
            n = ev.N;
            sylvester = nuga.SylvesterQuadraticSpace.diagonal(ref.Signs, sp.Tolerances);
            bitsS = nuga.validations.DataStatistics();
            devS = nuga.validations.DataStatistics();
            isoTol = max(sp.Tolerances.Geometric, 64.0 * chk.MACHINE_EPSILON * max(1, n));
            bm = @nuga.validations.CanonicalSpaceAccuracyEvaluator.bitMismatches;
            for t = 1:ev.Trials
                try
                    bits = 0.0;
                    u = chk.randomWideRangeArray(ev.Random, n);
                    v = chk.randomWideRangeArray(ev.Random, n);
                    bits = bits + double(sp.innerProduct(u, v) ~= sylvester.innerProduct(u, v));
                    bits = bits + double(sp.normSquared(v) ~= sylvester.normSquared(v));
                    bits = bits + double(sp.distanceSquared(u, v) ~= sylvester.distanceSquared(u, v));
                    b = ev.rm(n, min(n, 4));
                    bits = bits + bm(sp.getMetricGramMatrix(b), sylvester.getMetricGramMatrix(b));
                    [~, l0] = chk.randomGenerator(ref, ev.Random, 0.5);
                    r = chk.referenceExp(l0);
                    near = (1.0 + 2.0 * ev.Random.nextDouble() * isoTol) * r;
                    bits = bits + double(sp.isMetricIsometry(near) ~= sylvester.isMetricIsometry(near));
                    tiny = v * (2.0 * ev.Random.nextDouble() * sp.Tolerances.Zero / norm(v));
                    bits = bits + double(sp.isNullVector(tiny) ~= sylvester.isNullVector(tiny));
                    plane = chk.randomOrthonormalColumns(ev.Random, n, 2);
                    weight = 4.0 * ev.Random.nextDouble() - 2.0;
                    cn = sp.similitudeFromBivector(sp.subspace(plane, weight, true)).ReflectionVectorsMatrix;
                    sn = sylvester.similitudeFromBivector(sylvester.subspace(plane, weight, true)).ReflectionVectorsMatrix;
                    bits = bits + bm(cn, sn);
                    bitsS.add(bits);

                    [~, l] = chk.randomGenerator(ref, ev.Random, 0.5);
                    dev = 0.0;
                    ec = sp.similitudeFromBivectorIsometryGeneratorMatrix(l).getSimilarityMatrix();
                    es = sylvester.similitudeFromBivectorIsometryGeneratorMatrix(l).getSimilarityMatrix();
                    dev = dev + fro(ec - es) / max(1.0, fro(ec));
                    lc = sp.bivectorIsometryGeneratorMatrixFromRotorMatrix(r);
                    ls = sylvester.bivectorIsometryGeneratorMatrixFromRotorMatrix(r);
                    dev = dev + fro(lc - ls) / max(1.0, fro(lc));
                    cc = sp.bivectorCoefficientsFromIsometryGeneratorMatrix(l);
                    cs = sylvester.bivectorCoefficientsFromIsometryGeneratorMatrix(l);
                    dev = dev + fro(cc - cs) / max(1.0, fro(cc));
                    devS.add(dev);
                catch
                    bitsS.add(10.0);
                    devS.add(10.0);
                end
            end
            ev.printResults('Representation Consistency vs Sylvester.Diagonal(η) (bit mismatches)', bitsS);
            ev.printResults('Representation Consistency vs Sylvester.Diagonal(η) (exp / log / coefficients, relative)', devS);
        end
    end
end

% ============================================================================== local functions
function x = fro(a)
%FRO Python _fro: Frobenius norm (2-norm of a vector).
x = norm(double(a), 'fro');
end

function i = firstIndex(mask)
%FIRSTINDEX First true position (1-based), 0 when none (Python next(..., -1)).
i = find(mask, 1);
if isempty(i)
    i = 0;
end
end
