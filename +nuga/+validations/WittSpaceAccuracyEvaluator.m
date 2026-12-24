classdef WittSpaceAccuracyEvaluator < nuga.validations.WittEvaluatorBase
    %WITTSPACEACCURACYEVALUATOR Accuracy benchmarks of nuga.WittQuadraticSpace on one named Witt space.
    %   Port of validations/witt_space.py (C# Validations/Spaces/WittSpaceAccuracyEvaluator.cs).
    %   One evaluator per named Witt space of nuga.validations.WittEvaluatorBase.getSpaces.
    %   Benchmarks run in the C# RunFullBenchmark order and keep the C# result titles. The
    %   reference metric is the explicit Witt matrix of
    %   nuga.validations.ReferenceMetricContext.fromWitt (partner / sign permutation form), the
    %   Hadamard frame is its eigen-frame.
    %
    %   e = nuga.validations.WittSpaceAccuracyEvaluator(space, spaceName, trials, seed, verbose)
    %   results = e.runFullBenchmark()
    %   results = nuga.validations.WittSpaceAccuracyEvaluator.runFullBenchmarks(dims, trials, seed, verbose, minDim, maxDim)
    %
    %   Porting notes
    %   - Python binds the benchmarks whose C# text is identical to
    %     CanonicalSpaceAccuracyEvaluator (and the helpers _rv, _rm) to this class. Here each is
    %     a method that calls the canonical Static Hidden body
    %     nuga.validations.CanonicalSpaceAccuracyEvaluator.<name>On(obj), which resolves obj.M,
    %     obj.rv, obj.randomBivector, ... on this class, as the bound Python functions do.
    %   - Python's alternative "sparse" storage (_alt_storage: a Fortran-ordered copy or a
    %     strided view) has no MATLAB counterpart: altStorage returns a copy of the same dense
    %     array, and the results must still be bit-identical.
    %   - The in-place Witt kernels (applyMetricInPlaceToColumns, rightMultiplyByMetricInPlace,
    %     applyMetricInPlace) return the updated array (conventions section 3).
    %   - Python _partner / _sign are the Hidden properties Partner (1-based) and Sign;
    %     property m (the metric matrix of the space) is the Dependent property M.
    %   - Index-range contracts: Python metric_matrix_item(-1, 0), (0, n) and
    %     metric_matrix_diagonal_item(n) are the 1-based (0, 1), (1, n + 1) and (n + 1).

    properties (Hidden, SetAccess = protected)
        Partner     % partner(i): the column of the non-zero entry of row i of the reference metric
        Sign        % that entry (+1 or -1)
    end

    properties (Dependent)
        M           % the metric matrix of the space (Python property m)
    end

    methods
        function obj = WittSpaceAccuracyEvaluator(space, spaceName, trials, seed, verbose)
            %WITTSPACEACCURACYEVALUATOR Evaluator for one Witt space and its name.
            if nargin < 3, trials = []; end
            if nargin < 4, seed = []; end
            if nargin < 5, verbose = []; end
            obj@nuga.validations.WittEvaluatorBase(space, spaceName, trials, seed, verbose);
            m = obj.Reference.Metric;
            n = obj.N;
            obj.Partner = zeros(n, 1);
            obj.Sign = zeros(n, 1);
            for i = 1:n
                for j = 1:n
                    if m(i, j) ~= 0.0
                        obj.Partner(i) = j;
                        obj.Sign(i) = m(i, j);
                    end
                end
            end
        end

        function list = benchmarks(obj)
            %BENCHMARKS The benchmarks in the C# RunFullBenchmark order (cell of function handles).
            list = {
                @() obj.runMetricPropertiesBenchmark(), @() obj.runMetricMatrixStructureBenchmark(), ...
                @() obj.runMetricMatrixInverseBenchmark(), @() obj.runMetricMatrixDeterminantBenchmark(), ...
                @() obj.runGetMetricMatrixDiagonalBenchmark(), @() obj.runMetricMatrixItemsBenchmark(), ...
                @() obj.runInnerProductFormulaBenchmark(), @() obj.runNormSquaredBenchmark(), @() obj.runDistanceSquaredBenchmark(), ...
                @() obj.runDistanceNormRelationBenchmark(), @() obj.runNullVectorDetectionBenchmark(), @() obj.runBasisVectorBenchmark(), ...
                @() obj.runBasisColumnVectorsBenchmark(), @() obj.runConcatenateBasesBenchmark(), ...
                @() obj.runMetricWeightedVectorBenchmark(), @() obj.runMetricWeightedVectorSwapsNullPairsBenchmark(), ...
                @() obj.runMetricWeightedColumnsBenchmark(), @() obj.runMetricGramMatrixBenchmark(), ...
                @() obj.runReciprocalFrameBenchmark(), @() obj.runWittMetricKernelsBenchmark(), @() obj.runWittCanonicalMapsBenchmark(), ...
                @() obj.runMetricOrthonormalityBenchmark(), @() obj.runAlignBasesBenchmark(), @() obj.runIsometryMapBenchmark(), ...
                @() obj.runIsometryMapRejectionBenchmark(), @() obj.runAntiIsometryMapBenchmark(), ...
                @() obj.runAntiIsometryMapRobustnessBenchmark(), @() obj.runSimilarityMapRatioBenchmark(), ...
                @() obj.runSimilarityMapRatioRobustnessBenchmark(), @() obj.runEstimateSimilarityScaleBenchmark(), ...
                @() obj.runSimilarityMapDetectionBenchmark(), @() obj.runExpImageDecisionBenchmark(), ...
                @() obj.runOptimalFrameRotationBenchmark(), @() obj.runOptimalSubspaceRotationBenchmark(), ...
                @() obj.runScalarAndPseudoscalarBenchmark(), @() obj.runSubspaceAndVectorBenchmark(), ...
                @() obj.runHyperplaneFromEuclideanNormalBenchmark(), @() obj.runBivectorSubspaceFromMatrixBenchmark(), ...
                @() obj.runSimilitudeFromBivectorMatrixBenchmark(), @() obj.runSimilitudeFromIsometryMatrixBenchmark(), ...
                @() obj.runIsometryFactorizationStressBenchmark(), @() obj.runSimilitudeFromSimilarityMatrixBenchmark(), ...
                @() obj.runSimilitudeFromBivectorBenchmark(), @() obj.runPlaneExponentialBranchesBenchmark(), ...
                @() obj.runIdentitySimilitudeBenchmark(), @() obj.runSimilitudeFromBivectorCoefficientMatrixBenchmark(), ...
                @() obj.runBivectorFromRotorMatrixRoundtripBenchmark(), @() obj.runBivectorFromRotorSimilitudeBenchmark(), ...
                @() obj.runBivectorGeneratorConversionBenchmark(), @() obj.runIsMetricSkewSymmetricBenchmark(), ...
                @() obj.runStandardEigenspacesBenchmark(), @() obj.runInvariantEigenspacesBenchmark(), ...
                @() obj.runGeneralizedEigenspacesBenchmark(), @() obj.runMetricCoordinateTransformBenchmark(), ...
                @() obj.runGaTextAndLatexBenchmark(), @() obj.runValidityAndMatrixItemsBenchmark(), ...
                @() obj.runMetricMatrixAccessorConsistencyBenchmark(), @() obj.runInversePseudoscalarWeightBenchmark(), ...
                @() obj.runSameMetricBenchmark(), @() obj.runSameMetricDifferentMetricsBenchmark(), ...
                @() obj.runZeroSubspacesBenchmark(), @() obj.runBasisSubspacesBenchmark(), ...
                @() obj.runSubspaceFromRowsColumnsEnumerableBenchmark(), @() obj.runSubspaceFromDictionaryBenchmark(), ...
                @() obj.runBivectorAndMultivectorBenchmark(), @() obj.runBivectorFromCoefficientsMatrixBenchmark(), ...
                @() obj.runBivectorFromIsometryGeneratorMatrixBenchmark(), @() obj.runBivectorFromOuterProductBenchmark(), ...
                @() obj.runBivectorFromSubspaceBenchmark(), @() obj.runBivectorFromSubspaceSumBenchmark(), ...
                @() obj.runRandomGeneratorsBenchmark(), @() obj.runRandomSimilitudeBenchmark(), @() obj.runStorageKindBenchmark(), ...
                @() obj.runTolerancesValidityBenchmark(), @() obj.runVectorFromDoubleArrayBenchmark(), ...
                @() obj.runBasisSubspaceParamsBenchmark(), @() obj.runSimilitudeWithNormalsBenchmark(), ...
                @() obj.runDerivedPropertiesBenchmark(), @() obj.runWittSpecificPropertiesBenchmark(), ...
                @() obj.runFactoryMethodsBenchmark(), @() obj.runInputValidationContractsBenchmark(), ...
                @() obj.runKernelDeterminismBenchmark(), @() obj.runStoragePathConsistencyBenchmark(), ...
                @() obj.runRepresentationConsistencyBenchmark()};
        end

        function m = get.M(obj)
            m = double(obj.Space.MetricMatrix);
        end

        % ------------------------------------------------------------------------------ helpers
        function y = applyReferenceMetric(obj, x)
            %APPLYREFERENCEMETRIC M_ref x by the partner / sign permutation (exact).
            x = double(x(:));
            y = obj.Sign .* x(obj.Partner);
        end

        function y = referenceLeftMultiply(obj, a)
            %REFERENCELEFTMULTIPLY M_ref A by the partner / sign permutation (exact).
            a = double(a);
            y = obj.Sign .* a(obj.Partner, :);
        end

        function y = referenceRightMultiply(obj, a)
            %REFERENCERIGHTMULTIPLY A M_ref by the partner / sign permutation (exact).
            a = double(a);
            y = obj.Sign.' .* a(:, obj.Partner);
        end
    end

    methods (Hidden)
        function v = rv(obj, n)
            %RV Random vector with entries uniform in [-1, 1) (canonical _rv).
            if nargin < 2
                n = [];
            end
            v = nuga.validations.CanonicalSpaceAccuracyEvaluator.rvOn(obj, n);
        end

        function a = rm(obj, rows, cols)
            %RM Random matrix with entries uniform in [-1, 1) (canonical _rm).
            a = nuga.validations.CanonicalSpaceAccuracyEvaluator.rmOn(obj, rows, cols);
        end

        function b = randomBivector(obj)
            %RANDOMBIVECTOR A random bivector of the space.
            b = obj.Space.randomBivector(obj.Random.Generator);
        end

        function eigen(obj, fn, errorFn, expectedDim, title, suffix)
            %EIGEN Eigenspace benchmark on random maps and on QuadraticChecks.defectiveMap.
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            d = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                try
                    a = obj.rm(obj.N, obj.N);
                    s.add(errorFn(a, fn(a)));
                catch
                    s.add(10.0);
                end
                try
                    dm = chk.defectiveMap(obj.Random, obj.N);
                    res = fn(dm);
                    err = errorFn(dm, res);
                    err = err + double(chk.eigenspaceDimensionAt(res, 0.5) ~= expectedDim);
                    d.add(err);
                catch
                    d.add(10.0);
                end
            end
            obj.printResults(sprintf('%s (random maps: %s)', title, suffix), s);
            obj.printResults(sprintf('%s (defective map: %s)', title, suffix), d);
        end
    end

    % ============================================================================ metric data
    methods
        function runMetricPropertiesBenchmark(obj)
            %RUNMETRICPROPERTIESBENCHMARK Witt counters and metric flags vs the metric matrix.
            s = nuga.validations.DataStatistics();
            sp = obj.Space;
            n = obj.N;
            p = sp.PositiveDimensions;
            q = sp.NegativeDimensions;
            m = obj.M;
            isDiagonal = all(all(m == 0.0 | logical(eye(n))));
            isCanonical = false;
            isMinkowski = false;
            if isDiagonal
                d = diag(m);
                sgn = all(d == 1.0 | d == -1.0);
                isCanonical = sgn;
                isMinkowski = sgn && sum(d == -1.0) == 1 && m(n, n) == -1.0;
            end
            err = 0.0;
            err = err + double(n ~= p + q);
            err = err + double(sp.EuclideanDimensions ~= abs(p - q));
            err = err + double(sp.NullPairCount ~= min(p, q));
            err = err + double(sp.IsDiagonal ~= isDiagonal);
            err = err + double(sp.IsNonDiagonal ~= ~isDiagonal);
            err = err + double(sp.IsCanonical ~= isCanonical);
            err = err + double(sp.IsMinkowski ~= isMinkowski);
            err = err + double(logical(sp.IsGalilean));
            err = err + double(sp.IsEuclidean ~= (q == 0));
            err = err + double(sp.IsNonEuclidean ~= (q > 0));
            err = err + double(sp.IsPositiveDefinite ~= (q == 0));
            err = err + double(sp.IsNegativeDefinite ~= (p == 0));
            err = err + double(sp.IsDefinite ~= (p == 0 || q == 0));
            err = err + double(~sp.IsPseudoEuclidean);
            err = err + double(logical(sp.IsDegenerate));
            err = err + double(sp.MetricMatrixKind ~= nuga.QuadraticSpaceMetricMatrixKind.WITT);
            s.add(err);
            obj.printResults('Metric Properties Consistency', s);
        end

        function runMetricMatrixStructureBenchmark(obj)
            %RUNMETRICMATRIXSTRUCTUREBENCHMARK Bit mismatches of M vs the reference Witt matrix (+ symmetry).
            B = @nuga.validations.CanonicalSpaceAccuracyEvaluator.bitMismatches;
            s = nuga.validations.DataStatistics();
            m = obj.M;
            if isequal(size(m), [obj.N, obj.N])
                err = B(m, obj.Reference.Metric);
            else
                err = 1.0;
            end
            err = err + B(m, m.');
            s.add(err);
            obj.printResults('Metric Matrix Structure (bit mismatches vs reference Witt matrix)', s);
        end

        function runGetMetricMatrixDiagonalBenchmark(obj)
            %RUNGETMETRICMATRIXDIAGONALBENCHMARK Diagonal: 0 on null pairs, the tail sign on the tail.
            s = nuga.validations.DataStatistics();
            d = double(obj.Space.getMetricMatrixDiagonal());
            d = d(:);
            err = double(size(d, 1) ~= obj.N);
            if size(d, 1) == obj.N
                err = err + sum(d ~= diag(obj.Reference.Metric));
            end
            s.add(err);
            obj.printResults('Metric Diagonal (0 on null pairs, tail sign on the tail)', s);
        end

        function runMetricMatrixItemsBenchmark(obj)
            %RUNMETRICMATRIXITEMSBENCHMARK metricMatrixItem / metricMatrixDiagonalItem mismatches.
            s = nuga.validations.DataStatistics();
            ref = obj.Reference.Metric;
            err = 0.0;
            for i = 1:obj.N
                err = err + double(obj.Space.metricMatrixDiagonalItem(i) ~= ref(i, i));
                for j = 1:obj.N
                    err = err + double(obj.Space.metricMatrixItem(i, j) ~= ref(i, j));
                end
            end
            s.add(err);
            obj.printResults('Metric Matrix Item Accessors (mismatches)', s);
        end

        function runValidityAndMatrixItemsBenchmark(obj)
            %RUNVALIDITYANDMATRIXITEMSBENCHMARK isValid, matrix items and the index range contract.
            s = nuga.validations.DataStatistics();
            chk = nuga.validations.QuadraticChecks();
            n = obj.N;
            ref = obj.Reference.Metric;
            sp = obj.Space;
            err = double(~sp.isValid());
            for i = 1:n
                for j = 1:n
                    err = err + double(sp.metricMatrixItem(i, j) ~= ref(i, j));
                end
            end
            indexError = {'nuga:IndexError'};
            err = err + chk.expectThrows(indexError, @() sp.metricMatrixItem(0, 1));
            err = err + chk.expectThrows(indexError, @() sp.metricMatrixItem(1, n + 1));
            err = err + chk.expectThrows(indexError, @() sp.metricMatrixDiagonalItem(n + 1));
            s.add(err);
            obj.printResults('Validity & Metric Matrix Items (+ index range contract)', s);
        end

        function runMetricMatrixInverseBenchmark(obj)
            %RUNMETRICMATRIXINVERSEBENCHMARK M^-1 = M and M^2 = I.
            F = @nuga.validations.WittSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            m = obj.M;
            mi = double(obj.Space.MetricMatrixInverse);
            s.add(F(m - mi) + F(m * mi - eye(obj.N)));
            obj.printResults('Metric Matrix Inverse = Self (M² = I)', s);
        end

        function runMetricMatrixDeterminantBenchmark(obj)
            %RUNMETRICMATRIXDETERMINANTBENCHMARK det M = (-1)^q, log|det| = 0.
            s = nuga.validations.DataStatistics();
            dd = obj.Space.MetricMatrixDeterminant;
            logAbs = dd(2);
            value = dd(3);
            if mod(obj.Space.NegativeDimensions, 2) == 0
                expected = 1.0;
            else
                expected = -1.0;
            end
            if value ~= 0.0
                valueInverse = 1.0 / value;
            else
                valueInverse = Inf;
            end
            s.add(abs(value - expected) + abs(valueInverse - expected) + abs(logAbs));
            obj.printResults('Metric Determinant = (-1)^q', s);
        end

        function runInnerProductFormulaBenchmark(obj)
            %RUNINNERPRODUCTFORMULABENCHMARK innerProduct(u, v) vs u' M_ref v.
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                u = obj.rv();
                v = obj.rv();
                expected = u.' * (obj.Reference.Metric * v);
                s.add(abs(obj.Space.innerProduct(u, v) - expected) / max(1.0, norm(u) * norm(v)));
            end
            obj.printResults('Inner Product Formula (vs uᵀ·M_ref·v)', s);
        end

        function runMetricWeightedVectorSwapsNullPairsBenchmark(obj)
            %RUNMETRICWEIGHTEDVECTORSWAPSNULLPAIRSBENCHMARK Mv swaps null pairs / signs the tail (bit mismatches).
            A = @nuga.validations.WittSpaceAccuracyEvaluator.altStorage;
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                v = obj.rv();
                for i = 1:obj.N
                    if obj.Random.next(3) == 0
                        v(i) = 0.0;
                    end
                end
                expected = obj.applyReferenceMetric(v);
                dense = obj.Space.getMetricWeightedVector(v);
                sparse = obj.Space.getMetricWeightedVector(A(v));
                s.add(sum(dense(:) ~= expected) + sum(sparse(:) ~= expected));
            end
            obj.printResults('Metric-Weighted Vector Swaps Null Pairs / Signs Tail (bit mismatches, dense + sparse)', s);
        end

        function runNullVectorDetectionBenchmark(obj)
            %RUNNULLVECTORDETECTIONBENCHMARK Wrong isNullVector decisions per trial.
            s = nuga.validations.DataStatistics();
            sp = obj.Space;
            n = obj.N;
            ref = obj.Reference;
            r = min(sp.PositiveDimensions, sp.NegativeDimensions);
            zeroTol = sp.Tolerances.Zero;
            equivalence = sp.Tolerances.Equivalence;
            light = [];
            off = [];
            if ref.PositiveCount > 0 && ref.NegativeCount > 0
                fp = ref.axis(ref.PositiveAxes(end));
                fn = ref.axis(ref.NegativeAxes(end));
                light = fp + fn;
                off = fp + 1.01 * fn;
            end
            for t = 1:obj.Trials
                mm = double(~sp.isNullVector(zeros(n, 1)));
                v = obj.rv();
                mm = mm + double(~sp.isNullVector(v / norm(v) * (0.5 * zeroTol)));
                for i = 1:2 * r
                    mm = mm + double(~sp.isNullVector(sp.basisVector(i)));
                end
                for k = 0:r - 1
                    total = zeros(n, 1);
                    total(2 * k + 1) = 1.0;
                    total(2 * k + 2) = 1.0;
                    dif = total;
                    dif(2 * k + 2) = -1.0;
                    mm = mm + double(sp.isNullVector(total));
                    mm = mm + double(sp.isNullVector(dif));
                end
                for i = 2 * r + 1:n
                    mm = mm + double(sp.isNullVector(sp.basisVector(i)));
                end
                if ~isempty(light)
                    mm = mm + double(~sp.isNullVector(light));
                    mm = mm + double(sp.isNullVector(off));
                end
                e = v.' * v;
                expected = e <= zeroTol * zeroTol || abs(v.' * (ref.Metric * v)) <= equivalence * sp.MetricEntryScale * e;
                mm = mm + double(sp.isNullVector(v) ~= expected);
                s.add(mm);
            end
            obj.printResults('Null Vector Detection (wrong decisions per trial)', s);
        end
    end

    % ========================================================================== Witt kernels
    methods
        function runWittMetricKernelsBenchmark(obj)
            %RUNWITTMETRICKERNELSBENCHMARK Swap/sign kernels bit-exact; TransposeMetricMultiply relative.
            B = @nuga.validations.CanonicalSpaceAccuracyEvaluator.bitMismatches;
            A = @nuga.validations.WittSpaceAccuracyEvaluator.altStorage;
            R = @nuga.validations.WittSpaceAccuracyEvaluator.relative;
            exactS = nuga.validations.DataStatistics();
            sumS = nuga.validations.DataStatistics();
            n = obj.N;
            sp = obj.Space;
            p = min(n, 3);
            for t = 1:obj.Trials
                try
                    a = obj.rm(n, p);
                    aSparse = A(a);
                    square = obj.rm(n, n);
                    b = obj.rm(n, p);
                    v = obj.rv();
                    exact = 0.0;
                    expectedAtm = obj.referenceLeftMultiply(a).';
                    exact = exact + B(sp.transposeMultiplyMetric(a), expectedAtm);
                    exact = exact + B(sp.transposeMultiplyMetric(aSparse), expectedAtm);
                    columns = sp.applyMetricInPlaceToColumns(a);
                    exact = exact + B(columns, obj.referenceLeftMultiply(a));
                    right = sp.rightMultiplyByMetricInPlace(square);
                    expectedRight = obj.referenceRightMultiply(square);
                    exact = exact + B(right, expectedRight);
                    exact = exact + B(sp.rightMultiplyByMetric(square), expectedRight);
                    exact = exact + B(sp.rightMultiplyByMetric(A(square)), expectedRight);
                    values = sp.applyMetricInPlace(v);
                    expectedMv = obj.applyReferenceMetric(v);
                    exact = exact + sum(values(:) ~= expectedMv(:));
                    exact = exact + B(sp.getMetricWeightedColumnVectors(aSparse), obj.referenceLeftMultiply(a));
                    exactS.add(exact);
                    expectedAtmv = a.' * expectedMv;
                    scale = max(1.0, norm(expectedAtmv));
                    r1 = sp.transposeMetricMultiply(a, v);
                    total = norm(r1(:) - expectedAtmv) / scale;
                    r2 = sp.transposeMetricMultiply(aSparse, A(v));
                    total = total + norm(r2(:) - expectedAtmv) / scale;
                    expectedAtmb = a.' * obj.referenceLeftMultiply(b);
                    total = total + R(sp.transposeMetricMultiply(a, b), expectedAtmb);
                    total = total + R(sp.transposeMetricMultiply(aSparse, A(b)), expectedAtmb);
                    sumS.add(total);
                catch
                    exactS.add(10.0);
                    sumS.add(10.0);
                end
            end
            obj.printResults('Witt metric kernels — swap/sign kernels (bit mismatches, dense + sparse)', exactS);
            obj.printResults('Witt metric kernels — TransposeMetricMultiply (relative)', sumS);
        end

        function runWittCanonicalMapsBenchmark(obj)
            %RUNWITTCANONICALMAPSBENCHMARK Hadamard frame and Witt <-> canonical maps.
            B = @nuga.validations.CanonicalSpaceAccuracyEvaluator.bitMismatches;
            F = @nuga.validations.WittSpaceAccuracyEvaluator.fro;
            R = @nuga.validations.WittSpaceAccuracyEvaluator.relative;
            chk = nuga.validations.QuadraticChecks();
            n = obj.N;
            sp = obj.Space;
            ref = obj.Reference;
            h = double(ref.Frame);
            ht = h.';
            r = min(sp.PositiveDimensions, sp.NegativeDimensions);
            bitS = nuga.validations.DataStatistics();
            bits = B(sp.getHadamardMatrix(), h);
            bits = bits + B(sp.getHadamardMatrixInverse(), ht);
            canonical = sp.toCanonicalSpace();
            canonicalDiagonal = diag(double(canonical.getMetricMatrixDiagonal()));
            bits = bits + B(canonicalDiagonal, diag(double(ref.Signs)));
            bitS.add(bits);
            obj.printResults('Hadamard frame, inverse and canonical signature (bit mismatches)', bitS);
            s = nuga.validations.DataStatistics();
            copyS = nuga.validations.DataStatistics();
            sylvester = sp.toSylvesterSpace();
            for t = 1:obj.Trials
                try
                    a = obj.rm(n, n);
                    x = obj.rm(n, min(n, 3));
                    u = obj.rv();
                    v = obj.rv();
                    toC = sp.mapMatrixToCanonical(a);
                    fromC = sp.mapMatrixFromCanonical(a);
                    colsTo = sp.mapColumnVectorsToCanonical(x);
                    colsFrom = sp.mapColumnVectorsFromCanonical(x);
                    err = R(toC, ht * a * h);
                    err = err + R(fromC, h * a * ht);
                    err = err + R(colsTo, ht * x);
                    err = err + R(colsFrom, h * x);
                    err = err + R(sp.mapMatrixFromCanonical(toC), a);
                    err = err + R(sp.mapColumnVectorsFromCanonical(colsTo), x);
                    err = err + F(ht * obj.M * h - canonicalDiagonal);
                    err = err + abs(sp.innerProduct(u, v) - canonical.innerProduct(ht * u, ht * v)) / max(1.0, norm(u) * norm(v));
                    err = err + R(sylvester.MetricMatrix, ref.Metric);
                    uu = chk.randomOrthonormalColumns(obj.Random, n, n);
                    rotated = sp.toSylvesterSpace(uu);
                    err = err + R(rotated.MetricMatrix, uu * ref.Metric * uu.');
                    s.add(err);
                    if r == 0
                        copyS.add(B(toC, a) + B(fromC, a) + B(colsTo, x) + B(colsFrom, x));
                    end
                catch
                    s.add(10.0);
                end
            end
            obj.printResults('Witt ↔ Canonical maps (vs Hᵀ·A·H etc., round trips, inner product, Sylvester frames)', s);
            if r == 0
                obj.printResults('Witt ↔ Canonical maps without null pairs are exact copies (bit mismatches)', copyS);
            end
        end
    end

    % ================================================================================= bases
    methods
        function runMetricOrthonormalityBenchmark(obj)
            %RUNMETRICORTHONORMALITYBENCHMARK Reference Gram-Schmidt; Gram + both predicates.
            F = @nuga.validations.WittSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            k = min(obj.N, 3);
            metric = obj.Reference.Metric;
            sp = obj.Space;
            for t = 1:obj.Trials
                ortho = obj.rm(obj.N, k);
                signs = zeros(k, 1);
                nullPivot = false;
                for j = 1:k
                    for pass = 1:2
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
                gram = sp.getMetricGramMatrix(ortho);
                err = F(gram - diag(signs)) / max(1.0, F(ortho) ^ 2);
                if ~nullPivot
                    err = err + double(~sp.isMetricPseudoOrthonormal(ortho));
                    err = err + double(sp.isMetricOrthonormal(ortho) ~= all(signs > 0.0));
                    perturbed = ortho;
                    perturbed(:, 1) = perturbed(:, 1) * 1.01;
                    err = err + double(sp.isMetricPseudoOrthonormal(perturbed));
                    err = err + double(sp.isMetricOrthonormal(perturbed));
                end
                s.add(err);
            end
            obj.printResults('Metric Orthonormality (reference Gram–Schmidt; Gram + both predicates)', s);
        end

        function runAlignBasesBenchmark(obj)
            %RUNALIGNBASESBENCHMARK alignBases: isometry + alignment + mapping error.
            F = @nuga.validations.WittSpaceAccuracyEvaluator.fro;
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            n = obj.N;
            k = min(obj.N, 3);
            ref = obj.Reference;
            sp = obj.Space;
            frame = double(ref.Frame);
            frame = frame(:, 1:k);
            for t = 1:obj.Trials
                try
                    [~, l1] = chk.randomGenerator(ref, obj.Random, 1.0);
                    source = chk.referenceExp(l1) * frame;
                    [~, l2] = chk.randomGenerator(ref, obj.Random, 0.1);
                    target = chk.referenceExp(l2) * source;
                    [aligned, mp] = sp.alignBases(source, target);
                    err = double(~isequal(size(aligned), [n, k]));
                    % C#: Euclidean -> Similitude(map).GetSimilarityMatrix(). The Euclidean branch
                    % already returns the n x n map (see PORTING_NOTES), so it is scored directly.
                    if isequal(size(mp), [n, n]) || ~sp.IsEuclidean
                        tm = mp;
                    else
                        tm = sp.similitude(mp, 1.0).getSimilarityMatrix();
                    end
                    if ~isequal(size(tm), [n, n])
                        err = err + 1.0;
                    else
                        tn = F(target);
                        err = err + chk.isometryError(ref, tm);
                        err = err + F(aligned - target) / tn;
                        err = err + F(tm * source - aligned) / tn;
                    end
                    s.add(err);
                catch
                    s.add(10.0);
                end
            end
            obj.printResults('Align Bases (isometry + alignment + mapping error)', s);
        end
    end

    % ============================================================================ isometries
    methods
        function runIsometryMapBenchmark(obj)
            %RUNISOMETRYMAPBENCHMARK Accepts exp / reflections / permutations, rejects (1 + 1e-3) R.
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            ref = obj.Reference;
            sp = obj.Space;
            for t = 1:obj.Trials
                [~, l] = chk.randomGenerator(ref, obj.Random, 0.5);
                rotor = chk.referenceExp(l);
                count = 1 + obj.Random.next(min(3, obj.N));
                reflections = chk.randomReflectionProduct(ref, obj.Random, count, 0.25);
                permutation = chk.signedPermutationIsometry(ref, obj.Random);
                err = double(~sp.isIsometryMap(rotor));
                err = err + double(~sp.isIsometryMap(reflections));
                err = err + double(~sp.isIsometryMap(permutation));
                err = err + double(sp.isIsometryMap((1.0 + 1e-3) * rotor));
                s.add(err);
            end
            obj.printResults('IsIsometryMap (accepts exp / reflections / permutations, rejects (1+1e-3)·R)', s);
        end

        function runIsometryMapRejectionBenchmark(obj)
            %RUNISOMETRYMAPREJECTIONBENCHMARK isIsometryMap false positives on random matrices.
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                s.add(double(obj.Space.isIsometryMap(obj.rm(obj.N, obj.N))));
            end
            obj.printResults('IsIsometryMap on random matrix (false-positive)', s);
        end

        function runAntiIsometryMapBenchmark(obj)
            %RUNANTIISOMETRYMAPBENCHMARK Rejects +-I, accepts the +- frame swap for p = q.
            s = nuga.validations.DataStatistics();
            ref = obj.Reference;
            sp = obj.Space;
            n = obj.N;
            identity = eye(n);
            err = double(sp.isAntiIsometryMap(-1.0 * identity));
            err = err + double(sp.isAntiIsometryMap(identity));
            if ref.PositiveCount == ref.NegativeCount
                swap = zeros(n, n);
                pos = ref.PositiveAxes;
                neg = ref.NegativeAxes;
                for c = 1:min(numel(pos), numel(neg))
                    swap(pos(c), neg(c)) = 1.0;
                    swap(neg(c), pos(c)) = 1.0;
                end
                anti = ref.fromCanonicalOperator(swap);
                err = err + double(~sp.isAntiIsometryMap(anti));
                err = err + double(sp.isIsometryMap(anti));
            end
            s.add(err);
            obj.printResults('Anti-Isometry (rejects ±I, accepts the ± frame swap for p = q)', s);
        end

        function runSimilarityMapRatioBenchmark(obj)
            %RUNSIMILARITYMAPRATIOBENCHMARK Relative residual + |sigma - s^2| / s^2 on s * reflections.
            F = @nuga.validations.WittSpaceAccuracyEvaluator.fro;
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                scale = 1.0 + obj.Random.nextDouble();
                sq = scale * scale;
                q = chk.randomReflectionProduct(obj.Reference, obj.Random, min(obj.N, 3), 0.5);
                qNormSq = max(1.0, F(q) ^ 2);
                [residual, sigma] = obj.Space.getSimilarityMapRatio(scale * q);
                s.add(residual / (sq * qNormSq) + abs(sigma - sq) / sq);
            end
            obj.printResults('Similarity Map Ratio (relative residual + |σ-s²|/s²)', s);
        end

        function runEstimateSimilarityScaleBenchmark(obj)
            %RUNESTIMATESIMILARITYSCALEBENCHMARK Scale of s * exp(B).
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                try
                    scale = 1.0 + obj.Random.nextDouble();
                    b = obj.randomBivector() * 0.1;
                    r = b.expAsMatrix();
                    m = scale * r;
                    err = abs(obj.Space.estimateSimilarityScale(m) - scale) / scale;
                    err = err + abs(obj.Space.estimateSimilarityScaleSquared(m) - scale * scale) / (scale * scale);
                    s.add(err);
                catch
                    s.add(10.0);
                end
            end
            obj.printResults('Estimate Similarity Scale', s);
        end

        function runSimilarityMapDetectionBenchmark(obj)
            %RUNSIMILARITYMAPDETECTIONBENCHMARK 2 I is a similarity with a finite sigma.
            s = nuga.validations.DataStatistics();
            [ok, sigma] = obj.Space.isSimilarityMap(2.0 * eye(obj.N));
            s.add(double(~ok) + double(isnan(sigma)));
            obj.printResults('Similarity Map Detection', s);
        end
    end

    % ===================================================================== optimal rotations
    methods
        function runOptimalFrameRotationBenchmark(obj)
            %RUNOPTIMALFRAMEROTATIONBENCHMARK Optimal frame rotation / isometry (+ViaNewton) reconstruction.
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            improper = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                [e, i] = chk.optimalFrameMapsError(obj.Space, obj.Reference, obj.Random);
                s.add(e);
                improper.add(i);
            end
            obj.printResults('Optimal Frame Rotation/Isometry (+ViaNewton) reconstruction', s);
            obj.printResults('Optimal Frame Rotation/Isometry (improper rotation rate)', improper);
        end

        function runOptimalSubspaceRotationBenchmark(obj)
            %RUNOPTIMALSUBSPACEROTATIONBENCHMARK Isometry (+ span mapping when Euclidean).
            F = @nuga.validations.WittSpaceAccuracyEvaluator.fro;
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            k = min(obj.N, 3);
            ref = obj.Reference;
            for t = 1:obj.Trials
                try
                    a = obj.rm(obj.N, k);
                    [~, l] = chk.randomGenerator(ref, obj.Random, 0.3);
                    b = chk.referenceExp(l) * a;
                    r = obj.Space.getOptimalSubspaceRotationMatrix(a, b);
                    err = chk.isometryError(ref, r);
                    if obj.Space.IsEuclidean
                        ra = r * a;
                        err = err + F(ra - b * (nuga.kernels.Utils.pinv(b) * ra)) / F(ra);
                    end
                    s.add(err);
                catch
                    s.add(10.0);
                end
            end
            obj.printResults('Optimal Subspace Rotation (isometry; + span mapping when Euclidean)', s);
        end
    end

    % ============================================================================= subspaces
    methods
        function runBivectorSubspaceFromMatrixBenchmark(obj)
            %RUNBIVECTORSUBSPACEFROMMATRIXBENCHMARK bivectorSubspaceFromMatrix round trip.
            F = @nuga.validations.WittSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                biv = obj.Space.randomBivectorSubspace(obj.Random.Generator);
                sub = obj.Space.bivectorSubspaceFromMatrix(biv.getBivectorMatrix());
                err = double(sub.SubspaceDimensions ~= 2);
                err = err + F(sub.getBivectorMatrix() - biv.getBivectorMatrix());
                s.add(err);
            end
            obj.printResults('Bivector Subspace From Matrix', s);
        end
    end

    % =========================================================================== similitudes
    methods
        function runSimilitudeFromBivectorMatrixBenchmark(obj)
            %RUNSIMILITUDEFROMBIVECTORMATRIXBENCHMARK ||R - exp(L)|| for a random generator.
            R = @nuga.validations.WittSpaceAccuracyEvaluator.relative;
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            ref = obj.Reference;
            for t = 1:obj.Trials
                try
                    [~, l] = chk.randomGenerator(ref, obj.Random, 0.3);
                    sim = obj.Space.similitudeFromBivectorIsometryGeneratorMatrix(l);
                    r = sim.getSimilarityMatrix();
                    err = R(r, chk.referenceExp(l)) + chk.isometryError(ref, r) + abs(sim.ScalingFactor - 1.0);
                    s.add(err);
                catch
                    s.add(10.0);
                end
            end
            obj.printResults('Similitude From Bivector Isometry Generator (‖R - exp(L)‖)', s);
        end

        function runSimilitudeFromIsometryMatrixBenchmark(obj)
            %RUNSIMILITUDEFROMISOMETRYMATRIXBENCHMARK similitudeFromIsometryMatrix round trip of exp(0.1 B).
            F = @nuga.validations.WittSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                try
                    b = obj.randomBivector() * 0.1;
                    r = b.expAsMatrix();
                    r2 = obj.Space.similitudeFromIsometryMatrix(r, 1.0).getSimilarityMatrix();
                    s.add(F(r - r2));
                catch
                    s.add(10.0);
                end
            end
            obj.printResults('Similitude From Isometry Matrix Roundtrip', s);
        end

        function runIsometryFactorizationStressBenchmark(obj)
            %RUNISOMETRYFACTORIZATIONSTRESSBENCHMARK Reconstruction + parity of isometry factorizations.
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            for trial = 0:obj.Trials - 1
                s.add(chk.isometryFactorizationError(obj.Space, obj.Reference, obj.Random, trial));
            end
            obj.printResults('Isometry Factorization Stress (reconstruction + parity; 10 = exception)', s);
        end

        function runSimilitudeFromSimilarityMatrixBenchmark(obj)
            %RUNSIMILITUDEFROMSIMILARITYMATRIXBENCHMARK similitudeFromSimilarityMatrix of 1.5 exp(0.1 B).
            F = @nuga.validations.WittSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                try
                    b = obj.randomBivector() * 0.1;
                    r = b.expAsMatrix();
                    m = 1.5 * r;
                    sim = obj.Space.similitudeFromSimilarityMatrix(m);
                    s.add(F(m - sim.getSimilarityMatrix()) + abs(sim.ScalingFactor - 1.5));
                catch
                    s.add(10.0);
                end
            end
            obj.printResults('Similitude From Similarity Matrix', s);
        end

        function runSimilitudeFromBivectorBenchmark(obj)
            %RUNSIMILITUDEFROMBIVECTORBENCHMARK ||R - s exp(CM)|| for a bivector subspace.
            F = @nuga.validations.WittSpaceAccuracyEvaluator.fro;
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            scale = 1.5;
            for t = 1:obj.Trials
                try
                    u = obj.rv();
                    v = obj.rv();
                    sub = obj.Space.bivectorSubspace(u / norm(u), v / norm(v), 2.0);
                    sim = obj.Space.similitudeFromBivector(sub, scale);
                    r = sim.getSimilarityMatrix();
                    a = sub.BasisMatrix(:, 1);
                    b = sub.BasisMatrix(:, 2);
                    c = sub.Weight * (a * b.' - b * a.');
                    exponential = chk.referenceExp(c * obj.Reference.Metric);
                    err = F(r - scale * exponential) / (scale * max(1.0, F(exponential)));
                    err = err + abs(sim.ScalingFactor - scale);
                    s.add(err);
                catch
                    s.add(10.0);
                end
            end
            obj.printResults('Similitude From Bivector Subspace (‖R - s·exp(CM)‖)', s);
        end

        function runSimilitudeFromBivectorCoefficientMatrixBenchmark(obj)
            %RUNSIMILITUDEFROMBIVECTORCOEFFICIENTMATRIXBENCHMARK ||R - exp(CM)|| from the coefficients.
            R = @nuga.validations.WittSpaceAccuracyEvaluator.relative;
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                try
                    [c, l] = chk.randomGenerator(obj.Reference, obj.Random, 0.5);
                    sim = obj.Space.similitudeFromBivectorCoefficientsMatrix(c);
                    s.add(R(sim.getSimilarityMatrix(), chk.referenceExp(l)) + abs(sim.ScalingFactor - 1.0));
                catch
                    s.add(10.0);
                end
            end
            obj.printResults('Similitude From Bivector Coefficients Matrix (‖R - exp(CM)‖)', s);
        end

        function runBivectorFromRotorMatrixRoundtripBenchmark(obj)
            %RUNBIVECTORFROMROTORMATRIXROUNDTRIPBENCHMARK Coefficients + exp round trip of a rotor matrix.
            F = @nuga.validations.WittSpaceAccuracyEvaluator.fro;
            R = @nuga.validations.WittSpaceAccuracyEvaluator.relative;
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            ref = obj.Reference;
            for t = 1:obj.Trials
                try
                    [c, l] = chk.randomGenerator(ref, obj.Random, 0.2);
                    r = chk.referenceExp(l);
                    recovered = obj.Space.bivectorFromRotorMatrix(r).CoefficientsMatrix;
                    err = R(chk.referenceExp(recovered * ref.Metric), r);
                    err = err + F(recovered - c) / F(c);
                    s.add(err);
                catch
                    s.add(10.0);
                end
            end
            obj.printResults('Bivector From Rotor Matrix Roundtrip (coefficients + exp)', s);
        end

        function runBivectorFromRotorSimilitudeBenchmark(obj)
            %RUNBIVECTORFROMROTORSIMILITUDEBENCHMARK Coefficients + exp round trip of a rotor similitude.
            F = @nuga.validations.WittSpaceAccuracyEvaluator.fro;
            R = @nuga.validations.WittSpaceAccuracyEvaluator.relative;
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            ref = obj.Reference;
            for t = 1:obj.Trials
                try
                    [c, l] = chk.randomGenerator(ref, obj.Random, 0.2);
                    expected = chk.referenceExp(l);
                    rotor = obj.Space.similitudeFromBivectorIsometryGeneratorMatrix(l);
                    recovered = obj.Space.bivectorFromRotorSimilitude(rotor).CoefficientsMatrix;
                    err = R(chk.referenceExp(recovered * ref.Metric), expected);
                    err = err + F(recovered - c) / F(c);
                    s.add(err);
                catch
                    s.add(10.0);
                end
            end
            obj.printResults('Bivector From Rotor Similitude (coefficients + exp)', s);
        end

        function runIsMetricSkewSymmetricBenchmark(obj)
            %RUNISMETRICSKEWSYMMETRICBENCHMARK Accepts C M; rejects a random matrix and the raw C.
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            sp = obj.Space;
            hasNullPairs = min(sp.PositiveDimensions, sp.NegativeDimensions) > 0;
            for t = 1:obj.Trials
                [c, l] = chk.randomGenerator(obj.Reference, obj.Random, 1.0);
                err = double(~sp.isMetricSkewSymmetric(l));
                err = err + double(sp.isMetricSkewSymmetric(obj.rm(obj.N, obj.N)));
                if hasNullPairs
                    err = err + double(sp.isMetricSkewSymmetric(c));
                end
                s.add(err);
            end
            obj.printResults('IsMetricSkewSymmetric (accept C·M; reject random matrix and raw C)', s);
        end

        function runSimilitudeWithNormalsBenchmark(obj)
            %RUNSIMILITUDEWITHNORMALSBENCHMARK ||R - s prod H(n_i)|| for random non-null normals.
            F = @nuga.validations.WittSpaceAccuracyEvaluator.fro;
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            ref = obj.Reference;
            k = min(obj.N, 3);
            scale = 1.5;
            for t = 1:obj.Trials
                try
                    normals = zeros(obj.N, k);
                    product = eye(obj.N);
                    for c = 1:k
                        normal = chk.randomNonNullNormal(ref, obj.Random, 1e-3);
                        normals(:, c) = normal;
                        product = product * chk.referenceReflection(ref, normal);
                    end
                    sim = obj.Space.similitude(normals, scale);
                    r = sim.getSimilarityMatrix();
                    err = F(r - scale * product) / (scale * max(1.0, F(product)));
                    err = err + chk.isometryError(ref, r / scale);
                    err = err + abs(sim.ScalingFactor - scale);
                    s.add(err);
                catch
                    s.add(10.0);
                end
            end
            obj.printResults('Similitude With Normals (‖R - s·ΠH(nᵢ)‖)', s);
        end

        function runRandomSimilitudeBenchmark(obj)
            %RUNRANDOMSIMILITUDEBENCHMARK Random generator contracts (metric-skew, isometry, RandomSimilitude).
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                s.add(chk.randomGeneratorsError(obj.Space, obj.Reference, obj.Random));
            end
            obj.printResults('Random Generator Contracts (metric-skew, isometry, RandomSimilitude; 10 = exception)', s);
        end
    end

    % =========================================================================== eigenspaces
    methods
        function runStandardEigenspacesBenchmark(obj)
            %RUNSTANDARDEIGENSPACESBENCHMARK getStandardEigenspaces: structure + residual.
            sp = obj.Space;
            obj.eigen(@(a) sp.getStandardEigenspaces(a), @nuga.validations.QuadraticChecks.standardEigenspaceError, ...
                1, 'Standard Eigenspaces', 'structure + residual');
        end

        function runInvariantEigenspacesBenchmark(obj)
            %RUNINVARIANTEIGENSPACESBENCHMARK getInvariantEigenspaces: structure + invariance.
            sp = obj.Space;
            obj.eigen(@(a) sp.getInvariantEigenspaces(a), @nuga.validations.QuadraticChecks.generalizedEigenspaceError, ...
                2, 'Invariant Eigenspaces', 'structure + invariance');
        end

        function runGeneralizedEigenspacesBenchmark(obj)
            %RUNGENERALIZEDEIGENSPACESBENCHMARK getGeneralizedEigenspaces: structure + invariance.
            sp = obj.Space;
            obj.eigen(@(a) sp.getGeneralizedEigenspaces(a), @nuga.validations.QuadraticChecks.generalizedEigenspaceError, ...
                2, 'Generalized Eigenspaces', 'structure + invariance');
        end
    end

    % ============================================================================= accessors
    methods
        function runMetricCoordinateTransformBenchmark(obj)
            %RUNMETRICCOORDINATETRANSFORMBENCHMARK L'L = M; [] (None) if not positive definite.
            F = @nuga.validations.WittSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            lt = obj.Space.getMetricCoordinateTransform();
            if obj.Space.IsPositiveDefinite
                if isempty(lt) || ~isequal(size(lt), [obj.N, obj.N])
                    err = 1.0;
                else
                    lt = double(lt);
                    err = F(lt.' * lt - obj.M) / max(1.0, F(obj.M));
                end
            else
                err = double(~isempty(lt));
            end
            s.add(err);
            obj.printResults('Metric Coordinate Transform (LᵀL = M; null if not positive definite)', s);
        end

        function runMetricMatrixAccessorConsistencyBenchmark(obj)
            %RUNMETRICMATRIXACCESSORCONSISTENCYBENCHMARK Accessor copies; the inverse equals M.
            F = @nuga.validations.WittSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            sp = obj.Space;
            mi = double(sp.getMetricMatrixInverse());
            err = F(double(sp.getMetricMatrix()) - sp.MetricMatrix);
            err = err + F(mi - sp.MetricMatrixInverse);
            err = err + F(mi - sp.MetricMatrix);
            s.add(err);
            obj.printResults('Metric Matrix Accessor Consistency', s);
        end

        function runInversePseudoscalarWeightBenchmark(obj)
            %RUNINVERSEPSEUDOSCALARWEIGHTBENCHMARK Inverse pseudoscalar weight vs +-1/det M.
            s = nuga.validations.DataStatistics();
            weight = obj.Space.inversePseudoscalarWeight();
            dd = obj.Space.MetricMatrixDeterminant;
            value = dd(3);
            if value ~= 0.0
                detInv = 1.0 / value;
            else
                detInv = Inf;
            end
            if nuga.kernels.Utils.reverseIsNegativeOfGrade(obj.N)
                expected = -detInv;
            else
                expected = detInv;
            end
            if isinf(expected)
                s.add(0.0);
            else
                s.add(abs(weight - expected));
            end
            obj.printResults('Inverse Pseudoscalar Weight', s);
        end

        function runSameMetricDifferentMetricsBenchmark(obj)
            %RUNSAMEMETRICDIFFERENTMETRICSBENCHMARK Rejects another signature, accepts a rebuilt copy.
            s = nuga.validations.DataStatistics();
            p = obj.Space.PositiveDimensions;
            q = obj.Space.NegativeDimensions;
            if p > 0
                other = nuga.WittQuadraticSpace.witt(p - 1, q + 1);
            else
                other = nuga.WittQuadraticSpace.witt(p + 1, q - 1);
            end
            err = double(obj.Space.isSameMetric(other));
            err = err + double(~obj.Space.isSameMetric(nuga.WittQuadraticSpace.witt(p, q)));
            s.add(err);
            obj.printResults('IsSameMetric (rejects same-dimension other signature, accepts rebuilt copy)', s);
        end
    end

    % ============================================================================= bivectors
    methods
        function runBivectorFromCoefficientsMatrixBenchmark(obj)
            %RUNBIVECTORFROMCOEFFICIENTSMATRIXBENCHMARK bivectorFromCoefficientsMatrix round trip.
            F = @nuga.validations.WittSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                biv = obj.randomBivector();
                biv2 = obj.Space.bivectorFromCoefficientsMatrix(biv.CoefficientsMatrix);
                s.add(F(biv.CoefficientsMatrix - biv2.CoefficientsMatrix));
            end
            obj.printResults('Bivector From Coefficients Matrix Roundtrip', s);
        end

        function runBivectorFromIsometryGeneratorMatrixBenchmark(obj)
            %RUNBIVECTORFROMISOMETRYGENERATORMATRIXBENCHMARK bivectorFromIsometryGeneratorMatrix round trip.
            F = @nuga.validations.WittSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                biv = obj.randomBivector();
                biv2 = obj.Space.bivectorFromIsometryGeneratorMatrix(biv.getIsometryGeneratorMatrix());
                s.add(F(biv.CoefficientsMatrix - biv2.CoefficientsMatrix));
            end
            obj.printResults('Bivector From Isometry Generator Matrix Roundtrip', s);
        end

        function runBivectorFromOuterProductBenchmark(obj)
            %RUNBIVECTORFROMOUTERPRODUCTBENCHMARK bivectorFromOuterProduct(u, v) = u v' - v u'.
            F = @nuga.validations.WittSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                u = obj.rv();
                v = obj.rv();
                biv = obj.Space.bivectorFromOuterProduct(u, v);
                s.add(F(biv.CoefficientsMatrix - (u * v.' - v * u.')));
            end
            obj.printResults('Bivector From Outer Product', s);
        end

        function runBivectorFromSubspaceBenchmark(obj)
            %RUNBIVECTORFROMSUBSPACEBENCHMARK bivectorFromSubspace = w (u v' - v u').
            F = @nuga.validations.WittSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                sub = obj.Space.randomBivectorSubspace(obj.Random.Generator);
                biv = obj.Space.bivectorFromSubspace(sub);
                u = sub.BasisMatrix(:, 1);
                v = sub.BasisMatrix(:, 2);
                s.add(F(biv.CoefficientsMatrix - (u * v.' - v * u.') * sub.Weight));
            end
            obj.printResults('Bivector From Subspace', s);
        end

        function runBivectorFromSubspaceSumBenchmark(obj)
            %RUNBIVECTORFROMSUBSPACESUMBENCHMARK bivectorFromSubspaceSum = sum of the bivectors.
            F = @nuga.validations.WittSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            g = obj.Random.Generator;
            for t = 1:obj.Trials
                s1 = obj.Space.randomBivectorSubspace(g);
                s2 = obj.Space.randomBivectorSubspace(g);
                biv = obj.Space.bivectorFromSubspaceSum({s1, s2});
                b1 = obj.Space.bivectorFromSubspace(s1);
                b2 = obj.Space.bivectorFromSubspace(s2);
                s.add(F(biv.CoefficientsMatrix - (b1.CoefficientsMatrix + b2.CoefficientsMatrix)));
            end
            obj.printResults('Bivector From Subspace Sum', s);
        end
    end

    % ================================================================================== misc
    methods
        function runStorageKindBenchmark(obj)
            %RUNSTORAGEKINDBENCHMARK MetricMatrixKind is WITT.
            s = nuga.validations.DataStatistics();
            s.add(double(obj.Space.MetricMatrixKind ~= nuga.QuadraticSpaceMetricMatrixKind.WITT));
            obj.printResults('Storage Kind Is Witt', s);
        end

        function runWittSpecificPropertiesBenchmark(obj)
            %RUNWITTSPECIFICPROPERTIESBENCHMARK Witt counters for every signature.
            s = nuga.validations.DataStatistics();
            sp = obj.Space;
            p = sp.PositiveDimensions;
            q = sp.NegativeDimensions;
            err = 0.0;
            err = err + double(p < 0 || q < 0 || p + q == 0);
            err = err + double(obj.N ~= p + q);
            err = err + double(sp.NullPairCount ~= min(p, q));
            err = err + double(sp.TailDimensions ~= abs(p - q));
            err = err + double(sp.EuclideanDimensions ~= abs(p - q));
            if p >= q
                tail = 1.0;
            else
                tail = -1.0;
            end
            err = err + double(sp.TailSign ~= tail);
            err = err + double(sp.MetricRank ~= obj.N);
            err = err + double(sp.MetricEntryScale ~= 1.0);
            try
                c = sp.toCanonicalSpace();
                d = double(c.getMetricMatrixDiagonal());
                err = err + double(sum(d == 1.0) ~= p);
                err = err + double(sum(d == -1.0) ~= q);
            catch
                err = err + 1.0;
            end
            s.add(err);
            obj.printResults('Witt-Specific Properties (counters for every signature)', s);
        end

        function runFactoryMethodsBenchmark(obj)
            %RUNFACTORYMETHODSBENCHMARK euclidean / minkowski / witt factories.
            F = @nuga.validations.WittSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            sp = obj.Space;
            dim = obj.N;
            err = 0.0;
            e = nuga.WittQuadraticSpace.euclidean(dim);
            err = err + double(e.Dimensions ~= dim || e.PositiveDimensions ~= dim || e.NegativeDimensions ~= 0);
            err = err + double(~e.IsEuclidean || e.NullPairCount ~= 0);
            eTol = nuga.WittQuadraticSpace.euclidean(dim, sp.Tolerances);
            err = err + double(eTol.Dimensions ~= dim || ~eTol.isSameMetric(e));
            if dim >= 2
                m = nuga.WittQuadraticSpace.minkowski(dim);
                err = err + double(m.Dimensions ~= dim || m.PositiveDimensions ~= dim - 1 || m.NegativeDimensions ~= 1);
                err = err + double(m.NullPairCount ~= 1 || m.IsEuclidean || m.IsDefinite);
                mc = m.toCanonicalSpace();
                d = double(mc.getMetricMatrixDiagonal());
                err = err + double(sum(d == 1.0) ~= dim - 1 || sum(d == -1.0) ~= 1);
                mTol = nuga.WittQuadraticSpace.minkowski(dim, sp.Tolerances);
                err = err + double(~mTol.isSameMetric(m));
            end
            w = nuga.WittQuadraticSpace.witt(sp.PositiveDimensions, sp.NegativeDimensions);
            err = err + double(w.Dimensions ~= dim || ~w.isSameMetric(sp));
            err = err + double(F(w.MetricMatrix - sp.MetricMatrix) ~= 0.0);
            s.add(err);
            obj.printResults('Factory Methods', s);
        end

        function runKernelDeterminismBenchmark(obj)
            %RUNKERNELDETERMINISMBENCHMARK Bit mismatches vs the documented lane order.
            chk = nuga.validations.QuadraticChecks();
            s = nuga.validations.DataStatistics();
            applyMetric = @(x) obj.applyReferenceMetric(x);
            for t = 1:obj.Trials
                s.add(chk.kernelDeterminismMismatches(obj.Space, applyMetric, obj.Random));
            end
            obj.printResults('Kernel Determinism (bit mismatches vs documented lane order)', s);
        end

        function runRepresentationConsistencyBenchmark(obj)
            %RUNREPRESENTATIONCONSISTENCYBENCHMARK Witt vs its Sylvester equivalent (and Canonical without null pairs).
            B = @nuga.validations.CanonicalSpaceAccuracyEvaluator.bitMismatches;
            R = @nuga.validations.WittSpaceAccuracyEvaluator.relative;
            chk = nuga.validations.QuadraticChecks();
            sp = obj.Space;
            ref = obj.Reference;
            n = obj.N;
            sylvester = sp.toSylvesterSpace();
            r = min(sp.PositiveDimensions, sp.NegativeDimensions);
            canonical = [];
            if r == 0
                if sp.PositiveDimensions > 0
                    canonical = nuga.CanonicalQuadraticSpace.euclidean(n);
                else
                    canonical = nuga.CanonicalQuadraticSpace.antiEuclidean(n);
                end
            end
            devS = nuga.validations.DataStatistics();
            decS = nuga.validations.DataStatistics();
            bitS = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                try
                    [~, l] = chk.randomGenerator(ref, obj.Random, 0.5);
                    rr = chk.referenceExp(l);
                    dev = R(sp.similitudeFromBivectorIsometryGeneratorMatrix(l).getSimilarityMatrix(), ...
                        sylvester.similitudeFromBivectorIsometryGeneratorMatrix(l).getSimilarityMatrix());
                    dev = dev + R(sp.similitudeFromIsometryMatrix(rr, 1.0).getSimilarityMatrix(), ...
                        sylvester.similitudeFromIsometryMatrix(rr, 1.0).getSimilarityMatrix());
                    dev = dev + R(sp.bivectorIsometryGeneratorMatrixFromRotorMatrix(rr), ...
                        sylvester.bivectorIsometryGeneratorMatrixFromRotorMatrix(rr));
                    devS.add(dev);
                    dec = 0.0;
                    reflection = chk.referenceReflection(ref, chk.randomNonNullNormal(ref, obj.Random, 0.25));
                    dec = dec + double(sp.isBivectorExp(rr) ~= sylvester.isBivectorExp(rr));
                    dec = dec + double(sp.isBivectorExp(reflection) ~= sylvester.isBivectorExp(reflection));
                    if ref.PositiveCount > 0 && ref.NegativeCount > 0
                        flip = chk.positiveNegativeFlipIsometry(ref, obj.Random);
                        dec = dec + double(sp.isBivectorExp(flip) ~= sylvester.isBivectorExp(flip));
                    end
                    decS.add(dec);
                    if ~isempty(canonical)
                        bits = 0.0;
                        u = chk.randomWideRangeArray(obj.Random, n);
                        v = chk.randomWideRangeArray(obj.Random, n);
                        bits = bits + double(sp.innerProduct(u, v) ~= canonical.innerProduct(u, v));
                        basis = obj.rm(n, min(n, 4));
                        bits = bits + B(sp.getMetricGramMatrix(basis), canonical.getMetricGramMatrix(basis));
                        bits = bits + B(sp.similitudeFromBivectorIsometryGeneratorMatrix(l).ReflectionVectorsMatrix, ...
                            canonical.similitudeFromBivectorIsometryGeneratorMatrix(l).ReflectionVectorsMatrix);
                        perturbed = l + 1e-3 * obj.rm(n, n);
                        bits = bits + B(sp.bivectorCoefficientsFromIsometryGeneratorMatrix(perturbed), ...
                            canonical.bivectorCoefficientsFromIsometryGeneratorMatrix(perturbed));
                        bitS.add(bits);
                    end
                catch
                    devS.add(10.0);
                    decS.add(10.0);
                    if ~isempty(canonical)
                        bitS.add(10.0);
                    end
                end
            end
            obj.printResults('Witt vs Sylvester equivalent (exp / factorisation / log, relative)', devS);
            obj.printResults('Witt vs Sylvester equivalent (IsBivectorExp disagreements)', decS);
            if ~isempty(canonical)
                obj.printResults('Witt without null pairs vs Canonical (bit mismatches)', bitS);
            end
        end
    end

    % ============================== benchmarks shared verbatim with CanonicalSpaceAccuracyEvaluator
    %   Python binds these functions of CanonicalSpaceAccuracyEvaluator to this class; here each calls the
    %   canonical Static Hidden body <name>On(obj), which reaches the members of this object.
    methods
        function runBasisVectorBenchmark(obj)
            %RUNBASISVECTORBENCHMARK Basis Vector Structure.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runBasisVectorBenchmarkOn(obj);
        end

        function runMetricWeightedVectorBenchmark(obj)
            %RUNMETRICWEIGHTEDVECTORBENCHMARK Metric-Weighted Vector.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runMetricWeightedVectorBenchmarkOn(obj);
        end

        function runAntiIsometryMapRobustnessBenchmark(obj)
            %RUNANTIISOMETRYMAPROBUSTNESSBENCHMARK Anti-Isometry Robustness (exception rate).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runAntiIsometryMapRobustnessBenchmarkOn(obj);
        end

        function runSimilarityMapRatioRobustnessBenchmark(obj)
            %RUNSIMILARITYMAPRATIOROBUSTNESSBENCHMARK Similarity Map Ratio (NaN rate).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runSimilarityMapRatioRobustnessBenchmarkOn(obj);
        end

        function runScalarAndPseudoscalarBenchmark(obj)
            %RUNSCALARANDPSEUDOSCALARBENCHMARK Scalar & Pseudoscalar Construction.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runScalarAndPseudoscalarBenchmarkOn(obj);
        end

        function runIdentitySimilitudeBenchmark(obj)
            %RUNIDENTITYSIMILITUDEBENCHMARK Identity Similitude.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runIdentitySimilitudeBenchmarkOn(obj);
        end

        function runGaTextAndLatexBenchmark(obj)
            %RUNGATEXTANDLATEXBENCHMARK ToGaText / ToGaLaTeX.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runGaTextAndLatexBenchmarkOn(obj);
        end

        function runSameMetricBenchmark(obj)
            %RUNSAMEMETRICBENCHMARK Same-Metric Reflexivity.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runSameMetricBenchmarkOn(obj);
        end

        function runTolerancesValidityBenchmark(obj)
            %RUNTOLERANCESVALIDITYBENCHMARK Tolerances Validity.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runTolerancesValidityBenchmarkOn(obj);
        end

        function runDerivedPropertiesBenchmark(obj)
            %RUNDERIVEDPROPERTIESBENCHMARK Derived Boolean Properties.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runDerivedPropertiesBenchmarkOn(obj);
        end

        function runBasisColumnVectorsBenchmark(obj)
            %RUNBASISCOLUMNVECTORSBENCHMARK Basis Column Vectors Structure.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runBasisColumnVectorsBenchmarkOn(obj);
        end

        function runConcatenateBasesBenchmark(obj)
            %RUNCONCATENATEBASESBENCHMARK Concatenate Bases.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runConcatenateBasesBenchmarkOn(obj);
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

        function runSubspaceAndVectorBenchmark(obj)
            %RUNSUBSPACEANDVECTORBENCHMARK Subspace & Vector Construction.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runSubspaceAndVectorBenchmarkOn(obj);
        end

        function runHyperplaneFromEuclideanNormalBenchmark(obj)
            %RUNHYPERPLANEFROMEUCLIDEANNORMALBENCHMARK Hyperplane From Euclidean Normal.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runHyperplaneFromEuclideanNormalBenchmarkOn(obj);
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

        function runVectorFromDoubleArrayBenchmark(obj)
            %RUNVECTORFROMDOUBLEARRAYBENCHMARK Vector From Double Array.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runVectorFromDoubleArrayBenchmarkOn(obj);
        end

        function runBasisSubspaceParamsBenchmark(obj)
            %RUNBASISSUBSPACEPARAMSBENCHMARK Basis Subspace From Indices.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runBasisSubspaceParamsBenchmarkOn(obj);
        end

        function runInputValidationContractsBenchmark(obj)
            %RUNINPUTVALIDATIONCONTRACTSBENCHMARK Input Validation Contracts (unmet expectations).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runInputValidationContractsBenchmarkOn(obj);
        end

        function runStoragePathConsistencyBenchmark(obj)
            %RUNSTORAGEPATHCONSISTENCYBENCHMARK Storage Paths: dense vs sparse.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runStoragePathConsistencyBenchmarkOn(obj);
        end

        function runPlaneExponentialBranchesBenchmark(obj)
            %RUNPLANEEXPONENTIALBRANCHESBENCHMARK Similitude From Bivector, every PlaneExponential branch.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runPlaneExponentialBranchesBenchmarkOn(obj);
        end

        function runBivectorGeneratorConversionBenchmark(obj)
            %RUNBIVECTORGENERATORCONVERSIONBENCHMARK Bivector <-> Generator Conversion.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runBivectorGeneratorConversionBenchmarkOn(obj);
        end

        function runExpImageDecisionBenchmark(obj)
            %RUNEXPIMAGEDECISIONBENCHMARK IsBivectorExp decisions.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runExpImageDecisionBenchmarkOn(obj);
        end
    end

    % ================================================================================= static
    methods (Static)
        function results = runFullBenchmarks(dimensionsList, trials, seed, verbose, minDimensions, maxDimensions)
            %RUNFULLBENCHMARKS Every Witt test space of every dimension; returns the results (cell).
            %   runFullBenchmarks(dimensionsList = [] (minDimensions:maxDimensions), trials = 1000,
            %   seed = 42, verbose = true, minDimensions = 2, maxDimensions = 12)
            if nargin < 2 || isempty(trials), trials = 1000; end
            if nargin < 3 || isempty(seed), seed = 42; end
            if nargin < 4 || isempty(verbose), verbose = true; end
            if nargin < 5 || isempty(minDimensions), minDimensions = 2; end
            if nargin < 6 || isempty(maxDimensions), maxDimensions = 12; end
            if nargin < 1 || isempty(dimensionsList)
                dims = minDimensions:maxDimensions;
            else
                dims = double(dimensionsList(:).');
            end
            results = {};
            for n = dims
                configs = nuga.validations.WittEvaluatorBase.getSpaces(n, n);
                for c = 1:numel(configs)
                    ev = nuga.validations.WittSpaceAccuracyEvaluator(configs(c).Space, configs(c).Name, trials, seed, verbose);
                    results = [results, ev.runFullBenchmark()]; %#ok<AGROW>
                end
            end
        end
    end

    methods (Static, Hidden)
        function x = fro(a)
            %FRO Frobenius norm, Python _fro.
            x = norm(double(a), 'fro');
        end

        function x = relative(actual, expected)
            %RELATIVE ||actual - expected||_F / max(1, ||expected||_F), Python _relative.
            x = norm(double(actual) - double(expected), 'fro') / max(1.0, norm(double(expected), 'fro'));
        end

        function a = altStorage(a)
            %ALTSTORAGE Stand-in for MathNet's sparse storage: a copy of the same dense array (Python _alt_storage).
            a = double(a);
        end
    end
end
