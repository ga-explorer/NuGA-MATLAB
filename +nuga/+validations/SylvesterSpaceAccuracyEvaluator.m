classdef SylvesterSpaceAccuracyEvaluator < nuga.validations.SylvesterEvaluatorBase
    %SYLVESTERSPACEACCURACYEVALUATOR Accuracy benchmarks of nuga.SylvesterQuadraticSpace on one test space.
    %   Port of validations/sylvester_space.py (C# Validations/Spaces/
    %   SylvesterSpaceAccuracyEvaluator.cs). Every error is relative to the exact eigen-data of
    %   the test space (M = Q*diag(lambda)*Q'): reference metric, base-space maps, Sylvester(M)
    %   reconstruction, frame rotation, metric-orthogonal bases, factories, RandomSimilitude.
    %
    %   e = nuga.validations.SylvesterSpaceAccuracyEvaluator(testSpace, trials, seed, verbose)
    %   results = e.runFullBenchmark()
    %   results = nuga.validations.SylvesterSpaceAccuracyEvaluator.runFullBenchmarks(dims, trials, seed, verbose)
    %
    %   Porting notes
    %   - Python reuses the benchmarks whose C# text is identical to
    %     CanonicalSpaceAccuracyEvaluator by binding the canonical functions to this class
    %     (run_x = _Can.run_x, also the helpers _rv, _rm, _defective_map, _random_metric_isometry,
    %     _random_bivector, _eigen). Here each of them is a method that calls the canonical
    %     Static Hidden body nuga.validations.CanonicalSpaceAccuracyEvaluator.<name>On(obj);
    %     the body resolves obj.M, obj.metricReflection, obj.randomNonNullNormal, obj.eigen, ...
    %     on this class, as the bound Python functions do.
    %   - The Python class attribute run_optimal_frame_rotation_via_newton_benchmark (canonical)
    %     is shadowed by the later def in the same class body: the Sylvester version is ported.
    %   - Python property m (the reference metric) is the Dependent property M; module helpers
    %     _fro, _l2 are Static Hidden fro, l2; _TINY is the Constant Tiny.

    properties (Constant, Hidden)
        Tiny = 5e-324
    end

    properties (Dependent)
        M       % the reference metric Q*diag(lambda)*Q' (Python property m)
    end

    methods
        function obj = SylvesterSpaceAccuracyEvaluator(testSpace, trials, seed, verbose)
            %SYLVESTERSPACEACCURACYEVALUATOR Evaluator for one nuga.validations.SylvesterTestSpace.
            if nargin < 2 || isempty(trials), trials = 1000; end
            if nargin < 3 || isempty(seed), seed = 42; end
            if nargin < 4 || isempty(verbose), verbose = false; end
            obj@nuga.validations.SylvesterEvaluatorBase(testSpace, trials, seed, verbose);
        end

        function list = benchmarks(obj)
            %BENCHMARKS The benchmarks in the C# RunFullBenchmark order (cell of function handles).
            list = {
                @() obj.runMetricMatrixReferenceBenchmark(), @() obj.runMetricPropertiesBenchmark(), ...
                @() obj.runMetricMatrixInverseBenchmark(), @() obj.runMetricMatrixDeterminantBenchmark(), ...
                @() obj.runInversePseudoscalarWeightBenchmark(), @() obj.runInnerProductFormulaBenchmark(), ...
                @() obj.runNormSquaredBenchmark(), @() obj.runDistanceSquaredBenchmark(), @() obj.runDistanceNormRelationBenchmark(), ...
                @() obj.runNullVectorDetectionBenchmark(), @() obj.runBasisVectorBenchmark(), @() obj.runBasisColumnVectorsBenchmark(), ...
                @() obj.runConcatenateBasesBenchmark(), @() obj.runMetricWeightedVectorBenchmark(), ...
                @() obj.runMetricWeightedColumnsBenchmark(), @() obj.runMetricGramMatrixBenchmark(), ...
                @() obj.runReciprocalFrameBenchmark(), @() obj.runBaseSpaceMapsBenchmark(), ...
                @() obj.runSylvesterReconstructionBenchmark(), @() obj.runToSylvesterSpaceBenchmark(), ...
                @() obj.runMetricOrthogonalBasisBenchmark(), @() obj.runMetricOrthonormalityBenchmark(), ...
                @() obj.runAlignBasesBenchmark(), @() obj.runIsometryMapBenchmark(), @() obj.runIsometryMapRejectionBenchmark(), ...
                @() obj.runAntiIsometryMapBenchmark(), @() obj.runAntiIsometryMapRobustnessBenchmark(), ...
                @() obj.runSimilarityMapRatioBenchmark(), @() obj.runSimilarityMapRatioRobustnessBenchmark(), ...
                @() obj.runEstimateSimilarityScaleBenchmark(), @() obj.runSimilarityMapDetectionBenchmark(), ...
                @() obj.runExpImageDecisionBenchmark(), @() obj.runOptimalFrameRotationBenchmark(), ...
                @() obj.runOptimalSubspaceRotationBenchmark(), @() obj.runOptimalFrameRotationViaNewtonBenchmark(), ...
                @() obj.runOptimalFrameMapsBenchmark(), @() obj.runScalarAndPseudoscalarBenchmark(), ...
                @() obj.runSubspaceAndVectorBenchmark(), @() obj.runHyperplaneFromEuclideanNormalBenchmark(), ...
                @() obj.runBivectorSubspaceFromMatrixBenchmark(), @() obj.runSimilitudeFromBivectorMatrixBenchmark(), ...
                @() obj.runSimilitudeFromIsometryMatrixBenchmark(), @() obj.runIsometryFactorizationStressBenchmark(), ...
                @() obj.runSimilitudeFromSimilarityMatrixBenchmark(), @() obj.runSimilitudeFromBivectorBenchmark(), ...
                @() obj.runPlaneExponentialBranchesBenchmark(), @() obj.runIdentitySimilitudeBenchmark(), ...
                @() obj.runSimilitudeWithNormalsBenchmark(), @() obj.runRandomSimilitudeBenchmark(), ...
                @() obj.runBivectorFromRotorMatrixRoundtripBenchmark(), @() obj.runBivectorFromRotorSimilitudeBenchmark(), ...
                @() obj.runBivectorGeneratorConversionBenchmark(), @() obj.runStandardEigenspacesBenchmark(), ...
                @() obj.runInvariantEigenspacesBenchmark(), @() obj.runGeneralizedEigenspacesBenchmark(), ...
                @() obj.runMetricCoordinateTransformBenchmark(), @() obj.runGaTextAndLatexBenchmark(), ...
                @() obj.runValidityBenchmark(), @() obj.runMetricMatrixAccessorConsistencyBenchmark(), ...
                @() obj.runSameMetricBenchmark(), @() obj.runSameMetricDifferentMetricsBenchmark(), ...
                @() obj.runZeroSubspacesBenchmark(), @() obj.runBasisSubspacesBenchmark(), ...
                @() obj.runSubspaceFromRowsColumnsEnumerableBenchmark(), @() obj.runSubspaceFromDictionaryBenchmark(), ...
                @() obj.runBivectorAndMultivectorBenchmark(), @() obj.runRandomGeneratorsBenchmark(), ...
                @() obj.runRandomIsometryGeneratorsBenchmark(), @() obj.runStorageKindBenchmark(), ...
                @() obj.runTolerancesValidityBenchmark(), @() obj.runVectorFromDoubleArrayBenchmark(), ...
                @() obj.runBasisSubspaceParamsBenchmark(), @() obj.runDerivedPropertiesBenchmark(), ...
                @() obj.runFactoryMethodsBenchmark(), @() obj.runInputValidationContractsBenchmark(), ...
                @() obj.runKernelDeterminismBenchmark(), @() obj.runStoragePathConsistencyBenchmark()};
        end

        function m = get.M(obj)
            m = obj.ReferenceMetric;
        end
    end

    % ============================================================================== helpers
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

        function e = isometryError(obj, r)
            %ISOMETRYERROR ||R'MR - M||_F / (||M|| max(1, ||R||_F^2)) with the reference metric.
            m = obj.ReferenceMetric;
            F = @nuga.validations.SylvesterSpaceAccuracyEvaluator.fro;
            e = F(r.' * m * r - m) / (obj.MetricNorm * max(1.0, F(r) ^ 2));
        end

        function h = metricReflection(obj, w)
            %METRICREFLECTION I - 2 w (Mw)' / (w'Mw) with the reference metric.
            mw = obj.ReferenceMetric * w;
            h = eye(obj.N) - (2.0 / (w.' * mw)) * (w * mw.');
        end

        function result = metricReflectionProduct(obj, normals)
            %METRICREFLECTIONPRODUCT Product of the reflections in the columns of normals.
            result = eye(obj.N);
            for c = 1:size(normals, 2)
                result = result * obj.metricReflection(normals(:, c));
            end
        end

        function tf = acceptable(obj, w, ratio)
            %ACCEPTABLE |w'Mw| >= ratio ||w|| ||Mw|| and Mw ~= 0.
            mw = obj.ReferenceMetric * w;
            mn = nuga.validations.SylvesterSpaceAccuracyEvaluator.l2(mw);
            tf = abs(w.' * mw) >= ratio * nuga.validations.SylvesterSpaceAccuracyEvaluator.l2(w) * mn && mn > 0.0;
        end

        function w = randomNonNullNormal(obj, ratio)
            %RANDOMNONNULLNORMAL A random normal with |w'Mw| >= ratio ||w|| ||Mw||.
            ts = obj.TestSpace;
            rnd = obj.Random;
            n = obj.N;
            for t = 1:200
                w = rnd.realVector(n);
                if obj.acceptable(w, ratio)
                    return;
                end
            end
            nonRadical = [ts.PositiveIndices(:).', ts.NegativeIndices(:).'];
            if isempty(nonRadical)
                error('nuga:RuntimeError', 'The metric has no non-null direction.');
            end
            for t = 1:200
                q = ts.eigenVector(nonRadical(rnd.next(numel(nonRadical)) + 1));
                noise = rnd.realVector(n);
                w = q + noise * (0.3 / nuga.validations.SylvesterSpaceAccuracyEvaluator.l2(noise));
                if obj.acceptable(w, ratio)
                    return;
                end
            end
            w = ts.eigenVector(nonRadical(rnd.next(numel(nonRadical)) + 1));
            if rnd.next(2) == 0
                w = w * 1.0;
            else
                w = w * -1.0;
            end
        end

        function r = randomProperMetricRotation(obj)
            %RANDOMPROPERMETRICROTATION L^-1 Q L for a random proper rotation Q (positive-definite metrics).
            q = obj.Random.orthogonalMatrix(obj.N);
            if det(q) < 0.0
                q(:, 1) = -q(:, 1);
            end
            ts = obj.TestSpace;
            l = ts.metricSquareRootFactor();
            lInv = ts.Frame * diag(1.0 ./ sqrt(ts.Eigenvalues(:)));
            r = lInv * q * l;
        end

        function b = scaledRandomBivector(obj, scale)
            %SCALEDRANDOMBIVECTOR A random bivector times scale / ||M||.
            b = obj.Space.randomBivector(obj.Random.Generator) * (scale / obj.MetricNorm);
        end

        function e = offDiagonalGramError(obj, w)
            %OFFDIAGONALGRAMERROR ||offdiag(W'MW)||_F / (||M|| ||W||_F^2).
            F = @nuga.validations.SylvesterSpaceAccuracyEvaluator.fro;
            g = w.' * obj.ReferenceMetric * w;
            off = g - diag(diag(g));
            e = F(off) / (obj.MetricNorm * max(F(w) ^ 2, obj.Tiny));
        end

        % ----------------------------------------- helpers shared with the canonical evaluator
        function j = defectiveMap(obj)
            %DEFECTIVEMAP Q J Q' with a 2 x 2 Jordan block at 0.5 (canonical _defective_map).
            j = nuga.validations.CanonicalSpaceAccuracyEvaluator.defectiveMapOn(obj);
        end

        function result = randomMetricIsometry(obj)
            %RANDOMMETRICISOMETRY Product of min(n, 3) metric reflections (canonical _random_metric_isometry).
            result = nuga.validations.CanonicalSpaceAccuracyEvaluator.randomMetricIsometryOn(obj);
        end

        function b = randomBivector(obj)
            %RANDOMBIVECTOR A random bivector of the space (canonical _random_bivector).
            b = nuga.validations.CanonicalSpaceAccuracyEvaluator.randomBivectorOn(obj);
        end

        function eigen(obj, fn, errorFn, expectedDim, title, suffix)
            %EIGEN Eigenspace benchmark on random and defective maps (canonical _eigen).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.eigenOn(obj, fn, errorFn, expectedDim, title, suffix);
        end
    end

    % ============================================================================ metric data
    methods
        function runMetricMatrixReferenceBenchmark(obj)
            %RUNMETRICMATRIXREFERENCEBENCHMARK Metric matrix vs Q*diag(lambda)*Q' (+ symmetry + accessors).
            F = @nuga.validations.SylvesterSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            sp = obj.Space;
            ref = obj.ReferenceMetric;
            n = obj.N;
            m = sp.MetricMatrix;
            if ~isequal(size(m), [n, n])
                err = 1.0;
            else
                err = F(m - ref) / max(F(ref), obj.Tiny);
                err = err + double(~isequal(m, m.'));
                err = err + F(sp.getMetricMatrix() - m);
                dg = sp.getMetricMatrixDiagonal();
                for i = 1:n
                    err = err + abs(dg(i) - m(i, i)) + abs(sp.metricMatrixDiagonalItem(i) - m(i, i));
                    for j = 1:n
                        err = err + abs(sp.metricMatrixItem(i, j) - m(i, j));
                    end
                end
            end
            s.add(err);
            obj.printResults('Metric Matrix vs Q·diag(λ)·Qᵀ (+ symmetry + accessors)', s);
        end

        function runMetricPropertiesBenchmark(obj)
            %RUNMETRICPROPERTIESBENCHMARK Metric flags, rank, kind and entry scale vs the reference.
            s = nuga.validations.DataStatistics();
            sp = obj.Space;
            ref = obj.ReferenceMetric;
            n = obj.N;
            ts = obj.TestSpace;
            tol = 1e-9;
            maxAbs = nuga.kernels.Utils.maxAbs(ref);
            isDiagonal = true;
            for i = 1:n
                for j = 1:n
                    if i ~= j && ~(abs(ref(i, j)) <= tol * maxAbs)
                        isDiagonal = false;
                    end
                end
            end
            hasPattern = false;
            pattern = zeros(1, 0);
            if isDiagonal
                hasPattern = true;
                for i = 1:n
                    d = ref(i, i);
                    if abs(d - 1.0) <= tol
                        pattern(end + 1) = 1; %#ok<AGROW>
                    elseif abs(d + 1.0) <= tol
                        pattern(end + 1) = -1; %#ok<AGROW>
                    elseif abs(d) <= tol
                        pattern(end + 1) = 0; %#ok<AGROW>
                    else
                        hasPattern = false;
                        break;
                    end
                end
            end
            prefixPositive = hasPattern && all(pattern(1:n - 1) == 1);
            isCanonical = hasPattern;
            isMinkowski = hasPattern && prefixPositive && pattern(n) == -1;
            isGalilean = hasPattern && prefixPositive && pattern(n) == 0;
            isEuclidean = hasPattern && all(pattern == 1);
            ev = ts.Eigenvalues(:);
            nz = ev(ev ~= 0.0);
            isUnit = all(abs(abs(nz) - 1.0) <= tol);
            p = ts.PositiveCount;
            q = ts.NegativeCount;
            r = ts.NullCount;
            checks = {
                sp.IsDiagonal, isDiagonal; sp.IsNonDiagonal, ~isDiagonal; sp.IsCanonical, isCanonical;
                sp.IsMinkowski, isMinkowski; sp.IsGalilean, isGalilean; sp.IsEuclidean, isEuclidean;
                sp.IsNonEuclidean, ~isEuclidean; sp.IsUnitScaling, isUnit;
                sp.IsPositiveDefinite, q == 0 && r == 0; sp.IsNegativeDefinite, p == 0 && r == 0;
                sp.IsDefinite, r == 0 && (p == 0 || q == 0); sp.IsPseudoEuclidean, r == 0;
                sp.IsDegenerate, r > 0; sp.MetricRank, p + q;
                sp.MetricMatrixKind, nuga.QuadraticSpaceMetricMatrixKind.SYMMETRIC};
            err = 0.0;
            for c = 1:size(checks, 1)
                err = err + double(~nuga.validations.SylvesterSpaceAccuracyEvaluator.sameValue(checks{c, 1}, checks{c, 2}));
            end
            err = err + abs(sp.MetricEntryScale - maxAbs) / max(maxAbs, obj.Tiny);
            eta = sp.BaseMetricSpace.getMetricMatrixDiagonal();
            err = err + double(sum(eta > 0.0) ~= p);
            err = err + double(sum(eta < 0.0) ~= q);
            err = err + double(sum(eta == 0.0) ~= r);
            err = err + double(sp.BaseMetricSpace.Dimensions ~= n);
            s.add(err);
            obj.printResults('Metric Properties Consistency (mismatches)', s);
        end

        function runMetricMatrixInverseBenchmark(obj)
            %RUNMETRICMATRIXINVERSEBENCHMARK Inverse vs reference + Penrose conditions (relative).
            F = @nuga.validations.SylvesterSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            m = obj.Space.MetricMatrix;
            p = obj.Space.MetricMatrixInverse;
            ref = obj.TestSpace.ReferenceMetricInverse;
            mn = max(F(m), obj.Tiny);
            pn = max(F(p), obj.Tiny);
            err = F(p - ref) / max(F(ref), obj.Tiny);
            mp = m * p;
            pm = p * m;
            err = err + F(mp * m - m) / (mn * mn * pn) + F(pm * p - p) / (pn * pn * mn);
            err = err + F(mp - mp.') / (mn * pn) + F(pm - pm.') / (mn * pn);
            s.add(err);
            obj.printResults('Metric Matrix Inverse (vs reference + Penrose conditions, relative)', s);
        end

        function runMetricMatrixDeterminantBenchmark(obj)
            %RUNMETRICMATRIXDETERMINANTBENCHMARK Determinant data vs the product of the eigenvalues.
            s = nuga.validations.DataStatistics();
            ts = obj.TestSpace;
            dd = obj.Space.MetricMatrixDeterminant;
            logAbs = dd(2);
            value = dd(3);
            if value ~= 0.0
                valueInverse = 1.0 / value;
            else
                valueInverse = Inf;
            end
            if ts.NullCount == 0
                refLog = sum(log(abs(ts.Eigenvalues(:))));
                if mod(ts.NegativeCount, 2) == 0
                    refSign = 1;
                else
                    refSign = -1;
                end
                err = abs(logAbs - refLog) + double(sign(value) ~= refSign) + abs(value * valueInverse - 1.0);
            else
                err = double(value ~= 0.0) + double(~isinf(valueInverse));
            end
            s.add(err);
            obj.printResults('Metric Determinant Data (vs Π λ)', s);
        end

        function runInversePseudoscalarWeightBenchmark(obj)
            %RUNINVERSEPSEUDOSCALARWEIGHTBENCHMARK Inverse pseudoscalar weight vs +-1/prod(lambda) (relative).
            if obj.Space.IsDegenerate
                return;
            end
            s = nuga.validations.DataStatistics();
            prodValue = 1.0;
            ev = obj.TestSpace.Eigenvalues;
            for i = 1:numel(ev)
                prodValue = prodValue * ev(i);
            end
            detInv = 1.0 / prodValue;
            if nuga.kernels.Utils.reverseIsNegativeOfGrade(obj.N)
                expected = -detInv;
            else
                expected = detInv;
            end
            s.add(abs(obj.Space.inversePseudoscalarWeight() - expected) / max(abs(expected), obj.Tiny));
            obj.printResults('Inverse Pseudoscalar Weight (relative)', s);
        end

        function runInnerProductFormulaBenchmark(obj)
            %RUNINNERPRODUCTFORMULABENCHMARK u'Mv (relative).
            L = @nuga.validations.SylvesterSpaceAccuracyEvaluator.l2;
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                u = obj.rv();
                v = obj.rv();
                expected = u.' * (obj.M * v);
                s.add(abs(obj.Space.innerProduct(u, v) - expected) / (obj.MetricNorm * L(u) * L(v)));
            end
            obj.printResults('Inner Product Formula (relative)', s);
        end

        function runNormSquaredBenchmark(obj)
            %RUNNORMSQUAREDBENCHMARK normSquared(v) vs innerProduct(v, v) (relative).
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                v = obj.rv();
                s.add(abs(obj.Space.normSquared(v) - obj.Space.innerProduct(v, v)) / (obj.MetricNorm * (v.' * v)));
            end
            obj.printResults('Norm Squared Consistency (relative)', s);
        end

        function runDistanceSquaredBenchmark(obj)
            %RUNDISTANCESQUAREDBENCHMARK distanceSquared(u, v) vs d'Md (relative).
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                u = obj.rv();
                v = obj.rv();
                d = u - v;
                expected = d.' * (obj.M * d);
                s.add(abs(obj.Space.distanceSquared(u, v) - expected) / (obj.MetricNorm * max(d.' * d, obj.Tiny)));
            end
            obj.printResults('Distance Squared Formula (relative)', s);
        end

        function runNullVectorDetectionBenchmark(obj)
            %RUNNULLVECTORDETECTIONBENCHMARK Wrong isNullVector decisions per trial.
            L = @nuga.validations.SylvesterSpaceAccuracyEvaluator.l2;
            s = nuga.validations.DataStatistics();
            sp = obj.Space;
            ts = obj.TestSpace;
            n = obj.N;
            zeroTol = sp.Tolerances.Zero;
            equivalence = sp.Tolerances.Equivalence;
            ev = ts.Eigenvalues;
            [~, dominant] = max(abs(ev(:)));
            light = ts.lightLikeVector();
            off = ts.lightLikeVector(1.01);
            for t = 1:obj.Trials
                m = double(~sp.isNullVector(zeros(n, 1)));
                v = obj.rv();
                m = m + double(~sp.isNullVector(v / L(v) * (0.5 * zeroTol)));
                if ev(dominant) ~= 0.0
                    m = m + double(sp.isNullVector(ts.eigenVector(dominant) * (2.0 * zeroTol)));
                end
                nullIdx = ts.NullIndices;
                for r = nullIdx(:).'
                    m = m + double(~sp.isNullVector(ts.eigenVector(r)));
                end
                if ~isempty(light) && ~isempty(off)
                    m = m + double(~sp.isNullVector(light));
                    m = m + double(sp.isNullVector(off));
                end
                e = v.' * v;
                expected = e <= zeroTol * zeroTol || abs(sp.normSquared(v)) <= equivalence * sp.MetricEntryScale * e;
                m = m + double(sp.isNullVector(v) ~= expected);
                s.add(m);
            end
            obj.printResults('Null Vector Detection (wrong decisions per trial)', s);
        end

        function runMetricWeightedVectorBenchmark(obj)
            %RUNMETRICWEIGHTEDVECTORBENCHMARK getMetricWeightedVector(v) vs Mv (relative).
            L = @nuga.validations.SylvesterSpaceAccuracyEvaluator.l2;
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                v = obj.rv();
                s.add(L(obj.Space.getMetricWeightedVector(v) - obj.M * v) / (obj.MetricNorm * L(v)));
            end
            obj.printResults('Metric-Weighted Vector (relative)', s);
        end

        function runMetricWeightedColumnsBenchmark(obj)
            %RUNMETRICWEIGHTEDCOLUMNSBENCHMARK getMetricWeightedColumnVectors(B) vs MB (relative).
            F = @nuga.validations.SylvesterSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            cols = min(obj.N, 5);
            for t = 1:obj.Trials
                b = obj.rm(obj.N, cols);
                s.add(F(obj.Space.getMetricWeightedColumnVectors(b) - obj.M * b) / (obj.MetricNorm * F(b)));
            end
            obj.printResults('Metric-Weighted Columns (relative)', s);
        end

        function runMetricGramMatrixBenchmark(obj)
            %RUNMETRICGRAMMATRIXBENCHMARK getMetricGramMatrix(B) vs B'MB (relative + exact symmetry).
            F = @nuga.validations.SylvesterSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            cols = min(obj.N, 4);
            for t = 1:obj.Trials
                b = obj.rm(obj.N, cols);
                g = obj.Space.getMetricGramMatrix(b);
                err = F(g - b.' * obj.M * b) / (obj.MetricNorm * F(b) ^ 2);
                err = err + double(F(g - g.') ~= 0.0);
                s.add(err);
            end
            obj.printResults('Metric Gram Matrix (relative + exact symmetry)', s);
        end

        function runReciprocalFrameBenchmark(obj)
            %RUNRECIPROCALFRAMEBENCHMARK A'M rec(A) = I relative to cond(G).
            if obj.Space.IsDegenerate
                return;
            end
            F = @nuga.validations.SylvesterSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            cols = min(obj.N, 4);
            for t = 1:obj.Trials
                a = obj.rm(obj.N, cols);
                gram = a.' * obj.M * a;
                conditioning = max(1.0, cond(gram));
                rec = obj.Space.getReciprocalFrame(a);
                s.add(F(a.' * obj.M * rec - eye(cols)) / conditioning);
            end
            obj.printResults('Reciprocal Frame (relative to κ(G))', s);
        end
    end

    % ========================================================================= Sylvester maps
    methods
        function runBaseSpaceMapsBenchmark(obj)
            %RUNBASESPACEMAPSBENCHMARK Base-space round trips, inner product, bilinear forms, generators.
            F = @nuga.validations.SylvesterSpaceAccuracyEvaluator.fro;
            L = @nuga.validations.SylvesterSpaceAccuracyEvaluator.l2;
            s = nuga.validations.DataStatistics();
            sp = obj.Space;
            n = obj.N;
            ref = obj.ReferenceMetric;
            eta = double(sp.BaseMetricSpace.getMetricMatrixDiagonal());
            etaM = diag(eta);
            cnd = max(1.0, obj.TestSpace.BaseMapConditionSquared);
            for t = 1:obj.Trials
                u = obj.rv();
                v = obj.rv();
                err = L(sp.mapVectorFromBaseSpace(sp.mapVectorToBaseSpace(v)) - v) / (L(v) * cnd);
                tu = sp.mapVectorToBaseSpace(u);
                tv = sp.mapVectorToBaseSpace(v);
                baseInner = 0.0;
                for i = 1:n
                    baseInner = baseInner + eta(i) * tu(i) * tv(i);
                end
                err = err + abs(sp.innerProduct(u, v) - baseInner) / (obj.MetricNorm * L(u) * L(v) * cnd);
                err = err + F(sp.mapBilinearFormToBaseSpace(sp.MetricMatrix) - etaM) / (sqrt(n) * cnd);
                err = err + F(sp.mapBilinearFormFromBaseSpace(etaM) - ref) / (F(ref) * cnd);
                a = obj.rm(n, n);
                err = err + F(sp.mapOperatorFromBaseSpace(sp.mapOperatorToBaseSpace(a)) - a) / (F(a) * cnd);
                c = sp.randomBivector(obj.Random.Generator).CoefficientsMatrix;
                err = err + F(sp.mapBivectorFromBaseSpace(sp.mapBivectorToBaseSpace(c)) - c) / (F(c) * cnd);
                baseGen = sp.mapBivectorToBaseSpace(c) * etaM;
                mappedGen = sp.mapOperatorToBaseSpace(c * ref);
                err = err + F(mappedGen - baseGen) / (max(F(baseGen), F(c) * obj.MetricNorm) * cnd);
                err = err + L(sp.mapToDiagonal(v) - sp.mapVectorToBaseSpace(v));
                err = err + L(sp.mapFromDiagonal(v) - sp.mapVectorFromBaseSpace(v));
                s.add(err);
            end
            obj.printResults('Base-Space Maps (round trips, inner product, bilinear forms, generators)', s);
        end

        function runSylvesterReconstructionBenchmark(obj)
            %RUNSYLVESTERRECONSTRUCTIONBENCHMARK Sylvester(M) rebuilds the same metric and signature.
            F = @nuga.validations.SylvesterSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            sp = obj.Space;
            ts = obj.TestSpace;
            err = 0.0;
            try
                rebuilt = nuga.SylvesterQuadraticSpace.sylvester(sp.getMetricMatrix());
                err = err + double(~rebuilt.isSameMetric(sp));
                err = err + double(~sp.isSameMetric(rebuilt));
                err = err + F(rebuilt.MetricMatrix - sp.MetricMatrix) / max(F(sp.MetricMatrix), obj.Tiny);
                eta = rebuilt.BaseMetricSpace.getMetricMatrixDiagonal();
                err = err + double(sum(eta > 0.0) ~= ts.PositiveCount);
                err = err + double(sum(eta < 0.0) ~= ts.NegativeCount);
                err = err + double(sum(eta == 0.0) ~= ts.NullCount);
                pairs = {rebuilt.IsPositiveDefinite, sp.IsPositiveDefinite; rebuilt.IsNegativeDefinite, sp.IsNegativeDefinite;
                    rebuilt.IsDegenerate, sp.IsDegenerate; rebuilt.IsEuclidean, sp.IsEuclidean};
                for c = 1:size(pairs, 1)
                    err = err + double(pairs{c, 1} ~= pairs{c, 2});
                end
            catch
                err = err + 10.0;
            end
            s.add(err);
            obj.printResults('Sylvester(M) Reconstruction of the Same Metric', s);
        end

        function runToSylvesterSpaceBenchmark(obj)
            %RUNTOSYLVESTERSPACEBENCHMARK toSylvesterSpace() is the space; toSylvesterSpace(U) has M' = U M U'.
            F = @nuga.validations.SylvesterSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            sp = obj.Space;
            for t = 1:obj.Trials
                err = double(sp.toSylvesterSpace() ~= sp);
                try
                    u = obj.Random.orthogonalMatrix(obj.N);
                    rotated = sp.toSylvesterSpace(u);
                    expected = u * obj.ReferenceMetric * u.';
                    err = err + F(rotated.MetricMatrix - expected) / max(F(expected), obj.Tiny);
                    err = err + double(rotated.MetricRank ~= sp.MetricRank);
                    err = err + double(rotated.IsPositiveDefinite ~= sp.IsPositiveDefinite);
                catch
                    err = err + 10.0;
                end
                s.add(err);
            end
            obj.printResults('ToSylvesterSpace (identity + rotated frame M'' = U·M·Uᵀ)', s);
        end

        function runMetricOrthogonalBasisBenchmark(obj)
            %RUNMETRICORTHOGONALBASISBENCHMARK EVD and MGS metric-orthogonal bases: diagonal Gram + same span.
            evd = nuga.validations.DataStatistics();
            mgs = nuga.validations.DataStatistics();
            exc = nuga.validations.DataStatistics();
            mgsTested = 0;
            k = min(obj.N, 3);
            for t = 1:obj.Trials
                b = obj.rm(obj.N, k);
                projector = b * nuga.kernels.Utils.pinv(b);
                try
                    w = obj.Space.getMetricOrthogonalBasis(b);
                    evd.add(obj.offDiagonalGramError(w) + nuga.validations.SylvesterSpaceAccuracyEvaluator.spanResidual(projector, w));
                catch
                    evd.add(10.0);
                end
                try
                    w = obj.Space.getMetricOrthogonalBasisViaMgs(b);
                    mgs.add(obj.offDiagonalGramError(w) + nuga.validations.SylvesterSpaceAccuracyEvaluator.spanResidual(projector, w));
                    exc.add(0.0);
                    mgsTested = mgsTested + 1;
                catch ME
                    if ismember(ME.identifier, nuga.validations.GrassmannChecks.INVALID_OPERATION_EXCEPTION)   % Python except RuntimeError
                        exc.add(double(obj.Space.IsDefinite));
                    else
                        mgs.add(10.0);
                        exc.add(1.0);
                        mgsTested = mgsTested + 1;
                    end
                end
            end
            obj.printResults('GetMetricOrthogonalBasis (diagonal Gram + same span)', evd);
            if mgsTested > 0
                obj.printResults('GetMetricOrthogonalBasisViaMgs (diagonal Gram + same span)', mgs);
            end
            obj.printResults('GetMetricOrthogonalBasisViaMgs (unexpected exception rate)', exc);
        end

        function runMetricOrthonormalityBenchmark(obj)
            %RUNMETRICORTHONORMALITYBENCHMARK Reference metric Gram-Schmidt; Gram vs diag(+-1, 0).
            F = @nuga.validations.SylvesterSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            k = min(obj.N, 3);
            ref = obj.ReferenceMetric;
            n = obj.N;
            nullThreshold = 1e-10 * obj.MetricNorm;
            for t = 1:obj.Trials
                ortho = obj.rm(n, k);
                for j = 1:k
                    for i = 1:j - 1
                        ci = ortho(:, i);
                        nrmI = ci.' * (ref * ci);
                        if abs(nrmI) <= nullThreshold * (ci.' * ci)
                            continue;
                        end
                        dt = ortho(:, j).' * (ref * ci);
                        ortho(:, j) = ortho(:, j) - dt / nrmI * ortho(:, i);
                    end
                    cj = ortho(:, j);
                    nrmJ = cj.' * (ref * cj);
                    if abs(nrmJ) > nullThreshold * (cj.' * cj)
                        ortho(:, j) = ortho(:, j) * (1.0 / sqrt(abs(nrmJ)));
                    end
                end
                g = obj.Space.getMetricGramMatrix(ortho);
                ex = zeros(k, 1);
                for i = 1:k
                    if abs(g(i, i)) > 1e-8
                        ex(i) = sign(g(i, i));
                    end
                end
                expected = diag(ex);
                scale = max(1.0, obj.MetricNorm * F(ortho) ^ 2);
                err = F(g - expected) / scale;
                if ~obj.Space.IsDegenerate
                    err = err + double(~obj.Space.isMetricPseudoOrthonormal(ortho));
                end
                s.add(err);
            end
            obj.printResults('Metric Orthonormality (relative)', s);
        end

        function runAlignBasesBenchmark(obj)
            %RUNALIGNBASESBENCHMARK alignBases: isometry + alignment + mapping error.
            if ~obj.Space.IsPseudoEuclidean
                return;
            end
            F = @nuga.validations.SylvesterSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            n = obj.N;
            k = min(obj.N, 3);
            frame = obj.TestSpace.pseudoOrthonormalFrame();
            frame = frame(:, 1:k);
            for t = 1:obj.Trials
                try
                    source = obj.scaledRandomBivector(1.5).expAsMatrix() * frame;
                    target = obj.scaledRandomBivector(0.1).expAsMatrix() * source;
                    [aligned, mp] = obj.Space.alignBases(source, target);
                    err = double(size(aligned, 1) ~= n) + double(size(aligned, 2) ~= k) + double(size(mp, 1) ~= n);
                    % Deviation (see PORTING_NOTES): the Euclidean branch returns the n x n map itself.
                    tm = mp;
                    if size(tm, 2) ~= n
                        err = err + 1.0;
                    else
                        tn = F(target);
                        err = err + obj.isometryError(tm) + F(aligned - target) / tn + F(tm * source - aligned) / tn;
                    end
                    s.add(err);
                catch
                    s.add(10.0);
                end
            end
            obj.printResults('Align Bases (isometry + alignment + mapping error)', s);
        end

        function runIsometryMapBenchmark(obj)
            %RUNISOMETRYMAPBENCHMARK isIsometryMap false-negative rate on isometries.
            s = nuga.validations.DataStatistics();
            sp = obj.Space;
            for t = 1:obj.Trials
                err = 0.0;
                if sp.IsPseudoEuclidean
                    if ~sp.isIsometryMap(obj.scaledRandomBivector(0.1).expAsMatrix())
                        err = err + 0.5;
                    end
                end
                if ~sp.isIsometryMap(obj.randomMetricIsometry())
                    if sp.IsPseudoEuclidean
                        err = err + 0.5;
                    else
                        err = err + 1.0;
                    end
                end
                s.add(err);
            end
            obj.printResults('IsIsometryMap on isometries (false-negative rate)', s);
        end

        function runAntiIsometryMapBenchmark(obj)
            %RUNANTIISOMETRYMAPBENCHMARK Rejects -I, accepts a +- swap for p = q.
            s = nuga.validations.DataStatistics();
            ts = obj.TestSpace;
            n = obj.N;
            err = double(obj.Space.isAntiIsometryMap(-eye(n)));
            if ts.NullCount == 0 && ts.PositiveCount == ts.NegativeCount && ts.PositiveCount > 0
                swap = zeros(n, n);
                pos = ts.PositiveIndices;
                neg = ts.NegativeIndices;
                for c = 1:min(numel(pos), numel(neg))
                    swap(pos(c), neg(c)) = 1.0;
                    swap(neg(c), pos(c)) = 1.0;
                end
                f = ts.pseudoOrthonormalFrame();
                err = err + double(~obj.Space.isAntiIsometryMap(f * swap * inv(f))); %#ok<MINV>
            end
            s.add(err);
            obj.printResults('Anti-Isometry (rejects -I, accepts a ± swap for p = q)', s);
        end

        function runSimilarityMapRatioBenchmark(obj)
            %RUNSIMILARITYMAPRATIOBENCHMARK Relative residual + |sigma - s^2| / s^2.
            F = @nuga.validations.SylvesterSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            mf = max(F(obj.ReferenceMetric), obj.Tiny);
            for t = 1:obj.Trials
                scale = 1.0 + obj.Random.nextDouble();
                sq = scale * scale;
                q = obj.randomMetricIsometry();
                qNormSq = max(1.0, F(q) ^ 2);
                [residual, sigma] = obj.Space.getSimilarityMapRatio(scale * q);
                s.add(residual / (sq * qNormSq * mf) + abs(sigma - sq) / sq);
            end
            obj.printResults('Similarity Map Ratio (relative residual + |σ-s²|/s²)', s);
        end

        function runEstimateSimilarityScaleBenchmark(obj)
            %RUNESTIMATESIMILARITYSCALEBENCHMARK |s - est| / s + |s^2 - est^2| / s^2.
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                scale = 1.0 + obj.Random.nextDouble();
                sq = scale * scale;
                m = scale * obj.randomMetricIsometry();
                s.add(abs(obj.Space.estimateSimilarityScale(m) - scale) / scale ...
                    + abs(obj.Space.estimateSimilarityScaleSquared(m) - sq) / sq);
            end
            obj.printResults('Estimate Similarity Scale (|s-est|/s + |s²-est²|/s²)', s);
        end

        function runSimilarityMapDetectionBenchmark(obj)
            %RUNSIMILARITYMAPDETECTIONBENCHMARK 2*I is a similarity with sigma = 4.
            s = nuga.validations.DataStatistics();
            [ok, sigma] = obj.Space.isSimilarityMap(2.0 * eye(obj.N));
            if isnan(sigma)
                e2 = 1.0;
            else
                e2 = abs(sigma - 4.0) / 4.0;
            end
            s.add(double(~ok) + e2);
            obj.printResults('Similarity Map Detection (2·I, σ = 4)', s);
        end

        function runOptimalFrameRotationBenchmark(obj)
            %RUNOPTIMALFRAMEROTATIONBENCHMARK Optimal frame rotation (positive-definite metrics).
            if ~obj.Space.IsPositiveDefinite
                return;
            end
            F = @nuga.validations.SylvesterSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            proper = nuga.validations.DataStatistics();
            k = min(obj.N, 5);
            for t = 1:obj.Trials
                try
                    a = obj.rm(obj.N, k);
                    b = obj.randomProperMetricRotation() * a;
                    r = obj.Space.getOptimalFrameRotationMatrix(a, b);
                    s.add(obj.isometryError(r) + F(r * a - b) / max(1.0, F(b)));
                    proper.add(double(~(det(r) > 0.0)));
                catch
                    s.add(10.0);
                    proper.add(1.0);
                end
            end
            obj.printResults('Optimal Frame Rotation (isometry + reconstruction error)', s);
            obj.printResults('Optimal Frame Rotation (improper result rate, det ≤ 0)', proper);
        end

        function runOptimalSubspaceRotationBenchmark(obj)
            %RUNOPTIMALSUBSPACEROTATIONBENCHMARK Optimal subspace rotation (positive-definite metrics).
            if ~obj.Space.IsPositiveDefinite
                return;
            end
            F = @nuga.validations.SylvesterSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            proper = nuga.validations.DataStatistics();
            k = min(obj.N, 3);
            for t = 1:obj.Trials
                try
                    a = obj.rm(obj.N, k);
                    b = obj.rm(obj.N, k);
                    r = obj.Space.getOptimalSubspaceRotationMatrix(a, b);
                    ra = r * a;
                    s.add(obj.isometryError(r) + F(ra - b * (nuga.kernels.Utils.pinv(b) * ra)) / F(ra));
                    proper.add(double(~(det(r) > 0.0)));
                catch
                    s.add(10.0);
                    proper.add(1.0);
                end
            end
            obj.printResults('Optimal Subspace Rotation (isometry + span-mapping error)', s);
            obj.printResults('Optimal Subspace Rotation (improper result rate, det ≤ 0)', proper);
        end

        function runOptimalFrameRotationViaNewtonBenchmark(obj)
            %RUNOPTIMALFRAMEROTATIONVIANEWTONBENCHMARK Newton frame rotation (bivector scaled by 1/||M||).
            if ~obj.Space.IsPseudoEuclidean
                return;
            end
            F = @nuga.validations.SylvesterSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            proper = nuga.validations.DataStatistics();
            k = min(obj.N, 4);
            sp = obj.Space;
            for t = 1:obj.Trials
                try
                    err = 0.0;
                    improper = 0.0;
                    if sp.IsEuclidean
                        weight = 0.5;
                    else
                        weight = 1.0;
                    end
                    if sp.IsEuclidean
                        a1 = obj.rm(obj.N, k);
                        b1 = obj.rm(obj.N, k);
                        r1 = sp.getOptimalFrameRotationMatrixViaNewton(a1, b1);
                        err = err + obj.isometryError(r1);
                        if ~(det(r1) > 0.0)
                            improper = improper + weight;
                        end
                    end
                    a2 = obj.rm(obj.N, k);
                    b2 = obj.scaledRandomBivector(0.1).expAsMatrix() * a2;
                    r2 = sp.getOptimalFrameRotationMatrixViaNewton(a2, b2);
                    err = err + obj.isometryError(r2) + F(r2 * a2 - b2) / max(1.0, F(b2));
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
            obj.printResults('Optimal Frame Rotation via Newton (isometry + reconstruction error)', s);
            obj.printResults('Optimal Frame Rotation via Newton (improper result rate, det ≤ 0)', proper);
        end
    end

    % ============================================================================= subspaces
    methods
        function runHyperplaneFromEuclideanNormalBenchmark(obj)
            %RUNHYPERPLANEFROMEUCLIDEANNORMALBENCHMARK Hyperplane orthogonal to a Euclidean normal.
            L = @nuga.validations.SylvesterSpaceAccuracyEvaluator.l2;
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                normal = obj.rv();
                hyper = obj.Space.hyperplaneFromEuclideanNormal(normal, 2.0);
                err = double(hyper.SubspaceDimensions ~= obj.N - 1);
                err = err + sum(abs(normal.' * hyper.BasisMatrix)) / L(normal);
                err = err + abs(hyper.Weight - 2.0 * L(normal));
                s.add(err);
            end
            obj.printResults('Hyperplane From Euclidean Normal', s);
        end

        function runBivectorSubspaceFromMatrixBenchmark(obj)
            %RUNBIVECTORSUBSPACEFROMMATRIXBENCHMARK bivectorSubspaceFromMatrix round trip (relative).
            F = @nuga.validations.SylvesterSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                try
                    biv = obj.Space.randomBivectorSubspace(obj.Random.Generator);
                    sub = obj.Space.bivectorSubspaceFromMatrix(biv.getBivectorMatrix());
                    err = double(sub.SubspaceDimensions ~= 2);
                    err = err + F(sub.getBivectorMatrix() - biv.getBivectorMatrix()) / max(abs(biv.Weight), obj.Tiny);
                    wsq = max(sub.Weight * sub.Weight, obj.Tiny);
                    err = err + abs(wsq * det(biv.MetricGramMatrix) - biv.magnitudeSquared()) / (wsq * obj.MetricNorm ^ 2);
                    s.add(err);
                catch
                    s.add(10.0);
                end
            end
            obj.printResults('Bivector Subspace From Matrix (relative)', s);
        end
    end

    % =========================================================================== similitudes
    methods
        function runSimilitudeFromBivectorMatrixBenchmark(obj)
            %RUNSIMILITUDEFROMBIVECTORMATRIXBENCHMARK ||R - exp(L)|| for a random generator (all signatures).
            ref = obj.Reference;
            if ref.Rank == 0
                return;
            end
            F = @nuga.validations.SylvesterSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                try
                    [~, l] = nuga.validations.QuadraticChecks.randomGenerator(ref, obj.Random, 0.1);
                    sim = obj.Space.similitudeFromBivectorIsometryGeneratorMatrix(l);
                    r = sim.getSimilarityMatrix();
                    expected = nuga.validations.QuadraticChecks.referenceExp(l);
                    s.add(F(r - expected) / max(1.0, F(expected)) + obj.isometryError(r) + abs(sim.ScalingFactor - 1.0));
                catch
                    s.add(10.0);
                end
            end
            obj.printResults('Similitude From Bivector Isometry Generator Matrix (‖R - exp(L)‖, all signatures)', s);
        end

        function runSimilitudeFromIsometryMatrixBenchmark(obj)
            %RUNSIMILITUDEFROMISOMETRYMATRIXBENCHMARK similitudeFromIsometryMatrix round trip (all signatures).
            ref = obj.Reference;
            if ref.Rank == 0
                return;
            end
            F = @nuga.validations.SylvesterSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                try
                    [~, l] = nuga.validations.QuadraticChecks.randomGenerator(ref, obj.Random, 0.1);
                    r = nuga.validations.QuadraticChecks.referenceExp(l);
                    r2 = obj.Space.similitudeFromIsometryMatrix(r, 1.0).getSimilarityMatrix();
                    s.add(F(r - r2) / max(1.0, F(r) ^ 2));
                catch
                    s.add(10.0);
                end
            end
            obj.printResults('Similitude From Isometry Matrix Roundtrip (relative, all signatures)', s);
        end

        function runSimilitudeFromSimilarityMatrixBenchmark(obj)
            %RUNSIMILITUDEFROMSIMILARITYMATRIXBENCHMARK similitudeFromSimilarityMatrix of s*exp(L) (relative).
            ref = obj.Reference;
            if ref.Rank == 0
                return;
            end
            F = @nuga.validations.SylvesterSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                try
                    scale = 0.5 + 1.5 * obj.Random.nextDouble();
                    [~, l] = nuga.validations.QuadraticChecks.randomGenerator(ref, obj.Random, 0.1);
                    m = scale * nuga.validations.QuadraticChecks.referenceExp(l);
                    sim = obj.Space.similitudeFromSimilarityMatrix(m);
                    s.add(F(m - sim.getSimilarityMatrix()) / F(m) + abs(sim.ScalingFactor - scale) / scale);
                catch
                    s.add(10.0);
                end
            end
            obj.printResults('Similitude From Similarity Matrix (relative, all signatures)', s);
        end

        function runSimilitudeFromBivectorBenchmark(obj)
            %RUNSIMILITUDEFROMBIVECTORBENCHMARK ||R - s exp(CM)|| for a bivector subspace.
            F = @nuga.validations.SylvesterSpaceAccuracyEvaluator.fro;
            L = @nuga.validations.SylvesterSpaceAccuracyEvaluator.l2;
            s = nuga.validations.DataStatistics();
            scale = 1.5;
            for t = 1:obj.Trials
                try
                    u = obj.rv();
                    v = obj.rv();
                    sub = obj.Space.bivectorSubspace(u / L(u), v / L(v), 2.0 / obj.MetricNorm);
                    sim = obj.Space.similitudeFromBivector(sub, scale);
                    r = sim.getSimilarityMatrix();
                    a = sub.BasisMatrix(:, 1);
                    b = sub.BasisMatrix(:, 2);
                    c = sub.Weight * (a * b.' - b * a.');
                    expo = nuga.validations.QuadraticChecks.referenceExp(c * obj.ReferenceMetric);
                    s.add(F(r - scale * expo) / (scale * max(1.0, F(expo))) + abs(sim.ScalingFactor - scale));
                catch
                    s.add(10.0);
                end
            end
            obj.printResults('Similitude From Bivector Subspace (‖R - s·exp(CM)‖)', s);
        end

        function runSimilitudeWithNormalsBenchmark(obj)
            %RUNSIMILITUDEWITHNORMALSBENCHMARK ||R - s prod H(n_i)|| for random non-null normals.
            F = @nuga.validations.SylvesterSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            k = min(obj.N, 3);
            scale = 1.5;
            for t = 1:obj.Trials
                try
                    normals = zeros(obj.N, k);
                    for c = 1:k
                        normals(:, c) = obj.randomNonNullNormal(1e-3);
                    end
                    product = obj.metricReflectionProduct(normals);
                    sim = obj.Space.similitude(normals, scale);
                    r = sim.getSimilarityMatrix();
                    err = F(r - scale * product) / (scale * max(1.0, F(product)));
                    err = err + obj.isometryError(r / scale) + abs(sim.ScalingFactor - scale);
                    s.add(err);
                catch
                    s.add(10.0);
                end
            end
            obj.printResults('Similitude With Normals (‖R - s·ΠH(nᵢ)‖)', s);
        end

        function runRandomSimilitudeBenchmark(obj)
            %RUNRANDOMSIMILITUDEBENCHMARK RandomSimilitude: S'MS = s^2 M, k <= rank M; rejects k > rank M.
            ts = obj.TestSpace;
            rank = ts.PositiveCount + ts.NegativeCount;
            if rank == 0
                return;
            end
            F = @nuga.validations.SylvesterSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            scale = 1.5;
            ref = obj.ReferenceMetric;
            for t = 1:obj.Trials
                try
                    k = obj.Random.nextIn(1, rank + 1);
                    sim = obj.Space.randomSimilitude(obj.Random.Generator, k, scale);
                    m = sim.getSimilarityMatrix();
                    r = m / scale;
                    err = F(m.' * ref * m - scale * scale * ref) / (scale * scale * max(1.0, F(r) ^ 2) * obj.MetricNorm);
                    err = err + double(sim.Count ~= k) + abs(sim.ScalingFactor - scale);
                    s.add(err);
                catch
                    s.add(10.0);
                end
            end
            obj.printResults('RandomSimilitude (SᵀMS = s²M, k ≤ rank M, relative; 10 = exception)', s);
            if rank < obj.N
                rejection = nuga.validations.DataStatistics();
                try
                    obj.Space.randomSimilitude(obj.Random.Generator, rank + 1, scale);
                    rejection.add(1.0);
                catch ME
                    rejection.add(double(~ismember(ME.identifier, nuga.validations.GrassmannChecks.ARGUMENT_EXCEPTION)));   % Python except ValueError
                end
                obj.printResults('RandomSimilitude rejects k > rank M', rejection);
            end
        end

        function runBivectorFromRotorMatrixRoundtripBenchmark(obj)
            %RUNBIVECTORFROMROTORMATRIXROUNDTRIPBENCHMARK log of exp(CM) (relative, all signatures).
            ref = obj.Reference;
            if ref.Rank == 0
                return;
            end
            F = @nuga.validations.SylvesterSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            p = ref.RadicalProjector;
            for t = 1:obj.Trials
                try
                    [c, l] = nuga.validations.QuadraticChecks.randomGenerator(ref, obj.Random, 0.05);
                    r = nuga.validations.QuadraticChecks.referenceExp(l);
                    rec = obj.Space.bivectorFromRotorMatrix(r).CoefficientsMatrix;
                    err = F(nuga.validations.QuadraticChecks.referenceExp(rec * obj.ReferenceMetric) - r) / F(r);
                    err = err + F(rec - (c - p * c * p)) / F(c);
                    s.add(err);
                catch
                    s.add(10.0);
                end
            end
            obj.printResults('Bivector From Rotor Matrix Roundtrip (relative, all signatures)', s);
        end

        function runBivectorFromRotorSimilitudeBenchmark(obj)
            %RUNBIVECTORFROMROTORSIMILITUDEBENCHMARK exp(CM) as a similitude and its logarithm (relative).
            ref = obj.Reference;
            if ref.Rank == 0
                return;
            end
            F = @nuga.validations.SylvesterSpaceAccuracyEvaluator.fro;
            es = nuga.validations.DataStatistics();
            ls = nuga.validations.DataStatistics();
            p = ref.RadicalProjector;
            for t = 1:obj.Trials
                [c, l] = nuga.validations.QuadraticChecks.randomGenerator(ref, obj.Random, 0.05);
                expected = nuga.validations.QuadraticChecks.referenceExp(l);
                try
                    sim = obj.Space.similitudeFromBivectorCoefficientsMatrix(c);
                    es.add(F(sim.getSimilarityMatrix() - expected) / F(expected) + abs(sim.ScalingFactor - 1.0));
                    rec = obj.Space.bivectorFromRotorSimilitude(sim).CoefficientsMatrix;
                    err = F(nuga.validations.QuadraticChecks.referenceExp(rec * obj.ReferenceMetric) - expected) / F(expected);
                    err = err + F(rec - (c - p * c * p)) / F(c);
                    ls.add(err);
                catch
                    es.add(10.0);
                    ls.add(10.0);
                end
            end
            obj.printResults('Similitude From Bivector Coefficients Matrix (‖R - exp(CM)‖, relative)', es);
            obj.printResults('Bivector From Rotor Similitude (coefficients + exp roundtrip, relative)', ls);
        end
    end

    % ============================================================================= accessors
    methods
        function runMetricCoordinateTransformBenchmark(obj)
            %RUNMETRICCOORDINATETRANSFORMBENCHMARK L'L = M; [] (None) if not positive definite.
            F = @nuga.validations.SylvesterSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            lt = obj.Space.getMetricCoordinateTransform();
            ref = obj.ReferenceMetric;
            if obj.Space.IsPositiveDefinite
                if isempty(lt) || ~isequal(size(lt), [obj.N, obj.N])
                    err = 1.0;
                else
                    err = F(lt.' * lt - ref) / F(ref);
                end
            else
                err = double(~isempty(lt));
            end
            s.add(err);
            obj.printResults('Metric Coordinate Transform (LᵀL = M; null if not positive definite)', s);
        end

        function runValidityBenchmark(obj)
            %RUNVALIDITYBENCHMARK isValid of the space and its base space.
            s = nuga.validations.DataStatistics();
            s.add(double(~obj.Space.isValid()) + double(~obj.Space.BaseMetricSpace.isValid()));
            obj.printResults('Validity (space + base space)', s);
        end

        function runMetricMatrixAccessorConsistencyBenchmark(obj)
            %RUNMETRICMATRIXACCESSORCONSISTENCYBENCHMARK getMetricMatrix / getMetricMatrixInverse vs the properties.
            F = @nuga.validations.SylvesterSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            sp = obj.Space;
            s.add(F(sp.getMetricMatrix() - sp.MetricMatrix) + F(sp.getMetricMatrixInverse() - sp.MetricMatrixInverse));
            obj.printResults('Metric Matrix Accessor Consistency', s);
        end

        function runSameMetricDifferentMetricsBenchmark(obj)
            %RUNSAMEMETRICDIFFERENTMETRICSBENCHMARK isSameMetric rejects 1.5 M and -M, accepts a rebuilt copy.
            s = nuga.validations.DataStatistics();
            err = 0.0;
            ref = obj.ReferenceMetric;
            try
                err = err + double(obj.Space.isSameMetric(nuga.SylvesterQuadraticSpace.sylvester(1.5 * ref)));
                err = err + double(obj.Space.isSameMetric(nuga.SylvesterQuadraticSpace.sylvester(-1.0 * ref)));
                err = err + double(~obj.Space.isSameMetric(nuga.SylvesterQuadraticSpace.sylvester(ref)));
            catch
                err = err + 10.0;
            end
            s.add(err);
            obj.printResults('IsSameMetric (rejects 1.5·M and -M, accepts a rebuilt copy)', s);
        end

        function runBivectorAndMultivectorBenchmark(obj)
            %RUNBIVECTORANDMULTIVECTORBENCHMARK Bivector constructions (relative coefficient deviations).
            F = @nuga.validations.SylvesterSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            sp = obj.Space;
            g = obj.Random.Generator;
            for t = 1:obj.Trials
                err = F(sp.zeroBivector().CoefficientsMatrix);
                u = sp.randomVector(g).BasisMatrix(:, 1);
                v = sp.randomVector(g).BasisMatrix(:, 1);
                wedge = u * v.' - v * u.';
                err = err + F(sp.bivectorFromOuterProduct(u, v).CoefficientsMatrix - wedge) / max(F(wedge), obj.Tiny);
                sub = sp.bivectorSubspace(u, v);
                a = sub.BasisMatrix(:, 1);
                b = sub.BasisMatrix(:, 2);
                expected = sub.Weight * (a * b.' - b * a.');
                scale = max(F(expected), obj.Tiny);
                err = err + F(sp.bivectorFromSubspace(sub).CoefficientsMatrix - expected) / scale;
                err = err + F(sp.bivectorFromSubspaceSum({sub, sub}).CoefficientsMatrix - 2.0 * expected) / scale;
                if obj.N == 2
                    err = err + double(sp.bivectorSubspace2d(2.0).SubspaceDimensions ~= 2);
                end
                if obj.N == 3
                    err = err + double(sp.bivectorSubspace3d(1.0, 2.0, 3.0).SubspaceDimensions ~= 2);
                    err = err + double(sp.trivector3d(5.0).SubspaceDimensions ~= 3);
                end
                s.add(err);
            end
            obj.printResults('Bivector & Multivector Construction (relative coefficient deviations)', s);
        end

        function runRandomGeneratorsBenchmark(obj)
            %RUNRANDOMGENERATORSBENCHMARK Grades of the random blade generators.
            s = nuga.validations.DataStatistics();
            sp = obj.Space;
            g = obj.Random.Generator;
            for t = 1:obj.Trials
                err = double(sp.randomScalar(g).SubspaceDimensions ~= 0);
                err = err + double(sp.randomVector(g).SubspaceDimensions ~= 1);
                if obj.N >= 2
                    err = err + double(sp.randomBivectorSubspace(g).SubspaceDimensions ~= 2);
                end
                err = err + double(sp.randomHyperplane(g).SubspaceDimensions ~= obj.N - 1);
                k = min(obj.N, 3);
                err = err + double(sp.randomSubspace(k, g).SubspaceDimensions ~= k);
                s.add(err);
            end
            obj.printResults('Random Generators', s);
        end

        function runRandomIsometryGeneratorsBenchmark(obj)
            %RUNRANDOMISOMETRYGENERATORSBENCHMARK Random generator is metric-skew; random orthonormal matrix is an isometry.
            F = @nuga.validations.SylvesterSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            sp = obj.Space;
            ref = obj.ReferenceMetric;
            for t = 1:obj.Trials
                try
                    l = sp.randomBivectorIsometryGeneratorMatrix(obj.Random.Generator);
                    ml = ref * l;
                    err = F(ml + ml.') / (obj.MetricNorm * max(F(l), obj.Tiny));
                    err = err + double(~sp.isMetricSkewSymmetric(l));
                    r = sp.randomOrthonormalMatrix(obj.Random.Generator);
                    err = err + obj.isometryError(r) + double(~sp.isIsometryMap(r));
                    s.add(err);
                catch
                    s.add(10.0);
                end
            end
            obj.printResults('Random Isometry Generator / Orthonormal Matrix (metric-skew + isometry)', s);
        end

        function runStorageKindBenchmark(obj)
            %RUNSTORAGEKINDBENCHMARK MetricMatrixKind is SYMMETRIC.
            s = nuga.validations.DataStatistics();
            s.add(double(obj.Space.MetricMatrixKind ~= nuga.QuadraticSpaceMetricMatrixKind.SYMMETRIC));
            obj.printResults('Storage Kind Is Symmetric', s);
        end

        function runFactoryMethodsBenchmark(obj)
            %RUNFACTORYMETHODSBENCHMARK Exact metric matrices of the Sylvester factories.
            F = @nuga.validations.SylvesterSpaceAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            n = obj.N;
            err = 0.0;
            try
                fe = @nuga.validations.SylvesterSpaceAccuracyEvaluator.factoryError;
                err = err + fe(nuga.SylvesterQuadraticSpace.euclidean(n), ones(n, 1));
                err = err + fe(nuga.SylvesterQuadraticSpace.euclidean(n, obj.Space.Tolerances), ones(n, 1));
                p = max(1, floor(n / 2));
                d = -ones(n, 1);
                d(1:p) = 1.0;
                err = err + fe(nuga.SylvesterQuadraticSpace.semiEuclidean(p, n - p), d);
                mink = ones(n, 1);
                mink(n) = -1.0;
                err = err + fe(nuga.SylvesterQuadraticSpace.minkowski(n), mink);
                err = err + fe(nuga.SylvesterQuadraticSpace.minkowski(n, obj.Space.Tolerances), mink);
                lor = -ones(n, 1);
                lor(1) = 1.0;
                err = err + fe(nuga.SylvesterQuadraticSpace.lorentzian(n), lor);
                gal = ones(n, 1);
                gal(n) = 0.0;
                err = err + fe(nuga.SylvesterQuadraticSpace.galilean(n), gal);
                dg = zeros(n, 1);
                for i0 = 0:n - 1
                    if mod(i0, 3) == 2
                        dg(i0 + 1) = 0.0;
                    elseif mod(i0, 2) == 0
                        dg(i0 + 1) = 1.0;
                    else
                        dg(i0 + 1) = -1.0;
                    end
                end
                err = err + fe(nuga.SylvesterQuadraticSpace.diagonal(dg), dg);
                sm = nuga.SylvesterQuadraticSpace.minkowski(n);
                err = err + double(~sm.IsMinkowski);
                sg = nuga.SylvesterQuadraticSpace.galilean(n);
                err = err + double(~sg.IsGalilean);
                se = nuga.SylvesterQuadraticSpace.euclidean(n);
                err = err + double(~se.IsEuclidean);
                frame = obj.Random.orthogonalMatrix(n);
                base = nuga.CanonicalQuadraticSpace.minkowski(n);
                rotated = nuga.SylvesterQuadraticSpace.sylvester(base, frame);
                expected = nuga.validations.SylvesterEvaluatorBase.symmetricCongruence(frame, base.getMetricMatrixDiagonal());
                err = err + F(rotated.MetricMatrix - expected) / F(expected);
            catch
                err = err + 10.0;
            end
            s.add(err);
            obj.printResults('Factory Methods (exact metric matrices)', s);
        end

        function runKernelDeterminismBenchmark(obj)
            %RUNKERNELDETERMINISMBENCHMARK Bit mismatches vs the documented lane order.
            s = nuga.validations.DataStatistics();
            n = obj.N;
            metric = double(obj.Space.MetricMatrix);
            applyMetric = @(x) nuga.validations.SylvesterSpaceAccuracyEvaluator.laneApply(metric, x, n);
            for t = 1:obj.Trials
                s.add(nuga.validations.QuadraticChecks.kernelDeterminismMismatches(obj.Space, applyMetric, obj.Random));
            end
            obj.printResults('Kernel Determinism (bit mismatches vs documented lane order)', s);
        end
    end

    % ============================== benchmarks shared verbatim with CanonicalSpaceAccuracyEvaluator
    %   Python binds these functions of CanonicalSpaceAccuracyEvaluator to this class; here each calls the
    %   canonical Static Hidden body <name>On(obj), which reaches the members of this object.
    methods
        function runDistanceNormRelationBenchmark(obj)
            %RUNDISTANCENORMRELATIONBENCHMARK Distance/Norm Relation.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runDistanceNormRelationBenchmarkOn(obj);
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

        function runAntiIsometryMapRobustnessBenchmark(obj)
            %RUNANTIISOMETRYMAPROBUSTNESSBENCHMARK Anti-Isometry Robustness (exception rate).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runAntiIsometryMapRobustnessBenchmarkOn(obj);
        end

        function runSimilarityMapRatioRobustnessBenchmark(obj)
            %RUNSIMILARITYMAPRATIOROBUSTNESSBENCHMARK Similarity Map Ratio (NaN rate).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runSimilarityMapRatioRobustnessBenchmarkOn(obj);
        end

        function runExpImageDecisionBenchmark(obj)
            %RUNEXPIMAGEDECISIONBENCHMARK IsBivectorExp decisions.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runExpImageDecisionBenchmarkOn(obj);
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

        function runIsometryFactorizationStressBenchmark(obj)
            %RUNISOMETRYFACTORIZATIONSTRESSBENCHMARK Isometry Factorization Stress (+ contract for degenerate metrics).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runIsometryFactorizationStressBenchmarkOn(obj);
        end

        function runPlaneExponentialBranchesBenchmark(obj)
            %RUNPLANEEXPONENTIALBRANCHESBENCHMARK Similitude From Bivector, every PlaneExponential branch.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runPlaneExponentialBranchesBenchmarkOn(obj);
        end

        function runIdentitySimilitudeBenchmark(obj)
            %RUNIDENTITYSIMILITUDEBENCHMARK Identity Similitude.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runIdentitySimilitudeBenchmarkOn(obj);
        end

        function runBivectorGeneratorConversionBenchmark(obj)
            %RUNBIVECTORGENERATORCONVERSIONBENCHMARK Bivector <-> Generator Conversion.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runBivectorGeneratorConversionBenchmarkOn(obj);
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

        function runGaTextAndLatexBenchmark(obj)
            %RUNGATEXTANDLATEXBENCHMARK ToGaText / ToGaLaTeX.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runGaTextAndLatexBenchmarkOn(obj);
        end

        function runSameMetricBenchmark(obj)
            %RUNSAMEMETRICBENCHMARK Same-Metric Reflexivity.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runSameMetricBenchmarkOn(obj);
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

        function runInputValidationContractsBenchmark(obj)
            %RUNINPUTVALIDATIONCONTRACTSBENCHMARK Input Validation Contracts (unmet expectations).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runInputValidationContractsBenchmarkOn(obj);
        end

        function runStoragePathConsistencyBenchmark(obj)
            %RUNSTORAGEPATHCONSISTENCYBENCHMARK Storage Paths: dense vs sparse.
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runStoragePathConsistencyBenchmarkOn(obj);
        end

        function runIsometryMapRejectionBenchmark(obj)
            %RUNISOMETRYMAPREJECTIONBENCHMARK IsIsometryMap on random matrix (false-positive).
            nuga.validations.CanonicalSpaceAccuracyEvaluator.runIsometryMapRejectionBenchmarkOn(obj);
        end
    end

    % ================================================================================= static
    methods (Static)
        function results = runFullBenchmarks(dimensionsList, trials, seed, verbose)
            %RUNFULLBENCHMARKS Run every Sylvester test space of each dimension; return the results.
            if nargin < 2 || isempty(trials), trials = 1000; end
            if nargin < 3 || isempty(seed), seed = 42; end
            if nargin < 4 || isempty(verbose), verbose = true; end
            results = nuga.validations.SylvesterEvaluatorBase.runFamily( ...
                @(ts, tr, sd, vb) nuga.validations.SylvesterSpaceAccuracyEvaluator(ts, tr, sd, vb), ...
                dimensionsList, trials, seed, verbose);
        end
    end

    methods (Static, Hidden)
        function x = fro(a)
            %FRO Frobenius norm (2-norm of a vector), Python _fro.
            x = norm(double(a), 'fro');
        end

        function x = l2(v)
            %L2 2-norm of the flattened array, Python _l2.
            x = norm(double(v(:)));
        end

        function x = spanResidual(projector, w)
            %SPANRESIDUAL ||W - P W||_F / ||W||_F.
            x = norm(w - projector * w, 'fro') / max(norm(w, 'fro'), 5e-324);
        end

        function err = factoryError(space, expectedDiagonal)
            %FACTORYERROR ||M - diag(d)||_F + dimension, IsDiagonal and IsCanonical mismatches.
            expected = diag(expectedDiagonal);
            err = norm(space.MetricMatrix - expected, 'fro');
            err = err + double(space.Dimensions ~= numel(expectedDiagonal));
            err = err + double(~space.IsDiagonal);
            err = err + double(~space.IsCanonical);
        end

        function y = laneApply(metric, x, n)
            %LANEAPPLY M x by lane-order dot products of the columns of M (apply_metric of the kernel benchmark).
            y = zeros(n, 1);
            for i = 1:n
                y(i) = nuga.validations.QuadraticChecks.laneDot(metric(:, i), x);
            end
        end

        function tf = sameValue(a, b)
            %SAMEVALUE Python a == b for bool, int and enumeration members.
            if (islogical(a) || isnumeric(a)) && (islogical(b) || isnumeric(b))
                tf = isscalar(a) && isscalar(b) && double(a) == double(b);
            else
                tf = isequal(a, b);
            end
        end
    end
end
