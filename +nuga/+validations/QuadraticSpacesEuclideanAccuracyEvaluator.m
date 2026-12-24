classdef QuadraticSpacesEuclideanAccuracyEvaluator < nuga.validations.CrossRepresentationEvaluatorBase
    %QUADRATICSPACESEUCLIDEANACCURACYEVALUATOR Euclidean-metric cross-representation accuracy of the quadratic spaces.
    %   Port of validations/quadratic_spaces_euclidean.py (C# Spaces/QuadraticSpacesEuclideanAccuracyEvaluator.cs).
    %   EuclideanQuadraticSpace(n) is the reference; CanonicalQuadraticSpace.euclidean(n),
    %   SylvesterQuadraticSpace.euclidean(n) and WittQuadraticSpace.euclidean(n) carry the same
    %   metric M = I, so every computation they expose must agree: bit for bit where the library
    %   documents a shared kernel, otherwise within rounding. Inputs are identical (no frame
    %   change). Each benchmark keeps one statistics object per representation.
    %
    %   e = nuga.validations.QuadraticSpacesEuclideanAccuracyEvaluator(n, trials, seed);
    %   results = e.runFullBenchmark();          % cell of nuga.validations.BenchmarkResult
    %   list = nuga.validations.QuadraticSpacesEuclideanAccuracyEvaluator.runFullBenchmarks(trials, seed, minDims, maxDims);
    %   [bad, list] = nuga.validations.QuadraticSpacesEuclideanAccuracyEvaluator.runCrossSpacesEuclidean(minDims, maxDims, trials, seed);
    %
    %   Porting notes
    %   - The module constant _NAMES is the Hidden constant NAMES; the module functions
    %     _det_parts, _throws, subspace_mismatch and subspace_bit_mismatches are Static methods
    %     (detParts, throws Hidden; subspaceMismatch, subspaceBitMismatches public).
    %   - named_others (list of (name, space) tuples) is the Dependent property NamedOthers, a
    %     1 x 3 struct array with fields Name and Space.
    %   - _stats is the Hidden method stats; benchmarks() returns a cell of function handles.
    %   - Python's get(obj, "name") of oracle_common reads the MATLAB property or calls the
    %     method directly (IsEuclidean, isValid(), inversePseudoscalarWeight(), ...).
    %   - The rng(seed) of oracle_common (a fresh generator for a library draw) is
    %     nuga.validations.CsRandom(seed).Generator (rngFor); OracleCommon is not loaded (it needs
    %     the Symbolic Math Toolbox).
    %   - Indices are 1-based: basisVector(i), basisColumnVectors(1, n), the basis index list
    %     unique([1, floor(n/2) + 1, n], 'stable'), metricMatrixItem(i, j). The GA-text
    %     subscripts keep Python's labels e0 .. e(n-1) (they are text, not indices).
    %   - The predicate checks (Python lambdas paired with inputs) are a k x 2 cell
    %     {function handle, input}; the compare closure of _subspace_construction_errors is the
    %     Static Hidden pairErrors returning [mismatch, bits].
    %   - Python's subspace(np.column_stack(list(basis.T))) is subspace(basis) (the same matrix);
    %     the list arguments of bivector_subspace are passed as rows.
    %
    %   Python behaviour kept as is
    %   - A trial that throws adds 10 to every representation, after the values the earlier
    %     representations already added in that trial (one try block around the loop).
    %   - The scale of the random-generator benchmark is drawn once per representation.
    %   - The representation-specific benchmark records 0 for Canonical and Witt.

    properties (Constant, Hidden)
        NAMES = {'Canonical', 'Sylvester', 'Witt'}     % Python _NAMES
    end

    properties (SetAccess = protected)
        EuclideanSpace          % nuga.EuclideanQuadraticSpace.euclidean(n), the reference
        CanonicalSpace          % nuga.CanonicalQuadraticSpace.euclidean(n)
        SylvesterSpace          % nuga.SylvesterQuadraticSpace.euclidean(n)
        WittSpace               % nuga.WittQuadraticSpace.euclidean(n)
    end

    properties (Dependent)
        NamedOthers             % 1 x 3 struct array (Name, Space): Canonical, Sylvester, Witt
    end

    % ================================================================ construction
    methods (Static)
        function evaluators = runFullBenchmarks(trials, seed, minDimensions, maxDimensions)
            %RUNFULLBENCHMARKS Run the full benchmark for n = minDimensions .. maxDimensions; returns a cell of evaluators.
            %   runFullBenchmarks(trials = 1000, seed = 42, minDimensions = 2, maxDimensions = 13)
            if nargin < 1 || isempty(trials), trials = 1000; end
            if nargin < 2 || isempty(seed), seed = 42; end
            if nargin < 3 || isempty(minDimensions), minDimensions = 2; end
            if nargin < 4 || isempty(maxDimensions), maxDimensions = 13; end
            evaluators = {};
            for n = minDimensions:maxDimensions
                e = nuga.validations.QuadraticSpacesEuclideanAccuracyEvaluator(n, trials, seed);
                e.runFullBenchmark();
                evaluators{end + 1} = e; %#ok<AGROW>
            end
        end

        function [bad, evaluators] = runCrossSpacesEuclidean(minDimensions, maxDimensions, trials, seed)
            %RUNCROSSSPACESEUCLIDEAN The "cross-spaces-euclidean" command-line suite (validations/__main__.py, _oracle).
            %   runCrossSpacesEuclidean(minDimensions = 2, maxDimensions = 8, trials = 1000, seed = 42):
            %   runs runFullBenchmarks over [minDimensions, maxDimensions], returns the number of
            %   failing result lines and prints "cross-spaces-euclidean: <bad> unexpected failures".
            if nargin < 1 || isempty(minDimensions), minDimensions = 2; end
            if nargin < 2 || isempty(maxDimensions), maxDimensions = 8; end
            if nargin < 3 || isempty(trials), trials = 1000; end
            if nargin < 4 || isempty(seed), seed = 42; end
            evaluators = nuga.validations.QuadraticSpacesEuclideanAccuracyEvaluator.runFullBenchmarks( ...
                trials, seed, minDimensions, maxDimensions);
            bad = 0;
            for k = 1:numel(evaluators)
                bad = bad + numel(evaluators{k}.failures());
            end
            fprintf('cross-spaces-euclidean: %d unexpected failures\n', bad);
        end
    end

    methods
        function obj = QuadraticSpacesEuclideanAccuracyEvaluator(dimensions, trials, seed)
            %QUADRATICSPACESEUCLIDEANACCURACYEVALUATOR QuadraticSpacesEuclideanAccuracyEvaluator(dimensions, trials = 1000, seed = 42).
            if nargin < 2 || isempty(trials), trials = 1000; end
            if nargin < 3 || isempty(seed), seed = 42; end
            obj@nuga.validations.CrossRepresentationEvaluatorBase('', dimensions, trials, seed);
            obj.EuclideanSpace = nuga.EuclideanQuadraticSpace.euclidean(dimensions);
            obj.CanonicalSpace = nuga.CanonicalQuadraticSpace.euclidean(dimensions);
            obj.SylvesterSpace = nuga.SylvesterQuadraticSpace.euclidean(dimensions);
            obj.WittSpace = nuga.WittQuadraticSpace.euclidean(dimensions);
        end

        function others = get.NamedOthers(obj)
            others = struct('Name', {'Canonical', 'Sylvester', 'Witt'}, ...
                'Space', {obj.CanonicalSpace, obj.SylvesterSpace, obj.WittSpace});
        end

        function list = benchmarks(obj)
            %BENCHMARKS The seventeen benchmarks of runFullBenchmark, in order (cell of function handles).
            list = {@() obj.runMetricDataBenchmark(), @() obj.runKernelArithmeticBenchmark(), ...
                @() obj.runNullVectorDecisionBenchmark(), @() obj.runBasisFrameBenchmark(), ...
                @() obj.runPredicateDecisionBenchmark(), @() obj.runSimilarityDetectionBenchmark(), ...
                @() obj.runOptimalMapsBenchmark(), @() obj.runSubspaceConstructionBenchmark(), ...
                @() obj.runBasisSubspacesCatalogBenchmark(), @() obj.runSubspaceFromDictionaryBenchmark(), ...
                @() obj.runBivectorConstructionBenchmark(), @() obj.runSimilitudeConstructionBenchmark(), ...
                @() obj.runGeneratorConversionBenchmark(), @() obj.runEigenspacesBenchmark(), ...
                @() obj.runRandomGeneratorBenchmark(), @() obj.runCoordinateTransformTextBenchmark(), ...
                @() obj.runRepresentationSpecificApiBenchmark()};
        end

        function results = runFullBenchmark(obj)
            %RUNFULLBENCHMARK Run every benchmark; returns Results (cell of BenchmarkResult).
            obj.Out(sprintf(['--- Accuracy Benchmark: Euclidean Metric Cross-Representation (dim=%d) over ' ...
                '%d trials ---'], obj.Dimensions, obj.Trials));
            obj.Out('    EuclideanQuadraticSpace vs CanonicalQuadraticSpace / SylvesterQuadraticSpace / WittQuadraticSpace');
            obj.Out('');
            list = obj.benchmarks();
            for k = 1:numel(list)
                list{k}();
            end
            results = obj.Results;
        end

        % ------------------------------------------------------------ references

        function result = referenceReflectionProduct(obj, normals)
            %REFERENCEREFLECTIONPRODUCT Product of the Euclidean reflections I - 2 n n'/(n'n) of the columns, left to right.
            n = obj.Dimensions;
            result = eye(n);
            for c = 1:size(normals, 2)
                normal = normals(:, c);
                result = result * (eye(n) - (2.0 / (normal.' * normal)) * (normal * normal.'));
            end
        end

        function m = defectiveMap(obj)
            %DEFECTIVEMAP Q*J*Q' for a random rotation Q and J = [0.5 1; 0 0.5] (+) diag(2, ..., n - 1).
            n = obj.Dimensions;
            j = zeros(n, n);
            j(1, 1) = 0.5;
            if n >= 2
                j(2, 2) = 0.5;
                j(1, 2) = 1.0;
            end
            for i = 2:n - 1
                j(i + 1, i + 1) = i;    % Python j[i, i] = i (0-based i)
            end
            q = obj.Random.orthogonalMatrix(n);
            m = q * (j * q.');
        end

        % ------------------------------------------------------ 1. metric data

        function runMetricDataBenchmark(obj)
            %RUNMETRICDATABENCHMARK Metric data and classification flags vs Euclidean (mismatches + deviations).
            C = nuga.validations.CrossRepCommon;
            stats = obj.stats();
            e = obj.EuclideanSpace;
            metric = e.getMetricMatrix();
            det = nuga.validations.QuadraticSpacesEuclideanAccuracyEvaluator.detParts(e.MetricMatrixDeterminant);
            n = obj.Dimensions;
            flags = {'IsPositiveDefinite', 'IsNegativeDefinite', 'IsDefinite', 'IsDegenerate', ...
                'IsGalilean', 'IsMinkowski', 'IsPseudoEuclidean', 'IsDiagonal', 'IsCanonical', ...
                'IsNonEuclidean', 'IsNonEuclideanDiagonal', 'IsNonDiagonal'};
            others = obj.NamedOthers;
            for k = 1:numel(others)
                name = others(k).Name;
                other = others(k).Space;
                err = 0.0;
                err = err + nuga.validations.QuadraticSpacesEuclideanAccuracyEvaluator.differs( ...
                    other.IsEuclidean, e.IsEuclidean, 10.0);
                err = err + C.bitMismatches(other.getMetricMatrix(), metric);
                err = err + C.bitMismatches(other.getMetricMatrixInverse(), e.getMetricMatrixInverse());
                err = err + C.bitMismatches(other.getMetricMatrixDiagonal(), e.getMetricMatrixDiagonal());
                od = nuga.validations.QuadraticSpacesEuclideanAccuracyEvaluator.detParts(other.MetricMatrixDeterminant);
                err = err + abs(od(1) - det(1)) + abs(od(2) - det(2)) + abs(od(3) - det(3));
                for i = 1:n
                    err = err + abs(other.metricMatrixDiagonalItem(i) - e.metricMatrixDiagonalItem(i));
                    for j = 1:n
                        err = err + abs(other.metricMatrixItem(i, j) - e.metricMatrixItem(i, j));
                    end
                end
                err = err + C.mismatch(other.MetricRank == e.MetricRank);
                err = err + abs(other.MetricEntryScale - e.MetricEntryScale);
                err = err + C.mismatch(other.isValid() == e.isValid());
                for f = 1:numel(flags)
                    err = err + C.mismatch(other.(flags{f}) == e.(flags{f}));
                end
                err = err + C.mismatch(other.MetricCheckTolerance == e.MetricCheckTolerance);
                og = other.BaseGrassmannSpace;
                eg = e.BaseGrassmannSpace;
                err = err + C.mismatch(og.Dimensions == eg.Dimensions);
                err = err + C.mismatch(og.Tolerances.Zero == eg.Tolerances.Zero);
                err = err + C.mismatch(og.Tolerances.Geometric == eg.Tolerances.Geometric);
                err = err + abs(other.inversePseudoscalarWeight() - e.inversePseudoscalarWeight());
                err = err + C.mismatch(other.Tolerances.Zero == e.Tolerances.Zero);
                err = err + C.mismatch(other.Tolerances.Geometric == e.Tolerances.Geometric);
                err = err + obj.factoryOverloadErrors(name);
                err = err + obj.representationMetricDataErrors(name, metric);
                stats.item(name).add(err);
            end
            obj.printResults('Metric Data & Classification Flags vs Euclidean (mismatches + deviations)', stats);
        end

        function err = factoryOverloadErrors(obj, name)
            %FACTORYOVERLOADERRORS The euclidean(n, zeroTolerance) and euclidean(n, tolerances) factories of one representation.
            C = nuga.validations.CrossRepCommon;
            n = obj.Dimensions;
            e = obj.EuclideanSpace;
            zeroTol = 2.0 * e.Tolerances.Zero;
            switch name
                case 'Canonical'
                    factory = @nuga.CanonicalQuadraticSpace.euclidean;
                case 'Sylvester'
                    factory = @nuga.SylvesterQuadraticSpace.euclidean;
                otherwise
                    factory = @nuga.WittQuadraticSpace.euclidean;
            end
            err = 0.0;
            args = {zeroTol, e.Tolerances};
            for a = 1:numel(args)
                ref = nuga.EuclideanQuadraticSpace.euclidean(n, args{a});
                built = factory(n, args{a});
                err = err + C.bitMismatches(built.getMetricMatrix(), ref.getMetricMatrix());
                err = err + C.mismatch(built.Tolerances.Zero == ref.Tolerances.Zero);
                err = err + C.mismatch(built.IsEuclidean == ref.IsEuclidean);
            end
        end

        function err = representationMetricDataErrors(obj, name, metric)
            %REPRESENTATIONMETRICDATAERRORS Members specific to one representation (Sylvester view, Witt data).
            C = nuga.validations.CrossRepCommon;
            n = obj.Dimensions;
            cs = obj.CanonicalSpace;
            ss = obj.SylvesterSpace;
            w = obj.WittSpace;
            identity = eye(n);
            if strcmp(name, 'Canonical')
                err = C.relativeDeviation(cs.toSylvesterSpace().getMetricMatrix(), metric);
                return;
            end
            if strcmp(name, 'Sylvester')
                err = C.relativeDeviation(ss.toSylvesterSpace().getMetricMatrix(), metric) ...
                    + C.mismatch(ss.IsUnitScaling) ...
                    + C.bitMismatches(ss.BaseMetricSpace.getMetricMatrix(), cs.getMetricMatrix()) ...
                    + C.mismatch(ss.BaseMetricSpace.IsEuclidean == cs.IsEuclidean);
                return;
            end
            err = C.relativeDeviation(w.toSylvesterSpace().getMetricMatrix(), metric) ...
                + C.mismatch(w.PositiveDimensions == n) ...
                + C.mismatch(w.NegativeDimensions == 0) ...
                + C.mismatch(w.NullPairCount == 0) ...
                + C.mismatch(w.TailDimensions == n) ...
                + C.mismatch(w.EuclideanDimensions == n) ...
                + C.mismatch(w.TailSign == 1.0) ...
                + C.bitMismatches(w.getHadamardMatrix(), identity) ...
                + C.bitMismatches(w.getHadamardMatrixInverse(), identity) ...
                + C.bitMismatches(w.toCanonicalSpace().getMetricMatrix(), cs.getMetricMatrix()) ...
                + C.mismatch(w.toCanonicalSpace().IsEuclidean == cs.IsEuclidean);
        end

        % ------------------------------------------------- 2. kernel arithmetic

        function runKernelArithmeticBenchmark(obj)
            %RUNKERNELARITHMETICBENCHMARK Inner products, norms, Gram matrices (bits) and derived values (deviations).
            C = nuga.validations.CrossRepCommon;
            bitStats = obj.stats();
            devStats = obj.stats();
            n = obj.Dimensions;
            e = obj.EuclideanSpace;
            columns = min(n, 4);
            others = obj.NamedOthers;
            for trial = 1:obj.Trials
                try
                    u = C.randomWideRangeArray(obj.Random, n);
                    v = C.randomWideRangeArray(obj.Random, n);
                    b = C.randomDense(obj.Random, n, columns);
                    for k = 1:numel(others)
                        name = others(k).Name;
                        other = others(k).Space;
                        bits = 0.0;
                        bits = bits + C.mismatch(e.innerProduct(u, v) == other.innerProduct(u, v));
                        bits = bits + C.mismatch(e.normSquared(v) == other.normSquared(v));
                        bits = bits + C.mismatch(e.distanceSquared(u, v) == other.distanceSquared(u, v));
                        bits = bits + C.bitMismatches(e.getMetricGramMatrix(b), other.getMetricGramMatrix(b));
                        bitStats.item(name).add(bits);
                        dev = 0.0;
                        dev = dev + C.relativeDeviation(other.distance(u, v), e.distance(u, v));
                        dev = dev + C.relativeDeviation(other.norm(u), e.norm(u));
                        dev = dev + C.relativeDeviation(other.getMetricWeightedVector(u), e.getMetricWeightedVector(u));
                        dev = dev + C.relativeDeviation(other.getMetricWeightedColumnVectors(b), ...
                            e.getMetricWeightedColumnVectors(b));
                        devStats.item(name).add(dev);
                    end
                catch
                    bitStats.addAll(10.0);
                    devStats.addAll(10.0);
                end
            end
            obj.printResults('Kernel Arithmetic vs Euclidean (bit mismatches)', bitStats);
            obj.printResults('Kernel Arithmetic vs Euclidean (relative deviations)', devStats);
        end

        % ----------------------------------------------------- 3. null vectors

        function runNullVectorDecisionBenchmark(obj)
            %RUNNULLVECTORDECISIONBENCHMARK isNullVector decisions on zero, near-null and non-null vectors.
            C = nuga.validations.CrossRepCommon;
            stats = obj.stats();
            e = obj.EuclideanSpace;
            zeroTol = e.Tolerances.Zero;
            zero = zeros(obj.Dimensions, 1);
            others = obj.NamedOthers;
            for trial = 1:obj.Trials
                try
                    v = obj.Random.realVector(obj.Dimensions);
                    d = v / norm(v);
                    nearNull = d * (2.0 * obj.Random.nextDouble() * zeroTol);
                    nearNonNull = d * ((2.0 + 2.0 * obj.Random.nextDouble()) * zeroTol);
                    xs = {zero, nearNull, nearNonNull, v};
                    for k = 1:numel(others)
                        other = others(k).Space;
                        total = 0.0;
                        for t = 1:numel(xs)
                            total = total + C.mismatch(e.isNullVector(xs{t}) == other.isNullVector(xs{t}));
                        end
                        stats.item(others(k).Name).add(total);
                    end
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Null Vector Decisions vs Euclidean (disagreements)', stats);
        end

        % ------------------------------------------------------ 4. basis frames

        function runBasisFrameBenchmark(obj)
            %RUNBASISFRAMEBENCHMARK Basis vectors, basis column matrices and reciprocal frames.
            C = nuga.validations.CrossRepCommon;
            stats = obj.stats();
            n = obj.Dimensions;
            e = obj.EuclideanSpace;
            columns = min(n, 4);
            indices = unique([1, floor(n / 2) + 1, n], 'stable');   % Python dict.fromkeys([0, n // 2, n - 1])
            others = obj.NamedOthers;
            for trial = 1:obj.Trials
                try
                    frame = C.randomDense(obj.Random, n, columns);
                    for k = 1:numel(others)
                        other = others(k).Space;
                        err = 0.0;
                        for i = 1:n
                            err = err + C.bitMismatches(other.basisVector(i), e.basisVector(i));
                        end
                        if n >= 2
                            err = err + C.bitMismatches(other.basisColumnVectors(1, n), e.basisColumnVectors(1, n));
                        end
                        err = err + C.bitMismatches(other.basisColumnVectors(indices), e.basisColumnVectors(indices));
                        err = err + C.relativeDeviation(other.getReciprocalFrame(frame), e.getReciprocalFrame(frame));
                        stats.item(others(k).Name).add(err);
                    end
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Basis Frames & Reciprocal Frames vs Euclidean (bit mismatches + deviations)', stats);
        end

        % ------------------------------------------------------- 5. predicates

        function runPredicateDecisionBenchmark(obj)
            %RUNPREDICATEDECISIONBENCHMARK Isometry, orthonormality, Gram and skew predicates (disagreements).
            C = nuga.validations.CrossRepCommon;
            stats = obj.stats();
            n = obj.Dimensions;
            e = obj.EuclideanSpace;
            columns = min(n, 3);
            negIdentity = -eye(n);
            isometryTol = max(e.Tolerances.Geometric, 64.0 * C.MACHINE_EPSILON * max(1, n));
            others = obj.NamedOthers;
            for trial = 1:obj.Trials
                try
                    skew = C.randomSkew(obj.Random, n, 1.0);
                    rotor = C.referenceExp(skew);
                    count = 1 + obj.Random.next(max(1, n));
                    improper = obj.referenceReflectionProduct(C.randomDense(obj.Random, n, count));
                    nearIsometry = (1.0 + 2.0 * obj.Random.nextDouble() * isometryTol) * rotor;
                    dense = obj.Random.realMatrix(n, n);
                    orthonormal = obj.Random.orthogonalMatrix(n, columns);
                    symmetric = C.randomDense(obj.Random, n, n) + C.randomDense(obj.Random, n, n).';
                    nearSkew = skew + (obj.Random.nextDouble() * e.Tolerances.Zero) * symmetric;
                    checks = { ...
                        @(s, x) s.isMetricIsometry(x), nearIsometry; ...
                        @(s, x) s.isIsometryMap(x), rotor; ...
                        @(s, x) s.isIsometryMap(x), improper; ...
                        @(s, x) s.isIsometryMap(x), dense; ...
                        @(s, x) s.isAntiIsometryMap(x), negIdentity; ...
                        @(s, x) s.isAntiIsometryMap(x), dense; ...
                        @(s, x) s.isMetricOrthonormal(x), orthonormal; ...
                        @(s, x) s.isMetricOrthonormal(x), dense; ...
                        @(s, x) s.isMetricPseudoOrthonormal(x), orthonormal; ...
                        @(s, x) s.checkColumnEuclideanGram(x, false), orthonormal; ...
                        @(s, x) s.checkColumnEuclideanGram(x, true), orthonormal; ...
                        @(s, x) s.gramMatchesEuclidean(x, 1.0), rotor; ...
                        @(s, x) s.gramMatchesEuclidean(x, 1.0), dense; ...
                        @(s, x) s.gramMatchesEuclidean(x, -1.0), dense; ...
                        @(s, x) s.isMetricSkewSymmetric(x), skew; ...
                        @(s, x) s.isMetricSkewSymmetric(x), symmetric; ...
                        @(s, x) s.isMetricSkewSymmetric(x), nearSkew; ...
                        @(s, x) s.isBivectorExp(x), rotor; ...
                        @(s, x) s.isBivectorExp(x), improper; ...
                        @(s, x) s.isBivectorExp(x), negIdentity};
                    for k = 1:numel(others)
                        other = others(k).Space;
                        total = 0.0;
                        for c = 1:size(checks, 1)
                            f = checks{c, 1};
                            x = checks{c, 2};
                            total = total + C.mismatch(f(e, x) == f(other, x));
                        end
                        stats.item(others(k).Name).add(total);
                    end
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Metric Predicate Decisions vs Euclidean (disagreements)', stats);
        end

        % --------------------------------------------- 6. similarity detection

        function runSimilarityDetectionBenchmark(obj)
            %RUNSIMILARITYDETECTIONBENCHMARK Similarity ratios, decisions and scale estimates.
            C = nuga.validations.CrossRepCommon;
            stats = obj.stats();
            n = obj.Dimensions;
            e = obj.EuclideanSpace;
            others = obj.NamedOthers;
            for trial = 1:obj.Trials
                try
                    scale = 1.0 + obj.Random.nextDouble();
                    scaleSq = scale * scale;
                    s = scale * obj.Random.orthogonalMatrix(n);
                    dense = obj.Random.realMatrix(n, n);
                    [ratioRes, ratioSigma] = e.getSimilarityMapRatio(s);
                    [euRes, euSigma] = e.getEuclideanSimilarityMapRatio(s);
                    [isSim, simSigma] = e.isSimilarityMap(s);
                    reject = e.isSimilarityMap(dense);
                    est = e.estimateSimilarityScale(s);
                    estSq = e.estimateSimilarityScaleSquared(s);
                    for k = 1:numel(others)
                        other = others(k).Space;
                        err = 0.0;
                        [r, sg] = other.getSimilarityMapRatio(s);
                        err = err + abs(r - ratioRes) / max(1.0, scaleSq) + abs(sg - ratioSigma) / ratioSigma;
                        [r, sg] = other.getEuclideanSimilarityMapRatio(s);
                        err = err + abs(r - euRes) / max(1.0, scaleSq) + abs(sg - euSigma) / euSigma;
                        [ok, sg] = other.isSimilarityMap(s);
                        err = err + C.mismatch(ok == isSim) + abs(sg - simSigma) / simSigma;
                        err = err + C.mismatch(other.isSimilarityMap(dense) == reject);
                        err = err + abs(other.estimateSimilarityScale(s) - est) / scale;
                        err = err + abs(other.estimateSimilarityScaleSquared(s) - estSq) / scaleSq;
                        stats.item(others(k).Name).add(err);
                    end
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Similarity Detection vs Euclidean (deviations + decision disagreements)', stats);
        end

        % ----------------------------------------------------- 7. optimal maps

        function runOptimalMapsBenchmark(obj)
            %RUNOPTIMALMAPSBENCHMARK Optimal frame/subspace rotations and isometries, frame validation, alignment.
            C = nuga.validations.CrossRepCommon;
            T = @nuga.validations.QuadraticSpacesEuclideanAccuracyEvaluator.throws;
            rd = @nuga.validations.CrossRepCommon.relativeDeviation;
            stats = obj.stats();
            n = obj.Dimensions;
            e = obj.EuclideanSpace;
            columns = min(n, 4);
            others = obj.NamedOthers;
            for trial = 1:obj.Trials
                try
                    a = C.randomDense(obj.Random, n, columns);
                    b = C.randomDense(obj.Random, n, columns);
                    rotor = C.referenceExp(C.randomSkew(obj.Random, n, 0.3));
                    aRot = C.randomDense(obj.Random, n, columns);
                    bRot = rotor * aRot;
                    improper = obj.referenceReflectionProduct( ...
                        C.randomDense(obj.Random, n, 1 + obj.Random.next(max(1, n))));
                    bImp = improper * aRot;
                    weights = zeros(columns, 1);
                    for c = 1:columns
                        weights(c) = 0.25 + obj.Random.nextDouble();
                    end
                    tall = C.randomDense(obj.Random, n + 1, columns);
                    narrow = C.randomDense(obj.Random, n, max(0, columns - 1));
                    refValid = ~T(@() e.validateFramePair(aRot, bRot));
                    refTall = T(@() e.validateFramePair(tall, bRot));
                    refNarrow = T(@() e.validateFramePair(aRot, narrow));
                    refNull = T(@() e.validateFramePair([], bRot));     % Python None
                    for k = 1:numel(others)
                        other = others(k).Space;
                        err = 0.0;
                        err = err + rd(other.getOptimalFrameRotationMatrix(aRot, bRot), ...
                            e.getOptimalFrameRotationMatrix(aRot, bRot));
                        err = err + rd(other.getOptimalSubspaceRotationMatrix(a, b), e.getOptimalSubspaceRotationMatrix(a, b));
                        err = err + rd(other.getOptimalFrameIsometryMatrix(aRot, bImp), ...
                            e.getOptimalFrameIsometryMatrix(aRot, bImp));
                        err = err + rd(other.getOptimalFrameRotationMatrixViaNewton(aRot, bRot), ...
                            e.getOptimalFrameRotationMatrixViaNewton(aRot, bRot));
                        err = err + rd(other.getOptimalFrameIsometryMatrixViaNewton(aRot, bImp), ...
                            e.getOptimalFrameIsometryMatrixViaNewton(aRot, bImp));
                        err = err + rd(other.getOptimalFrameRotationMatrix(aRot, bRot, weights), ...
                            e.getOptimalFrameRotationMatrix(aRot, bRot, weights));
                        err = err + rd(other.getOptimalSubspaceRotationMatrix(a, b, weights), ...
                            e.getOptimalSubspaceRotationMatrix(a, b, weights));
                        err = err + rd(other.getOptimalFrameIsometryMatrix(aRot, bImp, weights), ...
                            e.getOptimalFrameIsometryMatrix(aRot, bImp, weights));
                        err = err + C.mismatch((~T(@() other.validateFramePair(aRot, bRot))) == refValid);
                        err = err + C.mismatch(T(@() other.validateFramePair(tall, bRot)) == refTall);
                        err = err + C.mismatch(T(@() other.validateFramePair(aRot, narrow)) == refNarrow);
                        err = err + C.mismatch(T(@() other.validateFramePair([], bRot)) == refNull);
                        [aligned, sim] = other.alignBases(aRot, bRot);
                        [alignedE, simE] = e.alignBases(aRot, bRot);
                        err = err + rd(aligned, alignedE) + rd(sim, simE);
                        stats.item(others(k).Name).add(err);
                    end
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Optimal Maps, Validation & Alignment vs Euclidean (relative deviations + disagreements)', ...
                stats);
        end

        % --------------------------------------------- 8. subspace construction

        function runSubspaceConstructionBenchmark(obj)
            %RUNSUBSPACECONSTRUCTIONBENCHMARK Blade factories: dimensions / weight / span and bit mismatches.
            mismatchStats = obj.stats();
            bitStats = obj.stats();
            n = obj.Dimensions;
            columns = min(n, 3);
            planeColumns = min(2, n);
            others = obj.NamedOthers;
            for trial = 1:obj.Trials
                try
                    planeBasis = obj.Random.orthogonalMatrix(n, planeColumns);
                    if n >= 2
                        a = planeBasis(:, 1);
                        b1 = planeBasis(:, 2);
                        planeSkew = a * b1.' - b1 * a.';
                    else
                        planeSkew = zeros(1, 1);
                    end
                    vectorArray = zeros(n, 1);
                    for i = 1:n
                        vectorArray(i) = 2.0 * obj.Random.nextDouble() - 1.0;
                    end
                    % Python dict(...): the values are drawn in the order of the keys
                    x = struct();
                    x.Weight = 1.5 + obj.Random.nextDouble();
                    x.Vector = obj.Random.realVector(n);
                    x.SecondVector = obj.Random.realVector(n);
                    x.Normal = obj.Random.realVector(n);
                    x.VectorArray = vectorArray;
                    x.ShortArray = vectorArray(1:max(1, n - 1));
                    x.Basis = obj.Random.realMatrix(n, columns);
                    x.OrthonormalBasis = planeBasis;
                    x.PlaneSkew = planeSkew;
                    for k = 1:numel(others)
                        [m, b] = obj.subspaceConstructionErrors(others(k).Space, x);
                        mismatchStats.item(others(k).Name).add(m);
                        bitStats.item(others(k).Name).add(b);
                    end
                catch
                    mismatchStats.addAll(10.0);
                    bitStats.addAll(10.0);
                end
            end
            obj.printResults('Subspace Construction vs Euclidean (dimensions / weight / span)', mismatchStats);
            obj.printResults('Subspace Construction vs Euclidean (bit mismatches)', bitStats);
        end

        function [mismatchErr, bitErr] = subspaceConstructionErrors(obj, space, x)
            %SUBSPACECONSTRUCTIONERRORS Every blade factory of space vs the Euclidean one: [mismatches, bit mismatches].
            %   x: struct (Weight, Vector, SecondVector, Normal, VectorArray, ShortArray, Basis,
            %   OrthonormalBasis, PlaneSkew), the Python input dictionary.
            P = @nuga.validations.QuadraticSpacesEuclideanAccuracyEvaluator.pairErrors;
            n = obj.Dimensions;
            e = obj.EuclideanSpace;
            acc = [0.0, 0.0];
            wt = x.Weight;
            acc = acc + P(space.scalar(wt), e.scalar(wt));
            acc = acc + P(space.scalarZero(), e.scalarZero());
            acc = acc + P(space.pseudoscalar(wt), e.pseudoscalar(wt));
            acc = acc + P(space.vectorZero(), e.vectorZero());
            acc = acc + P(space.vector(x.Vector, 'Weight', wt), e.vector(x.Vector, 'Weight', wt));
            acc = acc + P(space.vector(x.VectorArray), e.vector(x.VectorArray));
            acc = acc + P(space.vector(x.ShortArray), e.vector(x.ShortArray));
            acc = acc + P(space.vector(), e.vector());
            acc = acc + P(space.basisSubspace(1), e.basisSubspace(1));
            acc = acc + P(space.basisSubspace(2, 'Weight', wt), e.basisSubspace(2, 'Weight', wt));
            if n >= 2
                acc = acc + P(space.basisSubspace(1, n), e.basisSubspace(1, n));
            end
            indices = unique([1, floor(n / 2) + 1, n], 'stable');
            acc = acc + P(space.basisSubspace(indices), e.basisSubspace(indices));
            acc = acc + P(space.hyperplaneFromEuclideanNormal(x.Normal, wt), e.hyperplaneFromEuclideanNormal(x.Normal, wt));
            acc = acc + P(space.subspace(x.Basis, wt), e.subspace(x.Basis, wt));
            acc = acc + P(space.subspace(x.OrthonormalBasis, wt, true), e.subspace(x.OrthonormalBasis, wt, true));
            acc = acc + P(space.subspaceFromColumns(x.Basis), e.subspaceFromColumns(x.Basis));
            acc = acc + P(space.subspaceFromRows(x.Basis.'), e.subspaceFromRows(x.Basis.'));
            stacked = x.Basis;      % Python np.column_stack(list(basis.T))
            acc = acc + P(space.subspace(stacked), e.subspace(stacked));
            if n >= 2
                acc = acc + P(space.bivectorSubspace(x.Vector, x.SecondVector, wt), ...
                    e.bivectorSubspace(x.Vector, x.SecondVector, wt));
                fa = x.Vector.';    % Python list(vector)
                sa = x.SecondVector.';
                acc = acc + P(space.bivectorSubspace(fa, sa, wt), e.bivectorSubspace(fa, sa, wt));
                acc = acc + P(space.bivectorSubspaceFromMatrix(x.PlaneSkew), e.bivectorSubspaceFromMatrix(x.PlaneSkew));
            end
            if n == 2
                acc = acc + P(space.bivectorSubspace2d(1.5), e.bivectorSubspace2d(1.5));
            end
            if n == 3
                acc = acc + P(space.bivectorSubspace3d(1.0, 2.0, 3.0), e.bivectorSubspace3d(1.0, 2.0, 3.0));
                acc = acc + P(space.trivector3d(5.0), e.trivector3d(5.0));
            end
            concatenation = space.concatenateBases(space.subspace(x.OrthonormalBasis, 1.0, true), ...
                space.vector(x.Vector, 'Weight', wt));
            expected = e.concatenateBases(e.subspace(x.OrthonormalBasis, 1.0, true), e.vector(x.Vector, 'Weight', wt));
            acc(2) = acc(2) + nuga.validations.CrossRepCommon.bitMismatches(concatenation, expected);
            mismatchErr = acc(1);
            bitErr = acc(2);
        end

        % ------------------------------------------------------- 9. catalogues

        function runBasisSubspacesCatalogBenchmark(obj)
            %RUNBASISSUBSPACESCATALOGBENCHMARK basisSubspaces() and basisSubspaces(grade) (bit mismatches).
            C = nuga.validations.CrossRepCommon;
            SB = @nuga.validations.QuadraticSpacesEuclideanAccuracyEvaluator.subspaceBitMismatches;
            stats = obj.stats();
            e = obj.EuclideanSpace;
            others = obj.NamedOthers;
            for k = 1:numel(others)
                space = others(k).Space;
                err = 0.0;
                ea = e.basisSubspaces();
                aa = space.basisSubspaces();
                err = err + C.mismatch(numel(aa) == numel(ea));
                for i = 1:min(numel(aa), numel(ea))      % Python zip
                    err = err + SB(aa{i}, ea{i});
                end
                for grade = 0:obj.Dimensions
                    eg = e.basisSubspaces(grade);
                    ag = space.basisSubspaces(grade);
                    err = err + C.mismatch(numel(ag) == numel(eg));
                    for i = 1:min(numel(ag), numel(eg))
                        err = err + SB(ag{i}, eg{i});
                    end
                end
                stats.item(others(k).Name).add(err);
            end
            obj.printResults('Basis Subspace Catalogues vs Euclidean (bit mismatches)', stats);
        end

        % ------------------------------------------------------ 10. blade terms

        function runSubspaceFromDictionaryBenchmark(obj)
            %RUNSUBSPACEFROMDICTIONARYBENCHMARK subspaceFromBladeTerms of Plucker terms (and of no term).
            C = nuga.validations.CrossRepCommon;
            SM = @nuga.validations.QuadraticSpacesEuclideanAccuracyEvaluator.subspaceMismatch;
            SB = @nuga.validations.QuadraticSpacesEuclideanAccuracyEvaluator.subspaceBitMismatches;
            mismatchStats = obj.stats();
            bitStats = obj.stats();
            n = obj.Dimensions;
            e = obj.EuclideanSpace;
            noTerms = struct('Indices', {}, 'Value', {});   % Python {}
            others = obj.NamedOthers;
            for trial = 0:min(obj.Trials, 20 * (n + 1)) - 1
                try
                    grade = mod(trial, n + 1);
                    if obj.Random.next(2) == 0
                        sgn = -1.0;
                    else
                        sgn = 1.0;
                    end
                    weight = sgn * (0.5 + 1.5 * obj.Random.nextDouble());
                    basis = C.randomDense(obj.Random, n, grade);
                    terms = C.pluckerTerms(basis, grade, weight, n);
                    for k = 1:numel(others)
                        space = others(k).Space;
                        s = space.subspaceFromBladeTerms(terms);
                        x = e.subspaceFromBladeTerms(terms);
                        es = space.subspaceFromBladeTerms(noTerms);
                        ex = e.subspaceFromBladeTerms(noTerms);
                        mismatchStats.item(others(k).Name).add(SM(s, x) + SM(es, ex));
                        bitStats.item(others(k).Name).add(SB(s, x) + SB(es, ex));
                    end
                catch
                    mismatchStats.addAll(10.0);
                    bitStats.addAll(10.0);
                end
            end
            obj.printResults('Subspace From Blade Terms vs Euclidean (dimensions / weight / span)', mismatchStats);
            obj.printResults('Subspace From Blade Terms vs Euclidean (bit mismatches)', bitStats);
        end

        % -------------------------------------------------------- 11. bivectors

        function runBivectorConstructionBenchmark(obj)
            %RUNBIVECTORCONSTRUCTIONBENCHMARK Bivector factories (coefficient-matrix deviations).
            C = nuga.validations.CrossRepCommon;
            dev = @(actual, expected) C.relativeDeviation(actual.CoefficientsMatrix, expected.CoefficientsMatrix);
            stats = obj.stats();
            n = obj.Dimensions;
            e = obj.EuclideanSpace;
            others = obj.NamedOthers;
            for trial = 1:obj.Trials
                try
                    coefficients = C.randomSkew(obj.Random, n, 1.0);
                    rotor = C.referenceExp(0.5 * C.randomSkew(obj.Random, n, 1.0));
                    u = obj.Random.realVector(n);
                    v = obj.Random.realVector(n);
                    planeWeight = 0.5 + 1.5 * obj.Random.nextDouble();
                    for k = 1:numel(others)
                        space = others(k).Space;
                        err = 0.0;
                        err = err + dev(space.zeroBivector(), e.zeroBivector());
                        err = err + dev(space.bivectorFromCoefficientsMatrix(coefficients), ...
                            e.bivectorFromCoefficientsMatrix(coefficients));
                        err = err + dev(space.bivectorFromIsometryGeneratorMatrix(coefficients), ...
                            e.bivectorFromIsometryGeneratorMatrix(coefficients));
                        err = err + dev(space.bivectorFromOuterProduct(u, v), e.bivectorFromOuterProduct(u, v));
                        if n >= 2
                            plane = space.bivectorSubspace(u, v, planeWeight);
                            eplane = e.bivectorSubspace(u, v, planeWeight);
                            err = err + dev(space.bivectorFromSubspace(plane), e.bivectorFromSubspace(eplane));
                            err = err + dev(space.bivectorFromSubspaceSum({plane, plane}), ...
                                e.bivectorFromSubspaceSum({eplane, eplane}));
                        end
                        err = err + dev(space.bivectorFromRotorMatrix(rotor), e.bivectorFromRotorMatrix(rotor));
                        err = err + dev(space.bivectorFromRotorSimilitude(space.similitudeFromIsometryMatrix(rotor, 1.0)), ...
                            e.bivectorFromRotorSimilitude(e.similitudeFromIsometryMatrix(rotor, 1.0)));
                        stats.item(others(k).Name).add(err);
                    end
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Bivector Construction vs Euclidean (relative deviations)', stats);
        end

        % ------------------------------------------------------- 12. similitudes

        function runSimilitudeConstructionBenchmark(obj)
            %RUNSIMILITUDECONSTRUCTIONBENCHMARK Similitude factories (similarity matrices, scales, normals).
            C = nuga.validations.CrossRepCommon;
            cmp = @(actual, expected) C.relativeDeviation(actual.getSimilarityMatrix(), expected.getSimilarityMatrix()) ...
                + C.relativeDeviation(actual.ScalingFactor, expected.ScalingFactor) ...
                + C.bitMismatches(actual.ReflectionVectorsMatrix, expected.ReflectionVectorsMatrix);
            stats = obj.stats();
            n = obj.Dimensions;
            e = obj.EuclideanSpace;
            planeColumns = min(2, n);
            others = obj.NamedOthers;
            for trial = 1:obj.Trials
                try
                    planeBasis = obj.Random.orthogonalMatrix(n, planeColumns);
                    if n >= 2
                        a = planeBasis(:, 1);
                        b = planeBasis(:, 2);
                        planeSkew = 0.4 * (a * b.' - b * a.');
                    else
                        planeSkew = zeros(1, 1);
                    end
                    scale = 0.5 + obj.Random.nextDouble();
                    planeWeight = 0.5 + obj.Random.nextDouble();
                    u = obj.Random.realVector(n);
                    v = obj.Random.realVector(n);
                    generator = C.randomSkew(obj.Random, n, 0.5);
                    normals = obj.Random.realMatrix(n, min(n, 3));
                    rotor = C.referenceExp(C.randomSkew(obj.Random, n, 0.5));
                    improper = obj.referenceReflectionProduct(obj.Random.realMatrix(n, min(n, 3)));
                    for k = 1:numel(others)
                        space = others(k).Space;
                        err = 0.0;
                        err = err + cmp(space.identitySimilitude(scale), e.identitySimilitude(scale));
                        err = err + cmp(space.similitude(normals, scale), e.similitude(normals, scale));
                        err = err + cmp(space.similitudeFromBivectorCoefficientsMatrix(planeSkew), ...
                            e.similitudeFromBivectorCoefficientsMatrix(planeSkew));
                        err = err + cmp(space.similitudeFromBivectorIsometryGeneratorMatrix(generator), ...
                            e.similitudeFromBivectorIsometryGeneratorMatrix(generator));
                        err = err + cmp(space.similitudeFromIsometryMatrix(rotor, scale), ...
                            e.similitudeFromIsometryMatrix(rotor, scale));
                        err = err + cmp(space.similitudeFromIsometryMatrix(improper, scale), ...
                            e.similitudeFromIsometryMatrix(improper, scale));
                        err = err + cmp(space.similitudeFromSimilarityMatrix(scale * rotor), ...
                            e.similitudeFromSimilarityMatrix(scale * rotor));
                        if n >= 2
                            plane = space.bivectorSubspace(u, v, planeWeight);
                            eplane = e.bivectorSubspace(u, v, planeWeight);
                            err = err + cmp(space.similitudeFromBivector(plane, scale), e.similitudeFromBivector(eplane, scale));
                            err = err + cmp(space.similitudeFromBivector(space.bivectorFromCoefficientsMatrix(planeSkew)), ...
                                e.similitudeFromBivector(e.bivectorFromCoefficientsMatrix(planeSkew)));
                        end
                        stats.item(others(k).Name).add(err);
                    end
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Similitude Construction vs Euclidean (relative deviations + normal bit mismatches)', stats);
        end

        % ----------------------------------------------- 13. generator conversion

        function runGeneratorConversionBenchmark(obj)
            %RUNGENERATORCONVERSIONBENCHMARK Generator / coefficient conversions and rotor logarithms.
            C = nuga.validations.CrossRepCommon;
            rd = @nuga.validations.CrossRepCommon.relativeDeviation;
            stats = obj.stats();
            n = obj.Dimensions;
            e = obj.EuclideanSpace;
            others = obj.NamedOthers;
            for trial = 1:obj.Trials
                try
                    c = C.randomSkew(obj.Random, n, 1.0);
                    symmetric = C.randomDense(obj.Random, n, n) + C.randomDense(obj.Random, n, n).';
                    perturbed = c + 1e-3 * symmetric;
                    smallRotor = C.referenceExp(0.2 * c);
                    rotor = C.referenceExp(c);
                    for k = 1:numel(others)
                        other = others(k).Space;
                        err = 0.0;
                        err = err + rd(other.bivectorIsometryGeneratorFromCoefficientsMatrix(c), ...
                            e.bivectorIsometryGeneratorFromCoefficientsMatrix(c));
                        err = err + rd(other.bivectorCoefficientsFromIsometryGeneratorMatrix(c), ...
                            e.bivectorCoefficientsFromIsometryGeneratorMatrix(c));
                        err = err + rd(other.bivectorCoefficientsFromIsometryGeneratorMatrix(perturbed), ...
                            e.bivectorCoefficientsFromIsometryGeneratorMatrix(perturbed));
                        err = err + rd(other.bivectorCoefficientsMatrixFromRotorMatrix(smallRotor), ...
                            e.bivectorCoefficientsMatrixFromRotorMatrix(smallRotor));
                        err = err + rd(other.bivectorIsometryGeneratorMatrixFromRotorMatrix(rotor), ...
                            e.bivectorIsometryGeneratorMatrixFromRotorMatrix(rotor));
                        stats.item(others(k).Name).add(err);
                    end
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Generator Conversion & Rotor Logarithms vs Euclidean (relative deviations)', stats);
        end

        % ------------------------------------------------------ 14. eigenspaces

        function runEigenspacesBenchmark(obj)
            %RUNEIGENSPACESBENCHMARK Standard, invariant and generalized eigenspaces of a dense and a defective map.
            EM = @nuga.validations.QuadraticSpacesEuclideanAccuracyEvaluator.eigenspaceMismatch;
            stats = obj.stats();
            n = obj.Dimensions;
            e = obj.EuclideanSpace;
            others = obj.NamedOthers;
            for trial = 1:obj.Trials
                try
                    m = obj.Random.realMatrix(n, n);
                    defective = obj.defectiveMap();
                    maps = {m, defective};
                    for k = 1:numel(others)
                        space = others(k).Space;
                        err = 0.0;
                        for t = 1:numel(maps)
                            lm = maps{t};
                            err = err + EM(e.getStandardEigenspaces(lm), space.getStandardEigenspaces(lm));
                            err = err + EM(e.getInvariantEigenspaces(lm), space.getInvariantEigenspaces(lm));
                            err = err + EM(e.getGeneralizedEigenspaces(lm), space.getGeneralizedEigenspaces(lm));
                        end
                        stats.item(others(k).Name).add(err);
                    end
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Eigenspace Decompositions vs Euclidean (eigenvalue pairs + subspace mismatches)', stats);
        end

        % ------------------------------------------------- 15. random generators

        function runRandomGeneratorBenchmark(obj)
            %RUNRANDOMGENERATORBENCHMARK Library random draws with the same seed (bit mismatches + deviations).
            stats = obj.stats();
            n = obj.Dimensions;
            grade = min(2, max(1, n - 1));
            others = obj.NamedOthers;
            for trial = 0:obj.Trials - 1
                try
                    for k = 1:numel(others)
                        stats.item(others(k).Name).add(obj.randomGeneratorErrors(others(k).Space, trial, grade));
                    end
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Random Generators vs Euclidean (same seed: bit mismatches + deviations)', stats);
        end

        function err = randomGeneratorErrors(obj, space, trial, grade)
            %RANDOMGENERATORERRORS The random factories of space vs the Euclidean ones with the same seed (trial counted from 0).
            C = nuga.validations.CrossRepCommon;
            g = @nuga.validations.QuadraticSpacesEuclideanAccuracyEvaluator.rngFor;
            sb = @nuga.validations.QuadraticSpacesEuclideanAccuracyEvaluator.subspaceBitMismatches;
            n = obj.Dimensions;
            e = obj.EuclideanSpace;
            seed = 7919 * (trial + 1) + n;
            count = max(1, min(n, 1 + mod(trial, 3)));
            scale = 0.5 + obj.Random.nextDouble();
            err = 0.0;
            err = err + C.mismatch(space.randomScalar(g(seed)).Weight == e.randomScalar(g(seed)).Weight);
            err = err + sb(space.randomVector(g(seed), -2.0, 3.0), e.randomVector(g(seed), -2.0, 3.0));
            if n >= 2
                err = err + sb(space.randomBivectorSubspace(g(seed)), e.randomBivectorSubspace(g(seed)));
            end
            err = err + sb(space.randomHyperplane(g(seed)), e.randomHyperplane(g(seed)));
            err = err + sb(space.randomSubspace(grade, g(seed)), e.randomSubspace(grade, g(seed)));
            err = err + C.bitMismatches(space.randomBivector(g(seed)).CoefficientsMatrix, ...
                e.randomBivector(g(seed)).CoefficientsMatrix);
            err = err + C.bitMismatches(space.randomBivectorIsometryGeneratorMatrix(g(seed), -1.0, 1.0), ...
                e.randomBivectorIsometryGeneratorMatrix(g(seed), -1.0, 1.0));
            err = err + C.bitMismatches(space.randomOrthonormalMatrix(g(seed), -1.0, 1.0), ...
                e.randomOrthonormalMatrix(g(seed), -1.0, 1.0));
            s = space.randomSimilitude(g(seed), count, scale);
            se = e.randomSimilitude(g(seed), count, scale);
            err = err + C.relativeDeviation(s.getSimilarityMatrix(), se.getSimilarityMatrix());
            err = err + C.mismatch(s.ScalingFactor == se.ScalingFactor);
            err = err + C.bitMismatches(s.ReflectionVectorsMatrix, se.ReflectionVectorsMatrix);
            q = double(space.randomOrthonormalMatrix());
            err = err + norm(q.' * q - eye(n), 'fro') / n;
        end

        % ------------------------------------- 16. coordinate transforms and text

        function runCoordinateTransformTextBenchmark(obj)
            %RUNCOORDINATETRANSFORMTEXTBENCHMARK Metric coordinate transforms and GA text / LaTeX of vectors.
            C = nuga.validations.CrossRepCommon;
            stats = obj.stats();
            n = obj.Dimensions;
            e = obj.EuclideanSpace;
            subscripts = arrayfun(@(i) sprintf('e%d', i), 0:n - 1, 'UniformOutput', false);   % Python f"e{i}", i in range(n)
            others = obj.NamedOthers;
            for trial = 1:obj.Trials
                try
                    v = obj.Random.realVector(n);
                    for k = 1:numel(others)
                        space = others(k).Space;
                        err = 0.0;
                        t = space.getMetricCoordinateTransform();
                        et = e.getMetricCoordinateTransform();
                        if isempty(t) || isempty(et)        % Python None
                            err = err + 1.0;
                        else
                            t = double(t);
                            err = err + C.relativeDeviation(t, et);
                            err = err + norm(t.' * t - e.getMetricMatrix(), 'fro');
                        end
                        err = err + C.mismatch(strcmp(space.toGaText(v), e.toGaText(v)));
                        err = err + C.mismatch(strcmp(space.toGaLatex(v), e.toGaLatex(v)));
                        err = err + C.mismatch(strcmp(space.toGaText(v, subscripts), e.toGaText(v, subscripts)));
                        err = err + C.mismatch(strcmp(space.toGaLatex(v, subscripts), e.toGaLatex(v, subscripts)));
                        stats.item(others(k).Name).add(err);
                    end
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Coordinate Transform & GA Text vs Euclidean (deviations + text mismatches)', stats);
        end

        % ---------------------------------------- 17. representation-specific members

        function runRepresentationSpecificApiBenchmark(obj)
            %RUNREPRESENTATIONSPECIFICAPIBENCHMARK Sylvester base-space maps (identity maps here) and metric orthogonalization.
            C = nuga.validations.CrossRepCommon;
            stats = obj.stats();
            n = obj.Dimensions;
            columns = min(n, 4);
            for trial = 1:obj.Trials
                try
                    v = obj.Random.realVector(n);
                    frame = C.randomDense(obj.Random, n, columns);
                    square = obj.Random.realMatrix(n, n);
                    form = C.randomDense(obj.Random, n, n) + C.randomDense(obj.Random, n, n).';
                    biv = C.randomSkew(obj.Random, n, 1.0);
                    sylvester = obj.sylvesterApiErrors(v, frame, square, form, biv);
                    stats.item('Canonical').add(0.0);
                    stats.item('Sylvester').add(sylvester);
                    stats.item('Witt').add(0.0);
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Representation-Specific Members vs Euclidean Metric (identity maps + orthogonalization)', ...
                stats);
        end

        function err = sylvesterApiErrors(obj, v, frame, square, form, biv)
            %SYLVESTERAPIERRORS The Sylvester base-space maps (identities for M = I) and metric orthogonal bases.
            s = obj.SylvesterSpace;
            bm = @nuga.validations.CrossRepCommon.bitMismatches;
            err = 0.0;
            err = err + bm(s.mapVectorToBaseSpace(v), v) + bm(s.mapVectorFromBaseSpace(v), v);
            err = err + bm(s.mapColumnVectorsToBaseSpace(frame), frame) + bm(s.mapColumnVectorsFromBaseSpace(frame), frame);
            err = err + bm(s.mapOperatorToBaseSpace(square), square) + bm(s.mapOperatorFromBaseSpace(square), square);
            err = err + bm(s.mapBilinearFormToBaseSpace(form), form) + bm(s.mapBilinearFormFromBaseSpace(form), form);
            err = err + bm(s.mapBivectorToBaseSpace(biv), biv) + bm(s.mapBivectorFromBaseSpace(biv), biv);
            err = err + bm(s.mapToDiagonal(v), v) + bm(s.mapFromDiagonal(v), v);
            err = err + bm(s.mapToDiagonal(frame), frame) + bm(s.mapFromDiagonal(frame), frame);
            err = err + bm(s.mapVectorFromBaseSpace(s.mapVectorToBaseSpace(v)), v);
            err = err + bm(s.mapColumnVectorsFromBaseSpace(s.mapColumnVectorsToBaseSpace(frame)), frame);
            err = err + bm(s.mapOperatorFromBaseSpace(s.mapOperatorToBaseSpace(square)), square);
            err = err + obj.metricOrthogonalizationErrors(s.getMetricOrthogonalBasis(frame), frame);
            err = err + obj.metricOrthogonalizationErrors(s.getMetricOrthogonalBasisViaMgs(frame), frame);
        end

        function err = metricOrthogonalizationErrors(obj, orthogonal, basis)
            %METRICORTHOGONALIZATIONERRORS Off-diagonal Gram mass of the orthogonalized frame plus its span mismatch.
            g = double(obj.SylvesterSpace.getMetricGramMatrix(orthogonal));
            off = sum(sum(abs(tril(g, -1))));
            err = off + nuga.validations.CrossRepCommon.spanMismatch(orthogonal, basis);
        end
    end

    % ================================================================== module functions
    methods (Static)
        function r = subspaceMismatch(actual, expected)
            %SUBSPACEMISMATCH Dimension mismatch + relative weight deviation + span mismatch of the bases.
            C = nuga.validations.CrossRepCommon;
            r = C.mismatch(actual.SubspaceDimensions == expected.SubspaceDimensions) ...
                + C.relativeDeviation(double(actual.Weight), double(expected.Weight)) ...
                + C.spanMismatch(C.basisMatrix(actual), C.basisMatrix(expected));
        end

        function r = subspaceBitMismatches(actual, expected)
            %SUBSPACEBITMISMATCHES Dimension mismatch + weight bit mismatch + basis bit mismatches.
            C = nuga.validations.CrossRepCommon;
            r = C.mismatch(actual.SubspaceDimensions == expected.SubspaceDimensions) ...
                + C.mismatch(double(actual.Weight) == double(expected.Weight)) ...
                + C.bitMismatches(C.basisMatrix(actual), C.basisMatrix(expected));
        end
    end

    methods (Static, Hidden)
        function parts = detParts(data)
            %DETPARTS [value, 1/value (Inf for 0), logAbs] of a MetricMatrixDeterminant row [sign, logAbs, value].
            logAbs = data(2);
            value = data(3);
            if value == 0
                inverse = Inf;
            else
                inverse = 1.0 / double(value);
            end
            parts = [double(value), inverse, double(logAbs)];
        end

        function tf = throws(action)
            %THROWS True when action() throws (Python _throws; any error counts).
            try
                action();
            catch
                tf = true;
                return;
            end
            tf = false;
        end

        function r = differs(a, b, penalty)
            %DIFFERS 0 when a == b, penalty otherwise.
            if a == b
                r = 0.0;
            else
                r = penalty;
            end
        end

        function r = pairErrors(actual, expected)
            %PAIRERRORS [subspaceMismatch, subspaceBitMismatches] of two blades (the Python compare closure).
            r = [nuga.validations.QuadraticSpacesEuclideanAccuracyEvaluator.subspaceMismatch(actual, expected), ...
                nuga.validations.QuadraticSpacesEuclideanAccuracyEvaluator.subspaceBitMismatches(actual, expected)];
        end

        function err = eigenspaceMismatch(expected, actual)
            %EIGENSPACEMISMATCH Greedy eigenvalue pairing within 1e-6*max(1, |lambda|); paired subspaces by subspaceMismatch.
            %   expected, actual: eigenspace struct arrays (Eigenvalue, Subspace), in insertion order.
            err = 0.0;
            used = false(1, numel(actual));
            for i = 1:numel(expected)
                lam = expected(i).Eigenvalue;
                tol = 1e-6 * max(1.0, abs(lam));
                index = 0;
                for j = 1:numel(actual)
                    if ~used(j) && abs(actual(j).Eigenvalue - lam) <= tol
                        index = j;
                        break;
                    end
                end
                if index == 0
                    err = err + 1.0;
                    continue;
                end
                used(index) = true;
                err = err + nuga.validations.QuadraticSpacesEuclideanAccuracyEvaluator.subspaceMismatch( ...
                    actual(index).Subspace, expected(i).Subspace);
            end
            err = err + sum(~used);
        end

        function g = rngFor(seed)
            %RNGFOR The random source of a library draw (oracle_common.rng: CsRandom(seed).generator).
            g = nuga.validations.CsRandom(seed).Generator;
        end
    end

    methods (Hidden)
        function s = stats(obj) %#ok<MANU>
            %STATS A new PerSpaceStatistics over Canonical, Sylvester and Witt (Python _stats).
            s = nuga.validations.PerSpaceStatistics(nuga.validations.QuadraticSpacesEuclideanAccuracyEvaluator.NAMES);
        end
    end
end
