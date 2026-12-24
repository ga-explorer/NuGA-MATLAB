classdef QuadraticSpacesWittAccuracyEvaluator < nuga.validations.CrossRepresentationEvaluatorBase
    %QUADRATICSPACESWITTACCURACYEVALUATOR Cross-representation accuracy of the space API (Witt reference).
    %   Port of validations/quadratic_spaces_witt.py (C# Spaces/QuadraticSpacesWittAccuracyEvaluator.cs).
    %   WittQuadraticSpace(p, q) is the reference. CanonicalQuadraticSpace (toCanonicalSpace) and
    %   SylvesterQuadraticSpace (toSylvesterSpace) carry the same signature in other coordinates.
    %   The Witt metric is M_W = H*M_C*H' with H = getHadamardMatrix() orthogonal; y_C = H'*x_W
    %   maps Witt coordinates to canonical ones. The Sylvester space built from the Witt space has
    %   the same metric in the same coordinates (identity frame).
    %
    %   Geometric results are compared in Witt coordinates (inputs go in through fromWitt, outputs
    %   come back through toWitt); index-defined results (basis vectors and subspaces,
    %   pseudoscalar, coordinate constructors, seeded random draws, GA text) are compared number
    %   for number. Each benchmark keeps one statistics object for Canonical and one for
    %   Sylvester; a maximum error above the display tolerance (1e-7) is flagged.
    %
    %   e = nuga.validations.QuadraticSpacesWittAccuracyEvaluator(wittSpace, name, trials, seed);
    %   e.Out = @(s) [];             % optional: silence the report
    %   results = e.runFullBenchmark();
    %
    %   evaluators = nuga.validations.QuadraticSpacesWittAccuracyEvaluator.runFullBenchmarks( ...
    %       trials, seed, minDimensions, maxDimensions)
    %   [bad, evaluators] = nuga.validations.QuadraticSpacesWittAccuracyEvaluator.runCrossSpacesWitt( ...
    %       minDimensions, maxDimensions, trials, seed)      % the "cross-spaces-witt" CLI suite
    %
    %   MATLAB notes: lists of (name, space, frame) are struct arrays (Name, Space, Frame); the
    %   "worst per check" tables are containers.Map (printed in sorted key order); the per-trial
    %   breakdowns are k x 2 cells {check, error}. Library random draws get the RandStream
    %   nuga.validations.CsRandom(seed).Generator (Python oracle_common.rng) through the Hidden
    %   static rng, and getSpaces gives the list of OracleCommon.getWittConfigurations without
    %   loading OracleCommon (which needs the Symbolic Math Toolbox).

    properties (SetAccess = protected)
        WittSpace               % nuga.WittQuadraticSpace (reference)
        CanonicalSpace          % wittSpace.toCanonicalSpace()
        SylvesterSpace          % wittSpace.toSylvesterSpace()
        WittMetric              % M_W
        WittMetricInverse       % inverse of M_W
        Hadamard                % H
        CanonicalFrame          % CoordinateFrame(H)
        IdentityFrame           % CrossRepCommon.IDENTITY_FRAME
    end

    properties (Dependent)
        NamedOthers             % struct array (Name, Space, Frame): Canonical, then Sylvester
    end

    % ============================================================== construction
    methods
        function obj = QuadraticSpacesWittAccuracyEvaluator(wittSpace, spaceName, trials, seed)
            %QUADRATICSPACESWITTACCURACYEVALUATOR Evaluator(wittSpace, spaceName = '', trials = 1000, seed = 42).
            %   An empty or blank spaceName becomes 'Witt(p,q)'.
            if nargin < 2 || isempty(spaceName)
                spaceName = '';
            end
            if nargin < 3 || isempty(trials)
                trials = 1000;
            end
            if nargin < 4 || isempty(seed)
                seed = 42;
            end
            spaceName = char(spaceName);
            if isempty(strtrim(spaceName))
                spaceName = sprintf('Witt(%d,%d)', wittSpace.PositiveDimensions, wittSpace.NegativeDimensions);
            end
            obj@nuga.validations.CrossRepresentationEvaluatorBase(spaceName, wittSpace.Dimensions, trials, seed);
            obj.WittSpace = wittSpace;
            obj.CanonicalSpace = wittSpace.toCanonicalSpace();
            obj.SylvesterSpace = wittSpace.toSylvesterSpace();
            obj.WittMetric = double(wittSpace.getMetricMatrix());
            obj.WittMetricInverse = double(wittSpace.getMetricMatrixInverse());
            obj.Hadamard = double(wittSpace.getHadamardMatrix());
            obj.CanonicalFrame = nuga.validations.CoordinateFrame(obj.Hadamard);
            obj.IdentityFrame = nuga.validations.CrossRepCommon.IDENTITY_FRAME;
        end

        function others = get.NamedOthers(obj)
            others = struct('Name', {'Canonical', 'Sylvester'}, ...
                'Space', {obj.CanonicalSpace, obj.SylvesterSpace}, ...
                'Frame', {obj.CanonicalFrame, obj.IdentityFrame});
        end
    end

    methods (Static)
        function configs = getSpaces(minDim, maxDim)
            %GETSPACES Struct array (Name, Space) of the Witt configurations (OracleCommon.getWittConfigurations).
            configs = nuga.validations.QuadraticSubspacesWittAccuracyEvaluator.getSpaces(minDim, maxDim);
        end

        function evaluators = runFullBenchmarks(trials, seed, minDimensions, maxDimensions)
            %RUNFULLBENCHMARKS Run every configuration of getSpaces(minDimensions, maxDimensions).
            %   runFullBenchmarks(trials = 1000, seed = 42, minDimensions = 2, maxDimensions = 12)
            %   returns a cell array of evaluators.
            if nargin < 1 || isempty(trials)
                trials = 1000;
            end
            if nargin < 2 || isempty(seed)
                seed = 42;
            end
            if nargin < 3 || isempty(minDimensions)
                minDimensions = 2;
            end
            if nargin < 4 || isempty(maxDimensions)
                maxDimensions = 12;
            end
            evaluators = {};
            configs = nuga.validations.QuadraticSpacesWittAccuracyEvaluator.getSpaces(minDimensions, maxDimensions);
            for k = 1:numel(configs)
                e = nuga.validations.QuadraticSpacesWittAccuracyEvaluator(configs(k).Space, configs(k).Name, ...
                    trials, seed);
                e.runFullBenchmark();
                evaluators{end + 1} = e; %#ok<AGROW>
            end
        end

        function [bad, evaluators] = runCrossSpacesWitt(minDimensions, maxDimensions, trials, seed)
            %RUNCROSSSPACESWITT The "cross-spaces-witt" command-line suite (validations/__main__.py, _oracle).
            %   runCrossSpacesWitt(minDimensions = 2, maxDimensions = 8, trials = 1000, seed = 42):
            %   runs runFullBenchmarks over [minDimensions, maxDimensions], returns the number of
            %   failing benchmarks (and the evaluators) and prints
            %   "cross-spaces-witt: <bad> unexpected failures".
            if nargin < 1 || isempty(minDimensions)
                minDimensions = 2;
            end
            if nargin < 2 || isempty(maxDimensions)
                maxDimensions = 8;
            end
            if nargin < 3 || isempty(trials)
                trials = 1000;
            end
            if nargin < 4 || isempty(seed)
                seed = 42;
            end
            evaluators = nuga.validations.QuadraticSpacesWittAccuracyEvaluator.runFullBenchmarks( ...
                trials, seed, minDimensions, maxDimensions);
            bad = 0;
            for k = 1:numel(evaluators)
                bad = bad + numel(evaluators{k}.failures());
            end
            fprintf('cross-spaces-witt: %d unexpected failures\n', bad);
        end
    end

    % ============================================================== driver, reference implementations
    methods
        function list = benchmarks(obj)
            %BENCHMARKS The eighteen benchmarks in the C# order (cell array of function handles).
            list = {@() obj.runMetricDataBenchmark(), @() obj.runKernelArithmeticBenchmark(), ...
                @() obj.runNullVectorDecisionBenchmark(), @() obj.runBasisFrameBenchmark(), ...
                @() obj.runPredicateDecisionBenchmark(), @() obj.runSimilarityDetectionBenchmark(), ...
                @() obj.runOptimalMapsBenchmark(), @() obj.runSubspaceConstructionBenchmark(), ...
                @() obj.runBasisSubspacesCatalogBenchmark(), @() obj.runSubspaceFromDictionaryBenchmark(), ...
                @() obj.runBivectorConstructionBenchmark(), @() obj.runSimilitudeConstructionBenchmark(), ...
                @() obj.runGeneratorConversionBenchmark(), @() obj.runEigenspacesBenchmark(), ...
                @() obj.runRandomGeneratorBenchmark(), @() obj.runCoordinateTransformTextBenchmark(), ...
                @() obj.runSylvesterConversionBenchmark(), @() obj.runSylvesterBaseSpaceMapBenchmark()};
        end

        function results = runFullBenchmark(obj)
            %RUNFULLBENCHMARK Print the header, run every benchmark; returns Results (cell of BenchmarkResult).
            w = obj.WittSpace;
            obj.Out(sprintf(['--- Accuracy Benchmark: Witt Metric Cross-Representation [%s] (dim=%d, ' ...
                'signature (%d, %d, 0)) over %d trials ---'], obj.SpaceName, obj.Dimensions, ...
                w.PositiveDimensions, w.NegativeDimensions, obj.Trials));
            obj.Out('    WittQuadraticSpace (reference) vs CanonicalQuadraticSpace / SylvesterQuadraticSpace');
            obj.Out('');
            list = obj.benchmarks();
            for k = 1:numel(list)
                list{k}();
            end
            results = obj.Results;
        end

        function g = randomMetricSkewGenerator(obj, frobeniusNorm)
            %RANDOMMETRICSKEWGENERATOR randomSkew(n, frobeniusNorm) * M_W: a random metric-skew generator.
            g = nuga.validations.CrossRepCommon.randomSkew(obj.Random, obj.Dimensions, frobeniusNorm) * obj.WittMetric;
        end

        function r = referenceMetricReflection(obj, normal)
            %REFERENCEMETRICREFLECTION I - (2 / <n, n>) * n * (M n)': the M-reflection of a non-null normal.
            %   A null normal raises nuga:ZeroDivisionError (Python float division by zero).
            normal = double(normal(:));
            mn = obj.WittMetric * normal;
            nn = normal.' * mn;
            if nn == 0
                error('nuga:ZeroDivisionError', 'float division by zero');
            end
            r = eye(obj.Dimensions) - (2.0 / nn) * (normal * mn.');
        end

        function result = referenceMetricReflectionProduct(obj, normals)
            %REFERENCEMETRICREFLECTIONPRODUCT Product of the reflections of the columns (near-null ones shifted by M n).
            result = eye(obj.Dimensions);
            for col = 1:size(normals, 2)
                normal = normals(:, col);
                mn = obj.WittMetric * normal;
                if abs(normal.' * mn) < 0.25 * (normal.' * normal)
                    normal = normal + mn;
                end
                result = result * obj.referenceMetricReflection(normal);
            end
        end

        function r = metricIsometryResidual(obj, m)
            %METRICISOMETRYRESIDUAL norm(m'*(M*m) - M) / max(1, norm(m)^2) (Frobenius norms).
            m = double(m);
            nrm = norm(m, 'fro');
            r = norm(m.' * (obj.WittMetric * m) - obj.WittMetric, 'fro') / max(1.0, nrm * nrm);
        end

        function f = randomStrictOrthonormalFrame(obj, columns)
            %RANDOMSTRICTORTHONORMALFRAME A random orthonormal frame of the positive Hadamard block (M-orthonormal).
            positive = obj.WittSpace.PositiveDimensions;
            block = obj.Hadamard(:, 1:positive);
            rotation = obj.Random.orthogonalMatrix(positive, columns);
            f = block * rotation;
        end

        function m = separatedRealMap(obj)
            %SEPARATEDREALMAP Q*diag(2, 3, ..., n + 1)*Q' for a random orthogonal Q (well separated real spectrum).
            n = obj.Dimensions;
            d = diag((0:n - 1) + 2.0);
            q = obj.Random.orthogonalMatrix(n);
            m = q * (d * q.');
        end
    end

    % ============================================================== benchmarks
    methods
        % -- 1. metric data -------------------------------------------------------------------------
        function runMetricDataBenchmark(obj)
            %RUNMETRICDATABENCHMARK Metric matrices, determinant, items and classification flags vs Witt.
            C = nuga.validations.CrossRepCommon;
            Q = @nuga.validations.QuadraticSpacesWittAccuracyEvaluator.differ;
            stats = obj.stats();
            w = obj.WittSpace;
            [det0, det1, det2] = obj.detParts(w.MetricMatrixDeterminant);
            n = obj.Dimensions;
            others = obj.NamedOthers;
            for k = 1:numel(others)
                name = others(k).Name;
                other = others(k).Space;
                c = others(k).Frame;
                err = 0.0;
                expectedMetric = c.operatorFromWitt(obj.WittMetric);
                expectedInverse = c.operatorFromWitt(obj.WittMetricInverse);
                err = err + 10.0 * Q(other.IsEuclidean, w.IsEuclidean);
                err = err + C.relativeDeviation(other.getMetricMatrix(), expectedMetric);
                err = err + C.relativeDeviation(other.getMetricMatrixInverse(), expectedInverse);
                err = err + C.relativeDeviation(other.getMetricMatrixDiagonal(), diag(expectedMetric));
                [o0, o1, o2] = obj.detParts(other.MetricMatrixDeterminant);
                err = err + abs(o0 - det0) + abs(o1 - det1) + abs(o2 - det2);
                for i = 1:n
                    err = err + abs(other.metricMatrixDiagonalItem(i) - expectedMetric(i, i));
                    for j = 1:n
                        err = err + abs(other.metricMatrixItem(i, j) - expectedMetric(i, j));
                    end
                end
                err = err + Q(other.MetricRank, w.MetricRank);
                err = err + abs(other.MetricEntryScale - w.MetricEntryScale);
                err = err + Q(other.isValid(), w.isValid());
                flags = {'IsPositiveDefinite', 'IsNegativeDefinite', 'IsDefinite', 'IsDegenerate', ...
                    'IsPseudoEuclidean', 'IsNonEuclidean'};
                for f = 1:numel(flags)
                    err = err + Q(other.(flags{f}), w.(flags{f}));
                end
                err = err + Q(other.MetricCheckTolerance, w.MetricCheckTolerance);
                og = other.BaseGrassmannSpace;
                wg = w.BaseGrassmannSpace;
                err = err + Q(og.Dimensions, wg.Dimensions);
                err = err + Q(og.Tolerances.Zero, wg.Tolerances.Zero);
                err = err + Q(og.MetricCheckTolerance, wg.MetricCheckTolerance);
                err = err + abs(other.inversePseudoscalarWeight() - w.inversePseudoscalarWeight());
                err = err + Q(other.Tolerances.Zero, w.Tolerances.Zero);
                err = err + Q(other.Tolerances.Geometric, w.Tolerances.Geometric);
                err = err + obj.representationMetricDataErrors(name);
                stats.item(name).add(err);
            end
            obj.printResults('Metric Data & Classification Flags vs Witt (mismatches + deviations)', stats);
            obj.printWittLayoutErrors();
        end

        % -- 2. kernel arithmetic -------------------------------------------------------------------
        function runKernelArithmeticBenchmark(obj)
            %RUNKERNELARITHMETICBENCHMARK Inner products, norms, Gram and metric products vs compensated references.
            C = nuga.validations.CrossRepCommon;
            arithmetic = obj.stats();
            transport = obj.stats();
            wittStats = nuga.validations.DataStatistics();
            n = obj.Dimensions;
            columns = min(n, 4);
            others = obj.NamedOthers;
            metrics = cell(1, numel(others));
            for k = 1:numel(others)
                metrics{k} = double(others(k).Space.getMetricMatrix());
            end
            for trial = 1:obj.Trials
                try
                    u = C.randomWideRangeArray(obj.Random, n);
                    v = C.randomWideRangeArray(obj.Random, n);
                    b = C.randomDense(obj.Random, n, columns);
                    wittStats.add(obj.kernelArithmeticError(obj.WittSpace, obj.WittMetric, u, v, b));
                    for k = 1:numel(others)
                        name = others(k).Name;
                        c = others(k).Frame;
                        uo = c.fromWitt(u);
                        vo = c.fromWitt(v);
                        bo = c.columnsFromWitt(b);
                        arithmetic.item(name).add(obj.kernelArithmeticError(others(k).Space, metrics{k}, uo, vo, bo));
                        transport.item(name).add(obj.kernelTransportError(metrics{k}, uo, vo, u, v));
                    end
                catch
                    arithmetic.addAll(10.0);
                    transport.addAll(10.0);
                    wittStats.add(10.0);
                end
            end
            title = 'Kernel Arithmetic vs Compensated Reference on Own Input (normwise relative errors)';
            obj.printResults(title, arithmetic);
            obj.printReferenceLine('Witt ref', wittStats, title);
            obj.printResults('Kernel Input Transport: exact values on FromWitt(x) vs on x (normwise relative errors)', ...
                transport);
        end

        % -- 3. null-vector decisions ---------------------------------------------------------------
        function runNullVectorDecisionBenchmark(obj)
            %RUNNULLVECTORDECISIONBENCHMARK isNullVector on zero, near-null, non-null and isotropic vectors vs Witt.
            stats = obj.stats();
            w = obj.WittSpace;
            zeroTol = w.Tolerances.Zero;
            zero = zeros(obj.Dimensions, 1);
            others = obj.NamedOthers;
            for trial = 1:obj.Trials
                try
                    v = obj.Random.realVector(obj.Dimensions);
                    direction = v / norm(v);
                    nearNull = direction * (2.0 * obj.Random.nextDouble() * zeroTol);
                    nearNonNull = direction * ((2.0 + 2.0 * obj.Random.nextDouble()) * zeroTol);
                    isotropic = double(w.basisVector(1));
                    for k = 1:numel(others)
                        other = others(k).Space;
                        c = others(k).Frame;
                        errors = 0.0;
                        xs = {zero, nearNull, nearNonNull, v, isotropic};
                        for t = 1:numel(xs)
                            errors = errors + obj.differ(w.isNullVector(xs{t}), other.isNullVector(c.fromWitt(xs{t})));
                        end
                        stats.item(others(k).Name).add(errors);
                    end
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Null Vector Decisions vs Witt (disagreements)', stats);
        end

        % -- 4. basis frames ------------------------------------------------------------------------
        function runBasisFrameBenchmark(obj)
            %RUNBASISFRAMEBENCHMARK Basis vectors, basis column matrices, reciprocal frames and frame validation vs Witt.
            C = nuga.validations.CrossRepCommon;
            stats = obj.stats();
            n = obj.Dimensions;
            w = obj.WittSpace;
            columns = min(n, 4);
            indices = unique([1, floor(n / 2) + 1, n], 'stable');
            others = obj.NamedOthers;
            for trial = 1:obj.Trials
                try
                    frame = C.randomDense(obj.Random, n, columns);
                    mismatched = C.randomDense(obj.Random, n, columns + 1);
                    wittAccepts = obj.accepts(w, frame, frame);
                    wittRejects = ~obj.accepts(w, frame, mismatched);
                    for k = 1:numel(others)
                        other = others(k).Space;
                        c = others(k).Frame;
                        err = 0.0;
                        for i = 1:n
                            err = err + C.bitMismatches(other.basisVector(i), w.basisVector(i));
                        end
                        if n >= 2
                            err = err + C.bitMismatches(other.basisColumnVectors(1, n), w.basisColumnVectors(1, n));
                        end
                        err = err + C.bitMismatches(other.basisColumnVectors(indices), w.basisColumnVectors(indices));
                        err = err + C.relativeDeviation( ...
                            c.columnsToWitt(other.getReciprocalFrame(c.columnsFromWitt(frame))), ...
                            w.getReciprocalFrame(frame));
                        otherAccepts = obj.accepts(other, c.columnsFromWitt(frame), c.columnsFromWitt(frame));
                        otherRejects = ~obj.accepts(other, c.columnsFromWitt(frame), c.columnsFromWitt(mismatched));
                        err = err + obj.differ(otherAccepts, wittAccepts);
                        err = err + obj.differ(otherRejects, wittRejects);
                        stats.item(others(k).Name).add(err);
                    end
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Basis Frames & Reciprocal Frames vs Witt (bit mismatches + deviations)', stats);
        end

        % -- 5. predicate decisions -----------------------------------------------------------------
        function runPredicateDecisionBenchmark(obj)
            %RUNPREDICATEDECISIONBENCHMARK Isometry, orthonormality, skew-symmetry and exp-image decisions vs Witt.
            C = nuga.validations.CrossRepCommon;
            stats = obj.stats();
            n = obj.Dimensions;
            w = obj.WittSpace;
            columns = min(w.PositiveDimensions, 3);
            negIdentity = -eye(n);
            isometryTol = max(w.Tolerances.Geometric, 64.0 * C.MACHINE_EPSILON * max(1, n));
            zeroTol = w.Tolerances.Zero;
            negOnCut = C.hasEigenvalueOnNegativeAxis(negIdentity);
            others = obj.NamedOthers;
            for trial = 1:obj.Trials
                try
                    generator = obj.randomMetricSkewGenerator(1.0);
                    rotor = C.referenceExp(generator);
                    reflectionCount = 1 + obj.Random.next(max(1, n));
                    improper = obj.referenceMetricReflectionProduct(C.randomDense(obj.Random, n, reflectionCount));
                    rotorOnCut = C.hasEigenvalueOnNegativeAxis(rotor);
                    improperOnCut = C.hasEigenvalueOnNegativeAxis(improper);
                    if obj.Random.next(2) == 0
                        margin = 0.25;
                    else
                        margin = 4.0;
                    end
                    nearIsometry = (1.0 + margin * isometryTol) * rotor;
                    dense = obj.Random.realMatrix(n, n);
                    if columns > 0
                        orthonormal = obj.randomStrictOrthonormalFrame(columns);
                    else
                        orthonormal = zeros(n, 0);
                    end
                    first = C.randomDense(obj.Random, n, n);
                    second = C.randomDense(obj.Random, n, n);
                    symmetric = first + second.';
                    symmetric = symmetric / norm(symmetric, 'fro');
                    if obj.Random.next(2) == 0
                        skewMargin = 0.1;
                    else
                        skewMargin = 10.0;
                    end
                    nearSkew = generator + (skewMargin * zeroTol) * symmetric;
                    euclideanSkew = C.randomSkew(obj.Random, n, 1.0);
                    for k = 1:numel(others)
                        other = others(k).Space;
                        c = others(k).Frame;
                        op = @(x) c.operatorFromWitt(x);
                        cols = @(x) c.columnsFromWitt(x);
                        agree = @(f, x, g) nuga.validations.QuadraticSpacesWittAccuracyEvaluator.differ( ...
                            f(w, x), f(other, g(x)));

                        e = 0.0;
                        e = e + agree(@(s, x) s.isMetricIsometry(x), nearIsometry, op);
                        e = e + agree(@(s, x) s.isIsometryMap(x), rotor, op);
                        e = e + agree(@(s, x) s.isIsometryMap(x), improper, op);
                        e = e + agree(@(s, x) s.isIsometryMap(x), dense, op);
                        e = e + agree(@(s, x) s.isAntiIsometryMap(x), negIdentity, op);
                        e = e + agree(@(s, x) s.isAntiIsometryMap(x), dense, op);
                        if columns > 0
                            e = e + agree(@(s, x) s.isMetricOrthonormal(x), orthonormal, cols);
                            e = e + agree(@(s, x) s.isMetricPseudoOrthonormal(x), orthonormal, cols);
                            e = e + agree(@(s, x) s.checkColumnEuclideanGram(x, false), orthonormal, cols);
                            e = e + agree(@(s, x) s.checkColumnEuclideanGram(x, true), orthonormal, cols);
                        end
                        e = e + agree(@(s, x) s.isMetricOrthonormal(x), dense, cols);
                        e = e + agree(@(s, x) s.gramMatchesEuclidean(x, 1.0), rotor, op);
                        e = e + agree(@(s, x) s.gramMatchesEuclidean(x, 1.0), dense, op);
                        e = e + agree(@(s, x) s.gramMatchesEuclidean(x, -1.0), dense, op);
                        xs = {generator, symmetric, nearSkew, euclideanSkew};
                        for t = 1:numel(xs)
                            e = e + agree(@(s, y) s.isMetricSkewSymmetric(y), xs{t}, op);
                        end
                        if ~rotorOnCut
                            e = e + agree(@(s, x) s.isBivectorExp(x), rotor, op);
                        end
                        if ~improperOnCut
                            e = e + agree(@(s, x) s.isBivectorExp(x), improper, op);
                        end
                        if ~negOnCut
                            e = e + agree(@(s, x) s.isBivectorExp(x), negIdentity, op);
                        end
                        stats.item(others(k).Name).add(e);
                    end
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Metric Predicate Decisions vs Witt (disagreements)', stats);
        end

        % -- 6. similarity detection ----------------------------------------------------------------
        function runSimilarityDetectionBenchmark(obj)
            %RUNSIMILARITYDETECTIONBENCHMARK Similarity ratios, decisions and scale estimates vs Witt.
            C = nuga.validations.CrossRepCommon;
            stats = obj.stats();
            n = obj.Dimensions;
            w = obj.WittSpace;
            others = obj.NamedOthers;
            for trial = 1:obj.Trials
                try
                    scale = 1.0 + obj.Random.nextDouble();
                    scaleSq = scale * scale;
                    s = scale * C.referenceExp(obj.randomMetricSkewGenerator(1.0));
                    dense = obj.Random.realMatrix(n, n);
                    [ratioRes, ratioSigma] = w.getSimilarityMapRatio(s);
                    [euRes, euSigma] = w.getEuclideanSimilarityMapRatio(s);
                    [isSim, simSigma] = w.isSimilarityMap(s);
                    reject = w.isSimilarityMap(dense);
                    scaleEst = w.estimateSimilarityScale(s);
                    scaleSqEst = w.estimateSimilarityScaleSquared(s);
                    for k = 1:numel(others)
                        other = others(k).Space;
                        c = others(k).Frame;
                        so = c.operatorFromWitt(s);
                        denseOther = c.operatorFromWitt(dense);
                        e = 0.0;
                        [r, sigma] = other.getSimilarityMapRatio(so);
                        e = e + abs(r - ratioRes) / max(1.0, scaleSq) + abs(sigma - ratioSigma) / ratioSigma;
                        [r, sigma] = other.getEuclideanSimilarityMapRatio(so);
                        e = e + abs(r - euRes) / max(1.0, scaleSq) + abs(sigma - euSigma) / euSigma;
                        [ok, sigma] = other.isSimilarityMap(so);
                        e = e + obj.differ(ok, isSim) + abs(sigma - simSigma) / simSigma;
                        e = e + obj.differ(other.isSimilarityMap(denseOther), reject);
                        e = e + abs(other.estimateSimilarityScale(so) - scaleEst) / scale;
                        e = e + abs(other.estimateSimilarityScaleSquared(so) - scaleSqEst) / scaleSq;
                        stats.item(others(k).Name).add(e);
                    end
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Similarity Detection vs Witt (deviations + decision disagreements)', stats);
        end

        % -- 7. optimal maps ------------------------------------------------------------------------
        function runOptimalMapsBenchmark(obj)
            %RUNOPTIMALMAPSBENCHMARK Optimal frame/subspace maps and alignBases vs exact fits and Witt quality.
            %   Each check scores 0/1 when the Witt reference throws (other throws too / not), 10 when
            %   only the other representation throws or the quality is not finite; the worst value of
            %   each check is printed per representation.
            C = nuga.validations.CrossRepCommon;
            stats = obj.stats();
            others = obj.NamedOthers;
            worst = struct();
            for k = 1:numel(others)
                worst.(others(k).Name) = C.worstTable();
            end
            n = obj.Dimensions;
            w = obj.WittSpace;
            columns = min(n, 4);
            % state shared with the nested functions score, align and alignQuality
            reference = [];
            c = [];
            other = [];
            worstOther = [];
            aligned = [];
            total = 0.0;
            aRot = [];
            bRot = [];
            aro = [];
            bro = [];
            for trial = 1:obj.Trials
                try
                    a = C.randomDense(obj.Random, n, columns);
                    b = C.randomDense(obj.Random, n, columns);
                    rotor = C.referenceExp(obj.randomMetricSkewGenerator(0.3));
                    aRot = C.randomDense(obj.Random, n, columns);
                    bRot = rotor * aRot;
                    count = 1 + obj.Random.next(max(1, n));
                    improper = obj.referenceMetricReflectionProduct(C.randomDense(obj.Random, n, count));
                    bImp = improper * aRot;
                    weights = zeros(columns, 1);
                    for j = 1:columns
                        weights(j) = 0.5 + obj.Random.nextDouble();
                    end
                    rotationScale = max(1.0, norm(bRot, 'fro'));
                    isometryScale = max(1.0, norm(bImp, 'fro'));
                    basisA = C.euclideanOrthonormalBasis(a);
                    basisB = C.euclideanOrthonormalBasis(b);

                    subspaceObjective = @(r) norm(r * basisA - basisB * (basisB.' * (r * basisA)), 'fro');
                    exactFit = @(r, target, scale) C.fitResidual(r, aRot, target) / scale ...
                        + obj.metricIsometryResidual(r);
                    sameQuality = @(r, ref) abs(subspaceObjective(r) - subspaceObjective(ref)) ...
                        / max(1.0, subspaceObjective(ref)) ...
                        + abs(obj.metricIsometryResidual(r) - obj.metricIsometryResidual(ref));

                    reference = containers.Map('KeyType', 'char', 'ValueType', 'any');
                    reference('GetOptimalFrameRotationMatrix') = {C.tryReference( ...
                        @() w.getOptimalFrameRotationMatrix(aRot, bRot))};
                    reference('GetOptimalFrameIsometryMatrix') = {C.tryReference( ...
                        @() w.getOptimalFrameIsometryMatrix(aRot, bImp))};
                    reference('GetOptimalFrameRotationMatrixViaNewton') = {C.tryReference( ...
                        @() w.getOptimalFrameRotationMatrixViaNewton(aRot, bRot))};
                    reference('GetOptimalFrameIsometryMatrixViaNewton') = {C.tryReference( ...
                        @() w.getOptimalFrameIsometryMatrixViaNewton(aRot, bImp))};
                    reference('GetOptimalFrameRotationMatrix (weighted)') = {C.tryReference( ...
                        @() w.getOptimalFrameRotationMatrix(aRot, bRot, weights))};
                    reference('GetOptimalFrameIsometryMatrix (weighted)') = {C.tryReference( ...
                        @() w.getOptimalFrameIsometryMatrix(aRot, bImp, weights))};
                    reference('GetOptimalSubspaceRotationMatrix') = {C.tryReference( ...
                        @() w.getOptimalSubspaceRotationMatrix(a, b))};
                    reference('GetOptimalSubspaceRotationMatrix (weighted)') = {C.tryReference( ...
                        @() w.getOptimalSubspaceRotationMatrix(a, b, weights))};
                    reference('AlignBases') = {C.tryReference(@() obj.secondOutput(@() w.alignBases(aRot, bRot)))};

                    for k = 1:numel(others)
                        name = others(k).Name;
                        other = others(k).Space;
                        c = others(k).Frame;
                        ao = c.columnsFromWitt(a);
                        bo = c.columnsFromWitt(b);
                        aro = c.columnsFromWitt(aRot);
                        bro = c.columnsFromWitt(bRot);
                        bio = c.columnsFromWitt(bImp);
                        worstOther = worst.(name);
                        aligned = [];
                        total = 0.0;

                        score('GetOptimalFrameRotationMatrix', @() other.getOptimalFrameRotationMatrix(aro, bro), ...
                            @(r, ~) exactFit(r, bRot, rotationScale));
                        score('GetOptimalFrameIsometryMatrix', @() other.getOptimalFrameIsometryMatrix(aro, bio), ...
                            @(r, ~) exactFit(r, bImp, isometryScale));
                        score('GetOptimalFrameRotationMatrixViaNewton', ...
                            @() other.getOptimalFrameRotationMatrixViaNewton(aro, bro), ...
                            @(r, ~) exactFit(r, bRot, rotationScale));
                        score('GetOptimalFrameIsometryMatrixViaNewton', ...
                            @() other.getOptimalFrameIsometryMatrixViaNewton(aro, bio), ...
                            @(r, ~) exactFit(r, bImp, isometryScale));
                        score('GetOptimalFrameRotationMatrix (weighted)', ...
                            @() other.getOptimalFrameRotationMatrix(aro, bro, weights), ...
                            @(r, ~) exactFit(r, bRot, rotationScale));
                        score('GetOptimalFrameIsometryMatrix (weighted)', ...
                            @() other.getOptimalFrameIsometryMatrix(aro, bio, weights), ...
                            @(r, ~) exactFit(r, bImp, isometryScale));
                        score('GetOptimalSubspaceRotationMatrix', ...
                            @() other.getOptimalSubspaceRotationMatrix(ao, bo), sameQuality);
                        score('GetOptimalSubspaceRotationMatrix (weighted)', ...
                            @() other.getOptimalSubspaceRotationMatrix(ao, bo, weights), sameQuality);
                        score('AlignBases', @align, @alignQuality);
                        stats.item(name).add(total);
                    end
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Optimal Maps & Alignment vs Exact Fit / Witt Quality (residuals + agreement)', stats);
            for k = 1:numel(others)
                obj.printWorstPerCheck(others(k).Name, worst.(others(k).Name));
            end

            function score(check, solve, quality)
                % Python score(): compare the other representation's solution with the Witt reference.
                held = reference(check);
                wittResult = held{1};
                try
                    result = c.operatorToWitt(solve());
                catch ME
                    if strcmp(ME.identifier, 'MATLAB:nomem')
                        rethrow(ME);
                    end
                    result = [];
                end
                if isempty(wittResult)
                    value = double(~isempty(result));
                elseif isempty(result)
                    value = 10.0;
                else
                    try
                        value = quality(result, wittResult);
                    catch
                        value = 10.0;
                    end
                    if ~isfinite(value)
                        value = 10.0;
                    end
                end
                total = total + value;
                current = 0.0;
                if isKey(worstOther, check)
                    current = worstOther(check);
                end
                if value > current
                    current = value;
                end
                worstOther(check) = current;
            end

            function sim = align()
                % Python align(): alignBases in the other representation; keeps the aligned frame in Witt coordinates.
                [alignedOther, sim] = other.alignBases(aro, bro);
                aligned = c.columnsToWitt(alignedOther);
            end

            function q = alignQuality(s, ~)
                % Python AlignBases quality: aligned vs s*aRot and vs bRot, plus the metric isometry residual of s.
                q = C.relativeDeviation(aligned, s * aRot) + C.relativeDeviation(aligned, bRot) ...
                    + obj.metricIsometryResidual(s);
            end
        end

        % -- 8. subspace construction ---------------------------------------------------------------
        function runSubspaceConstructionBenchmark(obj)
            %RUNSUBSPACECONSTRUCTIONBENCHMARK Blade factories (geometric and index-defined) vs Witt.
            stats = obj.stats();
            bitStats = obj.stats();
            n = obj.Dimensions;
            columns = min(n, 3);
            planeColumns = min(2, n);
            orthonormalColumns = min(2, obj.WittSpace.PositiveDimensions);
            breakdown = obj.entryList();
            for trial = 0:(obj.Trials - 1)
                try
                    planeBasis = obj.Random.orthogonalMatrix(n, planeColumns);
                    if n >= 2
                        a = planeBasis(:, 1);
                        b1 = planeBasis(:, 2);
                        planeSkew = a * b1.' - b1 * a.';
                    else
                        planeSkew = zeros(1, 1);
                    end
                    if orthonormalColumns > 0
                        metricOrthonormal = obj.randomStrictOrthonormalFrame(orthonormalColumns);
                    else
                        metricOrthonormal = zeros(n, 0);
                    end
                    vectorArray = zeros(n, 1);
                    for i = 1:n
                        vectorArray(i) = 2.0 * obj.Random.nextDouble() - 1.0;
                    end
                    x = struct();
                    x.Weight = 1.5 + obj.Random.nextDouble();
                    x.Vector = obj.Random.realVector(n);
                    x.SecondVector = obj.Random.realVector(n);
                    x.Normal = obj.Random.realVector(n);
                    x.VectorArray = vectorArray;
                    x.ShortArray = vectorArray(1:max(1, n - 1));
                    x.Basis = obj.Random.realMatrix(n, columns);
                    x.OrthonormalBasis = metricOrthonormal;
                    x.PlaneSkew = planeSkew;
                    if trial == 0
                        record = breakdown;
                    else
                        record = [];
                    end
                    [m, b] = obj.subspaceConstructionErrors(obj.CanonicalSpace, obj.CanonicalFrame, x, record);
                    stats.item('Canonical').add(m);
                    bitStats.item('Canonical').add(b);
                    [m, b] = obj.subspaceConstructionErrors(obj.SylvesterSpace, obj.IdentityFrame, x, []);
                    stats.item('Sylvester').add(m);
                    bitStats.item('Sylvester').add(b);
                catch
                    stats.addAll(10.0);
                    bitStats.addAll(10.0);
                end
            end
            obj.printResults('Subspace Construction vs Witt (dimensions / oriented weight / span)', stats);
            obj.printResults('Subspace Construction vs Witt (index-defined constructions, bit mismatches)', bitStats);
            obj.printBreakdown('Canonical (per construction, trial 0)', obj.entryCells(breakdown));
        end

        % -- 9. basis-subspace catalogues -----------------------------------------------------------
        function runBasisSubspacesCatalogBenchmark(obj)
            %RUNBASISSUBSPACESCATALOGBENCHMARK basisSubspaces() and basisSubspaces(grade) vs Witt, bit for bit.
            stats = obj.stats();
            stats.item('Canonical').add(obj.basisSubspacesCatalogErrors(obj.CanonicalSpace));
            stats.item('Sylvester').add(obj.basisSubspacesCatalogErrors(obj.SylvesterSpace));
            obj.printResults('Basis Subspace Catalogues vs Witt (bit mismatches)', stats);
        end

        % -- 10. subspace from blade terms ----------------------------------------------------------
        function runSubspaceFromDictionaryBenchmark(obj)
            %RUNSUBSPACEFROMDICTIONARYBENCHMARK subspaceFromBladeTerms of Plucker terms vs Witt.
            C = nuga.validations.CrossRepCommon;
            stats = obj.stats();
            n = obj.Dimensions;
            trials = min(obj.Trials, 20 * (n + 1));
            for trial = 0:(trials - 1)
                try
                    grade = mod(trial, n + 1);
                    if obj.Random.next(2) == 0
                        sgn = -1.0;
                    else
                        sgn = 1.0;
                    end
                    weight = sgn * (0.5 + 1.5 * obj.Random.nextDouble());
                    basis = C.randomDense(obj.Random, n, grade);
                    stats.item('Canonical').add(obj.subspaceFromDictionaryErrors( ...
                        obj.CanonicalSpace, obj.CanonicalFrame, basis, grade, weight));
                    stats.item('Sylvester').add(obj.subspaceFromDictionaryErrors( ...
                        obj.SylvesterSpace, obj.IdentityFrame, basis, grade, weight));
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Subspace From Blade Terms vs Witt (dimensions / oriented weight / span)', stats);
        end

        % -- 11. bivector construction --------------------------------------------------------------
        function runBivectorConstructionBenchmark(obj)
            %RUNBIVECTORCONSTRUCTIONBENCHMARK Bivector factories vs Witt (coefficient matrices).
            C = nuga.validations.CrossRepCommon;
            stats = obj.stats();
            n = obj.Dimensions;
            for trial = 1:obj.Trials
                try
                    x = struct();
                    x.Coefficients = C.randomSkew(obj.Random, n, 1.0);
                    x.Rotor = C.referenceExp(0.5 * obj.randomMetricSkewGenerator(1.0));
                    % Skew coefficients C are not a generator of a non-Euclidean metric: G = C * M is.
                    x.Generator = obj.WittSpace.bivectorIsometryGeneratorFromCoefficientsMatrix(x.Coefficients);
                    x.U = obj.Random.realVector(n);
                    x.V = obj.Random.realVector(n);
                    x.PlaneWeight = 0.5 + 1.5 * obj.Random.nextDouble();
                    stats.item('Canonical').add(obj.bivectorConstructionErrors(obj.CanonicalSpace, ...
                        obj.CanonicalFrame, x));
                    stats.item('Sylvester').add(obj.bivectorConstructionErrors(obj.SylvesterSpace, ...
                        obj.IdentityFrame, x));
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Bivector Construction vs Witt (relative deviations)', stats);
        end

        % -- 12. similitude construction ------------------------------------------------------------
        function runSimilitudeConstructionBenchmark(obj)
            %RUNSIMILITUDECONSTRUCTIONBENCHMARK Similitude factories vs Witt (matrices, scales, normals).
            C = nuga.validations.CrossRepCommon;
            stats = obj.stats();
            n = obj.Dimensions;
            planeColumns = min(2, n);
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
                    x = struct();
                    x.Scale = 0.5 + obj.Random.nextDouble();
                    x.PlaneWeight = 0.5 + obj.Random.nextDouble();
                    x.U = obj.Random.realVector(n);
                    x.V = obj.Random.realVector(n);
                    x.Generator = obj.randomMetricSkewGenerator(0.5);
                    x.PlaneSkew = planeSkew;
                    x.Normals = obj.Random.realMatrix(n, min(n, 3));
                    x.Rotor = C.referenceExp(obj.randomMetricSkewGenerator(0.5));
                    x.Improper = obj.referenceMetricReflectionProduct(obj.Random.realMatrix(n, min(n, 3)));
                    stats.item('Canonical').add(obj.similitudeConstructionErrors(obj.CanonicalSpace, ...
                        obj.CanonicalFrame, x));
                    stats.item('Sylvester').add(obj.similitudeConstructionErrors(obj.SylvesterSpace, ...
                        obj.IdentityFrame, x));
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Similitude Construction vs Witt (relative deviations)', stats);
        end

        % -- 13. generator conversion ---------------------------------------------------------------
        function runGeneratorConversionBenchmark(obj)
            %RUNGENERATORCONVERSIONBENCHMARK Coefficient / generator conversions and rotor logarithms vs Witt.
            C = nuga.validations.CrossRepCommon;
            stats = obj.stats();
            n = obj.Dimensions;
            w = obj.WittSpace;
            others = obj.NamedOthers;
            for trial = 1:obj.Trials
                try
                    coefficients = C.randomSkew(obj.Random, n, 1.0);
                    generator = obj.randomMetricSkewGenerator(1.0);
                    first = C.randomDense(obj.Random, n, n);
                    second = C.randomDense(obj.Random, n, n);
                    symmetric = first + second.';
                    perturbed = generator + 1e-3 * symmetric;
                    smallRotor = C.referenceExp(0.2 * generator);
                    rotor = C.referenceExp(generator);
                    for k = 1:numel(others)
                        other = others(k).Space;
                        c = others(k).Frame;
                        to = @(x) c.operatorToWitt(x);
                        fr = @(x) c.operatorFromWitt(x);
                        rd = @nuga.validations.CrossRepCommon.relativeDeviation;
                        e = 0.0;
                        e = e + rd(to(other.bivectorIsometryGeneratorFromCoefficientsMatrix(fr(coefficients))), ...
                            w.bivectorIsometryGeneratorFromCoefficientsMatrix(coefficients));
                        e = e + rd(to(other.bivectorCoefficientsFromIsometryGeneratorMatrix(fr(generator))), ...
                            w.bivectorCoefficientsFromIsometryGeneratorMatrix(generator));
                        e = e + rd(to(other.bivectorCoefficientsFromIsometryGeneratorMatrix(fr(perturbed))), ...
                            w.bivectorCoefficientsFromIsometryGeneratorMatrix(perturbed));
                        e = e + rd(to(other.bivectorCoefficientsMatrixFromRotorMatrix(fr(smallRotor))), ...
                            w.bivectorCoefficientsMatrixFromRotorMatrix(smallRotor));
                        e = e + rd(to(other.bivectorIsometryGeneratorMatrixFromRotorMatrix(fr(rotor))), ...
                            w.bivectorIsometryGeneratorMatrixFromRotorMatrix(rotor));
                        stats.item(others(k).Name).add(e);
                    end
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Generator Conversion & Rotor Logarithms vs Witt (relative deviations)', stats);
        end

        % -- 14. eigenspaces ------------------------------------------------------------------------
        function runEigenspacesBenchmark(obj)
            %RUNEIGENSPACESBENCHMARK Standard, invariant and generalized eigenspaces vs Witt.
            stats = obj.stats();
            n = obj.Dimensions;
            for trial = 1:obj.Trials
                try
                    m = obj.Random.realMatrix(n, n);
                    separated = obj.separatedRealMap();
                    stats.item('Canonical').add(obj.eigenspaceErrors(obj.CanonicalSpace, obj.CanonicalFrame, m) ...
                        + obj.eigenspaceErrors(obj.CanonicalSpace, obj.CanonicalFrame, separated));
                    stats.item('Sylvester').add(obj.eigenspaceErrors(obj.SylvesterSpace, obj.IdentityFrame, m) ...
                        + obj.eigenspaceErrors(obj.SylvesterSpace, obj.IdentityFrame, separated));
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Eigenspace Decompositions vs Witt (eigenvalue pairs + subspace mismatches)', stats);
        end

        % -- 15. random generators ------------------------------------------------------------------
        function runRandomGeneratorBenchmark(obj)
            %RUNRANDOMGENERATORBENCHMARK Seeded random draws (same seed in every space) vs Witt.
            stats = obj.stats();
            n = obj.Dimensions;
            grade = min(2, max(1, n - 1));
            cb = obj.entryList();
            sb = obj.entryList();
            for trial = 0:(obj.Trials - 1)
                try
                    if trial == 0
                        recordC = cb;
                        recordS = sb;
                    else
                        recordC = [];
                        recordS = [];
                    end
                    stats.item('Canonical').add(obj.randomGeneratorErrors(obj.CanonicalSpace, obj.CanonicalFrame, ...
                        trial, grade, recordC));
                    stats.item('Sylvester').add(obj.randomGeneratorErrors(obj.SylvesterSpace, obj.IdentityFrame, ...
                        trial, grade, recordS));
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Random Generators vs Witt (same seed: bit mismatches + deviations + residuals)', stats);
            obj.printBreakdown('Canonical', obj.entryCells(cb));
            obj.printBreakdown('Sylvester', obj.entryCells(sb));
        end

        % -- 16. coordinate transforms and text -----------------------------------------------------
        function runCoordinateTransformTextBenchmark(obj)
            %RUNCOORDINATETRANSFORMTEXTBENCHMARK Metric coordinate transforms and GA text of vectors vs Witt.
            stats = obj.stats();
            for trial = 1:obj.Trials
                try
                    v = obj.Random.realVector(obj.Dimensions);
                    stats.item('Canonical').add(obj.coordinateTransformTextErrors(obj.CanonicalSpace, v));
                    stats.item('Sylvester').add(obj.coordinateTransformTextErrors(obj.SylvesterSpace, v));
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Coordinate Transform & GA Text vs Witt (deviations + text mismatches)', stats);
        end

        % -- 17. Sylvester conversion ---------------------------------------------------------------
        function runSylvesterConversionBenchmark(obj)
            %RUNSYLVESTERCONVERSIONBENCHMARK toSylvesterSpace(U) metric vs the congruence U*M_W*U'.
            stats = obj.stats();
            wittStats = nuga.validations.DataStatistics();
            n = obj.Dimensions;
            others = obj.NamedOthers;
            for trial = 1:obj.Trials
                try
                    u = obj.Random.orthogonalMatrix(n);
                    expected = u * obj.WittMetric * u.';
                    converted = obj.WittSpace.toSylvesterSpace(u);
                    wittStats.add(nuga.validations.CrossRepCommon.relativeDeviation( ...
                        converted.getMetricMatrix(), expected));
                    for k = 1:numel(others)
                        other = others(k).Space;
                        c = others(k).Frame;
                        if strcmp(others(k).Name, 'Canonical')
                            space = other.toSylvesterSpace(c.operatorFromWitt(u));
                        else
                            space = other.toSylvesterSpace(u);
                        end
                        stats.item(others(k).Name).add(nuga.validations.CrossRepCommon.relativeDeviation( ...
                            c.operatorToWitt(space.getMetricMatrix()), expected));
                    end
                catch
                    stats.addAll(10.0);
                    wittStats.add(10.0);
                end
            end
            title = 'Sylvester Conversion with Explicit Frame vs Congruence (relative deviations)';
            obj.printResults(title, stats);
            obj.printReferenceLine('Witt ref', wittStats, title);
        end

        % -- 18. Sylvester base-space maps ----------------------------------------------------------
        function runSylvesterBaseSpaceMapBenchmark(obj)
            %RUNSYLVESTERBASESPACEMAPBENCHMARK Sylvester base-space maps and metric orthogonalisation vs Hadamard transport.
            stats = nuga.validations.DataStatistics();
            columns = min(3, obj.Dimensions);
            for trial = 1:obj.Trials
                try
                    stats.add(obj.sylvesterBaseSpaceMapErrors(columns));
                catch
                    stats.add(10.0);
                end
            end
            title = 'Sylvester Base-Space Maps & Metric Orthogonalisation vs Hadamard Transport';
            obj.Out(sprintf('\n[%s] Dimension: %d, [%s]', obj.SpaceName, obj.Dimensions, title));
            obj.printLine('Sylvester', stats, title);
            obj.Out('');
        end
    end

    % ============================================================== error terms
    methods (Hidden)
        function s = stats(obj) %#ok<MANU>
            %STATS A new PerSpaceStatistics of Canonical and Sylvester (Python _stats).
            s = nuga.validations.PerSpaceStatistics({'Canonical', 'Sylvester'});
        end

        function r = representationMetricDataErrors(obj, name)
            %REPRESENTATIONMETRICDATAERRORS Factories and conversions specific to one representation.
            C = nuga.validations.CrossRepCommon;
            cs = obj.CanonicalSpace;
            ss = obj.SylvesterSpace;
            w = obj.WittSpace;
            if strcmp(name, 'Canonical')
                d = double(cs.getMetricMatrixDiagonal());
                sylvester = cs.toSylvesterSpace();
                fromList = nuga.CanonicalQuadraticSpace.canonical(d(:).');   % Python list(diag): a row here
                fromArray = nuga.CanonicalQuadraticSpace.canonical(d);
                r = C.relativeDeviation(sylvester.getMetricMatrix(), cs.getMetricMatrix()) ...
                    + C.bitMismatches(fromList.getMetricMatrix(), cs.getMetricMatrix()) ...
                    + C.bitMismatches(fromArray.getMetricMatrix(), cs.getMetricMatrix());
                return;
            end
            if strcmp(name, 'Sylvester')
                m = obj.WittMetric;
                again = ss.toSylvesterSpace();
                plain = nuga.SylvesterQuadraticSpace.sylvester(m);
                withZero = nuga.SylvesterQuadraticSpace.sylvester(m, w.Tolerances.Zero);
                withSet = nuga.SylvesterQuadraticSpace.sylvester(m, w.Tolerances);
                r = C.relativeDeviation(again.getMetricMatrix(), ss.getMetricMatrix()) ...
                    + C.relativeDeviation(ss.getMetricMatrix(), m) ...
                    + double(~ss.IsUnitScaling) ...
                    + C.bitMismatches(ss.BaseMetricSpace.getMetricMatrix(), cs.getMetricMatrix()) ...
                    + obj.differ(ss.BaseMetricSpace.IsEuclidean, cs.IsEuclidean) ...
                    + C.relativeDeviation(plain.getMetricMatrix(), m) ...
                    + C.relativeDeviation(withZero.getMetricMatrix(), m) ...
                    + C.relativeDeviation(withSet.getMetricMatrix(), m);
                return;
            end
            error('nuga:ValueError', '%s', name);
        end

        function printWittLayoutErrors(obj)
            %PRINTWITTLAYOUTERRORS Witt layout and Hadamard consistency (one recorded value, details when flagged).
            C = nuga.validations.CrossRepCommon;
            n = obj.Dimensions;
            w = obj.WittSpace;
            p = w.PositiveDimensions;
            q = w.NegativeDimensions;
            h = obj.Hadamard;
            checks = cell(0, 2);
            flag = @(passed) double(~passed);

            checks(end + 1, :) = {'p + q = n', flag(p + q == n)};
            checks(end + 1, :) = {'NullPairCount = min(p, q)', flag(w.NullPairCount == min(p, q))};
            checks(end + 1, :) = {'TailDimensions = |p - q|', flag(w.TailDimensions == abs(p - q))};
            checks(end + 1, :) = {'EuclideanDimensions = TailDimensions', flag(w.EuclideanDimensions == w.TailDimensions)};
            if p >= q
                tailSign = 1.0;
            else
                tailSign = -1.0;
            end
            checks(end + 1, :) = {'TailSign', flag(w.TailSign == tailSign)};
            checks(end + 1, :) = {'H^T H - I', norm(h.' * h - eye(n), 'fro')};
            checks(end + 1, :) = {'H M_C H^T - M_W', norm(h * obj.CanonicalSpace.getMetricMatrix() * h.' ...
                - obj.WittMetric, 'fro') / max(1.0, norm(obj.WittMetric, 'fro'))};
            checks(end + 1, :) = {'GetHadamardMatrixInverse = H^T (bits)', ...
                C.bitMismatches(w.getHadamardMatrixInverse(), h.')};
            sylvester = w.toSylvesterSpace();
            checks(end + 1, :) = {'ToSylvesterSpace() metric', ...
                C.relativeDeviation(sylvester.getMetricMatrix(), obj.WittMetric)};
            canonical = w.toCanonicalSpace();
            checks(end + 1, :) = {'ToMetricSpace() metric (bits)', ...
                C.bitMismatches(canonical.getMetricMatrix(), obj.CanonicalSpace.getMetricMatrix())};
            factoryTolerance = 1e-9;
            withTol = nuga.WittQuadraticSpace.witt(p, q, factoryTolerance);
            withSet = nuga.WittQuadraticSpace.witt(p, q, w.Tolerances);
            expected = nuga.NumericalLinearAlgebraTolerances.fromDimensions(n, factoryTolerance);
            checks(end + 1, :) = {'Witt(p, q, tol) metric (bits)', ...
                C.bitMismatches(withTol.getMetricMatrix(), obj.WittMetric)};
            checks(end + 1, :) = {'Witt(p, q, tolerances) metric (bits)', ...
                C.bitMismatches(withSet.getMetricMatrix(), obj.WittMetric)};
            checks(end + 1, :) = {'Witt(p, q, tol).Tolerances.Zero', flag(withTol.Tolerances.Zero == expected.Zero)};
            checks(end + 1, :) = {'Witt(p, q, tolerances).Tolerances.Zero', ...
                flag(withSet.Tolerances.Zero == w.Tolerances.Zero)};
            if q == 0
                euclidean = nuga.WittQuadraticSpace.euclidean(n, factoryTolerance);
                checks(end + 1, :) = {'Euclidean(n, tol) metric (bits)', ...
                    C.bitMismatches(euclidean.getMetricMatrix(), obj.WittMetric)};
            end
            if p == n - 1 && q == 1
                minkowski = nuga.WittQuadraticSpace.minkowski(n, factoryTolerance);
                checks(end + 1, :) = {'Minkowski(n, tol) metric (bits)', ...
                    C.bitMismatches(minkowski.getMetricMatrix(), obj.WittMetric)};
            end
            err = 0;
            for k = 1:size(checks, 1)
                err = err + checks{k, 2};
            end
            obj.Out(sprintf('  %-9s | layout / Hadamard consistency error %s%s', 'Witt ref', ...
                C.formatE(err, 12, 5), obj.flag(err)));
            if err > obj.DisplayTolerance
                for k = 1:size(checks, 1)
                    if checks{k, 2} > obj.DisplayTolerance
                        obj.Out(sprintf('    %-44s %s', checks{k, 1}, C.formatE(checks{k, 2}, 12, 5)));
                    end
                end
            end
            obj.Out('');
            obj.recordSingle('Witt Layout / Hadamard Consistency', 'Witt ref', err);
        end

        function e = kernelTransportError(obj, metricOther, uo, vo, u, v)
            %KERNELTRANSPORTERROR Exact (compensated) bilinear values on the transported inputs vs on the Witt inputs.
            C = nuga.validations.CrossRepCommon;
            un = norm(u);
            vn = norm(v);
            uvo = C.compensatedBilinear(metricOther, uo, vo);
            uvw = C.compensatedBilinear(obj.WittMetric, u, v);
            vvo = C.compensatedBilinear(metricOther, vo, vo);
            vvw = C.compensatedBilinear(obj.WittMetric, v, v);
            e = abs(uvo - uvw) / (un * vn) + abs(vvo - vvw) / (vn * vn) ...
                + abs(sqrt(abs(vvo)) - sqrt(abs(vvw))) / vn;
        end

        function [mismatch, bits] = subspaceConstructionErrors(obj, space, c, x, breakdown)
            %SUBSPACECONSTRUCTIONERRORS Geometric (Plucker) and index-defined (bit) errors of the blade factories.
            %   breakdown: an entryList to append (check, error) to, or [] (Python None).
            C = nuga.validations.CrossRepCommon;
            n = obj.Dimensions;
            w = obj.WittSpace;
            mismatch = 0.0;
            bits = 0.0;
            if c.IsIdentity
                orientation = 1.0;
            else
                orientation = sign(det(obj.Hadamard));
            end
            wt = x.Weight;
            fv = c.fromWitt(x.Vector);
            fs = c.fromWitt(x.SecondVector);
            fn = c.fromWitt(x.Normal);
            fb = c.columnsFromWitt(x.Basis);
            fo = c.columnsFromWitt(x.OrthonormalBasis);
            fps = c.operatorFromWitt(x.PlaneSkew);
            fva = c.fromWitt(x.VectorArray);
            fsa = c.fromWitt(x.SecondVector);
            padded = zeros(n, 1);
            padded(1:numel(x.ShortArray)) = x.ShortArray;
            fsh = c.fromWitt(padded);

            geometric('Scalar', space.scalar(wt), w.scalar(wt));
            geometric('ScalarZero', space.scalarZero(), w.scalarZero());
            geometric('VectorZero', space.vectorZero(), w.vectorZero());
            geometric('Vector(v, w)', space.vector(fv, 'Weight', wt), w.vector(x.Vector, 'Weight', wt));
            geometric('Vector(array)', space.vector(fva), w.vector(x.VectorArray));
            geometric('Vector(short array)', space.vector(fsh), w.vector(x.ShortArray));
            geometric('Vector()', space.vector(), w.vector());
            geometric('HyperplaneFromEuclideanNormal', space.hyperplaneFromEuclideanNormal(fn, wt), ...
                w.hyperplaneFromEuclideanNormal(x.Normal, wt), orientation);
            geometric('Subspace(basis)', space.subspace(fb, wt), w.subspace(x.Basis, wt));
            geometric('Subspace(orthonormal)', space.subspace(fo, wt, true), w.subspace(x.OrthonormalBasis, wt, true));
            geometric('SubspaceFromColumns', space.subspaceFromColumns(fb), w.subspaceFromColumns(x.Basis));
            geometric('SubspaceFromRows', space.subspaceFromRows(fb.'), w.subspaceFromRows(x.Basis.'));
            geometric('Subspace(IEnumerable)', space.subspace(obj.vectorList(fb)), w.subspace(obj.vectorList(x.Basis)));
            if n >= 2
                geometric('BivectorSubspace(u, v, w)', space.bivectorSubspace(fv, fs, wt), ...
                    w.bivectorSubspace(x.Vector, x.SecondVector, wt));
                geometric('BivectorSubspace(double[], double[], w)', space.bivectorSubspace(fva.', fsa.', wt), ...
                    w.bivectorSubspace(x.VectorArray.', x.SecondVector.', wt));
                geometric('BivectorSubspaceFromMatrix', space.bivectorSubspaceFromMatrix(fps), ...
                    w.bivectorSubspaceFromMatrix(x.PlaneSkew));
            end
            indexDefined('Pseudoscalar', space.pseudoscalar(wt), w.pseudoscalar(wt));
            indexDefined('BasisSubspace(0)', space.basisSubspace(1), w.basisSubspace(1));
            indexDefined('BasisSubspace(1, w)', space.basisSubspace(2, 'Weight', wt), w.basisSubspace(2, 'Weight', wt));
            if n >= 2
                indexDefined(['BasisSubspace(0, n', char(8722), '1)'], space.basisSubspace(1, n), ...
                    w.basisSubspace(1, n));
            end
            indices = unique([1, floor(n / 2) + 1, n], 'stable');
            indexDefined('BasisSubspace(indices)', space.basisSubspace(indices), w.basisSubspace(indices));
            if n == 2
                indexDefined('BivectorSubspace2D', space.bivectorSubspace2d(1.5), w.bivectorSubspace2d(1.5));
            end
            if n == 3
                indexDefined('BivectorSubspace3D', space.bivectorSubspace3d(1.0, 2.0, 3.0), ...
                    w.bivectorSubspace3d(1.0, 2.0, 3.0));
                indexDefined('Trivector3D', space.trivector3d(5.0), w.trivector3d(5.0));
            end
            concatenation = space.concatenateBases(space.subspace(fo, 1.0, true), space.vector(fv, 'Weight', wt));
            expected = w.concatenateBases(w.subspace(x.OrthonormalBasis, 1.0, true), w.vector(x.Vector, 'Weight', wt));
            e = C.spanMismatch(c.columnsToWitt(concatenation), expected);
            mismatch = mismatch + e;
            if isa(breakdown, 'containers.Map')   % not None (an empty Map is isempty)
                obj.appendEntry(breakdown, 'ConcatenateBases (span)', e);
            end

            function geometric(check, actual, expectedBlade, orient)
                % Plucker mismatch in Witt coordinates, added to mismatch (and to the breakdown).
                if nargin < 4
                    orient = 1.0;
                end
                value = C.subspaceMismatch(actual, expectedBlade, c, orient);
                mismatch = mismatch + value;
                if isa(breakdown, 'containers.Map')   % not None (an empty Map is isempty)
                    obj.appendEntry(breakdown, check, value);
                end
            end

            function indexDefined(check, actual, expectedBlade)
                % Bit mismatches of the same numbers, added to bits (and to the breakdown).
                value = C.rawSubspaceBitMismatches(actual, expectedBlade);
                bits = bits + value;
                if isa(breakdown, 'containers.Map')   % not None (an empty Map is isempty)
                    obj.appendEntry(breakdown, check, value);
                end
            end
        end

        function err = basisSubspacesCatalogErrors(obj, space)
            %BASISSUBSPACESCATALOGERRORS Count and bit mismatches of the basis-blade catalogues (all, and per grade).
            C = nuga.validations.CrossRepCommon;
            w = obj.WittSpace;
            err = 0.0;
            expectedAll = w.basisSubspaces();
            actualAll = space.basisSubspaces();
            err = err + double(numel(actualAll) ~= numel(expectedAll));
            for t = 1:min(numel(actualAll), numel(expectedAll))
                err = err + C.rawSubspaceBitMismatches(actualAll{t}, expectedAll{t});
            end
            for grade = 0:obj.Dimensions
                expectedG = w.basisSubspaces(grade);
                actualG = space.basisSubspaces(grade);
                err = err + double(numel(actualG) ~= numel(expectedG));
                for t = 1:min(numel(actualG), numel(expectedG))
                    err = err + C.rawSubspaceBitMismatches(actualG{t}, expectedG{t});
                end
            end
        end

        function r = subspaceFromDictionaryErrors(obj, space, c, basis, grade, weight)
            %SUBSPACEFROMDICTIONARYERRORS Blade of the Plucker terms of a frame (and of no terms) vs Witt.
            C = nuga.validations.CrossRepCommon;
            n = obj.Dimensions;
            w = obj.WittSpace;
            expected = w.subspaceFromBladeTerms(C.pluckerTerms(basis, grade, weight, n));
            actual = space.subspaceFromBladeTerms(C.pluckerTerms(c.columnsFromWitt(basis), grade, weight, n));
            noTerms = struct('Indices', {}, 'Value', {});
            r = C.subspaceMismatch(actual, expected, c) ...
                + C.subspaceMismatch(space.subspaceFromBladeTerms(noTerms), w.subspaceFromBladeTerms(noTerms), c);
        end

        function err = bivectorConstructionErrors(obj, space, c, x)
            %BIVECTORCONSTRUCTIONERRORS Coefficient-matrix deviations of the bivector factories.
            C = nuga.validations.CrossRepCommon;
            w = obj.WittSpace;
            compare = @(actual, expected) C.relativeDeviation(c.operatorToWitt(actual.CoefficientsMatrix), ...
                expected.CoefficientsMatrix);
            err = 0.0;
            err = err + compare(space.zeroBivector(), w.zeroBivector());
            err = err + compare(space.bivectorFromCoefficientsMatrix(c.operatorFromWitt(x.Coefficients)), ...
                w.bivectorFromCoefficientsMatrix(x.Coefficients));
            err = err + compare(space.bivectorFromIsometryGeneratorMatrix(c.operatorFromWitt(x.Generator)), ...
                w.bivectorFromIsometryGeneratorMatrix(x.Generator));
            err = err + compare(space.bivectorFromOuterProduct(c.fromWitt(x.U), c.fromWitt(x.V)), ...
                w.bivectorFromOuterProduct(x.U, x.V));
            if obj.Dimensions >= 2
                plane = space.bivectorSubspace(c.fromWitt(x.U), c.fromWitt(x.V), x.PlaneWeight);
                expectedPlane = w.bivectorSubspace(x.U, x.V, x.PlaneWeight);
                err = err + compare(space.bivectorFromSubspace(plane), w.bivectorFromSubspace(expectedPlane));
                err = err + compare(space.bivectorFromSubspaceSum({plane, plane}), ...
                    w.bivectorFromSubspaceSum({expectedPlane, expectedPlane}));
            end
            err = err + compare(space.bivectorFromRotorMatrix(c.operatorFromWitt(x.Rotor)), ...
                w.bivectorFromRotorMatrix(x.Rotor));
            err = err + compare(space.bivectorFromRotorSimilitude( ...
                space.similitudeFromIsometryMatrix(c.operatorFromWitt(x.Rotor), 1.0)), ...
                w.bivectorFromRotorSimilitude(w.similitudeFromIsometryMatrix(x.Rotor, 1.0)));
        end

        function err = similitudeConstructionErrors(obj, space, c, x)
            %SIMILITUDECONSTRUCTIONERRORS Matrix, scale (and normal) deviations of the similitude factories.
            w = obj.WittSpace;
            s = x.Scale;
            err = 0.0;
            err = err + compare(space.identitySimilitude(s), w.identitySimilitude(s), false);
            err = err + compare(space.similitude(c.columnsFromWitt(x.Normals), s), w.similitude(x.Normals, s), true);
            err = err + compare(space.similitudeFromBivectorCoefficientsMatrix(c.operatorFromWitt(x.PlaneSkew)), ...
                w.similitudeFromBivectorCoefficientsMatrix(x.PlaneSkew), false);
            err = err + compare(space.similitudeFromBivectorIsometryGeneratorMatrix(c.operatorFromWitt(x.Generator)), ...
                w.similitudeFromBivectorIsometryGeneratorMatrix(x.Generator), false);
            err = err + compare(space.similitudeFromIsometryMatrix(c.operatorFromWitt(x.Rotor), s), ...
                w.similitudeFromIsometryMatrix(x.Rotor, s), false);
            err = err + compare(space.similitudeFromIsometryMatrix(c.operatorFromWitt(x.Improper), s), ...
                w.similitudeFromIsometryMatrix(x.Improper, s), false);
            err = err + compare(space.similitudeFromSimilarityMatrix(c.operatorFromWitt(s * x.Rotor)), ...
                w.similitudeFromSimilarityMatrix(s * x.Rotor), false);
            if obj.Dimensions >= 2
                plane = space.bivectorSubspace(c.fromWitt(x.U), c.fromWitt(x.V), x.PlaneWeight);
                expectedPlane = w.bivectorSubspace(x.U, x.V, x.PlaneWeight);
                err = err + compare(space.similitudeFromBivector(plane, s), w.similitudeFromBivector(expectedPlane, s), ...
                    false);
                err = err + compare(space.similitudeFromBivector( ...
                    space.bivectorFromCoefficientsMatrix(c.operatorFromWitt(x.PlaneSkew))), ...
                    w.similitudeFromBivector(w.bivectorFromCoefficientsMatrix(x.PlaneSkew)), false);
            end

            function e = compare(actual, expected, withNormals)
                % Similarity matrix and scaling factor (and reflection normals) in Witt coordinates.
                C = nuga.validations.CrossRepCommon;
                e = C.relativeDeviation(c.operatorToWitt(actual.getSimilarityMatrix()), expected.getSimilarityMatrix()) ...
                    + C.relativeDeviation(actual.ScalingFactor, expected.ScalingFactor);
                if withNormals
                    e = e + C.relativeDeviation(c.columnsToWitt(actual.ReflectionVectorsMatrix), ...
                        expected.ReflectionVectorsMatrix);
                end
            end
        end

        function r = eigenspaceErrors(obj, space, c, linearMap)
            %EIGENSPACEERRORS Standard, invariant and generalized eigenspace mismatches of one map.
            C = nuga.validations.CrossRepCommon;
            w = obj.WittSpace;
            mo = c.operatorFromWitt(linearMap);
            r = C.eigenspaceMismatch(w.getStandardEigenspaces(linearMap), space.getStandardEigenspaces(mo), c) ...
                + C.eigenspaceMismatch(w.getInvariantEigenspaces(linearMap), space.getInvariantEigenspaces(mo), c) ...
                + C.eigenspaceMismatch(w.getGeneralizedEigenspaces(linearMap), space.getGeneralizedEigenspaces(mo), c);
        end

        function total = randomGeneratorErrors(obj, space, c, trial, grade, breakdown)
            %RANDOMGENERATORERRORS Seeded random draws in space vs in Witt (same seed), and draw residuals.
            %   trial is 0-based (the seed is 7919*(trial + 1) + n); breakdown: entryList or [].
            C = nuga.validations.CrossRepCommon;
            n = obj.Dimensions;
            w = obj.WittSpace;
            rng = @nuga.validations.QuadraticSpacesWittAccuracyEvaluator.rng;
            seed = 7919 * (trial + 1) + n;
            reflectionCount = max(1, min(n, 1 + mod(trial, 3)));
            scaleSource = nuga.validations.CsRandom(seed + 1);
            scale = 0.5 + scaleSource.nextDouble();
            total = 0.0;

            a = space.randomScalar(rng(seed), -2.0, 3.0);
            e = w.randomScalar(rng(seed), -2.0, 3.0);
            check('RandomScalar', double(double(a.Weight) ~= double(e.Weight)));
            check('RandomVector', C.rawSubspaceBitMismatches(space.randomVector(rng(seed), -2.0, 3.0), ...
                w.randomVector(rng(seed), -2.0, 3.0)));
            if n >= 2
                check('RandomBivectorSubspace', C.rawSubspaceBitMismatches( ...
                    space.randomBivectorSubspace(rng(seed), -2.0, 3.0), w.randomBivectorSubspace(rng(seed), -2.0, 3.0)));
            end
            check('RandomHyperplane', C.rawSubspaceBitMismatches(space.randomHyperplane(rng(seed), -2.0, 3.0), ...
                w.randomHyperplane(rng(seed), -2.0, 3.0)));
            check('RandomSubspace', C.rawSubspaceBitMismatches(space.randomSubspace(grade, rng(seed), -2.0, 3.0), ...
                w.randomSubspace(grade, rng(seed), -2.0, 3.0)));
            a = space.randomBivector(rng(seed), -2.0, 3.0);
            e = w.randomBivector(rng(seed), -2.0, 3.0);
            check('RandomBivector', C.bitMismatches(a.CoefficientsMatrix, e.CoefficientsMatrix));
            gw = c.operatorToWitt(space.randomBivectorIsometryGeneratorMatrix(rng(seed), -2.0, 3.0));
            check('RandomBivectorIsometryGenerator', norm(obj.WittMetric * gw + gw.' * obj.WittMetric, 'fro') ...
                / max(1.0, norm(gw, 'fro')));
            check('RandomOrthonormalMatrix', C.relativeDeviation( ...
                c.operatorToWitt(space.randomOrthonormalMatrix(rng(seed), -2.0, 3.0)), ...
                w.randomOrthonormalMatrix(rng(seed), -2.0, 3.0)));
            check('RandomOrthonormalMatrix()', obj.metricIsometryResidual( ...
                c.operatorToWitt(space.randomOrthonormalMatrix())));
            similitude = space.randomSimilitude(rng(seed), reflectionCount, scale);
            sw = c.operatorToWitt(similitude.getSimilarityMatrix());
            snorm = norm(sw, 'fro');
            check('RandomSimilitude scale', abs(double(similitude.ScalingFactor) - scale) / scale);
            check('RandomSimilitude residual', norm(sw.' * obj.WittMetric * sw - scale * scale * obj.WittMetric, 'fro') ...
                / max(1.0, snorm * snorm));

            function check(name, value)
                % Add value to the total (and to the breakdown).
                total = total + value;
                if isa(breakdown, 'containers.Map')   % not None (an empty Map is isempty)
                    obj.appendEntry(breakdown, name, value);
                end
            end
        end

        function err = coordinateTransformTextErrors(obj, space, v)
            %COORDINATETRANSFORMTEXTERRORS Metric coordinate transform (or None) and GA text of v vs Witt.
            w = obj.WittSpace;
            err = 0.0;
            t = space.getMetricCoordinateTransform();
            et = w.getMetricCoordinateTransform();
            err = err + double(isempty(t) ~= isempty(et));
            if ~isempty(t) && ~isempty(et)
                err = err + nuga.validations.CrossRepCommon.relativeDeviation(t, et);
            end
            err = err + obj.differ(space.toGaText(v), w.toGaText(v));
            err = err + obj.differ(space.toGaLatex(v), w.toGaLatex(v));
            subscripts = arrayfun(@(i) sprintf('{%d}', i), 1:obj.Dimensions, 'UniformOutput', false);
            err = err + obj.differ(space.toGaText(v, subscripts), w.toGaText(v, subscripts));
            err = err + obj.differ(space.toGaLatex(v, subscripts), w.toGaLatex(v, subscripts));
        end

        function err = sylvesterBaseSpaceMapErrors(obj, columns)
            %SYLVESTERBASESPACEMAPERRORS Sylvester base-space maps vs the Hadamard transport, and metric orthogonalisation.
            C = nuga.validations.CrossRepCommon;
            Q = @nuga.validations.QuadraticSpacesWittAccuracyEvaluator.offDiagonalGramResidual;
            n = obj.Dimensions;
            s = obj.SylvesterSpace;
            cf = obj.CanonicalFrame;
            rd = @nuga.validations.CrossRepCommon.relativeDeviation;
            v = C.randomWideRangeArray(obj.Random, n);
            frame = C.randomDense(obj.Random, n, columns);
            op = C.randomDense(obj.Random, n, n);
            first = C.randomDense(obj.Random, n, n);
            second = C.randomDense(obj.Random, n, n);
            symmetric = first + second.';
            skew = C.randomSkew(obj.Random, n, 1.0);
            err = 0.0;
            err = err + rd(s.mapVectorToBaseSpace(v), cf.fromWitt(v));
            err = err + rd(s.mapVectorFromBaseSpace(cf.fromWitt(v)), v);
            err = err + rd(s.mapColumnVectorsToBaseSpace(frame), cf.columnsFromWitt(frame));
            err = err + rd(s.mapColumnVectorsFromBaseSpace(cf.columnsFromWitt(frame)), frame);
            err = err + rd(s.mapOperatorToBaseSpace(op), cf.operatorFromWitt(op));
            err = err + rd(s.mapOperatorFromBaseSpace(cf.operatorFromWitt(op)), op);
            err = err + rd(s.mapBilinearFormToBaseSpace(symmetric), cf.operatorFromWitt(symmetric));
            err = err + rd(s.mapBilinearFormFromBaseSpace(cf.operatorFromWitt(symmetric)), symmetric);
            err = err + rd(s.mapBivectorToBaseSpace(skew), cf.operatorFromWitt(skew));
            err = err + rd(s.mapBivectorFromBaseSpace(cf.operatorFromWitt(skew)), skew);
            err = err + rd(s.mapToDiagonal(v), cf.fromWitt(v));
            err = err + rd(s.mapFromDiagonal(cf.fromWitt(v)), v);
            err = err + rd(s.mapToDiagonal(frame), cf.columnsFromWitt(frame));
            err = err + rd(s.mapFromDiagonal(cf.columnsFromWitt(frame)), frame);

            dense = C.randomDense(obj.Random, n, columns);
            spectral = s.getMetricOrthogonalBasis(dense);
            err = err + C.spanMismatch(spectral, dense) + Q(s, spectral);
            p = obj.WittSpace.PositiveDimensions;
            q = obj.WittSpace.NegativeDimensions;
            blockColumns = min(columns, max(p, q));
            if q > p
                blockStart = p;
            else
                blockStart = 0;
            end
            block = obj.Hadamard(:, blockStart + 1:blockStart + blockColumns);
            rotation = obj.Random.orthogonalMatrix(blockColumns, blockColumns);
            frame2 = block * rotation;
            upper = zeros(blockColumns, blockColumns);
            for i = 1:blockColumns
                upper(i, i) = 0.5 + obj.Random.nextDouble();
                for j = (i + 1):blockColumns
                    upper(i, j) = 2.0 * obj.Random.nextDouble() - 1.0;
                end
            end
            mgsInput = frame2 * upper;
            mgs = s.getMetricOrthogonalBasisViaMgs(mgsInput);
            err = err + C.spanMismatch(mgs, mgsInput) + Q(s, mgs);
        end
    end

    % ============================================================== module helpers
    methods (Static, Hidden)
        function [value, valueInverse, logAbs] = detParts(data)
            %DETPARTS (value, 1/value (Inf for 0), log|det|) of a [sign, log|det|, value] determinant row.
            value = double(data(3));
            if data(3) == 0
                valueInverse = Inf;
            else
                valueInverse = 1.0 / double(data(3));
            end
            logAbs = double(data(2));
        end

        function e = kernelArithmeticError(space, metric, u, v, b)
            %KERNELARITHMETICERROR Normwise relative errors of the space's kernels vs compensated references.
            C = nuga.validations.CrossRepCommon;
            un = norm(u);
            vn = norm(v);
            [uu0, uu1] = C.compensatedBilinear(metric, u, u);
            [uv0, uv1] = C.compensatedBilinear(metric, u, v);
            [vv0, vv1] = C.compensatedBilinear(metric, v, v);
            ds = C.doubleDoubleSum([uu0, uu1], [-2.0 * uv0, -2.0 * uv1], [vv0, vv1]);
            e = 0.0;
            e = e + abs(space.innerProduct(u, v) - uv0) / (un * vn);
            e = e + abs(space.normSquared(v) - vv0) / (vn * vn);
            e = e + abs(space.distanceSquared(u, v) - ds) / (un * un + vn * vn);
            e = e + abs(space.norm(u) - sqrt(abs(uu0))) / un;
            e = e + abs(space.distance(u, v) - sqrt(abs(ds))) / (un + vn);
            e = e + C.relativeDeviation(space.getMetricGramMatrix(b), C.compensatedGram(metric, b));
            e = e + C.relativeDeviation(space.getMetricWeightedVector(u), C.compensatedProduct(metric, u(:)));
            e = e + C.relativeDeviation(space.getMetricWeightedColumnVectors(b), C.compensatedProduct(metric, b));
        end

        function tf = accepts(space, a, b)
            %ACCEPTS True when space.validateFramePair(a, b) passes, false on a ValueError (family).
            try
                space.validateFramePair(a, b);
                tf = true;
            catch ME
                if any(strcmp(ME.identifier, {'nuga:ValueError', 'nuga:LinAlgError', 'nuga:StatisticsError'}))
                    tf = false;
                else
                    rethrow(ME);
                end
            end
        end

        function d = differ(a, b)
            %DIFFER 0.0 when a == b (isequal: same value, text or flag), 1.0 otherwise (Python "0.0 if a == b else 1.0").
            if isequal(a, b)
                d = 0.0;
            else
                d = 1.0;
            end
        end

        function r = offDiagonalGramResidual(space, basis)
            %OFFDIAGONALGRAMRESIDUAL Frobenius norm of the off-diagonal part of B'*M*B over max(1, norm(B'*M*B)).
            g = double(space.getMetricGramMatrix(basis));
            scale = max(1.0, norm(g, 'fro'));
            off = g - diag(diag(g));
            r = norm(off, 'fro') / scale;
        end

        function list = vectorList(m)
            %VECTORLIST The columns of m as a cell array (the MATLAB IEnumerable<vector>), m itself without columns.
            if size(m, 2) > 0
                list = num2cell(double(m), 1);
            else
                list = m;
            end
        end

        function g = rng(seed)
            %RNG The random source passed to a library draw (Python oracle_common.rng, C# new Random(seed)).
            g = nuga.validations.CsRandom(seed).Generator;
        end

        function r = secondOutput(fn)
            %SECONDOUTPUT The second output of fn() (Python result[1] of a tuple-returning call).
            [~, r] = fn();
        end

        function list = entryList()
            %ENTRYLIST A new, empty (check, error) list: a handle (containers.Map index -> {check, error}).
            list = containers.Map('KeyType', 'double', 'ValueType', 'any');
        end

        function appendEntry(list, check, value)
            %APPENDENTRY Append (check, value) to an entryList.
            list(list.Count + 1) = {check, value}; %#ok<NASGU> (a handle: containers.Map)
        end

        function cells = entryCells(list)
            %ENTRYCELLS The entries of an entryList as a k x 2 cell {check, error}, in insertion order.
            values = list.values();
            cells = cell(numel(values), 2);
            for k = 1:numel(values)
                cells(k, :) = values{k};
            end
        end
    end
end
