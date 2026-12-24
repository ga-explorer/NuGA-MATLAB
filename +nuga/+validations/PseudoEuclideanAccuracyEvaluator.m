classdef PseudoEuclideanAccuracyEvaluator < handle
    %PSEUDOEUCLIDEANACCURACYEVALUATOR Numerical accuracy of one pseudo-Euclidean signature (p, q) in four representations.
    %   Port of validations/pseudo_euclidean.py (C# Validations/PseudoEuclideanAccuracyEvaluator.cs).
    %   Assesses the accuracy of the signature (p, q) in its Witt, canonical ("Diagonal") and
    %   Sylvester ("Quadratic") representations, plus the Euclidean representation when q = 0.
    %   Inputs are drawn in Witt coordinates and moved to the other representations with
    %   nuga.converters.WittMetricConverter, exactly as in C#.
    %
    %   Every benchmark measures an internal-consistency residual (library result against an
    %   explicit matrix formula), not a cross-representation difference, so the columns are
    %   independent accuracy figures for the same abstract inputs.
    %
    %   e = nuga.validations.PseudoEuclideanAccuracyEvaluator(p, q, trials = 1000, seed = 42, printAll = false);
    %   e.runFullBenchmark();  f = e.failures();
    %   list = nuga.validations.PseudoEuclideanAccuracyEvaluator.runFullBenchmarks([3 1; 4 2], 1000, 42);
    %   bad = nuga.validations.PseudoEuclideanAccuracyEvaluator.runPseudoEuclidean(2, 8, 1000, 42);
    %
    %   Faithfulness notes (kept as in C# / NuGApy):
    %   * runOptimalFrameRotationBenchmark and runAlignBasesMappingBenchmark are not part of
    %     runFullBenchmark (commented out in C#); they can be run individually.
    %   * The contraction and project-vector benchmarks feed the Witt vector to the Diagonal
    %     bivector without converting it (as C# does).
    %   * The commutator benchmark builds the Diagonal expectation from wittToMetricMatrix(C).
    %   * A table is printed only when every representation's maximum exceeds DisplayTolerance;
    %     printAll = true prints every table. One BenchmarkResult per representation and
    %     benchmark is always recorded, so failures() lists every column above tolerance.
    %   * The random-similitude reflection count is capped at n.
    %   * An error is recorded as NaN for that trial and counted in Exceptions (key
    %     '<title> [<rep>]: <ErrorName>: <message>'), so the run continues.
    %   * The command-line runner (runPseudoEuclidean) does not count the BCH rows as failures.
    %
    %   Representations are structs (Python dataclass _Rep) with fields Name, Space and the
    %   Witt -> representation maps Vec, Cols, Mat, Coeffs (function handles); see Reps. Tuple
    %   inputs are cell arrays; the per-representation similitudes are a struct with one field
    %   per representation name (Witt, Diagonal, Quadratic, Euclidean).

    properties (Constant)
        MIN_NORM_RATIO = 0.1    % random draws: |<v, v>_M| >= MIN_NORM_RATIO * |v|^2
        WITT = 'Witt'
        DIAG = 'Diagonal'
        QUAD = 'Quadratic'
        EUCL = 'Euclidean'
    end

    properties (SetAccess = protected)
        P                       % positive dimensions
        Q                       % negative dimensions
        Trials
        Seed
        PrintAll = false
        DisplayTolerance = 1e-7
        Converter               % nuga.converters.WittMetricConverter.witt(p, q)
        EuclideanSpace          % nuga.EuclideanQuadraticSpace.euclidean(p + q)
        Results = {}            % cell of nuga.validations.BenchmarkResult
        Exceptions              % containers.Map: error key -> count
        Reps                    % 1 x k struct array (Name, Space, Vec, Cols, Mat, Coeffs)
    end

    properties
        Out = @(s) fprintf('%s\n', s)   % line sink (Python self.out = print)
    end

    properties (Hidden, SetAccess = protected)
        Random                  % nuga.validations.CsRandom(seed + p + q) (Python _random)
    end

    properties (Dependent)
        WittSpace
        CanonicalSpace
        SylvesterSpace
        PositiveDimensions
        NegativeDimensions
        Dim
        IsEuclidean
    end

    properties (Dependent, Hidden)
        Gen                     % the RandStream of Random (Python _gen)
    end

    % ================================================================== construction
    methods
        function obj = PseudoEuclideanAccuracyEvaluator(p, q, trials, seed, printAll)
            %PSEUDOEUCLIDEANACCURACYEVALUATOR Evaluator of signature (p, q): (p, q, trials = 1000, seed = 42, printAll = false).
            if nargin < 3 || isempty(trials), trials = 1000; end
            if nargin < 4 || isempty(seed), seed = 42; end
            if nargin < 5 || isempty(printAll), printAll = false; end
            obj.P = double(fix(p));
            obj.Q = double(fix(q));
            obj.Trials = double(fix(trials));
            obj.Seed = double(fix(seed));
            obj.PrintAll = logical(printAll);
            obj.DisplayTolerance = 1e-7;
            obj.Random = nuga.validations.CsRandom(seed + p + q);
            obj.Converter = nuga.converters.WittMetricConverter.witt(p, q);
            obj.EuclideanSpace = nuga.EuclideanQuadraticSpace.euclidean(p + q);
            obj.Results = {};
            obj.Exceptions = containers.Map('KeyType', 'char', 'ValueType', 'double');

            c = obj.Converter;
            ident = @(x) double(x);
            reps = obj.rep(obj.WITT, obj.WittSpace, ident, ident, ident, ident);
            reps(end + 1) = obj.rep(obj.DIAG, obj.CanonicalSpace, @(x) c.wittToMetricVector(x), ...
                @(x) c.wittToMetricColumnVectors(x), @(x) c.wittToMetricMatrix(x), ...
                @(x) c.wittToMetricBivectorCoefficients(x));
            reps(end + 1) = obj.rep(obj.QUAD, obj.SylvesterSpace, @(x) c.wittToQuadraticVector(x), ...
                @(x) c.wittToQuadraticColumnVectors(x), @(x) c.wittToQuadraticMatrix(x), ident);
            if obj.IsEuclidean
                reps(end + 1) = obj.rep(obj.EUCL, obj.EuclideanSpace, ident, ident, ident, ident);
            end
            obj.Reps = reps;
        end
    end

    methods (Static)
        function evaluators = runFullBenchmarks(sigList, trials, seed)
            %RUNFULLBENCHMARKS Run the full benchmark for every signature (rows [p q] of sigList); returns a cell of evaluators.
            if nargin < 2 || isempty(trials), trials = 1000; end
            if nargin < 3 || isempty(seed), seed = 42; end
            if iscell(sigList)
                sigList = cell2mat(reshape(sigList, [], 1));
            end
            evaluators = cell(1, size(sigList, 1));
            for k = 1:size(sigList, 1)
                e = nuga.validations.PseudoEuclideanAccuracyEvaluator(sigList(k, 1), sigList(k, 2), trials, seed);
                e.runFullBenchmark();
                evaluators{k} = e;
            end
        end

        function [bad, evaluators] = runPseudoEuclidean(minDimensions, maxDimensions, trials, seed, allLines)
            %RUNPSEUDOEUCLIDEAN The "pseudo-euclidean" command-line suite (validations/__main__.py).
            %   runPseudoEuclidean(minDimensions = 2, maxDimensions = 8, trials = 1000, seed = 42,
            %   allLines = false): every signature (n - q, q), q = 0 .. n - 1, n = max(min, 2) .. max.
            %   Returns the number of failures outside the BCH rows (excluded as in the Python CLI)
            %   and prints "pseudo-euclidean: <bad> unexpected failures".
            if nargin < 1 || isempty(minDimensions), minDimensions = 2; end
            if nargin < 2 || isempty(maxDimensions), maxDimensions = 8; end
            if nargin < 3 || isempty(trials), trials = 1000; end
            if nargin < 4 || isempty(seed), seed = 42; end
            if nargin < 5 || isempty(allLines), allLines = false; end
            bad = 0;
            evaluators = {};
            for n = max(minDimensions, 2):maxDimensions
                for q = 0:(n - 1)
                    e = nuga.validations.PseudoEuclideanAccuracyEvaluator(n - q, q, trials, seed, allLines);
                    e.runFullBenchmark();
                    bad = bad + numel(e.unexpectedFailures());
                    evaluators{end + 1} = e; %#ok<AGROW>
                end
            end
            fprintf('pseudo-euclidean: %d unexpected failures\n', bad);
        end

        function r = relativeFrobeniusError(actual, expected)
            %RELATIVEFROBENIUSERROR norm(actual - expected, 'fro') / norm(expected, 'fro') (absolute when expected = 0).
            scale = nuga.validations.PseudoEuclideanAccuracyEvaluator.fro(expected);
            err = nuga.validations.PseudoEuclideanAccuracyEvaluator.fro(double(actual) - double(expected));
            if scale > 0
                r = err / scale;
            else
                r = err;
            end
        end
    end

    methods (Static, Hidden)
        function x = fro(m)
            %FRO Frobenius norm (2-norm for vectors) (Python _fro).
            m = double(m);
            x = norm(m(:));
        end

        function x = l2(v)
            %L2 Euclidean norm of a vector (Python _l2).
            v = double(v);
            x = norm(v(:));
        end

        function r = rep(name, space, vec, cols, mat, coeffs)
            %REP One representation (Python _Rep): struct with Name, Space, Vec, Cols, Mat, Coeffs.
            r = struct('Name', name, 'Space', space, 'Vec', vec, 'Cols', cols, 'Mat', mat, 'Coeffs', coeffs);
        end

        function x = numpyInv(a)
            %NUMPYINV inv(a), nuga:LinAlgError('Singular matrix') where numpy.linalg.inv raises (exact zero pivot).
            [~, u] = lu(a);
            if any(diag(u) == 0)
                error('nuga:LinAlgError', 'Singular matrix');
            end
            state = warning('off', 'MATLAB:nearlySingularMatrix');
            cleanup = onCleanup(@() warning(state));
            x = inv(a);
        end

        function x = numpySolve(a, b)
            %NUMPYSOLVE np.linalg.solve(a, b): a \ b, nuga:LinAlgError for an exactly singular a.
            [l, u, p] = lu(a, 'vector');
            if any(diag(u) == 0)
                error('nuga:LinAlgError', 'Singular matrix');
            end
            state = warning('off', 'MATLAB:nearlySingularMatrix');
            cleanup = onCleanup(@() warning(state));
            x = u \ (l \ b(p, :));
        end

        function err = invarianceError(eigenspaces, apply)
            %INVARIANCEERROR Max relative rejection of apply(Q) from span(Q) over the eigenspaces; -1 when there are none.
            %   eigenspaces: struct array (Eigenvalue, Subspace) or [].
            if isempty(eigenspaces)
                err = -1.0;
                return;
            end
            err = 0.0;
            for k = 1:numel(eigenspaces)
                subspace = eigenspaces(k).Subspace;
                if isempty(subspace) || ~isprop(subspace, 'BasisMatrix')
                    continue;
                end
                q = double(subspace.BasisMatrix);
                mapped = apply(q);
                coeffs = q' * mapped;
                gram = q' * q;
                try
                    projCoeffs = nuga.validations.PseudoEuclideanAccuracyEvaluator.numpySolve(gram, coeffs);
                catch ME
                    if ~strcmp(ME.identifier, 'nuga:LinAlgError')
                        rethrow(ME);
                    end
                    projCoeffs = nuga.kernels.Utils.pinv(gram) * coeffs;
                end
                rejection = mapped - q * projCoeffs;
                rel = nuga.validations.PseudoEuclideanAccuracyEvaluator.fro(rejection) / max(1.0, nuga.validations.PseudoEuclideanAccuracyEvaluator.fro(mapped));
                err = max(err, rel);
            end
        end
    end

    % ================================================================== properties
    methods
        function s = get.WittSpace(obj)
            s = obj.Converter.BaseWittSpace;
        end

        function s = get.CanonicalSpace(obj)
            s = obj.Converter.BaseMetricSpace;
        end

        function s = get.SylvesterSpace(obj)
            s = obj.Converter.BaseQuadraticSpace;
        end

        function n = get.PositiveDimensions(obj)
            n = obj.P;
        end

        function n = get.NegativeDimensions(obj)
            n = obj.Q;
        end

        function n = get.Dim(obj)
            n = obj.P + obj.Q;
        end

        function tf = get.IsEuclidean(obj)
            tf = obj.Q == 0 && obj.P > 0;
        end

        function g = get.Gen(obj)
            g = obj.Random.Generator;
        end

        function f = failures(obj)
            %FAILURES The results that did not pass (cell of BenchmarkResult).
            f = obj.Results(cellfun(@(r) ~r.Passed, obj.Results));
        end

        function f = unexpectedFailures(obj)
            %UNEXPECTEDFAILURES The failures outside the BCH rows (what the Python CLI counts).
            f = obj.failures();
            f = f(cellfun(@(r) ~contains(r.Name, 'BCH'), f));
        end
    end

    % ================================================================== driver
    methods
        function runFullBenchmark(obj)
            %RUNFULLBENCHMARK Run every benchmark of the C# RunFullBenchmark (47 benchmarks).
            obj.Out(sprintf('--- Accuracy Benchmark: (p=%d, q=%d) over %d trials ---', obj.P, obj.Q, obj.Trials));
            % Space operations
            obj.runOrthogonalityBenchmark();
            obj.runNormPreservationBenchmark();
            obj.runMetricSkewSymmetryBenchmark();
            obj.runSimilarityMatrixExtractionBenchmark();
            obj.runSpaceLevelExpLogRoundtripBenchmark();
            obj.runBivectorSubspaceReconstructionBenchmark();
            obj.runSimilarityMapRatioBenchmark();
            obj.runRandomSimilitudeValidityBenchmark();
            obj.runGeneralizedEigenspaceInvarianceBenchmark();
            % Subspace operations
            obj.runProjectionMatrixConsistencyBenchmark();
            obj.runReflectionMatrixConsistencyBenchmark();
            obj.runCrossGramMatrixBenchmark();
            obj.runComplementOrthogonalityBenchmark();
            obj.runReciprocalSubspaceBenchmark();
            obj.runSubspaceMapUsingBenchmark();
            obj.runProjectSubspaceIdempotenceBenchmark();
            obj.runRejectSubspaceOrthogonalityBenchmark();
            obj.runHodgeDualOrthogonalityBenchmark();
            % Bivector operations
            obj.runBivectorInnerProductBenchmark();
            obj.runBivectorEuclideanDistanceBenchmark();
            obj.runBivectorCommutatorBenchmark();
            obj.runBivectorMapUsingBenchmark();
            obj.runBivectorExpMatrixBenchmark();
            obj.runBivectorCayleyTransformBenchmark();
            obj.runBivectorLeftRightContractionBenchmark();
            obj.runBivectorProjectVectorBenchmark();
            obj.runBivectorDecomposeToBladesBenchmark();
            obj.runBivector2formMatrixBenchmark();
            obj.runBivectorBchCombinatorBenchmark();
            obj.runBivectorSlerpBoundsBenchmark();
            % Similitude operations
            obj.runVectorMappingConsistencyBenchmark();
            obj.runColumnMappingConsistencyBenchmark();
            obj.runInverseCorrectnessBenchmark();
            obj.runCompositionAssociativityBenchmark();
            obj.runScalingCompositionBenchmark();
            obj.runBivectorTransformationBenchmark();
            obj.runBivectorSkewSymmetryBenchmark();
            obj.runBivectorMapCompositionBenchmark();
            obj.runLogExpRoundtripBenchmark();
            obj.runLogarithmSkewSymmetryBenchmark();
            obj.runReflectionNormalizationBenchmark();
            obj.runCrossSpaceConversionBenchmark();
            obj.runDeterminantPreservationBenchmark();
            obj.runHyperplaneReflectionBenchmark();
            obj.runConjugationBenchmark();
            obj.runSubspaceMappingBenchmark();
            obj.runEigenspaceInvarianceBenchmark();
        end
    end

    % ================================================================== engine
    methods (Hidden)
        function run(obj, title, makeInputs, perRep, reps, zeroIfEmpty)
            %RUN One benchmark: Trials draws of makeInputs(), perRep(rep, inputs) per representation.
            %   run(title, makeInputs, perRep, reps = obj.Reps, zeroIfEmpty = false). perRep returns
            %   the error or [] (Python None: no sample). An error is recorded as NaN.
            if nargin < 5 || isempty(reps), reps = obj.Reps; end
            if nargin < 6 || isempty(zeroIfEmpty), zeroIfEmpty = false; end
            names = {reps.Name};
            stats = cell(1, numel(reps));
            for r = 1:numel(reps)
                stats{r} = nuga.validations.DataStatistics(obj.Trials);
            end
            for trial = 1:obj.Trials
                try
                    inputs = makeInputs();
                catch ME
                    obj.countException(sprintf('%s [inputs]: %s: %s', title, ...
                        nuga.validations.CrossRepCommon.exceptionTypeName(ME), ME.message));
                    for r = 1:numel(reps)
                        stats{r}.add(NaN);
                    end
                    continue;
                end
                for r = 1:numel(reps)
                    try
                        value = perRep(reps(r), inputs);
                    catch ME
                        obj.countException(sprintf('%s [%s]: %s: %s', title, reps(r).Name, ...
                            nuga.validations.CrossRepCommon.exceptionTypeName(ME), ME.message));
                        value = NaN;
                    end
                    if ~isempty(value)
                        stats{r}.add(value);
                    end
                end
            end
            if zeroIfEmpty
                for r = 1:numel(stats)
                    if stats{r}.count() == 0
                        stats{r}.add(0.0);
                    end
                end
            end
            obj.printResults(title, names, stats);
        end

        function countException(obj, key)
            %COUNTEXCEPTION Increment the count of one error key.
            if isKey(obj.Exceptions, key)
                obj.Exceptions(key) = obj.Exceptions(key) + 1;
            else
                obj.Exceptions(key) = 1;
            end
        end

        function printResults(obj, testName, names, stats)
            %PRINTRESULTS Record one BenchmarkResult per representation; print the table unless a maximum is within tolerance.
            %   names: 1 x k cell of representation names; stats: 1 x k cell of DataStatistics.
            for k = 1:numel(names)
                obj.Results{end + 1} = nuga.validations.BenchmarkResult(obj.Dim, ...
                    sprintf('%s [%s]', testName, names{k}), stats{k}, obj.DisplayTolerance, ...
                    sprintf('(%d, %d)', obj.P, obj.Q));
            end
            maxima = cellfun(@(s) s.getMax(), stats);
            finite = maxima(~isnan(maxima));
            nearZero = any(abs(finite) <= obj.DisplayTolerance);
            if nearZero && ~obj.PrintAll
                return;
            end
            f = @nuga.validations.CrossRepCommon.formatE;
            obj.Out(sprintf('\nSpace signature: (%d, %d), [%s]', obj.P, obj.Q, testName));
            obj.Out([sprintf('%-15s | ', '') strjoin(cellfun(@(n) sprintf('%-12s', n), names, ...
                'UniformOutput', false), ' | ')]);
            obj.Out(repmat('-', 1, 18 + 15 * numel(names)));
            labels = {'Minimum Error', ' Median Error', 'Maximum Error'};
            getters = {@(s) s.getMin(), @(s) s.getMedian(), @(s) s.getMax()};
            for row = 1:3
                cells = cellfun(@(s) f(getters{row}(s), 12, 5), stats, 'UniformOutput', false);
                obj.Out([sprintf('%-15s | ', labels{row}) strjoin(cells, ' | ')]);
            end
            obj.Out('');
            longNames = containers.Map({obj.WITT, obj.DIAG, obj.QUAD, obj.EUCL}, ...
                {'Witt Basis', 'Diagonal Basis', 'Quadratic Basis', 'Euclidean Basis'});
            best = 1;
            for k = 2:numel(names)
                if maxima(k) < maxima(best)
                    best = k;
                end
            end
            obj.Out(sprintf('  > Winner (Maximum Error): %s (%s)', longNames(names{best}), ...
                nuga.PlaneExponential.pyFloatRepr(maxima(best))));
            obj.Out('');
        end
    end

    % ================================================================== inputs
    methods (Hidden)
        function v = randomVector(obj)
            %RANDOMVECTOR Witt vector with entries uniform in [-1, 1).
            v = obj.Random.realVector(obj.Dim);
        end

        function m = randomColumnMatrix(obj, rows, cols)
            %RANDOMCOLUMNMATRIX rows x cols matrix drawn column by column.
            m = zeros(rows, cols);
            for j = 1:cols
                m(:, j) = obj.Random.realVector(rows);
            end
        end

        function m = randomSkew(obj)
            %RANDOMSKEW Skew matrix with upper entries uniform in [-1, 1), drawn row by row.
            n = obj.Dim;
            m = zeros(n, n);
            for i = 1:n
                for j = (i + 1):n
                    val = obj.Random.nextDouble() * 2 - 1;
                    m(i, j) = val;
                    m(j, i) = -val;
                end
            end
        end

        function v = randomNonLightLikeWittVector(obj)
            %RANDOMNONLIGHTLIKEWITTVECTOR A random vector with |<v, v>| > MIN_NORM_RATIO |v|^2 (e_1 after 100 attempts).
            tol = obj.WittSpace.Tolerances.Zero;
            for attempt = 1:100
                v = obj.randomVector();
                if abs(obj.WittSpace.normSquared(v)) > max(tol * 10, obj.MIN_NORM_RATIO * (v(:).' * v(:)))
                    return;
                end
            end
            v = zeros(obj.Dim, 1);
            v(1) = 1.0;
        end

        function m = randomNonLightLikeBasis(obj, rows, cols)
            %RANDOMNONLIGHTLIKEBASIS rows x cols matrix of non-light-like Witt vectors.
            m = zeros(rows, cols);
            for j = 1:cols
                m(:, j) = obj.randomNonLightLikeWittVector();
            end
        end

        function s = randomWittSimilitude(obj, reflectionCount, scale)
            %RANDOMWITTSIMILITUDE Random Witt similitude; the reflection count is capped at n (C# GetRandomWittSimilitude).
            if nargin < 3 || isempty(scale), scale = 1.0; end
            s = obj.WittSpace.randomSimilitude(obj.Gen, min(reflectionCount, obj.WittSpace.Dimensions), scale);
        end

        function sims = similitudesFromWitt(obj, wittSim, metricSim, quadSim)
            %SIMILITUDESFROMWITT The similitude in every representation (struct, one field per representation name).
            if nargin < 3, metricSim = []; end
            if nargin < 4, quadSim = []; end
            normals = wittSim.getReflectionVectorsMatrix();
            if isempty(metricSim)
                metricSim = obj.Converter.wittToMetricSimilitude(wittSim);
            end
            if isempty(quadSim)
                quadSim = obj.SylvesterSpace.similitude(normals, wittSim.ScalingFactor);
            end
            sims = struct('Witt', wittSim, 'Diagonal', metricSim, 'Quadratic', quadSim);
            if obj.IsEuclidean
                sims.Euclidean = obj.EuclideanSpace.similitude(normals, wittSim.ScalingFactor);
            end
        end

        function sims = similitudeTriplet(obj, reflectionCount, scale)
            %SIMILITUDETRIPLET A random Witt similitude in every representation.
            if nargin < 3 || isempty(scale), scale = 1.0; end
            sims = obj.similitudesFromWitt(obj.randomWittSimilitude(reflectionCount, scale));
        end

        function sims = rotationSimilitudeTriplet(obj, scale)
            %ROTATIONSIMILITUDETRIPLET exp of a random normalized Witt bivector times scale, in every representation.
            if nargin < 2 || isempty(scale), scale = 1.0; end
            % normalize divides by the indefinite norm: a nearly null draw would give a huge rotor.
            while true
                wb = obj.WittSpace.randomBivector(obj.Gen);
                metricNorm = abs(wb.normSquared());
                if isfinite(metricNorm) && metricNorm >= obj.MIN_NORM_RATIO * sum(wb.CoefficientsMatrix(:) .^ 2)
                    break;
                end
            end
            wb = wb.normalize() * scale;
            mb = obj.Converter.wittToMetricBivector(wb);
            qb = obj.Converter.wittToQuadraticBivector(wb);
            ws = wb.exp();
            sims = obj.similitudesFromWitt(ws, mb.exp(), qb.exp());
        end

        function b = bivector(obj, rep, c)
            %BIVECTOR The representation's bivector for Witt coefficients c (Diagonal goes through the converter).
            if strcmp(rep.Name, nuga.validations.PseudoEuclideanAccuracyEvaluator.DIAG)
                b = obj.Converter.wittToMetricBivector(obj.WittSpace.bivectorFromCoefficientsMatrix(c));
                return;
            end
            b = rep.Space.bivectorFromCoefficientsMatrix(c);
        end

        function s = simFromNormals(obj, rep, wittSim, scale)
            %SIMFROMNORMALS The representation's similitude with the Witt similitude's normals (and scale).
            if nargin < 4 || isempty(scale), scale = wittSim.ScalingFactor; end
            if strcmp(rep.Name, obj.WITT)
                s = wittSim;
            elseif strcmp(rep.Name, obj.DIAG)
                s = obj.Converter.wittToMetricSimilitude(wittSim);
            else
                s = rep.Space.similitude(wittSim.getReflectionVectorsMatrix(), scale);
            end
        end

        function make = twoBasisInputs(obj, k1, k2)
            %TWOBASISINPUTS Input maker of two random column matrices with k1 and k2 columns.
            make = @() {obj.randomColumnMatrix(obj.Dim, k1), obj.randomColumnMatrix(obj.Dim, k2)};
        end

        function make = twoSkews(obj, factor)
            %TWOSKEWS Input maker of two random skew matrices times factor.
            if nargin < 2 || isempty(factor), factor = 1.0; end
            make = @() obj.drawTwoSkews(factor);
        end

        function inp = drawTwoSkews(obj, factor)
            %DRAWTWOSKEWS Two random skew matrices times factor (cell).
            c1 = obj.randomSkew();
            c2 = obj.randomSkew();
            inp = {c1 * factor, c2 * factor};
        end

        function err = spaceLevelInvarianceError(obj, space, linearMap) %#ok<INUSL>
            %SPACELEVELINVARIANCEERROR invarianceError of the space's generalized eigenspaces of linearMap; -1 on any error.
            try
                err = nuga.validations.PseudoEuclideanAccuracyEvaluator.invarianceError( ...
                    space.getGeneralizedEigenspaces(linearMap), @(q) linearMap * q);
            catch
                err = -1.0;
            end
        end

        function err = similitudeInvarianceError(obj, sim) %#ok<INUSL>
            %SIMILITUDEINVARIANCEERROR invarianceError of the similitude's generalized eigenspaces; -1 on any error.
            try
                err = nuga.validations.PseudoEuclideanAccuracyEvaluator.invarianceError( ...
                    sim.getGeneralizedEigenspaces(), @(q) sim.mapColumnVectors(q));
            catch
                err = -1.0;
            end
        end
    end

    % ============================================================ space operations
    methods
        function runOrthogonalityBenchmark(obj)
            %RUNORTHOGONALITYBENCHMARK ||R' M R - M|| for random metric-orthonormal R.
            mw = obj.WittSpace.MetricMatrix;
            obj.run('Orthogonality Preservation (||R^T M R - M||)', ...
                @() obj.WittSpace.randomOrthonormalMatrix(obj.Gen), @per);

            function e = per(rep, rW)
                %PER Error of one trial in the representation rep.
                r = rep.Mat(rW);
                m = obj.repMetric(rep, mw);
                e = obj.fro(r' * m * r - m);
            end
        end

        function runNormPreservationBenchmark(obj)
            %RUNNORMPRESERVATIONBENCHMARK | <Rv, Rv> - <v, v> |.
            obj.run('Vector Norm Preservation (| ||Rv||^2 - ||v||^2 |)', @make, @per);

            function inp = make()
                %MAKE Random input of one trial, shared by all representations.
                v = obj.randomVector();
                inp = {v, obj.WittSpace.randomOrthonormalMatrix(obj.Gen)};
            end

            function e = per(rep, inp)
                %PER Error of one trial in the representation rep.
                v = rep.Vec(inp{1});
                r = rep.Mat(inp{2});
                e = abs(rep.Space.normSquared(v) - rep.Space.normSquared(r * v));
            end
        end

        function runMetricSkewSymmetryBenchmark(obj)
            %RUNMETRICSKEWSYMMETRYBENCHMARK ||L' M + M L|| for random isometry generators L.
            mw = obj.WittSpace.MetricMatrix;
            obj.run('Lie Algebra Skew-Symmetry (||L^T M + M L||)', ...
                @() obj.WittSpace.randomBivectorIsometryGeneratorMatrix(obj.Gen), @per);

            function e = per(rep, lW)
                %PER Error of one trial in the representation rep.
                l = rep.Mat(lW);
                m = obj.repMetric(rep, mw);
                e = obj.fro(l' * m + m * l);
            end
        end

        function runSimilarityMatrixExtractionBenchmark(obj)
            %RUNSIMILARITYMATRIXEXTRACTIONBENCHMARK Relative error of similitudeFromSimilarityMatrix(S).
            obj.run('Similarity Matrix Extraction (||S'' - S||_F / ||S||_F)', @make, @per);

            function sims = make()
                %MAKE Random input of one trial, shared by all representations.
                scale = 1.0 + obj.Random.nextDouble();
                sims = obj.similitudeTriplet(4, scale);
            end

            function e = per(rep, sims)
                %PER Error of one trial in the representation rep.
                mat = sims.(rep.Name).getSimilarityMatrix();
                extracted = rep.Space.similitudeFromSimilarityMatrix(mat);
                e = obj.relativeFrobeniusError(extracted.getSimilarityMatrix(), mat);
            end
        end

        function runOptimalFrameRotationBenchmark(obj)
            %RUNOPTIMALFRAMEROTATIONBENCHMARK Procrustes residual (not part of runFullBenchmark, as in C#).
            frameCols = 3;
            obj.run('Optimal Frame Rotation Procrustes (||R_opt*A - B||_F / ||B||_F)', @make, @per);

            function inp = make()
                %MAKE Random input of one trial, shared by all representations.
                basis = obj.randomColumnMatrix(obj.Dim, frameCols);
                inp = {basis, obj.similitudeTriplet(2, 1.0)};
            end

            function e = per(rep, inp)
                %PER Error of one trial in the representation rep.
                basis = rep.Cols(inp{1});
                mapped = inp{2}.(rep.Name).mapColumnVectors(basis);
                rOpt = rep.Space.getOptimalFrameRotationMatrix(basis, mapped);
                e = obj.fro(rOpt * basis - mapped) / max(1.0, obj.fro(mapped));
            end
        end

        function runAlignBasesMappingBenchmark(obj)
            %RUNALIGNBASESMAPPINGBENCHMARK ||Aligned - Target|| (not part of runFullBenchmark, as in C#).
            obj.run('Align Bases Mapping (||Aligned - Target||_F)', ...
                @() {obj.Random.orthogonalMatrix(obj.Dim), obj.Random.orthogonalMatrix(obj.Dim)}, @per);

            function e = per(rep, inp)
                %PER Error of one trial in the representation rep.
                source = rep.Cols(inp{1});
                target = rep.Cols(inp{2});
                [aligned, ~] = rep.Space.alignBases(source, target);
                e = obj.fro(aligned - target);
            end
        end

        function runSpaceLevelExpLogRoundtripBenchmark(obj)
            %RUNSPACELEVELEXPLOGROUNDTRIPBENCHMARK ||exp(log(R)) - R|| through the space-level factories.
            obj.run('Space Exp-Log Roundtrip (||exp(log(R)) - R||_F)', ...
                @() obj.WittSpace.randomBivectorIsometryGeneratorMatrix(obj.Gen), @per);

            function e = per(rep, lW)
                %PER Error of one trial in the representation rep.
                s = rep.Space;
                r = s.similitudeFromBivectorIsometryGeneratorMatrix(rep.Mat(lW)).getIsometryMatrix();
                lPrime = s.bivectorFromRotorMatrix(r).getIsometryGeneratorMatrix();
                rPrime = s.similitudeFromBivectorIsometryGeneratorMatrix(lPrime).getIsometryMatrix();
                e = obj.fro(rPrime - r);
            end
        end

        function runBivectorSubspaceReconstructionBenchmark(obj)
            %RUNBIVECTORSUBSPACERECONSTRUCTIONBENCHMARK ||C' - C|| for bivectorSubspaceFromMatrix(u v' - v u').
            obj.run('Bivector Subspace Reconstruction (||C'' - C||_F)', @make, @per);

            function c = make()
                %MAKE Random input of one trial, shared by all representations.
                u = obj.randomNonLightLikeWittVector();
                v = obj.randomNonLightLikeWittVector();
                c = u * v' - v * u';
            end

            function e = per(rep, c)
                %PER Error of one trial in the representation rep.
                sub = rep.Space.bivectorSubspaceFromMatrix(c);
                e = obj.fro(sub.getBivectorMatrix() - c);
            end
        end

        function runSimilarityMapRatioBenchmark(obj)
            %RUNSIMILARITYMAPRATIOBENCHMARK |sigma - scale^2| of getSimilarityMapRatio.
            obj.run('Similarity Map Ratio (|sigma - scale^2|)', @make, @per);

            function inp = make()
                %MAKE Random input of one trial, shared by all representations.
                scale = 1.0 + obj.Random.nextDouble();
                inp = {scale, obj.similitudeTriplet(2, scale)};
            end

            function e = per(rep, inp)
                %PER Error of one trial in the representation rep.
                scale = inp{1};
                [~, sigma] = rep.Space.getSimilarityMapRatio(inp{2}.(rep.Name).getSimilarityMatrix());
                e = abs(sigma - scale * scale);
            end
        end

        function runRandomSimilitudeValidityBenchmark(obj)
            %RUNRANDOMSIMILITUDEVALIDITYBENCHMARK ||R' M R - M|| of each representation's own random similitude.
            %   C# draws each representation's similitude from the shared Random in turn.
            reps = obj.Reps;
            names = {reps.Name};
            stats = cell(1, numel(reps));
            for r = 1:numel(reps)
                stats{r} = nuga.validations.DataStatistics(obj.Trials);
            end
            for trial = 1:obj.Trials
                scale = 1.0 + obj.Random.nextDouble();
                for r = 1:numel(reps)
                    rep = reps(r);
                    try
                        sim = rep.Space.randomSimilitude(obj.Gen, min(4, rep.Space.Dimensions), scale);
                        rm = sim.getIsometryMatrix();
                        m = rep.Space.MetricMatrix;
                        stats{r}.add(obj.fro(rm' * m * rm - m));
                    catch ME
                        obj.countException(sprintf('Random Similitude Isometry Validity [%s]: %s: %s', ...
                            rep.Name, nuga.validations.CrossRepCommon.exceptionTypeName(ME), ME.message));
                        stats{r}.add(NaN);
                    end
                end
            end
            obj.printResults('Random Similitude Isometry Validity (||R^T M R - M||_F)', names, stats);
        end

        function runGeneralizedEigenspaceInvarianceBenchmark(obj)
            %RUNGENERALIZEDEIGENSPACEINVARIANCEBENCHMARK Max relative rejection of A*Q from the generalized eigenspaces of A.
            obj.run('Generalized Eigenspace Invariance (max relative rejection)', ...
                @() obj.randomColumnMatrix(obj.Dim, obj.Dim), @per, [], true);

            function e = per(rep, a)
                %PER Error of one trial in the representation rep.
                err = obj.spaceLevelInvarianceError(rep.Space, a);
                if err >= 0
                    e = err;
                else
                    e = [];
                end
            end
        end
    end

    % ============================================================ subspace operations
    methods
        function runProjectionMatrixConsistencyBenchmark(obj)
            %RUNPROJECTIONMATRIXCONSISTENCYBENCHMARK ||P*v - projectVector(v)||.
            obj.run('Projection Matrix Consistency (||P*v - Proj(v)||_2)', ...
                @() {obj.randomColumnMatrix(obj.Dim, 2), obj.randomVector()}, @per);

            function e = per(rep, inp)
                %PER Error of one trial in the representation rep.
                sub = rep.Space.subspace(rep.Cols(inp{1}));
                v = rep.Vec(inp{2});
                e = obj.l2(sub.getProjectionMatrix() * v - sub.projectVector(v));
            end
        end

        function runReflectionMatrixConsistencyBenchmark(obj)
            %RUNREFLECTIONMATRIXCONSISTENCYBENCHMARK ||R*v - reflectVector(v)||.
            obj.run('Reflection Matrix Consistency (||R*v - Refl(v)||_2)', ...
                @() {obj.randomColumnMatrix(obj.Dim, 2), obj.randomVector()}, @per);

            function e = per(rep, inp)
                %PER Error of one trial in the representation rep.
                sub = rep.Space.subspace(rep.Cols(inp{1}));
                v = rep.Vec(inp{2});
                e = obj.l2(sub.getReflectionMatrix() * v - sub.reflectVector(v));
            end
        end

        function runCrossGramMatrixBenchmark(obj)
            %RUNCROSSGRAMMATRIXBENCHMARK ||getCrossGramMatrix - Q_A' M Q_B||.
            obj.run('Cross Gram Matrix (||C - Q_A^T M Q_B||_F)', ...
                @() {obj.randomNonLightLikeBasis(obj.Dim, 2), obj.randomNonLightLikeBasis(obj.Dim, 3)}, @per);

            function e = per(rep, inp)
                %PER Error of one trial in the representation rep.
                s1 = rep.Space.subspace(rep.Cols(inp{1}));
                s2 = rep.Space.subspace(rep.Cols(inp{2}));
                expected = s1.BasisMatrix' * rep.Space.MetricMatrix * s2.BasisMatrix;
                e = obj.fro(s1.getCrossGramMatrix(s2) - expected);
            end
        end

        function runComplementOrthogonalityBenchmark(obj)
            %RUNCOMPLEMENTORTHOGONALITYBENCHMARK ||Q_A' M Q_C|| for the complement C of A.
            obj.run('Complement Orthogonality (||Q_A^T M Q_C||_F)', ...
                @() obj.randomColumnMatrix(obj.Dim, 2), @per);

            function e = per(rep, basis)
                %PER Error of one trial in the representation rep.
                sub = rep.Space.subspace(rep.Cols(basis));
                comp = sub.complement();
                e = obj.fro(sub.BasisMatrix' * rep.Space.MetricMatrix * comp.BasisMatrix);
            end
        end

        function runReciprocalSubspaceBenchmark(obj)
            %RUNRECIPROCALSUBSPACEBENCHMARK |A . A_recip - 1|.
            obj.run('Reciprocal Subspace (|A * A_recip - 1|)', @make, @per);

            function basis = make()
                %MAKE Random input of one trial, shared by all representations.
                r = obj.WittSpace.randomOrthonormalMatrix(obj.Gen);
                basis = [r(:, 1), r(:, 2)];
            end

            function e = per(rep, basis)
                %PER Error of one trial in the representation rep.
                sub = rep.Space.subspace(rep.Cols(basis));
                e = abs(sub.innerProduct(sub.getReciprocalSubspace()) - 1.0);
            end
        end

        function runSubspaceMapUsingBenchmark(obj)
            %RUNSUBSPACEMAPUSINGBENCHMARK |weight(mapUsing(scale*I)) - weight*scale^2|.
            obj.run('Subspace MapUsing (|Weight_Mapped - Weight * det(M)|)', @make, @per);

            function inp = make()
                %MAKE Random input of one trial, shared by all representations.
                scale = 1.0 + obj.Random.nextDouble();
                inp = {scale, obj.randomColumnMatrix(obj.Dim, 2)};
            end

            function e = per(rep, inp)
                %PER Error of one trial in the representation rep.
                scale = inp{1};
                sub = rep.Space.subspace(rep.Cols(inp{2}));
                mapped = sub.mapUsing(eye(obj.Dim) * scale);
                e = abs(mapped.Weight - sub.Weight * scale ^ 2);
            end
        end

        function runProjectSubspaceIdempotenceBenchmark(obj)
            %RUNPROJECTSUBSPACEIDEMPOTENCEBENCHMARK ||P(Proj_B) - Proj_B|| for Proj_B = projectSubspace(B).
            obj.run('Project Subspace Idempotence (||Proj(Proj_B) - Proj_B||_F)', obj.twoBasisInputs(2, 2), @per);

            function e = per(rep, inp)
                %PER Error of one trial in the representation rep.
                s1 = rep.Space.subspace(rep.Cols(inp{1}));
                s2 = rep.Space.subspace(rep.Cols(inp{2}));
                proj = s1.projectSubspace(s2);
                e = obj.fro(proj.getProjectionMatrix() * proj.BasisMatrix - proj.BasisMatrix);
            end
        end

        function runRejectSubspaceOrthogonalityBenchmark(obj)
            %RUNREJECTSUBSPACEORTHOGONALITYBENCHMARK ||Q_A' M Rej_B||.
            obj.run('Reject Subspace Orthogonality (||Q_A^T M Rej_B||_F)', obj.twoBasisInputs(2, 2), @per);

            function e = per(rep, inp)
                %PER Error of one trial in the representation rep.
                s1 = rep.Space.subspace(rep.Cols(inp{1}));
                s2 = rep.Space.subspace(rep.Cols(inp{2}));
                rej = s1.rejectSubspace(s2);
                e = obj.fro(s1.BasisMatrix' * rep.Space.MetricMatrix * rej.BasisMatrix);
            end
        end

        function runHodgeDualOrthogonalityBenchmark(obj)
            %RUNHODGEDUALORTHOGONALITYBENCHMARK ||Q_A' Q_Dual|| (Euclidean orthogonality of the Hodge dual).
            obj.run('Hodge Dual Euclidean Orthogonality (||Q_A^T Q_Dual||_F)', ...
                @() obj.randomColumnMatrix(obj.Dim, 2), @per);

            function e = per(rep, basis)
                %PER Error of one trial in the representation rep.
                sub = rep.Space.subspace(rep.Cols(basis));
                e = obj.fro(sub.BasisMatrix' * sub.hodgeDual().BasisMatrix);
            end
        end
    end

    % ============================================================ bivector operations
    methods
        function runBivectorInnerProductBenchmark(obj)
            %RUNBIVECTORINNERPRODUCTBENCHMARK |B1 . B2 - (-Tr(L1 L2)/2)|.
            obj.run('Bivector Inner Product (|B1.B2 - (-0.5*Tr(L1*L2))|)', obj.twoSkews(), @per);

            function e = per(rep, inp)
                %PER Error of one trial in the representation rep.
                b1 = obj.bivector(rep, inp{1});
                b2 = obj.bivector(rep, inp{2});
                expected = -0.5 * trace(b1.getIsometryGeneratorMatrix() * b2.getIsometryGeneratorMatrix());
                e = abs(b1.innerProduct(b2) - expected);
            end
        end

        function runBivectorEuclideanDistanceBenchmark(obj)
            %RUNBIVECTOREUCLIDEANDISTANCEBENCHMARK |euclideanDistanceTo - ||C1 - C2||_F / sqrt(2)|.
            invSqrt2 = 1.0 / sqrt(2.0);
            obj.run('Euclidean Distance (|Dist - ||C1-C2||_F|)', obj.twoSkews(), @per);

            function e = per(rep, inp)
                %PER Error of one trial in the representation rep.
                b1 = obj.bivector(rep, inp{1});
                b2 = obj.bivector(rep, inp{2});
                c1 = rep.Coeffs(inp{1});
                c2 = rep.Coeffs(inp{2});
                e = abs(b1.euclideanDistanceTo(b2) - obj.fro((c1 - c2) * invSqrt2));
            end
        end

        function runBivectorCommutatorBenchmark(obj)
            %RUNBIVECTORCOMMUTATORBENCHMARK ||[X, Y]_C - (L1 C2 - L2 C1)|| (Diagonal: C from wittToMetricMatrix, as in C#).
            obj.run('Bivector Commutator (||[X,Y]_C - (L1*C2 - L2*C1)||_F)', obj.twoSkews(), @per);

            function e = per(rep, inp)
                %PER Error of one trial in the representation rep.
                b1 = obj.bivector(rep, inp{1});
                b2 = obj.bivector(rep, inp{2});
                c1 = rep.Mat(inp{1});
                c2 = rep.Mat(inp{2});
                expected = b1.getIsometryGeneratorMatrix() * c2 - b2.getIsometryGeneratorMatrix() * c1;
                e = obj.fro(b1.commutator(b2).CoefficientsMatrix - expected);
            end
        end

        function runBivectorMapUsingBenchmark(obj)
            %RUNBIVECTORMAPUSINGBENCHMARK ||mapUsing(S) - S C S'||.
            obj.run('Bivector MapUsing (||MapUsing(S) - S*C*S^T||_F)', @make, @per);

            function inp = make()
                %MAKE Random input of one trial, shared by all representations.
                c = obj.randomSkew();
                inp = {c, obj.similitudeTriplet(2)};
            end

            function e = per(rep, inp)
                %PER Error of one trial in the representation rep.
                c = inp{1};
                b = obj.bivector(rep, c);
                s = inp{2}.(rep.Name).getSimilarityMatrix();
                cc = rep.Coeffs(c);
                e = obj.fro(b.mapUsing(s).CoefficientsMatrix - s * cc * s');
            end
        end

        function runBivectorExpMatrixBenchmark(obj)
            %RUNBIVECTOREXPMATRIXBENCHMARK ||expAsMatrix - referenceExp(L)||.
            obj.run('Bivector Exp Matrix (||exp(L) - L.ExpOfMatrix()||_F)', @() obj.randomSkew(), @per);

            function e = per(rep, c)
                %PER Error of one trial in the representation rep.
                b = obj.bivector(rep, c);
                e = obj.fro(b.expAsMatrix() - nuga.validations.CrossRepCommon.referenceExp( ...
                    b.getIsometryGeneratorMatrix()));
            end
        end

        function runBivectorCayleyTransformBenchmark(obj)
            %RUNBIVECTORCAYLEYTRANSFORMBENCHMARK ||getCayleyTransformRotor - (I - L)(I + L)^-1||.
            obj.run('Cayley Transform Rotor (||R - (I-L)(I+L)^-1||_F)', @() obj.randomSkew(), @per);

            function e = per(rep, c)
                %PER Error of one trial in the representation rep.
                b = obj.bivector(rep, c);
                l = b.getIsometryGeneratorMatrix();
                i = eye(size(l, 1));
                e = obj.fro(b.getCayleyTransformRotor() - (i - l) * obj.numpyInv(i + l));
            end
        end

        function runBivectorLeftRightContractionBenchmark(obj)
            %RUNBIVECTORLEFTRIGHTCONTRACTIONBENCHMARK ||v _| B + L v|| + ||B |_ v - L v|| (Witt vector for every representation).
            obj.run(sprintf('Left/Right Contraction (||v%sB + Lv|| + ||B%sv - Lv||)', char(8971), char(8970)), ...
                @() {obj.randomSkew(), obj.randomVector()}, @per);

            function e = per(rep, inp)
                %PER Error of one trial in the representation rep.
                v = inp{2};
                b = obj.bivector(rep, inp{1});
                l = b.getIsometryGeneratorMatrix();
                e = obj.l2(b.leftContractionWithVector(v) + l * v) + obj.l2(b.rightContractionWithVector(v) - l * v);
            end
        end

        function runBivectorProjectVectorBenchmark(obj)
            %RUNBIVECTORPROJECTVECTORBENCHMARK ||L (v - projectVector(v))|| (Witt vector for every representation).
            obj.run('Project Vector (||L(v - proj)||_2)', @() {obj.randomSkew(), obj.randomVector()}, @per);

            function e = per(rep, inp)
                %PER Error of one trial in the representation rep.
                v = inp{2};
                b = obj.bivector(rep, inp{1});
                e = obj.l2(b.getIsometryGeneratorMatrix() * (v - b.projectVector(v)));
            end
        end

        function runBivectorDecomposeToBladesBenchmark(obj)
            %RUNBIVECTORDECOMPOSETOBLADESBENCHMARK ||sum_k w_k (v1_k ^ v2_k) - C||.
            obj.run(sprintf('Decompose To Blades (||Sum(w_k * v1_k %s v2_k) - C||_F)', char(8743)), ...
                @() obj.randomSkew(), @per);

            function e = per(rep, c)
                %PER Error of one trial in the representation rep.
                b = obj.bivector(rep, c);
                total = zeros(obj.Dim, obj.Dim);
                blades = b.decomposeToBlades();
                for k = 1:numel(blades)
                    blade = blades{k};
                    w = blade.Weight;
                    q = blade.BasisMatrix;
                    v1 = q(:, 1);
                    v2 = q(:, 2);
                    total = total + w * (v1 * v2' - v2 * v1');
                end
                e = obj.fro(total - rep.Coeffs(c));
            end
        end

        function runBivector2formMatrixBenchmark(obj)
            %RUNBIVECTOR2FORMMATRIXBENCHMARK ||get2formMatrix - M C M||.
            obj.run('2-Form Matrix (||Omega - M*C*M||_F)', @() obj.randomSkew(), @per);

            function e = per(rep, c)
                %PER Error of one trial in the representation rep.
                b = obj.bivector(rep, c);
                m = rep.Space.MetricMatrix;
                e = obj.fro(b.get2formMatrix() - m * rep.Coeffs(c) * m);
            end
        end

        function runBivectorBchCombinatorBenchmark(obj)
            %RUNBIVECTORBCHCOMBINATORBENCHMARK ||exp(BCH(X, Y)) - exp(X) exp(Y)|| for bivectors of size 0.1.
            obj.run('BCH Combinator (||exp(BCH(X,Y)) - exp(X)*exp(Y)||_F)', obj.twoSkews(0.1), @per);

            function e = per(rep, inp)
                %PER Error of one trial in the representation rep.
                b1 = obj.bivector(rep, inp{1});
                b2 = obj.bivector(rep, inp{2});
                bch = b1.bchCombinator(b2);
                refExp = @nuga.validations.CrossRepCommon.referenceExp;
                expected = refExp(b1.getIsometryGeneratorMatrix()) * refExp(b2.getIsometryGeneratorMatrix());
                e = obj.fro(refExp(bch.getIsometryGeneratorMatrix()) - expected);
            end
        end

        function runBivectorSlerpBoundsBenchmark(obj)
            %RUNBIVECTORSLERPBOUNDSBENCHMARK ||slerp(0) - X|| + ||slerp(1) - Y||.
            obj.run('SLERP Bounds (||SLERP(0)-X|| + ||SLERP(1)-Y||)', obj.twoSkews(), @per);

            function e = per(rep, inp)
                %PER Error of one trial in the representation rep.
                b1 = obj.bivector(rep, inp{1});
                b2 = obj.bivector(rep, inp{2});
                c1 = rep.Coeffs(inp{1});
                c2 = rep.Coeffs(inp{2});
                e = obj.fro(b1.slerp(b2, 0.0).CoefficientsMatrix - c1) ...
                    + obj.fro(b1.slerp(b2, 1.0).CoefficientsMatrix - c2);
            end
        end
    end

    % ============================================================ similitude operations
    methods
        function runVectorMappingConsistencyBenchmark(obj)
            %RUNVECTORMAPPINGCONSISTENCYBENCHMARK ||mapVector(v) - S v||.
            obj.run(sprintf('Vector Mapping Consistency (||MapVector(v) - S%sv||%s)', char(183), char(8322)), ...
                @() {obj.similitudeTriplet(4), obj.randomVector()}, @per);

            function e = per(rep, inp)
                %PER Error of one trial in the representation rep.
                sim = inp{1}.(rep.Name);
                v = rep.Vec(inp{2});
                e = obj.l2(sim.mapVector(v) - sim.getSimilarityMatrix() * v);
            end
        end

        function runColumnMappingConsistencyBenchmark(obj)
            %RUNCOLUMNMAPPINGCONSISTENCYBENCHMARK ||mapColumnVectors(M) - S M||.
            obj.run(sprintf('Column Mapping Consistency (||MapCols(M) - S%sM||_F)', char(183)), ...
                @() {obj.similitudeTriplet(4), obj.randomColumnMatrix(obj.Dim, 8)}, @per);

            function e = per(rep, inp)
                %PER Error of one trial in the representation rep.
                sim = inp{1}.(rep.Name);
                m = rep.Cols(inp{2});
                e = obj.fro(sim.mapColumnVectors(m) - sim.getSimilarityMatrix() * m);
            end
        end

        function runInverseCorrectnessBenchmark(obj)
            %RUNINVERSECORRECTNESSBENCHMARK ||S^-1(S v) - v||.
            obj.run(sprintf('Inverse Correctness (||S%s%s(S%sv) - v||%s)', char(8315), char(185), char(183), ...
                char(8322)), @make, @per);

            function inp = make()
                %MAKE Random input of one trial, shared by all representations.
                sims = obj.similitudeTriplet(4, 1.0 + obj.Random.nextDouble());
                inp = {sims, obj.randomVector()};
            end

            function e = per(rep, inp)
                %PER Error of one trial in the representation rep.
                sim = inp{1}.(rep.Name);
                v = rep.Vec(inp{2});
                e = obj.l2(sim.getInverse().mapVector(sim.mapVector(v)) - v);
            end
        end

        function runCompositionAssociativityBenchmark(obj)
            %RUNCOMPOSITIONASSOCIATIVITYBENCHMARK ||((A o B) o C) v - (A o (B o C)) v||.
            obj.run(sprintf('Composition Associativity (||(A%sB)%sC%sv - A%s(B%sC)%sv||%s)', char(8728), ...
                char(8728), char(183), char(8728), char(8728), char(183), char(8322)), @make, @per);

            function inp = make()
                %MAKE Random input of one trial, shared by all representations.
                a = obj.randomWittSimilitude(2);
                b = obj.randomWittSimilitude(2);
                c = obj.randomWittSimilitude(2);
                inp = {a, b, c, obj.randomVector()};
            end

            function e = per(rep, inp)
                %PER Error of one trial in the representation rep.
                a = obj.simFromNormals(rep, inp{1});
                b = obj.simFromNormals(rep, inp{2});
                c = obj.simFromNormals(rep, inp{3});
                v = rep.Vec(inp{4});
                left = a.compose(b).compose(c).mapVector(v);
                right = a.compose(b.compose(c)).mapVector(v);
                e = obj.l2(left - right);
            end
        end

        function runScalingCompositionBenchmark(obj)
            %RUNSCALINGCOMPOSITIONBENCHMARK |scale(A o B) - scale(A) scale(B)|.
            obj.run(sprintf('Scaling Composition (|scale(A%sB) - scale(A)%sscale(B)|)', char(8728), char(183)), ...
                @make, @per);

            function inp = make()
                %MAKE Random input of one trial, shared by all representations.
                sA = 1.0 + obj.Random.nextDouble();
                sB = 0.5 + obj.Random.nextDouble();
                inp = {sA, sB, obj.randomWittSimilitude(2, sA), obj.randomWittSimilitude(3, sB)};
            end

            function e = per(rep, inp)
                %PER Error of one trial in the representation rep.
                sA = inp{1};
                sB = inp{2};
                a = obj.simFromNormals(rep, inp{3}, sA);
                b = obj.simFromNormals(rep, inp{4}, sB);
                e = abs(a.compose(b).ScalingFactor - sA * sB);
            end
        end

        function runBivectorTransformationBenchmark(obj)
            %RUNBIVECTORTRANSFORMATIONBENCHMARK ||mapBivector(B) - s^2 R C R'||.
            obj.run(sprintf('Bivector Transformation (||MapBivector(B) - s%s%sR%sC%sR%s||_F)', char(178), ...
                char(183), char(183), char(183), char(7488)), @make, @per);

            function inp = make()
                %MAKE Random input of one trial, shared by all representations.
                scale = 1.0 + obj.Random.nextDouble();
                sims = obj.similitudeTriplet(2, scale);
                inp = {scale, sims, obj.randomSkew()};
            end

            function e = per(rep, inp)
                %PER Error of one trial in the representation rep.
                scale = inp{1};
                sim = inp{2}.(rep.Name);
                b = obj.bivector(rep, inp{3});
                r = sim.getIsometryMatrix();
                expected = scale * scale * r * b.CoefficientsMatrix * r';
                e = obj.fro(sim.mapBivector(b).CoefficientsMatrix - expected);
            end
        end

        function runBivectorSkewSymmetryBenchmark(obj)
            %RUNBIVECTORSKEWSYMMETRYBENCHMARK ||C' + C'^T|| of a mapped bivector.
            obj.run(sprintf('Bivector Skew-Symmetry (||C'' + C''%s||_F)', char(7488)), ...
                @() {obj.similitudeTriplet(4), obj.randomSkew()}, @per);

            function e = per(rep, inp)
                %PER Error of one trial in the representation rep.
                res = inp{1}.(rep.Name).mapBivector(obj.bivector(rep, inp{2})).CoefficientsMatrix;
                e = obj.fro(res + res');
            end
        end

        function runBivectorMapCompositionBenchmark(obj)
            %RUNBIVECTORMAPCOMPOSITIONBENCHMARK ||A(B(Biv)) - (A o B)(Biv)||.
            obj.run(sprintf('Bivector Map Composition (||A(B(Biv)) - (A%sB)(Biv)||_F)', char(8728)), @make, @per);

            function inp = make()
                %MAKE Random input of one trial, shared by all representations.
                a = obj.randomWittSimilitude(2);
                b = obj.randomWittSimilitude(2);
                inp = {a, b, obj.randomSkew()};
            end

            function e = per(rep, inp)
                %PER Error of one trial in the representation rep.
                a = obj.simFromNormals(rep, inp{1});
                b = obj.simFromNormals(rep, inp{2});
                biv = obj.bivector(rep, inp{3});
                nested = a.mapBivector(b.mapBivector(biv));
                composed = a.compose(b).mapBivector(biv);
                e = obj.fro(nested.CoefficientsMatrix - composed.CoefficientsMatrix);
            end
        end

        function runLogExpRoundtripBenchmark(obj)
            %RUNLOGEXPROUNDTRIPBENCHMARK ||exp(log(R)) - R|| through the similitude logarithm.
            obj.run(sprintf('Log-Exp Roundtrip (||exp(log(R)%sM) - R||_F)', char(183)), ...
                @() obj.rotationSimilitudeTriplet(0.1), @per);

            function e = per(rep, sims)
                %PER Error of one trial in the representation rep.
                sim = sims.(rep.Name);
                biv = rep.Space.bivectorFromIsometryGeneratorMatrix(sim.getLogarithmMatrix());
                e = obj.fro(biv.expAsMatrix() - sim.getIsometryMatrix());
            end
        end

        function runLogarithmSkewSymmetryBenchmark(obj)
            %RUNLOGARITHMSKEWSYMMETRYBENCHMARK ||C + C'|| of the logarithm's coefficients.
            obj.run(sprintf('Logarithm Skew-Symmetry (||C + C%s||_F)', char(7488)), ...
                @() obj.rotationSimilitudeTriplet(0.1), @per);

            function e = per(rep, sims)
                %PER Error of one trial in the representation rep.
                c = rep.Space.bivectorCoefficientsFromIsometryGeneratorMatrix(sims.(rep.Name).getLogarithmMatrix());
                e = obj.fro(c + c');
            end
        end

        function runReflectionNormalizationBenchmark(obj)
            %RUNREFLECTIONNORMALIZATIONBENCHMARK ||S - S_normalized||.
            obj.run('Reflection Normalization Invariance (||S - S_norm||_F)', ...
                @() obj.similitudeTriplet(4, 1.0 + obj.Random.nextDouble()), @per);

            function e = per(rep, sims)
                %PER Error of one trial in the representation rep.
                sim = sims.(rep.Name);
                e = obj.fro(sim.getSimilarityMatrix() - sim.normalizeReflections().getSimilarityMatrix());
            end
        end

        function runCrossSpaceConversionBenchmark(obj)
            %RUNCROSSSPACECONVERSIONBENCHMARK ||S - S_roundtrip|| through the Witt <-> metric converter.
            c = obj.Converter;
            obj.run('Cross-Space Conversion Roundtrip (||S - S_roundtrip||_F)', @make, @per);

            function inp = make()
                %MAKE Random input of one trial, shared by all representations.
                scale = 1.0 + obj.Random.nextDouble();
                wittSim = obj.randomWittSimilitude(4, scale);
                metricSim = c.wittToMetricSimilitude(wittSim);
                wittRoundtrip = c.metricToWittSimilitude(metricSim);
                inp = {scale, wittSim, metricSim, wittRoundtrip};
            end

            function e = per(rep, inp)
                %PER Error of one trial in the representation rep.
                scale = inp{1};
                wittSim = inp{2};
                metricSim = inp{3};
                wittRt = inp{4};
                if strcmp(rep.Name, obj.WITT)
                    e = obj.fro(wittSim.getSimilarityMatrix() - wittRt.getSimilarityMatrix());
                    return;
                end
                if strcmp(rep.Name, obj.DIAG)
                    metricRt = c.wittToMetricSimilitude(c.metricToWittSimilitude(metricSim));
                    e = obj.fro(metricSim.getSimilarityMatrix() - metricRt.getSimilarityMatrix());
                    return;
                end
                a = rep.Space.similitude(wittSim.getReflectionVectorsMatrix(), scale);
                b = rep.Space.similitude(wittRt.getReflectionVectorsMatrix(), scale);
                e = obj.fro(a.getSimilarityMatrix() - b.getSimilarityMatrix());
            end
        end

        function runDeterminantPreservationBenchmark(obj)
            %RUNDETERMINANTPRESERVATIONBENCHMARK ||det(R)| - 1|.
            obj.run('Determinant Preservation (||det(R)| - 1|)', @() obj.similitudeTriplet(4, 1.0), @per);

            function e = per(rep, sims)
                %PER Error of one trial in the representation rep.
                e = abs(abs(det(sims.(rep.Name).getIsometryMatrix())) - 1.0);
            end
        end

        function runHyperplaneReflectionBenchmark(obj)
            %RUNHYPERPLANEREFLECTIONBENCHMARK Relative error of reflectInHyperplane(n) against H_n S H_n.
            obj.run(sprintf(['Hyperplane Reflection (||S'' - H_n%sS%sH_n||_F / ' ...
                '||H_n%sS%sH_n||_F)'], char(183), char(183), char(183), char(183)), @make, @per);

            function inp = make()
                %MAKE Random input of one trial, shared by all representations.
                sims = obj.similitudeTriplet(3, 1.0 + obj.Random.nextDouble());
                inp = {sims, obj.randomNonLightLikeWittVector()};
            end

            function e = per(rep, inp)
                %PER Error of one trial in the representation rep.
                sim = inp{1}.(rep.Name);
                n = rep.Vec(inp{2});
                reflected = sim.reflectInHyperplane(n);
                coN = rep.Space.MetricMatrix * n;
                h = eye(obj.Dim) - (2.0 / (n' * coN)) * (n * coN');
                expected = h * sim.getSimilarityMatrix() * h;
                e = obj.relativeFrobeniusError(reflected.getSimilarityMatrix(), expected);
            end
        end

        function runConjugationBenchmark(obj)
            %RUNCONJUGATIONBENCHMARK Relative error of mapSimilitude(B) against R S_B R^-1.
            obj.run(sprintf(['Conjugation MapSimilitude (||MapSim(B) - s%sR%sS_B%sR%s%s||_F / ' ...
                '||s%sR%sS_B%sR%s%s||_F)'], char(183), char(183), char(183), char(8315), char(185), ...
                char(183), char(183), char(183), char(8315), char(185)), @make, @per);

            function inp = make()
                %MAKE Random input of one trial, shared by all representations.
                a = obj.randomWittSimilitude(2, 1.0 + obj.Random.nextDouble());
                b = obj.randomWittSimilitude(2, 1.0 + obj.Random.nextDouble());
                inp = {a, b};
            end

            function e = per(rep, inp)
                %PER Error of one trial in the representation rep.
                a = obj.simFromNormals(rep, inp{1});
                b = obj.simFromNormals(rep, inp{2});
                r = a.getIsometryMatrix();
                expected = r * b.getSimilarityMatrix() * obj.numpyInv(r);
                e = obj.relativeFrobeniusError(a.mapSimilitude(b).getSimilarityMatrix(), expected);
            end
        end

        function runSubspaceMappingBenchmark(obj)
            %RUNSUBSPACEMAPPINGBENCHMARK ||Gram(S V) - s^2 Gram(V)||.
            obj.run(sprintf('Subspace Gram Preservation (||Gram(S%sV) - s%s%sGram(V)||_F)', char(183), ...
                char(178), char(183)), @make, @per);

            function inp = make()
                %MAKE Random input of one trial, shared by all representations.
                scale = 1.0 + obj.Random.nextDouble();
                sims = obj.similitudeTriplet(2, scale);
                inp = {scale, sims, obj.randomColumnMatrix(obj.Dim, 3)};
            end

            function e = per(rep, inp)
                %PER Error of one trial in the representation rep.
                scale = inp{1};
                basis = rep.Cols(inp{3});
                mapped = inp{2}.(rep.Name).mapColumnVectors(basis);
                s = rep.Space;
                gram = basis' * s.getMetricWeightedColumnVectors(basis);
                mappedGram = mapped' * s.getMetricWeightedColumnVectors(mapped);
                e = obj.fro(mappedGram - scale * scale * gram);
            end
        end

        function runEigenspaceInvarianceBenchmark(obj)
            %RUNEIGENSPACEINVARIANCEBENCHMARK Max relative rejection of S Q from the similitude's generalized eigenspaces.
            obj.run('Eigenspace Invariance (max relative rejection)', ...
                @() obj.similitudeTriplet(2, 1.0), @per, [], true);

            function e = per(rep, sims)
                %PER Error of one trial in the representation rep.
                err = obj.similitudeInvarianceError(sims.(rep.Name));
                if err >= 0
                    e = err;
                else
                    e = [];
                end
            end
        end
    end

    methods (Hidden)
        function m = repMetric(obj, rep, wittMetric) %#ok<INUSL>
            %REPMETRIC The representation's metric: the converted Witt metric for Diagonal (as in C#), its own otherwise.
            if strcmp(rep.Name, nuga.validations.PseudoEuclideanAccuracyEvaluator.DIAG)
                m = rep.Mat(wittMetric);
            else
                m = rep.Space.MetricMatrix;
            end
        end
    end
end
