classdef QuadraticBivectorsEuclideanAccuracyEvaluator < nuga.validations.CrossRepresentationEvaluatorBase
    %QUADRATICBIVECTORSEUCLIDEANACCURACYEVALUATOR EuclideanBivector (reference) vs CanonicalBivector / SylvesterBivector / WittBivector.
    %   Port of validations/quadratic_bivectors_euclidean.py (C#
    %   Validations/Bivectors/QuadraticBivectorsEuclideanAccuracyEvaluator.cs). Cross-representation
    %   accuracy evaluator for the Euclidean metric on the bivector classes over the Euclidean
    %   space of each representation. Each trial builds the same coefficient matrices in all four
    %   spaces and compares every computation against the Euclidean class.
    %
    %   Each measurement is recorded per representation; an exception or a non-finite error is
    %   counted as a failure of that representation (C# RepresentationStatistics, here
    %   nuga.validations.CrossEuclideanRepresentationStatistics) and reported next to its line. A
    %   failure count above zero is also recorded as a failing BenchmarkResult named
    %   "<test> [<representation> failures]".
    %
    %   e = nuga.validations.QuadraticBivectorsEuclideanAccuracyEvaluator(n, trials, seed);
    %   e.runFullBenchmark();                      % results in e.Results
    %   list = nuga.validations.QuadraticBivectorsEuclideanAccuracyEvaluator.runFullBenchmarks(trials, seed, minDims, maxDims);
    %   [bad, list] = nuga.validations.QuadraticBivectorsEuclideanAccuracyEvaluator.runCrossBivectorsEuclidean(minDims, maxDims, trials, seed);
    %
    %   Porting notes
    %   - Python skips the C# rows without a Python counterpart (AsSparseSkewSymmetric, the
    %     buffer and span overloads, the Bch/Taylor/Krylov/Projection/SimpleBlade workspaces);
    %     so does this port.
    %   - The module class RepresentationStatistics is nuga.validations.CrossEuclideanRepresentationStatistics
    %     (a separate handle class: QuadraticSimilitudesEuclideanAccuracyEvaluator uses it too,
    %     and the Witt evaluators have a class of the same Python name).
    %   - The frozen dataclass BivectorInputs is a struct (fields CoefficientsA, CoefficientsB,
    %     Scale, Parameter, VectorA, VectorB, Probe, Normal, Frame, Mapping, Rotation) built by the
    %     Static Hidden factory bivectorInputs.
    %   - The module functions _random_vector, _random_matrix, _random_skew and _random_frame
    %     are Static, Hidden methods (randomVector, ...); rd is CrossRepCommon.relativeDeviation.
    %   - The private methods _run, _print_results, _pair, _draw_inputs and the per-benchmark
    %     error functions are Hidden methods; _run and _print_results are runInternal and
    %     printResultsInternal (run is a MATLAB function, printResults a base-class method).
    %   - _pair returns [a, ea] or [a, ea, b, eb] (multiple outputs). Lists of blades are cell
    %     arrays; enumerateIndexed is a struct array (I, J, Value); determinant() and pfaffian()
    %     return [sign, logAbs], compared as one row.
    %
    %   Python behaviour kept as is
    %   - The inputs are drawn outside the per-representation guard: an error there stops the run.
    %   - A representation with no successful trial prints a line but records no result.

    properties (Constant)
        REPRESENTATION_NAMES = {'Canonical', 'Sylvester', 'Witt'}
    end

    properties (SetAccess = protected)
        EuclideanSpace          % nuga.EuclideanQuadraticSpace.euclidean(n), the reference
        CanonicalSpace          % nuga.CanonicalQuadraticSpace.euclidean(n)
        SylvesterSpace          % nuga.SylvesterQuadraticSpace.euclidean(n)
        WittSpace               % nuga.WittQuadraticSpace.euclidean(n)
        NamedOthers             % 1 x 3 struct array (Name, Space): Canonical, Sylvester, Witt
    end

    % ================================================================ construction
    methods
        function obj = QuadraticBivectorsEuclideanAccuracyEvaluator(dimensions, trials, seed)
            %QUADRATICBIVECTORSEUCLIDEANACCURACYEVALUATOR QuadraticBivectorsEuclideanAccuracyEvaluator(dimensions >= 2, trials = 1000 > 0, seed = 42).
            if nargin < 2 || isempty(trials), trials = 1000; end
            if nargin < 3 || isempty(seed), seed = 42; end
            if dimensions < 2
                error('nuga:ValueError', 'Bivectors require at least two dimensions.');
            end
            if trials <= 0
                error('nuga:ValueError', 'The number of trials must be positive.');
            end
            obj@nuga.validations.CrossRepresentationEvaluatorBase('', dimensions, trials, seed);
            obj.EuclideanSpace = nuga.EuclideanQuadraticSpace.euclidean(dimensions);
            obj.CanonicalSpace = nuga.CanonicalQuadraticSpace.euclidean(dimensions);
            obj.SylvesterSpace = nuga.SylvesterQuadraticSpace.euclidean(dimensions);
            obj.WittSpace = nuga.WittQuadraticSpace.euclidean(dimensions);
            obj.NamedOthers = struct('Name', {'Canonical', 'Sylvester', 'Witt'}, ...
                'Space', {obj.CanonicalSpace, obj.SylvesterSpace, obj.WittSpace});
        end
    end

    methods (Static)
        function evaluators = runFullBenchmarks(trials, seed, minDimensions, maxDimensions, dimensionsList)
            %RUNFULLBENCHMARKS Run the full benchmark for each dimension; returns a cell of evaluators.
            %   runFullBenchmarks(trials = 1000, seed = 42, minDimensions = 2, maxDimensions = 13,
            %   dimensionsList = []): dimensionsList, when not empty, replaces the range.
            if nargin < 1 || isempty(trials), trials = 1000; end
            if nargin < 2 || isempty(seed), seed = 42; end
            if nargin < 3 || isempty(minDimensions), minDimensions = 2; end
            if nargin < 4 || isempty(maxDimensions), maxDimensions = 13; end
            if nargin < 5 || isempty(dimensionsList)
                dims = minDimensions:maxDimensions;
            else
                dims = reshape(double(dimensionsList), 1, []);
            end
            evaluators = {};
            for n = dims
                e = nuga.validations.QuadraticBivectorsEuclideanAccuracyEvaluator(n, trials, seed);
                e.runFullBenchmark();
                evaluators{end + 1} = e; %#ok<AGROW>
            end
        end

        function [bad, evaluators] = runCrossBivectorsEuclidean(minDimensions, maxDimensions, trials, seed)
            %RUNCROSSBIVECTORSEUCLIDEAN The "cross-bivectors-euclidean" command-line suite (validations/__main__.py, _oracle).
            %   runCrossBivectorsEuclidean(minDimensions = 2, maxDimensions = 8, trials = 1000, seed = 42):
            %   runs runFullBenchmarks over [minDimensions, maxDimensions], returns the number of
            %   failing result lines and prints "cross-bivectors-euclidean: <bad> unexpected failures".
            if nargin < 1 || isempty(minDimensions), minDimensions = 2; end
            if nargin < 2 || isempty(maxDimensions), maxDimensions = 8; end
            if nargin < 3 || isempty(trials), trials = 1000; end
            if nargin < 4 || isempty(seed), seed = 42; end
            evaluators = nuga.validations.QuadraticBivectorsEuclideanAccuracyEvaluator.runFullBenchmarks( ...
                trials, seed, minDimensions, maxDimensions);
            bad = 0;
            for k = 1:numel(evaluators)
                bad = bad + numel(evaluators{k}.failures());
            end
            fprintf('cross-bivectors-euclidean: %d unexpected failures\n', bad);
        end
    end

    methods
        function runFullBenchmark(obj)
            %RUNFULLBENCHMARK Run the eight benchmarks (results in Results; Python returns None).
            obj.Out(sprintf(['--- Accuracy Benchmark: Euclidean Metric Cross-Representation, Bivectors (dim=%d) ' ...
                'over %d trials ---'], obj.Dimensions, obj.Trials));
            obj.Out('    EuclideanBivector vs CanonicalBivector / SylvesterBivector / WittBivector');
            obj.Out('');
            obj.runInternal('Construction, Factories & Exports vs Euclidean (relative deviations + mismatches)', ...
                @(space, inputs) obj.constructionErrors(space, inputs));
            obj.runInternal('Norms, Inner Products & Distances vs Euclidean (relative deviations)', ...
                @(space, inputs) obj.normErrors(space, inputs));
            obj.runInternal('Operators & In-Place Mutators vs Euclidean (relative deviations)', ...
                @(space, inputs) obj.algebraErrors(space, inputs));
            obj.runInternal('Commutator, Adjoint, BCH & Slerp vs Euclidean (relative deviations)', ...
                @(space, inputs) obj.commutatorErrors(space, inputs));
            obj.runInternal('Exponentials & Rotors vs Euclidean (relative deviations)', ...
                @(space, inputs) obj.exponentialErrors(space, inputs));
            obj.runInternal('Mappings & Reflections vs Euclidean (relative deviations)', ...
                @(space, inputs) obj.mappingErrors(space, inputs));
            obj.runInternal('Contractions, Projections & Support vs Euclidean (relative deviations)', ...
                @(space, inputs) obj.contractionErrors(space, inputs));
            obj.runInternal('Simple Blades & Decompositions vs Euclidean (mismatches + deviations)', ...
                @(space, inputs) obj.decompositionErrors(space, inputs));
        end
    end

    % ============================================================ driver and reporting
    methods (Hidden)
        function runInternal(obj, testName, errors)
            %RUNINTERNAL Draw the inputs of each trial and record errors(space, inputs) per representation (Python _run).
            statistics = nuga.validations.CrossEuclideanRepresentationStatistics();
            others = obj.NamedOthers;
            for trial = 1:obj.Trials
                inputs = obj.drawInputs();
                for k = 1:numel(others)
                    space = others(k).Space;
                    statistics.record(others(k).Name, @() errors(space, inputs));
                end
            end
            obj.printResultsInternal(testName, statistics);
        end

        function printResultsInternal(obj, testName, statistics)
            %PRINTRESULTSINTERNAL One line per representation, with its failures; records the results (Python _print_results).
            f = @nuga.validations.CrossRepCommon.formatE;
            obj.Out(sprintf('\nDimension: %d, [%s]', obj.Dimensions, testName));
            names = nuga.validations.QuadraticBivectorsEuclideanAccuracyEvaluator.REPRESENTATION_NAMES;
            for k = 1:numel(names)
                name = names{k};
                successes = statistics.Successes.(name);
                failures = statistics.Failures.(name);
                if failures > 0
                    obj.recordSingle(testName, sprintf('%s failures', name), failures);
                end
                if successes == 0
                    obj.Out(sprintf('  %-9s | no successful trials, %d failed: %s', name, failures, ...
                        statistics.FirstFailure.(name)));
                    continue;
                end
                stats = statistics.Errors.(name);
                maxError = stats.getMax();
                if failures > 0
                    note = sprintf('  [%d failed, first: %s]', failures, statistics.FirstFailure.(name));
                else
                    note = '';
                end
                obj.Out(sprintf('  %-9s | min %s | median %s | max %s | outlier-ratio %s%s%s', name, ...
                    f(stats.getMin(), 12, 5), f(stats.getMedian(), 12, 5), f(maxError, 12, 5), ...
                    f(stats.getModifiedZScoreOutlierRatio(), 9, 5), obj.flag(maxError), note));
                obj.Results{end + 1} = nuga.validations.BenchmarkResult(obj.Dimensions, ...
                    sprintf('%s [%s]', testName, name), stats, obj.DisplayTolerance, obj.SpaceName);
            end
            obj.Out('');
        end

        function [a, ea, b, eb] = pair(obj, space, ca, cb)
            %PAIR Bivectors of the coefficient matrices in space and in the Euclidean space: [a, ea] or [a, ea, b, eb].
            e = obj.EuclideanSpace;
            a = space.bivectorFromCoefficientsMatrix(ca);
            ea = e.bivectorFromCoefficientsMatrix(ca);
            if nargin < 4 || isempty(cb)
                return;
            end
            b = space.bivectorFromCoefficientsMatrix(cb);
            eb = e.bivectorFromCoefficientsMatrix(cb);
        end

        % ------------------------------------------------------ 1. construction

        function err = constructionErrors(obj, space, inputs)
            %CONSTRUCTIONERRORS Factories, generator and 2-form matrices, enumeration, grade, determinant, Pfaffian.
            rd = @nuga.validations.CrossRepCommon.relativeDeviation;
            e = obj.EuclideanSpace;
            [bivector, expected] = obj.pair(space, inputs.CoefficientsA);
            subspace = space.subspace(inputs.Frame, inputs.Scale);
            expectedSubspace = e.subspace(inputs.Frame, inputs.Scale);
            err = 0.0;
            err = err + rd(bivector.CoefficientsMatrix, expected.CoefficientsMatrix);
            err = err + rd(space.zeroBivector().CoefficientsMatrix, e.zeroBivector().CoefficientsMatrix);
            err = err + rd(space.bivectorFromOuterProduct(inputs.VectorA, inputs.VectorB).CoefficientsMatrix, ...
                e.bivectorFromOuterProduct(inputs.VectorA, inputs.VectorB).CoefficientsMatrix);
            err = err + rd(space.bivectorFromSubspace(subspace).CoefficientsMatrix, ...
                e.bivectorFromSubspace(expectedSubspace).CoefficientsMatrix);
            err = err + rd(space.bivectorFromRotorMatrix(inputs.Rotation).CoefficientsMatrix, ...
                e.bivectorFromRotorMatrix(inputs.Rotation).CoefficientsMatrix);

            generator = bivector.getIsometryGeneratorMatrix();
            err = err + rd(generator, expected.getIsometryGeneratorMatrix());
            err = err + rd(space.bivectorFromIsometryGeneratorMatrix(generator).CoefficientsMatrix, ...
                bivector.CoefficientsMatrix);
            err = err + rd(bivector.get2formMatrix(), expected.get2formMatrix());

            entries = bivector.enumerateIndexed();
            expectedEntries = expected.enumerateIndexed();
            err = err + nuga.validations.CrossRepCommon.mismatch(numel(entries) == numel(expectedEntries));
            for k = 1:min(numel(entries), numel(expectedEntries))     % Python zip
                err = err + nuga.validations.CrossRepCommon.mismatch(entries(k).I == expectedEntries(k).I ...
                    && entries(k).J == expectedEntries(k).J);
                err = err + abs(entries(k).Value - expectedEntries(k).Value);
            end

            err = err + nuga.validations.CrossRepCommon.mismatch(bivector.Grade == 2 && expected.Grade == 2);
            [s1, l1] = bivector.determinant();
            [s2, l2] = expected.determinant();
            err = err + nuga.validations.CrossRepCommon.mismatch(isequal([s1, l1], [s2, l2]));
            [s1, l1] = bivector.pfaffian();
            [s2, l2] = expected.pfaffian();
            err = err + nuga.validations.CrossRepCommon.mismatch(isequal([s1, l1], [s2, l2]));
            % Skipped (no Python counterpart): AsSparseSkewSymmetric (default and cut tolerance).
        end

        % ------------------------------------------------------------- 2. norms

        function err = normErrors(obj, space, inputs)
            %NORMERRORS Norms, inner product, distances and the Killing form.
            rd = @nuga.validations.CrossRepCommon.relativeDeviation;
            [a, ea, b, eb] = obj.pair(space, inputs.CoefficientsA, inputs.CoefficientsB);
            err = 0.0;
            names = {'normSquared', 'magnitude', 'quadBladeNormSquared'};
            for k = 1:numel(names)
                err = err + rd(a.(names{k})(), ea.(names{k})());
            end
            names = {'innerProduct', 'metricDistanceTo', 'getDistanceTo', 'euclideanDistanceTo', 'killingForm'};
            for k = 1:numel(names)
                err = err + rd(a.(names{k})(b), ea.(names{k})(eb));
            end
        end

        % ----------------------------------------- 3. operators and in-place mutators

        function err = algebraErrors(obj, space, inputs)
            %ALGEBRAERRORS +, -, scalar * and /, the in-place mutators and normalize.
            rd = @nuga.validations.CrossRepCommon.relativeDeviation;
            [a, ea, b, eb] = obj.pair(space, inputs.CoefficientsA, inputs.CoefficientsB);
            s = inputs.Scale;
            ca = ea.CoefficientsMatrix;
            cb = eb.CoefficientsMatrix;
            err = 0.0;
            c = @(x) x.CoefficientsMatrix;     % MATLAB cannot index (a + b).CoefficientsMatrix
            err = err + rd(c(a + b), ca + cb);
            err = err + rd(c(a - b), ca - cb);
            err = err + rd(c(a * s), ca * s);
            err = err + rd(c(s * a), s * ca);
            err = err + rd(c(a / s), ca / s);

            function r = inPlace(action, expectedAction)
                % Python in_place closure: mutate fresh copies of A in both spaces
                [dup, expectedDup] = obj.pair(space, inputs.CoefficientsA);
                action(dup);
                expectedAction(expectedDup);
                r = rd(dup.CoefficientsMatrix, expectedDup.CoefficientsMatrix);
            end

            err = err + inPlace(@(x) x.addInPlace(b), @(x) x.addInPlace(eb));
            err = err + inPlace(@(x) x.subtractInPlace(b), @(x) x.subtractInPlace(eb));
            err = err + inPlace(@(x) x.scaleInPlace(s), @(x) x.scaleInPlace(s));
            err = err + rd(a.normalize().CoefficientsMatrix, ea.normalize().CoefficientsMatrix);
            err = err + inPlace(@(x) x.normalizeInPlace(), @(x) x.normalizeInPlace());
        end

        % ----------------------------------------------- 4. commutator, BCH, slerp

        function err = commutatorErrors(obj, space, inputs)
            %COMMUTATORERRORS Commutator, adjoint action, BCH combination and slerp.
            rd = @nuga.validations.CrossRepCommon.relativeDeviation;
            [a, ea, b, eb] = obj.pair(space, inputs.CoefficientsA, inputs.CoefficientsB);
            err = 0.0;
            names = {'commutator', 'adjointAction', 'bchCombinator'};
            for k = 1:numel(names)
                err = err + rd(a.(names{k})(b).CoefficientsMatrix, ea.(names{k})(eb).CoefficientsMatrix);
            end
            err = err + rd(a.slerp(b, inputs.Parameter).CoefficientsMatrix, ea.slerp(eb, inputs.Parameter).CoefficientsMatrix);
            % Skipped (no Python counterpart): buffer Commutator, BchWorkspace overloads of BchCombinator and Slerp.
        end

        % ------------------------------------------------------- 5. exponentials

        function err = exponentialErrors(obj, space, inputs)
            %EXPONENTIALERRORS exp as a matrix, Cayley rotor and the exponential actions (Pade, Taylor, Krylov).
            rd = @nuga.validations.CrossRepCommon.relativeDeviation;
            [a, ea] = obj.pair(space, inputs.CoefficientsA);
            t = inputs.Parameter;
            v = inputs.Probe;
            err = 0.0;
            err = err + rd(a.expAsMatrix(), ea.expAsMatrix());
            err = err + rd(a.getCayleyTransformRotor(), ea.getCayleyTransformRotor());
            err = err + rd(a.applyExponential(t, v), ea.applyExponential(t, v));
            err = err + rd(a.applyExponentialViaTaylor(v), ea.applyExponentialViaTaylor(v));
            m = max(1, min(obj.Dimensions, 6));
            err = err + rd(a.applyExponentialViaKrylov(v, t, m), ea.applyExponentialViaKrylov(v, t, m));
            % Skipped (no Python counterpart): the TaylorWorkspace / KrylovWorkspace overloads.
        end

        % -------------------------------------------------- 6. mappings, reflections

        function err = mappingErrors(obj, space, inputs)
            %MAPPINGERRORS Images under matrices and similitudes, hyperplane and subspace reflections.
            rd = @nuga.validations.CrossRepCommon.relativeDeviation;
            e = obj.EuclideanSpace;
            [a, ea] = obj.pair(space, inputs.CoefficientsA);
            subspace = space.subspace(inputs.Frame, 1.0);
            expectedSubspace = e.subspace(inputs.Frame, 1.0);
            err = 0.0;
            err = err + rd(a.mapUsing(inputs.Mapping).CoefficientsMatrix, ea.mapUsing(inputs.Mapping).CoefficientsMatrix);
            err = err + rd(a.mapUsing(inputs.Rotation).CoefficientsMatrix, ea.mapUsing(inputs.Rotation).CoefficientsMatrix);
            err = err + rd(a.mapUsing(a.exp()).CoefficientsMatrix, ea.mapUsing(ea.exp()).CoefficientsMatrix);
            err = err + rd(a.reflectInHyperplane(inputs.Normal).CoefficientsMatrix, ...
                ea.reflectInHyperplane(inputs.Normal).CoefficientsMatrix);
            err = err + rd(a.reflectInSubspace(subspace).CoefficientsMatrix, ...
                ea.reflectInSubspace(expectedSubspace).CoefficientsMatrix);
            % Skipped (no Python counterpart): the buffer overload of MapUsing(similitude).
        end

        % ---------------------------------------------- 7. contractions, projections

        function err = contractionErrors(obj, space, inputs)
            %CONTRACTIONERRORS L*v, the vector contractions, projection, rejection and (even n) the support solve.
            rd = @nuga.validations.CrossRepCommon.relativeDeviation;
            [a, ea] = obj.pair(space, inputs.CoefficientsA);
            v = inputs.Probe;
            err = 0.0;
            names = {'applyMatrix', 'leftContractionWithVector', 'rightContractionWithVector', 'projectVector', ...
                'rejectionOfVector'};
            for k = 1:numel(names)
                err = err + rd(a.(names{k})(v), ea.(names{k})(v));
            end
            if mod(obj.Dimensions, 2) == 0
                err = err + rd(a.solveSupport(v), ea.solveSupport(v));
            end
            % Skipped (no Python counterpart): buffer, span and ProjectionWorkspace overloads.
        end

        % ----------------------------------------------------- 8. decompositions

        function err = decompositionErrors(obj, space, inputs)
            %DECOMPOSITIONERRORS isSimpleBlade and the four blade decompositions (count + reconstruction).
            [bivector, expected] = obj.pair(space, inputs.CoefficientsA);
            err = nuga.validations.CrossRepCommon.mismatch(bivector.isSimpleBlade() == expected.isSimpleBlade());
            % Skipped (no Python counterpart): the SimpleBladeWorkspace overload.
            names = {'decomposeToBlades', 'getInvariantSubspaces', 'getCommutingSubspaces', 'getCanonicalSubspaces'};
            for k = 1:numel(names)
                err = err + obj.bladeSetErrors(space, bivector, bivector.(names{k})(), expected.(names{k})());
            end
        end

        function err = bladeSetErrors(obj, space, bivector, blades, expectedBlades)
            %BLADESETERRORS Count mismatch plus the deviations of the reconstructed coefficient matrices.
            rd = @nuga.validations.CrossRepCommon.relativeDeviation;
            reconstruction = space.bivectorFromSubspaceSum(blades).CoefficientsMatrix;
            expectedReconstruction = obj.EuclideanSpace.bivectorFromSubspaceSum(expectedBlades).CoefficientsMatrix;
            err = nuga.validations.CrossRepCommon.mismatch(numel(blades) == numel(expectedBlades));
            err = err + rd(reconstruction, expectedReconstruction);
            err = err + rd(reconstruction, bivector.CoefficientsMatrix);
        end

        % ------------------------------------------------------------------ inputs

        function inputs = drawInputs(obj)
            %DRAWINPUTS The BivectorInputs struct of one trial (Python _draw_inputs).
            M = 'nuga.validations.QuadraticBivectorsEuclideanAccuracyEvaluator.';
            skew = str2func([M, 'randomSkew']);
            vec = str2func([M, 'randomVector']);
            n = obj.Dimensions;
            r = obj.Random;
            ca = skew(r, n, 1.0);
            cb = skew(r, n, 1.0);
            scale = 0.5 + 1.5 * r.nextDouble();
            parameter = 0.25 + 0.5 * r.nextDouble();
            va = vec(r, n);
            vb = vec(r, n);
            probe = vec(r, n);
            normal = vec(r, n);
            frame = nuga.validations.QuadraticBivectorsEuclideanAccuracyEvaluator.randomFrame(r, n, 2);
            mapping = nuga.validations.QuadraticBivectorsEuclideanAccuracyEvaluator.randomMatrix(r, n, n);
            rotation = nuga.validations.CrossRepCommon.referenceExp(0.3 * skew(r, n, 0.5));
            inputs = nuga.validations.QuadraticBivectorsEuclideanAccuracyEvaluator.bivectorInputs(ca, cb, scale, ...
                parameter, va, vb, probe, normal, frame, mapping, rotation);
        end
    end

    % ================================================================== module members
    methods (Static, Hidden)
        function inputs = bivectorInputs(coefficientsA, coefficientsB, scale, parameter, vectorA, vectorB, probe, ...
                normal, frame, mapping, rotation)
            %BIVECTORINPUTS The frozen dataclass BivectorInputs as a struct (fields in the dataclass order).
            inputs = struct('CoefficientsA', coefficientsA, 'CoefficientsB', coefficientsB, 'Scale', scale, ...
                'Parameter', parameter, 'VectorA', vectorA, 'VectorB', vectorB, 'Probe', probe, 'Normal', normal, ...
                'Frame', frame, 'Mapping', mapping, 'Rotation', rotation);
        end

        function v = randomVector(random, n)
            %RANDOMVECTOR n x 1 vector with entries 2*nextDouble() - 1.
            v = zeros(n, 1);
            for i = 1:n
                v(i) = 2.0 * random.nextDouble() - 1.0;
            end
        end

        function m = randomMatrix(random, rows, columns)
            %RANDOMMATRIX rows x columns matrix with entries 2*nextDouble() - 1, drawn column by column.
            m = zeros(rows, columns);
            for j = 1:columns
                for i = 1:rows
                    m(i, j) = 2.0 * random.nextDouble() - 1.0;
                end
            end
        end

        function c = randomSkew(random, n, frobeniusNorm)
            %RANDOMSKEW Random n x n skew matrix (upper entries drawn column by column) scaled to the Frobenius norm.
            c = zeros(n, n);
            for j = 2:n
                for i = 1:j - 1
                    x = 2.0 * random.nextDouble() - 1.0;
                    c(i, j) = x;
                    c(j, i) = -x;
                end
            end
            nrm = norm(c, 'fro');
            if nrm > 0.0
                c = c * (frobeniusNorm / nrm);
            end
        end

        function f = randomFrame(random, rows, columns)
            %RANDOMFRAME Gram-Schmidt orthonormal frame of columns random vectors (classical, one pass).
            f = zeros(rows, columns);
            for k = 1:columns
                v = nuga.validations.QuadraticBivectorsEuclideanAccuracyEvaluator.randomVector(random, rows);
                for j = 1:k - 1
                    u = f(:, j);
                    v = v - (u.' * v) * u;
                end
                f(:, k) = v / norm(v);
            end
        end
    end
end
