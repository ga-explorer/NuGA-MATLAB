classdef QuadraticSimilitudesEuclideanAccuracyEvaluator < nuga.validations.CrossRepresentationEvaluatorBase
    %QUADRATICSIMILITUDESEUCLIDEANACCURACYEVALUATOR EuclideanSimilitude (reference) vs CanonicalSimilitude / SylvesterSimilitude / WittSimilitude.
    %   Port of validations/quadratic_similitudes_euclidean.py (C#
    %   Validations/Similitudes/QuadraticSimilitudesEuclideanAccuracyEvaluator.cs). Cross-representation
    %   accuracy evaluator for the Euclidean metric on the similitude classes over the Euclidean
    %   space of each representation, plus a check of the Euclidean-only getPrimaryRotationAngle
    %   against an eigenvalue reference. Failures (exceptions or non-finite errors) are counted per
    %   representation, as in the bivector evaluator (nuga.validations.CrossEuclideanRepresentationStatistics).
    %
    %   e = nuga.validations.QuadraticSimilitudesEuclideanAccuracyEvaluator(n, trials, seed);
    %   e.runFullBenchmark();                      % results in e.Results
    %   list = nuga.validations.QuadraticSimilitudesEuclideanAccuracyEvaluator.runFullBenchmarks(trials, seed, minDims, maxDims);
    %   [bad, list] = nuga.validations.QuadraticSimilitudesEuclideanAccuracyEvaluator.runCrossSimilitudesEuclidean(minDims, maxDims, trials, seed);
    %
    %   Porting notes
    %   - Python skips the output-parameter overloads of MapVector and MapColumnVectors; so does
    %     this port. new Random(seed) for RandomSimilitude is a fresh
    %     nuga.validations.CsRandom(seed).Generator on both sides.
    %   - The frozen dataclass SimilitudeInputs is a struct (fields Normals, Normals2, Scale,
    %     Scale2, Skew, Frame, Rotation, Probe, Block, Normal, Seed) built by the Static Hidden
    %     factory similitudeInputs. REPRESENTATION_NAMES, RepresentationStatistics and the random
    %     helpers come from nuga.validations.QuadraticBivectorsEuclideanAccuracyEvaluator (as Python
    %     imports them from quadratic_bivectors_euclidean).
    %   - The module functions _flag, _subspace_error and _reference_primary_rotation_angle are
    %     Static, Hidden methods; _flag is flagInternal (the base class has a Hidden flag method).
    %   - The private methods _run, _print_line, _print_results, _pair, _draw_inputs and the
    %     per-benchmark error functions are Hidden methods (runInternal, printLineInternal,
    %     printResultsInternal, pair, drawInputs, ...).
    %   - s[i], list(s) and get_reflection_vector(i) read the columns of ReflectionVectorsMatrix
    %     (1-based); lists of hyperplanes and invariant subspaces are cell arrays.
    %
    %   Python behaviour kept as is
    %   - The inputs are drawn outside the per-representation guard: an error there stops the run.
    %   - The rotation-angle benchmark draws a full input set per trial and uses only part of it.

    properties (SetAccess = protected)
        EuclideanSpace          % nuga.EuclideanQuadraticSpace.euclidean(n), the reference
        CanonicalSpace          % nuga.CanonicalQuadraticSpace.euclidean(n)
        SylvesterSpace          % nuga.SylvesterQuadraticSpace.euclidean(n)
        WittSpace               % nuga.WittQuadraticSpace.euclidean(n)
        NamedOthers             % 1 x 3 struct array (Name, Space): Canonical, Sylvester, Witt
    end

    % ================================================================ construction
    methods
        function obj = QuadraticSimilitudesEuclideanAccuracyEvaluator(dimensions, trials, seed)
            %QUADRATICSIMILITUDESEUCLIDEANACCURACYEVALUATOR QuadraticSimilitudesEuclideanAccuracyEvaluator(dimensions >= 2, trials = 1000 > 0, seed = 42).
            if nargin < 2 || isempty(trials), trials = 1000; end
            if nargin < 3 || isempty(seed), seed = 42; end
            if dimensions < 2
                error('nuga:ValueError', 'Similitude frames require at least two dimensions.');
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
                e = nuga.validations.QuadraticSimilitudesEuclideanAccuracyEvaluator(n, trials, seed);
                e.runFullBenchmark();
                evaluators{end + 1} = e; %#ok<AGROW>
            end
        end

        function [bad, evaluators] = runCrossSimilitudesEuclidean(minDimensions, maxDimensions, trials, seed)
            %RUNCROSSSIMILITUDESEUCLIDEAN The "cross-similitudes-euclidean" command-line suite (validations/__main__.py, _oracle).
            %   runCrossSimilitudesEuclidean(minDimensions = 2, maxDimensions = 8, trials = 1000, seed = 42):
            %   runs runFullBenchmarks over [minDimensions, maxDimensions], returns the number of
            %   failing result lines and prints "cross-similitudes-euclidean: <bad> unexpected failures".
            if nargin < 1 || isempty(minDimensions), minDimensions = 2; end
            if nargin < 2 || isempty(maxDimensions), maxDimensions = 8; end
            if nargin < 3 || isempty(trials), trials = 1000; end
            if nargin < 4 || isempty(seed), seed = 42; end
            evaluators = nuga.validations.QuadraticSimilitudesEuclideanAccuracyEvaluator.runFullBenchmarks( ...
                trials, seed, minDimensions, maxDimensions);
            bad = 0;
            for k = 1:numel(evaluators)
                bad = bad + numel(evaluators{k}.failures());
            end
            fprintf('cross-similitudes-euclidean: %d unexpected failures\n', bad);
        end
    end

    methods
        function runFullBenchmark(obj)
            %RUNFULLBENCHMARK Run the seven cross-representation benchmarks and the rotation-angle benchmark.
            obj.Out(sprintf(['--- Accuracy Benchmark: Euclidean Metric Cross-Representation, Similitudes (dim=%d) ' ...
                'over %d trials ---'], obj.Dimensions, obj.Trials));
            obj.Out('    EuclideanSimilitude vs CanonicalSimilitude / SylvesterSimilitude / WittSimilitude');
            obj.Out('');
            obj.runInternal('Construction & Structural Accessors vs Euclidean (mismatches + deviations)', ...
                @(space, inputs) obj.constructionErrors(space, inputs));
            obj.runInternal('Factories vs Euclidean (relative deviations of similarity matrices)', ...
                @(space, inputs) obj.factoryErrors(space, inputs));
            obj.runInternal('Vector, Block, Subspace & Bivector Mappings vs Euclidean (deviations + span mismatches)', ...
                @(space, inputs) obj.mappingErrors(space, inputs));
            obj.runInternal('Reflections & Hyperplanes vs Euclidean (deviations + mismatches)', ...
                @(space, inputs) obj.reflectionErrors(space, inputs));
            obj.runInternal('Composition, Inverse, Conjugation & Operators vs Euclidean (relative deviations)', ...
                @(space, inputs) obj.compositionErrors(space, inputs));
            obj.runInternal('Rotation Predicates & Logarithms vs Euclidean (mismatches + deviations)', ...
                @(space, inputs) obj.logarithmErrors(space, inputs));
            obj.runInternal('Invariant Subspaces vs Euclidean (count mismatches + invariance failures)', ...
                @(space, inputs) obj.invariantSubspaceErrors(space, inputs));
            obj.runRotationAngleBenchmark();
        end

        % ------------------------------------------- 8. GetPrimaryRotationAngle

        function runRotationAngleBenchmark(obj)
            %RUNROTATIONANGLEBENCHMARK getPrimaryRotationAngle of Euclidean similitudes vs the eigenvalue reference.
            testName = 'GetPrimaryRotationAngle on Euclidean vs Eigenvalue Reference (mismatches + deviations)';
            statistics = nuga.validations.DataStatistics();
            successes = 0;
            failures = 0;
            firstFailure = '';
            for trial = 1:obj.Trials
                inputs = obj.drawInputs();
                try
                    value = obj.rotationAngleErrors(inputs);
                    if ~isfinite(value)
                        error('nuga:RuntimeError', 'Non-finite error value.');
                    end
                    statistics.add(value);
                    successes = successes + 1;
                catch ex
                    failures = failures + 1;
                    if isempty(firstFailure)
                        firstFailure = sprintf('%s: %s', nuga.validations.CrossRepCommon.exceptionTypeName(ex), ex.message);
                    end
                end
            end
            obj.Out(sprintf('\nDimension: %d, [%s]', obj.Dimensions, testName));
            obj.printLineInternal(testName, 'Euclidean', statistics, successes, failures, firstFailure);
            obj.Out('');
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

        function printLineInternal(obj, testName, name, stats, successes, failures, firstFailure)
            %PRINTLINEINTERNAL One representation line with its failures; records the result (Python _print_line).
            f = @nuga.validations.CrossRepCommon.formatE;
            if failures > 0
                obj.recordSingle(testName, sprintf('%s failures', name), failures);
            end
            if successes == 0
                obj.Out(sprintf('  %-9s | no successful trials, %d failed: %s', name, failures, firstFailure));
                return;
            end
            maxError = stats.getMax();
            if failures > 0
                note = sprintf('  [%d failed, first: %s]', failures, firstFailure);
            else
                note = '';
            end
            obj.Out(sprintf('  %-9s | min %s | median %s | max %s | outlier-ratio %s%s%s', name, ...
                f(stats.getMin(), 12, 5), f(stats.getMedian(), 12, 5), f(maxError, 12, 5), ...
                f(stats.getModifiedZScoreOutlierRatio(), 9, 5), obj.flag(maxError), note));
            obj.Results{end + 1} = nuga.validations.BenchmarkResult(obj.Dimensions, ...
                sprintf('%s [%s]', testName, name), stats, obj.DisplayTolerance, obj.SpaceName);
        end

        function printResultsInternal(obj, testName, statistics)
            %PRINTRESULTSINTERNAL Header line and one printLineInternal per representation (Python _print_results).
            obj.Out(sprintf('\nDimension: %d, [%s]', obj.Dimensions, testName));
            names = nuga.validations.QuadraticBivectorsEuclideanAccuracyEvaluator.REPRESENTATION_NAMES;
            for k = 1:numel(names)
                name = names{k};
                obj.printLineInternal(testName, name, statistics.Errors.(name), statistics.Successes.(name), ...
                    statistics.Failures.(name), statistics.FirstFailure.(name));
            end
            obj.Out('');
        end

        function [s, e] = pair(obj, space, normals, scale)
            %PAIR space.similitude(normals, scale) and the Euclidean similitude of the same normals and scale.
            s = space.similitude(normals, scale);
            e = obj.EuclideanSpace.similitude(normals, scale);
        end

        % ------------------------------------------------------ 1. construction

        function err = constructionErrors(obj, space, inputs)
            %CONSTRUCTIONERRORS Count, dimension, parity, scale, normals and the isometry / similarity matrices.
            rd = @nuga.validations.CrossRepCommon.relativeDeviation;
            F = @nuga.validations.QuadraticSimilitudesEuclideanAccuracyEvaluator.flagInternal;
            [s, e] = obj.pair(space, inputs.Normals, inputs.Scale);
            err = 0.0;
            err = err + F(s.Count == e.Count);
            err = err + F(s.SpaceDimensions == e.SpaceDimensions);
            err = err + F(s.IsProperRotation == e.IsProperRotation);
            err = err + rd(double(s.ScalingFactor), double(e.ScalingFactor));
            err = err + rd(s.getReflectionVectorsMatrix(), e.getReflectionVectorsMatrix());
            for i = 1:min(s.Count, e.Count)
                err = err + rd(s.ReflectionVectorsMatrix(:, i), e.ReflectionVectorsMatrix(:, i));     % s[i]
                err = err + rd(s.getReflectionVector(i), e.getReflectionVector(i));
            end
            normals = s.ReflectionVectorsMatrix;            % list(s): the columns
            expectedNormals = e.ReflectionVectorsMatrix;
            err = err + F(size(normals, 2) == size(expectedNormals, 2));
            for i = 1:min(size(normals, 2), size(expectedNormals, 2))
                err = err + rd(normals(:, i), expectedNormals(:, i));
            end
            err = err + rd(s.getIsometryMatrix(), e.getIsometryMatrix());
            err = err + rd(s.getSimilarityMatrix(), e.getSimilarityMatrix());
        end

        % --------------------------------------------------------- 2. factories

        function err = factoryErrors(obj, space, inputs)
            %FACTORYERRORS The similitude factories (similarity matrices).
            rd = @nuga.validations.CrossRepCommon.relativeDeviation;
            g = @nuga.validations.QuadraticSimilitudesEuclideanAccuracyEvaluator.rngFor;
            sm = @(x) x.getSimilarityMatrix();
            e = obj.EuclideanSpace;
            bivector = space.bivectorFromCoefficientsMatrix(inputs.Skew);
            expectedBivector = e.bivectorFromCoefficientsMatrix(inputs.Skew);
            subspace = space.subspace(inputs.Frame, inputs.Scale);
            expectedSubspace = e.subspace(inputs.Frame, inputs.Scale);
            k = min(3, obj.Dimensions);
            sc = inputs.Scale;
            rot = inputs.Rotation;
            err = 0.0;
            err = err + rd(sm(space.identitySimilitude(sc)), sm(e.identitySimilitude(sc)));
            err = err + rd(sm(space.similitudeFromIsometryMatrix(rot, sc)), sm(e.similitudeFromIsometryMatrix(rot, sc)));
            err = err + rd(sm(space.similitudeFromSimilarityMatrix(rot * sc)), sm(e.similitudeFromSimilarityMatrix(rot * sc)));
            err = err + rd(sm(space.similitudeFromBivectorCoefficientsMatrix(inputs.Skew)), ...
                sm(e.similitudeFromBivectorCoefficientsMatrix(inputs.Skew)));
            err = err + rd(sm(space.similitudeFromBivectorIsometryGeneratorMatrix(inputs.Skew)), ...
                sm(e.similitudeFromBivectorIsometryGeneratorMatrix(inputs.Skew)));
            err = err + rd(sm(space.similitudeFromBivector(bivector)), sm(e.similitudeFromBivector(expectedBivector)));
            err = err + rd(sm(space.similitudeFromBivector(subspace, sc)), sm(e.similitudeFromBivector(expectedSubspace, sc)));
            err = err + rd(sm(space.randomSimilitude(g(inputs.Seed), k, sc)), sm(e.randomSimilitude(g(inputs.Seed), k, sc)));
        end

        % ---------------------------------------------------------- 3. mappings

        function err = mappingErrors(obj, space, inputs)
            %MAPPINGERRORS Images of a vector, a block, a subspace and a bivector; withScalingFactor.
            rd = @nuga.validations.CrossRepCommon.relativeDeviation;
            se = @nuga.validations.QuadraticSimilitudesEuclideanAccuracyEvaluator.subspaceError;
            e = obj.EuclideanSpace;
            [s, es] = obj.pair(space, inputs.Normals, inputs.Scale);
            bivector = space.bivectorFromCoefficientsMatrix(inputs.Skew);
            expectedBivector = e.bivectorFromCoefficientsMatrix(inputs.Skew);
            subspace = space.subspace(inputs.Frame, 1.0);
            expectedSubspace = e.subspace(inputs.Frame, 1.0);
            err = 0.0;
            err = err + rd(s.mapVector(inputs.Probe), es.mapVector(inputs.Probe));
            err = err + rd(s.mapColumnVectors(inputs.Block), es.mapColumnVectors(inputs.Block));
            % Skipped (no Python counterpart): the output-parameter overloads of MapVector and MapColumnVectors.
            err = err + se(s.mapSubspace(subspace), es.mapSubspace(expectedSubspace));
            err = err + rd(s.mapBivector(bivector).CoefficientsMatrix, es.mapBivector(expectedBivector).CoefficientsMatrix);
            err = err + rd(s.withScalingFactor(inputs.Scale2).getSimilarityMatrix(), ...
                es.withScalingFactor(inputs.Scale2).getSimilarityMatrix());
        end

        % -------------------------------------------------------- 4. reflections

        function err = reflectionErrors(obj, space, inputs)
            %REFLECTIONERRORS Reflections in a hyperplane / subspace, reflection hyperplanes, normalized reflections.
            rd = @nuga.validations.CrossRepCommon.relativeDeviation;
            F = @nuga.validations.QuadraticSimilitudesEuclideanAccuracyEvaluator.flagInternal;
            se = @nuga.validations.QuadraticSimilitudesEuclideanAccuracyEvaluator.subspaceError;
            e = obj.EuclideanSpace;
            [s, es] = obj.pair(space, inputs.Normals, inputs.Scale);
            subspace = space.subspace(inputs.Frame, 1.0);
            expectedSubspace = e.subspace(inputs.Frame, 1.0);
            err = 0.0;
            err = err + rd(s.reflectInHyperplane(inputs.Normal).getSimilarityMatrix(), ...
                es.reflectInHyperplane(inputs.Normal).getSimilarityMatrix());
            err = err + rd(s.reflectInSubspace(subspace).getSimilarityMatrix(), ...
                es.reflectInSubspace(expectedSubspace).getSimilarityMatrix());
            hyperplanes = s.getReflectionHyperplanes();
            expectedHyperplanes = es.getReflectionHyperplanes();
            err = err + F(numel(hyperplanes) == numel(expectedHyperplanes));
            for k = 1:min(numel(hyperplanes), numel(expectedHyperplanes))
                err = err + se(hyperplanes{k}, expectedHyperplanes{k});
                err = err + se(s.getReflectionHyperplane(k), es.getReflectionHyperplane(k));
            end
            err = err + rd(s.normalizeReflections().getSimilarityMatrix(), es.normalizeReflections().getSimilarityMatrix());
        end

        % -------------------------------------------------------- 5. composition

        function err = compositionErrors(obj, space, inputs)
            %COMPOSITIONERRORS compose, *, /, inverse, s * inverse(s) = I and mapSimilitude.
            rd = @nuga.validations.CrossRepCommon.relativeDeviation;
            [s, es] = obj.pair(space, inputs.Normals, inputs.Scale);
            [o, eo] = obj.pair(space, inputs.Normals2, inputs.Scale2);
            err = 0.0;
            err = err + rd(s.compose(o).getSimilarityMatrix(), es.compose(eo).getSimilarityMatrix());
            sm = @(x) x.getSimilarityMatrix();     % MATLAB cannot index (s * o).getSimilarityMatrix()
            err = err + rd(sm(s * o), es.compose(eo).getSimilarityMatrix());
            err = err + rd(sm(s / o), es.compose(eo.getInverse()).getSimilarityMatrix());
            err = err + rd(s.getInverse().getSimilarityMatrix(), es.getInverse().getSimilarityMatrix());
            err = err + rd(s.compose(s.getInverse()).getSimilarityMatrix(), eye(obj.Dimensions));
            err = err + rd(s.mapSimilitude(o).getSimilarityMatrix(), es.mapSimilitude(eo).getSimilarityMatrix());
        end

        % --------------------------------------------------------- 6. logarithms

        function err = logarithmErrors(obj, space, inputs)
            %LOGARITHMERRORS Rotation predicates; logarithm matrix / bivector and the rebuilt isometry.
            rd = @nuga.validations.CrossRepCommon.relativeDeviation;
            F = @nuga.validations.QuadraticSimilitudesEuclideanAccuracyEvaluator.flagInternal;
            s = space.similitudeFromIsometryMatrix(inputs.Rotation, 1.0);
            es = obj.EuclideanSpace.similitudeFromIsometryMatrix(inputs.Rotation, 1.0);
            err = 0.0;
            names = {'isRotation', 'isScaledRotation', 'isInIdentityComponent', 'hasBivectorLogarithm'};
            for k = 1:numel(names)
                err = err + F(s.(names{k})() == es.(names{k})());
            end
            if s.hasBivectorLogarithm() && es.hasBivectorLogarithm()
                logarithm = s.getLogarithmMatrix();
                err = err + rd(logarithm, es.getLogarithmMatrix());
                err = err + rd(s.getLogarithmBivector().CoefficientsMatrix, es.getLogarithmBivector().CoefficientsMatrix);
                rebuilt = space.similitudeFromBivectorIsometryGeneratorMatrix(logarithm);
                err = err + rd(rebuilt.getIsometryMatrix(), s.getIsometryMatrix());
            end
        end

        % ------------------------------------------------- 7. invariant subspaces

        function err = invariantSubspaceErrors(obj, space, inputs)
            %INVARIANTSUBSPACEERRORS isInvariantSubspace and the invariant vector / bivector subspaces.
            F = @nuga.validations.QuadraticSimilitudesEuclideanAccuracyEvaluator.flagInternal;
            e = obj.EuclideanSpace;
            [s, es] = obj.pair(space, inputs.Normals, inputs.Scale);
            subspace = space.subspace(inputs.Frame, 1.0);
            expectedSubspace = e.subspace(inputs.Frame, 1.0);
            err = F(s.isInvariantSubspace(subspace) == es.isInvariantSubspace(expectedSubspace));
            names = {'getInvariantVectorSubspaces', 'getInvariantBivectorSubspaces'};
            for k = 1:numel(names)
                found = s.(names{k})();
                expected = es.(names{k})();
                err = err + F(numel(found) == numel(expected));
                for i = 1:numel(found)
                    err = err + F(s.isInvariantSubspace(found{i}));
                end
            end
        end

        function err = rotationAngleErrors(obj, inputs)
            %ROTATIONANGLEERRORS Odd normal counts: NaN expected; even: finite and equal to the eigenvalue reference.
            F = @nuga.validations.QuadraticSimilitudesEuclideanAccuracyEvaluator.flagInternal;
            e = obj.EuclideanSpace;
            if mod(size(inputs.Normals, 2), 2) ~= 0
                odd = e.similitude(inputs.Normals, inputs.Scale);
                err = F(isnan(odd.getPrimaryRotationAngle()));
                return;
            end
            rotation = e.similitudeFromIsometryMatrix(inputs.Rotation, 1.0);
            actual = rotation.getPrimaryRotationAngle();
            expected = nuga.validations.QuadraticSimilitudesEuclideanAccuracyEvaluator.referencePrimaryRotationAngle( ...
                rotation.getIsometryMatrix());
            err = F(isfinite(actual)) + nuga.validations.CrossRepCommon.relativeDeviation(actual, expected);
        end

        % ------------------------------------------------------------------ inputs

        function inputs = drawInputs(obj)
            %DRAWINPUTS The SimilitudeInputs struct of one trial (Python _draw_inputs).
            B = 'nuga.validations.QuadraticBivectorsEuclideanAccuracyEvaluator.';
            skew = str2func([B, 'randomSkew']);
            vec = str2func([B, 'randomVector']);
            mat = str2func([B, 'randomMatrix']);
            frm = str2func([B, 'randomFrame']);
            n = obj.Dimensions;
            r = obj.Random;
            k = 1 + r.next(4);
            k2 = 1 + r.next(4);
            normals = mat(r, n, k);
            normals2 = mat(r, n, k2);
            scale = 0.5 + 1.5 * r.nextDouble();
            scale2 = 0.5 + 1.5 * r.nextDouble();
            skewMatrix = skew(r, n, 1.0);
            frame = frm(r, n, 2);
            rotation = nuga.validations.CrossRepCommon.referenceExp(0.3 * skew(r, n, 0.5));
            probe = vec(r, n);
            block = mat(r, n, 3);
            normal = vec(r, n);
            seed = r.next();
            inputs = nuga.validations.QuadraticSimilitudesEuclideanAccuracyEvaluator.similitudeInputs(normals, normals2, ...
                scale, scale2, skewMatrix, frame, rotation, probe, block, normal, seed);
        end
    end

    % ================================================================== module members
    methods (Static, Hidden)
        function inputs = similitudeInputs(normals, normals2, scale, scale2, skew, frame, rotation, probe, block, ...
                normal, seed)
            %SIMILITUDEINPUTS The frozen dataclass SimilitudeInputs as a struct (fields in the dataclass order).
            inputs = struct('Normals', normals, 'Normals2', normals2, 'Scale', scale, 'Scale2', scale2, 'Skew', skew, ...
                'Frame', frame, 'Rotation', rotation, 'Probe', probe, 'Block', block, 'Normal', normal, 'Seed', seed);
        end

        function r = flagInternal(agrees)
            %FLAGINTERNAL 0 when agrees is true, 1 otherwise (Python module function _flag).
            if agrees
                r = 0.0;
            else
                r = 1.0;
            end
        end

        function r = subspaceError(actual, expected)
            %SUBSPACEERROR Span disagreement (isSameSpan) plus the relative weight deviation.
            r = nuga.validations.QuadraticSimilitudesEuclideanAccuracyEvaluator.flagInternal(actual.isSameSpan(expected)) ...
                + nuga.validations.CrossRepCommon.relativeDeviation(double(actual.Weight), double(expected.Weight));
        end

        function angle = referencePrimaryRotationAngle(rotation)
            %REFERENCEPRIMARYROTATIONANGLE Largest atan2(|Im lambda|, Re lambda) over the non-real eigenvalues (0 if none).
            angle = 0.0;
            lams = eig(double(rotation));
            for k = 1:numel(lams)
                lam = lams(k);
                if abs(imag(lam)) <= 1e-12
                    continue;
                end
                angle = max(angle, atan2(abs(imag(lam)), real(lam)));
            end
        end

        function g = rngFor(seed)
            %RNGFOR The random source of a library draw (oracle_common.rng: CsRandom(seed).generator).
            g = nuga.validations.CsRandom(seed).Generator;
        end
    end
end
