classdef QuadraticSimilitudesWittAccuracyEvaluator < nuga.validations.CrossRepresentationEvaluatorBase
    %QUADRATICSIMILITUDESWITTACCURACYEVALUATOR WittSimilitude (reference) vs CanonicalSimilitude / SylvesterSimilitude.
    %   Port of validations/quadratic_similitudes_witt.py (C# Validations/Similitudes/
    %   QuadraticSimilitudesWittAccuracyEvaluator.cs). nuga.WittSimilitude of
    %   nuga.WittQuadraticSpace(p, q) is the reference; nuga.CanonicalSimilitude and
    %   nuga.SylvesterSimilitude carry the same maps in other coordinates. A similitude is
    %   transported by mapping its reflection normals through the frame and keeping its scale.
    %   Data results are compared bit for bit on the same numbers, invariants directly, map
    %   results in Witt coordinates (matrices by congruence), subspace results through Plucker
    %   coordinates (reflection hyperplanes with the orientation det(H)), and eigen-analysis
    %   results by matched eigenvalues, span residuals and eigen-equation residuals against the
    %   Witt isometry.
    %
    %   e = nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator(wittSpace, spaceName, trials, seed);
    %   e.runFullBenchmark();   f = e.failures();
    %   bad = nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator.runCrossSimilitudesWitt(2, 8, 1000, 42);
    %
    %   Porting notes (kept as in NuGApy):
    %   * The C# error helpers (and EigenErrors) are the replacement versions with explicit
    %     labels and the RunRepresentation driver.
    %   * The buffer and aliased overloads of MapVector / MapColumnVectors have no counterpart:
    %     InPlaceVectorBits / InPlaceMatrixBits are skipped; wrong dimensions are checked through
    %     the functional forms.
    %   MATLAB mapping: Python similitude[i] (__getitem__, not overloaded) is getReflectionVector(i)
    %   and list(similitude) is the columns of the reflection-vectors matrix; check labels keep
    %   the Python text (0-based indices in "w.GetReflectionVector(0)" and snake_case method
    %   names); eigenspace dictionaries and eigenpair lists are struct arrays (Eigenvalue,
    %   Subspace) and (Eigenvalue, Eigenvector); Python None (no null normal) is []. Module
    %   functions are Static Hidden methods.

    properties (Constant)
        EIGEN_MATCH_TOLERANCE = 1e-6    % relative tolerance of eigenvalue matching
        MIN_NORM_RATIO = 0.1            % random normals: |<v, v>_M| >= MIN_NORM_RATIO * |v|^2
        MIN_GRAM_RATIO = 0.1            % random blades: smallest singular value of Q'MQ
    end

    properties (SetAccess = protected)
        WittSpace           % the reference nuga.WittQuadraticSpace
        CanonicalSpace      % WittSpace.toCanonicalSpace()
        SylvesterSpace      % WittSpace.toSylvesterSpace()
        CanonicalFrame      % nuga.validations.CoordinateFrame of the Hadamard matrix
        Checks              % nuga.validations.CheckRecorder
    end

    methods
        function obj = QuadraticSimilitudesWittAccuracyEvaluator(wittSpace, spaceName, trials, seed)
            %QUADRATICSIMILITUDESWITTACCURACYEVALUATOR Evaluator(wittSpace, spaceName = '', trials = 1000, seed = 42).
            %   An empty or blank spaceName becomes 'Witt(p,q)'.
            if nargin < 2 || isempty(spaceName), spaceName = ''; end
            if nargin < 3 || isempty(trials), trials = 1000; end
            if nargin < 4 || isempty(seed), seed = 42; end
            if isempty(wittSpace)
                error('nuga:ValueError', 'witt_space');
            end
            p = wittSpace.PositiveDimensions;
            q = wittSpace.NegativeDimensions;
            spaceName = char(spaceName);
            if isempty(strtrim(spaceName))
                spaceName = sprintf('Witt(%d,%d)', p, q);
            end
            obj@nuga.validations.CrossRepresentationEvaluatorBase(spaceName, wittSpace.Dimensions, trials, seed);
            obj.WittSpace = wittSpace;
            obj.CanonicalSpace = wittSpace.toCanonicalSpace();
            obj.SylvesterSpace = wittSpace.toSylvesterSpace();
            obj.CanonicalFrame = nuga.validations.CoordinateFrame(double(wittSpace.getHadamardMatrix()));
            obj.Checks = nuga.validations.CheckRecorder();
        end

        function runFullBenchmark(obj)
            %RUNFULLBENCHMARK Header lines, then the Witt layout benchmark and the seven cross-representation sections.
            w = obj.WittSpace;
            obj.Out(sprintf(['--- Accuracy Benchmark: Witt Similitude Cross-Representation [%s] ' ...
                '(dim=%d, signature (%d, %d, 0)) over %d trials ---'], obj.SpaceName, obj.Dimensions, ...
                w.PositiveDimensions, w.NegativeDimensions, obj.Trials));
            obj.Out('    WittSimilitude (reference) vs CanonicalSimilitude / SylvesterSimilitude');
            obj.Out('');
            obj.runWittLayoutBenchmark();
            obj.runDataBenchmark();
            obj.runMapBenchmark();
            obj.runGroupBenchmark();
            obj.runBladeBenchmark();
            obj.runEigenBenchmark();
            obj.runLogarithmBenchmark();
            obj.runIndexBenchmark();
        end

        % -- 0. Witt construction, storage and validation ----------------------------------------
        function runWittLayoutBenchmark(obj)
            %RUNWITTLAYOUTBENCHMARK Witt storage reads and rejected constructions (bit mismatches).
            testName = 'Witt Similitude Construction & Validation (bit mismatches)';
            statistics = nuga.validations.DataStatistics();
            ws = obj.WittSpace;
            n = obj.Dimensions;
            S = nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator.helpers();
            C = nuga.validations.CrossRepCommon;
            for trial = 0:(obj.Trials - 1)
                try
                    inputs = obj.drawInputs(mod(trial, n + 2));
                    a = inputs.A;
                    normals = a.getReflectionVectorsMatrix();
                    scale = double(a.ScalingFactor);
                    err = 0.0;
                    err = err + C.bitMismatches(a.getReflectionVectorsMatrix(), normals);
                    for i = 1:a.Count
                        err = err + C.bitMismatches(a.getReflectionVector(i), normals(:, i));
                        err = err + C.bitMismatches(a.getReflectionVector(i), normals(:, i));   % a[i]
                    end
                    err = err + double(a.ScalingFactor ~= scale);
                    err = err + double(a.Count ~= size(normals, 2));
                    err = err + double(a.SpaceDimensions ~= size(normals, 1));
                    err = err + double(a.IsProperRotation ~= (mod(size(normals, 2), 2) == 0));

                    err = err + ~S.threw(@() ws.similitude(S.withColumn(normals, 0.0), scale));
                    err = err + ~S.threw(@() ws.similitude(S.withColumn(normals, NaN), scale));
                    err = err + ~S.threw(@() ws.similitude(zeros(n + 1, size(normals, 2)), scale));
                    err = err + ~S.threw(@() ws.similitude(normals, NaN));
                    err = err + ~S.threw(@() ws.similitude(normals, Inf));
                    if ~isempty(inputs.NullNormal)
                        err = err + ~S.threw(@() ws.similitude(S.columnMatrix(inputs.NullNormal), 1.0));
                    end
                    statistics.add(err);
                catch
                    statistics.add(10.0);
                end
            end
            obj.Out(sprintf('\n[%s] Dimension: %d, [%s]', obj.SpaceName, obj.Dimensions, testName));
            obj.printReferenceLine('Witt ref', statistics, testName);
        end

        % -- 1. Data and flags -------------------------------------------------------------------
        function runDataBenchmark(obj)
            %RUNDATABENCHMARK Similitude data and flags vs Witt (deviations + mismatches).
            obj.runSection('Similitude Data & Flags vs Witt (deviations + mismatches)', ...
                @(i) obj.dataErrors(obj.CanonicalSpace, obj.CanonicalFrame, i), ...
                @(i) obj.dataErrors(obj.SylvesterSpace, nuga.validations.CrossRepCommon.IDENTITY_FRAME, i));
        end

        % -- 2. Maps -----------------------------------------------------------------------------
        function runMapBenchmark(obj)
            %RUNMAPBENCHMARK Maps, isometry and similarity matrices vs Witt (relative deviations).
            obj.runSection('Similitude Maps, Isometry & Similarity Matrices vs Witt (relative deviations)', ...
                @(i) obj.mapErrors(obj.CanonicalSpace, obj.CanonicalFrame, i), ...
                @(i) obj.mapErrors(obj.SylvesterSpace, nuga.validations.CrossRepCommon.IDENTITY_FRAME, i));
        end

        % -- 3. Group operations -----------------------------------------------------------------
        function runGroupBenchmark(obj)
            %RUNGROUPBENCHMARK Group operations vs Witt (normals + scale).
            obj.runSection('Similitude Group Operations vs Witt (normals + scale)', ...
                @(i) obj.groupErrors(obj.CanonicalSpace, obj.CanonicalFrame, i), ...
                @(i) obj.groupErrors(obj.SylvesterSpace, nuga.validations.CrossRepCommon.IDENTITY_FRAME, i));
        end

        % -- 4. Blades ---------------------------------------------------------------------------
        function runBladeBenchmark(obj)
            %RUNBLADEBENCHMARK Subspace and bivector images, hyperplanes, invariance vs Witt.
            obj.runSection('Subspace & Bivector Images, Hyperplanes, Invariance vs Witt', ...
                @(i) obj.bladeErrors(obj.CanonicalSpace, obj.CanonicalFrame, i), ...
                @(i) obj.bladeErrors(obj.SylvesterSpace, nuga.validations.CrossRepCommon.IDENTITY_FRAME, i));
        end

        % -- 5. Eigen-analysis -------------------------------------------------------------------
        function runEigenBenchmark(obj)
            %RUNEIGENBENCHMARK Eigen-analysis of the isometry part vs Witt.
            obj.runSection('Eigen-Analysis of the Isometry Part vs Witt', ...
                @(i) obj.eigenErrors(obj.CanonicalSpace, obj.CanonicalFrame, i), ...
                @(i) obj.eigenErrors(obj.SylvesterSpace, nuga.validations.CrossRepCommon.IDENTITY_FRAME, i));
        end

        % -- 6. Logarithm ------------------------------------------------------------------------
        function runLogarithmBenchmark(obj)
            %RUNLOGARITHMBENCHMARK Logarithm of the isometry part vs Witt.
            obj.runSection('Logarithm of the Isometry Part vs Witt', ...
                @(i) obj.logarithmErrors(obj.CanonicalSpace, obj.CanonicalFrame, i), ...
                @(i) obj.logarithmErrors(obj.SylvesterSpace, nuga.validations.CrossRepCommon.IDENTITY_FRAME, i));
        end

        % -- 7. Index-defined results ------------------------------------------------------------
        function runIndexBenchmark(obj)
            %RUNINDEXBENCHMARK Index-defined results vs Witt (bit mismatches, same numbers).
            obj.runSection('Index-Defined Results vs Witt (bit mismatches, same numbers)', ...
                @(i) obj.indexErrors(obj.CanonicalSpace, i), ...
                @(i) obj.indexErrors(obj.SylvesterSpace, i));
        end
    end

    % ==================================================================== factories and drivers
    methods (Static)
        function e = fromSignature(positive, negative, trials, seed)
            %FROMSIGNATURE Evaluator of WittQuadraticSpace.witt(positive, negative), named 'Witt(p,q)'.
            if nargin < 3 || isempty(trials), trials = 1000; end
            if nargin < 4 || isempty(seed), seed = 42; end
            e = nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator( ...
                nuga.WittQuadraticSpace.witt(positive, negative), sprintf('Witt(%d,%d)', positive, negative), ...
                trials, seed);
        end

        function e = fromDimensions(dimensions, trials, seed)
            %FROMDIMENSIONS Evaluator of the signature (ceil(n/2), floor(n/2)).
            if nargin < 2 || isempty(trials), trials = 1000; end
            if nargin < 3 || isempty(seed), seed = 42; end
            e = nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator.fromSignature( ...
                floor((dimensions + 1) / 2), floor(dimensions / 2), trials, seed);
        end

        function evaluators = runFullBenchmarks(trials, seed, minDimensions, maxDimensions, dimensionsList)
            %RUNFULLBENCHMARKS Run every space of getSpaces(min, max) (or of each n in dimensionsList).
            %   runFullBenchmarks(trials = 1000, seed = 42, minDimensions = 2, maxDimensions = 12,
            %   dimensionsList = []): returns the cell of evaluators, each already run.
            if nargin < 1 || isempty(trials), trials = 1000; end
            if nargin < 2 || isempty(seed), seed = 42; end
            if nargin < 3 || isempty(minDimensions), minDimensions = 2; end
            if nargin < 4 || isempty(maxDimensions), maxDimensions = 12; end
            if nargin < 5, dimensionsList = []; end
            if ~isempty(dimensionsList)
                ranges = [dimensionsList(:), dimensionsList(:)];
            else
                ranges = [minDimensions, maxDimensions];
            end
            evaluators = {};
            for r = 1:size(ranges, 1)
                configs = nuga.validations.QuadraticBivectorsWittAccuracyEvaluator.spaceConfigs( ...
                    ranges(r, 1), ranges(r, 2));
                for k = 1:numel(configs)
                    e = nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator(configs(k).Space, ...
                        configs(k).Name, trials, seed);
                    e.runFullBenchmark();
                    evaluators{end + 1} = e; %#ok<AGROW>
                end
            end
        end

        function [bad, evaluators] = runCrossSimilitudesWitt(minDimensions, maxDimensions, trials, seed)
            %RUNCROSSSIMILITUDESWITT The "cross-similitudes-witt" command-line suite (validations/__main__.py).
            %   runCrossSimilitudesWitt(minDimensions = 2, maxDimensions = 8, trials = 1000, seed = 42):
            %   runFullBenchmarks over [min, max], bad = number of failed result lines; prints
            %   "cross-similitudes-witt: <bad> unexpected failures".
            if nargin < 1 || isempty(minDimensions), minDimensions = 2; end
            if nargin < 2 || isempty(maxDimensions), maxDimensions = 8; end
            if nargin < 3 || isempty(trials), trials = 1000; end
            if nargin < 4 || isempty(seed), seed = 42; end
            evaluators = nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator.runFullBenchmarks( ...
                trials, seed, minDimensions, maxDimensions);
            bad = 0;
            for k = 1:numel(evaluators)
                bad = bad + numel(evaluators{k}.failures());
            end
            fprintf('cross-similitudes-witt: %d unexpected failures\n', bad);
        end
    end

    % ==================================================================== per-representation errors
    methods (Hidden)
        function err = dataErrors(obj, space, c, inputs)
            %DATAERRORS Section 1: space and similitude flags, tolerances, normals, predicates.
            S = nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator.helpers();
            k = obj.Checks;
            w = inputs.A;
            o = S.transportSimilitude(space, c, w);
            err = 0.0;
            names = {'dimensions', 'is_euclidean', 'is_positive_definite', 'is_negative_definite'};
            props = {'Dimensions', 'IsEuclidean', 'IsPositiveDefinite', 'IsNegativeDefinite'};
            for t = 1:numel(names)
                prop = props{t};
                err = err + k.same(sprintf('o.BaseSpace.%s == w.BaseSpace.%s', names{t}, names{t}), ...
                    @() o.BaseSpace.(prop) == w.BaseSpace.(prop));
            end
            names = {'space_dimensions', 'count', 'scaling_factor', 'is_proper_rotation'};
            props = {'SpaceDimensions', 'Count', 'ScalingFactor', 'IsProperRotation'};
            for t = 1:numel(names)
                prop = props{t};
                err = err + k.same(sprintf('o.%s == w.%s', names{t}, names{t}), @() o.(prop) == w.(prop));
            end
            names = {'zero', 'geometric', 'equivalence', 'rank'};
            props = {'Zero', 'Geometric', 'Equivalence', 'Rank'};
            for t = 1:numel(names)
                prop = props{t};
                err = err + k.same(sprintf('o.Tolerances.%s == w.Tolerances.%s', names{t}, names{t}), ...
                    @() o.Tolerances.(prop) == w.Tolerances.(prop));
            end

            err = err + k.matrix('w.GetReflectionVectorsMatrix()', @() w.getReflectionVectorsMatrix(), ...
                @() o.getReflectionVectorsMatrix(), c, false);
            err = err + k.matrix('EnumeratedColumns(w)', @() S.enumeratedColumns(w), @() S.enumeratedColumns(o), ...
                c, false);
            for i = 1:w.Count
                err = err + k.vector(sprintf('w.GetReflectionVector(%d)', i - 1), @() w.getReflectionVector(i), ...
                    @() o.getReflectionVector(i), c);
                err = err + k.vector(sprintf('w[%d]', i - 1), @() w.getReflectionVector(i), ...
                    @() o.getReflectionVector(i), c);
            end

            names = {'is_in_identity_component', 'is_scaled_rotation', 'is_rotation', 'has_bivector_logarithm'};
            fns = {'isInIdentityComponent', 'isScaledRotation', 'isRotation', 'hasBivectorLogarithm'};
            for t = 1:numel(names)
                fn = fns{t};
                err = err + k.decision(sprintf('w.%s()', names{t}), @() w.(fn)(), @() o.(fn)());
            end
        end

        function err = mapErrors(obj, space, c, inputs)
            %MAPERRORS Section 2: mapped vectors and columns, isometry and similarity matrices, wrong sizes.
            S = nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator.helpers();
            k = obj.Checks;
            w = inputs.A;
            o = S.transportSimilitude(space, c, w);
            v = inputs.Ambient;
            ov = c.fromWitt(inputs.Ambient);
            x = inputs.Columns;
            ox = c.columnsFromWitt(inputs.Columns);
            n = w.SpaceDimensions;
            err = 0.0;
            err = err + k.vector('w.MapVector(v)', @() w.mapVector(v), @() o.mapVector(ov), c);
            err = err + k.matrix('w.MapColumnVectors(x)', @() w.mapColumnVectors(x), @() o.mapColumnVectors(ox), ...
                c, false);
            % Skipped (no Python counterpart): InPlaceVectorBits / InPlaceMatrixBits (buffer and aliased overloads).
            err = err + k.matrix('w.GetIsometryMatrix', @() w.getIsometryMatrix(), @() o.getIsometryMatrix(), c, true);
            err = err + k.matrix('w.GetSimilarityMatrix', @() w.getSimilarityMatrix(), ...
                @() o.getSimilarityMatrix(), c, true);

            err = err + k.guard('SimilaritySelfBits(w)', @() S.similaritySelfBits(w));
            err = err + k.guard('SimilaritySelfBits(o)', @() S.similaritySelfBits(o));

            wrongVector = zeros(n + 1, 1);
            wrongMatrix = zeros(n + 1, 2);
            err = err + k.throwAgreement('w.MapVector(wrongVector)', @() w.mapVector(wrongVector), ...
                @() o.mapVector(wrongVector));
            err = err + k.throwAgreement('w.MapColumnVectors(wrongMatrix)', @() w.mapColumnVectors(wrongMatrix), ...
                @() o.mapColumnVectors(wrongMatrix));
        end

        function err = groupErrors(obj, space, c, inputs)
            %GROUPERRORS Section 3: composition, inverse, rescaling, reflections, conjugation, zero-scale rejection.
            S = nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator.helpers();
            k = obj.Checks;
            ws = obj.WittSpace;
            w = inputs.A;
            o = S.transportSimilitude(space, c, inputs.A);
            b = inputs.B;
            ob = S.transportSimilitude(space, c, inputs.B);
            zero = inputs.ZeroScale;
            ozero = S.transportSimilitude(space, c, inputs.ZeroScale);
            sub = inputs.Subspace;
            osub = S.transportSubspace(space, c, inputs.Subspace);
            m = inputs.Normal;
            om = c.fromWitt(inputs.Normal);
            s = inputs.Scale;
            n = w.SpaceDimensions;
            err = 0.0;

            err = err + obj.similitude('w.Compose(b)', @() w.compose(b), @() o.compose(ob), c);
            err = err + obj.similitude('x * y', @() w * b, @() o * ob, c);
            err = err + obj.similitude('x / y', @() w / b, @() o / ob, c);
            err = err + obj.similitude('w.GetInverse', @() w.getInverse(), @() o.getInverse(), c);
            err = err + obj.similitude('w.WithScalingFactor(s)', @() w.withScalingFactor(s), ...
                @() o.withScalingFactor(s), c);
            err = err + obj.similitude('w.NormalizeReflections', @() w.normalizeReflections(), ...
                @() o.normalizeReflections(), c);

            err = err + obj.identityMap('w.Compose(w.GetInverse()).GetIsometryMatrix()', ...
                @() w.compose(w.getInverse()).getIsometryMatrix());
            err = err + obj.identityMap('o.Compose(o.GetInverse()).GetIsometryMatrix()', ...
                @() o.compose(o.getInverse()).getIsometryMatrix());

            err = err + obj.similitude('w.ReflectInHyperplane(m)', @() w.reflectInHyperplane(m), ...
                @() o.reflectInHyperplane(om), c);
            err = err + obj.similitude('w.ReflectInSubspace(sub)', @() w.reflectInSubspace(sub), ...
                @() o.reflectInSubspace(osub), c);
            err = err + obj.similitude('w.MapSimilitude(b)', @() w.mapSimilitude(b), @() o.mapSimilitude(ob), c);

            whole = ws.subspace(eye(n), 1.0, true);
            owhole = space.subspace(eye(n), 1.0, true);
            err = err + obj.similitude('w.ReflectInSubspace(Scalar(1))', @() w.reflectInSubspace(ws.scalar(1.0)), ...
                @() o.reflectInSubspace(space.scalar(1.0)), c);
            err = err + obj.similitude('w.ReflectInSubspace(whole)', @() w.reflectInSubspace(whole), ...
                @() o.reflectInSubspace(owhole), c);

            err = err + k.throwAgreement('zero.GetInverse()', @() zero.getInverse(), @() ozero.getInverse());
            err = err + k.throwAgreement('x / zero', @() w / zero, @() o / ozero);
            err = err + k.throwAgreement('zero.MapSimilitude(b)', @() zero.mapSimilitude(b), ...
                @() ozero.mapSimilitude(ob));
            if ~isempty(inputs.NullNormal)
                nn = inputs.NullNormal;
                err = err + k.throwAgreement('w.ReflectInHyperplane(nullNormal)', @() w.reflectInHyperplane(nn), ...
                    @() o.reflectInHyperplane(c.fromWitt(nn)));
            end
        end

        function err = bladeErrors(obj, space, c, inputs)
            %BLADEERRORS Section 4: mapped subspaces and bivectors, reflection hyperplanes, invariance decisions.
            S = nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator.helpers();
            k = obj.Checks;
            ws = obj.WittSpace;
            w = inputs.A;
            o = S.transportSimilitude(space, c, inputs.A);
            zero = inputs.ZeroScale;
            ozero = S.transportSimilitude(space, c, inputs.ZeroScale);
            sub = inputs.Subspace;
            osub = S.transportSubspace(space, c, inputs.Subspace);
            inv = inputs.InvariantSubspace;
            oinv = S.transportSubspace(space, c, inputs.InvariantSubspace);
            bw = inputs.Bivector;
            bo = space.bivectorFromCoefficientsMatrix(c.operatorFromWitt(bw.CoefficientsMatrix));
            n = w.SpaceDimensions;
            d = c.Orientation;
            err = 0.0;

            err = err + k.subspace('w.MapSubspace(sub)', @() w.mapSubspace(sub), @() o.mapSubspace(osub), c);
            err = err + k.subspace('zero.MapSubspace(sub)', @() zero.mapSubspace(sub), @() ozero.mapSubspace(osub), c);
            err = err + k.matrix('w.MapBivector(bw).CoefficientsMatrix', @() w.mapBivector(bw).CoefficientsMatrix, ...
                @() o.mapBivector(bo).CoefficientsMatrix, c, true);

            if w.Count > 0
                i = min(inputs.Index, w.Count - 1) + 1;     % Python index, made 1-based
                err = err + k.subspace('w.GetReflectionHyperplane(i)', @() w.getReflectionHyperplane(i), ...
                    @() o.getReflectionHyperplane(i), c, d);
                err = err + k.pair('w.GetReflectionHyperplanes()', @() w.getReflectionHyperplanes(), ...
                    @() o.getReflectionHyperplanes(), @(e, a) S.hyperplaneListMismatch(e, a, c, d));
            end

            whole = ws.subspace(eye(n), 1.0, true);
            owhole = space.subspace(eye(n), 1.0, true);
            err = err + k.decision('w.IsInvariantSubspace(sub)', @() w.isInvariantSubspace(sub), ...
                @() o.isInvariantSubspace(osub));
            err = err + k.decision('w.IsInvariantSubspace(inv)', @() w.isInvariantSubspace(inv), ...
                @() o.isInvariantSubspace(oinv));
            err = err + k.decision('w.IsInvariantSubspace(whole)', @() w.isInvariantSubspace(whole), ...
                @() o.isInvariantSubspace(owhole));
            err = err + k.decision('w.IsInvariantSubspace(Scalar(1))', @() w.isInvariantSubspace(ws.scalar(1.0)), ...
                @() o.isInvariantSubspace(space.scalar(1.0)));
        end

        function err = eigenErrors(obj, space, c, inputs)
            %EIGENERRORS Section 5: eigenspaces, invariant subspaces, self-invariance, eigenpairs.
            S = nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator.helpers();
            k = obj.Checks;
            w = inputs.A;
            o = S.transportSimilitude(space, c, w);
            isometry = w.getIsometryMatrix();
            err = 0.0;
            err = err + k.pair('w.GetStandardEigenspaces', @() w.getStandardEigenspaces(), ...
                @() o.getStandardEigenspaces(), @(e, a) S.eigenspaceErrors(e, a, c));
            err = err + k.pair('w.GetGeneralizedEigenspaces', @() w.getGeneralizedEigenspaces(), ...
                @() o.getGeneralizedEigenspaces(), @(e, a) S.eigenspaceErrors(e, a, c));
            err = err + k.pair('w.GetInvariantVectorSubspaces', @() w.getInvariantVectorSubspaces(), ...
                @() o.getInvariantVectorSubspaces(), @(e, a) S.invariantListErrors(e, a, isometry, c));
            err = err + k.pair('w.GetInvariantBivectorSubspaces', @() w.getInvariantBivectorSubspaces(), ...
                @() o.getInvariantBivectorSubspaces(), @(e, a) S.invariantListErrors(e, a, isometry, c));
            err = err + obj.invarianceSelfCheck('o.GetInvariantVectorSubspaces', ...
                @() o.getInvariantVectorSubspaces(), o);
            err = err + obj.invarianceSelfCheck('o.GetInvariantBivectorSubspaces', ...
                @() o.getInvariantBivectorSubspaces(), o);
            zeroTolerance = double(w.Tolerances.Zero);
            identity = nuga.validations.CrossRepCommon.IDENTITY_FRAME;
            err = err + k.pair('w.GetEigenvectors', @() w.getEigenvectors(), @() o.getEigenvectors(), ...
                @(e, a) S.eigenvalueListError(e, a) + S.eigenpairResidual(isometry, e, identity, zeroTolerance) ...
                + S.eigenpairResidual(isometry, a, c, zeroTolerance));
        end

        function r = invarianceSelfCheck(obj, label, factory, similitude)
            %INVARIANCESELFCHECK Number of factory() subspaces the similitude does not leave invariant (0 when factory throws).
            check = sprintf('self-invariance of %s', label);
            try
                subspaces = factory();
            catch
                r = obj.Checks.guard(check, @() 0.0);
                return;
            end
            r = obj.Checks.guard(check, @() countNotInvariant());

            function x = countNotInvariant()
                %COUNTNOTINVARIANT Counts eigenspaces that the map does not keep.
                x = 0.0;
                for t = 1:numel(subspaces)
                    if ~similitude.isInvariantSubspace(subspaces{t})
                        x = x + 1.0;
                    end
                end
            end
        end

        function err = logarithmErrors(obj, space, c, inputs)
            %LOGARITHMERRORS Section 6: rotation predicates, logarithm availability and values, exp(log) round trips.
            S = nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator.helpers();
            k = obj.Checks;
            w = inputs.A;
            o = S.transportSimilitude(space, c, inputs.A);
            rotor = inputs.Rotor;
            orotor = S.transportSimilitude(space, c, inputs.Rotor);
            err = 0.0;
            err = err + k.decision('w.IsScaledRotation()', @() w.isScaledRotation(), @() o.isScaledRotation());
            err = err + k.decision('w.HasBivectorLogarithm()', @() w.hasBivectorLogarithm(), ...
                @() o.hasBivectorLogarithm());
            err = err + k.throwAgreement('w.GetLogarithmMatrix()', @() w.getLogarithmMatrix(), ...
                @() o.getLogarithmMatrix());
            err = err + k.throwAgreement('w.GetLogarithmBivector()', @() w.getLogarithmBivector(), ...
                @() o.getLogarithmBivector());
            err = err + k.matrix('rotor.GetLogarithmMatrix', @() rotor.getLogarithmMatrix(), ...
                @() orotor.getLogarithmMatrix(), c, true);
            err = err + k.matrix('rotor.GetLogarithmBivector().CoefficientsMatrix', ...
                @() rotor.getLogarithmBivector().CoefficientsMatrix, ...
                @() orotor.getLogarithmBivector().CoefficientsMatrix, c, true);
            err = err + obj.expBack('rotor', rotor.BaseSpace, rotor);
            err = err + obj.expBack('orotor', space, orotor);
        end

        function r = expBack(obj, label, space, similitude)
            %EXPBACK Relative deviation of exp(log(isometry)) from the isometry (0 when there is no logarithm).
            check = sprintf('exp(log) round trip of %s', label);
            try
                logarithm = similitude.getLogarithmMatrix();
            catch
                r = obj.Checks.guard(check, @() 0.0);
                return;
            end
            r = obj.Checks.guard(check, @() nuga.validations.CrossRepCommon.relativeDeviation( ...
                space.expOfIsometryGeneratorCore(logarithm), similitude.getIsometryMatrix()));
        end

        function err = indexErrors(obj, space, inputs)
            %INDEXERRORS Section 7: the same normals in both coordinate systems give the same stored numbers.
            C = nuga.validations.CrossRepCommon;
            k = obj.Checks;
            numbers = inputs.SameNumbersNormals;
            scale = double(inputs.A.ScalingFactor);
            w = obj.WittSpace.similitude(numbers, scale);
            o = space.similitude(numbers, scale);
            err = 0.0;
            err = err + C.bitMismatches(o.getReflectionVectorsMatrix(), w.getReflectionVectorsMatrix());
            if o.Count ~= w.Count
                err = err + 1.0 + max(o.Count, w.Count);
            end
            err = err + k.same('o.Count == w.Count', @() o.Count == w.Count);
            err = err + k.same('o.SpaceDimensions == w.SpaceDimensions', @() o.SpaceDimensions == w.SpaceDimensions);
            err = err + k.same('o.ScalingFactor == w.ScalingFactor', @() o.ScalingFactor == w.ScalingFactor);
            err = err + k.same('o.IsProperRotation == w.IsProperRotation', ...
                @() o.IsProperRotation == w.IsProperRotation);
        end

        % -- shared driver, inputs -------------------------------------------------------------
        function r = similitude(obj, check, ref, other, c)
            %SIMILITUDE Guarded similitudeMismatch of the two results (Python _similitude).
            r = obj.Checks.pair(check, ref, other, ...
                @(e, a) nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator.similitudeMismatch(a, e, c));
        end

        function r = identityMap(obj, check, factory)
            %IDENTITYMAP Relative deviation of factory() from the identity (1 when factory throws).
            try
                matrix = double(factory());
            catch
                r = obj.Checks.guard(check, @() 1.0);
                return;
            end
            r = obj.Checks.guard(check, @() nuga.validations.CrossRepCommon.relativeDeviation( ...
                matrix, eye(size(matrix, 1))));
        end

        function runSection(obj, title, canonical, sylvester)
            %RUNSECTION Run both representations over every trial and print the section (Python _run_section).
            names = {'Canonical', 'Sylvester'};
            statistics = nuga.validations.PerSpaceStatistics(names);
            worst = struct('Canonical', nuga.validations.CrossRepCommon.worstTable(), ...
                'Sylvester', nuga.validations.CrossRepCommon.worstTable());
            errors = {canonical, sylvester};
            for trial = 0:(obj.Trials - 1)
                try
                    inputs = obj.drawInputs(mod(trial, obj.Dimensions + 2));
                catch
                    statistics.addAll(10.0);
                    continue;
                end
                for r = 1:2
                    stats = statistics.item(names{r});
                    stats.add(obj.Checks.runRepresentation(errors{r}, inputs, worst.(names{r}), ...
                        obj.DisplayTolerance));
                end
            end
            obj.printResults(title, statistics);
            nuga.validations.CrossRepCommon.printFlaggedChecks(obj.Out, worst, obj.DisplayTolerance);
        end

        function inputs = drawInputs(obj, reflectionsCount)
            %DRAWINPUTS The trial's inputs; A has reflectionsCount reflections.
            n = obj.Dimensions;
            r = obj.Random;
            scale = obj.randomScale();
            a = obj.randomSimilitude(reflectionsCount, scale);
            count = r.next(n + 2);
            scale = obj.randomScale();
            b = obj.randomSimilitude(count, scale);
            rotorCount = 2 * r.next(floor(n / 2) + 1);
            rotor = obj.randomRotor(rotorCount, 0.5 + 1.5 * r.nextDouble());
            zeroScale = obj.WittSpace.similitude(a.getReflectionVectorsMatrix(), 0.0);
            grade = r.next(n + 1);
            subspace = obj.randomBlade(grade, obj.randomScale());
            invariant = obj.invariantSubspaceOf(a);
            bivector = obj.WittSpace.bivectorFromCoefficientsMatrix(obj.randomSkewMatrix());
            ambient = r.realVector(n);
            normal = obj.nonNullColumn();
            nullNormal = obj.nullNormalVector();
            columns = r.realMatrix(n, min(n, 3));
            sameNumbers = obj.sameNumbersNormals(r.next(n + 2));
            scale = obj.randomScale();
            index = r.next(max(1, a.Count));
            inputs = nuga.validations.CrossWittSimilitudeInputs(a, b, rotor, zeroScale, subspace, invariant, ...
                bivector, ambient, normal, nullNormal, columns, sameNumbers, scale, index);
        end

        function s = randomSimilitude(obj, count, scale)
            %RANDOMSIMILITUDE count non-null random normals (columns) and the scale.
            normals = zeros(obj.Dimensions, count);
            for i = 1:count
                normals(:, i) = obj.nonNullColumn();
            end
            s = obj.WittSpace.similitude(normals, scale);
        end

        function s = randomRotor(obj, count, scale)
            %RANDOMROTOR count normals in pairs of the same norm sign (a rotor), and the scale.
            normals = zeros(obj.Dimensions, count);
            column = 0;
            for t = 1:floor(count / 2)
                negative = obj.Random.next(2) == 1;
                column = column + 1;
                normals(:, column) = obj.nonNullColumnOfSign(negative);
                column = column + 1;
                normals(:, column) = obj.nonNullColumnOfSign(negative);
            end
            s = obj.WittSpace.similitude(normals, scale);
        end

        function x = randomScale(obj)
            %RANDOMSCALE A random sign times U[0.5, 2).
            if obj.Random.next(2) == 0
                sgn = -1.0;
            else
                sgn = 1.0;
            end
            x = sgn * (0.5 + 1.5 * obj.Random.nextDouble());
        end

        function m = randomSkewMatrix(obj)
            %RANDOMSKEWMATRIX m - m' for a random m with entries in [-1, 1).
            m = obj.Random.realMatrix(obj.Dimensions, obj.Dimensions);
            m = m - m.';
        end

        function [v, q] = nonNullColumnOfSign(obj, negative)
            %NONNULLCOLUMNOFSIGN A non-null column whose norm sign is negative (or not); any after 1000 tries.
            if obj.WittSpace.NullPairCount == 0
                [v, q] = obj.nonNullColumn();   % definite metric: every vector has the same norm sign
                return;
            end
            for t = 1:1000
                [v, q] = obj.nonNullColumn();
                if negative == (q < 0.0)
                    return;
                end
            end
            [v, q] = obj.nonNullColumn();
        end

        function x = normSq(obj, space, vector) %#ok<INUSL>
            %NORMSQ The weighted metric Gram entry of the 1-blade of vector; NaN when that fails.
            try
                g = space.subspace(nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator.columnMatrix(vector), ...
                    1.0, false).WeightedMetricGramMatrix;
                x = double(g(1, 1));
            catch
                x = NaN;
            end
        end

        function x = wittNormSq(obj, vector)
            %WITTNORMSQ normSq in the Witt space.
            x = obj.normSq(obj.WittSpace, vector);
        end

        function x = canonicalNormSq(obj, vector)
            %CANONICALNORMSQ normSq in the canonical space (same numbers).
            x = obj.normSq(obj.CanonicalSpace, vector);
        end

        function [v, q] = nonNullColumn(obj)
            %NONNULLCOLUMN A random column with |<v, v>_M| >= MIN_NORM_RATIO * |v|^2 (any after 1000 tries).
            n = obj.Dimensions;
            for t = 1:1000
                v = obj.Random.realVector(n);
                q = obj.wittNormSq(v);
                euclidean = v.' * v;
                if isfinite(q) && abs(q) >= nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator.MIN_NORM_RATIO ...
                        * euclidean
                    return;
                end
            end
            v = obj.Random.realVector(n);
            q = obj.wittNormSq(v);
        end

        function u = nullNormalVector(obj)
            %NULLNORMALVECTOR A null combination of a positive and a negative column, or [] when there is none.
            u = [];
            if obj.WittSpace.NullPairCount == 0
                return;                         % a definite metric has no null vectors
            end
            [v1, q1] = obj.nonNullColumnOfSign(false);
            [v2, q2] = obj.nonNullColumnOfSign(true);
            if q1 * q2 >= 0.0
                return;
            end
            c = 0.5 * (obj.wittNormSq(v1 + v2) - q1 - q2);
            discriminant = c * c - q1 * q2;
            if ~(discriminant > 0.0)
                return;
            end
            root = sqrt(discriminant);
            u1 = v1 + ((-c + root) / q2) * v2;
            u2 = v1 + ((-c - root) / q2) * v2;
            if abs(obj.wittNormSq(u1)) <= abs(obj.wittNormSq(u2))
                candidate = u1;
            else
                candidate = u2;
            end
            normSquared = obj.wittNormSq(candidate);
            euclidean = candidate.' * candidate;
            if isfinite(normSquared) && abs(normSquared) <= 1e-8 * euclidean
                u = candidate;
            end
        end

        function normals = sameNumbersNormals(obj, count)
            %SAMENUMBERSNORMALS count random columns that are non-null in both the Witt and the canonical metric.
            n = obj.Dimensions;
            normals = zeros(n, count);
            i = 0;
            while i < count
                column = obj.Random.realVector(n);
                euclidean = column.' * column;
                if abs(obj.wittNormSq(column)) < 1e-6 * euclidean ...
                        || abs(obj.canonicalNormSq(column)) < 1e-6 * euclidean
                    continue;
                end
                i = i + 1;
                normals(:, i) = column;
            end
        end

        function s = invariantSubspaceOf(obj, similitude)
            %INVARIANTSUBSPACEOF The first nonzero standard eigenspace of the similitude, else the whole space.
            try
                es = similitude.getStandardEigenspaces();
                for e = 1:numel(es)
                    if es(e).Subspace.SubspaceDimensions > 0
                        s = es(e).Subspace;
                        return;
                    end
                end
            catch
            end
            s = obj.WittSpace.subspace(eye(obj.Dimensions), 1.0, true);
        end

        function s = randomBlade(obj, grade, weight)
            %RANDOMBLADE A blade of the grade whose metric Gram matrix has smallest singular value >= MIN_GRAM_RATIO.
            ws = obj.WittSpace;
            if grade == 0
                s = ws.scalar(weight);
                return;
            end
            q = obj.Random.orthogonalMatrix(obj.Dimensions, grade);
            if grade == obj.Dimensions
                s = ws.subspace(q, weight, true);
                return;
            end
            for t = 1:1000
                gram = q.' * double(ws.getMetricWeightedColumnVectors(q));
                sv = svd(gram);
                if sv(end) >= nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator.MIN_GRAM_RATIO
                    break;
                end
                q = obj.Random.orthogonalMatrix(obj.Dimensions, grade);
            end
            s = ws.subspace(q, weight, true);
        end
    end

    % ==================================================================== module functions
    methods (Static, Hidden)
        function h = helpers()
            %HELPERS Struct of handles to the module functions (S.transportSimilitude(...) in the section bodies).
            persistent cache
            if isempty(cache)
                E = 'nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator.';
                names = {'transportSimilitude', 'transportSubspace', 'columnMatrix', 'withColumn', ...
                    'enumeratedColumns', 'similitudeMismatch', 'pinvResidual', 'spanResidual', ...
                    'invarianceResidual', 'stackBases', 'eigenvalueListError', 'eigenpairResidual', ...
                    'eigenspaceErrors', 'invariantListErrors', 'similaritySelfBits', 'hyperplaneListMismatch', ...
                    'threw'};
                cache = struct();
                for k = 1:numel(names)
                    cache.(names{k}) = str2func([E names{k}]);
                end
            end
            h = cache;
        end

        function s = transportSimilitude(space, c, source)
            %TRANSPORTSIMILITUDE The similitude of space with normals c.columnsFromWitt(N) and the same scale.
            s = space.similitude(c.columnsFromWitt(source.getReflectionVectorsMatrix()), double(source.ScalingFactor));
        end

        function s = transportSubspace(space, c, source)
            %TRANSPORTSUBSPACE The blade of space with basis c.columnsFromWitt(Q) and the same weight.
            if source.SubspaceDimensions == 0
                s = space.scalar(double(source.Weight));
                return;
            end
            s = space.subspace(c.columnsFromWitt(source.getBasisMatrix()), double(source.Weight), true);
        end

        function m = columnMatrix(v)
            %COLUMNMATRIX v as an n x 1 matrix.
            m = reshape(double(v), [], 1);
        end

        function result = withColumn(normals, value)
            %WITHCOLUMN A copy of normals (n x 1 zeros if it has no column) with the first column set to value.
            if size(normals, 2) == 0
                result = zeros(size(normals, 1), 1);
            else
                result = double(normals);
            end
            result(:, 1) = value;
        end

        function result = enumeratedColumns(similitude)
            %ENUMERATEDCOLUMNS The reflection normals read one by one (Python list(similitude)) as columns.
            count = similitude.Count;
            result = zeros(similitude.SpaceDimensions, count);
            for i = 1:count
                result(:, i) = similitude.getReflectionVector(i);
            end
        end

        function r = similitudeMismatch(actual, expected, c)
            %SIMILITUDEMISMATCH Relative scale difference plus the normals' deviation in Witt coordinates (2 for a count mismatch).
            if actual.Count ~= expected.Count
                r = 2.0;
                return;
            end
            r = abs(double(actual.ScalingFactor) - double(expected.ScalingFactor)) ...
                / max(1.0, abs(double(expected.ScalingFactor)));
            r = r + nuga.validations.CrossRepCommon.relativeDeviation( ...
                c.columnsToWitt(actual.getReflectionVectorsMatrix()), expected.getReflectionVectorsMatrix());
        end

        function r = pinvResidual(b, x)
            %PINVRESIDUAL norm(X - B*pinv(B)*X, 'fro') / max(norm(X, 'fro'), 5e-324).
            res = x - b * (nuga.kernels.Utils.pinv(b) * x);
            r = norm(res(:)) / max(norm(x(:)), 5e-324);
        end

        function r = spanResidual(basis, expected)
            %SPANRESIDUAL Two-sided projection residual of the spans (1 for different column counts, 0 for none).
            basis = double(basis);
            expected = double(expected);
            if size(basis, 2) ~= size(expected, 2)
                r = 1.0;
                return;
            end
            if size(expected, 2) == 0
                r = 0.0;
                return;
            end
            P = @nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator.pinvResidual;
            r = P(basis, expected) + P(expected, basis);
        end

        function r = invarianceResidual(mp, basis)
            %INVARIANCERESIDUAL Relative part of mp*basis outside span(basis) (0 for an empty basis).
            basis = double(basis);
            if size(basis, 2) == 0
                r = 0.0;
                return;
            end
            image = double(mp) * basis;
            rejection = image - basis * (nuga.kernels.Utils.pinv(basis) * image);
            r = norm(rejection(:)) / max(norm(image(:)), 5e-324);
        end

        function m = stackBases(bases)
            %STACKBASES The bases (cell array) side by side; a 0 x 0 matrix for none.
            if isempty(bases)
                m = zeros(0, 0);
                return;
            end
            m = cell2mat(cellfun(@double, reshape(bases, 1, []), 'UniformOutput', false));
        end

        function err = eigenvalueListError(expected, actual)
            %EIGENVALUELISTERROR Greedy nearest matching of eigenvalues: unmatched expected plus unused actual entries.
            %   expected, actual: struct arrays (Eigenvalue, Eigenvector).
            tol = nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator.EIGEN_MATCH_TOLERANCE;
            used = false(1, numel(actual));
            err = 0.0;
            for e = 1:numel(expected)
                lam = expected(e).Eigenvalue;
                best = Inf;
                bestIndex = 0;
                for i = 1:numel(actual)
                    if used(i)
                        continue;
                    end
                    d = abs(actual(i).Eigenvalue - lam);
                    if d < best
                        best = d;
                        bestIndex = i;
                    end
                end
                if bestIndex == 0 || best > tol * max(1.0, abs(lam))
                    err = err + 1.0;
                else
                    used(bestIndex) = true;
                end
            end
            err = err + double(nnz(~used));
        end

        function err = eigenpairResidual(isometry, pairs, c, zeroTolerance)
            %EIGENPAIRRESIDUAL Eigen-equation residuals (in Witt coordinates) of real eigenpairs and conjugate pairs.
            %   pairs: struct array (Eigenvalue, Eigenvector); a complex eigenvalue is paired with its
            %   conjugate (next entry, else the nearest one), whose vector is the imaginary part.
            tol = nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator.EIGEN_MATCH_TOLERANCE;
            a = double(isometry);
            err = 0.0;
            for i = 1:numel(pairs)
                lam = complex(pairs(i).Eigenvalue);
                vw = c.toWitt(pairs(i).Eigenvector);
                vw = vw(:);
                matchTolerance = tol * max(1.0, abs(lam));
                if abs(imag(lam)) <= zeroTolerance * max(1.0, abs(lam))
                    residual = a * vw - vw * real(lam);
                    err = err + norm(residual) / max(1.0, norm(vw));
                    continue;
                end
                if imag(lam) < 0.0
                    continue;
                end
                partner = [];
                hasPartner = false;
                if i + 1 <= numel(pairs) && abs(complex(pairs(i + 1).Eigenvalue) - conj(lam)) <= matchTolerance
                    partner = pairs(i + 1).Eigenvector;
                    hasPartner = true;
                else
                    bestGap = Inf;
                    for j = 1:numel(pairs)
                        if j == i
                            continue;
                        end
                        gap = abs(complex(pairs(j).Eigenvalue) - conj(lam));
                        if gap < bestGap
                            bestGap = gap;
                            partner = pairs(j).Eigenvector;
                            hasPartner = true;
                        end
                    end
                    if bestGap > matchTolerance
                        hasPartner = false;
                    end
                end
                if ~hasPartner
                    err = err + 1.0;
                    continue;
                end
                ww = c.toWitt(partner);
                ww = ww(:);
                re = real(lam);
                im = imag(lam);
                r1 = a * vw - (vw * re - ww * im);
                r2 = a * ww - (vw * im + ww * re);
                err = err + (norm(r1) + norm(r2)) / max(1.0, norm(vw) + norm(ww));
            end
        end

        function err = eigenspaceErrors(expected, actual, c)
            %EIGENSPACEERRORS Nearest-eigenvalue pairing of eigenspaces, span residuals in Witt coordinates, unused ones.
            %   expected, actual: struct arrays (Eigenvalue, Subspace) in insertion order.
            tol = nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator.EIGEN_MATCH_TOLERANCE;
            err = 0.0;
            used = false(1, numel(actual));
            for e = 1:numel(expected)
                lam = complex(expected(e).Eigenvalue);
                bestKey = 0;
                bestDiff = Inf;
                for j = 1:numel(actual)
                    if used(j)
                        continue;
                    end
                    d = abs(complex(actual(j).Eigenvalue) - lam);
                    if d < bestDiff
                        bestDiff = d;
                        bestKey = j;
                    end
                end
                if bestKey == 0 || bestDiff > tol * max(1.0, abs(lam))
                    err = err + 1.0;
                    continue;
                end
                used(bestKey) = true;
                err = err + nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator.spanResidual( ...
                    c.columnsToWitt(actual(bestKey).Subspace.getBasisMatrix()), expected(e).Subspace.getBasisMatrix());
            end
            err = err + double(numel(actual) - nnz(used));
        end

        function err = invariantListErrors(expected, actual, isometry, c)
            %INVARIANTLISTERRORS Span residual of the stacked bases plus each actual basis's invariance residual.
            %   expected, actual: cell arrays of subspaces (a count mismatch scores the difference).
            S = 'nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator';
            if numel(expected) ~= numel(actual)
                err = double(abs(numel(expected) - numel(actual)));
                return;
            end
            if isempty(expected)
                err = 0.0;
                return;
            end
            actualBases = cellfun(@(s) c.columnsToWitt(s.getBasisMatrix()), actual, 'UniformOutput', false);
            expectedBases = cellfun(@(s) s.getBasisMatrix(), expected, 'UniformOutput', false);
            err = feval([S '.spanResidual'], feval([S '.stackBases'], actualBases), ...
                feval([S '.stackBases'], expectedBases));
            for t = 1:numel(actualBases)
                err = err + feval([S '.invarianceResidual'], isometry, actualBases{t});
            end
        end

        function r = similaritySelfBits(similitude)
            %SIMILARITYSELFBITS Bit mismatches of the similarity / isometry matrices against mapping the identity.
            identity = eye(similitude.SpaceDimensions);
            C = nuga.validations.CrossRepCommon;
            r = C.bitMismatches(similitude.getSimilarityMatrix(), similitude.mapColumnVectors(identity)) ...
                + C.bitMismatches(similitude.getIsometryMatrix(), ...
                similitude.withScalingFactor(1.0).mapColumnVectors(identity));
        end

        function r = hyperplaneListMismatch(expected, actual, c, orientation)
            %HYPERPLANELISTMISMATCH 1 + the larger count for different counts, else the summed subspace mismatches.
            if numel(expected) ~= numel(actual)
                r = 1.0 + max(numel(expected), numel(actual));
                return;
            end
            r = 0.0;
            for t = 1:numel(actual)
                r = r + nuga.validations.CrossRepCommon.subspaceMismatch(actual{t}, expected{t}, c, orientation);
            end
        end

        function tf = threw(fn)
            %THREW True when fn throws (Python _threw).
            tf = nuga.validations.CrossRepCommon.threw(fn);
        end
    end
end
