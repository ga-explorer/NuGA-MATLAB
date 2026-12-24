classdef QuadraticBivectorsWittAccuracyEvaluator < nuga.validations.CrossRepresentationEvaluatorBase
    %QUADRATICBIVECTORSWITTACCURACYEVALUATOR WittBivector (reference) vs CanonicalBivector / SylvesterBivector.
    %   Port of validations/quadratic_bivectors_witt.py (C# Validations/Bivectors/
    %   QuadraticBivectorsWittAccuracyEvaluator.cs). nuga.WittBivector of
    %   nuga.WittQuadraticSpace(p, q) is the reference; nuga.CanonicalBivector and
    %   nuga.SylvesterBivector carry the same bivector in other coordinates. A bivector is
    %   transported by mapping its coefficient matrix through the frame congruence (H'*C*H for
    %   Canonical, C for Sylvester). Scalar invariants are compared directly; generators,
    %   2-forms, exponentials and Cayley rotors after transporting them back into Witt
    %   coordinates. The Pfaffian carries the orientation det(H). Blade families are compared by
    %   reconstructing the coefficient matrix from the returned blades.
    %
    %   e = nuga.validations.QuadraticBivectorsWittAccuracyEvaluator(wittSpace, spaceName, trials, seed);
    %   e.runFullBenchmark();   f = e.failures();
    %   evaluators = nuga.validations.QuadraticBivectorsWittAccuracyEvaluator.runFullBenchmarks(8, 42, 2, 4);
    %   bad = nuga.validations.QuadraticBivectorsWittAccuracyEvaluator.runCrossBivectorsWitt(2, 8, 1000, 42);
    %
    %   Porting notes (kept as in NuGApy):
    %   * The C# error helpers are the Guard-based replacements with explicit labels and the
    %     RunRepresentation driver, including its "(direct comparisons)" entry.
    %   * One Minkowski entry per dimension (the C# GetSpaces has a stray second one).
    %   * Rows without a Python counterpart are skipped (workspace / buffer / span overloads,
    %     null-operand rejection, "Krylov workspace too small").
    %   MATLAB mapping: check labels keep the Python text (snake_case method names in the
    %   "w.<name>(b)" labels); the random inputs are nuga.validations.CrossWittBivectorInputs;
    %   module functions are Static Hidden methods (transport, logUnitScale, ...); the spaces
    %   come from nuga.validations.QuadraticSubspacesWittAccuracyEvaluator.getSpaces.

    properties (SetAccess = protected)
        WittSpace           % the reference nuga.WittQuadraticSpace
        CanonicalSpace      % WittSpace.toCanonicalSpace()
        SylvesterSpace      % WittSpace.toSylvesterSpace()
        CanonicalFrame      % nuga.validations.CoordinateFrame of the Hadamard matrix
        Checks              % nuga.validations.CheckRecorder
        ForeignBivector     % a bivector of dimension n + 1 (dimension mismatches must be rejected)
    end

    methods
        function obj = QuadraticBivectorsWittAccuracyEvaluator(wittSpace, spaceName, trials, seed)
            %QUADRATICBIVECTORSWITTACCURACYEVALUATOR Evaluator(wittSpace, spaceName = '', trials = 1000, seed = 42).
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

            % A bivector of the wrong dimension, used to check that dimension mismatches are rejected.
            n = obj.Dimensions;
            foreignSpace = nuga.WittQuadraticSpace.euclidean(n + 1);
            foreign = zeros(n + 1, n + 1);
            for i = 1:n
                foreign(i, i + 1) = 1.0;
                foreign(i + 1, i) = -1.0;
            end
            obj.ForeignBivector = foreignSpace.bivectorFromCoefficientsMatrix(foreign);
        end

        function runFullBenchmark(obj)
            %RUNFULLBENCHMARK Header lines, then the Witt layout benchmark and the eight cross-representation sections.
            w = obj.WittSpace;
            obj.Out(sprintf(['--- Accuracy Benchmark: Witt Bivector Cross-Representation [%s] ' ...
                '(dim=%d, signature (%d, %d, 0)) over %d trials ---'], obj.SpaceName, obj.Dimensions, ...
                w.PositiveDimensions, w.NegativeDimensions, obj.Trials));
            obj.Out('    WittBivector (reference) vs CanonicalBivector / SylvesterBivector');
            obj.Out('');
            obj.runWittLayoutBenchmark();
            obj.runDataBenchmark();
            obj.runInvariantBenchmark();
            obj.runAlgebraBenchmark();
            obj.runArithmeticBenchmark();
            obj.runTransformBenchmark();
            obj.runExponentialBenchmark();
            obj.runInterpolationBenchmark();
            obj.runBladeBenchmark();
        end

        % -- 0. Witt factory, validation and skew storage ----------------------------------------
        function runWittLayoutBenchmark(obj)
            %RUNWITTLAYOUTBENCHMARK Witt factory copies, rejected inputs and skew averaging (bit mismatches).
            testName = 'Witt Bivector Factory & Validation (bit mismatches)';
            statistics = nuga.validations.DataStatistics();
            n = obj.Dimensions;
            ws = obj.WittSpace;
            C = nuga.validations.CrossRepCommon;
            T = @nuga.validations.QuadraticBivectorsWittAccuracyEvaluator.threw;
            for trial = 0:(obj.Trials - 1)
                try
                    inputs = obj.drawInputs(mod(trial, 4));
                    err = 0.0;
                    copied = ws.bivectorFromCoefficientsMatrix(inputs.A.CoefficientsMatrix);
                    err = err + C.bitMismatches(copied.CoefficientsMatrix, inputs.A.CoefficientsMatrix);

                    err = err + ~T(@() ws.bivectorFromCoefficientsMatrix([]));
                    err = err + ~T(@() ws.bivectorFromCoefficientsMatrix(zeros(n + 1, n)));
                    err = err + ~T(@() ws.bivectorFromCoefficientsMatrix(ones(n, n)));

                    raw = double(inputs.A.CoefficientsMatrix);
                    if ~isempty(raw)
                        delta = 1e-13 * max(abs(raw(:)));
                    else
                        delta = 0.0;
                    end
                    if n >= 2 && delta > 0.0
                        raw(1, 2) = raw(1, 2) + delta;
                        averaged = ws.bivectorFromCoefficientsMatrix(raw);
                        expected01 = 0.5 * (raw(1, 2) - raw(2, 1));
                        err = err + double(averaged.CoefficientsMatrix(1, 2) ~= expected01);
                        err = err + double(averaged.CoefficientsMatrix(2, 1) ~= -expected01);
                    end
                    statistics.add(err);
                catch
                    statistics.add(10.0);
                end
            end
            obj.Out(sprintf('\n[%s] Dimension: %d, [%s]', obj.SpaceName, obj.Dimensions, testName));
            obj.printReferenceLine('Witt ref', statistics, testName);
        end

        % -- 1. Metric data ----------------------------------------------------------------------
        function runDataBenchmark(obj)
            %RUNDATABENCHMARK Bivector metric data and flags vs Witt (deviations + mismatches).
            obj.runSection('Bivector Metric Data & Flags vs Witt (deviations + mismatches)', ...
                @(i) obj.dataErrors(obj.CanonicalSpace, obj.CanonicalFrame, i), ...
                @(i) obj.dataErrors(obj.SylvesterSpace, nuga.validations.CrossRepCommon.IDENTITY_FRAME, i));
        end

        % -- 2. Invariants -----------------------------------------------------------------------
        function runInvariantBenchmark(obj)
            %RUNINVARIANTBENCHMARK Bivector invariants and distances vs Witt (relative deviations).
            obj.runSection('Bivector Invariants & Distances vs Witt (relative deviations)', ...
                @(i) obj.invariantErrors(obj.CanonicalSpace, obj.CanonicalFrame, i), ...
                @(i) obj.invariantErrors(obj.SylvesterSpace, nuga.validations.CrossRepCommon.IDENTITY_FRAME, i));
        end

        % -- 3. Lie algebra ----------------------------------------------------------------------
        function runAlgebraBenchmark(obj)
            %RUNALGEBRABENCHMARK Generator, 2-form and Lie algebra vs Witt (coefficient deviations).
            obj.runSection('Bivector Generator, 2-Form & Lie Algebra vs Witt (coefficient deviations)', ...
                @(i) obj.algebraErrors(obj.CanonicalSpace, obj.CanonicalFrame, i), ...
                @(i) obj.algebraErrors(obj.SylvesterSpace, nuga.validations.CrossRepCommon.IDENTITY_FRAME, i));
        end

        % -- 4. Arithmetic -----------------------------------------------------------------------
        function runArithmeticBenchmark(obj)
            %RUNARITHMETICBENCHMARK Arithmetic, operators and in-place updates vs Witt (coefficient deviations).
            obj.runSection('Bivector Arithmetic & Operators vs Witt (coefficient deviations)', ...
                @(i) obj.arithmeticErrors(obj.CanonicalSpace, obj.CanonicalFrame, i), ...
                @(i) obj.arithmeticErrors(obj.SylvesterSpace, nuga.validations.CrossRepCommon.IDENTITY_FRAME, i));
        end

        % -- 5. Transforms -----------------------------------------------------------------------
        function runTransformBenchmark(obj)
            %RUNTRANSFORMBENCHMARK Contractions, projections, reflections and maps vs Witt.
            obj.runSection('Bivector Contractions, Projections, Reflections & Maps vs Witt', ...
                @(i) obj.transformErrors(obj.CanonicalSpace, obj.CanonicalFrame, i), ...
                @(i) obj.transformErrors(obj.SylvesterSpace, nuga.validations.CrossRepCommon.IDENTITY_FRAME, i));
        end

        % -- 6. Exponentials ---------------------------------------------------------------------
        function runExponentialBenchmark(obj)
            %RUNEXPONENTIALBENCHMARK Exponential actions and rotors vs Witt.
            obj.runSection('Bivector Exponential Actions & Rotors vs Witt', ...
                @(i) obj.exponentialErrors(obj.CanonicalSpace, obj.CanonicalFrame, i), ...
                @(i) obj.exponentialErrors(obj.SylvesterSpace, nuga.validations.CrossRepCommon.IDENTITY_FRAME, i));
        end

        % -- 7. Interpolation --------------------------------------------------------------------
        function runInterpolationBenchmark(obj)
            %RUNINTERPOLATIONBENCHMARK Slerp vs Witt (coefficient deviations).
            obj.runSection('Bivector Interpolation (Slerp) vs Witt (coefficient deviations)', ...
                @(i) obj.interpolationErrors(obj.CanonicalSpace, obj.CanonicalFrame, i), ...
                @(i) obj.interpolationErrors(obj.SylvesterSpace, nuga.validations.CrossRepCommon.IDENTITY_FRAME, i));
        end

        % -- 8. Blades ---------------------------------------------------------------------------
        function runBladeBenchmark(obj)
            %RUNBLADEBENCHMARK Blade decompositions vs Witt (blade reconstructions).
            obj.runSection('Bivector Blade Decompositions vs Witt (blade reconstructions)', ...
                @(i) obj.bladeErrors(obj.CanonicalSpace, obj.CanonicalFrame, i), ...
                @(i) obj.bladeErrors(obj.SylvesterSpace, nuga.validations.CrossRepCommon.IDENTITY_FRAME, i));
        end
    end

    % ==================================================================== factories and drivers
    methods (Static)
        function e = fromSignature(positive, negative, trials, seed)
            %FROMSIGNATURE Evaluator of WittQuadraticSpace.witt(positive, negative), named 'Witt(p,q)'.
            if nargin < 3 || isempty(trials), trials = 1000; end
            if nargin < 4 || isempty(seed), seed = 42; end
            e = nuga.validations.QuadraticBivectorsWittAccuracyEvaluator( ...
                nuga.WittQuadraticSpace.witt(positive, negative), sprintf('Witt(%d,%d)', positive, negative), ...
                trials, seed);
        end

        function e = fromDimensions(dimensions, trials, seed)
            %FROMDIMENSIONS Evaluator of the signature (ceil(n/2), floor(n/2)).
            if nargin < 2 || isempty(trials), trials = 1000; end
            if nargin < 3 || isempty(seed), seed = 42; end
            e = nuga.validations.QuadraticBivectorsWittAccuracyEvaluator.fromSignature( ...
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
                    e = nuga.validations.QuadraticBivectorsWittAccuracyEvaluator(configs(k).Space, ...
                        configs(k).Name, trials, seed);
                    e.runFullBenchmark();
                    evaluators{end + 1} = e; %#ok<AGROW>
                end
            end
        end

        function [bad, evaluators] = runCrossBivectorsWitt(minDimensions, maxDimensions, trials, seed)
            %RUNCROSSBIVECTORSWITT The "cross-bivectors-witt" command-line suite (validations/__main__.py).
            %   runCrossBivectorsWitt(minDimensions = 2, maxDimensions = 8, trials = 1000, seed = 42):
            %   runFullBenchmarks over [min, max], bad = number of failed result lines; prints
            %   "cross-bivectors-witt: <bad> unexpected failures".
            if nargin < 1 || isempty(minDimensions), minDimensions = 2; end
            if nargin < 2 || isempty(maxDimensions), maxDimensions = 8; end
            if nargin < 3 || isempty(trials), trials = 1000; end
            if nargin < 4 || isempty(seed), seed = 42; end
            evaluators = nuga.validations.QuadraticBivectorsWittAccuracyEvaluator.runFullBenchmarks( ...
                trials, seed, minDimensions, maxDimensions);
            bad = 0;
            for k = 1:numel(evaluators)
                bad = bad + numel(evaluators{k}.failures());
            end
            fprintf('cross-bivectors-witt: %d unexpected failures\n', bad);
        end
    end

    % ==================================================================== per-representation errors
    methods (Hidden)
        function err = dataErrors(obj, space, c, inputs)
            %DATAERRORS Section 1: dimensions, tolerances, storage, flags, norms, Pfaffian, determinant.
            B = nuga.validations.QuadraticBivectorsWittAccuracyEvaluator.helpers();
            C = nuga.validations.CrossRepCommon;
            k = obj.Checks;
            w = inputs.A;
            o = B.transport(space, c, w);
            err = 0.0;
            err = err + k.same('o.Dimensions == w.Dimensions', @() o.Dimensions == w.Dimensions);
            err = err + k.same('o.Grade == w.Grade', @() o.Grade == w.Grade);
            err = err + k.same('o.BaseSpace.Dimensions == w.BaseSpace.Dimensions', ...
                @() o.BaseSpace.Dimensions == w.BaseSpace.Dimensions);
            names = {'zero', 'geometric', 'equivalence', 'rank'};
            props = {'Zero', 'Geometric', 'Equivalence', 'Rank'};
            for t = 1:numel(names)
                prop = props{t};
                err = err + k.same(sprintf('o.Tolerances.%s == w.Tolerances.%s', names{t}, names{t}), ...
                    @() o.Tolerances.(prop) == w.Tolerances.(prop));
            end

            err = err + k.record('exact skew storage of CoefficientsMatrix (bit mismatches)', ...
                B.skewStorageBitMismatches(o.CoefficientsMatrix));
            if c.IsIdentity
                err = err + k.guard('CoefficientsMatrix (bit mismatches, same coordinates)', ...
                    @() C.bitMismatches(o.CoefficientsMatrix, w.CoefficientsMatrix));
            end
            err = err + k.guard('EnumerateIndexed reconstruction (bit mismatches)', ...
                @() B.enumerationBitMismatches(o));
            % Skipped (no Python counterpart): AsSparseSkewSymmetric and the SimpleBladeWorkspace overload.

            err = err + k.same('o.IsSimpleBlade() == w.IsSimpleBlade()', @() o.isSimpleBlade() == w.isSimpleBlade());
            err = err + k.scalar('w.NormSquared()', @() w.normSquared(), @() o.normSquared());
            err = err + k.scalar('w.Magnitude()', @() w.magnitude(), @() o.magnitude());
            err = err + k.scalar('w.QuadBladeNormSquared()', @() w.quadBladeNormSquared(), ...
                @() o.quadBladeNormSquared());
            err = err + k.guard('Pfaffian (scaled by (‖C‖/√n)^(n/2))', @() B.scaledInvariantError(...
                B.pfaffianPair(w), B.pfaffianPair(o), sign(c.Orientation), ...
                0.5 * w.Dimensions * B.logUnitScale(w)));
            err = err + k.guard('Determinant (scaled by (‖C‖/√n)^n)', @() B.scaledInvariantError(...
                B.determinantPair(w), B.determinantPair(o), 1, ...
                w.Dimensions * B.logUnitScale(w)));
        end

        function err = invariantErrors(obj, space, c, inputs)
            %INVARIANTERRORS Section 2: inner products, distances, Killing form, foreign-dimension rejection.
            B = nuga.validations.QuadraticBivectorsWittAccuracyEvaluator.helpers();
            k = obj.Checks;
            w = inputs.A;
            o = B.transport(space, c, inputs.A);
            b = inputs.B;
            ob = B.transport(space, c, inputs.B);
            sc = inputs.Scaled;
            osc = B.transport(space, c, inputs.Scaled);
            foreign = inputs.Foreign;
            err = 0.0;
            err = err + k.scalar('w.InnerProduct(b)', @() w.innerProduct(b), @() o.innerProduct(ob));
            err = err + k.scalar('w.InnerProduct(sc)', @() w.innerProduct(sc), @() o.innerProduct(osc));
            names = {'metric_distance_to', 'euclidean_distance_to', 'get_distance_to', 'killing_form'};
            fns = {'metricDistanceTo', 'euclideanDistanceTo', 'getDistanceTo', 'killingForm'};
            for m = 1:numel(names)
                method = fns{m};
                err = err + k.scalar(sprintf('w.%s(b)', names{m}), @() w.(method)(b), @() o.(method)(ob));
            end
            err = err + k.throwAgreement('w.EuclideanDistanceTo(foreign)', @() w.euclideanDistanceTo(foreign), ...
                @() o.euclideanDistanceTo(foreign));
        end

        function err = algebraErrors(obj, space, c, inputs)
            %ALGEBRAERRORS Section 3: generator, 2-form, commutator, adjoint action, BCH combinator.
            B = nuga.validations.QuadraticBivectorsWittAccuracyEvaluator.helpers();
            k = obj.Checks;
            w = inputs.A;
            o = B.transport(space, c, inputs.A);
            b = inputs.B;
            ob = B.transport(space, c, inputs.B);
            err = 0.0;
            err = err + k.matrix('w.GetIsometryGeneratorMatrix()', @() w.getIsometryGeneratorMatrix(), ...
                @() o.getIsometryGeneratorMatrix(), c, true);
            err = err + k.matrix('w.Get2FormMatrix()', @() w.get2formMatrix(), @() o.get2formMatrix(), c, true);
            names = {'commutator', 'adjoint_action', 'bch_combinator'};
            fns = {'commutator', 'adjointAction', 'bchCombinator'};
            for m = 1:numel(names)
                method = fns{m};
                err = err + obj.bivector(sprintf('w.%s(b)', names{m}), @() w.(method)(b), @() o.(method)(ob), c);
            end
            % Skipped (no Python counterpart): the BchWorkspace overload, the buffer form of Commutator, null operands.
        end

        function err = arithmeticErrors(obj, space, c, inputs)
            %ARITHMETICERRORS Section 4: +, -, scalar * and /, normalize, the in-place forms on fresh copies.
            B = nuga.validations.QuadraticBivectorsWittAccuracyEvaluator.helpers();
            k = obj.Checks;
            w = inputs.A;
            o = B.transport(space, c, inputs.A);
            b = inputs.B;
            ob = B.transport(space, c, inputs.B);
            s = inputs.Scalar;
            err = 0.0;
            err = err + obj.bivector('x + y', @() w + b, @() o + ob, c);
            err = err + obj.bivector('x - y', @() w - b, @() o - ob, c);
            err = err + obj.bivector('x * s', @() w * s, @() o * s, c);
            err = err + obj.bivector('s * x', @() s * w, @() s * o, c);
            err = err + obj.bivector('x / s', @() w / s, @() o / s, c);
            err = err + obj.bivector('w.Normalize()', @() w.normalize(), @() o.normalize(), c);

            % In-place arithmetic on fresh copies
            ops = { ...
                'AddInPlace(b)', @(x) x.addInPlace(b), @(x) x.addInPlace(ob); ...
                'SubtractInPlace(b)', @(x) x.subtractInPlace(b), @(x) x.subtractInPlace(ob); ...
                'ScaleInPlace(s)', @(x) x.scaleInPlace(s), @(x) x.scaleInPlace(s); ...
                'NormalizeInPlace()', @(x) x.normalizeInPlace(), @(x) x.normalizeInPlace()};
            inPlace = @nuga.validations.QuadraticBivectorsWittAccuracyEvaluator.inPlaceResult;
            copyWitt = @nuga.validations.QuadraticBivectorsWittAccuracyEvaluator.copyWitt;
            transport = @nuga.validations.QuadraticBivectorsWittAccuracyEvaluator.transport;
            for r = 1:size(ops, 1)
                aw = ops{r, 2};
                ao = ops{r, 3};
                err = err + obj.bivector(['w.' ops{r, 1}], @() inPlace(copyWitt(w), aw), ...
                    @() inPlace(transport(space, c, w), ao), c);
            end

            err = err + k.throwAgreement('CopyWitt(w).ScaleInPlace(NaN)', ...
                @() inPlace(copyWitt(w), @(x) x.scaleInPlace(NaN)), ...
                @() inPlace(transport(space, c, w), @(x) x.scaleInPlace(NaN)));
            % Skipped (no Python counterpart): null-operand rejection of AddInPlace / SubtractInPlace.
        end

        function err = transformErrors(obj, space, c, inputs)
            %TRANSFORMERRORS Section 5: contractions, projections, support solve, reflections, maps, wrong sizes.
            B = nuga.validations.QuadraticBivectorsWittAccuracyEvaluator.helpers();
            k = obj.Checks;
            w = inputs.A;
            o = B.transport(space, c, inputs.A);
            b = inputs.B;
            ob = B.transport(space, c, inputs.B);
            v = inputs.Vector;
            ov = c.fromWitt(inputs.Vector);
            nrm = inputs.Normal;
            onrm = c.fromWitt(inputs.Normal);
            y = inputs.Support;
            oy = c.fromWitt(inputs.Support);
            mp = inputs.Map;
            omp = c.operatorFromWitt(inputs.Map);
            sub = inputs.Subspace;
            osub = B.transportSubspace(space, c, inputs.Subspace);
            n = w.Dimensions;
            wRotor = w.exp();
            oRotor = o.exp();
            err = 0.0;

            names = {'apply_matrix', 'left_contraction_with_vector', 'right_contraction_with_vector', ...
                'project_vector', 'rejection_of_vector'};
            fns = {'applyMatrix', 'leftContractionWithVector', 'rightContractionWithVector', ...
                'projectVector', 'rejectionOfVector'};
            for m = 1:numel(names)
                method = fns{m};
                err = err + k.vector(sprintf('w.%s(v)', names{m}), @() w.(method)(v), @() o.(method)(ov), c);
            end
            err = err + k.vector('w.SolveSupport(y)', @() w.solveSupport(y), @() o.solveSupport(oy), c);

            err = err + obj.bivector('w.ReflectInHyperplane(nrm)', @() w.reflectInHyperplane(nrm), ...
                @() o.reflectInHyperplane(onrm), c);
            err = err + obj.bivector('w.ReflectInSubspace(sub)', @() w.reflectInSubspace(sub), ...
                @() o.reflectInSubspace(osub), c);
            err = err + obj.bivector('w.MapUsing(map)', @() w.mapUsing(mp), @() o.mapUsing(omp), c);
            err = err + obj.bivector('b.MapUsing(wRotor)', @() b.mapUsing(wRotor), @() ob.mapUsing(oRotor), c);

            wrong = zeros(n + 1, 1);
            err = err + k.throwAgreement('w.ApplyMatrix(wrongSize)', @() w.applyMatrix(wrong), ...
                @() o.applyMatrix(wrong));
            err = err + k.throwAgreement('w.ProjectVector(wrongSize)', @() w.projectVector(wrong), ...
                @() o.projectVector(wrong));
            err = err + k.throwAgreement('w.SolveSupport(wrongSize)', @() w.solveSupport(wrong), ...
                @() o.solveSupport(wrong));
            err = err + k.throwAgreement('w.ReflectInHyperplane(wrongSize)', @() w.reflectInHyperplane(wrong), ...
                @() o.reflectInHyperplane(wrong));
            % Skipped (no Python counterpart): buffer / span / workspace forms and aliased-buffer rejection.
        end

        function err = exponentialErrors(obj, space, c, inputs)
            %EXPONENTIALERRORS Section 6: exponential actions (Taylor, Krylov), exp matrices, Cayley rotor, NaN rejection.
            B = nuga.validations.QuadraticBivectorsWittAccuracyEvaluator.helpers();
            k = obj.Checks;
            w = inputs.A;
            o = B.transport(space, c, inputs.A);
            v = inputs.Vector;
            ov = c.fromWitt(inputs.Vector);
            t = inputs.Exponent;
            m = inputs.KrylovDimension;
            err = 0.0;
            err = err + k.vector('TaylorApply(w, t, v)', @() w.applyExponential(t, v), ...
                @() o.applyExponential(t, ov), c);
            err = err + k.vector('TaylorApply(w, 0, v)', @() w.applyExponential(0.0, v), ...
                @() o.applyExponential(0.0, ov), c);
            err = err + k.vector('ViaTaylor(w, v)', @() w.applyExponentialViaTaylor(v), ...
                @() o.applyExponentialViaTaylor(ov), c);
            err = err + k.vector('KrylovApply(w, t, v, m)', @() w.applyExponentialViaKrylov(v, t, m), ...
                @() o.applyExponentialViaKrylov(ov, t, m), c);

            err = err + k.matrix('w.ExpAsMatrix()', @() w.expAsMatrix(), @() o.expAsMatrix(), c, true);
            err = err + k.matrix('w.Exp().GetSimilarityMatrix()', @() w.exp().getSimilarityMatrix(), ...
                @() o.exp().getSimilarityMatrix(), c, true);
            err = err + k.matrix('w.GetCayleyTransformRotor()', @() w.getCayleyTransformRotor(), ...
                @() o.getCayleyTransformRotor(), c, true);

            err = err + k.throwAgreement('w.ApplyExponential(NaN, v)', @() w.applyExponential(NaN, v), ...
                @() o.applyExponential(NaN, ov));
            err = err + k.throwAgreement('w.ApplyExponentialViaKrylov(v, NaN, m)', ...
                @() w.applyExponentialViaKrylov(v, NaN, m), @() o.applyExponentialViaKrylov(ov, NaN, m));
            err = err + k.throwAgreement('w.ApplyExponentialViaKrylov(v, t, 0)', ...
                @() w.applyExponentialViaKrylov(v, t, 0), @() o.applyExponentialViaKrylov(ov, t, 0));
            % Skipped (no Python counterpart): aliased ApplyExponential and the too-small KrylovWorkspace row.
        end

        function err = interpolationErrors(obj, space, c, inputs)
            %INTERPOLATIONERRORS Section 7: slerp of 0.05-scaled bivectors at t, 0, 1, -0.5, 1.5 and NaN.
            B = nuga.validations.QuadraticBivectorsWittAccuracyEvaluator.helpers();
            k = obj.Checks;
            w = inputs.A * 0.05;
            b = inputs.B * 0.05;
            o = B.transport(space, c, w);
            ob = B.transport(space, c, b);
            t = inputs.Interpolation;
            err = 0.0;
            labels = {'t', '0', '1', '-0.5', '1.5'};
            values = {t, 0.0, 1.0, -0.5, 1.5};
            for r = 1:numel(labels)
                tt = values{r};
                err = err + obj.bivector(sprintf('w.Slerp(b, %s)', labels{r}), @() w.slerp(b, tt), ...
                    @() o.slerp(ob, tt), c);
            end
            err = err + k.throwAgreement('w.Slerp(b, NaN)', @() w.slerp(b, NaN), @() o.slerp(ob, NaN));
            % Skipped (no Python counterpart): the BchWorkspace overload.
        end

        function err = bladeErrors(obj, space, c, inputs)
            %BLADEERRORS Section 8: coefficient reconstruction from every blade family, blade counts.
            B = nuga.validations.QuadraticBivectorsWittAccuracyEvaluator.helpers();
            k = obj.Checks;
            w = inputs.A;
            o = B.transport(space, c, w);
            err = 0.0;
            names = {'decompose_to_blades', 'get_invariant_subspaces', 'get_commuting_subspaces', ...
                'get_canonical_subspaces'};
            fns = {'decomposeToBlades', 'getInvariantSubspaces', 'getCommutingSubspaces', ...
                'getCanonicalSubspaces'};
            for m = 1:numel(names)
                method = fns{m};
                err = err + k.guard(sprintf('o.%s()', names{m}), @() B.bladeReconstructionError(...
                    o, o.(method)(), c, w));
            end
            bladeCount = numel(o.decomposeToBlades());
            err = err + k.same('bladeCount == GetInvariantSubspaces().Count', ...
                @() bladeCount == numel(o.getInvariantSubspaces()));
            err = err + k.same('bladeCount == GetCommutingSubspaces().Count', ...
                @() bladeCount == numel(o.getCommutingSubspaces()));
        end

        % -- shared driver, inputs -------------------------------------------------------------
        function r = bivector(obj, check, ref, other, c)
            %BIVECTOR C# BivectorError: coefficient matrices compared in Witt coordinates (Python _bivector).
            r = obj.Checks.pair(check, ref, other, @(e, a) nuga.validations.CrossRepCommon.relativeDeviation( ...
                c.operatorToWitt(a.CoefficientsMatrix), e.CoefficientsMatrix));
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
                    inputs = obj.drawInputs(mod(trial, 4));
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

        function inputs = drawInputs(obj, kind)
            %DRAWINPUTS The trial's inputs; kind 0 generic, 1 simple blades, 2 zero, 3 small norm.
            n = obj.Dimensions;
            r = obj.Random;
            if kind == 1
                a = obj.simpleBlade(obj.randomScale());
                b = obj.simpleBlade(obj.randomScale());
            elseif kind == 2
                a = obj.WittSpace.bivectorFromCoefficientsMatrix(zeros(n, n));
                b = obj.randomBivector(1.0);
            elseif kind == 3
                a = obj.randomBivector(0.05);
                b = obj.randomBivector(0.05);
            else
                a = obj.randomBivector(1.0);
                b = obj.randomBivector(1.0);
            end
            scaled = a * 0.25;
            vector = r.realVector(n);
            normal = r.realVector(n);
            support = r.realVector(n);
            mp = r.realMatrix(n, n);
            subspace = obj.randomSubspace();
            scalar = obj.randomScale();
            interpolation = r.nextDouble();
            exponent = 2.0 * r.nextDouble() - 1.0;
            krylov = 1 + r.next(n);
            inputs = nuga.validations.CrossWittBivectorInputs(a, b, scaled, obj.ForeignBivector, vector, normal, ...
                support, mp, subspace, scalar, interpolation, exponent, krylov);
        end

        function b = randomBivector(obj, scale)
            %RANDOMBIVECTOR Upper-triangle entries scale * U[-1, 1), drawn column by column.
            n = obj.Dimensions;
            c = zeros(n, n);
            for j = 2:n
                for i = 1:(j - 1)
                    value = scale * (2.0 * obj.Random.nextDouble() - 1.0);
                    c(i, j) = value;
                    c(j, i) = -value;
                end
            end
            b = obj.WittSpace.bivectorFromCoefficientsMatrix(c);
        end

        function b = simpleBlade(obj, scale)
            %SIMPLEBLADE scale * (q1 q2' - q2 q1') for two random orthonormal columns.
            q = obj.Random.orthogonalMatrix(obj.Dimensions, 2);
            c = q(:, 1) * q(:, 2).' - q(:, 2) * q(:, 1).';
            b = obj.WittSpace.bivectorFromCoefficientsMatrix(scale * c);
        end

        function s = randomSubspace(obj)
            %RANDOMSUBSPACE A blade of random grade 0..n with a random signed weight.
            k = obj.Random.next(obj.Dimensions + 1);
            if k == 0
                s = obj.WittSpace.scalar(obj.randomScale());
                return;
            end
            basis = obj.Random.orthogonalMatrix(obj.Dimensions, k);
            s = obj.WittSpace.subspace(basis, obj.randomScale(), true);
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
    end

    % ==================================================================== module functions
    methods (Static, Hidden)
        function h = helpers()
            %HELPERS Struct of handles to the module functions (B.transport(...) in the section bodies).
            persistent cache
            if isempty(cache)
                E = 'nuga.validations.QuadraticBivectorsWittAccuracyEvaluator.';
                names = {'transport', 'transportSubspace', 'copyWitt', 'inPlaceResult', 'logUnitScale', ...
                    'pfaffianPair', 'determinantPair', 'scaledInvariant', 'scaledInvariantError', ...
                    'skewStorageBitMismatches', 'enumerationBitMismatches', 'bladeReconstructionError', 'threw'};
                cache = struct();
                for k = 1:numel(names)
                    cache.(names{k}) = str2func([E names{k}]);
                end
            end
            h = cache;
        end

        function b = transport(space, c, source)
            %TRANSPORT The bivector of space with coefficient matrix c.operatorFromWitt(source.CoefficientsMatrix).
            b = space.bivectorFromCoefficientsMatrix(c.operatorFromWitt(source.CoefficientsMatrix));
        end

        function s = transportSubspace(space, c, source)
            %TRANSPORTSUBSPACE The blade of space with basis c.columnsFromWitt(Q) and the same weight.
            if source.SubspaceDimensions == 0
                s = space.scalar(double(source.Weight));
                return;
            end
            s = space.subspace(c.columnsFromWitt(source.getBasisMatrix()), double(source.Weight), true);
        end

        function b = copyWitt(w)
            %COPYWITT A fresh bivector of w's space with a copy of w's coefficients.
            b = w.BaseSpace.bivectorFromCoefficientsMatrix(double(w.CoefficientsMatrix));
        end

        function x = inPlaceResult(x, op)
            %INPLACERESULT op(x) on the handle x (an in-place method), then x itself.
            op(x);
        end

        function x = logUnitScale(w)
            %LOGUNITSCALE log(norm(C, 'fro') / sqrt(n)); -Inf for the zero bivector.
            c = double(w.CoefficientsMatrix);
            nrm = norm(c(:));
            if nrm == 0.0
                x = -Inf;
            else
                x = log(nrm / sqrt(w.Dimensions));
            end
        end

        function v = pfaffianPair(b)
            %PFAFFIANPAIR [sign, logAbs] of b.pfaffian() (the Python tuple).
            [s, l] = b.pfaffian();
            v = [double(s), double(l)];
        end

        function v = determinantPair(b)
            %DETERMINANTPAIR [sign, logAbs] of b.determinant() (the Python tuple).
            [s, l] = b.determinant();
            v = [double(s), double(l)];
        end

        function x = scaledInvariant(value, logScale)
            %SCALEDINVARIANT sign * exp(logAbs - logScale) of a [sign, logAbs] pair (0 for sign 0).
            %   Raises nuga:OverflowError where Python's math.exp overflows (finite argument).
            sgn = nuga.validations.CrossRepCommon.signCode(value(1));
            if sgn == 0
                x = 0.0;
                return;
            end
            arg = double(value(2)) - logScale;
            e = exp(arg);
            if isinf(e) && isfinite(arg)
                error('nuga:OverflowError', 'math range error');
            end
            x = sgn * e;
        end

        function r = scaledInvariantError(expected, actual, orientation, logScale)
            %SCALEDINVARIANTERROR |orientation * actual - expected| of the scaled invariants (1 for non-finite ones).
            %   For the zero bivector (logScale = -Inf) both signs must be 0.
            C = nuga.validations.CrossRepCommon;
            B = nuga.validations.QuadraticBivectorsWittAccuracyEvaluator.helpers();
            if logScale == -Inf
                if C.signCode(expected(1)) == 0 && C.signCode(actual(1)) == 0
                    r = 0.0;
                else
                    r = 1.0;
                end
                return;
            end
            e = B.scaledInvariant(expected, logScale);
            a = orientation * B.scaledInvariant(actual, logScale);
            if e == a
                r = 0.0;
                return;
            end
            if ~(isfinite(e) && isfinite(a))
                r = 1.0;
                return;
            end
            r = abs(a - e);
        end

        function r = skewStorageBitMismatches(coefficients)
            %SKEWSTORAGEBITMISMATCHES Nonzero diagonal entries plus pairs with c(j, i) ~= -c(i, j).
            c = double(coefficients);
            n = size(c, 1);
            r = double(nnz(c(1:(n + 1):end) ~= 0.0));
            for j = 1:n
                for i = 1:(j - 1)
                    if c(j, i) ~= -c(i, j)
                        r = r + 1.0;
                    end
                end
            end
        end

        function r = enumerationBitMismatches(bivector)
            %ENUMERATIONBITMISMATCHES Bit mismatches of the matrix rebuilt from enumerateIndexed.
            n = bivector.Dimensions;
            reconstruction = zeros(n, n);
            entries = bivector.enumerateIndexed();
            for t = 1:numel(entries)
                reconstruction(entries(t).I, entries(t).J) = entries(t).Value;
                reconstruction(entries(t).J, entries(t).I) = -entries(t).Value;
            end
            r = nuga.validations.CrossRepCommon.bitMismatches(reconstruction, bivector.CoefficientsMatrix);
        end

        function r = bladeReconstructionError(actual, blades, c, expected)
            %BLADERECONSTRUCTIONERROR Non-2-blades plus the relative deviation of sum w*(u1 u2' - u2 u1') in Witt coordinates.
            %   blades: cell array of subspaces.
            n = actual.Dimensions;
            reconstruction = zeros(n, n);
            gradeMismatches = 0.0;
            if ~iscell(blades)
                blades = num2cell(blades);
            end
            for t = 1:numel(blades)
                blade = blades{t};
                if blade.SubspaceDimensions ~= 2
                    gradeMismatches = gradeMismatches + 1.0;
                    continue;
                end
                basis = blade.getBasisMatrix();
                u1 = basis(:, 1);
                u2 = basis(:, 2);
                reconstruction = reconstruction + double(blade.Weight) * (u1 * u2.' - u2 * u1.');
            end
            r = gradeMismatches + nuga.validations.CrossRepCommon.relativeDeviation( ...
                c.operatorToWitt(reconstruction), expected.CoefficientsMatrix);
        end

        function tf = threw(fn)
            %THREW True when fn throws (Python _threw).
            tf = nuga.validations.CrossRepCommon.threw(fn);
        end

        function configs = spaceConfigs(minDimensions, maxDimensions)
            %SPACECONFIGS The spaces of quadratic_subspaces_witt.get_spaces as a struct array (Name, Space).
            configs = nuga.validations.QuadraticSubspacesWittAccuracyEvaluator.getSpaces(minDimensions, maxDimensions);
            if iscell(configs)
                configs = struct('Name', configs(:, 1)', 'Space', configs(:, 2)');
            end
        end
    end
end
