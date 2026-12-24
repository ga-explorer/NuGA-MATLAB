classdef QuadraticSubspacesWittAccuracyEvaluator < nuga.validations.CrossRepresentationEvaluatorBase
    %QUADRATICSUBSPACESWITTACCURACYEVALUATOR WittSubspace (reference) vs CanonicalSubspace / SylvesterSubspace.
    %   Port of validations/quadratic_subspaces_witt.py (C# Validations/Subspaces/
    %   QuadraticSubspacesWittAccuracyEvaluator.cs). WittSubspace of WittQuadraticSpace(p, q) is
    %   the reference; CanonicalSubspace and SylvesterSubspace carry the same blades in other
    %   coordinates. A blade is transported by mapping its orthonormal basis Q through the frame
    %   (H'*Q for Canonical, Q for Sylvester) and keeping its weight. Because the frame is
    %   orthogonal, Euclidean and metric invariants agree exactly and are compared directly;
    %   geometric results are compared in Witt coordinates through Plucker coordinates.
    %   Hodge-type results carry the pseudoscalar orientation det(H); join/meet-type results and
    %   reciprocal subspaces are compared up to orientation; index-defined results are compared
    %   bit for bit on the same numbers.
    %
    %   e = nuga.validations.QuadraticSubspacesWittAccuracyEvaluator(wittSpace, name, trials, seed);
    %   e.Out = @(s) [];            % optional: silence the report
    %   e.runFullBenchmark();       % results in e.Results, failures in e.failures()
    %
    %   evaluators = nuga.validations.QuadraticSubspacesWittAccuracyEvaluator.runFullBenchmarks( ...
    %       trials, seed, minDimensions, maxDimensions)
    %   [bad, evaluators] = nuga.validations.QuadraticSubspacesWittAccuracyEvaluator.runCrossSubspacesWitt( ...
    %       minDimensions, maxDimensions, trials, seed)      % the "cross-subspaces-witt" CLI suite
    %
    %   Check labels are the Python (C#) labels, so their indices (w[0], w.BasisVector(0)) are
    %   0-based; the calls themselves use MATLAB's 1-based indices. The library draws of
    %   RandomizeBasis get the RandStream nuga.validations.CsRandom(seed).Generator (Python
    %   oracle_common.rng), built here by the Hidden static rng so that this evaluator does not
    %   load nuga.validations.OracleCommon (which needs the Symbolic Math Toolbox).

    properties (SetAccess = protected)
        WittSpace           % nuga.WittQuadraticSpace (reference)
        CanonicalSpace      % wittSpace.toCanonicalSpace()
        SylvesterSpace      % wittSpace.toSylvesterSpace()
        CanonicalFrame      % nuga.validations.CoordinateFrame of the Hadamard matrix
        Checks              % nuga.validations.CheckRecorder
    end

    % ============================================================== construction
    methods
        function obj = QuadraticSubspacesWittAccuracyEvaluator(wittSpace, spaceName, trials, seed)
            %QUADRATICSUBSPACESWITTACCURACYEVALUATOR Evaluator(wittSpace, spaceName = '', trials = 1000, seed = 42).
            %   An empty or blank spaceName becomes 'Witt(p,q)'. wittSpace = [] (None) raises
            %   nuga:ValueError.
            if nargin < 1
                wittSpace = [];
            end
            if nargin < 2 || isempty(spaceName)
                spaceName = '';
            end
            if nargin < 3 || isempty(trials)
                trials = 1000;
            end
            if nargin < 4 || isempty(seed)
                seed = 42;
            end
            if isempty(wittSpace)
                error('nuga:ValueError', 'witt_space');
            end
            spaceName = char(spaceName);
            if isempty(strtrim(spaceName))
                spaceName = sprintf('Witt(%d,%d)', wittSpace.PositiveDimensions, wittSpace.NegativeDimensions);
            end
            obj@nuga.validations.CrossRepresentationEvaluatorBase(spaceName, wittSpace.Dimensions, trials, seed);
            obj.WittSpace = wittSpace;
            obj.CanonicalSpace = wittSpace.toCanonicalSpace();
            obj.SylvesterSpace = wittSpace.toSylvesterSpace();
            obj.CanonicalFrame = nuga.validations.CoordinateFrame(double(wittSpace.getHadamardMatrix()));
            obj.Checks = nuga.validations.CheckRecorder();
        end
    end

    methods (Static)
        function e = fromSignature(positive, negative, trials, seed)
            %FROMSIGNATURE Evaluator of WittQuadraticSpace.witt(positive, negative), named 'Witt(p,q)'.
            if nargin < 3 || isempty(trials)
                trials = 1000;
            end
            if nargin < 4 || isempty(seed)
                seed = 42;
            end
            e = nuga.validations.QuadraticSubspacesWittAccuracyEvaluator(nuga.WittQuadraticSpace.witt( ...
                positive, negative), sprintf('Witt(%d,%d)', positive, negative), trials, seed);
        end

        function e = fromDimensions(dimensions, trials, seed)
            %FROMDIMENSIONS Evaluator of the signature (ceil(n/2), floor(n/2)).
            if nargin < 2 || isempty(trials)
                trials = 1000;
            end
            if nargin < 3 || isempty(seed)
                seed = 42;
            end
            e = nuga.validations.QuadraticSubspacesWittAccuracyEvaluator.fromSignature( ...
                floor((dimensions + 1) / 2), floor(dimensions / 2), trials, seed);
        end

        function evaluators = runFullBenchmarks(trials, seed, minDimensions, maxDimensions, dimensionsList)
            %RUNFULLBENCHMARKS Run every configuration of getSpaces; returns a cell array of evaluators.
            %   runFullBenchmarks(trials = 1000, seed = 42, minDimensions = 2, maxDimensions = 12,
            %   dimensionsList = []): with a non-empty dimensionsList, the configurations of each
            %   listed dimension n (getSpaces(n, n)) instead of the range.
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
            if nargin < 5
                dimensionsList = [];
            end
            if ~isempty(dimensionsList)
                ranges = [dimensionsList(:), dimensionsList(:)];
            else
                ranges = [minDimensions, maxDimensions];
            end
            evaluators = {};
            for r = 1:size(ranges, 1)
                configs = nuga.validations.QuadraticSubspacesWittAccuracyEvaluator.getSpaces( ...
                    ranges(r, 1), ranges(r, 2));
                for k = 1:numel(configs)
                    e = nuga.validations.QuadraticSubspacesWittAccuracyEvaluator(configs(k).Space, ...
                        configs(k).Name, trials, seed);
                    e.runFullBenchmark();
                    evaluators{end + 1} = e; %#ok<AGROW>
                end
            end
        end

        function configs = getSpaces(minDim, maxDim)
            %GETSPACES Struct array (Name, Space) of the Witt configurations of dimensions minDim..maxDim.
            %   Euclidean, AntiEuclidean Witt(0,n), Minkowski, Lorentzian Witt(1,n-1) (n >= 3), Split
            %   Witt(n/2,n/2) (n even), Witt(n-2,2) and Witt(2,n-2) (n >= 5), Witt(n-3,3) (n >= 7).
            configs = struct('Name', {}, 'Space', {});
            W = @nuga.WittQuadraticSpace.witt;
            for n = max(2, minDim):maxDim
                configs(end + 1) = struct('Name', 'Euclidean', 'Space', nuga.WittQuadraticSpace.euclidean(n)); %#ok<AGROW>
            end
            for n = max(2, minDim):maxDim
                configs(end + 1) = struct('Name', sprintf('AntiEuclidean Witt(0,%d)', n), 'Space', W(0, n)); %#ok<AGROW>
            end
            for n = max(2, minDim):maxDim
                configs(end + 1) = struct('Name', 'Minkowski', 'Space', nuga.WittQuadraticSpace.minkowski(n)); %#ok<AGROW>
            end
            for n = max(3, minDim):maxDim
                configs(end + 1) = struct('Name', sprintf('Lorentzian Witt(1,%d)', n - 1), 'Space', W(1, n - 1)); %#ok<AGROW>
            end
            for n = max(2, minDim):maxDim
                if mod(n, 2) == 0
                    configs(end + 1) = struct('Name', sprintf('Split Witt(%d,%d)', n / 2, n / 2), ...
                        'Space', W(n / 2, n / 2)); %#ok<AGROW>
                end
            end
            for n = max(5, minDim):maxDim
                configs(end + 1) = struct('Name', sprintf('Witt(%d,2)', n - 2), 'Space', W(n - 2, 2)); %#ok<AGROW>
                configs(end + 1) = struct('Name', sprintf('Witt(2,%d)', n - 2), 'Space', W(2, n - 2)); %#ok<AGROW>
            end
            for n = max(7, minDim):maxDim
                configs(end + 1) = struct('Name', sprintf('Witt(%d,3)', n - 3), 'Space', W(n - 3, 3)); %#ok<AGROW>
            end
        end

        function [bad, evaluators] = runCrossSubspacesWitt(minDimensions, maxDimensions, trials, seed)
            %RUNCROSSSUBSPACESWITT The "cross-subspaces-witt" command-line suite (validations/__main__.py, _oracle).
            %   runCrossSubspacesWitt(minDimensions = 2, maxDimensions = 8, trials = 1000, seed = 42):
            %   runs runFullBenchmarks over [minDimensions, maxDimensions], returns the number of
            %   failing benchmarks (and the evaluators) and prints
            %   "cross-subspaces-witt: <bad> unexpected failures".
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
            evaluators = nuga.validations.QuadraticSubspacesWittAccuracyEvaluator.runFullBenchmarks( ...
                trials, seed, minDimensions, maxDimensions);
            bad = 0;
            for k = 1:numel(evaluators)
                bad = bad + numel(evaluators{k}.failures());
            end
            fprintf('cross-subspaces-witt: %d unexpected failures\n', bad);
        end
    end

    % ============================================================== benchmarks
    methods
        function runFullBenchmark(obj)
            %RUNFULLBENCHMARK Print the header and run the eleven benchmarks in the C# order.
            w = obj.WittSpace;
            obj.Out(sprintf(['--- Accuracy Benchmark: Witt Subspace Cross-Representation [%s] ' ...
                '(dim=%d, signature (%d, %d, 0)) over %d trials ---'], obj.SpaceName, obj.Dimensions, ...
                w.PositiveDimensions, w.NegativeDimensions, obj.Trials));
            obj.Out('    WittSubspace (reference) vs CanonicalSubspace / SylvesterSubspace');
            obj.Out('');
            obj.runWittLayoutBenchmark();
            obj.runDataBenchmark();
            obj.runPredicateBenchmark();
            obj.runInvariantBenchmark();
            obj.runProductBenchmark();
            obj.runArithmeticBenchmark();
            obj.runTransformBenchmark();
            obj.runCoordinateBenchmark();
            obj.runInterpolationBenchmark();
            obj.runIndexBenchmark();
            obj.runRepresentationBenchmark();
        end

        % -- 0. Witt factories and clones --------------------------------------------------------
        function runWittLayoutBenchmark(obj)
            %RUNWITTLAYOUTBENCHMARK Witt factories (fromColumnVectors, fromVectors) and clones, bit for bit.
            C = nuga.validations.CrossRepCommon;
            testName = 'Witt Factories & Clones (bit mismatches)';
            statistics = nuga.validations.DataStatistics();
            for trial = 0:(obj.Trials - 1)
                try
                    inputs = obj.drawInputs(mod(trial, obj.Dimensions + 1));
                    numbers = inputs.A.getBasisMatrix();
                    weight = double(inputs.A.Weight);
                    err = 0.0;
                    if size(numbers, 2) > 0
                        expected = obj.WittSpace.subspace(numbers, weight, true);
                        err = err + C.rawSubspaceBitMismatches( ...
                            nuga.WittSubspace.fromColumnVectors(obj.WittSpace, numbers, weight, true), expected);
                        err = err + C.rawSubspaceBitMismatches( ...
                            nuga.WittSubspace.fromVectors(obj.WittSpace, num2cell(numbers, 1), weight, true), expected);
                    end
                    err = err + C.rawSubspaceBitMismatches(inputs.A.clone(), inputs.A);
                    err = err + C.rawSubspaceBitMismatches(inputs.A.withWeight(weight), inputs.A);
                    statistics.add(err);
                catch
                    statistics.add(10.0);
                end
            end
            obj.Out(sprintf('\n[%s] Dimension: %d, [%s]', obj.SpaceName, obj.Dimensions, testName));
            obj.printReferenceLine('Witt ref', statistics, testName);
        end

        % -- 1. Metric data and flags ------------------------------------------------------------
        function runDataBenchmark(obj)
            %RUNDATABENCHMARK Subspace metric data and flags vs Witt.
            obj.runSection('Subspace Metric Data & Flags vs Witt (deviations + mismatches)', ...
                @(in) obj.dataErrors(obj.CanonicalSpace, obj.CanonicalFrame, in), ...
                @(in) obj.dataErrors(obj.SylvesterSpace, nuga.validations.CrossRepCommon.IDENTITY_FRAME, in));
        end

        % -- 2. Predicates ------------------------------------------------------------------------
        function runPredicateBenchmark(obj)
            %RUNPREDICATEBENCHMARK Subspace predicates vs Witt.
            obj.runSection('Subspace Predicates vs Witt (disagreements)', ...
                @(in) obj.predicateErrors(obj.CanonicalSpace, obj.CanonicalFrame, in), ...
                @(in) obj.predicateErrors(obj.SylvesterSpace, nuga.validations.CrossRepCommon.IDENTITY_FRAME, in));
        end

        % -- 3. Invariants ------------------------------------------------------------------------
        function runInvariantBenchmark(obj)
            %RUNINVARIANTBENCHMARK Subspace invariants, distances and angles vs Witt.
            obj.runSection('Subspace Invariants, Distances & Angles vs Witt (relative deviations)', ...
                @(in) obj.invariantErrors(obj.CanonicalSpace, obj.CanonicalFrame, in), ...
                @(in) obj.invariantErrors(obj.SylvesterSpace, nuga.validations.CrossRepCommon.IDENTITY_FRAME, in));
        end

        % -- 4. Products, contractions, duals -----------------------------------------------------
        function runProductBenchmark(obj)
            %RUNPRODUCTBENCHMARK Subspace products, contractions and duals vs Witt.
            obj.runSection('Subspace Products, Contractions & Duals vs Witt (oriented blades)', ...
                @(in) obj.productErrors(obj.CanonicalSpace, obj.CanonicalFrame, in), ...
                @(in) obj.productErrors(obj.SylvesterSpace, nuga.validations.CrossRepCommon.IDENTITY_FRAME, in));
        end

        % -- 5. Arithmetic ------------------------------------------------------------------------
        function runArithmeticBenchmark(obj)
            %RUNARITHMETICBENCHMARK Subspace arithmetic and operators vs Witt.
            obj.runSection('Subspace Arithmetic & Operators vs Witt (oriented blades)', ...
                @(in) obj.arithmeticErrors(obj.CanonicalSpace, obj.CanonicalFrame, in), ...
                @(in) obj.arithmeticErrors(obj.SylvesterSpace, nuga.validations.CrossRepCommon.IDENTITY_FRAME, in));
        end

        % -- 6. Projections, reflections, maps ----------------------------------------------------
        function runTransformBenchmark(obj)
            %RUNTRANSFORMBENCHMARK Subspace projections, reflections and maps vs Witt.
            obj.runSection('Subspace Projections, Reflections & Maps vs Witt', ...
                @(in) obj.transformErrors(obj.CanonicalSpace, obj.CanonicalFrame, in), ...
                @(in) obj.transformErrors(obj.SylvesterSpace, nuga.validations.CrossRepCommon.IDENTITY_FRAME, in));
        end

        % -- 7. Coordinates, factorisation, decomposition, constrained solves --------------------
        function runCoordinateBenchmark(obj)
            %RUNCOORDINATEBENCHMARK Coordinates, factorisation and decomposition vs Witt.
            obj.runSection('Coordinates, Factorisation & Decomposition vs Witt', ...
                @(in) obj.coordinateErrors(obj.CanonicalSpace, obj.CanonicalFrame, in), ...
                @(in) obj.coordinateErrors(obj.SylvesterSpace, nuga.validations.CrossRepCommon.IDENTITY_FRAME, in));
        end

        % -- 8. Interpolation, means, alignment ---------------------------------------------------
        function runInterpolationBenchmark(obj)
            %RUNINTERPOLATIONBENCHMARK Subspace interpolation, means and alignment vs Witt.
            obj.runSection('Subspace Interpolation, Means & Alignment vs Witt', ...
                @(in) obj.interpolationErrors(obj.CanonicalSpace, obj.CanonicalFrame, in), ...
                @(in) obj.interpolationErrors(obj.SylvesterSpace, nuga.validations.CrossRepCommon.IDENTITY_FRAME, in));
        end

        % -- 9. Index-defined results -------------------------------------------------------------
        function runIndexBenchmark(obj)
            %RUNINDEXBENCHMARK Index-defined results vs Witt, bit for bit on the same numbers.
            obj.runSection('Index-Defined Results vs Witt (bit mismatches, same numbers)', ...
                @(in) obj.indexErrors(obj.CanonicalSpace, in), ...
                @(in) obj.indexErrors(obj.SylvesterSpace, in));
        end

        % -- 10. Representation-specific API ------------------------------------------------------
        function runRepresentationBenchmark(obj)
            %RUNREPRESENTATIONBENCHMARK Canonical CGA helpers and Sylvester metric-orthogonal bases.
            obj.runSection('Representation-Specific API (definitions and self-consistency)', ...
                @(in) obj.canonicalErrors(in), @(in) obj.sylvesterErrors(in));
        end
    end

    % ============================================================== error terms (Python _*_errors)
    methods (Hidden)
        function err = dataErrors(obj, space, c, inputs)
            %DATAERRORS Metric data and flags of the transported blade vs the Witt blade.
            C = nuga.validations.CrossRepCommon;
            k = obj.Checks;
            w = inputs.A;
            o = nuga.validations.QuadraticSubspacesWittAccuracyEvaluator.transport(space, c, w);
            err = 0.0;
            same = @(label, f) k.guard(label, @() C.mismatch(f()));

            err = err + same('BaseSpace.Dimensions', @() o.BaseSpace.Dimensions == w.BaseSpace.Dimensions);
            err = err + same('BaseGrassmannSpace.Dimensions', ...
                @() o.BaseGrassmannSpace.Dimensions == w.BaseGrassmannSpace.Dimensions);
            err = err + same('BaseGrassmannSubspace.Weight', ...
                @() o.BaseGrassmannSubspace.Weight == w.BaseGrassmannSubspace.Weight);
            err = err + same('Weight', @() o.Weight == w.Weight);
            err = err + same('AbsWeight', @() o.AbsWeight == w.AbsWeight);
            err = err + same('SpaceDimensions', @() o.SpaceDimensions == w.SpaceDimensions);
            err = err + same('SubspaceDimensions', @() o.SubspaceDimensions == w.SubspaceDimensions);
            err = err + same('DualSubspaceDimensions', @() o.DualSubspaceDimensions == w.DualSubspaceDimensions);
            err = err + same('Grade', @() o.Grade == w.Grade);
            err = err + same('Count', @() o.SubspaceDimensions == w.SubspaceDimensions);   % len(o) == len(w)
            names = {'zero', 'geometric', 'equivalence', 'rank'};
            props = {'Zero', 'Geometric', 'Equivalence', 'Rank'};
            for t = 1:numel(names)
                p = props{t};
                err = err + same(sprintf('Tolerances.%s', names{t}), @() o.Tolerances.(p) == w.Tolerances.(p));
            end

            err = err + same('IsValid()', @() o.isValid() == w.isValid());
            err = err + same('IsValid(1e-6)', @() o.isValid(1e-6) == w.isValid(1e-6));
            err = err + same('IsZero()', @() o.isZero() == w.isZero());
            err = err + same('IsNearZero()', @() o.isNearZero() == w.isNearZero());
            err = err + same('IsNearZero(1e-9)', @() o.isNearZero(1e-9) == w.isNearZero(1e-9));
            err = err + same('IsNearUnitWeight()', @() o.isNearUnitWeight() == w.isNearUnitWeight());
            err = err + same('IsScalar()', @() o.isScalar() == w.isScalar());
            err = err + same('IsVector()', @() o.isVector() == w.isVector());
            err = err + same('IsBivector()', @() o.isBivector() == w.isBivector());
            err = err + same('IsTrivector()', @() o.isTrivector() == w.isTrivector());
            err = err + same('IsOfGrade(index)', @() o.isOfGrade(inputs.Index) == w.isOfGrade(inputs.Index));

            err = err + k.plain('WeightedMetricGramMatrix', @() w.WeightedMetricGramMatrix, ...
                @() o.WeightedMetricGramMatrix);
            err = err + same('MetricGramRank', @() o.MetricGramRank == w.MetricGramRank);
            err = err + same('MetricGramMatrixDeterminant.Sign', ...
                @() C.signCode(o.MetricGramMatrixDeterminant(1)) == C.signCode(w.MetricGramMatrixDeterminant(1)));
            err = err + k.scalar('MetricGramMatrixDeterminant.LogOfAbs', @() w.MetricGramMatrixDeterminant(2), ...
                @() o.MetricGramMatrixDeterminant(2));
            err = err + k.scalar('MetricVolume', @() w.metricVolume(), @() o.metricVolume());
        end

        function err = predicateErrors(obj, space, c, inputs)
            %PREDICATEERRORS Span, orientation, containment and nullity decisions vs Witt.
            k = obj.Checks;
            t = @(x) obj.transport(space, c, x);
            w = inputs.A;
            o = t(inputs.A);
            b = inputs.B;
            ob = t(inputs.B);
            rev = inputs.Reversed;
            orev = t(inputs.Reversed);
            sc = inputs.Scaled;
            osc = t(inputs.Scaled);
            f = inputs.Factor;
            of = t(inputs.Factor);
            iso = inputs.Isotropic;
            oiso = t(inputs.Isotropic);
            v = inputs.InSpan;
            ov = c.fromWitt(inputs.InSpan);
            u = inputs.Ambient;
            ou = c.fromWitt(inputs.Ambient);
            err = 0.0;
            err = err + k.decision('w.IsSameSpan(b)', @() w.isSameSpan(b), @() o.isSameSpan(ob));
            err = err + k.decision('w.IsSameSpan(sc)', @() w.isSameSpan(sc), @() o.isSameSpan(osc));
            err = err + k.decision('w.IsSameOrientedSpan(rev)', @() w.isSameOrientedSpan(rev), ...
                @() o.isSameOrientedSpan(orev));
            err = err + k.decision('w.IsSameOrientedSpan(sc)', @() w.isSameOrientedSpan(sc), ...
                @() o.isSameOrientedSpan(osc));
            err = err + k.decision('w.IsSameSubspace(sc)', @() w.isSameSubspace(sc), @() o.isSameSubspace(osc));
            err = err + k.decision('w.IsSameSubspace(rev)', @() w.isSameSubspace(rev), @() o.isSameSubspace(orev));
            err = err + k.decision('w.IsNegativeSubspace(rev)', @() w.isNegativeSubspace(rev), ...
                @() o.isNegativeSubspace(orev));
            err = err + k.decision('w.IsNegativeSubspace(sc)', @() w.isNegativeSubspace(sc), ...
                @() o.isNegativeSubspace(osc));
            err = err + k.decision('w.IsSameUnorientedSubspace(rev)', @() w.isSameUnorientedSubspace(rev), ...
                @() o.isSameUnorientedSubspace(orev));
            err = err + k.decision('w.IsSameUnorientedSubspace(b)', @() w.isSameUnorientedSubspace(b), ...
                @() o.isSameUnorientedSubspace(ob));
            err = err + k.decision('w.IsOrthogonalTo(b)', @() w.isOrthogonalTo(b), @() o.isOrthogonalTo(ob));
            err = err + k.decision('w.IsIsoclinicTo(b)', @() w.isIsoclinicTo(b), @() o.isIsoclinicTo(ob));
            err = err + k.decision('w.Contains(f)', @() w.contains(f), @() o.contains(of));
            err = err + k.decision('w.Contains(b)', @() w.contains(b), @() o.contains(ob));
            err = err + k.decision('w.IsNull()', @() w.isNull(), @() o.isNull());
            err = err + k.decision('iso.IsNull()', @() iso.isNull(), @() oiso.isNull());
            err = err + k.decision('w.ContainsVector(inSpan)', @() w.containsVector(v), @() o.containsVector(ov));
            err = err + k.decision('w.ContainsVector(ambient)', @() w.containsVector(u), @() o.containsVector(ou));
            err = err + k.scalar('w.GetRelativeScale(b)', @() w.getRelativeScale(b), @() o.getRelativeScale(ob));
            err = err + k.scalar('w.GetRelativeScale(rev)', @() w.getRelativeScale(rev), ...
                @() o.getRelativeScale(orev));
        end

        function err = invariantErrors(obj, space, c, inputs)
            %INVARIANTERRORS Magnitudes, volumes, distances and principal angles vs Witt.
            C = nuga.validations.CrossRepCommon;
            k = obj.Checks;
            t = @(x) obj.transport(space, c, x);
            w = inputs.A;
            o = t(inputs.A);
            b = inputs.B;
            ob = t(inputs.B);
            sc = inputs.Scaled;
            osc = t(inputs.Scaled);
            err = 0.0;
            names = {'magnitude', 'magnitude_squared', 'squared', 'hermitian_norm', 'hermitian_norm_squared', ...
                'metric_volume'};
            methodNames = {'magnitude', 'magnitudeSquared', 'squared', 'hermitianNorm', 'hermitianNormSquared', ...
                'metricVolume'};
            for j = 1:numel(names)
                m = methodNames{j};
                err = err + k.scalar(sprintf('w.%s()', names{j}), @() feval(m, w), @() feval(m, o));
            end
            err = err + k.scalar('w.PseudoscalarScalingFactor()', @() w.pseudoscalarScalingFactor(), ...
                @() c.Orientation * o.pseudoscalarScalingFactor());
            err = err + k.scalar('SignCode(w.PseudoscalarOrientation())', ...
                @() double(C.signCode(w.pseudoscalarOrientation())), ...
                @() c.Orientation * C.signCode(o.pseudoscalarOrientation()));
            names = {'inner_product', 'get_volume_contraction_factor', 'get_effective_volume_contraction_factor', ...
                'get_volume_overlap', 'get_blade_distance', 'get_chordal_distance', 'get_gap_distance', ...
                'get_geodesic_distance'};
            methodNames = {'innerProduct', 'getVolumeContractionFactor', 'getEffectiveVolumeContractionFactor', ...
                'getVolumeOverlap', 'getBladeDistance', 'getChordalDistance', 'getGapDistance', ...
                'getGeodesicDistance'};
            for j = 1:numel(names)
                m = methodNames{j};
                err = err + k.scalar(sprintf('w.%s(b)', names{j}), @() feval(m, w, b), @() feval(m, o, ob));
            end
            err = err + k.array('w.GetPrincipalAngles(b)', @() double(w.getPrincipalAngles(b)), ...
                @() double(o.getPrincipalAngles(ob)));
            err = err + k.scalar('w.GetFrechetVariance([b, sc])', @() w.getFrechetVariance({b, sc}), ...
                @() o.getFrechetVariance({ob, osc}));
        end

        function err = productErrors(obj, space, c, inputs)
            %PRODUCTERRORS Products, contractions, conjugations, duals and join/meet vs Witt.
            k = obj.Checks;
            t = @(x) obj.transport(space, c, x);
            w = inputs.A;
            o = t(inputs.A);
            b = inputs.B;
            ob = t(inputs.B);
            sc = inputs.Scaled;
            osc = t(inputs.Scaled);
            h = inputs.Hyperplane;
            oh = t(inputs.Hyperplane);
            v = inputs.Ambient;
            ov = c.fromWitt(inputs.Ambient);
            s = inputs.Weight;
            d = c.Orientation;
            err = 0.0;

            % Algebra without a pseudoscalar
            names = {'ga_op', 'direct_sum', 'ga_sp', 'ga_fdp', 'symmetric_inner_product', 'left_contraction', ...
                'ga_lcp', 'right_contraction', 'ga_rcp'};
            methodNames = {'gaOp', 'directSum', 'gaSp', 'gaFdp', 'symmetricInnerProduct', 'leftContraction', ...
                'gaLcp', 'rightContraction', 'gaRcp'};
            for j = 1:numel(names)
                m = methodNames{j};
                err = err + k.subspace(sprintf('w.%s(b)', names{j}), @() feval(m, w, b), @() feval(m, o, ob), c);
            end
            err = err + k.subspace('w.DirectSum(b, sc)', @() w.directSum(b, sc), @() o.directSum(ob, osc), c);
            err = err + k.subspace('w.VectorLeftContraction(v)', @() w.vectorLeftContraction(v), ...
                @() o.vectorLeftContraction(ov), c);
            err = err + k.subspace('w.VectorRightContraction(v)', @() w.vectorRightContraction(v), ...
                @() o.vectorRightContraction(ov), c);
            names = {'ga_reverse', 'ga_grade_involution', 'ga_clifford_conjugate', 'ga_hermitian_conjugate', ...
                'ga_inverse', 'ga_hermitian_inverse'};
            methodNames = {'gaReverse', 'gaGradeInvolution', 'gaCliffordConjugate', 'gaHermitianConjugate', ...
                'gaInverse', 'gaHermitianInverse'};
            for j = 1:numel(names)
                m = methodNames{j};
                err = err + k.subspace(sprintf('w.%s(s)', names{j}), @() feval(m, w, s), @() feval(m, o, s), c);
            end
            err = err + k.scalar('w.GaExp().Scalar', @() w.gaExp(), @() o.gaExp());
            err = err + k.subspace('w.GaExp().Blade', @() obj.secondOutput(@() w.gaExp()), ...
                @() obj.secondOutput(@() o.gaExp()), c);

            % Single duals: the pseudoscalar factor det(H)
            names = {'ga_undual', 'ga_dual', 'hodge_dual', 'hodge_undual', 'complement'};
            methodNames = {'gaUndual', 'gaDual', 'hodgeDual', 'hodgeUndual', 'complement'};
            for j = 1:numel(names)
                m = methodNames{j};
                err = err + k.subspace(sprintf('w.%s()', names{j}), @() feval(m, w), @() feval(m, o), c, d);
            end
            err = err + k.subspace('DualBlade(w.GetHodgeDualData())', ...
                @() obj.hodgeDualBlade(obj.WittSpace, w), @() obj.hodgeDualBlade(space, o), c, d);
            err = err + k.vector('h.GetEuclideanOrientedHyperplaneNormal', ...
                @() h.getEuclideanOrientedHyperplaneNormal(), @() oh.getEuclideanOrientedHyperplaneNormal(), c, d);

            % Join/meet family and reciprocal subspace: span and magnitude only
            names = {'join', 'union', 'meet', 'intersection', 'symmetric_difference'};
            methodNames = {'join', 'union', 'meet', 'intersection', 'symmetricDifference'};
            for j = 1:numel(names)
                m = methodNames{j};
                err = err + k.subspace(sprintf('w.%s(b)', names{j}), @() feval(m, w, b), @() feval(m, o, ob), ...
                    c, 1.0, true);
            end
            err = err + k.subspace('w.GetReciprocalSubspace', @() w.getReciprocalSubspace(), ...
                @() o.getReciprocalSubspace(), c, 1.0, true);

            err = err + k.decision('sc.Negative().IsNegativeSubspace(sc)', ...
                @() sc.negative().isNegativeSubspace(sc), @() osc.negative().isNegativeSubspace(osc));
        end

        function err = arithmeticErrors(obj, space, c, inputs)
            %ARITHMETICERRORS Operators (+, -, *, /), scalings and sums vs Witt.
            k = obj.Checks;
            t = @(x) obj.transport(space, c, x);
            w = inputs.A;
            o = t(inputs.A);
            b = inputs.B;
            ob = t(inputs.B);
            v = inputs.Ambient;
            ov = c.fromWitt(inputs.Ambient);
            s = inputs.Weight;
            op = @nuga.validations.QuadraticSubspacesWittAccuracyEvaluator.applyOperator;
            err = 0.0;

            err = err + k.subspace('+x', @() op('+x', w), @() op('+x', o), c);
            err = err + k.subspace('-x', @() op('-x', w), @() op('-x', o), c);
            err = err + k.subspace('x + y', @() op('x + y', w, b), @() op('x + y', o, ob), c);
            err = err + k.subspace('x - y', @() op('x - y', w, b), @() op('x - y', o, ob), c);
            err = err + k.subspace('x + s', @() op('x + s', w, s), @() op('x + s', o, s), c);
            err = err + k.subspace('s + x', @() op('s + x', s, w), @() op('s + x', s, o), c);
            err = err + k.subspace('x - s', @() op('x - s', w, s), @() op('x - s', o, s), c);
            err = err + k.subspace('s - x', @() op('s - x', s, w), @() op('s - x', s, o), c);
            err = err + k.subspace('x + v', @() op('x + v', w, v), @() op('x + v', o, ov), c);
            err = err + k.subspace('v + x', @() op('v + x', v, w), @() op('v + x', ov, o), c);
            err = err + k.subspace('x - v', @() op('x - v', w, v), @() op('x - v', o, ov), c);
            err = err + k.subspace('v - x', @() op('v - x', v, w), @() op('v - x', ov, o), c);
            err = err + k.subspace('s * x', @() op('s * x', s, w), @() op('s * x', s, o), c);
            err = err + k.subspace('x * s', @() op('x * s', w, s), @() op('x * s', o, s), c);
            err = err + k.subspace('x / s', @() op('x / s', w, s), @() op('x / s', o, s), c);

            err = err + k.subspace('w.Negative()', @() w.negative(), @() o.negative(), c);
            names = {'times', 'divide', 'with_weight', 'with_scaled_weight'};
            methodNames = {'times', 'divide', 'withWeight', 'withScaledWeight'};
            for j = 1:numel(names)
                m = methodNames{j};
                err = err + k.subspace(sprintf('w.%s(s)', names{j}), @() feval(m, w, s), @() feval(m, o, s), c);
            end
            names = {'clone', 'divide_by_magnitude', 'divide_by_magnitude_squared'};
            methodNames = {'clone', 'divideByMagnitude', 'divideByMagnitudeSquared'};
            for j = 1:numel(names)
                m = methodNames{j};
                err = err + k.subspace(sprintf('w.%s()', names{j}), @() feval(m, w), @() feval(m, o), c);
            end
            err = err + k.subspace('w.AddSubspace(b)', @() w.addSubspace(b), @() o.addSubspace(ob), c);
            err = err + k.subspace('w.SubtractSubspace(b)', @() w.subtractSubspace(b), @() o.subtractSubspace(ob), c);
            err = err + k.subspace('w.AddScalarSubspace(s)', @() w.addScalarSubspace(s), ...
                @() o.addScalarSubspace(s), c);
            err = err + k.subspace('w.SubtractScalarSubspace(s)', @() w.subtractScalarSubspace(s), ...
                @() o.subtractScalarSubspace(s), c);
            err = err + k.subspace('w.AddVectorSubspace(v)', @() w.addVectorSubspace(v), ...
                @() o.addVectorSubspace(ov), c);
            err = err + k.subspace('w.SubtractVectorSubspace(v)', @() w.subtractVectorSubspace(v), ...
                @() o.subtractVectorSubspace(ov), c);

            % Invalid weights are rejected by both
            err = err + k.throwAgreement('w.WithWeight(NaN)', @() w.withWeight(NaN), @() o.withWeight(NaN));
            err = err + k.throwAgreement('w.AddScalarSubspace(NaN)', @() w.addScalarSubspace(NaN), ...
                @() o.addScalarSubspace(NaN));
        end

        function err = transformErrors(obj, space, c, inputs)
            %TRANSFORMERRORS Projections, reflections, maps and coordinate selectors vs Witt.
            I = nuga.validations.CrossRepCommon.IDENTITY_FRAME;
            k = obj.Checks;
            t = @(x) obj.transport(space, c, x);
            w = inputs.A;
            o = t(inputs.A);
            b = inputs.B;
            ob = t(inputs.B);
            v = inputs.Ambient;
            ov = c.fromWitt(inputs.Ambient);
            nrm = inputs.Normal;
            onrm = c.fromWitt(inputs.Normal);
            x = inputs.Columns;
            ox = c.columnsFromWitt(inputs.Columns);
            mp = inputs.Map;
            omp = c.operatorFromWitt(inputs.Map);
            n = w.SpaceDimensions;
            idx = inputs.Index;
            err = 0.0;

            err = err + k.vector('w.ProjectVector(v)', @() w.projectVector(v), @() o.projectVector(ov), c);
            err = err + k.vector('w.RejectVector(v)', @() w.rejectVector(v), @() o.rejectVector(ov), c);
            err = err + k.matrix('w.ProjectColumnVectors(x)', @() w.projectColumnVectors(x), ...
                @() o.projectColumnVectors(ox), c, false);
            err = err + k.matrix('w.GetProjectionMatrix()', @() w.getProjectionMatrix(), ...
                @() o.getProjectionMatrix(), c, true);
            err = err + k.subspace('w.ProjectSubspace(b)', @() w.projectSubspace(b), @() o.projectSubspace(ob), c);
            err = err + k.subspace('w.RejectSubspace(b)', @() w.rejectSubspace(b), @() o.rejectSubspace(ob), c);

            err = err + k.vector('w.ReflectVector(v)', @() w.reflectVector(v), @() o.reflectVector(ov), c);
            err = err + k.matrix('w.ReflectColumnVectors(x)', @() w.reflectColumnVectors(x), ...
                @() o.reflectColumnVectors(ox), c, false);
            err = err + k.matrix('w.GetReflectionMatrix()', @() w.getReflectionMatrix(), ...
                @() o.getReflectionMatrix(), c, true);
            err = err + k.subspace('w.ReflectSubspace(b)', @() w.reflectSubspace(b), @() o.reflectSubspace(ob), c);
            err = err + k.subspace('w.ReflectInSubspace(b)', @() w.reflectInSubspace(b), ...
                @() o.reflectInSubspace(ob), c);
            err = err + k.subspace('w.ReflectInHyperPlane(nrm)', @() w.reflectInHyperPlane(nrm), ...
                @() o.reflectInHyperPlane(onrm), c);
            err = err + k.subspace('w.ProjectOnHyperPlane(nrm)', @() w.projectOnHyperPlane(nrm), ...
                @() o.projectOnHyperPlane(onrm), c);

            err = err + k.subspace('w.OpnsReflectInOpnsSubspace(b)', @() w.opnsReflectInOpnsSubspace(b), ...
                @() o.opnsReflectInOpnsSubspace(ob), c);
            err = err + k.subspace('w.OpnsReflectInIpnsSubspace(b)', @() w.opnsReflectInIpnsSubspace(b), ...
                @() o.opnsReflectInIpnsSubspace(ob), c, 1.0, true);
            err = err + k.subspace('w.IpnsReflectInOpnsSubspace(b)', @() w.ipnsReflectInOpnsSubspace(b), ...
                @() o.ipnsReflectInOpnsSubspace(ob), c, 1.0, true);
            err = err + k.subspace('w.IpnsReflectInIpnsSubspace(b)', @() w.ipnsReflectInIpnsSubspace(b), ...
                @() o.ipnsReflectInIpnsSubspace(ob), c, 1.0, true);

            err = err + k.subspace('w.MapUsing(map)', @() w.mapUsing(mp), @() o.mapUsing(omp), c);
            err = err + k.subspace('w.RotateUsing([])', @() w.rotateUsing([]), @() o.rotateUsing([]), c);

            % Coordinate selectors: compared with the matrix form on the same object
            err = err + k.subspace('o.MapUsing(selector first) vs ZeroOutFirstRows', ...
                @() o.mapUsing(obj.coordinateSelector(n, idx, true)), @() o.zeroOutFirstRows(idx), I);
            err = err + k.subspace('o.MapUsing(selector last) vs ZeroOutLastRows', ...
                @() o.mapUsing(obj.coordinateSelector(n, idx, false)), @() o.zeroOutLastRows(idx), I);
        end

        function err = coordinateErrors(obj, space, c, inputs)
            %COORDINATEERRORS Local coordinates, factorisation, decomposition and constrained solves vs Witt.
            %   Local coordinates are the same numbers in every representation (no transport); the
            %   constrained solves are covariant under the orthogonal frame.
            k = obj.Checks;
            t = @(x) obj.transport(space, c, x);
            w = inputs.A;
            o = t(inputs.A);
            b = inputs.B;
            ob = t(inputs.B);
            v = inputs.Ambient;
            ov = c.fromWitt(inputs.Ambient);
            x = inputs.Columns;
            ox = c.columnsFromWitt(inputs.Columns);
            err = 0.0;

            err = err + k.plain('w.ToLocalCoordinates(v)', @() w.toLocalCoordinates(v), @() o.toLocalCoordinates(ov));
            err = err + k.vector('w.ToWorldCoordinates(local)', @() w.toWorldCoordinates(inputs.Local), ...
                @() o.toWorldCoordinates(inputs.Local), c);
            err = err + k.matrix('w.GetReciprocalBasis()', @() w.getReciprocalBasis(), ...
                @() o.getReciprocalBasis(), c, false);

            err = err + k.plain('w.GetMetricCrossMatrix(x)', @() w.getMetricCrossMatrix(x), ...
                @() o.getMetricCrossMatrix(ox));
            err = err + k.plain('w.GetMetricCrossVector(v)', @() w.getMetricCrossVector(v), ...
                @() o.getMetricCrossVector(ov));
            err = err + k.plain('w.GetCrossGramMatrix(b)', @() w.getCrossGramMatrix(b), @() o.getCrossGramMatrix(ob));

            err = err + k.subspace('w.FactorOut(factor)', @() w.factorOut(inputs.Factor), ...
                @() o.factorOut(t(inputs.Factor)), c);
            err = err + k.subspace('w.FactorOutVector(inSpan)', @() w.factorOutVector(inputs.InSpan), ...
                @() o.factorOutVector(c.fromWitt(inputs.InSpan)), c);
            err = err + k.subspace('w.FactorOutProjectionOfVector(v)', @() w.factorOutProjectionOfVector(v), ...
                @() o.factorOutProjectionOfVector(ov), c);
            err = err + k.subspace('w.InverseProjectionOfVector(v)', @() w.inverseProjectionOfVector(v), ...
                @() o.inverseProjectionOfVector(ov), c);

            err = err + k.vector('w.Decompose(v, b).componentThis', @() w.decompose(v, b), ...
                @() o.decompose(ov, ob), c);
            err = err + k.vector('w.Decompose(v, b).componentOther', @() obj.secondOutput(@() w.decompose(v, b)), ...
                @() obj.secondOutput(@() o.decompose(ov, ob)), c);

            err = err + k.vector('w.SolveConstrainedLeastSquares(map, v)', ...
                @() w.solveConstrainedLeastSquares(inputs.Map, v), ...
                @() o.solveConstrainedLeastSquares(c.operatorFromWitt(inputs.Map), ov), c);
            err = err + k.vector('w.SolveConstrainedTotalLeastSquares(map, v)', ...
                @() w.solveConstrainedTotalLeastSquares(inputs.Map, v), ...
                @() o.solveConstrainedTotalLeastSquares(c.operatorFromWitt(inputs.Map), ov), c, 1.0, true);
        end

        function err = interpolationErrors(obj, space, c, inputs)
            %INTERPOLATIONERRORS Slerp, Karcher mean and Householder alignment vs Witt.
            I = nuga.validations.CrossRepCommon.IDENTITY_FRAME;
            k = obj.Checks;
            t = @(x) obj.transport(space, c, x);
            w = inputs.A;
            o = t(inputs.A);
            b = inputs.B;
            ob = t(inputs.B);
            sc = inputs.Scaled;
            osc = t(inputs.Scaled);
            tt = inputs.Interpolation;
            idx = inputs.Index;
            err = 0.0;

            err = err + k.subspace('w.Slerp(b, t)', @() w.slerp(b, tt), @() o.slerp(ob, tt), c);
            err = err + k.subspace('w.GetKarcherMean([w, b, sc], 30)', @() w.getKarcherMean({w, b, sc}, 30), ...
                @() o.getKarcherMean({o, ob, osc}, 30), c);

            % alignWithBasis / alignWithSubspace return [aligned subspace, similitude]
            err = err + k.throwAgreement('w.AlignWithBasis(k)', @() w.alignWithBasis(idx), @() o.alignWithBasis(idx));
            err = err + k.scalar('w.AlignWithBasis(k).similitude.ScalingFactor', ...
                @() obj.scalingFactorOf(@() w.alignWithBasis(idx)), ...
                @() obj.scalingFactorOf(@() o.alignWithBasis(idx)));
            try
                [aligned, similitude] = o.alignWithBasis(idx);
                threw = false;
            catch
                threw = true;
            end
            if ~threw
                err = err + k.subspace('o.MapUsing(AlignWithBasis.similitude) vs aligned', ...
                    @() o.mapUsing(similitude.getSimilarityMatrix()), @() aligned, I);
            end

            err = err + k.throwAgreement('w.AlignWithSubspace(b)', @() w.alignWithSubspace(b), ...
                @() o.alignWithSubspace(ob));
            err = err + k.scalar('w.AlignWithSubspace(b).similitude.ScalingFactor', ...
                @() obj.scalingFactorOf(@() w.alignWithSubspace(b)), ...
                @() obj.scalingFactorOf(@() o.alignWithSubspace(ob)));
            err = err + k.decision('w.AlignWithSubspace(b).alignedSubspace.IsSameSpan(b)', ...
                @() w.alignWithSubspace(b).isSameSpan(b), @() o.alignWithSubspace(ob).isSameSpan(ob));
            try
                [aligned, similitude] = o.alignWithSubspace(ob);
                threw = false;
            catch
                threw = true;
            end
            if ~threw
                err = err + k.subspace('o.MapUsing(AlignWithSubspace.similitude) vs aligned', ...
                    @() o.mapUsing(similitude.getSimilarityMatrix()), @() aligned, I);
            end
        end

        function err = indexErrors(obj, space, inputs)
            %INDEXERRORS Index-defined results of the same numbers in another space, bit for bit.
            C = nuga.validations.CrossRepCommon;
            k = obj.Checks;
            w = inputs.A;
            o = obj.transport(space, C.IDENTITY_FRAME, w);
            n = w.SpaceDimensions;
            kk = w.SubspaceDimensions;
            err = 0.0;

            err = err + k.guard('w[r, col]', @() obj.entryMismatches(o, w, n, kk));

            err = err + k.guard('BasisVectors()', @() obj.listBits(o.basisVectors(), w.basisVectors(), ...
                @nuga.validations.CrossRepCommon.bitMismatches));
            err = err + k.guard('SpanningVectors()', @() obj.listBits(o.spanningVectors(), w.spanningVectors(), ...
                @nuga.validations.CrossRepCommon.bitMismatches));
            err = err + k.guard('BasisVectorsAsSubspaces()', @() obj.listBits(o.basisVectorsAsSubspaces(), ...
                w.basisVectorsAsSubspaces(), @nuga.validations.CrossRepCommon.rawSubspaceBitMismatches));
            err = err + k.guard('SpanningVectorsAsSubspaces()', @() obj.listBits(o.spanningVectorsAsSubspaces(), ...
                w.spanningVectorsAsSubspaces(), @nuga.validations.CrossRepCommon.rawSubspaceBitMismatches));

            names = {'get_basis_matrix', 'get_weighted_basis_matrix', 'get_bivector_matrix', 'to_vector'};
            methodNames = {'getBasisMatrix', 'getWeightedBasisMatrix', 'getBivectorMatrix', 'toVector'};
            for j = 1:numel(names)
                m = methodNames{j};
                err = err + k.bits(sprintf('w.%s()', names{j}), @() feval(m, w), @() feval(m, o));
            end
            err = err + k.array('w.ToVectorAsArray1D()', @() w.toVectorAsArray1d(), @() o.toVectorAsArray1d(), true);
            % Skipped (no Python counterpart): ToVectorCopyToArray1D, ToVector2D/3D/4D, ToVectorNd, ToVGa* exports.

            err = err + k.dictionaryBits('w.GetGaBasisScalarDictionary()', @() w.getGaBasisScalarDictionary(), ...
                @() o.getGaBasisScalarDictionary());
            err = err + k.dictionaryBits('w.GetGaBasisScalarDictionary(weight)', ...
                @() w.getGaBasisScalarDictionary(inputs.Weight), @() o.getGaBasisScalarDictionary(inputs.Weight));

            labels = arrayfun(@(i) sprintf('e%d', i), 1:n, 'UniformOutput', false);
            err = err + k.decision('w.ToGaText()', @() w.toGaText(), @() o.toGaText());
            err = err + k.decision('w.ToGaText(labels)', @() w.toGaText(labels), @() o.toGaText(labels));
            err = err + k.decision('w.ToGaLaTeX()', @() w.toGaLatex(), @() o.toGaLatex());
            err = err + k.decision('w.ToGaLaTeX(labels)', @() w.toGaLatex(labels), @() o.toGaLatex(labels));
            err = err + k.decision('w.ToString()', @() w.toString(), @() o.toString());

            err = err + k.rawSubspace('w.FilterBasisVectors(v[0] > 0)', @() w.filterBasisVectors(@(x) x(1) > 0.0), ...
                @() o.filterBasisVectors(@(x) x(1) > 0.0));
            pyBool = {'False', 'True'};
            for ignore = [false, true]
                err = err + k.rawSubspace(sprintf('w.RandomizeBasis(seed, ignoreOrientation: %s)', ...
                    pyBool{ignore + 1}), @() w.randomizeBasis(obj.rng(inputs.Seed), ignore), ...
                    @() o.randomizeBasis(obj.rng(inputs.Seed), ignore));
            end

            labels = {'Witt', 'Canonical', 'Sylvester'};
            targets = {obj.WittSpace, obj.CanonicalSpace, obj.SylvesterSpace};
            for j = 1:numel(labels)
                target = targets{j};
                err = err + k.rawSubspace(sprintf('w.SetSpace(%sSpace)', labels{j}), @() w.setSpace(target), ...
                    @() o.setSpace(target));
                err = err + k.rawSubspace(sprintf('w.SetSpace(%sSpace, weight)', labels{j}), ...
                    @() w.setSpace(target, inputs.Weight), @() o.setSpace(target, inputs.Weight));
            end
        end

        function err = canonicalErrors(obj, inputs)
            %CANONICALERRORS CanonicalSubspace CGA text, CGA scalars and factories vs their definitions.
            C = nuga.validations.CrossRepCommon;
            k = obj.Checks;
            n = obj.Dimensions;
            o = obj.transport(obj.CanonicalSpace, obj.CanonicalFrame, inputs.A);
            labels = cell(1, n);
            for i = 1:n
                if i == n - 1
                    labels{i} = 'p';
                elseif i == n
                    labels{i} = 'n';
                else
                    labels{i} = sprintf('%d', i);
                end
            end
            err = 0.0;

            err = err + k.decision('o.ToGaText(labels) vs ToCGaEpnText()', @() o.toGaText(labels), ...
                @() o.toCgaEpnText());
            err = err + k.decision('o.ToGaLaTeX(labels) vs ToCGaEpnLaTeX()', @() o.toGaLatex(labels), ...
                @() o.toCgaEpnLatex());
            err = err + k.throwAgreement('RequireMinkowski vs ToCGaEoiText()', @() obj.requireMinkowski(o), ...
                @() o.toCgaEoiText());
            err = err + k.throwAgreement('RequireMinkowski vs ToCGaEoiLaTeX()', @() obj.requireMinkowski(o), ...
                @() o.toCgaEoiLatex());
            err = err + k.scalar('CgaEoReference(o)', @() obj.cgaEoReference(o), @() o.getCgaVectorEoScalar());
            err = err + k.scalar('CgaEiReference(o)', @() obj.cgaEiReference(o), @() o.getCgaVectorEiScalar());
            err = err + k.subspace('CgaMapReference(o)', @() obj.cgaMapReference(o), ...
                @() o.mapUsingCgaMusicalIsomorphism(), C.IDENTITY_FRAME);

            numbers = inputs.A.getBasisMatrix();
            weight = double(inputs.A.Weight);
            if size(numbers, 2) > 0
                expected = obj.CanonicalSpace.subspace(numbers, weight, true);
                err = err + k.guard('CanonicalSubspace.FromColumnVectors', @() C.rawSubspaceBitMismatches( ...
                    nuga.CanonicalSubspace.fromColumnVectors(obj.CanonicalSpace, numbers, weight, true), expected));
                err = err + k.guard('CanonicalSubspace.FromVectors', @() C.rawSubspaceBitMismatches( ...
                    nuga.CanonicalSubspace.fromVectors(obj.CanonicalSpace, num2cell(numbers, 1), weight, true), ...
                    expected));
            end
        end

        function err = sylvesterErrors(obj, inputs)
            %SYLVESTERERRORS SylvesterSubspace metric-orthogonal bases: same span, diagonal Gram matrix.
            C = nuga.validations.CrossRepCommon;
            k = obj.Checks;
            o = obj.transport(obj.SylvesterSpace, C.IDENTITY_FRAME, inputs.A);
            if o.SubspaceDimensions == 0
                err = 0.0;
                return;
            end
            basis = o.getBasisMatrix();
            err = 0.0;
            spectral = o.getMetricOrthogonalBasis();
            err = err + k.guard('GetMetricOrthogonalBasis span', @() C.spanMismatch(spectral, basis));
            err = err + k.guard('GetMetricOrthogonalBasis Gram', ...
                @() obj.offDiagonalGramResidual(obj.SylvesterSpace, spectral));
            mgs = o.getMetricOrthogonalBasisViaMgs();
            err = err + k.guard('GetMetricOrthogonalBasisViaMgs span', @() C.spanMismatch(mgs, basis));
            err = err + k.guard('GetMetricOrthogonalBasisViaMgs Gram', ...
                @() obj.offDiagonalGramResidual(obj.SylvesterSpace, mgs));
        end

        % -- shared driver, inputs -----------------------------------------------------------------
        function runSection(obj, title, canonical, sylvester)
            %RUNSECTION One benchmark: per trial, fresh inputs and both representations' error sums.
            %   canonical, sylvester: functions of a CrossWittSubspaceInputs returning the error sum.
            %   Prints the results and the checks above the display tolerance.
            C = nuga.validations.CrossRepCommon;
            names = {'Canonical', 'Sylvester'};
            statistics = nuga.validations.PerSpaceStatistics(names);
            worst = struct('Canonical', C.worstTable(), 'Sylvester', C.worstTable());
            for trial = 0:(obj.Trials - 1)
                try
                    inputs = obj.drawInputs(mod(trial, obj.Dimensions + 1));
                catch
                    statistics.addAll(10.0);
                    continue;
                end
                statistics.item('Canonical').add(obj.Checks.runRepresentation(canonical, inputs, worst.Canonical));
                statistics.item('Sylvester').add(obj.Checks.runRepresentation(sylvester, inputs, worst.Sylvester));
            end
            obj.printResults(title, statistics);
            C.printFlaggedChecks(obj.Out, worst, obj.DisplayTolerance);
        end

        function inputs = drawInputs(obj, grade)
            %DRAWINPUTS Draw the random inputs of one trial (blades of the given grade) from Random.
            n = obj.Dimensions;
            r = obj.Random;
            a = obj.randomBlade(grade, obj.randomWeight());
            b = obj.randomBlade(grade, obj.randomWeight());
            local = zeros(grade, 1);
            for t = 1:grade
                local(t) = 2.0 * r.nextDouble() - 1.0;
            end
            if grade >= 2
                basisA = a.getBasisMatrix();
                factor = obj.WittSpace.subspace(basisA(:, 1:grade - 1), 1.0, true);
            else
                factor = obj.WittSpace.scalar(1.0);
            end
            if grade == 0
                isotropic = obj.WittSpace.scalar(1.0);
            else
                isotropic = obj.WittSpace.basisSubspace(1:grade);
            end
            reversed = obj.reversedOrientation(a);
            scaled = a.times(-1.7);
            normalDraw = r.realVector(n);
            hyperplane = obj.WittSpace.hyperplaneFromEuclideanNormal(normalDraw, obj.randomWeight());
            ambient = r.realVector(n);
            normal = r.realVector(n);
            inSpan = a.toWorldCoordinates(local);
            mp = r.realMatrix(n, n);
            columns = r.realMatrix(n, min(n, 3));
            weight = obj.randomWeight();
            interpolation = r.nextDouble();
            index = r.next(n + 1);
            seed = r.next();
            inputs = nuga.validations.CrossWittSubspaceInputs(a, b, reversed, scaled, factor, isotropic, ...
                hyperplane, ambient, normal, local, inSpan, mp, columns, weight, interpolation, index, seed);
        end

        function s = randomBlade(obj, grade, weight)
            %RANDOMBLADE Scalar for grade 0, otherwise the blade of a random orthonormal n x grade frame.
            if grade == 0
                s = obj.WittSpace.scalar(weight);
                return;
            end
            s = obj.WittSpace.subspace(obj.Random.orthogonalMatrix(obj.Dimensions, grade), weight, true);
        end

        function w = randomWeight(obj)
            %RANDOMWEIGHT Random sign times a magnitude uniform in [0.5, 2).
            if obj.Random.next(2) == 0
                sgn = -1.0;
            else
                sgn = 1.0;
            end
            w = sgn * (0.5 + 1.5 * obj.Random.nextDouble());
        end

        function r = reversedOrientation(obj, x)
            %REVERSEDORIENTATION The blade with its first basis vector negated (the negative for a scalar).
            if x.SubspaceDimensions == 0
                r = x.negative();
                return;
            end
            basis = double(x.getBasisMatrix());
            basis(:, 1) = -basis(:, 1);
            r = obj.WittSpace.subspace(basis, double(x.Weight), true);
        end
    end

    % ============================================================== module helpers
    methods (Static, Hidden)
        function r = transport(space, c, source)
            %TRANSPORT A Witt blade in another representation: the basis through the frame, the weight unchanged.
            if source.SubspaceDimensions == 0
                r = space.scalar(double(source.Weight));
                return;
            end
            r = space.subspace(c.columnsFromWitt(source.getBasisMatrix()), double(source.Weight), true);
        end

        function r = dualBlade(space, weight, basis)
            %DUALBLADE The blade of Hodge-dual data (Python _dual_blade with the (weight, basis) tuple unpacked).
            %   A basis without columns gives the scalar of the weight.
            basis = double(basis);
            if size(basis, 2) == 0
                r = space.scalar(double(weight));
                return;
            end
            r = space.subspace(basis, double(weight), true);
        end

        function r = hodgeDualBlade(space, s)
            %HODGEDUALBLADE dualBlade(space, s.getHodgeDualData()).
            [weight, basis] = s.getHodgeDualData();
            r = nuga.validations.QuadraticSubspacesWittAccuracyEvaluator.dualBlade(space, weight, basis);
        end

        function m = coordinateSelector(n, k, zeroFirst)
            %COORDINATESELECTOR Diagonal 0/1 matrix zeroing the first k (zeroFirst) or the last k coordinates.
            m = zeros(n, n);
            for i = 1:n
                if zeroFirst
                    zeroed = i <= k;
                else
                    zeroed = i > n - k;
                end
                if zeroed
                    m(i, i) = 0.0;
                else
                    m(i, i) = 1.0;
                end
            end
        end

        function r = cgaMapReference(s)
            %CGAMAPREFERENCE Definition of mapUsingCgaMusicalIsomorphism: s for a Euclidean space, else the map of the last two rows.
            space = s.BaseSpace;
            if space.IsEuclidean
                r = s;
                return;
            end
            if ~space.IsMinkowski
                error('nuga:RuntimeError', 'not Minkowski');
            end
            n = s.SpaceDimensions;
            m = eye(n);
            m(n - 1, n - 1) = 1.25;
            m(n - 1, n) = -0.75;
            m(n, n - 1) = 0.75;
            m(n, n) = -1.25;
            r = s.mapUsing(m);
        end

        function v = cgaEoReference(s)
            %CGAEOREFERENCE Definition of getCgaVectorEoScalar: w*(b(n) - b(n-1)) for a Minkowski vector, 0 when Euclidean.
            if s.SubspaceDimensions ~= 1
                error('nuga:RuntimeError', 'not a vector');
            end
            if s.BaseSpace.IsEuclidean
                v = 0.0;
                return;
            end
            if ~s.BaseSpace.IsMinkowski
                error('nuga:RuntimeError', 'not Minkowski');
            end
            n = s.SpaceDimensions;
            b = s.getBasisMatrix();
            v = double(s.Weight) * (b(n, 1) - b(n - 1, 1));
        end

        function v = cgaEiReference(s)
            %CGAEIREFERENCE Definition of getCgaVectorEiScalar: w*(b(n) + b(n-1))/2 for a Minkowski vector, 0 when Euclidean.
            if s.SubspaceDimensions ~= 1
                error('nuga:RuntimeError', 'not a vector');
            end
            if s.BaseSpace.IsEuclidean
                v = 0.0;
                return;
            end
            if ~s.BaseSpace.IsMinkowski
                error('nuga:RuntimeError', 'not Minkowski');
            end
            n = s.SpaceDimensions;
            b = s.getBasisMatrix();
            v = double(s.Weight) * (b(n, 1) + b(n - 1, 1)) / 2.0;
        end

        function requireMinkowski(s)
            %REQUIREMINKOWSKI nuga:RuntimeError unless the blade's space is Minkowski.
            if ~s.BaseSpace.IsMinkowski
                error('nuga:RuntimeError', 'not Minkowski');
            end
        end

        function r = offDiagonalGramResidual(space, basis)
            %OFFDIAGONALGRAMRESIDUAL Frobenius norm of the off-diagonal part of B'*M*B over max(1, norm(B'*M*B)).
            gram = double(space.getMetricGramMatrix(basis));
            scale = max(1.0, norm(gram, 'fro'));
            off = gram - diag(diag(gram));
            r = norm(off, 'fro') / scale;
        end

        function r = listBits(x, y, each)
            %LISTBITS Sum of each(a, b) over paired items; 1 + the larger count when the counts differ.
            %   x, y: cell arrays of items or matrices whose columns are the items (lists of vectors).
            xs = nuga.validations.QuadraticSubspacesWittAccuracyEvaluator.listItems(x);
            ys = nuga.validations.QuadraticSubspacesWittAccuracyEvaluator.listItems(y);
            if numel(xs) ~= numel(ys)
                r = 1.0 + max(numel(xs), numel(ys));
                return;
            end
            r = 0.0;
            for t = 1:numel(xs)
                r = r + each(xs{t}, ys{t});
            end
            r = double(r);
        end

        function items = listItems(x)
            %LISTITEMS A Python list as a 1 x k cell: a cell as given, the columns of a matrix otherwise.
            if iscell(x)
                items = x(:).';
            else
                items = num2cell(double(x), 1);
                if size(x, 2) == 0
                    items = cell(1, 0);
                end
            end
        end

        function ops = operators()
            %OPERATORS Operator forms (C# SubspaceOperators<T>): containers.Map name -> function handle.
            %   MATLAB dispatches on the runtime type, so one table serves every class.
            ops = containers.Map('KeyType', 'char', 'ValueType', 'any');
            ops('+x') = @(x) +x;
            ops('-x') = @(x) -x;
            ops('x + y') = @(x, y) x + y;
            ops('x - y') = @(x, y) x - y;
            ops('x + s') = @(x, s) x + s;
            ops('s + x') = @(s, x) s + x;
            ops('x - s') = @(x, s) x - s;
            ops('s - x') = @(s, x) s - x;
            ops('x + v') = @(x, v) x + v;
            ops('v + x') = @(v, x) v + x;
            ops('x - v') = @(x, v) x - v;
            ops('v - x') = @(v, x) v - x;
            ops('s * x') = @(s, x) s * x;
            ops('x * s') = @(x, s) x * s;
            ops('x / s') = @(x, s) x / s;
        end

        function r = applyOperator(name, varargin)
            %APPLYOPERATOR operators()(name)(args...): apply one operator form.
            ops = nuga.validations.QuadraticSubspacesWittAccuracyEvaluator.operators();
            f = ops(name);
            r = f(varargin{:});
        end

        function g = rng(seed)
            %RNG The random source passed to a library draw (Python oracle_common.rng, C# new Random(seed)).
            g = nuga.validations.CsRandom(seed).Generator;
        end

        function r = secondOutput(fn)
            %SECONDOUTPUT The second output of fn() (Python result[1] of a tuple-returning call).
            [~, r] = fn();
        end

        function v = scalingFactorOf(fn)
            %SCALINGFACTOROF ScalingFactor of the similitude returned second by fn() (alignWithBasis / alignWithSubspace).
            [~, similitude] = fn();
            v = similitude.ScalingFactor;
        end

        function r = entryMismatches(o, w, n, kk)
            %ENTRYMISMATCHES Number of basis entries (r, col), r <= n, col <= kk, with o(r, col) ~= w(r, col).
            bo = o.getBasisMatrix();
            bw = w.getBasisMatrix();
            r = 0.0;
            for row = 1:n
                for col = 1:kk
                    if bo(row, col) ~= bw(row, col)
                        r = r + 1.0;
                    end
                end
            end
        end
    end
end
