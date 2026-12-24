classdef QuadraticSubspacesEuclideanAccuracyEvaluator < nuga.validations.CrossRepresentationEvaluatorBase
    %QUADRATICSUBSPACESEUCLIDEANACCURACYEVALUATOR EuclideanSubspace (reference) vs CanonicalSubspace / SylvesterSubspace / WittSubspace.
    %   Port of validations/quadratic_subspaces_euclidean.py (C#
    %   Validations/Subspaces/QuadraticSubspacesEuclideanAccuracyEvaluator.cs). Cross-representation
    %   accuracy evaluator for the Euclidean metric on the subspace (blade) classes over the
    %   Euclidean space of each representation. All four carry M = I, so every subspace
    %   computation must agree: bit for bit where the library delegates to the shared Grassmann
    %   kernel, otherwise within rounding of the Euclidean class. Each benchmark builds a blade
    %   identically in the four spaces and compares one computation of the Canonical, Sylvester
    %   and Witt classes against the Euclidean class: bit-level where the kernel is shared, by
    %   dimension, weight and span otherwise, and by decision for predicates.
    %
    %   e = nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator(n, trials, seed);
    %   e.runFullBenchmark();                      % results in e.Results
    %   list = nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.runFullBenchmarks(trials, seed, minDims, maxDims);
    %   [bad, list] = nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.runCrossSubspacesEuclidean(minDims, maxDims, trials, seed);
    %
    %   Porting notes
    %   - Python skips the C# rows without a Python counterpart (ToVGa*, ToVectorNd,
    %     ToVector2D/3D/4D, ToVectorCopyToArray1D); so does this port. new Random(seed) for
    %     RandomizeBasis is a fresh nuga.validations.CsRandom(seed).Generator on both sides.
    %   - The module constant REPRESENTATION_NAMES is a Constant; the module functions
    %     _random_frame, _subspace_mismatch, _subspace_bits, _det_value, _det_value_inverse,
    %     _enumerable_deviation and _same are Static, Hidden methods (randomFrame, ...).
    %   - named_others is the property NamedOthers, a 1 x 3 struct array (Name, Space).
    %   - Each benchmark's measure closure is a Hidden method <benchmark>Errors(space, x) whose
    %     struct x carries the trial inputs; measureAll (Python _measure_all) calls it for the
    %     three representations inside the trial's try block.
    %   - Subspace sequences: len(blade) is SubspaceDimensions, blade[0, 0] / blade[0] /
    %     list(blade)[0] read BasisMatrix(1, 1) / BasisMatrix(:, 1); str(blade) is toString().
    %     Lists of blades are cell arrays; dictionaries of blade terms are struct arrays
    %     (Indices, Value) compared by index set. Indices are 1-based (basisVector(1)).
    %
    %   Python behaviour kept as is
    %   - A trial that throws adds 10 to every representation, after the values the earlier
    %     representations already added in that trial.
    %   - The weight-algebra scale is drawn once, before the trials.
    %   - The factory benchmark checks the from* factories for Canonical and Witt only (Sylvester
    %     gets the operator checks alone).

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
        function obj = QuadraticSubspacesEuclideanAccuracyEvaluator(dimensions, trials, seed)
            %QUADRATICSUBSPACESEUCLIDEANACCURACYEVALUATOR QuadraticSubspacesEuclideanAccuracyEvaluator(dimensions, trials = 1000, seed = 42).
            if nargin < 2 || isempty(trials), trials = 1000; end
            if nargin < 3 || isempty(seed), seed = 42; end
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
                e = nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator(n, trials, seed);
                e.runFullBenchmark();
                evaluators{end + 1} = e; %#ok<AGROW>
            end
        end

        function [bad, evaluators] = runCrossSubspacesEuclidean(minDimensions, maxDimensions, trials, seed)
            %RUNCROSSSUBSPACESEUCLIDEAN The "cross-subspaces-euclidean" command-line suite (validations/__main__.py, _oracle).
            %   runCrossSubspacesEuclidean(minDimensions = 2, maxDimensions = 8, trials = 1000, seed = 42):
            %   runs runFullBenchmarks over [minDimensions, maxDimensions], returns the number of
            %   failing result lines and prints "cross-subspaces-euclidean: <bad> unexpected failures".
            if nargin < 1 || isempty(minDimensions), minDimensions = 2; end
            if nargin < 2 || isempty(maxDimensions), maxDimensions = 8; end
            if nargin < 3 || isempty(trials), trials = 1000; end
            if nargin < 4 || isempty(seed), seed = 42; end
            evaluators = nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.runFullBenchmarks( ...
                trials, seed, minDimensions, maxDimensions);
            bad = 0;
            for k = 1:numel(evaluators)
                bad = bad + numel(evaluators{k}.failures());
            end
            fprintf('cross-subspaces-euclidean: %d unexpected failures\n', bad);
        end
    end

    methods
        function runFullBenchmark(obj)
            %RUNFULLBENCHMARK Run the thirteen benchmarks (results in Results; Python returns None).
            obj.Out(sprintf(['--- Accuracy Benchmark: Euclidean Metric Cross-Representation, Subspaces (dim=%d) ' ...
                'over %d trials ---'], obj.Dimensions, obj.Trials));
            obj.Out('    EuclideanSubspace vs CanonicalSubspace / SylvesterSubspace / WittSubspace');
            obj.Out('');
            obj.runConstructionStateBenchmark();
            obj.runSpanPredicateBenchmark();
            obj.runWeightAlgebraBenchmark();
            obj.runDualBenchmark();
            obj.runProductBenchmark();
            obj.runProjectionReflectionBenchmark();
            obj.runJoinFactorBenchmark();
            obj.runAngleDistanceBenchmark();
            obj.runLinearMapBenchmark();
            obj.runDecomposeInterpolateBenchmark();
            obj.runAlignmentBenchmark();
            obj.runExportRandomBenchmark();
            obj.runFactoryOperatorBenchmark();
        end

        % ------------------------------------------------ 1. construction state

        function runConstructionStateBenchmark(obj)
            %RUNCONSTRUCTIONSTATEBENCHMARK State, flags, Gram data, norms and pseudoscalar data of a blade.
            F = @nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.randomFrame;
            stats = obj.stats();
            n = obj.Dimensions;
            r = obj.Random;
            grade = 1 + double(n > 2);
            others = obj.NamedOthers;
            for trial = 1:obj.Trials
                try
                    basis = F(r, n, grade);
                    otherBasis = F(r, n, grade);
                    weight = 1.5 + r.nextDouble();
                    otherWeight = -1.0 - r.nextDouble();
                    unitWeight = 0.5 + 1.5 * r.nextDouble();
                    pseudoscalarBasis = F(r, n, n);
                    for k = 1:numel(others)
                        stats.item(others(k).Name).add(obj.constructionStateErrors(others(k).Space, basis, ...
                            otherBasis, weight, otherWeight, unitWeight, pseudoscalarBasis, grade));
                    end
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Construction State & Gram Data vs Euclidean (bit mismatches + deviations + flags)', stats);
        end

        function err = constructionStateErrors(obj, space, basis, otherBasis, weight, otherWeight, unitWeight, ...
                pseudoscalarBasis, grade)
            %CONSTRUCTIONSTATEERRORS One blade of space vs the Euclidean blade: state, flags, Gram data, norms.
            C = nuga.validations.CrossRepCommon;
            M = nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.moduleFunctions();
            e = obj.EuclideanSpace;
            blade = space.subspace(basis, weight);
            expected = e.subspace(basis, weight);
            cross = space.subspace(otherBasis, otherWeight);
            expectedCross = e.subspace(otherBasis, otherWeight);
            err = 0.0;
            err = err + M.subspaceBits(blade, expected);
            attrs = {'SpaceDimensions', 'DualSubspaceDimensions', 'Grade', 'Weight', 'AbsWeight'};
            for a = 1:numel(attrs)
                err = err + M.same(blade.(attrs{a}), expected.(attrs{a}));
            end
            err = err + M.same(blade.SubspaceDimensions, expected.SubspaceDimensions);     % Python len()

            err = err + M.same(blade.isValid(), expected.isValid());
            err = err + M.same(blade.isValid(1e-9), expected.isValid(1e-9));
            predicates = {'isZero', 'isNearUnitWeight', 'isNearZero', 'isScalar', 'isVector', 'isBivector', ...
                'isTrivector'};
            for p = 1:numel(predicates)
                err = err + M.same(blade.(predicates{p})(), expected.(predicates{p})());
            end
            err = err + M.same(blade.isNearZero(1e-12), expected.isNearZero(1e-12));
            err = err + M.same(blade.isOfGrade(grade), expected.isOfGrade(grade));

            grams = {'MetricGramMatrix', 'WeightedMetricGramMatrix', 'MetricGramPseudoInverse', ...
                'MetricInverseSquareRoot'};
            for g = 1:numel(grams)
                err = err + C.bitMismatches(blade.(grams{g}), expected.(grams{g}));
            end
            err = err + C.bitMismatches(blade.getReciprocalBasis(), expected.getReciprocalBasis());
            err = err + M.same(blade.MetricGramRank, expected.MetricGramRank);

            det = blade.MetricGramMatrixDeterminant;
            expectedDet = expected.MetricGramMatrixDeterminant;
            err = err + abs(M.detValue(det) - M.detValue(expectedDet));
            err = err + abs(M.detValueInverse(det) - M.detValueInverse(expectedDet));
            err = err + abs(double(det(2)) - double(expectedDet(2)));
            err = err + M.same(det(1) == 0, expectedDet(1) == 0);
            err = err + M.same(det(1) > 0, expectedDet(1) > 0);

            err = err + abs(blade.metricVolume() - expected.metricVolume());
            norms = {'hermitianNormSquared', 'hermitianNorm', 'magnitudeSquared', 'squared', 'magnitude'};
            for k = 1:numel(norms)
                err = err + C.relativeDeviation(blade.(norms{k})(), expected.(norms{k})());
            end
            err = err + C.relativeDeviation(blade.innerProduct(blade), expected.innerProduct(expected));
            err = err + C.relativeDeviation(blade.innerProduct(cross), expected.innerProduct(expectedCross));

            full = space.subspace(pseudoscalarBasis, unitWeight);
            expectedFull = e.subspace(pseudoscalarBasis, unitWeight);
            err = err + M.subspaceBits(full, expectedFull);
            o = full.pseudoscalarOrientation();
            eo = expectedFull.pseudoscalarOrientation();
            err = err + M.same(o == 0, eo == 0);
            err = err + M.same(o > 0, eo > 0);
            err = err + abs(full.pseudoscalarScalingFactor() - expectedFull.pseudoscalarScalingFactor());
        end

        % --------------------------------------------------- 2. span predicates

        function runSpanPredicateBenchmark(obj)
            %RUNSPANPREDICATEBENCHMARK Span, orientation, containment and orthogonality predicates.
            C = nuga.validations.CrossRepCommon;
            F = @nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.randomFrame;
            stats = obj.stats();
            n = obj.Dimensions;
            r = obj.Random;
            for trial = 1:obj.Trials
                try
                    grade = 1 + r.next(max(1, min(n, 3)));
                    x = struct();
                    x.Basis = F(r, n, grade);
                    x.SameSpanFrame = x.Basis * C.referenceExp(0.3 * C.randomSkew(r, grade, 0.1));
                    x.Independent = F(r, n, grade);
                    x.Outside = r.realVector(n);
                    x.Weight = 0.5 + 1.5 * r.nextDouble();
                    x.Ow = x.Weight * 0.5 + 0.5;
                    obj.measureAll(stats, @(space) obj.spanPredicateErrors(space, x));
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Span & Orientation Predicates vs Euclidean (disagreements + scale deviations)', stats);
        end

        function err = spanPredicateErrors(obj, space, x)
            %SPANPREDICATEERRORS The span-predicate measure of one representation (inputs in x).
            S = @nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.same;
            rd = @nuga.validations.CrossRepCommon.relativeDeviation;
            e = obj.EuclideanSpace;
            blade = space.subspace(x.Basis, x.Weight);
            rotated = space.subspace(x.SameSpanFrame, x.Weight);
            other = space.subspace(x.Independent, x.Ow);
            eb = e.subspace(x.Basis, x.Weight);
            er = e.subspace(x.SameSpanFrame, x.Weight);
            eo = e.subspace(x.Independent, x.Ow);
            err = 0.0;
            err = err + S(blade.isSameSpan(rotated), eb.isSameSpan(er));
            err = err + S(blade.isSameSpan(other), eb.isSameSpan(eo));
            err = err + S(blade.isSameOrientedSpan(rotated), eb.isSameOrientedSpan(er));
            err = err + S(blade.isSameOrientedSpan(other), eb.isSameOrientedSpan(eo));
            err = err + S(blade.isSameSubspace(rotated), eb.isSameSubspace(er));
            err = err + S(blade.isSameSubspace(other), eb.isSameSubspace(eo));
            err = err + S(blade.isNegativeSubspace(blade.negative()), eb.isNegativeSubspace(eb.negative()));
            err = err + S(blade.isSameUnorientedSubspace(rotated), eb.isSameUnorientedSubspace(er));
            err = err + rd(blade.getRelativeScale(rotated), eb.getRelativeScale(er));
            err = err + rd(blade.getRelativeScale(other.times(2.0)), eb.getRelativeScale(eo.times(2.0)));
            err = err + S(blade.containsVector(x.Basis(:, 1)), eb.containsVector(x.Basis(:, 1)));
            err = err + S(blade.containsVector(x.Outside), eb.containsVector(x.Outside));
            err = err + S(blade.contains(other), eb.contains(eo));
            err = err + S(blade.contains(rotated), eb.contains(er));
            err = err + S(blade.isOrthogonalTo(other), eb.isOrthogonalTo(eo));
            err = err + S(blade.isIsoclinicTo(rotated), eb.isIsoclinicTo(er));
            err = err + S(blade.isNull(), eb.isNull());
        end

        % ---------------------------------------------------- 3. weight algebra

        function runWeightAlgebraBenchmark(obj)
            %RUNWEIGHTALGEBRABENCHMARK Weight changes, involutions, inverses and same-grade sums.
            F = @nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.randomFrame;
            stats = obj.stats();
            n = obj.Dimensions;
            r = obj.Random;
            columns = min(2, n);
            scale = 0.5 + 1.5 * r.nextDouble();
            for trial = 1:obj.Trials
                try
                    x = struct();
                    x.Basis = F(r, n, columns);
                    x.ParallelBasis = x.Basis;      % Python np.array(basis): a copy
                    x.Vector = r.realVector(n);
                    x.Weight = 0.5 + 1.5 * r.nextDouble();
                    x.Pw = x.Weight * 0.5 + 0.25;
                    x.Scale = scale;
                    obj.measureAll(stats, @(space) obj.weightAlgebraErrors(space, x));
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Weight Algebra & Involutions vs Euclidean (dimensions / weight / span)', stats);
        end

        function err = weightAlgebraErrors(obj, space, x)
            %WEIGHTALGEBRAERRORS The weight-algebra measure of one representation (inputs in x).
            sm = @nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.subspaceMismatch;
            e = obj.EuclideanSpace;
            scale = x.Scale;
            blade = space.subspace(x.Basis, x.Weight);
            parallel = space.subspace(x.ParallelBasis, x.Pw);
            sb = space.scalar(x.Weight);
            vb = space.vector(x.Vector, x.Weight);
            eb = e.subspace(x.Basis, x.Weight);
            ep = e.subspace(x.ParallelBasis, x.Pw);
            es = e.scalar(x.Weight);
            ev = e.vector(x.Vector, x.Weight);
            err = 0.0;
            names = {'withWeight', 'withScaledWeight', 'times', 'divide'};
            for k = 1:numel(names)
                err = err + sm(blade.(names{k})(scale), eb.(names{k})(scale));
            end
            names = {'clone', 'negative', 'divideByMagnitude', 'divideByMagnitudeSquared'};
            for k = 1:numel(names)
                err = err + sm(blade.(names{k})(), eb.(names{k})());
            end
            names = {'gaReverse', 'gaGradeInvolution', 'gaCliffordConjugate', 'gaHermitianConjugate', ...
                'gaInverse', 'gaHermitianInverse'};
            for k = 1:numel(names)
                err = err + sm(blade.(names{k})(), eb.(names{k})());
                err = err + sm(blade.(names{k})(scale), eb.(names{k})(scale));
            end
            err = err + sm(blade.getReciprocalSubspace(), eb.getReciprocalSubspace());
            err = err + sm(sb.gaOp(blade), es.gaOp(eb));
            err = err + sm(blade.gaOp(sb), eb.gaOp(es));
            err = err + sm(sb.addScalarSubspace(scale), es.addScalarSubspace(scale));
            err = err + sm(sb.subtractScalarSubspace(scale), es.subtractScalarSubspace(scale));
            err = err + sm(vb.addVectorSubspace(x.Vector), ev.addVectorSubspace(x.Vector));
            err = err + sm(vb.subtractVectorSubspace(x.Vector), ev.subtractVectorSubspace(x.Vector));
            err = err + sm(blade.addSubspace(parallel), eb.addSubspace(ep));
            err = err + sm(blade.subtractSubspace(parallel), eb.subtractSubspace(ep));
        end

        % ---------------------------------------------------------------- 4. duals

        function runDualBenchmark(obj)
            %RUNDUALBENCHMARK Duals, Hodge data, hyperplane normals, exponentials and basis access, grade 0 .. n.
            F = @nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.randomFrame;
            stats = obj.stats();
            n = obj.Dimensions;
            r = obj.Random;
            for trial = 0:obj.Trials - 1
                try
                    grade = mod(trial, n + 1);
                    x = struct();
                    x.Basis = F(r, n, min(grade, n));
                    x.Weight = 0.5 + 1.5 * r.nextDouble();
                    x.Scale = 0.5 + 1.5 * r.nextDouble();
                    obj.measureAll(stats, @(space) obj.dualErrors(space, x));
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Duals & Hodge Data vs Euclidean (subspace mismatches + deviations)', stats);
        end

        function err = dualErrors(obj, space, x)
            %DUALERRORS The dual measure of one representation (inputs in x).
            C = nuga.validations.CrossRepCommon;
            M = nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.moduleFunctions();
            sm = @nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.subspaceMismatch;
            e = obj.EuclideanSpace;
            n = obj.Dimensions;
            blade = space.subspace(x.Basis, x.Weight);
            eb = e.subspace(x.Basis, x.Weight);
            err = 0.0;
            names = {'gaUndual', 'gaDual', 'hodgeDual', 'hodgeUndual', 'complement'};
            for k = 1:numel(names)
                err = err + sm(blade.(names{k})(), eb.(names{k})());
            end
            for k = 1:numel(names)
                err = err + sm(blade.(names{k})(x.Scale), eb.(names{k})(x.Scale));
            end
            [dualWeight, dualBasis] = blade.getHodgeDualData();
            [expectedWeight, expectedBasis] = eb.getHodgeDualData();
            err = err + C.relativeDeviation(double(dualWeight), double(expectedWeight));
            err = err + sm(space.subspace(dualBasis, dualWeight, true), e.subspace(expectedBasis, expectedWeight, true));
            if blade.SubspaceDimensions == n - 1
                err = err + C.relativeDeviation(blade.getEuclideanOrientedHyperplaneNormal(), ...
                    eb.getEuclideanOrientedHyperplaneNormal());
            end
            if blade.SubspaceDimensions == 2
                [scalarPart, bladePart] = blade.gaExp();
                [es, ebp] = eb.gaExp();
                err = err + C.relativeDeviation(double(scalarPart), double(es));
                err = err + sm(bladePart, ebp);
            end
            if blade.SubspaceDimensions > 0
                err = err + M.same(blade.BasisMatrix(1, 1), eb.BasisMatrix(1, 1));          % blade[0, 0]
                err = err + C.bitMismatches(blade.BasisMatrix(:, 1), eb.BasisMatrix(:, 1));  % blade[0]
                err = err + C.bitMismatches(blade.basisVector(1), eb.basisVector(1));
                err = err + C.bitMismatches(blade.BasisMatrix(:, 1), eb.BasisMatrix(:, 1));  % list(blade)[0]
                bs = blade.basisVectorsAsSubspaces();
                ebs = eb.basisVectorsAsSubspaces();
                err = err + sm(bs{1}, ebs{1});
                ss = blade.spanningVectorsAsSubspaces();
                ess = eb.spanningVectorsAsSubspaces();
                err = err + sm(ss{1}, ess{1});
                err = err + C.bitMismatches(blade.basisVectors(), eb.basisVectors());
                err = err + C.bitMismatches(blade.spanningVectors(), eb.spanningVectors());
            end
        end

        % ------------------------------------------------------------- 5. products

        function runProductBenchmark(obj)
            %RUNPRODUCTBENCHMARK Outer, scalar, contraction and fat-dot products, vector contractions, volume factors.
            C = nuga.validations.CrossRepCommon;
            F = @nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.randomFrame;
            stats = obj.stats();
            n = obj.Dimensions;
            r = obj.Random;
            for trial = 1:obj.Trials
                try
                    x = struct();
                    x.GradeA = 1 + r.next(max(1, n));
                    x.GradeB = 1 + r.next(max(1, n));
                    x.BasisA = F(r, n, x.GradeA);
                    x.BasisB = F(r, n, x.GradeB);
                    x.Vector = r.realVector(n);
                    inside = x.BasisA * F(r, x.GradeA, 1);
                    x.Inside = inside(:, 1);
                    x.Weight = 0.5 + 1.5 * r.nextDouble();
                    x.OtherWeight = 0.25 + 0.5 * r.nextDouble();
                    x.Rotation = C.referenceExp(0.2 * C.randomSkew(r, n, 0.1));
                    x.ExtraBasis = F(r, n, 1);
                    obj.measureAll(stats, @(space) obj.productErrors(space, x));
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Products & Contractions vs Euclidean (subspace mismatches + deviations)', stats);
        end

        function err = productErrors(obj, space, x)
            %PRODUCTERRORS The product measure of one representation (inputs in x).
            rd = @nuga.validations.CrossRepCommon.relativeDeviation;
            sm = @nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.subspaceMismatch;
            e = obj.EuclideanSpace;
            n = obj.Dimensions;
            a = space.subspace(x.BasisA, x.Weight);
            b = space.subspace(x.BasisB, x.OtherWeight);
            ea = e.subspace(x.BasisA, x.Weight);
            eb = e.subspace(x.BasisB, x.OtherWeight);
            err = 0.0;
            if x.GradeA + x.GradeB <= n
                err = err + sm(a.gaOp(b), ea.gaOp(eb));
                err = err + sm(a.directSum(b), ea.directSum(eb));
                if x.GradeA + x.GradeB < n
                    c = space.subspace(x.ExtraBasis, 1.0);
                    ec = e.subspace(x.ExtraBasis, 1.0);
                    err = err + sm(a.directSum(b, c), ea.directSum(eb, ec));
                end
            end
            names = {'gaSp', 'gaLcp', 'gaRcp', 'gaFdp', 'leftContraction', 'rightContraction'};
            for k = 1:numel(names)
                err = err + sm(a.(names{k})(b), ea.(names{k})(eb));
            end
            vs = {x.Inside, x.Vector};
            for k = 1:numel(vs)
                err = err + sm(a.vectorLeftContraction(vs{k}), ea.vectorLeftContraction(vs{k}));
                err = err + sm(a.vectorRightContraction(vs{k}), ea.vectorRightContraction(vs{k}));
            end
            ra = a.mapUsing(x.Rotation);
            era = ea.mapUsing(x.Rotation);
            err = err + rd(a.getVolumeContractionFactor(ra), ea.getVolumeContractionFactor(era));
            err = err + rd(a.getEffectiveVolumeContractionFactor(ra), ea.getEffectiveVolumeContractionFactor(era));
        end

        % --------------------------------------------- 6. projections, reflections

        function runProjectionReflectionBenchmark(obj)
            %RUNPROJECTIONREFLECTIONBENCHMARK Projections, rejections, reflections and the OPNS/IPNS reflections.
            F = @nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.randomFrame;
            stats = obj.stats();
            n = obj.Dimensions;
            r = obj.Random;
            columns = min(n, 2);
            for trial = 1:obj.Trials
                try
                    x = struct();
                    x.Basis = F(r, n, columns);
                    x.SameGrade = F(r, n, columns);
                    x.Normal = r.realVector(n);
                    x.Vector = r.realVector(n);
                    inside = x.Basis * F(r, columns, 1);
                    x.Inside = inside(:, 1);
                    x.Targets = r.realMatrix(n, min(n, 3));
                    x.Weight = 0.5 + 1.5 * r.nextDouble();
                    obj.measureAll(stats, @(space) obj.projectionReflectionErrors(space, x));
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Projections & Reflections vs Euclidean (deviations + subspace mismatches)', stats);
        end

        function err = projectionReflectionErrors(obj, space, x)
            %PROJECTIONREFLECTIONERRORS The projection/reflection measure of one representation (inputs in x).
            rd = @nuga.validations.CrossRepCommon.relativeDeviation;
            sm = @nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.subspaceMismatch;
            e = obj.EuclideanSpace;
            blade = space.subspace(x.Basis, x.Weight);
            other = space.subspace(x.SameGrade, 1.0);
            eb = e.subspace(x.Basis, x.Weight);
            eo = e.subspace(x.SameGrade, 1.0);
            err = 0.0;
            err = err + rd(blade.projectVector(x.Vector), eb.projectVector(x.Vector));
            err = err + rd(blade.projectVector(x.Inside), eb.projectVector(x.Inside));
            err = err + rd(blade.projectColumnVectors(x.Targets), eb.projectColumnVectors(x.Targets));
            err = err + rd(blade.rejectVector(x.Vector), eb.rejectVector(x.Vector));
            err = err + sm(blade.projectSubspace(other), eb.projectSubspace(eo));
            err = err + sm(blade.rejectSubspace(other), eb.rejectSubspace(eo));
            err = err + rd(blade.getProjectionMatrix(), eb.getProjectionMatrix());
            err = err + rd(blade.getReflectionMatrix(), eb.getReflectionMatrix());
            err = err + rd(blade.reflectVector(x.Vector), eb.reflectVector(x.Vector));
            err = err + rd(blade.reflectColumnVectors(x.Targets), eb.reflectColumnVectors(x.Targets));
            names = {'reflectSubspace', 'reflectInSubspace', 'opnsReflectInOpnsSubspace', ...
                'opnsReflectInIpnsSubspace', 'ipnsReflectInOpnsSubspace', 'ipnsReflectInIpnsSubspace'};
            for k = 1:numel(names)
                err = err + sm(blade.(names{k})(other), eb.(names{k})(eo));
            end
            err = err + sm(blade.reflectInHyperPlane(x.Normal), eb.reflectInHyperPlane(x.Normal));
            err = err + sm(blade.projectOnHyperPlane(x.Normal), eb.projectOnHyperPlane(x.Normal));
        end

        % ----------------------------------------------------- 7. joins, factoring

        function runJoinFactorBenchmark(obj)
            %RUNJOINFACTORBENCHMARK Join, meet and related set operations, factoring, coordinates, basis randomization.
            F = @nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.randomFrame;
            stats = obj.stats();
            n = obj.Dimensions;
            r = obj.Random;
            columns = min(2, n);
            for trial = 1:obj.Trials
                try
                    shared = F(r, n, 1);
                    restA = F(r, n, max(0, columns - 1));
                    restB = F(r, n, max(0, columns - 1));
                    x = struct();
                    x.Columns = columns;
                    x.BasisA = [shared, restA];
                    x.BasisB = [shared, restB];
                    x.FactorVector = x.BasisA(:, 1);
                    inside = x.BasisA * F(r, columns, 1);
                    x.Inside = inside(:, 1);
                    x.Outside = r.realVector(n);
                    x.Weight = 0.5 + 1.5 * r.nextDouble();
                    obj.measureAll(stats, @(space) obj.joinFactorErrors(space, x));
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Joins, Meets & Factoring vs Euclidean (subspace mismatches + deviations)', stats);
        end

        function err = joinFactorErrors(obj, space, x)
            %JOINFACTORERRORS The join/factor measure of one representation (inputs in x).
            rd = @nuga.validations.CrossRepCommon.relativeDeviation;
            M = nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.moduleFunctions();
            sm = @nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.subspaceMismatch;
            g = @nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.rngFor;
            e = obj.EuclideanSpace;
            n = obj.Dimensions;
            a = space.subspace(x.BasisA, x.Weight);
            b = space.subspace(x.BasisB, 1.0);
            factor = space.vector(x.FactorVector);
            ea = e.subspace(x.BasisA, x.Weight);
            eb = e.subspace(x.BasisB, 1.0);
            ef = e.vector(x.FactorVector);
            err = 0.0;
            names = {'join', 'union', 'meet', 'intersection', 'symmetricDifference'};
            for k = 1:numel(names)
                err = err + sm(a.(names{k})(b), ea.(names{k})(eb));
            end
            err = err + sm(a.factorOut(factor), ea.factorOut(ef));
            if x.Columns > 1
                err = err + sm(a.factorOutVector(x.Inside), ea.factorOutVector(x.Inside));
            end
            err = err + sm(a.factorOutProjectionOfVector(x.Inside), ea.factorOutProjectionOfVector(x.Inside));
            err = err + sm(a.inverseProjectionOfVector(x.Inside), ea.inverseProjectionOfVector(x.Inside));
            err = err + rd(a.toLocalCoordinates(x.Outside), ea.toLocalCoordinates(x.Outside));
            err = err + rd(a.toWorldCoordinates(a.toLocalCoordinates(x.Outside)), ...
                ea.toWorldCoordinates(ea.toLocalCoordinates(x.Outside)));
            err = err + sm(a.filterBasisVectors(@(v) norm(v) > 0.5), ea.filterBasisVectors(@(v) norm(v) > 0.5));
            err = err + M.subspaceBits(a.randomizeBasis(g(2024 + n), true), ea.randomizeBasis(g(2024 + n), true));
            err = err + M.subspaceBits(a.randomizeBasis(g(2025 + n)), ea.randomizeBasis(g(2025 + n)));
        end

        % ------------------------------------------------- 8. angles and distances

        function runAngleDistanceBenchmark(obj)
            %RUNANGLEDISTANCEBENCHMARK Principal angles, gap / geodesic / chordal / blade distances, Frechet variance.
            C = nuga.validations.CrossRepCommon;
            F = @nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.randomFrame;
            stats = obj.stats();
            n = obj.Dimensions;
            r = obj.Random;
            columns = min(2, n);
            for trial = 1:obj.Trials
                try
                    x = struct();
                    x.BasisA = F(r, n, columns);
                    x.BasisB = F(r, n, columns);
                    rotation = C.referenceExp(0.05 * C.randomSkew(r, n, 0.1));
                    x.RotatedBasis = rotation * x.BasisA;
                    x.Weight = 0.5 + 1.5 * r.nextDouble();
                    obj.measureAll(stats, @(space) obj.angleDistanceErrors(space, x));
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Principal Angles & Distances vs Euclidean (relative deviations)', stats);
        end

        function err = angleDistanceErrors(obj, space, x)
            %ANGLEDISTANCEERRORS The angle/distance measure of one representation (inputs in x).
            rd = @nuga.validations.CrossRepCommon.relativeDeviation;
            ed = @nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.enumerableDeviation;
            e = obj.EuclideanSpace;
            a = space.subspace(x.BasisA, x.Weight);
            b = space.subspace(x.BasisB, 1.0);
            rot = space.subspace(x.RotatedBasis, 1.0);
            ea = e.subspace(x.BasisA, x.Weight);
            eb = e.subspace(x.BasisB, 1.0);
            er = e.subspace(x.RotatedBasis, 1.0);
            err = 0.0;
            err = err + ed(a.getPrincipalAngles(b), ea.getPrincipalAngles(eb));
            err = err + ed(a.getPrincipalAngles(rot), ea.getPrincipalAngles(er));
            err = err + rd(a.getGapDistance(b), ea.getGapDistance(eb));
            err = err + rd(a.getGapDistance(rot), ea.getGapDistance(er));
            names = {'getGeodesicDistance', 'getChordalDistance', 'getBladeDistance', 'getVolumeOverlap'};
            for k = 1:numel(names)
                err = err + rd(a.(names{k})(b), ea.(names{k})(eb));
            end
            err = err + rd(a.getFrechetVariance({a, b, rot}), ea.getFrechetVariance({ea, eb, er}));
        end

        % ----------------------------------------------------------- 9. linear maps

        function result = referenceReflectionProduct(obj, normals)
            %REFERENCEREFLECTIONPRODUCT Product of the Euclidean reflections of the columns, left to right (Python _reference_reflection_product).
            n = obj.Dimensions;
            result = eye(n);
            for c = 1:size(normals, 2)
                v = normals(:, c);
                result = result * (eye(n) - (2.0 / (v.' * v)) * (v * v.'));
            end
        end

        function runLinearMapBenchmark(obj)
            %RUNLINEARMAPBENCHMARK Linear images, the CGA musical isomorphism, row zeroing and metric cross products.
            C = nuga.validations.CrossRepCommon;
            F = @nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.randomFrame;
            stats = obj.stats();
            n = obj.Dimensions;
            r = obj.Random;
            columns = min(2, n);
            for trial = 1:obj.Trials
                try
                    x = struct();
                    x.Basis = F(r, n, columns);
                    x.Target = F(r, n, columns);
                    x.Rotor = C.referenceExp(0.3 * C.randomSkew(r, n, 0.5));
                    x.Improper = obj.referenceReflectionProduct(r.realMatrix(n, min(n, 3)));
                    x.Dense = r.realMatrix(n, n);
                    x.Vector = r.realVector(n);
                    x.K = 1 + floor(n / 2);
                    x.Weight = 0.5 + 1.5 * r.nextDouble();
                    obj.measureAll(stats, @(space) obj.linearMapErrors(space, x));
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Linear Maps & Basis Manipulation vs Euclidean (subspace mismatches + deviations)', stats);
        end

        function err = linearMapErrors(obj, space, x)
            %LINEARMAPERRORS The linear-map measure of one representation (inputs in x).
            rd = @nuga.validations.CrossRepCommon.relativeDeviation;
            sm = @nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.subspaceMismatch;
            e = obj.EuclideanSpace;
            blade = space.subspace(x.Basis, x.Weight);
            other = space.subspace(x.Target, 1.0);
            eb = e.subspace(x.Basis, x.Weight);
            eo = e.subspace(x.Target, 1.0);
            err = 0.0;
            maps = {x.Rotor, x.Improper, x.Dense};
            for k = 1:numel(maps)
                err = err + sm(blade.mapUsing(maps{k}), eb.mapUsing(maps{k}));
            end
            err = err + sm(blade.mapUsingCgaMusicalIsomorphism(), eb.mapUsingCgaMusicalIsomorphism());
            for kk = [1, x.K]
                err = err + sm(blade.zeroOutFirstRows(kk), eb.zeroOutFirstRows(kk));
                err = err + sm(blade.zeroOutLastRows(kk), eb.zeroOutLastRows(kk));
            end
            err = err + rd(blade.getMetricCrossMatrix(x.Target), eb.getMetricCrossMatrix(x.Target));
            err = err + rd(blade.getMetricCrossVector(x.Vector), eb.getMetricCrossVector(x.Vector));
            err = err + rd(blade.getCrossGramMatrix(other), eb.getCrossGramMatrix(eo));
        end

        % ---------------------------------------- 10. decompose, slerp, Karcher mean

        function runDecomposeInterpolateBenchmark(obj)
            %RUNDECOMPOSEINTERPOLATEBENCHMARK Decompose, slerp, Karcher mean and constrained least squares.
            F = @nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.randomFrame;
            stats = obj.stats();
            n = obj.Dimensions;
            r = obj.Random;
            columns = min(2, n);
            rows = n + 3;
            for trial = 1:obj.Trials
                try
                    x = struct();
                    x.BasisA = F(r, n, columns);
                    x.BasisB = F(r, n, max(0, n - columns));
                    x.Vector = r.realVector(n);
                    x.TargetBasis = F(r, n, columns);
                    x.TargetWeight = 0.5 + 1.5 * r.nextDouble();
                    x.T = 0.25 + 0.5 * r.nextDouble();
                    x.System = r.realMatrix(rows, n);
                    x.Rhs = r.realVector(rows);
                    x.Weight = 0.5 + 1.5 * r.nextDouble();
                    x.Seed = 2024 + n;
                    obj.measureAll(stats, @(space) obj.decomposeInterpolateErrors(space, x));
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Decompose, Slerp & Karcher Mean vs Euclidean (deviations + subspace mismatches)', stats);
        end

        function err = decomposeInterpolateErrors(obj, space, x)
            %DECOMPOSEINTERPOLATEERRORS The decompose/interpolate measure of one representation (inputs in x).
            rd = @nuga.validations.CrossRepCommon.relativeDeviation;
            sm = @nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.subspaceMismatch;
            g = @nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.rngFor;
            e = obj.EuclideanSpace;
            a = space.subspace(x.BasisA, x.Weight);
            b = space.subspace(x.BasisB, 1.0);
            tg = space.subspace(x.TargetBasis, x.TargetWeight);
            ea = e.subspace(x.BasisA, x.Weight);
            eb = e.subspace(x.BasisB, 1.0);
            et = e.subspace(x.TargetBasis, x.TargetWeight);
            err = 0.0;
            [thisPart, otherPart] = a.decompose(x.Vector, b);
            [eThis, eOther] = ea.decompose(x.Vector, eb);
            err = err + rd(thisPart, eThis);
            err = err + rd(otherPart, eOther);
            err = err + sm(a.slerp(tg, x.T), ea.slerp(et, x.T));
            group = {a, tg, tg.randomizeBasis(g(x.Seed), true)};
            egroup = {ea, et, et.randomizeBasis(g(x.Seed), true)};
            err = err + sm(a.getKarcherMean(group), ea.getKarcherMean(egroup));
            err = err + rd(a.solveConstrainedLeastSquares(x.System, x.Rhs), ea.solveConstrainedLeastSquares(x.System, x.Rhs));
            err = err + rd(a.solveConstrainedTotalLeastSquares(x.System, x.Rhs), ...
                ea.solveConstrainedTotalLeastSquares(x.System, x.Rhs));
        end

        % -------------------------------------------------------------- 11. alignment

        function runAlignmentBenchmark(obj)
            %RUNALIGNMENTBENCHMARK alignWithBasis and alignWithSubspace (aligned blade and similitude).
            F = @nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.randomFrame;
            stats = obj.stats();
            n = obj.Dimensions;
            r = obj.Random;
            columns = min(3, n);
            for trial = 1:obj.Trials
                try
                    x = struct();
                    x.Basis = F(r, n, columns);
                    x.TargetBasis = F(r, n, columns);
                    x.Weight = 0.5 + 1.5 * r.nextDouble();
                    obj.measureAll(stats, @(space) obj.alignmentErrors(space, x));
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Alignment vs Euclidean (subspace mismatches + similitude deviations)', stats);
        end

        function err = alignmentErrors(obj, space, x)
            %ALIGNMENTERRORS The alignment measure of one representation (inputs in x).
            C = nuga.validations.CrossRepCommon;
            sm = @nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.subspaceMismatch;
            e = obj.EuclideanSpace;
            blade = space.subspace(x.Basis, x.Weight);
            target = space.subspace(x.TargetBasis, 1.0);
            eb = e.subspace(x.Basis, x.Weight);
            et = e.subspace(x.TargetBasis, 1.0);
            err = 0.0;
            [aligned1, sim1] = blade.alignWithBasis(1);
            [eAligned1, eSim1] = eb.alignWithBasis(1);
            [aligned2, sim2] = blade.alignWithSubspace(target);
            [eAligned2, eSim2] = eb.alignWithSubspace(et);
            pairs = {aligned1, sim1, eAligned1, eSim1; aligned2, sim2, eAligned2, eSim2};
            for p = 1:size(pairs, 1)
                [aligned, sim, eAligned, eSim] = pairs{p, :};
                err = err + sm(aligned, eAligned);
                err = err + C.relativeDeviation(sim.getSimilarityMatrix(), eSim.getSimilarityMatrix());
                err = err + C.relativeDeviation(double(sim.ScalingFactor), double(eSim.ScalingFactor));
                err = err + C.bitMismatches(sim.ReflectionVectorsMatrix, eSim.ReflectionVectorsMatrix);
            end
        end

        % ------------------------------------------------------------------ 12. exports

        function runExportRandomBenchmark(obj)
            %RUNEXPORTRANDOMBENCHMARK Blade-term dictionaries, text / LaTeX, vectors and basis matrices.
            F = @nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.randomFrame;
            stats = obj.stats();
            n = obj.Dimensions;
            r = obj.Random;
            columns = min(2, n);
            for trial = 1:obj.Trials
                try
                    x = struct();
                    x.VectorBasis = F(r, n, 1);
                    x.BladeBasis = F(r, n, columns);
                    x.TrivectorBasis = F(r, n, min(3, n));
                    x.Labels = arrayfun(@(i) char(double('a') + mod(i, 26)), 0:n - 1, 'UniformOutput', false);
                    x.VectorWeight = 0.5 + 1.5 * r.nextDouble();
                    x.Scale = 0.5 + 1.5 * r.nextDouble();
                    obj.measureAll(stats, @(space) obj.exportErrors(space, x));
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Exports & Conversions vs Euclidean (dictionary / text / matrix mismatches)', stats);
        end

        function err = exportErrors(obj, space, x)
            %EXPORTERRORS The export measure of one representation (inputs in x).
            C = nuga.validations.CrossRepCommon;
            M = nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.moduleFunctions();
            e = obj.EuclideanSpace;
            n = obj.Dimensions;
            vb = space.subspace(x.VectorBasis, x.VectorWeight);
            blade = space.subspace(x.BladeBasis, 1.0);
            evb = e.subspace(x.VectorBasis, x.VectorWeight);
            eb = e.subspace(x.BladeBasis, 1.0);
            err = 0.0;
            argSets = {{}, {x.Scale}};
            for a = 1:numel(argSets)
                d = blade.getGaBasisScalarDictionary(argSets{a}{:});
                ed = eb.getGaBasisScalarDictionary(argSets{a}{:});
                err = err + M.same(numel(d), numel(ed));
                err = err + M.dictionaryMismatches(d, ed);
            end
            err = err + M.same(blade.toGaText(), eb.toGaText());
            err = err + M.same(blade.toGaLatex(), eb.toGaLatex());
            err = err + M.same(blade.toGaText(x.Labels), eb.toGaText(x.Labels));
            err = err + M.same(blade.toGaLatex(x.Labels), eb.toGaLatex(x.Labels));
            err = err + M.same(blade.toString(), eb.toString());
            % Skipped (no Python counterpart): ToVGaScalar / ToVGaVector / ToVGaBivector / ToVGaKVector /
            % ToVGaMultivector, ToVectorNd, ToVector2D/3D/4D and ToVectorCopyToArray1D.
            if n >= 3
                tv = space.subspace(x.TrivectorBasis, 1.0);
                etv = e.subspace(x.TrivectorBasis, 1.0);
                err = err + M.same(tv.toGaText(), etv.toGaText());
            end
            err = err + C.relativeDeviation(vb.toVector(), evb.toVector());
            err = err + C.bitMismatches(vb.toVectorAsArray1d(), evb.toVectorAsArray1d());
            err = err + C.bitMismatches(blade.getBasisMatrix(), eb.getBasisMatrix());
            err = err + C.bitMismatches(blade.getWeightedBasisMatrix(), eb.getWeightedBasisMatrix());
            if blade.SubspaceDimensions == 2
                err = err + C.relativeDeviation(blade.getBivectorMatrix(), eb.getBivectorMatrix());
            end
            err = err + C.bitMismatches(space.concatenateBases(blade, vb), e.concatenateBases(eb, evb));
        end

        % ----------------------------------------------------- 13. factories, operators

        function runFactoryOperatorBenchmark(obj)
            %RUNFACTORYOPERATORBENCHMARK from* factories (Canonical, Witt) and the blade operators (all three).
            F = @nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.randomFrame;
            stats = obj.stats();
            n = obj.Dimensions;
            r = obj.Random;
            columns = min(2, n);
            for trial = 1:obj.Trials
                try
                    % Python tuple (frame, vector, weight, other weight, scale), drawn left to right
                    inputs = struct();
                    inputs.Basis = F(r, n, columns);
                    inputs.Vector = r.realVector(n);
                    inputs.Weight = 0.5 + 1.5 * r.nextDouble();
                    inputs.OtherWeight = 0.25 + 0.5 * r.nextDouble();
                    inputs.Scale = 0.5 + 1.5 * r.nextDouble();
                    stats.item('Canonical').add(obj.factoryErrors(obj.CanonicalSpace, 'nuga.CanonicalSubspace', inputs));
                    stats.item('Sylvester').add(obj.operatorErrors(obj.SylvesterSpace, inputs));
                    stats.item('Witt').add(obj.factoryErrors(obj.WittSpace, 'nuga.WittSubspace', inputs));
                catch
                    stats.addAll(10.0);
                end
            end
            obj.printResults('Factories & Operators vs Euclidean (bit / subspace mismatches)', stats);
        end

        function err = factoryErrors(obj, space, cls, inputs)
            %FACTORYERRORS cls.fromColumnVectors / fromVectors vs the Euclidean ones, plus operatorErrors (cls: class name).
            M = nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.moduleFunctions();
            e = obj.EuclideanSpace;
            basis = inputs.Basis;
            weight = inputs.Weight;
            vectors = num2cell(basis, 1);      % Python list(basis.T)
            err = 0.0;
            err = err + M.subspaceBits(feval([cls, '.fromColumnVectors'], space, basis, weight), ...
                nuga.EuclideanSubspace.fromColumnVectors(e, basis, weight));
            err = err + M.subspaceBits(feval([cls, '.fromVectors'], space, vectors, weight), ...
                nuga.EuclideanSubspace.fromVectors(e, vectors, weight));
            err = err + obj.operatorErrors(space, inputs);
        end

        function err = operatorErrors(obj, space, inputs)
            %OPERATORERRORS The blade operators (+, -, unary, scalar and vector sums, *, /) vs the Euclidean ones.
            sm = @nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.subspaceMismatch;
            e = obj.EuclideanSpace;
            vector = inputs.Vector;
            weight = inputs.Weight;
            scale = inputs.Scale;
            sb = space.scalar(weight);
            vb = space.vector(vector, weight);
            blade = space.subspace(inputs.Basis, weight);
            parallel = space.subspace(inputs.Basis, inputs.OtherWeight);
            es = e.scalar(weight);
            ev = e.vector(vector, weight);
            eb = e.subspace(inputs.Basis, weight);
            ep = e.subspace(inputs.Basis, inputs.OtherWeight);
            err = 0.0;
            err = err + sm(+blade, +eb);
            err = err + sm(-blade, -eb);
            err = err + sm(sb + scale, es + scale);
            err = err + sm(scale + sb, scale + es);
            err = err + sm(sb - scale, es - scale);
            err = err + sm(scale - sb, scale - es);
            err = err + sm(vb + vector, ev + vector);
            err = err + sm(vector + vb, vector + ev);
            err = err + sm(vb - vector, ev - vector);
            err = err + sm(vector - vb, vector - ev);
            err = err + sm(blade + parallel, eb + ep);
            err = err + sm(blade - parallel, eb - ep);
            err = err + sm(scale * blade, scale * eb);
            err = err + sm(blade * scale, eb * scale);
            err = err + sm(blade / scale, eb / scale);
        end
    end

    methods (Hidden)
        function s = stats(obj) %#ok<MANU>
            %STATS A new PerSpaceStatistics over the three representations (Python _stats).
            s = nuga.validations.PerSpaceStatistics( ...
                nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.REPRESENTATION_NAMES);
        end

        function measureAll(obj, stats, measure)
            %MEASUREALL C# local Measure called for the three representations inside one try block (Python _measure_all).
            others = obj.NamedOthers;
            for k = 1:numel(others)
                stats.item(others(k).Name).add(measure(others(k).Space));
            end
        end
    end

    % ================================================================== module functions
    methods (Static, Hidden)
        function f = randomFrame(random, rows, columns)
            %RANDOMFRAME rows x min(rows, max(1, columns)) orthonormal frame (rows x 0 for columns <= 0).
            if columns <= 0
                f = zeros(rows, 0);
                return;
            end
            f = random.orthogonalMatrix(rows, min(rows, max(1, columns)));
        end

        function r = subspaceMismatch(actual, expected)
            %SUBSPACEMISMATCH Dimension mismatch + relative weight deviation + span mismatch of the bases.
            C = nuga.validations.CrossRepCommon;
            r = C.mismatch(actual.SubspaceDimensions == expected.SubspaceDimensions) ...
                + C.relativeDeviation(double(actual.Weight), double(expected.Weight)) ...
                + C.spanMismatch(actual.getBasisMatrix(), expected.getBasisMatrix());
        end

        function r = subspaceBits(actual, expected)
            %SUBSPACEBITS Dimension mismatch + weight bit mismatch + basis bit mismatches.
            C = nuga.validations.CrossRepCommon;
            r = C.mismatch(actual.SubspaceDimensions == expected.SubspaceDimensions) ...
                + C.mismatch(double(actual.Weight) == double(expected.Weight)) ...
                + C.bitMismatches(actual.getBasisMatrix(), expected.getBasisMatrix());
        end

        function v = detValue(det)
            %DETVALUE sign * exp(logAbs) of a [sign, logAbs] determinant pair (0 for sign 0).
            if det(1) == 0
                v = 0.0;
            else
                v = double(det(1)) * exp(double(det(2)));
            end
        end

        function v = detValueInverse(det)
            %DETVALUEINVERSE 1 / detValue(det) (Inf for 0).
            value = nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.detValue(det);
            if value == 0.0
                v = Inf;
            else
                v = 1.0 / value;
            end
        end

        function r = enumerableDeviation(actual, expected)
            %ENUMERABLEDEVIATION Sum of the scalar relative deviations of paired entries (Python zip: the shorter length).
            r = 0.0;
            for i = 1:min(numel(actual), numel(expected))
                r = r + nuga.validations.CrossRepCommon.relativeDeviation(double(actual(i)), double(expected(i)));
            end
        end

        function r = same(a, b)
            %SAME 0 when a == b (strings compared as text), 1 otherwise.
            if ischar(a) || isstring(a) || ischar(b) || isstring(b)
                equal = strcmp(a, b);
            else
                equal = isequal(a, b);
            end
            if equal
                r = 0.0;
            else
                r = 1.0;
            end
        end

        function r = dictionaryMismatches(d, ed)
            %DICTIONARYMISMATCHES Entries of ed (struct array Indices, Value) missing from d or with another value.
            r = 0.0;
            for i = 1:numel(ed)
                found = false;
                for j = 1:numel(d)
                    if isequal(d(j).Indices, ed(i).Indices)
                        found = d(j).Value == ed(i).Value;
                        break;
                    end
                end
                if ~found
                    r = r + 1.0;
                end
            end
        end

        function g = rngFor(seed)
            %RNGFOR The random source of a library draw (oracle_common.rng: CsRandom(seed).generator).
            g = nuga.validations.CsRandom(seed).Generator;
        end

        function M = moduleFunctions()
            %MODULEFUNCTIONS Struct of handles to the module functions used inside the measures (M.same(a, b), ...).
            cls = 'nuga.validations.QuadraticSubspacesEuclideanAccuracyEvaluator.';
            M = struct('same', str2func([cls, 'same']), 'subspaceBits', str2func([cls, 'subspaceBits']), ...
                'detValue', str2func([cls, 'detValue']), 'detValueInverse', str2func([cls, 'detValueInverse']), ...
                'dictionaryMismatches', str2func([cls, 'dictionaryMismatches']));
        end
    end
end
