classdef EuclideanSubspaceAccuracyEvaluator < nuga.validations.EvaluatorBase
    %EUCLIDEANSUBSPACEACCURACYEVALUATOR Subspace (blade) benchmarks of the Euclidean quadratic space.
    %   Port of validations/euclidean_subspace.py (C# EuclideanSubspaceAccuracyEvaluator): the
    %   wrapper's own structural benchmarks, then the generic
    %   nuga.validations.QuadraticSubspaceSuite, then the Euclidean-only benchmarks (FromPoints,
    %   min/max principal angle, optimal rotations, AlignTo, invariant eigenspaces) and the
    %   cross-representation fingerprint, which compares the Euclidean, Canonical, Witt and
    %   Sylvester representations of the Euclidean metric bit for bit.
    %
    %   ev = nuga.validations.EuclideanSubspaceAccuracyEvaluator(dimensions, trials = 1000, seed = 42, verbose = false)
    %   results = ev.runFullBenchmark();
    %   results = nuga.validations.EuclideanSubspaceAccuracyEvaluator.runFullBenchmarks(dims, trials, seed, verbose)
    %
    %   Porting notes
    %   - Python chk (quadratic_checks) is nuga.validations.QuadraticChecks, called through an
    %     instance; guard, angle_error and CONSTRUCTED_ANGLES come from
    %     nuga.validations.QuadraticSubspaceSuite; fro and l2 are file-local functions.
    %   - Python len(sub) / sub[i] are SubspaceDimensions / basisVector(i) (1-based); points
    %     are matrix columns; spanningVectors is a matrix (one vector per column).
    %   - "except RuntimeError: pass" catches the RuntimeError family
    %     (GrassmannChecks.INVALID_OPERATION_EXCEPTION: RuntimeError, NotImplementedError) and rethrows the rest.

    properties (SetAccess = protected)
        Space       % nuga.EuclideanQuadraticSpace of dimension Dimensions
        Reference   % nuga.validations.ReferenceMetricContext of the identity metric
        Suite       % nuga.validations.QuadraticSubspaceSuite on Space and Reference
    end

    properties (Dependent)
        N               % Dimensions
        HeavyTrials     % max(1, min(Trials, 200))
    end

    methods
        function obj = EuclideanSubspaceAccuracyEvaluator(dimensions, trials, seed, verbose)
            %EUCLIDEANSUBSPACEACCURACYEVALUATOR EuclideanSubspaceAccuracyEvaluator(dimensions, trials = 1000, seed = 42, verbose = false)
            if nargin < 2, trials = []; end
            if nargin < 3, seed = []; end
            if nargin < 4, verbose = []; end
            obj@nuga.validations.EvaluatorBase(dimensions, trials, seed, verbose);
            obj.Space = nuga.EuclideanQuadraticSpace.euclidean(obj.Dimensions);
            obj.Reference = nuga.validations.ReferenceMetricContext.fromDiagonalSigns(ones(obj.Dimensions, 1));
            obj.Suite = nuga.validations.QuadraticSubspaceSuite(obj.Space, obj.Reference, obj.Random, ...
                obj.Trials, @(varargin) obj.printResults(varargin{:}));
        end

        function n = get.N(obj)
            n = obj.Dimensions;
        end

        function t = get.HeavyTrials(obj)
            t = max(1, min(obj.Trials, 200));
        end

        function list = benchmarks(obj)
            %BENCHMARKS Structural benchmarks, the generic suite, then the Euclidean-only ones (cell of handles).
            list = {
                @() obj.runConstructorBenchmark()
                @() obj.runConstructorAssumeOrthonormalBenchmark()
                @() obj.runScalarSubspaceBenchmark()
                @() obj.runVectorSubspaceBenchmark()
                @() obj.runZeroVectorBenchmark()
                @() obj.runGradeQueriesBenchmark()
                @() obj.runDualSubspaceDimensionsBenchmark()
                @() obj.runSetWeightBenchmark()
                @() obj.runNegativeBenchmark()
                @() obj.runTimesAndDivideBenchmark()
                @() obj.runLocalWorldCoordinateRoundtripBenchmark()
                @() obj.runOperatorsMatchMethodsBenchmark()
                @() obj.runMapUsingIsometryPreservesWeightBenchmark()
                @() obj.runGetBivectorMatrixSkewBenchmark()
                @() obj.runToGaTextBenchmark()
                @() obj.runPseudoscalarBenchmark()
                @() obj.runToVectorBenchmark()
                @() obj.runSpanningVectorsBenchmark()
                @() obj.runEnumerationBenchmark()
                @() obj.runEuclideanHyperplaneNormalBenchmark()
                @() obj.runSetSpaceBenchmark()
                @() obj.Suite.runAll()
                @() obj.runFromPointsBenchmark()
                @() obj.runMinMaxPrincipalAngleBenchmark()
                @() obj.runOptimalRotationMatricesBenchmark()
                @() obj.runAlignToBenchmark()
                @() obj.runInvariantEigenspacesBenchmark()
                @() obj.runCrossRepresentationDeterminismBenchmark()
                }.';
        end

        % ----------------------------------------------------------------------------- helpers
        function s = randomSubspaceAtGrade(obj, k)
            %RANDOMSUBSPACEATGRADE Random grade-k blade of the space.
            s = obj.Space.randomSubspace(k, obj.Random.Generator);
        end

        function q = randomRotationMatrix(obj, k)
            %RANDOMROTATIONMATRIX Q factor of a random k x k matrix, first column flipped when det < 0.
            chk = nuga.validations.QuadraticChecks();
            [q, ~] = qr(chk.randomDense(obj.Random, k, k));
            if det(q) < 0.0
                q(:, 1) = -q(:, 1);
            end
        end

        function w = randomWeight(obj)
            %RANDOMWEIGHT Random sign times a magnitude in [0.5, 2).
            if obj.Random.next(2) == 0
                sgn = -1.0;
            else
                sgn = 1.0;
            end
            w = sgn * (0.5 + 1.5 * obj.Random.nextDouble());
        end

        % ------------------------------------------------------------------ structural benchmarks
        function runConstructorBenchmark(obj)
            %RUNCONSTRUCTORBENCHMARK Constructor (Q'Q = I + structural checks).
            s = nuga.validations.DataStatistics();
            k = min(obj.N, 3);
            for t = 1:obj.Trials
                sub = obj.Space.subspace(obj.Random.realMatrix(obj.N, k), 2.0);
                err = 0.0;
                err = err + double(sub.SubspaceDimensions ~= k);
                err = err + double(sub.SpaceDimensions ~= obj.N);
                err = err + double(~sub.isValid());
                err = err + double(~isfinite(sub.Weight));
                q = sub.BasisMatrix;
                err = err + fro(q.' * q - eye(k));
                s.add(err);
            end
            obj.printResults('Constructor (QᵀQ = I + structural checks)', s);
        end

        function runConstructorAssumeOrthonormalBenchmark(obj)
            %RUNCONSTRUCTORASSUMEORTHONORMALBENCHMARK Constructor With AssumeOrthonormal (|dweight|).
            s = nuga.validations.DataStatistics();
            k = min(obj.N, 2);
            for t = 1:obj.Trials
                [q, ~] = qr(obj.Random.realMatrix(obj.N, k), 'econ');
                q = q(:, 1:k);
                weight = 1.0 + 3.0 * obj.Random.nextDouble();
                sub = obj.Space.subspace(q, weight, true);
                s.add(abs(sub.Weight - weight));
            end
            obj.printResults('Constructor With AssumeOrthonormal (|Δweight|)', s);
        end

        function runScalarSubspaceBenchmark(obj)
            %RUNSCALARSUBSPACEBENCHMARK Scalar Subspace (grade 0 + weight consistency).
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                w = 1.0 + 5.0 * obj.Random.nextDouble();
                scalar = obj.Space.scalar(w);
                err = double(scalar.SubspaceDimensions ~= 0) + double(scalar.SpaceDimensions ~= obj.N) ...
                    + double(~scalar.isScalar());
                err = err + abs(scalar.Weight - w);
                s.add(err);
            end
            obj.printResults('Scalar Subspace (grade 0 + weight consistency)', s);
        end

        function runVectorSubspaceBenchmark(obj)
            %RUNVECTORSUBSPACEBENCHMARK Vector Subspace (|dweight| + basis unit-norm).
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                v = obj.Random.realVector(obj.N);
                w = 1.0 + 2.0 * obj.Random.nextDouble();
                sub = obj.Space.vector(v, 'Weight', w);
                err = double(sub.SubspaceDimensions ~= 1) + double(~sub.isVector());
                err = err + abs(sub.Weight - w * l2(v));
                err = err + abs(l2(sub.BasisMatrix(:, 1)) - 1.0);
                s.add(err);
            end
            obj.printResults('Vector Subspace (|Δweight| + basis unit-norm)', s);
        end

        function runZeroVectorBenchmark(obj)
            %RUNZEROVECTORBENCHMARK Zero Vector Subspace (residual weight).
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                s.add(abs(obj.Space.vector(zeros(obj.N, 1)).Weight));
            end
            obj.printResults('Zero Vector Subspace (residual weight)', s);
        end

        function runGradeQueriesBenchmark(obj)
            %RUNGRADEQUERIESBENCHMARK Grade Queries.
            s = nuga.validations.DataStatistics();
            sp = obj.Space;
            err = 0.0;
            scalar = sp.scalar();
            err = err + double(~scalar.isScalar() || scalar.Grade ~= 0) + double(scalar.isVector());
            if obj.N >= 1
                vec = sp.basisSubspace(1);
                err = err + double(~vec.isVector() || vec.Grade ~= 1) + double(vec.isScalar() || vec.isBivector());
            end
            if obj.N >= 2
                biv = sp.basisSubspace(1, 2);
                err = err + double(~biv.isBivector() || biv.Grade ~= 2);
            end
            if obj.N >= 3
                tri = sp.basisSubspace(1, 2, 3);
                err = err + double(~tri.isTrivector() || tri.Grade ~= 3);
            end
            s.add(err);
            obj.printResults('Grade Queries', s);
        end

        function runDualSubspaceDimensionsBenchmark(obj)
            %RUNDUALSUBSPACEDIMENSIONSBENCHMARK Dual Subspace Dimensions (|n - k - dual|).
            s = nuga.validations.DataStatistics();
            k = min(obj.N, 3);
            sub = obj.Space.basisSubspace(1:k);
            s.add(abs(sub.DualSubspaceDimensions - (obj.N - k)));
            obj.printResults('Dual Subspace Dimensions (|n - k - dual|)', s);
        end

        function runSetWeightBenchmark(obj)
            %RUNSETWEIGHTBENCHMARK WithWeight (|dweight| + same-span).
            s = nuga.validations.DataStatistics();
            k = min(obj.N, 2);
            for t = 1:obj.Trials
                sub = obj.randomSubspaceAtGrade(k);
                w = 1.0 + 10.0 * obj.Random.nextDouble();
                modified = sub.withWeight(w);
                s.add(abs(modified.Weight - w) + double(~modified.isSameSpan(sub)));
            end
            obj.printResults('WithWeight (|Δweight| + same-span)', s);
        end

        function runNegativeBenchmark(obj)
            %RUNNEGATIVEBENCHMARK Negative (weight sign + orientation flip).
            s = nuga.validations.DataStatistics();
            k = min(obj.N, 2);
            for t = 1:obj.Trials
                sub = obj.randomSubspaceAtGrade(k);
                neg = sub.negative();
                s.add(abs(neg.Weight + sub.Weight) + double(~neg.isSameSpan(sub)) + double(~neg.isNegativeSubspace(sub)));
            end
            obj.printResults('Negative (weight sign + orientation flip)', s);
        end

        function runTimesAndDivideBenchmark(obj)
            %RUNTIMESANDDIVIDEBENCHMARK Times/Divide Weight Scaling.
            s = nuga.validations.DataStatistics();
            k = min(obj.N, 2);
            for t = 1:obj.Trials
                sub = obj.randomSubspaceAtGrade(k);
                f = 0.5 + 3.0 * obj.Random.nextDouble();
                s.add(abs(sub.times(f).Weight - sub.Weight * f) + abs(sub.divide(f).Weight - sub.Weight / f));
            end
            obj.printResults('Times/Divide Weight Scaling', s);
        end

        function runLocalWorldCoordinateRoundtripBenchmark(obj)
            %RUNLOCALWORLDCOORDINATEROUNDTRIPBENCHMARK Local <-> World Coordinates Roundtrip.
            s = nuga.validations.DataStatistics();
            k = min(obj.N, 3);
            for t = 1:obj.Trials
                sub = obj.randomSubspaceAtGrade(k);
                local = obj.Random.realVector(k);
                recovered = sub.toLocalCoordinates(sub.toWorldCoordinates(local));
                s.add(l2(recovered(:) - local));
            end
            obj.printResults('Local ↔ World Coordinates Roundtrip', s);
        end

        function runOperatorsMatchMethodsBenchmark(obj)
            %RUNOPERATORSMATCHMETHODSBENCHMARK Operator vs Method Equivalence.
            s = nuga.validations.DataStatistics();
            k = min(obj.N, 2);
            for t = 1:obj.Trials
                sub = obj.randomSubspaceAtGrade(k);
                f = 0.5 + 3.0 * obj.Random.nextDouble();
                neg = -sub;
                scaled = sub * f;
                divided = sub / f;
                pos = +sub;
                err = abs(neg.Weight - sub.negative().Weight);
                err = err + abs(scaled.Weight - sub.times(f).Weight);
                err = err + abs(divided.Weight - sub.divide(f).Weight);
                err = err + abs(pos.Weight - sub.Weight);
                s.add(err);
            end
            obj.printResults('Operator vs Method Equivalence', s);
        end

        function runMapUsingIsometryPreservesWeightBenchmark(obj)
            %RUNMAPUSINGISOMETRYPRESERVESWEIGHTBENCHMARK MapUsing Isometry (|dweight|).
            s = nuga.validations.DataStatistics();
            k = min(obj.N, 2);
            for t = 1:obj.Trials
                sub = obj.randomSubspaceAtGrade(k);
                biv = obj.Space.randomBivector(obj.Random.Generator) * 0.1;
                r = biv.expAsMatrix();
                s.add(abs(sub.mapUsing(r).AbsWeight - sub.AbsWeight));
            end
            obj.printResults('MapUsing Isometry (|Δweight|)', s);
        end

        function runGetBivectorMatrixSkewBenchmark(obj)
            %RUNGETBIVECTORMATRIXSKEWBENCHMARK GetBivectorMatrix Skew-Symmetry.
            if obj.N < 2
                return;
            end
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                m = double(obj.Space.randomBivectorSubspace(obj.Random.Generator).getBivectorMatrix());
                s.add(fro(m + m.'));
            end
            obj.printResults('GetBivectorMatrix Skew-Symmetry', s);
        end

        function runToGaTextBenchmark(obj)
            %RUNTOGATEXTBENCHMARK ToGaText / ToGaLaTeX Export.
            s = nuga.validations.DataStatistics();
            k = min(obj.N, 2);
            for t = 1:obj.Trials
                sub = obj.randomSubspaceAtGrade(k);
                checks = {@() isempty(sub.toGaText()), @() isempty(sub.toGaLatex()), ...
                    @() ~strcmp(obj.Space.scalarZero().toGaText(), '0')};
                err = 0.0;
                for c = 1:numel(checks)
                    try
                        err = err + double(logical(checks{c}()));
                    catch
                        err = err + 1.0;
                    end
                end
                s.add(err);
            end
            obj.printResults('ToGaText / ToGaLaTeX Export', s);
        end

        function runPseudoscalarBenchmark(obj)
            %RUNPSEUDOSCALARBENCHMARK Pseudoscalar (orientation + finite scaling factor).
            s = nuga.validations.DataStatistics();
            err = 0.0;
            orientation = obj.Space.pseudoscalar().pseudoscalarOrientation();
            err = err + double(~ismember(orientation, [-1, 0, 1]));
            factor = obj.Space.pseudoscalar(2.0).pseudoscalarScalingFactor();
            err = err + double(~isfinite(factor));
            s.add(err);
            obj.printResults('Pseudoscalar (orientation + finite scaling factor)', s);
        end

        function runToVectorBenchmark(obj)
            %RUNTOVECTORBENCHMARK ToVector (weight scaling + array + non-vector throws).
            s = nuga.validations.DataStatistics();
            n = obj.N;
            for t = 1:obj.Trials
                v = obj.Random.realVector(n);
                sub = obj.Space.vector(v, 'Weight', 2.0);
                actual = sub.toVector();
                actual = actual(:);
                err = l2(actual - 2.0 * v);
                arr = sub.toVectorAsArray1d();
                arr = arr(:);
                err = err + sum(abs(arr(1:min(n, end)) - actual(1:min(n, end))));
                if n >= 2
                    try
                        obj.Space.basisSubspace(1, 2).toVector();
                        err = err + 1.0;
                    catch ME
                        if ~any(strcmp(ME.identifier, nuga.validations.GrassmannChecks.INVALID_OPERATION_EXCEPTION))
                            rethrow(ME);
                        end
                    end
                end
                s.add(err);
            end
            obj.printResults('ToVector (weight scaling + array + non-vector throws)', s);
        end

        function runSpanningVectorsBenchmark(obj)
            %RUNSPANNINGVECTORSBENCHMARK SpanningVectors Reconstruction.
            s = nuga.validations.DataStatistics();
            k = min(obj.N, 3);
            if k == 0
                return;
            end
            for t = 1:obj.Trials
                sub = obj.randomSubspaceAtGrade(k);
                spanning = sub.spanningVectors();
                err = abs(size(spanning, 2) - k);
                reconstructed = obj.Space.subspace(spanning);
                err = err + double(~reconstructed.isSameSpan(sub));
                s.add(err);
            end
            obj.printResults('SpanningVectors Reconstruction', s);
        end

        function runEnumerationBenchmark(obj)
            %RUNENUMERATIONBENCHMARK IReadOnlyList Enumeration vs Basis Columns.
            s = nuga.validations.DataStatistics();
            k = min(obj.N, 3);
            for t = 1:obj.Trials
                sub = obj.randomSubspaceAtGrade(k);
                err = abs(sub.SubspaceDimensions - k);                           % Python len(sub)
                for i = 1:k
                    err = err + l2(sub.basisVector(i) - sub.BasisMatrix(:, i));    % Python sub[i]
                end
                s.add(err);
            end
            obj.printResults('IReadOnlyList Enumeration vs Basis Columns', s);
        end

        function runEuclideanHyperplaneNormalBenchmark(obj)
            %RUNEUCLIDEANHYPERPLANENORMALBENCHMARK Euclidean Hyperplane Normal (orthogonality + throw).
            if obj.N < 2
                return;
            end
            s = nuga.validations.DataStatistics();
            hyperplane = obj.Space.basisSubspace(1:obj.N - 1);
            normal = hyperplane.getEuclideanOrientedHyperplaneNormal();
            normal = normal(:);
            err = 0.0;
            for c = 1:hyperplane.SubspaceDimensions
                err = err + abs(normal.' * hyperplane.BasisMatrix(:, c));
            end
            if obj.N >= 3
                try
                    obj.Space.basisSubspace(1).getEuclideanOrientedHyperplaneNormal();
                    err = err + 1.0;
                catch ME
                    if ~any(strcmp(ME.identifier, nuga.validations.GrassmannChecks.INVALID_OPERATION_EXCEPTION))
                        rethrow(ME);
                    end
                end
            end
            s.add(err);
            obj.printResults('Euclidean Hyperplane Normal (orthogonality + throw)', s);
        end

        function runSetSpaceBenchmark(obj)
            %RUNSETSPACEBENCHMARK SetSpace (dimension preservation).
            s = nuga.validations.DataStatistics();
            k = min(obj.N, 2);
            for t = 1:obj.Trials
                sub = obj.randomSubspaceAtGrade(k);
                moved = sub.setSpace(nuga.EuclideanQuadraticSpace.euclidean(obj.N));
                s.add(abs(moved.SubspaceDimensions - sub.SubspaceDimensions) + abs(moved.SpaceDimensions - sub.SpaceDimensions));
            end
            obj.printResults('SetSpace (dimension preservation)', s);
        end

        % ---------------------------------------------------------------- Euclidean-only benchmarks
        function runFromPointsBenchmark(obj)
            %RUNFROMPOINTSBENCHMARK EuclideanSubspace.FromPoints (dimension, span, weight; point scales 1e-14 ... 1e6).
            chk = nuga.validations.QuadraticChecks();
            n = obj.N;
            rnd = obj.Random;
            s = nuga.validations.DataStatistics();
            for t = 1:obj.HeavyTrials
                r = rnd.nextIn(0, n + 1);
                d = rnd.nextIn(0, n + 1);
                w = chk.randomOrthonormalColumns(rnd, n, r);
                scale = 10.0 ^ (20.0 * rnd.nextDouble() - 14.0);
                weight = obj.randomWeight();
                points = zeros(n, r + 5);
                for c = 1:r + 5
                    if r ~= 0
                        points(:, c) = w * chk.randomVector(rnd, r) * scale;
                    end
                end
                space = obj.Space;
                s.add(nuga.validations.QuadraticSubspaceSuite.guard(@() fromPointsError()));
            end
            obj.printResults('EuclideanSubspace.FromPoints (dimension, span, weight; point scales 1e-14 … 1e6)', s);

            function err = fromPointsError()
                %FROMPOINTSERROR One trial of runFromPointsBenchmark: from points error against the reference.
                sub = nuga.EuclideanSubspace.fromPoints(space, points, d, weight);
                err = abs(sub.SubspaceDimensions - min(r, d));
                err = err + abs(sub.Weight - weight);
                if sub.SubspaceDimensions > 0 && r > 0
                    q = sub.BasisMatrix;
                    err = err + fro(q - w * (w.' * q));
                    if d >= r && sub.SubspaceDimensions == r
                        err = err + nuga.validations.EuclideanSubspaceAccuracyEvaluator.spanDistance(q, w);
                    end
                end
            end
        end

        function runMinMaxPrincipalAngleBenchmark(obj)
            %RUNMINMAXPRINCIPALANGLEBENCHMARK GetMin/MaxPrincipalAngle on constructed angles (relative, floor 1e-8).
            chk = nuga.validations.QuadraticChecks();
            n = obj.N;
            rnd = obj.Random;
            if n < 4
                return;
            end
            angles = nuga.validations.QuadraticSubspaceSuite.CONSTRUCTED_ANGLES;
            s = nuga.validations.DataStatistics();
            for t = 1:obj.HeavyTrials
                k = rnd.nextIn(2, n - 1);
                frame = chk.randomOrthonormalColumns(rnd, n, k + 2);
                q = frame(:, 1:k);
                theta1 = angles(rnd.next(numel(angles)) + 1);
                theta2 = angles(rnd.next(numel(angles)) + 1);
                rotated = q;
                rotated(:, 1) = cos(theta1) * q(:, 1) + sin(theta1) * frame(:, k + 1);
                rotated(:, 2) = cos(theta2) * q(:, 2) + sin(theta2) * frame(:, k + 2);
                if k > 2
                    expectedMin = 0.0;
                else
                    expectedMin = min(theta1, theta2);
                end
                expectedMax = max(theta1, theta2);
                s.add(nuga.validations.QuadraticSubspaceSuite.guard(@() angleErrors()));
            end
            obj.printResults('GetMin/MaxPrincipalAngle on constructed angles 1e-12 … 1.3 (relative, floor 1e-8)', s);

            function err = angleErrors()
                %ANGLEERRORS Errors of the principal angles between two frames with known angles.
                a = obj.Space.subspace(q * obj.randomRotationMatrix(k), 1.0, true);
                b = obj.Space.subspace(rotated * obj.randomRotationMatrix(k), 1.0, true);
                err = nuga.validations.QuadraticSubspaceSuite.angleError(a.getMinPrincipalAngle(b), expectedMin) ...
                    + nuga.validations.QuadraticSubspaceSuite.angleError(a.getMaxPrincipalAngle(b), expectedMax);
            end
        end

        function runOptimalRotationMatricesBenchmark(obj)
            %RUNOPTIMALROTATIONMATRICESBENCHMARK GetOptimalBasis/SubspaceRotationMatrix reconstruct B = R0*A.
            chk = nuga.validations.QuadraticChecks();
            n = obj.N;
            rnd = obj.Random;
            s = nuga.validations.DataStatistics();
            identity = eye(n);
            for t = 1:obj.HeavyTrials
                k = rnd.nextIn(1, n + 1);
                weight = obj.randomWeight();
                a = obj.Space.subspace(chk.randomOrthonormalColumns(rnd, n, k), weight, true);
                b = obj.Space.subspace(obj.randomRotationMatrix(n) * a.BasisMatrix, weight, true);
                s.add(nuga.validations.QuadraticSubspaceSuite.guard(@() rotationErrors()));
            end
            obj.printResults('GetOptimalBasisRotationMatrix / GetOptimalSubspaceRotationMatrix reconstruct B = R₀·A', s);

            function err = rotationErrors()
                %ROTATIONERRORS Errors of the optimal rotation between two frames.
                x = double(a.getOptimalBasisRotationMatrix(b));
                err = fro(x * a.BasisMatrix - b.BasisMatrix);
                err = err + fro(x.' * x - identity);
                err = err + double(~(det(x) > 0.0));
                y = double(a.getOptimalSubspaceRotationMatrix(b));
                image = y * a.BasisMatrix;
                err = err + fro(image - b.BasisMatrix * (b.BasisMatrix.' * image));
                err = err + fro(y.' * y - identity);
                err = err + double(~(det(y) > 0.0));
            end
        end

        function runAlignToBenchmark(obj)
            %RUNALIGNTOBENCHMARK EuclideanSubspace.AlignTo (span of target, weight kept).
            chk = nuga.validations.QuadraticChecks();
            n = obj.N;
            rnd = obj.Random;
            s = nuga.validations.DataStatistics();
            for t = 1:obj.HeavyTrials
                k = rnd.nextIn(1, n + 1);
                reflected = obj.Space.subspace(chk.randomDense(rnd, n, k), obj.randomWeight());
                target = obj.Space.subspace(chk.randomDense(rnd, n, k), obj.randomWeight());
                s.add(nuga.validations.QuadraticSubspaceSuite.guard(@() alignError()));
            end
            obj.printResults('EuclideanSubspace.AlignTo (span of target, weight kept)', s);

            function err = alignError()
                %ALIGNERROR One trial of runAlignToBenchmark: align error against the reference.
                aligned = reflected.alignTo(reflected, target);
                if aligned.SubspaceDimensions ~= k
                    err = 1.0 + abs(aligned.SubspaceDimensions - k);
                    return;
                end
                err = nuga.validations.EuclideanSubspaceAccuracyEvaluator.spanDistance(aligned.BasisMatrix, target.BasisMatrix) ...
                    + abs(aligned.Weight - reflected.Weight);
            end
        end

        function runInvariantEigenspacesBenchmark(obj)
            %RUNINVARIANTEIGENSPACESBENCHMARK EuclideanSubspace.GetInvariantEigenspaces (defective map).
            chk = nuga.validations.QuadraticChecks();
            trials = max(1, min(obj.Trials, 50));
            s = nuga.validations.DataStatistics();
            space = obj.Space;
            for t = 1:trials
                m = chk.defectiveMap(obj.Random, obj.N);
                s.add(nuga.validations.QuadraticSubspaceSuite.guard( ...
                    @() chk.generalizedEigenspaceError(m, nuga.EuclideanSubspace.getInvariantEigenspaces(space, m))));
            end
            obj.printResults('EuclideanSubspace.GetInvariantEigenspaces (defective map)', s);
        end

        function runCrossRepresentationDeterminismBenchmark(obj)
            %RUNCROSSREPRESENTATIONDETERMINISMBENCHMARK Bit identity across Euclidean / Canonical / Witt / Sylvester.
            others = nuga.validations.EuclideanSubspaceAccuracyEvaluator.euclideanRepresentations(obj.N);
            if isempty(others)
                return;   % the Canonical / Witt / Sylvester ports are not available
            end
            chk = nuga.validations.QuadraticChecks();
            n = obj.N;
            rnd = obj.Random;
            s = nuga.validations.DataStatistics();
            for t = 1:obj.HeavyTrials
                k = rnd.nextIn(1, n + 1);
                basis = chk.randomDense(rnd, n, k);
                basis2 = chk.randomDense(rnd, n, k);
                v = chk.randomVector(rnd, n);
                weight = obj.randomWeight();
                s.add(nuga.validations.QuadraticSubspaceSuite.guard(@() fingerprintMismatches()));
            end
            obj.printResults('Euclidean metric: bit identity across Euclidean / Canonical / Witt / Sylvester representations', s);

            function count = fingerprintMismatches()
                %FINGERPRINTMISMATCHES Counts blades whose rendering or hash is not reproducible.
                F = @nuga.validations.EuclideanSubspaceAccuracyEvaluator.fingerprint;
                reference = F(obj.Space, basis, weight, basis2, v);
                count = 0.0;
                for o = 1:numel(others)
                    count = count + nuga.validations.EuclideanSubspaceAccuracyEvaluator.mismatches( ...
                        reference, F(others{o}, basis, weight, basis2, v));
                end
            end
        end
    end

    % ============================================================================ module functions
    methods (Static)
        function d = spanDistance(q1, q2)
            %SPANDISTANCE ||Q1 Q1' - Q2 Q2'||_F.
            q1 = double(q1);
            q2 = double(q2);
            d = fro(q1 * q1.' - q2 * q2.');
        end

        function count = mismatches(expected, actual)
            %MISMATCHES |length difference| + entries that differ (NaN = NaN counts as equal).
            expected = double(expected(:));
            actual = double(actual(:));
            count = abs(numel(expected) - numel(actual));
            for i = 1:min(numel(expected), numel(actual))
                e = expected(i);
                a = actual(i);
                if e ~= a && ~(isnan(e) && isnan(a))
                    count = count + 1;
                end
            end
        end

        function values = fingerprint(space, basis, weight, basis2, v)
            %FINGERPRINT The C# Fingerprint<...>: a flat column of the results of a fixed set of operations.
            values = zeros(0, 1);
            a = space.subspace(basis, weight);
            b = space.subspace(basis2, 1.0);
            addBlade(a);
            values = [values; a.magnitudeSquared(); a.squared(); a.hermitianNormSquared(); a.metricVolume()];
            pv = a.projectVector(v);
            values = [values; pv(:)];
            pm = a.getProjectionMatrix();
            values = [values; pm(:)];
            values = [values; a.innerProduct(b); a.getGapDistance(b); a.getChordalDistance(b); a.getGeodesicDistance(b)];
            angles = a.getPrincipalAngles(b);
            values = [values; angles(:)];
            addBlade(a.complement());
            addBlade(a.hodgeDual());
            addBlade(a.gaUndual());
            addBlade(space.vector(v).leftContraction(a));
            addBlade(a.join(b));
            addBlade(a.getReciprocalSubspace());

            function addBlade(s)
                %ADDBLADE Append the basis and the weight of a blade to the list of compared numbers.
                q = s.BasisMatrix;
                values = [values; double(s.SubspaceDimensions); double(s.Weight); q(:)];
            end
        end

        function others = euclideanRepresentations(n)
            %EUCLIDEANREPRESENTATIONS The Canonical / Witt / Sylvester spaces of the Euclidean metric (cell).
            others = {};
            names = {'nuga.CanonicalQuadraticSpace', 'nuga.WittQuadraticSpace', 'nuga.SylvesterQuadraticSpace'};
            for t = 1:numel(names)
                try
                    others{end + 1} = feval([names{t}, '.euclidean'], n); %#ok<AGROW>
                catch ME
                    % Python skips a family on ImportError / AttributeError (class or factory missing)
                    if ~any(strcmp(ME.identifier, {'MATLAB:undefinedVarOrClass', 'MATLAB:UndefinedFunction', ...
                            'MATLAB:subscripting:classHasNoPropertyOrMethod', 'MATLAB:noSuchMethodOrField'}))
                        rethrow(ME);
                    end
                end
            end
        end

        function results = runFullBenchmarks(dimensionsList, trials, seed, verbose)
            %RUNFULLBENCHMARKS One evaluator per dimension; returns the concatenated results (cell).
            %   runFullBenchmarks(dimensionsList, trials = 1000, seed = 42, verbose = true)
            if nargin < 2 || isempty(trials), trials = 1000; end
            if nargin < 3 || isempty(seed), seed = 42; end
            if nargin < 4 || isempty(verbose), verbose = true; end
            results = {};
            for n = double(dimensionsList(:).')
                ev = nuga.validations.EuclideanSubspaceAccuracyEvaluator(n, trials, seed, verbose);
                results = [results, ev.runFullBenchmark()]; %#ok<AGROW>
            end
        end
    end
end

% ============================================================================== local functions
function x = fro(a)
%FRO Python fro (quadratic_subspace_suite): Frobenius norm (2-norm of a vector).
x = norm(double(a), 'fro');
end

function x = l2(v)
%L2 Python l2 (quadratic_subspace_suite): 2-norm of the flattened array.
x = norm(reshape(double(v), [], 1));
end
