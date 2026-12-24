classdef SylvesterSubspaceAccuracyEvaluator < nuga.validations.SylvesterEvaluatorBase
    %SYLVESTERSUBSPACEACCURACYEVALUATOR Accuracy benchmarks of nuga.SylvesterSubspace on one test space.
    %   Port of validations/sylvester_subspace.py (C# Validations/Subspaces/
    %   SylvesterSubspaceAccuracyEvaluator.cs): the structural benchmarks of the canonical
    %   evaluator, the Sylvester-specific ones (relative local/world round trip, metric-orthogonal
    %   bases, magnitude-preserving isometries scaled by ||M||, kappa(G)-relative gap distance,
    %   SetSpace with span check) and the generic nuga.validations.QuadraticSubspaceSuite.
    %
    %   e = nuga.validations.SylvesterSubspaceAccuracyEvaluator(testSpace, trials, seed, verbose)
    %   results = e.runFullBenchmark()
    %   results = nuga.validations.SylvesterSubspaceAccuracyEvaluator.runFullBenchmarks(dims, trials, seed, verbose)
    %
    %   Porting notes
    %   - Python binds the benchmarks shared verbatim with CanonicalSubspaceAccuracyEvaluator
    %     (rsub = _Can.rsub, run_x = _Can.run_x). Here each is a method that calls the canonical
    %     Static Hidden body nuga.validations.CanonicalSubspaceAccuracyEvaluator.<name>On(obj),
    %     which resolves obj.rsub, obj.Space, ... on this class, as the bound Python functions do.
    %   - Python len(sub) and sub[i] are SubspaceDimensions and BasisMatrix(:, i).
    %   - The helpers fro and l2 of quadratic_subspace_suite are Static Hidden fro, l2 here.

    properties (SetAccess = protected)
        Suite       % nuga.validations.QuadraticSubspaceSuite
    end

    methods
        function obj = SylvesterSubspaceAccuracyEvaluator(testSpace, trials, seed, verbose)
            %SYLVESTERSUBSPACEACCURACYEVALUATOR Evaluator for one nuga.validations.SylvesterTestSpace.
            if nargin < 2 || isempty(trials), trials = 1000; end
            if nargin < 3 || isempty(seed), seed = 42; end
            if nargin < 4 || isempty(verbose), verbose = false; end
            obj@nuga.validations.SylvesterEvaluatorBase(testSpace, trials, seed, verbose);
            obj.Suite = nuga.validations.QuadraticSubspaceSuite(obj.Space, obj.Reference, obj.Random, obj.Trials, ...
                @(name, stats) obj.printResults(name, stats));
        end

        function list = benchmarks(obj)
            %BENCHMARKS The benchmarks in the C# RunFullBenchmark order (cell of function handles).
            list = {
                @() obj.runConstructorBenchmark(), @() obj.runConstructorAssumeOrthonormalBenchmark(), @() obj.runScalarSubspaceBenchmark(), ...
                @() obj.runVectorSubspaceBenchmark(), @() obj.runZeroVectorBenchmark(), @() obj.runGradeQueriesBenchmark(), ...
                @() obj.runDualSubspaceDimensionsBenchmark(), @() obj.runSetWeightBenchmark(), @() obj.runNegativeBenchmark(), ...
                @() obj.runTimesDivideBenchmark(), @() obj.runSylvesterMetricOrthogonalBasisBenchmark(), ...
                @() obj.runLocalWorldCoordinateRoundtripBenchmark(), @() obj.runToWorldCoordinatesInSubspaceBenchmark(), ...
                @() obj.runGapDistanceBenchmark(), @() obj.runOperatorsMatchMethodsBenchmark(), @() obj.runOperatorsUnaryPlusBenchmark(), ...
                @() obj.runMapUsingIsometryBenchmark(), @() obj.runAlignWithBasisBenchmark(), @() obj.runGetBivectorMatrixSkewBenchmark(), ...
                @() obj.runToGaTextBenchmark(), @() obj.runPseudoscalarBenchmark(), @() obj.runToVectorBenchmark(), ...
                @() obj.runSpanningVectorsBenchmark(), @() obj.runEnumerationBenchmark(), @() obj.runEuclideanHyperplaneNormalBenchmark(), ...
                @() obj.runSetSpaceBenchmark(), @() obj.runFilterBasisVectorsBenchmark(), @() obj.runBasisVectorsAsSubspacesBenchmark(), ...
                @() obj.Suite.runAll()};
        end
    end

    % ============================================================================== helpers
    methods (Hidden)
        function sub = rsub(obj, k)
            %RSUB A random grade-k subspace (canonical rsub).
            sub = nuga.validations.CanonicalSubspaceAccuracyEvaluator.rsubOn(obj, k);
        end

        function x = gramScale(obj, k)
            %GRAMSCALE ||M||^k.
            x = obj.MetricNorm ^ k;
        end

        function x = weightedGramScale(obj, sub)
            %WEIGHTEDGRAMSCALE max(w^2, tiny) ||M||^k.
            x = max(sub.Weight * sub.Weight, 5e-324) * obj.gramScale(sub.SubspaceDimensions);
        end

        function e = offDiagonalGramError(obj, w)
            %OFFDIAGONALGRAMERROR ||offdiag(W'MW)||_F / (||M|| ||W||_F^2).
            g = w.' * obj.ReferenceMetric * w;
            off = g - diag(diag(g));
            e = norm(off, 'fro') / (obj.MetricNorm * max(nuga.validations.SylvesterSubspaceAccuracyEvaluator.fro(w) ^ 2, 5e-324));
        end

        function c = gramConditionNumber(obj, sub)
            %GRAMCONDITIONNUMBER max(1, s_max / s_min) of the metric Gram matrix (Inf when singular).
            if sub.SubspaceDimensions == 0
                c = 1.0;
                return;
            end
            q = sub.BasisMatrix;
            sv = svd(q.' * obj.ReferenceMetric * q);
            if sv(end) > 0.0
                c = max(1.0, sv(1) / sv(end));
            else
                c = Inf;
            end
        end
    end

    % ================================================================== Sylvester benchmarks
    methods
        function runSylvesterMetricOrthogonalBasisBenchmark(obj)
            %RUNSYLVESTERMETRICORTHOGONALBASISBENCHMARK EVD and MGS metric-orthogonal bases of a subspace.
            evd = nuga.validations.DataStatistics();
            mgs = nuga.validations.DataStatistics();
            mgsTested = 0;
            k = min(obj.N, 3);
            span = @nuga.validations.SylvesterSubspaceAccuracyEvaluator.spanResidual;
            for t = 1:obj.Trials
                sub = obj.rsub(k);
                q = sub.BasisMatrix;
                projector = q * q.';
                try
                    w = sub.getMetricOrthogonalBasis();
                    evd.add(obj.offDiagonalGramError(w) + span(projector, w));
                catch
                    evd.add(10.0);
                end
                try
                    w = sub.getMetricOrthogonalBasisViaMgs();
                    mgs.add(obj.offDiagonalGramError(w) + span(projector, w));
                    mgsTested = mgsTested + 1;
                catch ME
                    if ~ismember(ME.identifier, nuga.validations.GrassmannChecks.INVALID_OPERATION_EXCEPTION)   % Python except RuntimeError
                        mgs.add(10.0);
                        mgsTested = mgsTested + 1;
                    end
                end
            end
            obj.printResults('SylvesterSubspace.GetMetricOrthogonalBasis (diagonal Gram + span)', evd);
            if mgsTested > 0
                obj.printResults('SylvesterSubspace.GetMetricOrthogonalBasisViaMgs (diagonal Gram + span)', mgs);
            end
        end

        function runLocalWorldCoordinateRoundtripBenchmark(obj)
            %RUNLOCALWORLDCOORDINATEROUNDTRIPBENCHMARK toLocalCoordinates(toWorldCoordinates(x)) = x (relative).
            L = @nuga.validations.SylvesterSubspaceAccuracyEvaluator.l2;
            s = nuga.validations.DataStatistics();
            k = min(obj.N, 3);
            for t = 1:obj.Trials
                sub = obj.rsub(k);
                local = obj.Random.realVector(k);
                world = sub.toWorldCoordinates(local);
                back = sub.toLocalCoordinates(world);
                s.add(L(back(:) - local) / L(local));
            end
            obj.printResults('Local ↔ World Roundtrip', s);
        end

        function runGapDistanceBenchmark(obj)
            %RUNGAPDISTANCEBENCHMARK Gap distance in [0, 1], symmetric (squared, relative to kappa(G)), 0 to itself.
            s = nuga.validations.DataStatistics();
            k = min(obj.N, 2);
            for t = 1:obj.Trials
                s1 = obj.rsub(k);
                s2 = obj.rsub(k);
                k1 = obj.gramConditionNumber(s1);
                conditioning = max(k1, obj.gramConditionNumber(s2));
                gap = s1.getGapDistance(s2);
                gapReverse = s2.getGapDistance(s1);
                same = s1.getGapDistance(s1.randomizeBasis(obj.Random.Generator));
                err = max(0.0, -gap) + max(0.0, gap - 1.0);
                err = err + abs(gap * gap - gapReverse * gapReverse) / conditioning;
                err = err + same * same / k1;
                s.add(err);
            end
            obj.printResults('Gap Distance (squared, relative to κ(G))', s);
        end

        function runMapUsingIsometryBenchmark(obj)
            %RUNMAPUSINGISOMETRYBENCHMARK mapUsing an isometry preserves the magnitude (relative).
            if ~obj.Space.IsPseudoEuclidean
                return;
            end
            s = nuga.validations.DataStatistics();
            k = min(obj.N, 2);
            for t = 1:obj.Trials
                try
                    sub = obj.rsub(k);
                    b = obj.Space.randomBivector(obj.Random.Generator) * (0.1 / obj.MetricNorm);
                    r = b.expAsMatrix();
                    mapped = sub.mapUsing(r);
                    amplification = max(1.0, norm(r, 2)) ^ (2 * k);
                    err = abs(mapped.magnitudeSquared() - sub.magnitudeSquared()) / (obj.weightedGramScale(sub) * amplification);
                    if obj.Space.IsEuclidean
                        err = err + abs(mapped.AbsWeight - sub.AbsWeight);
                    end
                    s.add(err);
                catch
                    s.add(10.0);
                end
            end
            obj.printResults('MapUsing Isometry Preserves Magnitude (relative)', s);
        end

        function runSetSpaceBenchmark(obj)
            %RUNSETSPACEBENCHMARK setSpace(Euclidean) keeps the dimensions and the span.
            s = nuga.validations.DataStatistics();
            k = min(obj.N, 2);
            newSpace = nuga.SylvesterQuadraticSpace.euclidean(obj.N);
            for t = 1:obj.Trials
                sub = obj.rsub(k);
                moved = sub.setSpace(newSpace);
                err = abs(moved.SubspaceDimensions - sub.SubspaceDimensions) + abs(moved.SpaceDimensions - sub.SpaceDimensions);
                err = err + double(~moved.isSameSpan(sub.setSpace(newSpace)));
                s.add(err);
            end
            obj.printResults('SetSpace', s);
        end
    end

    % ============================== benchmarks shared verbatim with CanonicalSubspaceAccuracyEvaluator
    %   Python binds these functions of CanonicalSubspaceAccuracyEvaluator to this class; here each calls the
    %   canonical Static Hidden body <name>On(obj), which reaches the members of this object.
    methods
        function runConstructorBenchmark(obj)
            %RUNCONSTRUCTORBENCHMARK Constructor (Q'Q = I).
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runConstructorBenchmarkOn(obj);
        end

        function runConstructorAssumeOrthonormalBenchmark(obj)
            %RUNCONSTRUCTORASSUMEORTHONORMALBENCHMARK Constructor With AssumeOrthonormal.
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runConstructorAssumeOrthonormalBenchmarkOn(obj);
        end

        function runScalarSubspaceBenchmark(obj)
            %RUNSCALARSUBSPACEBENCHMARK Scalar Subspace.
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runScalarSubspaceBenchmarkOn(obj);
        end

        function runVectorSubspaceBenchmark(obj)
            %RUNVECTORSUBSPACEBENCHMARK Vector Subspace.
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runVectorSubspaceBenchmarkOn(obj);
        end

        function runZeroVectorBenchmark(obj)
            %RUNZEROVECTORBENCHMARK Zero Vector Subspace.
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runZeroVectorBenchmarkOn(obj);
        end

        function runGradeQueriesBenchmark(obj)
            %RUNGRADEQUERIESBENCHMARK Grade Queries.
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runGradeQueriesBenchmarkOn(obj);
        end

        function runDualSubspaceDimensionsBenchmark(obj)
            %RUNDUALSUBSPACEDIMENSIONSBENCHMARK DualSubspaceDimensions.
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runDualSubspaceDimensionsBenchmarkOn(obj);
        end

        function runSetWeightBenchmark(obj)
            %RUNSETWEIGHTBENCHMARK WithWeight.
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runSetWeightBenchmarkOn(obj);
        end

        function runNegativeBenchmark(obj)
            %RUNNEGATIVEBENCHMARK Negative.
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runNegativeBenchmarkOn(obj);
        end

        function runTimesDivideBenchmark(obj)
            %RUNTIMESDIVIDEBENCHMARK Times/Divide.
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runTimesDivideBenchmarkOn(obj);
        end

        function runToWorldCoordinatesInSubspaceBenchmark(obj)
            %RUNTOWORLDCOORDINATESINSUBSPACEBENCHMARK ToWorldCoordinates in Subspace.
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runToWorldCoordinatesInSubspaceBenchmarkOn(obj);
        end

        function runOperatorsMatchMethodsBenchmark(obj)
            %RUNOPERATORSMATCHMETHODSBENCHMARK Operators vs methods.
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runOperatorsMatchMethodsBenchmarkOn(obj);
        end

        function runOperatorsUnaryPlusBenchmark(obj)
            %RUNOPERATORSUNARYPLUSBENCHMARK Unary Plus.
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runOperatorsUnaryPlusBenchmarkOn(obj);
        end

        function runAlignWithBasisBenchmark(obj)
            %RUNALIGNWITHBASISBENCHMARK AlignWithBasis (throws NotImplementedError off the Euclidean metric).
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runAlignWithBasisBenchmarkOn(obj);
        end

        function runGetBivectorMatrixSkewBenchmark(obj)
            %RUNGETBIVECTORMATRIXSKEWBENCHMARK GetBivectorMatrix Skew.
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runGetBivectorMatrixSkewBenchmarkOn(obj);
        end

        function runToGaTextBenchmark(obj)
            %RUNTOGATEXTBENCHMARK ToGaText / ToGaLaTeX.
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runToGaTextBenchmarkOn(obj);
        end

        function runPseudoscalarBenchmark(obj)
            %RUNPSEUDOSCALARBENCHMARK Pseudoscalar (non-degenerate metrics).
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runPseudoscalarBenchmarkOn(obj);
        end

        function runToVectorBenchmark(obj)
            %RUNTOVECTORBENCHMARK ToVector.
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runToVectorBenchmarkOn(obj);
        end

        function runSpanningVectorsBenchmark(obj)
            %RUNSPANNINGVECTORSBENCHMARK SpanningVectors Reconstruction.
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runSpanningVectorsBenchmarkOn(obj);
        end

        function runEnumerationBenchmark(obj)
            %RUNENUMERATIONBENCHMARK IReadOnlyList Enumeration.
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runEnumerationBenchmarkOn(obj);
        end

        function runEuclideanHyperplaneNormalBenchmark(obj)
            %RUNEUCLIDEANHYPERPLANENORMALBENCHMARK Euclidean Hyperplane Normal.
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runEuclideanHyperplaneNormalBenchmarkOn(obj);
        end

        function runFilterBasisVectorsBenchmark(obj)
            %RUNFILTERBASISVECTORSBENCHMARK FilterBasisVectors.
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runFilterBasisVectorsBenchmarkOn(obj);
        end

        function runBasisVectorsAsSubspacesBenchmark(obj)
            %RUNBASISVECTORSASSUBSPACESBENCHMARK Basis/Spanning Vectors as Subspaces.
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runBasisVectorsAsSubspacesBenchmarkOn(obj);
        end
    end

    % ================================================================================= static
    methods (Static)
        function results = runFullBenchmarks(dimensionsList, trials, seed, verbose)
            %RUNFULLBENCHMARKS Run every Sylvester test space of each dimension; return the results.
            if nargin < 2 || isempty(trials), trials = 1000; end
            if nargin < 3 || isempty(seed), seed = 42; end
            if nargin < 4 || isempty(verbose), verbose = true; end
            results = nuga.validations.SylvesterEvaluatorBase.runFamily( ...
                @(ts, tr, sd, vb) nuga.validations.SylvesterSubspaceAccuracyEvaluator(ts, tr, sd, vb), ...
                dimensionsList, trials, seed, verbose);
        end
    end

    methods (Static, Hidden)
        function x = fro(a)
            %FRO Frobenius norm (quadratic_subspace_suite fro).
            x = norm(double(a), 'fro');
        end

        function x = l2(v)
            %L2 2-norm of the flattened array (quadratic_subspace_suite l2).
            x = norm(double(v(:)));
        end

        function x = spanResidual(projector, w)
            %SPANRESIDUAL ||W - P W||_F / ||W||_F.
            x = norm(w - projector * w, 'fro') / max(norm(w, 'fro'), 5e-324);
        end
    end
end
