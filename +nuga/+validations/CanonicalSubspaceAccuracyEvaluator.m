classdef CanonicalSubspaceAccuracyEvaluator < nuga.validations.CanonicalEvaluatorBase
    %CANONICALSUBSPACEACCURACYEVALUATOR Subspace (blade) benchmarks on one canonical (diagonal) quadratic space.
    %   Port of validations/canonical_subspace.py (C# CanonicalSubspaceAccuracyEvaluator):
    %   structural benchmarks, the generic nuga.validations.QuadraticSubspaceSuite and the
    %   optimized metric cross kernels, run on every canonical test space of
    %   nuga.validations.CanonicalEvaluatorBase.getSpaces.
    %
    %   ev = nuga.validations.CanonicalSubspaceAccuracyEvaluator(space, spaceName, trials = 1000, seed = 42, verbose = false)
    %   results = nuga.validations.CanonicalSubspaceAccuracyEvaluator.runFullBenchmarks(dims, trials, seed, verbose)
    %
    %   Reuse by other evaluators (Python "run_x = CanonicalSubspaceAccuracyEvaluator.run_x"):
    %   the body of every benchmark and of rsub is the Static, Hidden method <name>On(ev, ...),
    %   and the instance method only calls it. The bodies reach everything through ev (Space,
    %   N, Trials, Random, Reference, printResults, rsub), so the borrowing class's overrides apply.
    %
    %   Porting notes
    %   - Python len(sub) / sub[i] are SubspaceDimensions / basisVector(i) (1-based); list
    %     results (basisVectorsAsSubspaces, ...) are cell arrays, spanningVectors a matrix.
    %   - "except RuntimeError: pass" catches the RuntimeError family
    %     (GrassmannChecks.INVALID_OPERATION_EXCEPTION: RuntimeError, NotImplementedError) and rethrows the rest;
    %     "except MemoryError: raise" rethrows MATLAB out-of-memory errors.

    properties (SetAccess = protected)
        Suite   % nuga.validations.QuadraticSubspaceSuite on Space and Reference
    end

    methods
        function obj = CanonicalSubspaceAccuracyEvaluator(varargin)
            %CANONICALSUBSPACEACCURACYEVALUATOR CanonicalSubspaceAccuracyEvaluator(space, spaceName, trials = 1000, seed = 42, verbose = false)
            obj@nuga.validations.CanonicalEvaluatorBase(varargin{:});
            obj.Suite = nuga.validations.QuadraticSubspaceSuite(obj.Space, obj.Reference, obj.Random, ...
                obj.Trials, @(varargin) obj.printResults(varargin{:}));
        end

        function list = benchmarks(obj)
            %BENCHMARKS The benchmarks in the C# order (cell of function handles).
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
                @() obj.runTimesDivideBenchmark()
                @() obj.runLocalWorldCoordinateRoundtripBenchmark()
                @() obj.runToWorldCoordinatesInSubspaceBenchmark()
                @() obj.runGapDistanceBenchmark()
                @() obj.runOperatorsMatchMethodsBenchmark()
                @() obj.runOperatorsUnaryPlusBenchmark()
                @() obj.runMapUsingIsometryBenchmark()
                @() obj.runAlignWithBasisBenchmark()
                @() obj.runGetBivectorMatrixSkewBenchmark()
                @() obj.runToGaTextBenchmark()
                @() obj.runPseudoscalarBenchmark()
                @() obj.runToVectorBenchmark()
                @() obj.runSpanningVectorsBenchmark()
                @() obj.runEnumerationBenchmark()
                @() obj.runEuclideanHyperplaneNormalBenchmark()
                @() obj.runSetSpaceBenchmark()
                @() obj.runFilterBasisVectorsBenchmark()
                @() obj.runBasisVectorsAsSubspacesBenchmark()
                @() obj.Suite.runAll()
                @() obj.runOptimizedMetricCrossKernelsBenchmark()
                }.';
        end

        function s = rsub(obj, k)
            %RSUB Random grade-k blade of the space.
            s = nuga.validations.CanonicalSubspaceAccuracyEvaluator.rsubOn(obj, k);
        end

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

        function runLocalWorldCoordinateRoundtripBenchmark(obj)
            %RUNLOCALWORLDCOORDINATEROUNDTRIPBENCHMARK Local <-> World Roundtrip.
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runLocalWorldCoordinateRoundtripBenchmarkOn(obj);
        end

        function runToWorldCoordinatesInSubspaceBenchmark(obj)
            %RUNTOWORLDCOORDINATESINSUBSPACEBENCHMARK ToWorldCoordinates in Subspace.
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runToWorldCoordinatesInSubspaceBenchmarkOn(obj);
        end

        function runGapDistanceBenchmark(obj)
            %RUNGAPDISTANCEBENCHMARK Gap Distance.
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runGapDistanceBenchmarkOn(obj);
        end

        function runOperatorsMatchMethodsBenchmark(obj)
            %RUNOPERATORSMATCHMETHODSBENCHMARK Operators vs methods.
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runOperatorsMatchMethodsBenchmarkOn(obj);
        end

        function runOperatorsUnaryPlusBenchmark(obj)
            %RUNOPERATORSUNARYPLUSBENCHMARK Unary Plus.
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runOperatorsUnaryPlusBenchmarkOn(obj);
        end

        function runMapUsingIsometryBenchmark(obj)
            %RUNMAPUSINGISOMETRYBENCHMARK MapUsing Isometry Preserves Magnitude (pseudo-Euclidean metrics).
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runMapUsingIsometryBenchmarkOn(obj);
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

        function runSetSpaceBenchmark(obj)
            %RUNSETSPACEBENCHMARK SetSpace.
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runSetSpaceBenchmarkOn(obj);
        end

        function runFilterBasisVectorsBenchmark(obj)
            %RUNFILTERBASISVECTORSBENCHMARK FilterBasisVectors.
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runFilterBasisVectorsBenchmarkOn(obj);
        end

        function runBasisVectorsAsSubspacesBenchmark(obj)
            %RUNBASISVECTORSASSUBSPACESBENCHMARK Basis/Spanning Vectors as Subspaces.
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runBasisVectorsAsSubspacesBenchmarkOn(obj);
        end

        function runOptimizedMetricCrossKernelsBenchmark(obj)
            %RUNOPTIMIZEDMETRICCROSSKERNELSBENCHMARK GetMetricCross{Matrix,Vector}Optimized accuracy and bit identity.
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runOptimizedMetricCrossKernelsBenchmarkOn(obj);
        end
    end

    methods (Static)
        function results = runFullBenchmarks(dimensionsList, trials, seed, verbose)
            %RUNFULLBENCHMARKS Every canonical test space of every dimension; returns the results (cell).
            %   runFullBenchmarks(dimensionsList, trials = 1000, seed = 42, verbose = true)
            if nargin < 2 || isempty(trials), trials = 1000; end
            if nargin < 3 || isempty(seed), seed = 42; end
            if nargin < 4 || isempty(verbose), verbose = true; end
            results = {};
            for n = double(dimensionsList(:).')
                [names, spaces] = nuga.validations.CanonicalSpaceAccuracyEvaluator.spaceList(n, seed);
                for t = 1:numel(spaces)
                    ev = nuga.validations.CanonicalSubspaceAccuracyEvaluator(spaces{t}, names{t}, trials, seed, verbose);
                    results = [results, ev.runFullBenchmark()]; %#ok<AGROW>
                end
            end
        end
    end

    methods (Static, Hidden)
        function s = rsubOn(ev, k)
            %RSUBON Body of rsub.
            s = ev.Space.randomSubspace(k, ev.Random.Generator);
        end

        function runConstructorBenchmarkOn(ev)
            %RUNCONSTRUCTORBENCHMARKON Body of runConstructorBenchmark.
            n = ev.N;
            s = nuga.validations.DataStatistics();
            k = min(n, 3);
            for t = 1:ev.Trials
                sub = ev.Space.subspace(ev.Random.realMatrix(n, k), 2.0);
                err = double(~sub.isValid());
                err = err + double(sub.SubspaceDimensions ~= k);
                err = err + double(sub.SpaceDimensions ~= n);
                err = err + double(~isfinite(sub.Weight));
                err = err + fro(sub.BasisMatrix.' * sub.BasisMatrix - eye(k));
                s.add(err);
            end
            ev.printResults('Constructor (QᵀQ = I)', s);
        end

        function runConstructorAssumeOrthonormalBenchmarkOn(ev)
            %RUNCONSTRUCTORASSUMEORTHONORMALBENCHMARKON Body of runConstructorAssumeOrthonormalBenchmark.
            n = ev.N;
            s = nuga.validations.DataStatistics();
            k = min(n, 2);
            for t = 1:ev.Trials
                [q, ~] = qr(ev.Random.realMatrix(n, k), 'econ');
                q = q(:, 1:k);
                w = 1.0 + 3.0 * ev.Random.nextDouble();
                sub = ev.Space.subspace(q, w, true);
                s.add(abs(sub.Weight - w) + double(~sub.isValid()));
            end
            ev.printResults('Constructor With AssumeOrthonormal', s);
        end

        function runScalarSubspaceBenchmarkOn(ev)
            %RUNSCALARSUBSPACEBENCHMARKON Body of runScalarSubspaceBenchmark.
            s = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                w = 1.0 + 5.0 * ev.Random.nextDouble();
                sc = ev.Space.scalar(w);
                err = double(sc.SubspaceDimensions ~= 0) + double(sc.SpaceDimensions ~= ev.N) + double(~sc.isScalar());
                s.add(err + abs(sc.Weight - w));
            end
            ev.printResults('Scalar Subspace', s);
        end

        function runVectorSubspaceBenchmarkOn(ev)
            %RUNVECTORSUBSPACEBENCHMARKON Body of runVectorSubspaceBenchmark.
            s = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                v = ev.Random.realVector(ev.N);
                w = 1.0 + 2.0 * ev.Random.nextDouble();
                sub = ev.Space.vector(v, 'Weight', w);
                err = double(sub.SubspaceDimensions ~= 1) + double(~sub.isVector());
                err = err + abs(sub.Weight - w * l2(v)) + abs(l2(sub.BasisMatrix(:, 1)) - 1.0);
                s.add(err);
            end
            ev.printResults('Vector Subspace', s);
        end

        function runZeroVectorBenchmarkOn(ev)
            %RUNZEROVECTORBENCHMARKON Body of runZeroVectorBenchmark.
            s = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                s.add(abs(ev.Space.vector(zeros(ev.N, 1)).Weight));
            end
            ev.printResults('Zero Vector Subspace', s);
        end

        function runGradeQueriesBenchmarkOn(ev)
            %RUNGRADEQUERIESBENCHMARKON Body of runGradeQueriesBenchmark.
            sp = ev.Space;
            n = ev.N;
            err = 0.0;
            sc = sp.scalar();
            err = err + double(~sc.isScalar() || sc.isVector() || sc.Grade ~= 0);
            if n >= 1
                v = sp.basisSubspace(1);
                err = err + double(~v.isVector() || v.isScalar() || v.isBivector() || v.Grade ~= 1);
            end
            if n >= 2
                b = sp.basisSubspace(1, 2);
                err = err + double(~b.isBivector() || b.isVector() || b.Grade ~= 2);
            end
            if n >= 3
                tv = sp.basisSubspace(1, 2, 3);
                err = err + double(~tv.isTrivector() || tv.Grade ~= 3);
            end
            s = nuga.validations.DataStatistics();
            s.add(err);
            ev.printResults('Grade Queries', s);
        end

        function runDualSubspaceDimensionsBenchmarkOn(ev)
            %RUNDUALSUBSPACEDIMENSIONSBENCHMARKON Body of runDualSubspaceDimensionsBenchmark.
            k = min(ev.N, 3);
            sub = ev.Space.basisSubspace(1:k);
            s = nuga.validations.DataStatistics();
            s.add(abs(sub.DualSubspaceDimensions - (ev.N - k)));
            ev.printResults('DualSubspaceDimensions', s);
        end

        function runSetWeightBenchmarkOn(ev)
            %RUNSETWEIGHTBENCHMARKON Body of runSetWeightBenchmark.
            s = nuga.validations.DataStatistics();
            k = min(ev.N, 2);
            for t = 1:ev.Trials
                sub = ev.rsub(k);
                w = 1.0 + 10.0 * ev.Random.nextDouble();
                m = sub.withWeight(w);
                s.add(abs(m.Weight - w) + double(~m.isSameSpan(sub)));
            end
            ev.printResults('WithWeight', s);
        end

        function runNegativeBenchmarkOn(ev)
            %RUNNEGATIVEBENCHMARKON Body of runNegativeBenchmark.
            s = nuga.validations.DataStatistics();
            k = min(ev.N, 2);
            for t = 1:ev.Trials
                sub = ev.rsub(k);
                neg = sub.negative();
                s.add(abs(neg.Weight + sub.Weight) + double(~neg.isSameSpan(sub)) + double(~neg.isNegativeSubspace(sub)));
            end
            ev.printResults('Negative', s);
        end

        function runTimesDivideBenchmarkOn(ev)
            %RUNTIMESDIVIDEBENCHMARKON Body of runTimesDivideBenchmark.
            s = nuga.validations.DataStatistics();
            k = min(ev.N, 2);
            for t = 1:ev.Trials
                sub = ev.rsub(k);
                f = 0.5 + 3.0 * ev.Random.nextDouble();
                s.add(abs(sub.times(f).Weight - sub.Weight * f) + abs(sub.divide(f).Weight - sub.Weight / f));
            end
            ev.printResults('Times/Divide', s);
        end

        function runLocalWorldCoordinateRoundtripBenchmarkOn(ev)
            %RUNLOCALWORLDCOORDINATEROUNDTRIPBENCHMARKON Body of runLocalWorldCoordinateRoundtripBenchmark.
            s = nuga.validations.DataStatistics();
            k = min(ev.N, 3);
            for t = 1:ev.Trials
                sub = ev.rsub(k);
                local = ev.Random.realVector(k);
                recovered = sub.toLocalCoordinates(sub.toWorldCoordinates(local));
                s.add(l2(recovered(:) - local));
            end
            ev.printResults('Local ↔ World Roundtrip', s);
        end

        function runToWorldCoordinatesInSubspaceBenchmarkOn(ev)
            %RUNTOWORLDCOORDINATESINSUBSPACEBENCHMARKON Body of runToWorldCoordinatesInSubspaceBenchmark.
            s = nuga.validations.DataStatistics();
            k = min(ev.N, 3);
            for t = 1:ev.Trials
                sub = ev.rsub(k);
                local = ev.Random.realVector(k);
                s.add(double(~sub.containsVector(sub.toWorldCoordinates(local))));
            end
            ev.printResults('ToWorldCoordinates ∈ Subspace', s);
        end

        function runGapDistanceBenchmarkOn(ev)
            %RUNGAPDISTANCEBENCHMARKON Body of runGapDistanceBenchmark.
            s = nuga.validations.DataStatistics();
            k = min(ev.N, 2);
            for t = 1:ev.Trials
                s1 = ev.rsub(k);
                s2 = ev.rsub(k);
                gap = s1.getGapDistance(s2);
                gapReverse = s2.getGapDistance(s1);
                same = s1.getGapDistance(s1.randomizeBasis(ev.Random.Generator));
                s.add(max(0.0, -gap) + max(0.0, gap - 1.0) + abs(gap - gapReverse) + same);
            end
            ev.printResults('Gap Distance', s);
        end

        function runOperatorsMatchMethodsBenchmarkOn(ev)
            %RUNOPERATORSMATCHMETHODSBENCHMARKON Body of runOperatorsMatchMethodsBenchmark.
            s = nuga.validations.DataStatistics();
            k = min(ev.N, 2);
            for t = 1:ev.Trials
                sub = ev.rsub(k);
                f = 0.5 + 3.0 * ev.Random.nextDouble();
                neg = -sub;
                scaled = sub * f;
                divided = sub / f;
                err = abs(neg.Weight - sub.negative().Weight);
                err = err + abs(scaled.Weight - sub.times(f).Weight);
                err = err + abs(divided.Weight - sub.divide(f).Weight);
                s.add(err);
            end
            ev.printResults('Operators vs methods', s);
        end

        function runOperatorsUnaryPlusBenchmarkOn(ev)
            %RUNOPERATORSUNARYPLUSBENCHMARKON Body of runOperatorsUnaryPlusBenchmark.
            s = nuga.validations.DataStatistics();
            k = min(ev.N, 2);
            for t = 1:ev.Trials
                sub = ev.rsub(k);
                pos = +sub;
                s.add(double(~pos.isSameSpan(sub)) + abs(pos.Weight - sub.Weight));
            end
            ev.printResults('Unary Plus', s);
        end

        function runMapUsingIsometryBenchmarkOn(ev)
            %RUNMAPUSINGISOMETRYBENCHMARKON Body of runMapUsingIsometryBenchmark.
            if ~ev.Space.IsPseudoEuclidean
                return;
            end
            s = nuga.validations.DataStatistics();
            k = min(ev.N, 2);
            for t = 1:ev.Trials
                sub = ev.rsub(k);
                biv = ev.Space.randomBivector(ev.Random.Generator) * 0.1;
                r = biv.expAsMatrix();
                mapped = sub.mapUsing(r);
                weightSq = max(sub.Weight * sub.Weight, 5e-324);
                err = abs(mapped.magnitudeSquared() - sub.magnitudeSquared()) / weightSq;
                if ev.Space.IsEuclidean
                    err = err + abs(mapped.AbsWeight - sub.AbsWeight);
                end
                s.add(err);
            end
            ev.printResults('MapUsing Isometry Preserves Magnitude', s);
        end

        function runAlignWithBasisBenchmarkOn(ev)
            %RUNALIGNWITHBASISBENCHMARKON Body of runAlignWithBasisBenchmark.
            n = ev.N;
            s = nuga.validations.DataStatistics();
            k = min(n, 3);
            for t = 1:ev.Trials
                sub = ev.rsub(k);
                if ~ev.Space.IsEuclidean
                    try
                        [~, ~] = sub.alignWithBasis(k);
                        s.add(1.0);
                    catch ME
                        if strcmp(ME.identifier, 'nuga:NotImplementedError')
                            s.add(0.0);
                        else
                            s.add(10.0);
                        end
                    end
                    continue;
                end
                try
                    [aligned, similitude] = sub.alignWithBasis(k);
                    tm = similitude.getSimilarityMatrix();
                    err = double(~aligned.isValid());
                    err = err + double(aligned.SubspaceDimensions ~= sub.SubspaceDimensions);
                    err = err + abs(aligned.Weight - sub.Weight);
                    err = err + fro(tm.' * tm - eye(n));
                    if aligned.SubspaceDimensions == sub.SubspaceDimensions
                        err = err + fro(aligned.BasisMatrix - tm * sub.BasisMatrix);
                        for c = 1:min(k, aligned.SubspaceDimensions)
                            col = aligned.BasisMatrix(:, c);
                            if col(c) >= 0.0
                                unit = ev.Space.basisVector(c) * 1.0;
                            else
                                unit = ev.Space.basisVector(c) * -1.0;
                            end
                            err = err + l2(col - unit);
                        end
                    end
                    s.add(err);
                catch
                    s.add(10.0);
                end
            end
            ev.printResults('AlignWithBasis', s);
        end

        function runGetBivectorMatrixSkewBenchmarkOn(ev)
            %RUNGETBIVECTORMATRIXSKEWBENCHMARKON Body of runGetBivectorMatrixSkewBenchmark.
            if ev.N < 2
                return;
            end
            s = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                m = double(ev.Space.randomBivectorSubspace(ev.Random.Generator).getBivectorMatrix());
                err = fro(m + m.');
                try
                    ev.Space.basisSubspace(1).getBivectorMatrix();
                    err = err + 1.0;
                catch ME
                    if ~any(strcmp(ME.identifier, nuga.validations.GrassmannChecks.INVALID_OPERATION_EXCEPTION))
                        rethrow(ME);
                    end
                end
                s.add(err);
            end
            ev.printResults('GetBivectorMatrix Skew', s);
        end

        function runToGaTextBenchmarkOn(ev)
            %RUNTOGATEXTBENCHMARKON Body of runToGaTextBenchmark.
            s = nuga.validations.DataStatistics();
            k = min(ev.N, 2);
            for t = 1:ev.Trials
                sub = ev.rsub(k);
                checks = {@() isempty(sub.toGaText()), @() isempty(sub.toGaLatex()), ...
                    @() ~strcmp(ev.Space.scalarZero().toGaText(), '0')};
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
            ev.printResults('ToGaText / ToGaLaTeX', s);
        end

        function runPseudoscalarBenchmarkOn(ev)
            %RUNPSEUDOSCALARBENCHMARKON Body of runPseudoscalarBenchmark.
            if ev.Space.IsDegenerate
                return;
            end
            err = 0.0;
            err = err + double(~ismember(ev.Space.pseudoscalar().pseudoscalarOrientation(), [-1, 0, 1]));
            factor = ev.Space.pseudoscalar(2.0).pseudoscalarScalingFactor();
            err = err + double(isnan(factor) || abs(factor) < 1e-300);
            s = nuga.validations.DataStatistics();
            s.add(err);
            ev.printResults('Pseudoscalar', s);
        end

        function runToVectorBenchmarkOn(ev)
            %RUNTOVECTORBENCHMARKON Body of runToVectorBenchmark.
            s = nuga.validations.DataStatistics();
            n = ev.N;
            for t = 1:ev.Trials
                v = ev.Random.realVector(n);
                sub = ev.Space.vector(v, 'Weight', 2.0);
                vec = sub.toVector();
                vec = vec(:);
                err = l2(vec - 2.0 * v);
                arr = sub.toVectorAsArray1d();
                arr = arr(:);
                err = err + sum(abs(arr(1:min(n, end)) - vec(1:min(n, end))));
                if n >= 2
                    try
                        ev.Space.basisSubspace(1, 2).toVector();
                        err = err + 1.0;
                    catch ME
                        if ~any(strcmp(ME.identifier, nuga.validations.GrassmannChecks.INVALID_OPERATION_EXCEPTION))
                            rethrow(ME);
                        end
                    end
                end
                s.add(err);
            end
            ev.printResults('ToVector', s);
        end

        function runSpanningVectorsBenchmarkOn(ev)
            %RUNSPANNINGVECTORSBENCHMARKON Body of runSpanningVectorsBenchmark.
            k = min(ev.N, 3);
            if k == 0
                return;
            end
            s = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                sub = ev.rsub(k);
                span = sub.spanningVectors();
                err = abs(size(span, 2) - k);
                if ~ev.Space.subspace(span).isSameSpan(sub)
                    err = err + 1.0;
                end
                s.add(err);
            end
            ev.printResults('SpanningVectors Reconstruction', s);
        end

        function runEnumerationBenchmarkOn(ev)
            %RUNENUMERATIONBENCHMARKON Body of runEnumerationBenchmark.
            s = nuga.validations.DataStatistics();
            k = min(ev.N, 3);
            for t = 1:ev.Trials
                sub = ev.rsub(k);
                err = abs(sub.SubspaceDimensions - k);            % Python len(sub)
                for i = 1:k
                    err = err + l2(sub.basisVector(i) - sub.BasisMatrix(:, i));   % Python sub[i]
                end
                s.add(err);
            end
            ev.printResults('IReadOnlyList Enumeration', s);
        end

        function runEuclideanHyperplaneNormalBenchmarkOn(ev)
            %RUNEUCLIDEANHYPERPLANENORMALBENCHMARKON Body of runEuclideanHyperplaneNormalBenchmark.
            if ev.N < 2
                return;
            end
            hyper = ev.Space.basisSubspace(1:ev.N - 1);
            nrm = hyper.getEuclideanOrientedHyperplaneNormal();
            nrm = nrm(:);
            err = 0.0;
            for c = 1:hyper.SubspaceDimensions
                err = err + abs(nrm.' * hyper.BasisMatrix(:, c));
            end
            if ev.N >= 3
                try
                    ev.Space.basisSubspace(1).getEuclideanOrientedHyperplaneNormal();
                    err = err + 1.0;
                catch ME
                    if ~any(strcmp(ME.identifier, nuga.validations.GrassmannChecks.INVALID_OPERATION_EXCEPTION))
                        rethrow(ME);
                    end
                end
            end
            s = nuga.validations.DataStatistics();
            s.add(err);
            ev.printResults('Euclidean Hyperplane Normal', s);
        end

        function runSetSpaceBenchmarkOn(ev)
            %RUNSETSPACEBENCHMARKON Body of runSetSpaceBenchmark.
            s = nuga.validations.DataStatistics();
            k = min(ev.N, 2);
            for t = 1:ev.Trials
                sub = ev.rsub(k);
                moved = sub.setSpace(nuga.CanonicalQuadraticSpace.euclidean(ev.N));
                s.add(abs(moved.SubspaceDimensions - sub.SubspaceDimensions) + abs(moved.SpaceDimensions - sub.SpaceDimensions));
            end
            ev.printResults('SetSpace', s);
        end

        function runFilterBasisVectorsBenchmarkOn(ev)
            %RUNFILTERBASISVECTORSBENCHMARKON Body of runFilterBasisVectorsBenchmark.
            if ev.N < 3
                return;
            end
            sub = ev.Space.basisSubspace(1, 2, 3);
            e0 = ev.Space.basisVector(1);
            filtered = sub.filterBasisVectors(@(v) v(:).' * e0(:) > 0.5);
            s = nuga.validations.DataStatistics();
            s.add(double(~(filtered.SubspaceDimensions <= 3)));
            ev.printResults('FilterBasisVectors', s);
        end

        function runBasisVectorsAsSubspacesBenchmarkOn(ev)
            %RUNBASISVECTORSASSUBSPACESBENCHMARKON Body of runBasisVectorsAsSubspacesBenchmark.
            s = nuga.validations.DataStatistics();
            k = min(ev.N, 3);
            for t = 1:ev.Trials
                sub = ev.rsub(k);
                basisSubs = sub.basisVectorsAsSubspaces();
                err = abs(numel(basisSubs) - k);
                for c = 1:numel(basisSubs)
                    if ~basisSubs{c}.isVector()
                        err = err + 1.0;
                    end
                end
                err = err + abs(numel(sub.spanningVectorsAsSubspaces()) - k);
                s.add(err);
            end
            ev.printResults('Basis/Spanning Vectors as Subspaces', s);
        end

        function runOptimizedMetricCrossKernelsBenchmarkOn(ev)
            %RUNOPTIMIZEDMETRICCROSSKERNELSBENCHMARKON Body of runOptimizedMetricCrossKernelsBenchmark.
            chk = nuga.validations.QuadraticChecks();
            n = ev.N;
            rnd = ev.Random;
            accuracy = nuga.validations.DataStatistics();
            bits = nuga.validations.DataStatistics();
            mRef = ev.Reference.Metric;
            for t = 1:ev.Trials
                k = rnd.nextIn(1, n + 1);
                sub = ev.Space.subspace(chk.randomDense(rnd, n, k), 1.0);
                m = 1 + rnd.next(3);
                x = zeros(n, m);
                for c = 1:m
                    x(:, c) = chk.randomWideRangeArray(rnd, n);
                end
                v = chk.randomWideRangeArray(rnd, n);
                v = v(:);
                try
                    fast = sub.getMetricCrossMatrixOptimized(x);
                    exact = sub.getMetricCrossMatrix(x);
                    fastVector = sub.getMetricCrossVectorOptimized(v);
                    fastVector = fastVector(:);
                    exactVector = sub.getMetricCrossVector(v);
                    exactVector = exactVector(:);
                    expected = sub.BasisMatrix.' * mRef * x;
                    expectedVector = sub.BasisMatrix.' * (mRef * v);
                    accuracy.add(fro(fast - expected) / fro(x) + l2(fastVector - expectedVector) / l2(v));
                    mismatches = sum(fast(:) ~= exact(:)) + sum(fastVector ~= exactVector);
                    bits.add(mismatches);
                catch ME
                    nuga.validations.GrassmannChecks.rethrowIfMemory(ME);
                    accuracy.add(10.0);
                    bits.add(10.0);
                end
            end
            ev.printResults('GetMetricCross{Matrix,Vector}Optimized vs Qᵀ·M_ref·X (relative)', accuracy);
            ev.printResults('GetMetricCross{Matrix,Vector}Optimized bit identity with the deterministic kernel (Vector<double>.Count = 4)', bits);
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
