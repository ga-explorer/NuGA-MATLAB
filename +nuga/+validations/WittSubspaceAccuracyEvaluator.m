classdef WittSubspaceAccuracyEvaluator < nuga.validations.WittEvaluatorBase
    %WITTSUBSPACEACCURACYEVALUATOR Accuracy benchmarks of nuga.WittSubspace on one named Witt space.
    %   Port of validations/witt_subspace.py (C# Validations/Subspaces/WittSubspaceAccuracyEvaluator.cs):
    %   the structural benchmarks of the canonical evaluator, SetSpace, the Witt null-pair / tail
    %   structure and the generic nuga.validations.QuadraticSubspaceSuite on every Witt test space.
    %
    %   e = nuga.validations.WittSubspaceAccuracyEvaluator(space, spaceName, trials, seed, verbose)
    %   results = e.runFullBenchmark()
    %   results = nuga.validations.WittSubspaceAccuracyEvaluator.runFullBenchmarks(dims, trials, seed, verbose)
    %
    %   Porting notes
    %   - Python binds the benchmarks shared verbatim with CanonicalSubspaceAccuracyEvaluator
    %     (rsub = _Can.rsub, run_x = _Can.run_x). Here each is a method that calls the canonical
    %     Static Hidden body nuga.validations.CanonicalSubspaceAccuracyEvaluator.<name>On(obj),
    %     which resolves obj.rsub, obj.Space, ... on this class, as the bound Python functions do.
    %   - Basis indices are 1-based: Python basis_vector(2 i), basis_vector(2 i + 1) for the null
    %     pair i = 0..r-1 are basisVector(2 i + 1), basisVector(2 i + 2) here.

    properties (SetAccess = protected)
        Suite       % nuga.validations.QuadraticSubspaceSuite
    end

    methods
        function obj = WittSubspaceAccuracyEvaluator(space, spaceName, trials, seed, verbose)
            %WITTSUBSPACEACCURACYEVALUATOR Evaluator for one Witt space and its name.
            if nargin < 3, trials = []; end
            if nargin < 4, seed = []; end
            if nargin < 5, verbose = []; end
            obj@nuga.validations.WittEvaluatorBase(space, spaceName, trials, seed, verbose);
            obj.Suite = nuga.validations.QuadraticSubspaceSuite(space, obj.Reference, obj.Random, obj.Trials, ...
                @(name, stats) obj.printResults(name, stats));
        end

        function list = benchmarks(obj)
            %BENCHMARKS The benchmarks in the C# RunFullBenchmark order (cell of function handles).
            list = {
                @() obj.runConstructorBenchmark(), @() obj.runConstructorAssumeOrthonormalBenchmark(), @() obj.runScalarSubspaceBenchmark(), ...
                @() obj.runVectorSubspaceBenchmark(), @() obj.runZeroVectorBenchmark(), @() obj.runGradeQueriesBenchmark(), ...
                @() obj.runDualSubspaceDimensionsBenchmark(), @() obj.runSetWeightBenchmark(), @() obj.runNegativeBenchmark(), ...
                @() obj.runTimesDivideBenchmark(), @() obj.runLocalWorldCoordinateRoundtripBenchmark(), ...
                @() obj.runToWorldCoordinatesInSubspaceBenchmark(), @() obj.runOperatorsMatchMethodsBenchmark(), ...
                @() obj.runOperatorsUnaryPlusBenchmark(), @() obj.runGetBivectorMatrixSkewBenchmark(), @() obj.runToGaTextBenchmark(), ...
                @() obj.runPseudoscalarBenchmark(), @() obj.runToVectorBenchmark(), @() obj.runSpanningVectorsBenchmark(), ...
                @() obj.runEnumerationBenchmark(), @() obj.runEuclideanHyperplaneNormalBenchmark(), @() obj.runSetSpaceBenchmark(), ...
                @() obj.runFilterBasisVectorsBenchmark(), @() obj.runBasisVectorsAsSubspacesBenchmark(), ...
                @() obj.Suite.runAll(), @() obj.runWittNullPairStructureBenchmark()};
        end
    end

    methods (Hidden)
        function sub = rsub(obj, k)
            %RSUB A random grade-k subspace (canonical rsub).
            sub = nuga.validations.CanonicalSubspaceAccuracyEvaluator.rsubOn(obj, k);
        end
    end

    % ======================================================================= Witt benchmarks
    methods
        function runSetSpaceBenchmark(obj)
            %RUNSETSPACEBENCHMARK setSpace onto the Euclidean Witt space keeps both dimensions and the span.
            space = nuga.WittQuadraticSpace.euclidean(obj.N);
            s = nuga.validations.DataStatistics();
            k = min(obj.N, 2);
            for t = 1:obj.Trials
                sub = obj.rsub(k);
                moved = sub.setSpace(space);
                s.add(abs(moved.SubspaceDimensions - sub.SubspaceDimensions) + abs(moved.SpaceDimensions - sub.SpaceDimensions) ...
                    + double(~moved.isSameSpan(sub.setSpace(space))));
            end
            obj.printResults('SetSpace', s);
        end

        function runWittNullPairStructureBenchmark(obj)
            %RUNWITTNULLPAIRSTRUCTUREBENCHMARK Null pairs are null lines / non-null planes; the tail has TailSign.
            s = nuga.validations.DataStatistics();
            sp = obj.Space;
            n = obj.N;
            err = 0.0;
            try
                p = sp.PositiveDimensions;
                q = sp.NegativeDimensions;
                r = sp.NullPairCount;
                err = err + double(r ~= min(p, q));
                err = err + double(sp.TailDimensions ~= abs(p - q));
                if p >= q
                    tail = 1.0;
                else
                    tail = -1.0;
                end
                err = err + double(sp.TailSign ~= tail);
                for i = 0:r - 1
                    a = sp.basisVector(2 * i + 1);
                    b = sp.basisVector(2 * i + 2);
                    pair = {a, b};
                    for c = 1:2
                        line = sp.vector(pair{c});
                        err = err + double(~line.isNull());
                        err = err + abs(line.magnitudeSquared());
                    end
                    err = err + abs(sp.vector(a + b).magnitudeSquared() - 2.0);
                    err = err + abs(sp.vector(a - b).magnitudeSquared() + 2.0);
                    plane = sp.basisSubspace(2 * i + 1, 2 * i + 2);
                    err = err + double(plane.isNull());
                    err = err + abs(plane.squared() - 1.0);
                end
                for j = 2 * r + 1:n
                    axis = sp.basisSubspace(j);
                    err = err + double(axis.isNull());
                    err = err + abs(axis.magnitudeSquared() - sp.TailSign);
                end
            catch ME
                nuga.validations.GrassmannChecks.rethrowIfMemory(ME);   % Python: except MemoryError: raise
                err = err + 10.0;
            end
            s.add(err);
            obj.printResults('Witt null-pair / tail structure (r = min(p, q), TailSign)', s);
        end
    end

    % ============================== benchmarks shared verbatim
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

        function runLocalWorldCoordinateRoundtripBenchmark(obj)
            %RUNLOCALWORLDCOORDINATEROUNDTRIPBENCHMARK Local <-> World Roundtrip.
            nuga.validations.CanonicalSubspaceAccuracyEvaluator.runLocalWorldCoordinateRoundtripBenchmarkOn(obj);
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
            %RUNFULLBENCHMARKS Every Witt test space of every listed dimension; returns the results (cell).
            %   runFullBenchmarks(dimensionsList, trials = 1000, seed = 42, verbose = true)
            if nargin < 2, trials = []; end
            if nargin < 3, seed = []; end
            if nargin < 4, verbose = []; end
            results = nuga.validations.WittEvaluatorBase.runFamily( ...
                @(sp, name, tr, sd, vb) nuga.validations.WittSubspaceAccuracyEvaluator(sp, name, tr, sd, vb), ...
                dimensionsList, trials, seed, verbose);
        end
    end
end
