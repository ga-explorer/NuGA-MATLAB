classdef CanonicalSimilitudeAccuracyEvaluator < nuga.validations.CanonicalEvaluatorBase
    %CANONICALSIMILITUDEACCURACYEVALUATOR Similitude benchmarks on one canonical (diagonal) quadratic space.
    %   Port of validations/canonical_similitude.py (C# CanonicalSimilitudeAccuracyEvaluator):
    %   structural checks and the generic nuga.validations.QuadraticSimilitudeSuite on every
    %   canonical test space.
    %
    %   ev = nuga.validations.CanonicalSimilitudeAccuracyEvaluator(space, spaceName, trials = 1000, seed = 42, verbose = false)
    %   results = nuga.validations.CanonicalSimilitudeAccuracyEvaluator.runFullBenchmarks(dims, trials, seed, verbose)
    %
    %   Reuse by other evaluators (Python "run_x = CanonicalSimilitudeAccuracyEvaluator.run_x"):
    %   the body of every structural benchmark is the Static, Hidden method <name>On(ev); it
    %   reaches everything through ev (Space, N, Trials, randomSimilitude, printResults), so a
    %   borrowing class's own randomSimilitude is used, as in Python.
    %
    %   Python len(list(sim)) / sim[i] are the column count / columns of ReflectionVectorsMatrix.

    properties (SetAccess = protected)
        Suite   % nuga.validations.QuadraticSimilitudeSuite on Space and Reference
    end

    methods
        function obj = CanonicalSimilitudeAccuracyEvaluator(varargin)
            %CANONICALSIMILITUDEACCURACYEVALUATOR CanonicalSimilitudeAccuracyEvaluator(space, spaceName, trials = 1000, seed = 42, verbose = false)
            obj@nuga.validations.CanonicalEvaluatorBase(varargin{:});
            obj.Suite = nuga.validations.QuadraticSimilitudeSuite(obj.Space, obj.Reference, obj.Random, ...
                obj.Trials, @(varargin) obj.printResults(varargin{:}));
        end

        function list = benchmarks(obj)
            %BENCHMARKS Structural benchmarks, then the generic similitude suite.
            list = {@() obj.runBasicPropertiesBenchmark(), @() obj.runMapSubspaceZeroGradeBenchmark(), ...
                @() obj.runOperatorsComposeBenchmark(), @() obj.runTolerancesValidBenchmark(), ...
                @() obj.Suite.runAll()};
        end

        function v = randomWellConditionedNormal(obj)
            %RANDOMWELLCONDITIONEDNORMAL Random vector with |<v, v>_M| >= v'v / 4 (fallback: a non-radical axis).
            for t = 1:1000 %#ok<FORPF>
                v = obj.Random.realVector(obj.N);
                euclideanSq = v.' * v;
                if euclideanSq > 0.0 && abs(obj.Space.normSquared(v)) >= 0.25 * euclideanSq
                    return;
                end
            end
            for i = 1:obj.N
                if obj.Space.metricMatrixDiagonalItem(i) ~= 0.0
                    v = zeros(obj.N, 1);
                    v(i) = 1.0;
                    return;
                end
            end
            error('nuga:RuntimeError', 'The metric has no non-null direction.');
        end

        function sim = randomSimilitude(obj)
            %RANDOMSIMILITUDE 0..N well-conditioned reflections with a scale in [1, 1.5).
            count = obj.Random.nextIn(0, obj.N + 1);
            scale = 1.0 + 0.5 * obj.Random.nextDouble();
            if count == 0
                sim = obj.Space.identitySimilitude(scale);
                return;
            end
            normals = zeros(obj.N, count);
            for c = 1:count
                normals(:, c) = obj.randomWellConditionedNormal();
            end
            sim = obj.Space.similitude(normals, scale);
        end

        function runBasicPropertiesBenchmark(obj)
            %RUNBASICPROPERTIESBENCHMARK Basic Structural Properties.
            nuga.validations.CanonicalSimilitudeAccuracyEvaluator.runBasicPropertiesBenchmarkOn(obj);
        end

        function runMapSubspaceZeroGradeBenchmark(obj)
            %RUNMAPSUBSPACEZEROGRADEBENCHMARK MapSubspace Grade 0.
            nuga.validations.CanonicalSimilitudeAccuracyEvaluator.runMapSubspaceZeroGradeBenchmarkOn(obj);
        end

        function runOperatorsComposeBenchmark(obj)
            %RUNOPERATORSCOMPOSEBENCHMARK Operators * and / vs methods.
            nuga.validations.CanonicalSimilitudeAccuracyEvaluator.runOperatorsComposeBenchmarkOn(obj);
        end

        function runTolerancesValidBenchmark(obj)
            %RUNTOLERANCESVALIDBENCHMARK Tolerances Validity.
            nuga.validations.CanonicalSimilitudeAccuracyEvaluator.runTolerancesValidBenchmarkOn(obj);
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
                    ev = nuga.validations.CanonicalSimilitudeAccuracyEvaluator(spaces{t}, names{t}, trials, seed, verbose);
                    results = [results, ev.runFullBenchmark()]; %#ok<AGROW>
                end
            end
        end
    end

    methods (Static, Hidden)
        function runBasicPropertiesBenchmarkOn(ev)
            %RUNBASICPROPERTIESBENCHMARKON Body of runBasicPropertiesBenchmark.
            n = ev.N;
            s = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                sim = ev.randomSimilitude();
                count = sim.Count;
                normals = sim.ReflectionVectorsMatrix;          % Python list(sim) / sim[i]
                err = 0.0;
                err = err + double(sim.SpaceDimensions ~= n);
                err = err + double(sim.IsProperRotation ~= (mod(count, 2) == 0));
                err = err + double(size(normals, 2) ~= count);
                for i = 1:count
                    err = err + double(size(normals(:, i), 1) ~= n);
                    err = err + norm(normals(:, i) - sim.getReflectionVector(i));
                end
                m = sim.getReflectionVectorsMatrix();
                err = err + double(size(m, 1) ~= n);
                err = err + double(size(m, 2) ~= count);
                s.add(err);
            end
            ev.printResults('Basic Structural Properties', s);
        end

        function runMapSubspaceZeroGradeBenchmarkOn(ev)
            %RUNMAPSUBSPACEZEROGRADEBENCHMARKON Body of runMapSubspaceZeroGradeBenchmark.
            s = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                sim = ev.randomSimilitude();
                scalar = ev.Space.scalar(2.5);
                mapped = sim.mapSubspace(scalar);
                s.add(double(mapped.SubspaceDimensions ~= 0) + abs(mapped.Weight - scalar.Weight));
            end
            ev.printResults('MapSubspace Grade 0', s);
        end

        function runOperatorsComposeBenchmarkOn(ev)
            %RUNOPERATORSCOMPOSEBENCHMARKON Body of runOperatorsComposeBenchmark.
            s = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                a = ev.randomSimilitude();
                b = ev.randomSimilitude();
                c1 = a * b;
                c2 = a.compose(b);
                err = double(c1.Count ~= c2.Count) + abs(c1.ScalingFactor - c2.ScalingFactor);
                err = err + norm(c1.getSimilarityMatrix() - c2.getSimilarityMatrix(), 'fro');
                quotient = a / b;
                expected = a * b.getInverse();
                err = err + norm(quotient.getSimilarityMatrix() - expected.getSimilarityMatrix(), 'fro');
                s.add(err);
            end
            ev.printResults('Operators * and / vs methods', s);
        end

        function runTolerancesValidBenchmarkOn(ev)
            %RUNTOLERANCESVALIDBENCHMARKON Body of runTolerancesValidBenchmark.
            s = nuga.validations.DataStatistics();
            for t = 1:ev.Trials
                tol = ev.randomSimilitude().Tolerances;
                err = double(isempty(tol));
                if ~isempty(tol) && ~tol.isValid()
                    err = err + 1.0;
                end
                s.add(err);
            end
            ev.printResults('Tolerances Validity', s);
        end
    end
end
