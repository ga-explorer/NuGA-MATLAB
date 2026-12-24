classdef WittBivectorAccuracyEvaluator < nuga.validations.WittEvaluatorBase
    %WITTBIVECTORACCURACYEVALUATOR Accuracy benchmarks of nuga.WittBivector on one named Witt space.
    %   Port of validations/witt_bivector.py (C# Validations/Bivectors/WittBivectorAccuracyEvaluator.cs):
    %   triangle inequality (positive-definite metrics only) and the generic
    %   nuga.validations.QuadraticBivectorSuite on every Witt test space.
    %
    %   e = nuga.validations.WittBivectorAccuracyEvaluator(space, spaceName, trials, seed, verbose)
    %   results = e.runFullBenchmark()
    %   results = nuga.validations.WittBivectorAccuracyEvaluator.runFullBenchmarks(dims, trials, seed, verbose)

    properties (SetAccess = protected)
        Suite       % nuga.validations.QuadraticBivectorSuite
    end

    methods
        function obj = WittBivectorAccuracyEvaluator(space, spaceName, trials, seed, verbose)
            %WITTBIVECTORACCURACYEVALUATOR Evaluator for one Witt space and its name.
            if nargin < 3, trials = []; end
            if nargin < 4, seed = []; end
            if nargin < 5, verbose = []; end
            obj@nuga.validations.WittEvaluatorBase(space, spaceName, trials, seed, verbose);
            obj.Suite = nuga.validations.QuadraticBivectorSuite(space, obj.Reference, obj.Random, obj.Trials, ...
                @(name, stats) obj.printResults(name, stats));
        end

        function list = benchmarks(obj)
            %BENCHMARKS The benchmarks in the C# RunFullBenchmark order (cell of function handles).
            list = {@() obj.runTriangleInequalityBenchmark(), @() obj.Suite.runAll()};
        end

        function runTriangleInequalityBenchmark(obj)
            %RUNTRIANGLEINEQUALITYBENCHMARK d(A, C) <= d(A, B) + d(B, C); only for a definite metric, where d is a norm.
            if ~(obj.Space.IsEuclidean || obj.Space.IsNegativeDefinite)
                return;
            end
            s = nuga.validations.DataStatistics();
            g = obj.Random.Generator;
            for t = 1:obj.Trials
                a = obj.Space.randomBivector(g);
                b = obj.Space.randomBivector(g);
                c = obj.Space.randomBivector(g);
                s.add(max(0.0, a.metricDistanceTo(c) - a.metricDistanceTo(b) - b.metricDistanceTo(c)));
            end
            obj.printResults('Triangle Inequality', s);
        end
    end

    methods (Static)
        function results = runFullBenchmarks(dimensionsList, trials, seed, verbose)
            %RUNFULLBENCHMARKS Every Witt test space of every listed dimension; returns the results (cell).
            %   runFullBenchmarks(dimensionsList, trials = 1000, seed = 42, verbose = true)
            if nargin < 2, trials = []; end
            if nargin < 3, seed = []; end
            if nargin < 4, verbose = []; end
            results = nuga.validations.WittEvaluatorBase.runFamily( ...
                @(sp, name, tr, sd, vb) nuga.validations.WittBivectorAccuracyEvaluator(sp, name, tr, sd, vb), ...
                dimensionsList, trials, seed, verbose);
        end
    end
end
