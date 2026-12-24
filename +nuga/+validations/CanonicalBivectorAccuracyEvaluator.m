classdef CanonicalBivectorAccuracyEvaluator < nuga.validations.CanonicalEvaluatorBase
    %CANONICALBIVECTORACCURACYEVALUATOR Bivector benchmarks on one canonical (diagonal) quadratic space.
    %   Port of validations/canonical_bivector.py (C# CanonicalBivectorAccuracyEvaluator): the
    %   triangle inequality (positive-definite metrics only) and the generic
    %   nuga.validations.QuadraticBivectorSuite on every canonical test space.
    %
    %   ev = nuga.validations.CanonicalBivectorAccuracyEvaluator(space, spaceName, trials = 1000, seed = 42, verbose = false)
    %   results = nuga.validations.CanonicalBivectorAccuracyEvaluator.runFullBenchmarks(dims, trials, seed, verbose)

    properties (SetAccess = protected)
        Suite   % nuga.validations.QuadraticBivectorSuite on Space and Reference
    end

    methods
        function obj = CanonicalBivectorAccuracyEvaluator(varargin)
            %CANONICALBIVECTORACCURACYEVALUATOR CanonicalBivectorAccuracyEvaluator(space, spaceName, trials = 1000, seed = 42, verbose = false)
            obj@nuga.validations.CanonicalEvaluatorBase(varargin{:});
            obj.Suite = nuga.validations.QuadraticBivectorSuite(obj.Space, obj.Reference, obj.Random, ...
                obj.Trials, @(varargin) obj.printResults(varargin{:}));
        end

        function list = benchmarks(obj)
            %BENCHMARKS Triangle inequality, then the generic bivector suite.
            list = {@() obj.runTriangleInequalityBenchmark(), @() obj.Suite.runAll()};
        end

        function runTriangleInequalityBenchmark(obj)
            %RUNTRIANGLEINEQUALITYBENCHMARK Triangle Inequality (max(0, dAC - dAB - dBC)); positive-definite metrics only.
            if ~all(diag(obj.Space.MetricMatrix) > 0)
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
            obj.printResults('Triangle Inequality (max(0, dAC - dAB - dBC))', s);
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
                    ev = nuga.validations.CanonicalBivectorAccuracyEvaluator(spaces{t}, names{t}, trials, seed, verbose);
                    results = [results, ev.runFullBenchmark()]; %#ok<AGROW>
                end
            end
        end
    end
end
