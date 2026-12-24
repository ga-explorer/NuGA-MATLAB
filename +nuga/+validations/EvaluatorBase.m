classdef EvaluatorBase < handle
    %EVALUATORBASE Shared plumbing of the ported evaluators (port of validations/base.py).
    %   Holds Dimensions, Trials, the random source (seeded Seed + Dimensions as in C#) and the
    %   BenchmarkResult list produced by printResults. Subclasses override benchmarks() and may set
    %   DisplayTolerance in their constructor (Python overrides the class attribute).

    properties (SetAccess = protected)
        Dimensions
        Trials
        Seed
        Verbose
        % Default pass threshold of the maximum errors. The angle benchmarks divide by a floor of 1e-8,
        % so the rounding noise of 1e-16 rad of the principal angles is reported as about 1e-7.
        DisplayTolerance = 1e-6
        Results = {}            % cell of nuga.validations.BenchmarkResult
    end

    properties (Hidden, SetAccess = protected)
        Random                  % nuga.validations.CsRandom (Python _random)
    end

    methods
        function obj = EvaluatorBase(dimensions, trials, seed, verbose)
            %EVALUATORBASE EvaluatorBase(dimensions, trials = 1000, seed = 42, verbose = false)
            if nargin < 2 || isempty(trials), trials = 1000; end
            if nargin < 3 || isempty(seed), seed = 42; end
            if nargin < 4 || isempty(verbose), verbose = false; end
            obj.Dimensions = double(dimensions);
            obj.Trials = double(trials);
            obj.Seed = double(seed);
            obj.Verbose = logical(verbose);
            obj.Random = nuga.validations.CsRandom(obj.Seed + obj.Dimensions);
            obj.Results = {};
        end

        function result = printResults(obj, testName, stats, note)
            %PRINTRESULTS Record a benchmark line; print it when Verbose and it fails.
            if nargin < 4, note = ''; end
            result = nuga.validations.BenchmarkResult(obj.Dimensions, testName, stats, ...
                obj.DisplayTolerance, note);
            obj.Results{end + 1} = result;
            if obj.Verbose && ~result.Passed
                fprintf('%s', result.format());
            end
        end

        function list = benchmarks(obj) %#ok<STOUT,MANU>
            %BENCHMARKS Cell of function handles, one per benchmark (overridden by subclasses).
            error('nuga:NotImplementedError', 'Only the subclasses of this class define this method.');
        end

        function results = runFullBenchmark(obj)
            %RUNFULLBENCHMARK Run every benchmark; return the results.
            if obj.Verbose
                fprintf('--- Accuracy Benchmark: %s (dim=%d) over %d trials ---\n', ...
                    nuga.validations.EvaluatorBase.shortClassName(obj), obj.Dimensions, obj.Trials);
            end
            list = obj.benchmarks();
            for i = 1:numel(list)
                list{i}();
            end
            results = obj.Results;
        end

        function f = failures(obj)
            %FAILURES The results that did not pass.
            f = obj.Results(cellfun(@(r) ~r.Passed, obj.Results));
        end
    end

    methods (Static)
        function x = frobenius(a)
            %FROBENIUS Frobenius norm (2-norm for vectors).
            x = norm(double(a), 'fro');
        end
    end

    methods (Static, Hidden)
        function s = shortClassName(obj)
            %SHORTCLASSNAME Class name without the package prefix (Python type(self).__name__).
            s = class(obj);
            s = s(find(s == '.', 1, 'last') + 1:end);
        end
    end
end
