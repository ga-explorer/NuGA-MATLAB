classdef WittEvaluatorBase < nuga.validations.SpaceEvaluatorBase
    %WITTEVALUATORBASE Base of the per-space Witt evaluators (port of validations/witt_spaces.py).
    %   The reference metric is the Witt metric of signature (p, q) with its Hadamard frame.
    %   getSpaces is the test-space list shared by the C# Witt*AccuracyEvaluator classes
    %   (GetSpaces); runFamily runs one evaluator class over it.
    %
    %   e = nuga.validations.WittEvaluatorBase(space, spaceName, trials = 1000, seed = 42, verbose = false)
    %   configs = nuga.validations.WittEvaluatorBase.getSpaces(minDim, maxDim)
    %   results = nuga.validations.WittEvaluatorBase.runFamily(evaluatorType, dimensionsList, trials, seed, verbose)

    methods
        function obj = WittEvaluatorBase(space, spaceName, trials, seed, verbose)
            %WITTEVALUATORBASE WittEvaluatorBase(space, spaceName, trials = 1000, seed = 42, verbose = false)
            if nargin < 3, trials = []; end
            if nargin < 4, seed = []; end
            if nargin < 5, verbose = []; end
            obj@nuga.validations.SpaceEvaluatorBase(space, spaceName, trials, seed, verbose);
            obj.Reference = nuga.validations.ReferenceMetricContext.fromWitt(space.PositiveDimensions, space.NegativeDimensions);
        end
    end

    methods (Static)
        function configs = getSpaces(minDim, maxDim)
            %GETSPACES Named Witt test spaces of dimensions minDim..maxDim (struct array with fields Name, Space).
            %   Python returns a list of (name, space) tuples.
            W = @nuga.WittQuadraticSpace.witt;
            configs = struct('Name', {}, 'Space', {});
            for n = max(2, minDim):maxDim
                configs(end + 1) = cfg('Euclidean', nuga.WittQuadraticSpace.euclidean(n)); %#ok<AGROW>
            end
            for n = max(2, minDim):maxDim
                configs(end + 1) = cfg(sprintf('AntiEuclidean Witt(0,%d)', n), W(0, n)); %#ok<AGROW>
            end
            for n = max(2, minDim):maxDim
                configs(end + 1) = cfg('Minkowski', nuga.WittQuadraticSpace.minkowski(n)); %#ok<AGROW>
            end
            for n = max(3, minDim):maxDim
                configs(end + 1) = cfg(sprintf('Lorentzian Witt(1,%d)', n - 1), W(1, n - 1)); %#ok<AGROW>
            end
            for n = max(2, minDim):maxDim
                if mod(n, 2) == 0
                    configs(end + 1) = cfg(sprintf('Split Witt(%d,%d)', n / 2, n / 2), W(n / 2, n / 2)); %#ok<AGROW>
                end
            end
            for n = max(5, minDim):maxDim
                configs(end + 1) = cfg(sprintf('Witt(%d,2)', n - 2), W(n - 2, 2)); %#ok<AGROW>
                configs(end + 1) = cfg(sprintf('Witt(2,%d)', n - 2), W(2, n - 2)); %#ok<AGROW>
            end
            for n = max(7, minDim):maxDim
                configs(end + 1) = cfg(sprintf('Witt(%d,3)', n - 3), W(n - 3, 3)); %#ok<AGROW>
            end

            function c = cfg(name, space)
                %CFG One entry of the list of test spaces.
                c = struct('Name', name, 'Space', space);
            end
        end

        function results = runFamily(evaluatorType, dimensionsList, trials, seed, verbose)
            %RUNFAMILY Run evaluatorType(space, name, trials, seed, verbose) over getSpaces(n, n) for each n; cell of results.
            %   evaluatorType is a class name or a function handle to the constructor.
            if nargin < 3 || isempty(trials), trials = 1000; end
            if nargin < 4 || isempty(seed), seed = 42; end
            if nargin < 5 || isempty(verbose), verbose = true; end
            results = {};
            for n = dimensionsList(:).'
                configs = nuga.validations.WittEvaluatorBase.getSpaces(n, n);
                for t = 1:numel(configs)
                    evaluator = feval(evaluatorType, configs(t).Space, configs(t).Name, trials, seed, verbose);
                    results = [results, evaluator.runFullBenchmark()]; %#ok<AGROW>
                end
            end
        end
    end
end
