classdef CanonicalEvaluatorBase < nuga.validations.SpaceEvaluatorBase
    %CANONICALEVALUATORBASE Base of the per-space canonical evaluators (port of validations/canonical_spaces.py).
    %   The reference metric is diag(eta) of the canonical space with F = I. getSpaces is the
    %   test-space list shared by the C# Canonical*AccuracyEvaluator classes (GetSpaces).
    %
    %   e = nuga.validations.CanonicalEvaluatorBase(space, spaceName, trials = 1000, seed = 42, verbose = false)
    %   configs = nuga.validations.CanonicalEvaluatorBase.getSpaces(minDim, maxDim, seed = 42)

    methods
        function obj = CanonicalEvaluatorBase(space, spaceName, trials, seed, verbose)
            %CANONICALEVALUATORBASE CanonicalEvaluatorBase(space, spaceName, trials = 1000, seed = 42, verbose = false)
            if nargin < 3, trials = []; end
            if nargin < 4, seed = []; end
            if nargin < 5, verbose = []; end
            obj@nuga.validations.SpaceEvaluatorBase(space, spaceName, trials, seed, verbose);
            obj.Reference = nuga.validations.ReferenceMetricContext.fromDiagonalSigns(space.MetricMatrixDiagonal);
        end
    end

    methods (Static)
        function configs = getSpaces(minDim, maxDim, seed)
            %GETSPACES Named canonical test spaces of dimensions minDim..maxDim (struct array with fields Name, Space).
            %   Python returns a list of (name, space) tuples. The random diagonals come from
            %   CsRandom(seed), so they differ from Python's.
            if nargin < 3 || isempty(seed), seed = 42; end
            rnd = nuga.validations.CsRandom(seed);
            configs = struct('Name', {}, 'Space', {});
            for n = max(2, minDim):maxDim
                configs(end + 1) = cfg('Euclidean', nuga.CanonicalQuadraticSpace.euclidean(n)); %#ok<AGROW>
            end
            for n = max(2, minDim):maxDim
                configs(end + 1) = cfg('AntiEuclidean', nuga.CanonicalQuadraticSpace.antiEuclidean(n)); %#ok<AGROW>
            end
            for n = max(3, minDim):maxDim
                configs(end + 1) = cfg('Minkowski', nuga.CanonicalQuadraticSpace.minkowski(n)); %#ok<AGROW>
            end
            for n = max(3, minDim):maxDim
                configs(end + 1) = cfg('Lorentzian', nuga.CanonicalQuadraticSpace.lorentzian(n)); %#ok<AGROW>
            end
            for n = max(4, minDim):maxDim
                h = floor(n / 2);
                configs(end + 1) = cfg(sprintf('Witt-ordered(%d,%d)', h, n - h), nuga.CanonicalQuadraticSpace.witt(h, n - h, 0)); %#ok<AGROW>
            end
            for n = max(4, minDim):maxDim
                diagonal = zeros(n, 1);
                for i = 1:n
                    if rnd.next(2) == 0
                        diagonal(i) = -1.0;
                    else
                        diagonal(i) = 1.0;
                    end
                end
                positiveIndex = rnd.next(n);
                negativeIndex = mod(positiveIndex + 1 + rnd.next(n - 1), n);
                diagonal(positiveIndex + 1) = 1.0;
                diagonal(negativeIndex + 1) = -1.0;
                configs(end + 1) = cfg('Random Indefinite', nuga.CanonicalQuadraticSpace.canonical(diagonal)); %#ok<AGROW>
            end
            for n = max(3, minDim):maxDim
                configs(end + 1) = cfg('Galilean', nuga.CanonicalQuadraticSpace.galilean(n)); %#ok<AGROW>
            end
            for n = max(3, minDim):maxDim
                diagonal = ones(n, 1);
                diagonal(1) = 0.0;
                configs(end + 1) = cfg('PGA-like (radical first)', nuga.CanonicalQuadraticSpace.canonical(diagonal)); %#ok<AGROW>
            end
            for n = max(3, minDim):maxDim
                k = rnd.nextIn(0, n);
                diagonal = ones(n, 1);
                diagonal(k + 1) = 0.0;
                configs(end + 1) = cfg('Degenerate', nuga.CanonicalQuadraticSpace.canonical(diagonal)); %#ok<AGROW>
            end
            for n = max(4, minDim):maxDim
                if n >= 5
                    radicalCount = 1 + rnd.next(2);
                else
                    radicalCount = 1;
                end
                diagonal = zeros(n, 1);
                keys = zeros(n, 1);
                for i = 1:n
                    keys(i) = rnd.next();
                end
                [~, order] = sort(keys);        % stable, like Python sorted
                for i = 0:n - 1
                    position = order(i + 1);
                    if i < radicalCount
                        diagonal(position) = 0.0;
                    elseif i == radicalCount
                        diagonal(position) = 1.0;
                    elseif i == radicalCount + 1
                        diagonal(position) = -1.0;
                    elseif rnd.next(2) == 0
                        diagonal(position) = -1.0;
                    else
                        diagonal(position) = 1.0;
                    end
                end
                configs(end + 1) = cfg('Degenerate Indefinite', nuga.CanonicalQuadraticSpace.canonical(diagonal)); %#ok<AGROW>
            end
            for n = max(5, minDim):maxDim
                p = floor((n - 1) / 2);
                configs(end + 1) = cfg(sprintf('Witt-ordered(%d,%d,%d)', p, p, n - 2 * p), ...
                    nuga.CanonicalQuadraticSpace.witt(p, p, n - 2 * p)); %#ok<AGROW>
            end

            function c = cfg(name, space)
                %CFG One entry of the list of test spaces.
                c = struct('Name', name, 'Space', space);
            end
        end
    end
end
