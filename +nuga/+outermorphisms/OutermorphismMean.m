classdef (Hidden) OutermorphismMean
    %OUTERMORPHISMMEAN The mean of several linear maps, for nuga.outermorphisms.Outermorphism.mean.

    properties (Constant, Access = private)
        ROUNDING = 1e-14
        STALLED = 1e-9
        MAX_ITERATIONS = 200
    end

    methods (Static)
        function f = of(maps, weights)
            %OF See nuga.outermorphisms.Outermorphism.mean.
            O = nuga.outermorphisms.OutermorphismMean;
            same = @nuga.outermorphisms.Outermorphism.sameMetric;
            if ~iscell(maps) || isempty(maps), error('nuga:ValueError', 'The mean needs a cell array with at least one map.'); end
            if isempty(weights), weights = ones(numel(maps), 1); end
            w = double(weights(:));
            if numel(w) ~= numel(maps) || ~all(w >= 0) || ~(sum(w) > 0 && sum(w) < Inf)
                error('nuga:ValueError', 'Expected one weight for each map. The weights must not be negative.');
            end
            w = w / sum(w);
            x = maps{1}.InputSpace; y = maps{1}.OutputSpace;
            if ~all(cellfun(@(f) same(f.InputSpace, x) && same(f.OutputSpace, y), maps))
                error('nuga:ValueError', 'The maps must have the same input space and the same output space.');
            end
            if ~all(cellfun(@(f) f.IsInvertible, maps)), error('nuga:ValueError', 'All maps must be invertible.'); end
            f = O.ofSimilitudes(maps, w);
            if ~isempty(f), return; end
            [~, i] = max(w);
            f = maps{i}; last = Inf;
            for iteration = 1:O.MAX_ITERATIONS
                step = 0; largest = 0;
                for k = 1:numel(maps)
                    change = nuga.outermorphisms.OperatorOutermorphism(x, f.solve(maps{k}.Matrix));
                    L = change.log().Matrix;
                    step = step + w(k) * L; largest = max(largest, norm(L, 'fro'));
                end
                size0 = norm(step, 'fro');
                % The logarithms have rounding errors, so the steps stop to become smaller at some point.
                if size0 <= O.ROUNDING * largest || (size0 <= O.STALLED * max(largest, 1) && size0 >= last), return; end
                f = nuga.outermorphisms.Outermorphism.create(x, y, f.Matrix * nuga.kernels.Linalg.matrixExponential(step));
                last = size0;
            end
            error('nuga:ValueError', 'The iteration for the mean did not converge, because the maps are too far apart.');
        end
    end

    methods (Static, Access = private)
        function f = ofSimilitudes(maps, w)
            %OFSIMILITUDES The mean of the versors, with the geometric mean of the scaling factors. [] if they do not allow it.
            f = [];
            O = nuga.outermorphisms.OutermorphismMean;
            space = maps{1}.InputSpace;
            if ~all(cellfun(@(f) f.isSimilitude(), maps)), return; end
            try
                versors = cellfun(@(f) f.toSimilitude(), maps, 'UniformOutput', false);
                units = cellfun(@(v) space.similitudeFromIsometryMatrix(v.getIsometryMatrix(), 1.0), versors, 'UniformOutput', false);
                [middle, changes] = nuga.filtering.Gaussian.weightedMean(nuga.filtering.VersorStates(space), units, w);
            catch problem
                if ~nuga.filtering.Support.isDomainError(problem), rethrow(problem); end
                return;
            end
            % The columns are the changes to the units times the roots of their weights.
            if norm(changes * sqrt(w)) > O.STALLED * max(norm(changes, 'fro'), O.ROUNDING), return; end
            factor = exp(sum(w .* log(cellfun(@(v) v.ScalingFactor, versors(:)))));
            g = nuga.outermorphisms.Outermorphism.fromSimilitude(space.similitudeFromIsometryMatrix(middle.getIsometryMatrix(), factor));
            f = nuga.outermorphisms.Outermorphism.create(space, maps{1}.OutputSpace, g.Matrix, g.inverse().Matrix);
        end
    end
end
