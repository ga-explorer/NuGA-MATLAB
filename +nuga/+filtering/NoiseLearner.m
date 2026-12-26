classdef NoiseLearner < handle
    %NOISELEARNER The derivatives of a filter by the noise estimates that it uses, and what they say about the noise.
    %   The filters make it when they meet the first nuga.filtering.NoiseEstimate. Its properties are for reading.
    %
    %   The filter carries the derivatives of its mean and its covariance by the unknown noise. They give the derivative g of the
    %   logarithm of the likelihood and Fisher's information J for each measurement. The running estimate takes the step J \ g with the
    %   information of all measurements up to now, which is the recursive method of maximum likelihood.
    %
    %   See also nuga.filtering.NoiseEstimate.

    properties (SetAccess = private)
        Estimates = {}      % the nuga.filtering.NoiseEstimate objects
        Count = 0           % the number of measurements that changed the estimates
        Score = zeros(0, 1) % the derivative of the logarithm of the likelihood, if the noise is fixed
        Fisher = zeros(0)   % the information of the measurements alone, if the noise is fixed
    end

    properties (Access = private)
        Means               % one column for each parameter
        Covariances = {}
        Information = zeros(0)
    end

    properties (Constant, Hidden)
        % The step after k measurements is GAIN / k times the one of a single measurement. With 1, a bad start would have an influence
        % for a very long time. With 2, the final standard deviation is 15 % larger than the smallest possible one.
        GAIN = 2
    end

    methods (Hidden)
        function obj = NoiseLearner(dimension)
            if nargin == 0, dimension = 0; end
            obj.Means = zeros(dimension, 0);
        end

        function restart(obj, dimension)
            %RESTART The state gets other coordinates, and its dependence on the noise is forgotten.
            obj.Means = zeros(dimension, size(obj.Means, 2));
            obj.Covariances(:) = {zeros(dimension)};
        end

        function map(obj, F)
            %MAP A linear change of the coordinates of the state.
            obj.Means = F * obj.Means;
            obj.Covariances = cellfun(@(P) F * P * F.', obj.Covariances, 'UniformOutput', false);
        end

        function predict(obj, F, noise)
            added = obj.changesOf(noise);
            obj.map(F);
            obj.Covariances = cellfun(@plus, obj.Covariances, added, 'UniformOutput', false);
        end

        function update(obj, c, H, noise, innovation, solution)
            %UPDATE The measurement with the derivative H, and the noise that was used. solution is the one of a robust update, or [].
            added = obj.changesOf(noise);
            count = numel(added);
            if count == 0, return; end
            K = c.gain(); W = c.whiteningMatrix();
            offset = -H * obj.Means;
            y = W * innovation; moves = W * offset;
            part = zeros(noise.Dimension, 1);
            if ~isempty(solution)
                % Correct errors with weights below 1 would look too small.
                for i = 1:numel(solution.Rows), part(solution.Rows{i}) = solution.Loss.meanShare(numel(solution.Rows{i})) - 1; end
            end
            ofNoise = W * (part .* (noise.Root * noise.Root.')) * W.';
            rest = eye(size(obj.Means, 1)) - K * H;
            whitened = zeros(numel(y) ^ 2, count);
            score = zeros(count, 1);
            means = obj.Means + K * offset;
            for i = 1:count
                P = obj.Covariances{i};
                spread = H * P * H.' + added{i};
                A = W * spread * W.';
                whitened(:, i) = A(:);
                score(i) = 0.5 * (y.' * A * y - trace(A) - sum(sum((W * added{i} * W.') .* ofNoise.')));
                means(:, i) = means(:, i) + (P * H.' * W.' - K * spread * W.') * y;
                obj.Covariances{i} = rest * P * rest.' + K * added{i} * K.';
            end
            obj.Means = means;
            obj.learn(score - moves.' * y, 0.5 * (whitened.' * whitened) + moves.' * moves);
        end

        function rows = rangeOf(obj, estimate)
            %RANGEOF The parameters of an estimate, or [] if the filter does not use it.
            rows = []; start = 0;
            for i = 1:numel(obj.Estimates)
                k = numel(obj.Estimates{i}.Basis);
                if obj.Estimates{i}.Id == estimate.Id, rows = start + (1:k); return; end
                start = start + k;
            end
        end
    end

    methods (Static, Hidden)
        function learner = learnerFor(learner, noise, dimension)
            %LEARNERFOR The present learner, or a new one when the first noise appears that a filter has to estimate.
            if isempty(learner) && ~isempty(noise.Sources), learner = nuga.filtering.NoiseLearner(dimension); end
        end

        function r = fit(run, estimates, maxIterations, tolerance)
            %FIT The method of nuga.filtering.NoiseEstimate.fit for fixed estimates.
            now = run(); iterations = 0;
            counts = cellfun(@(e) numel(e.Basis), estimates);
            ends = cumsum(counts(:).');
            parts = arrayfun(@(k, last) last - k + 1:last, counts(:).', ends, 'UniformOutput', false);
            each = 1:numel(estimates);
            while true
                learner = [];
                if isprop(now, 'NoiseLearner'), learner = now.NoiseLearner; end
                rows = cell(1, numel(estimates));
                if ~isempty(learner), rows = cellfun(@(e) learner.rangeOf(e), estimates(:).', 'UniformOutput', false); end
                if any(cellfun(@isempty, rows)), error('nuga:ValueError', 'The filter does not use all of the estimates.'); end
                rows = [rows{:}];
                score = learner.Score(rows);
                J = learner.Fisher(rows, rows);
                % Directions that the data say almost nothing about get a small extra information.
                J = J + 1e-9 * max(trace(J), 1e-300) * eye(numel(rows));
                step = J \ score;
                expected = step.' * score;
                converged = ~(expected > tolerance ^ 2);
                if converged || iterations == maxIterations, break; end
                size_ = 1;
                for i = each
                    [low, high] = estimates{i}.extent(step(parts{i}));
                    size_ = max([size_, high / 3, -low / 0.75]);
                end
                factor = 1 / size_; roots = cellfun(@(e) e.Root, estimates, 'UniformOutput', false);
                found = false;
                while factor > 1e-4 / size_
                    for i = each
                        estimates{i}.setRoot(roots{i});
                        estimates{i}.change(factor * step(parts{i}));
                    end
                    trial = run();
                    found = trial.LogLikelihood >= now.LogLikelihood - 1e-12 * abs(now.LogLikelihood);
                    if found, break; end
                    factor = 0.5 * factor;
                end
                if ~found
                    for i = each, estimates{i}.setRoot(roots{i}); end
                    converged = expected < 1e-4;
                    break;
                end
                gained = trial.LogLikelihood - now.LogLikelihood;
                now = trial;
                iterations = iterations + 1;
                % If a variance goes to zero, the steps do not become small, but the likelihood reaches its limit.
                converged = gained <= 1e-9 * max(1, abs(now.LogLikelihood));
                if converged, break; end
            end
            % The marginal information of each estimate, given that the others are uncertain too.
            spread = inv(J);
            for i = each, estimates{i}.Information = inv(spread(parts{i}, parts{i})); end
            r = struct('LogLikelihood', now.LogLikelihood, 'Filter', now, 'Iterations', iterations, 'IsConverged', converged);
        end
    end

    methods (Access = private)
        function list = changesOf(obj, noise)
            %CHANGESOF The derivatives of a noise covariance by all parameters, as a cell row.
            n = size(obj.Means, 1); B = @nuga.filtering.Support.blocks;
            for i = 1:size(noise.Sources, 1)
                e = noise.Sources{i, 1};
                if ~isempty(obj.rangeOf(e)), continue; end
                k = numel(e.Basis);
                obj.Estimates{end + 1} = e;
                obj.Means = [obj.Means, zeros(n, k)];
                obj.Covariances = [obj.Covariances, repmat({zeros(n)}, 1, k)];
                obj.Score = [obj.Score; zeros(k, 1)];
                obj.Information = B(obj.Information, e.Information);
                obj.Fisher = B(obj.Fisher, zeros(k));
            end
            list = repmat({zeros(noise.Dimension)}, 1, numel(obj.Covariances));
            for i = 1:size(noise.Sources, 1)
                [e, M] = noise.Sources{i, :};
                D = e.changes(); rows = obj.rangeOf(e);
                for j = 1:numel(rows), list{rows(j)} = list{rows(j)} + M * D{j} * M.'; end
            end
        end

        function learn(obj, score, fisher)
            obj.Score = obj.Score + score;
            obj.Fisher = obj.Fisher + fisher;
            free = cellfun(@(e) repmat(~e.IsFixed, 1, numel(e.Basis)), obj.Estimates, 'UniformOutput', false);
            free = [free{:}];
            if ~any(free) || ~any(fisher(:)), return; end
            obj.Count = obj.Count + 1;
            % The first information comes from a bad noise, so its influence decays.
            first = 1 - (obj.GAIN - 1) / max(obj.Count, 2 * obj.GAIN);
            keep = cellfun(@(e) repmat(sqrt(min([first, 1 - 1 ./ e.Memory])), numel(e.Basis), 1), obj.Estimates(:), 'UniformOutput', false);
            keep = vertcat(keep{:});
            obj.Information = keep .* obj.Information .* keep.' + fisher;
            step = zeros(numel(free), 1);
            step(free) = obj.Information(free, free) \ score(free);
            % One step at most doubles or halves each variance.
            turn = eye(numel(step)); spread = inv(obj.Information);
            for i = 1:numel(obj.Estimates)
                e = obj.Estimates{i};
                if e.IsFixed, continue; end
                rows = obj.rangeOf(e);
                [low, high] = e.extent(step(rows));
                turn(rows, rows) = e.change(step(rows) / max([1, high, -2 * low]));
                e.Information = inv(spread(rows, rows));
            end
            obj.Means = obj.Means * turn.';
            old = obj.Covariances;
            for i = 1:numel(old)
                P = zeros(size(old{i}));
                for j = find(turn(i, :) ~= 0), P = P + turn(i, j) * old{j}; end
                obj.Covariances{i} = P;
            end
        end
    end
end
