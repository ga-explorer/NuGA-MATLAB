classdef KalmanFilter < handle
    %KALMANFILTER The Kalman filter for the states of a nuga.filtering.StateSpace.
    %   f = nuga.filtering.KalmanFilter(start)
    %   f = nuga.filtering.KalmanFilter(start, 'Mode', mode, 'Gate', [], 'Loss', [], 'KeepHistory', true, 'QuadratureOrder', 5)
    %
    %     predict predictWith update smooth restart
    %
    %   start is the uncertain first state, a nuga.filtering.Gaussian. Gate is the default probability of the outlier test, such as
    %   0.999, or [] for no test. Loss is the default nuga.filtering.HuberLoss or nuga.filtering.StudentTLoss, which lowers the
    %   influence of wrong measurements, or [] for normal errors. A noise can be a nuga.filtering.NoiseEstimate, which the filter then
    %   improves with each measurement. The Mode says how a measurement changes the estimate:
    %     'iterated'    the measurement is linearised at the new estimate, so the estimate is the most probable state (default)
    %     'singleStep'  the measurement is linearised once, at the prediction
    %     'invariant'   the invariant extended Kalman filter. The measurement is linearised once, with the versor error on the side
    %                   where the derivative does not depend on the estimate, and the coordinates of the covariance stay as they are
    %     'unscented'   the function is evaluated at sample points. It needs no derivative.
    %     'quadrature'  the function is evaluated at the points of Gauss's rule with QuadratureOrder points in each direction.
    %                   This is more accurate for functions that are far from linear, but the number of points grows exponentially
    %                   with the dimension of the state.
    %
    %   Example
    %     pga = nuga.geometry.PGaGeometricSpace.create(3);
    %     s = nuga.filtering.MotorStates(pga);
    %     f = nuga.filtering.KalmanFilter(nuga.filtering.Gaussian(s, s.identity(), s.covarianceOf('Linear', 1, 'Angular', 0.2)));
    %     corner = pga.point([1; 0; 0]);
    %     seen = @(x) nuga.geometry.PGaCalculus(pga, x).decodePoint(x.mapSubspace(corner));
    %     f.update(nuga.filtering.StateMeasurement(seen, [1.1; 0.4; 0], 0.01));
    %     m = pga.decodeMotion(f.Mean);
    %     m.Translation
    %
    %   See also nuga.filtering.StateMeasurement, nuga.filtering.MotorFilter, nuga.filtering.LinearKalmanFilter.

    properties (SetAccess = private)
        Estimate                % the current nuga.filtering.Gaussian
        Mode = 'iterated'
        Gate = []
        Loss = []
        QuadratureOrder = 5
        LogLikelihood = 0       % the sum of the logarithms of the densities of all accepted measurements
        NoiseLearner = []       % what the measurements say about the noises that are a nuga.filtering.NoiseEstimate
    end

    properties (Dependent)
        States
        Mean
        Covariance
    end

    properties (Access = private)
        KeepsHistory = true
        Start
        Steps = {}
        Used = {{}}     % the measurements of each step in time, as pairs {measurement, loss}
        HasPlainFunctions = false
    end

    properties (Constant, Hidden)
        MODES = {'iterated', 'singleStep', 'invariant', 'unscented', 'quadrature'}
    end

    methods
        function obj = KalmanFilter(start, varargin)
            if nargin == 0, return; end
            o = nuga.filtering.Support.options(struct('Mode', 'iterated', 'Gate', [], 'Loss', [], 'KeepHistory', true, 'QuadratureOrder', 5), varargin);
            obj.Mode = nuga.filtering.KalmanFilter.checkedMode(o.Mode);
            nuga.filtering.GroupWhitening.checkChoice(o.Gate, o.Loss);
            obj.Gate = o.Gate; obj.Loss = o.Loss;
            obj.QuadratureOrder = o.QuadratureOrder;
            obj.KeepsHistory = o.KeepHistory;
            obj.restart(start);
        end

        function s = get.States(obj), s = obj.Estimate.States; end
        function x = get.Mean(obj), x = obj.Estimate.Mean; end
        function P = get.Covariance(obj), P = obj.Estimate.Covariance; end

        function restart(obj, start)
            %RESTART A new estimate and an empty history.
            obj.Estimate = start; obj.Start = start;
            obj.Steps = {}; obj.Used = {{}};
            obj.HasPlainFunctions = false;
            if ~isempty(obj.NoiseLearner), obj.NoiseLearner.restart(start.Dimension); end
        end

        function predict(obj, f, noise, varargin)
            %PREDICT One step in time.
            %   filter.predict(f, noise, 'Unscented', false, 'QuadratureOrder', [])
            %
            %   f gets the state as a tangent and returns the next state. noise is the covariance of the coordinates of the next
            %   state, or a function that returns it for a state. With Unscented or a QuadratureOrder the function gets plain
            %   states, at sigma points or at the points of Gauss's rule.
            if nargin < 3, noise = []; end
            o = nuga.filtering.Support.options(struct('Unscented', false, 'QuadratureOrder', []), varargin);
            s = obj.States; H = nuga.filtering.KalmanFilter;
            if ~isa(noise, 'function_handle'), noise = nuga.filtering.Covariance.of(noise, s.Dimension); end
            if ~o.Unscented && isempty(o.QuadratureOrder)
                obj.predictWith(@(x) nuga.filtering.KalmanFilter.linearStep(s, f, noise, x));
                return;
            end
            g = obj.Estimate;
            if isempty(o.QuadratureOrder), [x, w, d] = g.sigmaPoints(); else, [x, w, d] = g.quadraturePoints(o.QuadratureOrder); end
            [m, S] = nuga.filtering.Gaussian.weightedMean(s, nuga.filtering.Gaussian.imagesOf(f, x, s), w);
            Q = H.noiseAt(noise, g.Mean, s.Dimension);
            P = nuga.filtering.Covariance(nuga.filtering.Support.compress(S)) + Q.fixed();
            inputs = d .* sqrt(w).';
            obj.learnerFor(Q);
            if ~isempty(obj.NoiseLearner), obj.NoiseLearner.predict(S * pinv(inputs), Q); end
            % A common root of the state before and after the step.
            obj.advance([], nuga.filtering.Gaussian(s, m, P), struct('Before', inputs, 'After', S, 'Noise', Q.fixed()));
        end

        function predictWith(obj, evaluate)
            %PREDICTWITH One step in time with a derivative in closed form.
            %   [y, F, Q] = evaluate(x) returns the next state, the matrix of the change of the next state for a change of x, and the
            %   nuga.filtering.Covariance of the noise in the coordinates of the next state.
            [y, F, Q] = evaluate(obj.Mean);
            obj.learnerFor(Q);
            if ~isempty(obj.NoiseLearner), obj.NoiseLearner.predict(F, Q); end
            obj.advance(evaluate, nuga.filtering.Gaussian(obj.States, y, obj.Covariance.map(F) + Q.fixed()), []);
        end

        function r = update(obj, m, varargin)
            %UPDATE Uses a nuga.filtering.StateMeasurement and returns a nuga.filtering.UpdateResult.
            %   r = filter.update(measurement, 'Mode', mode, 'Gate', probability)
            %   r = filter.update(measurement, 'Mode', mode, 'Loss', loss)
            %
            %   A Gate or a Loss replaces the default ones of the filter.
            o = nuga.filtering.Support.options(struct('Mode', obj.Mode, 'Gate', 'default', 'Loss', 'default'), varargin);
            hasGate = ~ischar(o.Gate); hasLoss = ~ischar(o.Loss);
            if ~hasGate && ~hasLoss, o.Gate = obj.Gate; o.Loss = obj.Loss; end
            if ~hasGate && hasLoss, o.Gate = []; end
            if hasGate && ~hasLoss, o.Loss = []; end
            nuga.filtering.GroupWhitening.checkChoice(o.Gate, o.Loss);
            mode = nuga.filtering.KalmanFilter.checkedMode(o.Mode);
            [g, r, u] = nuga.filtering.KalmanFilter.updated(obj.Estimate, m, mode, obj.QuadratureOrder, o.Loss);
            [r, isOutlier] = r.tested(o.Gate);
            if isOutlier, return; end
            obj.learnerFor(m.Measured.Covariance);
            if ~isempty(obj.NoiseLearner)
                l = obj.NoiseLearner;
                if ~isempty(u.Before), l.map(u.Before); end
                l.update(u.Conditioning, u.H, u.Noise, u.Innovation, u.Solution);
                if ~isempty(u.After), l.map(u.After()); end
            end
            obj.Estimate = g;
            obj.LogLikelihood = obj.LogLikelihood + r.LogLikelihood;
            if ~obj.KeepsHistory, return; end
            obj.Used{end}{end + 1} = {m, o.Loss};
            if any(strcmp(mode, {'unscented', 'quadrature'})), obj.HasPlainFunctions = true; end
        end

        function path = smooth(obj, varargin)
            %SMOOTH The estimates at the start and after each step in time, given all measurements up to now, as a cell row.
            %   path = filter.smooth('MaxIterations', 50, 'Tolerance', 1e-9)
            %
            %   A backward pass over the filter comes first. Then all steps and measurements are linearised again at the new path,
            %   until the path is the most probable one. Robust measurements get new weights there. MaxIterations = 0 keeps the result of the backward pass.
            o = nuga.filtering.Support.options(struct('MaxIterations', 50, 'Tolerance', 1e-9), varargin);
            if ~obj.KeepsHistory, error('nuga:ValueError', 'The filter was made without a history.'); end
            H = nuga.filtering.KalmanFilter; s = obj.States;
            path = obj.backwardPass();
            if obj.HasPlainFunctions || any(cellfun(@(t) isempty(t.Evaluate), obj.Steps)), return; end
            states = cellfun(@(g) g.Mean, path, 'UniformOutput', false);
            for i = 1:o.MaxIterations
                % The noise of a step can depend on the state, so each linearisation needs its own weights.
                [residuals, terms, losses, groups] = obj.terms(states);
                W = cellfun(@(P, l, g) H.weighting(P, l, g), terms, losses, groups, 'UniformOutput', false);
                total = @(R) sum(cellfun(@(r, w, l) H.costOfTerm(r, w, l), R, W, losses));
                cost = total(residuals);
                changes = obj.solveLinearized(states);
                longest = max(cellfun(@(g) norm(g.Mean ./ H.sizesOf(g.Covariance.Root)), changes));
                factor = 1;
                while true
                    trial = H.orInfinite(@() total(obj.terms(cellfun(@(x, g) s.moveBy(x, factor * g.Mean), states, changes, 'UniformOutput', false))));
                    if trial <= cost * (1 + 1e-12) + 1e-12 || factor < 1e-6, break; end
                    factor = factor / 2;
                end
                path = cellfun(@(x, g) nuga.filtering.Gaussian(s, x, g.Covariance).moved(factor * g.Mean), states, changes, 'UniformOutput', false);
                states = cellfun(@(g) g.Mean, path, 'UniformOutput', false);
                if factor * longest <= o.Tolerance, break; end
            end
        end
    end

    methods (Access = private)
        function learnerFor(obj, noise)
            obj.NoiseLearner = nuga.filtering.NoiseLearner.learnerFor(obj.NoiseLearner, noise, obj.States.Dimension);
        end

        function advance(obj, evaluate, after, cross)
            if obj.KeepsHistory
                obj.Steps{end + 1} = struct('Evaluate', evaluate, 'Before', obj.Estimate, 'After', after, 'Cross', cross);
                obj.Used{end + 1} = {};
            end
            obj.Estimate = after;
        end

        function path = backwardPass(obj)
            s = obj.States; n = s.Dimension;
            path = cell(1, numel(obj.Steps) + 1);
            path{end} = obj.Estimate;
            for k = numel(obj.Steps):-1:1
                h = obj.Steps{k}; later = path{k + 1}; now = h.Before;
                d = s.difference(h.After.Mean, later.Mean);
                back = later.Covariance.map(inv(s.moveDerivativeAt(h.After.Mean, d, later.Mean)));
                if isempty(h.Cross)
                    [~, F, Q] = h.Evaluate(now.Mean);
                    c = nuga.filtering.Conditioning(now.Covariance, F, Q);
                else
                    c = nuga.filtering.Conditioning(nuga.filtering.Covariance(h.Cross.Before), zeros(n), h.Cross.Noise, h.Cross.After);
                end
                K = c.gain();
                g = nuga.filtering.Gaussian(s, now.Mean, back.map(K) + c.Posterior);
                path{k} = g.moved(K * d);
            end
        end

        function [residuals, covariances, losses, groups] = terms(obj, path)
            %TERMS The residuals of the start, of all steps and of all measurements, with their covariances, losses and groups.
            s = obj.States;
            residuals = {s.difference(obj.Start.Mean, path{1})}; covariances = {obj.Start.Covariance};
            for k = 1:numel(obj.Steps)
                [y, ~, Q] = obj.Steps{k}.Evaluate(path{k});
                residuals{end + 1} = s.difference(y, path{k + 1}); covariances{end + 1} = Q; %#ok<AGROW>
            end
            losses = cell(size(residuals)); groups = losses;
            for k = 1:numel(path)
                for m = obj.Used{k}
                    [z, loss] = m{1}{:};
                    if z.Measured.Dimension == 0, loss = []; end
                    residuals{end + 1} = z.residual(path{k}); covariances{end + 1} = z.Measured.Covariance; %#ok<AGROW>
                    losses{numel(residuals)} = loss; groups{numel(residuals)} = z.Groups; %#ok<AGROW>
                end
            end
        end

        function g = solveLinearized(obj, path)
            %SOLVELINEARIZED The change of each state in the problem that is linearised at the path, and its covariance there.
            s = obj.States;
            d = s.difference(obj.Start.Mean, path{1});
            J = s.moveDerivativeAt(obj.Start.Mean, d, path{1});
            f = nuga.filtering.LinearKalmanFilter(-J * d, obj.Start.Covariance.map(J));
            for k = 1:numel(path)
                for m = obj.Used{k}
                    [z, loss] = m{1}{:};
                    [r, H] = z.linearize(s, path{k});
                    R = z.Measured.Covariance.fixed();
                    if ~isempty(loss) && ~isempty(r)
                        units = nuga.filtering.GroupWhitening(R, z.Groups);
                        R = units.divide(R, loss.weightsOf(units.squares(r), units.Sizes));
                    end
                    f.update(r, H, R);
                end
                if k > numel(obj.Steps), break; end
                [y, F, Q] = obj.Steps{k}.Evaluate(path{k});
                d = s.difference(y, path{k + 1});
                J = s.moveDerivativeAt(y, d, path{k + 1});
                f.predict(-J * s.startDerivative(y, d) * F, Q.fixed().map(J), 'Offset', -J * d);
            end
            g = f.smooth();
        end
    end

    methods (Static, Hidden)
        function Q = noiseAt(noise, x, n)
            %NOISEAT The covariance of the noise at a state.
            if isa(noise, 'function_handle'), noise = noise(x); end
            Q = nuga.filtering.Covariance.of(noise, n);
        end

        function [y, F, Q] = linearStep(s, f, noise, x)
            %LINEARSTEP The next state, the derivative matrix and the noise of a function of tangents.
            n = s.Dimension;
            [y, F] = s.readRates(f(s.withRates(x, eye(n))));
            if isempty(F), F = zeros(n); end
            Q = nuga.filtering.KalmanFilter.noiseAt(noise, x, n);
        end

        function mode = checkedMode(mode)
            mode = char(mode); modes = nuga.filtering.KalmanFilter.MODES;
            if ~any(strcmp(mode, modes)), error('nuga:ValueError', 'The mode of an update must be one of %s.', strjoin(modes, ', ')); end
        end

        function d = sizesOf(root)
            %SIZESOF The lengths of the rows, or 1 for a zero row.
            d = nuga.filtering.Support.rowNorms(root);
            d(~(d > 0)) = 1;
        end

        function v = orInfinite(f)
            %ORINFINITE The value of a function, or Inf if a step leaves its domain.
            try
                v = f();
            catch problem
                if ~nuga.filtering.Support.isDomainError(problem), rethrow(problem); end
                v = Inf;
            end
        end

        function W = flooredFactor(P, floor_)
            %FLOOREDFACTOR A matrix W with W'W = inv(P + diag(floor_ .^ 2)), without the unknown directions.
            S = nuga.filtering.Support.compress([P.Root, diag(floor_)]);
            W = nuga.filtering.Support.solveLower(S, eye(size(S, 1)));
            if ~P.IsFinite
                [Q, ~] = qr(W * P.Unknown, 0);
                W = W - Q * (Q.' * W);
            end
        end

        function W = weighting(P, loss, groups)
            %WEIGHTING What costOfTerm needs to weight a residual with the covariance P.
            H = nuga.filtering.KalmanFilter;
            if isempty(loss), W = H.flooredFactor(P, 1e-6 * H.sizesOf(P.Root)); else, W = nuga.filtering.GroupWhitening(P, groups); end
        end

        function v = costOfTerm(r, W, loss)
            %COSTOFTERM The squared residual in standard deviations, or the loss.
            if isempty(loss), v = sum((W * r) .^ 2); else, v = loss.total(W.squares(r), W.Sizes); end
        end

        function [g, r, u] = updated(prior, m, mode, order, loss)
            %UPDATED The estimate after a measurement, what the measurement said, and what the NoiseLearner needs.
            %   The struct u has the inputs of NoiseLearner.update, a matrix Before for the coordinates of the state before it, or [],
            %   and a function After that makes the one after it, or [].
            K = nuga.filtering.KalmanFilter; s = prior.States;
            switch mode
                case 'unscented'
                    [x, w, d] = prior.sigmaPoints();
                    [g, r, u] = K.updateWithPoints(prior, m, x, w, d, loss);
                case 'quadrature'
                    [x, w, d] = prior.quadraturePoints(order);
                    [g, r, u] = K.updateWithPoints(prior, m, x, w, d, loss);
                case 'invariant'
                    if isempty(m.InvariantSide) || ~isa(s, 'nuga.filtering.VersorStates')
                        error('nuga:ValueError', 'This measurement or this state has no invariant update.');
                    end
                    [g, r, u] = K.updateOnce(prior.withSide(m.InvariantSide), m, loss, false);
                    if ~strcmp(s.Side, m.InvariantSide)
                        there = prior.Mean; back = g.Mean.getInverse();
                        if strcmp(s.Side, 'world'), there = there.getInverse(); back = g.Mean; end
                        u.Before = s.adjointMatrix(there);
                        u.After = @() s.adjointMatrix(back);
                    end
                    g = g.withSide(s.Side);
                otherwise
                    if strcmp(mode, 'singleStep') || (isa(s, 'nuga.filtering.VectorStates') && m.Measured.Dimension == 0)
                        [g, r, u] = K.updateOnce(prior, m, loss, true);
                    else
                        [g, r, u] = K.updateIterated(prior, m, loss);
                    end
            end
        end

        function u = learned(c, H, R, e, solution, after)
            u = struct('Conditioning', c, 'H', H, 'Noise', R, 'Innovation', e, 'Solution', {solution}, 'Before', [], 'After', after);
        end

        function [g, r, u] = updateOnce(prior, m, loss, movesCovariance)
            s = prior.States; P = prior.Covariance; x = prior.Mean; after = [];
            [e, H] = m.linearize(s, x);
            [c, R, r, solution] = nuga.filtering.GroupWhitening.condition(@(R) nuga.filtering.Conditioning(P, H, R), e, ...
                m.Measured.Covariance, loss, m.Groups, P.IsFinite);
            d = c.shift(e, r.NormalizedInnovation);
            if movesCovariance, after = @() s.moveDerivative(x, d); end
            u = nuga.filtering.KalmanFilter.learned(c, H, R, e, solution, after);
            if movesCovariance
                g = nuga.filtering.Gaussian(s, prior.Mean, c.Posterior).moved(d);
            else
                g = nuga.filtering.Gaussian(s, s.moveBy(prior.Mean, d), c.Posterior);
            end
        end

        function [g, result, u] = updateIterated(prior, m, loss)
            %UPDATEITERATED Gauss-Newton steps from the prediction. A step that does not reduce the sum of the squares is halved.
            K = nuga.filtering.KalmanFilter; C = @nuga.filtering.Conditioning;
            s = prior.States; x = prior.Mean; P = prior.Covariance; R = m.Measured.Covariance;
            [r, H] = m.linearize(s, x);
            innovation = r;
            units = K.sizesOf([P.Root, P.Unknown]);
            sizes = K.sizesOf([H * P.Root, H * P.Unknown, R.Root]);
            % Exact parts get a small deviation in the sum of the squares. The steps use the true noise.
            softened = R + nuga.filtering.Covariance.fromDeviations(1e-6 * sizes);
            W1 = K.flooredFactor(P, 1e-12 * units); W2 = K.flooredFactor(R, 1e-6 * sizes);
            if m.Measured.Dimension == 0, loss = []; end
            weights = []; used = R; solution = []; last = 100;
            if ~isempty(loss), W2 = nuga.filtering.GroupWhitening(R, m.Groups); last = 500; end
            costOf = @(d, r) sum((W1 * d) .^ 2) + K.costOfTerm(r, W2, loss);
            d = zeros(s.Dimension, 1); converged = false;
            cost = costOf(d, r);
            changes = zeros(numel(d), 0); ways = changes;
            for i = 1:last
                if ~isempty(loss)
                    % With unknown directions the first residual says nothing yet, so all groups start with the same weight.
                    weights = ones(numel(W2.Rows), 1);
                    if i > 1 || P.IsFinite, weights = loss.weightsOf(W2.squares(r), W2.Sizes); end
                    used = W2.divide(R, weights);
                end
                c = C(P, H, used);
                e = r + H * d;
                rounding = abs(r) + abs(H) * abs(d);
                contradiction = [];
                try
                    y = c.whiten(e, rounding);
                catch problem
                    if ~nuga.filtering.Support.isValueError(problem), rethrow(problem); end
                    % Exact conditions can contradict each other in the linear problem and agree at the solution.
                    contradiction = problem;
                    c = C(P, H, softened);
                    y = c.whiten(e, rounding);
                end
                way = c.shift(e, y) - d;
                size_ = norm(way ./ units);
                if size_ <= 1e-9
                    if ~isempty(contradiction), rethrow(contradiction); end
                    d = d + way; converged = true;
                    break;
                end
                changes(:, end + 1) = d ./ units; ways(:, end + 1) = way ./ units; %#ok<AGROW>
                % Large residuals make the steps converge slowly or not at all. Then the last steps give a better one.
                steps = way .* 0.5 .^ (0:19);
                if size(ways, 2) > 1 && size_ > 0.1 * norm(ways(:, end - 1))
                    steps = [units .* K.accelerated(changes(:, max(1, end - 5):end), ways(:, max(1, end - 5):end)), steps]; %#ok<AGROW>
                end
                found = false;
                for step = steps
                    trial = d + step;
                    try
                        [r2, H2] = m.linearize(s, s.moveBy(x, trial));
                        newCost = costOf(trial, r2);
                    catch problem
                        if ~nuga.filtering.Support.isDomainError(problem), rethrow(problem); end
                        continue;
                    end
                    if ~(isfinite(newCost) && (newCost <= cost * (1 + 1e-10) || size_ <= 1e-6)), continue; end
                    d = trial; cost = newCost; r = r2; H = H2 * s.moveDerivative(x, trial);
                    found = true;
                    break;
                end
                if ~found, break; end
            end
            g = nuga.filtering.Gaussian(s, x, c.Posterior).moved(d);
            density = c.logLikelihood(y);
            if ~isempty(loss)
                density = density + loss.correction(W2.squares(r), weights, W2.Sizes);
                solution = struct('Loss', loss, 'Rows', {W2.Rows});
            end
            result = nuga.filtering.UpdateResult(innovation, y, density, converged, weights);
            u = K.learned(c, H, used, e, solution, @() s.moveDerivative(x, d));
        end

        function step = accelerated(changes, ways)
            %ACCELERATED The step to the point where the way to the next estimate is zero, if it is a linear function of the estimate.
            D = diff(ways, 1, 2);
            step = ways(:, end) - (diff(changes, 1, 2) + D) * nuga.estimation.LeastSquares.minimumNorm(D, ways(:, end), 1e-10);
        end

        function [g, r, u] = updateWithPoints(prior, m, points, weights, changes, loss)
            if m.NeedsRates, error('nuga:ValueError', 'This measurement has no update with sample points.'); end
            s = prior.States; R = m.Measured.Covariance;
            [images, to] = nuga.filtering.Gaussian.imagesOf(m.Function, points, m.Measured.States);
            [mean, S] = nuga.filtering.Gaussian.weightedMean(to, images, weights);
            e = to.difference(mean, m.Measured.Mean);
            if ~isa(to, 'nuga.filtering.VectorStates'), R = R.map(inv(to.moveDerivativeAt(mean, e, m.Measured.Mean))); end
            here = nuga.filtering.Covariance(changes .* sqrt(weights).'); zero = zeros(to.Dimension, s.Dimension); x = prior.Mean;
            [c, R, r, solution] = nuga.filtering.GroupWhitening.condition(@(R) nuga.filtering.Conditioning(here, zero, R, S), e, R, ...
                loss, m.Groups, true);
            d = c.shift(e, r.NormalizedInnovation);
            g = nuga.filtering.Gaussian(s, x, c.Posterior).moved(d);
            u = nuga.filtering.KalmanFilter.learned(c, S * pinv(here.Root), R, e, solution, @() s.moveDerivative(x, d));
        end
    end
end
