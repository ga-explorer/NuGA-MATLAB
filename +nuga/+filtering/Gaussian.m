classdef Gaussian
    %GAUSSIAN A state together with the covariance of its small changes.
    %   g = nuga.filtering.Gaussian(mean, covariance)                an uncertain vector
    %   g = nuga.filtering.Gaussian(states, mean, covariance)        a state of a nuga.filtering.StateSpace
    %
    %     normalizedErrorSquared distance logDensity
    %     map moved mapUnscented mapQuadrature bestLinearPart sigmaPoints quadraturePoints sample fuse
    %     withSide compose inverse                                   for versors
    %
    %   The state is States.moveBy(Mean, d) with a normal distribution of the coordinates d. The covariance is a
    %   nuga.filtering.Covariance, a matrix, a vector of variances or one variance. The operations keep the terms of first order
    %   in d.
    %
    %   A function for map gets the mean as a tangent. The option 'To' is the state space of the results, for a function that does
    %   not return numbers. The option 'Noise' is the covariance of an independent error of the result.
    %
    %   Example
    %     g = nuga.filtering.Gaussian([3; 4], 0.01);
    %     r = g.map(@(x) norm(x));                    % the distance from the origin
    %     r.Mean, r.Covariance.deviations()
    %
    %   See also nuga.filtering.Covariance, nuga.filtering.KalmanFilter.

    properties (SetAccess = private)
        States
        Mean
        Covariance
    end

    properties (Dependent)
        Dimension
    end

    methods
        function obj = Gaussian(states, mean, covariance)
            if nargin == 0, return; end
            if isnumeric(states)
                if nargin < 2, mean = []; end
                covariance = mean; mean = states;
                states = nuga.filtering.VectorStates(numel(mean));
            elseif nargin < 3
                covariance = [];
            end
            obj.States = states;
            obj.Mean = states.check(mean);
            obj.Covariance = nuga.filtering.Covariance.of(covariance, states.Dimension);
        end

        function n = get.Dimension(obj), n = obj.States.Dimension; end

        function s = normalizedErrorSquared(obj, state)
            %NORMALIZEDERRORSQUARED The number d' inv(P) d for the change d from the mean to a state.
            %   For a correct covariance and the true state it is a sample of the chi-squared distribution with Dimension degrees
            %   of freedom.
            s = obj.Covariance.normalizedSquare(obj.States.difference(obj.Mean, obj.States.check(state)));
        end

        function s = distance(obj, state)
            %DISTANCE The distance of a state from the mean in standard deviations.
            s = sqrt(obj.normalizedErrorSquared(state));
        end

        function v = logDensity(obj, state)
            %LOGDENSITY The logarithm of the density of the coordinates of a state.
            n = obj.Dimension;
            c = nuga.filtering.Conditioning(obj.Covariance, eye(n), nuga.filtering.Covariance.zero(n));
            d = obj.States.difference(obj.Mean, obj.States.check(state));
            v = c.logLikelihood(c.whiten(d, abs(d)));
        end

        function g = map(obj, f, varargin)
            %MAP The image under a function of the mean as a tangent.
            %   g = obj.map(f, 'To', states, 'Noise', covariance)
            o = nuga.filtering.Support.options(struct('To', [], 'Noise', []), varargin);
            y = f(obj.States.withRates(obj.Mean, eye(obj.Dimension)));
            if isempty(o.To)
                [v, rates] = nuga.filtering.NumbersWithRates.read(y);
                o.To = nuga.filtering.VectorStates(numel(v));
            else
                [v, rates] = o.To.readRates(y);
            end
            if isempty(rates), rates = zeros(o.To.Dimension, obj.Dimension); end
            g = nuga.filtering.Gaussian(o.To, v, obj.Covariance.map(rates) + nuga.filtering.Covariance.of(o.Noise, o.To.Dimension));
        end

        function g = moved(obj, change)
            %MOVED The mean after a change. The covariance goes along with the exact derivative of the move.
            s = obj.States;
            x = s.check(s.moveBy(obj.Mean, change));
            g = nuga.filtering.Gaussian(s, x, obj.Covariance.map(s.moveDerivativeAt(obj.Mean, change, x)));
        end

        function g = withSide(obj, side)
            %WITHSIDE The same uncertain versor with its error on the other side, 'body' or 'world'. The conversion is exact.
            s = obj.versors();
            if strcmp(s.Side, side), g = obj; return; end
            x = obj.Mean;
            if strcmp(side, 'body'), x = x.getInverse(); end
            g = nuga.filtering.Gaussian(s.withSide(side), obj.Mean, obj.Covariance.map(s.adjointMatrix(x)));
        end

        function g = compose(obj, first)
            %COMPOSE The product X1 X2 of two independent uncertain versors, which applies first = X2 first.
            s = obj.versors();
            b = first.withSide(s.Side);
            if strcmp(s.Side, 'body')
                P = obj.Covariance.map(s.adjointMatrix(b.Mean.getInverse())) + b.Covariance;
            else
                P = obj.Covariance + b.Covariance.map(s.adjointMatrix(obj.Mean));
            end
            g = nuga.filtering.Gaussian(s, obj.Mean.compose(b.Mean), P);
        end

        function g = inverse(obj)
            %INVERSE The inverse of an uncertain versor, with the error on the same side.
            s = obj.versors();
            x = obj.Mean;
            if strcmp(s.Side, 'world'), x = x.getInverse(); end
            g = nuga.filtering.Gaussian(s, obj.Mean.getInverse(), obj.Covariance.map(s.adjointMatrix(x)));
        end

        function g = fuse(obj, other)
            %FUSE The combination of two independent estimates of the same state.
            f = nuga.filtering.KalmanFilter(obj, 'KeepHistory', false);
            f.update(nuga.filtering.StateMeasurement(@(x) x, other));
            g = f.Estimate;
        end

        function x = sample(obj, count)
            %SAMPLE A random state, or a cell row of count states. The random numbers come from randn.
            obj.checkKnown('samples');
            S = obj.Covariance.Root;
            draw = @(varargin) obj.States.moveBy(obj.Mean, S * randn(size(S, 2), 1));
            if nargin < 2, x = draw(); else, x = arrayfun(draw, 1:count, 'UniformOutput', false); end
        end

        function [points, weights, changes] = sigmaPoints(obj, centerWeight)
            %SIGMAPOINTS States that have the mean and the covariance of this distribution.
            %   [points, weights, changes] = g.sigmaPoints(centerWeight)      points is a cell row, changes has the coordinates
            %
            %   The points are sqrt(n / (1 - centerWeight)) standard deviations away from the mean. All weights are positive or
            %   zero, so each covariance that is computed from the points has a square root. The mean has the weight 0 if
            %   centerWeight is not given.
            if nargin < 2, centerWeight = 0; end
            obj.checkKnown('sigma points');
            if ~(centerWeight >= 0 && centerWeight < 1), error('nuga:ValueError', 'The weight of the centre must be at least 0 and less than 1.'); end
            S = nuga.filtering.Support.compress(obj.Covariance.Root);
            [n, k] = size(S);
            if k == 0, points = {obj.Mean}; weights = 1; changes = zeros(n, 1); return; end
            S = S * sqrt(k / (1 - centerWeight));
            changes = [S, -S];
            weights = repmat(0.5 * (1 - centerWeight) / k, 2 * k, 1);
            if centerWeight > 0, changes = [zeros(n, 1), changes]; weights = [centerWeight; weights]; end
            points = obj.movedStates(changes);
        end

        function [points, weights, changes] = quadraturePoints(obj, order)
            %QUADRATUREPOINTS The points of Gauss's rule with order points in each direction, 5 if it is not given.
            %   [points, weights, changes] = g.quadraturePoints(order)
            %
            %   Means of polynomials in the coordinates are exact up to the degree 2 order - 1. The number of points is order to
            %   the power of the dimension, so the rule is for a few dimensions. Order 2 is similar to sigmaPoints.
            %
            %   The root of the covariance is symmetric. If the covariance has a symmetry that changes the order and the signs of
            %   the coordinates, such as the multiplication of complex numbers by i, then the points have it too.
            if nargin < 2, order = 5; end
            obj.checkKnown('quadrature points');
            n = obj.Dimension;
            [U, s] = nuga.filtering.Support.fullSvd(obj.Covariance.Root);
            k = sum(s > 1e-14 * max([0; s]));
            if order < 1 || order ^ k > 1e6
                error('nuga:ValueError', 'The order must be positive, and the rule can have a million points at most.');
            end
            S = U(:, 1:k) .* s(1:k).';
            if k == n, S = S * U.'; end
            [x, w] = nuga.filtering.Gaussian.gaussHermite(order);
            index = zeros(k, order ^ k);
            for j = 1:k, index(j, :) = mod(floor((0:order ^ k - 1) / order ^ (j - 1)), order) + 1; end
            changes = S * reshape(x(index), k, []);
            weights = prod(reshape(w(index), k, []), 1).';
            points = obj.movedStates(changes);
        end

        function g = mapUnscented(obj, f, varargin)
            %MAPUNSCENTED The image under a function of plain states, from sigmaPoints. The function needs no derivative.
            %   g = obj.mapUnscented(f, 'To', states, 'Noise', covariance, 'CenterWeight', 0)
            o = nuga.filtering.Support.options(struct('To', [], 'Noise', [], 'CenterWeight', 0), varargin);
            [points, weights] = obj.sigmaPoints(o.CenterWeight);
            [images, to] = obj.imagesOf(f, points, o.To);
            [m, S] = obj.weightedMean(to, images, weights);
            P = nuga.filtering.Covariance(nuga.filtering.Support.compress(S));
            g = nuga.filtering.Gaussian(to, m, P + nuga.filtering.Covariance.of(o.Noise, to.Dimension));
        end

        function g = mapQuadrature(obj, f, varargin)
            %MAPQUADRATURE The image under a function of plain states, from quadraturePoints.
            %   g = obj.mapQuadrature(f, 'To', states, 'Noise', covariance, 'Order', 5)
            o = nuga.filtering.Support.options(struct('To', [], 'Noise', [], 'Order', 5), varargin);
            r = obj.bestLinearPart(f, 'To', o.To, 'Order', o.Order);
            g = nuga.filtering.Gaussian(r.States, r.Mean, r.Covariance + nuga.filtering.Covariance.of(o.Noise, r.States.Dimension));
        end

        function r = bestLinearPart(obj, f, varargin)
            %BESTLINEARPART The linear function of the coordinates that is nearest to a function in the mean square.
            %   r = obj.bestLinearPart(f, 'To', states, 'Order', 5)
            %
            %   The function is moveBy(Mean, Gain * d + e), where e is not correlated with the coordinates d. The fields of the
            %   struct r are
            %     States, Mean  the space and the mean of the values
            %     Gain          the matrix of the linear function
            %     Distortion    the covariance of e
            %     Covariance    the covariance of the values, Gain * P * Gain' plus the one of e
            %     LinearShare   the part of the total variance that the linear function explains, between 0 and 1
            %
            %   For a memoryless amplifier with a Gaussian input, Gain is Bussgang's gain, and the rest is the distortion. If the
            %   function commutes with the phase of complex numbers and the input has no preferred phase, Gain does so exactly.
            o = nuga.filtering.Support.options(struct('To', [], 'Order', 5), varargin);
            H = nuga.filtering.Support;
            [points, weights, changes] = obj.quadraturePoints(o.Order);
            [images, to] = obj.imagesOf(f, points, o.To);
            [m, S] = obj.weightedMean(to, images, weights);
            [U, s, V] = H.thinSvd(changes .* sqrt(weights).');
            k = sum(s > 1e-13 * max([0; s]));
            V = V(:, 1:k);
            along = S * V;
            C = @nuga.filtering.Covariance;
            % The rest is the part of the values that is orthogonal to all linear functions.
            r = struct('States', to, 'Mean', m, 'Gain', (along ./ s(1:k).') * U(:, 1:k).', 'Distortion', C(H.compress(S - along * V.')), ...
                'Covariance', C(H.compress(S)), 'LinearShare', 1);
            total = sum(r.Covariance.Root(:) .^ 2);
            if total > 0, r.LinearShare = 1 - sum(r.Distortion.Root(:) .^ 2) / total; end
        end
    end

    methods (Access = private)
        function s = versors(obj)
            s = obj.States;
            if ~isa(s, 'nuga.filtering.VersorStates'), error('nuga:ValueError', 'This operation needs an uncertain versor.'); end
        end

        function checkKnown(obj, name)
            if ~obj.Covariance.IsFinite, error('nuga:ValueError', 'A state with unknown directions has no %s.', name); end
        end

        function points = movedStates(obj, changes)
            points = cell(1, size(changes, 2));
            for i = 1:numel(points), points{i} = obj.States.moveBy(obj.Mean, changes(:, i)); end
        end
    end

    methods (Static, Hidden)
        function [images, to] = imagesOf(f, points, to)
            %IMAGESOF The images of sample points, and the state space of the images.
            images = cell(size(points));
            for i = 1:numel(points)
                y = f(points{i});
                if isempty(to), to = nuga.filtering.VectorStates(numel(nuga.filtering.NumbersWithRates.read(y))); end
                images{i} = to.readRates(y);
            end
        end

        function [m, S] = weightedMean(states, points, weights)
            %WEIGHTEDMEAN The mean of states, and a root of their covariance with one column for each state.
            [~, i] = max(weights);
            m = points{i};
            for k = 1:50
                changes = cellfun(@(y) states.difference(m, y), points, 'UniformOutput', false);
                changes = horzcat(changes{:});
                step = changes * weights;
                if nuga.filtering.Support.largest(step) <= 1e-13 * nuga.filtering.Support.largest(changes), break; end
                m = states.moveBy(m, step);
                if isa(states, 'nuga.filtering.VectorStates'), changes = changes - step; break; end
            end
            S = changes .* sqrt(weights).';
        end

        function [x, w] = gaussHermite(order)
            %GAUSSHERMITE The points and the weights of Gauss's rule for the normal distribution.
            if order == 1, x = 0; w = 1; return; end
            b = sqrt(1:order - 1);
            x = sort(eig(diag(b, 1) + diag(b, -1)));
            [p, last] = polynomials(x);
            x = x - last ./ (sqrt(order) * p(:, end));
            p = polynomials(x);
            w = 1 ./ sum(p .^ 2, 2);
            w = w / sum(w);
            function [p, last] = polynomials(x)
                % The orthonormal polynomials: the last one is zero at the points, and the squares of the others give the weight.
                p = [ones(size(x)), x];
                for n = 2:order, p(:, n + 1) = (x .* p(:, n) - sqrt(n - 1) * p(:, n - 1)) / sqrt(n); end
                last = p(:, end);
                p = p(:, 1:end - 1);
            end
        end
    end
end
