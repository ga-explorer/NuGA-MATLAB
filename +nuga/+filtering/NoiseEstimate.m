classdef NoiseEstimate < handle
    %NOISEESTIMATE A noise covariance that a filter estimates.
    %   q = nuga.filtering.NoiseEstimate(start)
    %   q = nuga.filtering.NoiseEstimate(start, 'Structure', 'full', 'Confidence', 1, 'Memory', [])
    %
    %     matrix varianceDeviations through
    %     fit                                 (static)
    %
    %   It takes the place of the covariance in the methods of the filters, which improve it with each measurement. start is a first
    %   guess: a positive definite matrix, a vector of variances, one variance or a nuga.filtering.Covariance. The Structure says what
    %   can change:
    %     'full'       the whole matrix
    %     'diagonal'   the variance of each coordinate, if the start is a diagonal matrix
    %     'scale'      one factor for the whole matrix
    %     a group      of nuga.symmetry: all matrices that commute with it, if the start commutes with it
    %
    %   Confidence is the number of samples that the guess is worth. Memory is the number of measurements after which old ones are
    %   forgotten, for noise that changes slowly. Without it, the noise is constant and all measurements count. Choose the start rather
    %   too large than too small, because the filter recognises a noise that is too large faster.
    %
    %   The errors of n similar objects in one measurement, such as n markers, can share one estimate for a single object.
    %
    %   Example
    %     r = nuga.filtering.NoiseEstimate(1);
    %     f = nuga.filtering.LinearKalmanFilter(0, nuga.filtering.Covariance.unknownIn(1));
    %     for k = 1:400, f.update(5 + 0.1 * (-1) ^ k, 1, r); end
    %     r.matrix()                          % near 0.01
    %
    %   See also nuga.filtering.LinearKalmanFilter, nuga.filtering.KalmanFilter.

    properties
        IsFixed = false     % true to use the present value without changing it
    end

    properties (SetAccess = private)
        Memory = []
    end

    properties (Dependent)
        Dimension
    end

    properties (Hidden)
        Information         % Fisher's information about the relative changes of the covariance, in the coordinates of the structure
    end

    properties (SetAccess = private, Hidden)
        Root                % the symmetric root, which keeps every structure
        Basis               % a cell row with the changes that the structure allows
        Id                  % a number that no other estimate has
    end

    methods
        function obj = NoiseEstimate(start, varargin)
            persistent count
            if nargin == 0, return; end
            if isempty(count), count = 0; end
            count = count + 1;
            obj.Id = count;
            o = nuga.filtering.Support.options(struct('Structure', 'full', 'Confidence', 1, 'Memory', []), varargin);
            if isa(start, 'nuga.filtering.Covariance'), start = start.matrix(); elseif isvector(start), start = diag(start(:)); end
            if ~(o.Confidence > 0), error('nuga:ValueError', 'The confidence must be positive.'); end
            if ~isempty(o.Memory) && ~(o.Memory >= 2), error('nuga:ValueError', 'The memory must have at least two measurements.'); end
            obj.setMatrix(start);
            obj.Memory = o.Memory;
            obj.Basis = nuga.filtering.NoiseEstimate.basisOf(o.Structure, start);
            obj.Information = 0.5 * o.Confidence * eye(numel(obj.Basis));
        end

        function n = get.Dimension(obj), n = size(obj.Root, 1); end

        function P = matrix(obj)
            %MATRIX The present estimate.
            P = obj.Root * obj.Root.';
        end

        function d = varianceDeviations(obj)
            %VARIANCEDEVIATIONS The standard deviation of the error of each variance on the diagonal of the matrix.
            rows = cellfun(@diag, obj.changes(), 'UniformOutput', false);
            rows = [rows{:}];
            d = sqrt(max(sum(rows .* (obj.Information \ rows.').', 2), 0));
        end

        function m = through(obj, G)
            %THROUGH The covariance of G w for a noise w with this covariance.
            %   m = q.through(G)
            %
            %   For example, w is the noise of an acceleration that changes a velocity and a position. m remembers this estimate, and
            %   the filters read the present value when they use it.
            m = nuga.filtering.MappedNoise(obj, G);
        end
    end

    methods (Static)
        function r = fit(run, estimates, varargin)
            %FIT The noise with the largest likelihood for recorded data.
            %   r = nuga.filtering.NoiseEstimate.fit(run, {q, r}, 'MaxIterations', 50, 'Tolerance', 1e-6)
            %
            %   run() makes a filter, gives it all the data, and returns it. The filter must use the estimates, which hold the result at
            %   the end. varianceDeviations then tells how well the data determine each variance. Tolerance is the size of the last step
            %   in standard deviations. The struct r has the fields
            %     LogLikelihood   the largest logarithm of the likelihood
            %     Filter          the filter with the final noise after all measurements, for example for smooth
            %     Iterations
            %     IsConverged
            %
            %   For a linear filter, the derivatives are exact. For a nonlinear one, they leave out the change of the linearisation, so
            %   the result can differ from the largest likelihood by a small part of its standard deviation.
            o = nuga.filtering.Support.options(struct('MaxIterations', 50, 'Tolerance', 1e-6), varargin);
            if ~iscell(estimates), estimates = {estimates}; end
            before = cellfun(@(e) e.IsFixed, estimates);
            for i = 1:numel(estimates), estimates{i}.IsFixed = true; end
            try
                r = nuga.filtering.NoiseLearner.fit(run, estimates, o.MaxIterations, o.Tolerance);
            catch problem
                for i = 1:numel(estimates), estimates{i}.IsFixed = before(i); end
                rethrow(problem);
            end
            for i = 1:numel(estimates), estimates{i}.IsFixed = before(i); end
        end
    end

    methods (Hidden)
        function P = covarianceFor(obj, n)
            %COVARIANCEFOR The covariance of independent copies of the noise with n numbers together.
            d = obj.Dimension;
            if mod(n, d) ~= 0, error('nuga:ValueError', 'Expected a covariance of %d coordinates, not of %d.', n, d); end
            P = nuga.filtering.Covariance(obj.Root, zeros(d, 0), {obj, eye(d)});
            if n ~= d
                parts = repmat({P}, 1, n / d);
                P = nuga.filtering.Covariance.join(parts{:});
            end
        end

        function setMatrix(obj, P)
            n = size(P, 1);
            isValid = n > 0 && size(P, 2) == n && all(diag(P) > 0);
            if isValid
                [V, L] = eig(0.5 * (P + P.'));
                v = diag(L);
                isValid = min(v) > 1e-14 * max(v);
            end
            if ~isValid, error('nuga:ValueError', 'The noise must have a positive definite covariance.'); end
            obj.Root = (V .* sqrt(v).') * V.';
        end

        function setRoot(obj, root), obj.Root = root; end

        function list = changes(obj)
            %CHANGES The changes of the covariance for the coordinates of the structure.
            list = cellfun(@(B) obj.Root * B * obj.Root, obj.Basis, 'UniformOutput', false);
        end

        function X = combination(obj, step)
            X = zeros(obj.Dimension);
            for i = 1:numel(obj.Basis), X = X + step(i) * obj.Basis{i}; end
        end

        function [low, high] = extent(obj, step)
            %EXTENT The smallest and the largest eigenvalue of a relative change.
            X = obj.combination(step);
            v = eig(0.5 * (X + X.'));
            low = min(v); high = max(v);
        end

        function T = change(obj, step)
            %CHANGE Change the covariance to C (1 + X) C, and return the matrix of the new directions in terms of the old ones.
            old = obj.Root;
            obj.setMatrix(old * (eye(obj.Dimension) + obj.combination(step)) * old);
            turn = old \ obj.Root;
            k = numel(obj.Basis);
            T = zeros(k);
            for a = 1:k
                M = turn * obj.Basis{a} * turn.';
                for b = 1:k, T(a, b) = sum(sum(obj.Basis{b} .* M)); end
            end
        end
    end

    methods (Static, Access = private)
        function list = basisOf(structure, start)
            %BASISOF An orthonormal basis of the symmetric matrices X with which the covariance C (1 + X) C keeps its structure.
            n = size(start, 1); one = eye(n);
            isName = ischar(structure) || isa(structure, 'string');
            if isName && strcmp(structure, 'scale'), list = {one / sqrt(n)}; return; end
            if isName && strcmp(structure, 'diagonal')
                if any(any(start ~= diag(diag(start)))), error('nuga:ValueError', 'The start of a diagonal noise must be a diagonal matrix.'); end
                list = arrayfun(@(i) diag(one(:, i)), 1:n, 'UniformOutput', false);
                return;
            end
            list = {};
            for i = 1:n
                for j = 1:i
                    B = zeros(n);
                    B(i, j) = sqrt(0.5); B(j, i) = sqrt(0.5);
                    if i == j, B(i, i) = 1; end
                    list{end + 1} = B; %#ok<AGROW>
                end
            end
            if isName && strcmp(structure, 'full'), return; end
            if isName || ~ismethod(structure, 'average')
                error('nuga:ValueError', 'The structure must be ''full'', ''diagonal'', ''scale'' or a group.');
            end
            if nuga.filtering.Support.largest(structure.average(start) - start) > 1e-9 * nuga.filtering.Support.largest(start)
                error('nuga:ValueError', 'The start does not have the symmetry of the group.');
            end
            columns = cellfun(@(B) B(:), list, 'UniformOutput', false);
            means = cellfun(@(B) reshape(structure.average(B), [], 1), list, 'UniformOutput', false);
            columns = [columns{:}];
            P = columns.' * [means{:}];
            [V, L] = eig(0.5 * (P + P.'));
            kept = columns * V(:, diag(L) > 0.5);
            list = arrayfun(@(i) reshape(kept(:, i), n, n), 1:size(kept, 2), 'UniformOutput', false);
        end
    end
end
