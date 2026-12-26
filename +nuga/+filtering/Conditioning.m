classdef (Hidden) Conditioning
    %CONDITIONING The measurement z = H x + v of x = m + S u + D c. For internal use of the filters.
    %   c = nuga.filtering.Conditioning(prior, H, noise)
    %   c = nuga.filtering.Conditioning(prior, H, noise, shared)
    %
    %   shared is the derivative of the measurement by the numbers u, if the noise shares them with the state. Then H is used
    %   only for the unknown directions and for the size of the numbers.

    properties (SetAccess = private)
        Posterior           % the covariance after the measurement
        Rank                % the number of independent numbers that can be compared with the prediction
    end

    properties (Access = private)
        Scale
        First = []
        HasFirst = false
        Rest
        Order
        UnknownRank = 0
        Triangle
        Others
        Along
        LogVolume = 0
    end

    methods
        function obj = Conditioning(prior, H, noise, shared)
            if ~noise.IsFinite, error('nuga:ValueError', 'The noise must have a finite covariance.'); end
            G = nuga.filtering.Support;
            R = noise.Root; D = prior.Unknown;
            n = prior.Dimension; m = size(H, 1);
            S = [prior.Root, zeros(n, size(R, 2))];
            % Rows of size 1. The size is the one before any cancellation, so a small remainder counts as zero.
            if nargin < 4
                shared = H * prior.Root;
                sizes = abs(H) * G.rowNorms(prior.Root);
            else
                sizes = G.rowNorms(shared);
            end
            A = [shared, R];
            sizes = sizes + G.rowNorms(R);
            sizesD = abs(H) * G.rowNorms(D);
            B = H * D;
            seen = G.rowNorms(B) > 1e-12 * sizesD;
            B(~seen, :) = 0;
            sizes(seen) = sizesD(seen);
            sizes(~(sizes > 0)) = 1;
            A = A ./ sizes; B = B ./ sizes;
            obj.Rest = eye(m);
            if any(seen)
                [U, t, V] = G.fullSvd(B);
                r = sum(t > 1e-12);
                obj.First = D * (V(:, 1:r) ./ t(1:r).') * U(:, 1:r)';
                obj.HasFirst = true;
                obj.Rest = U(:, r + 1:end)';
                S = S - obj.First * A;
                A = obj.Rest * A;
                D = G.withoutRounding(D * V(:, r + 1:end), G.rowNorms(D));
                obj.LogVolume = sum(log(t(1:r)));
                obj.UnknownRank = r;
            end
            k = size(A, 2);
            if isempty(A)
                Q = eye(k); T = zeros(k, size(A, 1)); obj.Order = (1:size(A, 1)).'; r = 0;
            else
                [Q, T, E] = qr(A');
                [obj.Order, ~] = find(E);
                r = sum(abs(T(1:size(T, 1) + 1:min(size(T)) * size(T, 1))) > 1e-14 * max(k, m));
            end
            obj.Rank = r;
            obj.Triangle = T(1:r, 1:r)';
            obj.Others = T(1:r, r + 1:end)';
            obj.Along = S * Q(:, 1:r);
            obj.Posterior = nuga.filtering.Covariance(G.compress(S * Q(:, r + 1:end)), D);
            obj.Scale = sizes;
            used = sizes;
            if ~obj.HasFirst && r < m, used = sizes(obj.Order(1:r)); end
            obj.LogVolume = obj.LogVolume + sum(log(abs(diag(obj.Triangle)))) + sum(log(used));
        end

        function y = whiten(obj, innovation, sizes)
            %WHITEN The innovation in units of its standard deviations. The columns of a matrix are separate innovations.
            %   It is an error if exact parts of the measurement contradict each other or the state. sizes has the size of the
            %   numbers whose difference is the innovation.
            if nargin < 3, sizes = 0; end
            e = obj.Rest * (innovation ./ obj.Scale);
            e = e(obj.Order, :);
            y = nuga.filtering.Support.solveLower(obj.Triangle, e(1:obj.Rank, :));
            left = e(obj.Rank + 1:end, :) - obj.Others * y;
            if ~isempty(left)
                full = (sizes + abs(innovation)) ./ obj.Scale;
                if any(max(abs(left), [], 1) > 1e-8 * sqrt(sum(full .^ 2, 1)))
                    error('nuga:ValueError', 'An exact measurement contradicts the state or another exact measurement.');
                end
            end
        end

        function d = shift(obj, innovation, whitened)
            %SHIFT The change of the estimate.
            d = obj.Along * whitened;
            if obj.HasFirst, d = d + obj.First * (innovation ./ obj.Scale); end
        end

        function K = gain(obj)
            %GAIN The matrix K with shift = K * innovation.
            K = zeros(size(obj.Along, 1), numel(obj.Scale));
            if obj.HasFirst, K = obj.First; end
            if obj.Rank > 0
                K = K + obj.Along * nuga.filtering.Support.solveLower(obj.Triangle, obj.Rest(obj.Order(1:obj.Rank), :));
            end
            K = K ./ obj.Scale.';
        end

        function W = whiteningMatrix(obj)
            %WHITENINGMATRIX The matrix W with whiten(e) = W e.
            %   W' W is the inverse of the covariance of the innovation, without the directions about which nothing was known before.
            W = nuga.filtering.Support.solveLower(obj.Triangle, obj.Rest(obj.Order(1:obj.Rank), :)) ./ obj.Scale.';
        end

        function v = logLikelihood(obj, whitened)
            %LOGLIKELIHOOD The logarithm of the density of the measurement.
            %   A direction about which nothing was known before has no finite density. Its infinite constant is left out.
            v = -0.5 * (sum(abs(whitened) .^ 2) + (obj.Rank + obj.UnknownRank) * log(2 * pi)) - obj.LogVolume;
        end
    end
end
