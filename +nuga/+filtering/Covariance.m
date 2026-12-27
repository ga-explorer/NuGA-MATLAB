classdef Covariance
    %COVARIANCE A covariance as a square root S with P = S S', and directions about which nothing is known.
    %   P = nuga.filtering.Covariance(root)            the covariance root * root'
    %   P = nuga.filtering.Covariance(root, unknown)   and the columns of unknown are directions about which nothing is known
    %
    %     fromMatrix fromDeviations zero unknownIn of join      (static)
    %     matrix deviations whitening map plus block normalizedSquare
    %
    %   An uncertain quantity is x = m + S u + D c. The numbers u have the mean 0 and the variance 1 and are independent, and
    %   the numbers c are completely unknown. No covariance is ever subtracted, so the result cannot lose its positive sign.
    %   The filters for symmetric systems also use complex roots. The real and the imaginary part of the complex vector then
    %   have the joint covariance [real(P), -imag(P); imag(P), real(P)].
    %
    %   Example
    %     P = nuga.filtering.Covariance.fromDeviations([1; 0.1]);
    %     Q = P.map([1 1; 0 1]) + nuga.filtering.Covariance.of(0.01, 2);
    %     Q.matrix()
    %
    %   See also nuga.filtering.LinearKalmanFilter, nuga.filtering.Gaussian.

    properties (SetAccess = private)
        Root                % n x k matrix S
        Unknown             % n x q matrix D
    end

    properties (SetAccess = private, Hidden)
        Sources = cell(0, 2)    % the parts M X M' that come from a NoiseEstimate, one row {estimate, M} for each. A filter uses
                                % them to improve the estimates.
    end

    properties (Dependent)
        Dimension           % the number n of coordinates
        IsFinite            % false if nothing is known about some direction
    end

    methods
        function obj = Covariance(root, unknown, sources)
            if nargin == 0, root = zeros(0, 0); end
            if nargin < 2, unknown = zeros(size(root, 1), 0); end
            if size(unknown, 1) ~= size(root, 1)
                error('nuga:ValueError', 'The unknown directions need one row for each coordinate.');
            end
            if ~all(isfinite(root(:))) || ~all(isfinite(unknown(:))), error('nuga:ValueError', 'The root must be finite.'); end
            obj.Root = root;
            obj.Unknown = unknown;
            if nargin > 2, obj.Sources = sources; end
        end

        function n = get.Dimension(obj), n = size(obj.Root, 1); end
        function tf = get.IsFinite(obj), tf = size(obj.Unknown, 2) == 0; end

        function P = matrix(obj)
            %MATRIX The matrix S S'. It is an error if a direction is unknown.
            if ~obj.IsFinite, error('nuga:ValueError', 'The covariance has directions about which nothing is known.'); end
            P = obj.Root * obj.Root';
        end

        function d = deviations(obj)
            %DEVIATIONS The standard deviation of each coordinate, infinite if an unknown direction moves it.
            d = nuga.filtering.Support.rowNorms(obj.Root);
            s = nuga.filtering.Support.rowNorms(obj.Unknown);
            d(s > 1e-12 * max([0; s])) = Inf;
        end

        function W = whitening(obj)
            %WHITENING A matrix W with |W e|^2 = e' inv(P) e.
            %   It has no rows for unknown directions, which count as zero. It is an error if some direction is exact.
            H = nuga.filtering.Support;
            n = obj.Dimension;
            s = H.rowNorms([obj.Root, obj.Unknown]);
            if n == 0 || any(s == 0), error('nuga:ValueError', 'An exact direction has no weight.'); end
            rest = eye(n);
            if ~obj.IsFinite
                [U, t] = H.fullSvd(obj.Unknown ./ s);
                rest = U(:, sum(t > 1e-13) + 1:end)';
            end
            L = H.compress(rest * (obj.Root ./ s));
            k = size(rest, 1);
            if size(L, 2) < k || k > 0 && min(svd(L)) <= 1e-13, error('nuga:ValueError', 'An exact direction has no weight.'); end
            W = H.solveLower(L, rest) ./ s.';
        end

        function P = map(obj, F)
            %MAP The covariance of F x, for a matrix F or a nuga.outermorphisms.Outermorphism.
            if isa(F, 'nuga.outermorphisms.Outermorphism'), F = F.Matrix; end
            D = F * obj.Unknown;
            if ~isempty(D)
                % The directions that F removes, or that become dependent, leave the list.
                [U, s] = nuga.filtering.Support.thinSvd(D);
                r = sum(s > 1e-13 * norm(abs(F) * abs(obj.Unknown), 'fro'));
                if r < size(D, 2), D = U(:, 1:r) .* s(1:r).'; end
                D = nuga.filtering.Support.withoutRounding(D, abs(F) * nuga.filtering.Support.rowNorms(obj.Unknown));
            else
                D = zeros(size(F, 1), 0);
            end
            P = nuga.filtering.Covariance(nuga.filtering.Support.compress(F * obj.Root), D, obj.mappedSources(@(M) F * M));
        end

        function P = plus(p, q)
            %PLUS The covariance of the sum of two independent quantities.
            D = [p.Unknown, q.Unknown];
            if ~p.IsFinite && ~q.IsFinite
                both = nuga.filtering.Covariance.unknownIn(D).map(eye(p.Dimension));
                D = both.Unknown;
            end
            P = nuga.filtering.Covariance(nuga.filtering.Support.compress([p.Root, q.Root]), D, [p.Sources; q.Sources]);
        end

        function P = block(obj, rows)
            %BLOCK The covariance of some of the coordinates.
            I = eye(obj.Dimension);
            P = obj.map(I(rows, :));
        end

        function s = normalizedSquare(obj, e)
            %NORMALIZEDSQUARE The number e' inv(P) e.
            %   Unknown directions count as zero. The result is infinite if the error leaves the range of P.
            n = obj.Dimension;
            c = nuga.filtering.Conditioning(obj, eye(n), nuga.filtering.Covariance.zero(n));
            try
                s = sum(abs(c.whiten(e(:), abs(e(:)))) .^ 2);
            catch problem
                if ~nuga.filtering.Support.isValueError(problem), rethrow(problem); end
                s = Inf;
            end
        end
    end

    methods (Hidden)
        function P = fixed(obj)
            %FIXED The same covariance without its sources.
            P = obj;
            P.Sources = cell(0, 2);
        end

        function P = selectRows(obj, rows)
            %SELECTROWS The covariance of some of the coordinates, with the rows of the present root.
            P = nuga.filtering.Covariance(obj.Root(rows, :), obj.Unknown(rows, :), obj.mappedSources(@(M) M(rows, :)));
        end

        function P = scaleRows(obj, f)
            %SCALEROWS The covariance after a multiplication of each coordinate by a factor, with the rows of the present root.
            P = nuga.filtering.Covariance(f .* obj.Root, f .* obj.Unknown, obj.mappedSources(@(M) f .* M));
        end
    end

    methods (Access = private)
        function s = mappedSources(obj, f)
            s = obj.Sources;
            for i = 1:size(s, 1), s{i, 2} = f(s{i, 2}); end
        end
    end

    methods (Static)
        function P = fromMatrix(p)
            %FROMMATRIX The covariance with a symmetric positive semidefinite matrix.
            n = size(p, 1);
            if size(p, 2) ~= n, error('nuga:ValueError', 'A covariance must be a square matrix.'); end
            unit = sqrt(max(diag(p), 0));
            unit(unit == 0) = 1;
            scaled = p ./ unit ./ unit.';
            if ~all(all(abs(scaled - scaled.') <= 1e-8)), error('nuga:ValueError', 'A covariance must be symmetric.'); end
            [V, L] = eig(0.5 * (scaled + scaled.'));
            v = diag(L);
            if n > 0 && ~(min(v) >= -1e-10 * max([1; v])), error('nuga:ValueError', 'A covariance must not have negative eigenvalues.'); end
            v(v <= 1e-15 * n) = 0;   % below the rounding error of the matrix
            P = nuga.filtering.Covariance(nuga.filtering.Support.compress(unit .* V .* sqrt(v).'));
        end

        function P = fromDeviations(d)
            %FROMDEVIATIONS Independent coordinates with the standard deviations in the vector d.
            if any(d < 0), error('nuga:ValueError', 'A standard deviation must not be negative.'); end
            P = nuga.filtering.Covariance(diag(d(:)));
        end

        function P = zero(n)
            %ZERO The covariance of n exact numbers.
            P = nuga.filtering.Covariance(zeros(n, 0));
        end

        function P = unknownIn(directions)
            %UNKNOWNIN Nothing is known about n coordinates, or about the given directions (the columns of a matrix).
            %   P = nuga.filtering.Covariance.unknownIn(n)
            %   P = nuga.filtering.Covariance.unknownIn(D)
            if isscalar(directions), directions = eye(directions); end
            P = nuga.filtering.Covariance(zeros(size(directions, 1), 0), directions);
        end

        function P = of(value, n)
            %OF A covariance of n coordinates from a Covariance, a matrix, a vector of variances, one variance, or [] for zero.
            %   A nuga.filtering.NoiseEstimate gives its present value. If it has fewer coordinates, it is repeated for each object.
            if isa(value, 'nuga.filtering.NoiseEstimate') || isa(value, 'nuga.filtering.MappedNoise')
                P = value.covarianceFor(n);
                return;
            end
            if isa(value, 'nuga.filtering.Covariance')
                P = value;
            elseif isempty(value)
                P = nuga.filtering.Covariance.zero(n);
            elseif isvector(value)
                if any(value < 0), error('nuga:ValueError', 'A variance must not be negative.'); end
                if isscalar(value), value = repmat(value, n, 1); end
                P = nuga.filtering.Covariance.fromDeviations(sqrt(value));
            else
                P = nuga.filtering.Covariance.fromMatrix(value);
            end
            if P.Dimension ~= n
                error('nuga:ValueError', 'Expected a covariance of %d coordinates, not of %d.', n, P.Dimension);
            end
        end

        function P = join(varargin)
            %JOIN The covariance of independent quantities, one after the other.
            roots = cellfun(@(p) p.Root, varargin, 'UniformOutput', false);
            unknown = cellfun(@(p) p.Unknown, varargin, 'UniformOutput', false);
            sources = cell(0, 2); n = sum(cellfun(@(p) p.Dimension, varargin)); first = 0;
            for k = 1:numel(varargin)
                p = varargin{k};
                rows = first + (1:p.Dimension);
                for i = 1:size(p.Sources, 1)
                    M = zeros(n, size(p.Sources{i, 2}, 2));
                    M(rows, :) = p.Sources{i, 2};
                    sources(end + 1, :) = {p.Sources{i, 1}, M}; %#ok<AGROW>
                end
                first = first + p.Dimension;
            end
            P = nuga.filtering.Covariance(nuga.filtering.Support.blocks(roots{:}), nuga.filtering.Support.blocks(unknown{:}), sources);
        end
    end
end
