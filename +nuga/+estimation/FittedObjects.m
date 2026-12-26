classdef FittedObjects
    %FITTEDOBJECTS Flats, rounds and subspaces fitted to data points, with derivatives by the points.
    %
    %     fitFlat fitRound principalSubspace      (static)
    %
    %   The points are the columns of a matrix or a cell array of vectors. If some of them are a nuga.calculus.VectorTangent, the
    %   results have rates, so the functions show how a fitted object changes when its data points move. The results can go to the
    %   encoders of the CGA and PGA spaces.
    %
    %   Example
    %     line = nuga.estimation.FittedObjects.fitFlat([0 1 2; 0.1 0.9 2; 0 0.1 -0.1], 1);
    %     cga = nuga.geometry.CanonicalCGaGeometricSpace.create(3);
    %     X = cga.opnsFlat(line.Center, line.Attitude);
    %
    %   See also nuga.estimation.TransformationFit, nuga.calculus.VectorTangent.

    properties (Constant, Hidden)
        SEPARATION = 1e-10  % two parts of the data with a relative difference below this limit are not separated
    end

    methods (Static)
        function r = principalSubspace(points, dimension)
            %PRINCIPALSUBSPACE The subspace through the origin that is closest to the points, as a struct (Subspace, SquaredError).
            %   An error is raised if the singular values number dimension and dimension + 1 are equal, where the best subspace is
            %   not unique.
            H = nuga.estimation.FittedObjects;
            d = H.read(points, []);
            [Q, N, e, de] = H.mainDirections(d.x, d.dx, dimension);
            r = struct('Subspace', H.blade(d, Q, N), 'SquaredError', H.number(d, e, de));
        end

        function r = fitFlat(points, dimension, weights)
            %FITFLAT The flat with the smallest sum of squared distances: a line for the dimension 1, a plane for 2.
            %   r = nuga.estimation.FittedObjects.fitFlat(points, dimension, weights)
            %
            %   The struct r has the fields Center, which is the weighted mean of the points, the unit blade Attitude, and the
            %   weighted SquaredError. An error is raised if the points do not decide the direction of the flat.
            if nargin < 3, weights = []; end
            H = nuga.estimation.FittedObjects;
            d = H.read(points, weights);
            roots = sqrt(d.w).';
            [center, dCenter] = H.weighted(d, d.w / sum(d.w));
            dx = (d.dx - reshape(dCenter, numel(center), 1, size(dCenter, 2))) .* roots;
            [Q, N, e, de] = H.mainDirections((d.x - center) .* roots, dx, dimension);
            r = struct('Center', H.vector(d, center, dCenter), 'Attitude', H.blade(d, Q, N), 'SquaredError', H.number(d, e, de));
        end

        function r = fitRound(points, dimension, weights)
            %FITROUND The round with the smallest sum of squared distances to the points.
            %   r = nuga.estimation.FittedObjects.fitRound(points, dimension, weights)
            %
            %   dimension is the dimension of the flat that contains the round: 2 for a circle, 3 for a sphere. The default is the
            %   dimension of the space. The struct r has the fields Center, Attitude (the unit blade of the flat), Radius,
            %   SquaredError and IsConverged. An error is raised if the points do not decide the round.
            if nargin < 3, weights = []; end
            H = nuga.estimation.FittedObjects;
            d = H.read(points, weights);
            n = size(d.x, 1); p = size(d.dx, 3);
            if nargin < 2 || isempty(dimension), dimension = n; end
            k = dimension;
            if k < 1 || k > n, error('nuga:ValueError', 'The dimension must be from 1 to %d.', n); end
            total = sum(d.w);
            origin = d.x * d.w / total;
            unit = sqrt(sum(d.w.' .* sum((d.x - origin) .^ 2, 1)) / total);
            if unit == 0, H.undecided(); end
            x = (d.x - origin) / unit; roots = sqrt(d.w);
            Q = H.mainDirections(x .* roots.', zeros([size(x), 0]), k);
            % The start is linear: 2 c.a + (r^2 - c^2) = a^2 for the coordinates a in the flat.
            a = Q.' * x;
            [s, rank] = nuga.estimation.LeastSquares.minimumNorm([2 * a.', ones(numel(roots), 1)] .* roots, roots .* sum(a .^ 2, 1).', 1e-10);
            if rank < k + 1, H.undecided(); end
            start = nuga.estimation.RoundModel(x, d.w, Q * s(1:k), Q, sqrt(max(s(k + 1) + sum(s(1:k) .^ 2), 0)));
            fit = nuga.estimation.LeastSquares.solve(@(f) f.residuals(), @(f, step) f.moved(step), start, 'Size', sqrt(total));
            best = fit.State;
            for i = 1:2     % Newton steps give the last digits
                h = best.hessian();
                lambda = sort(eig(h));
                if ~(lambda(1) > H.SEPARATION * lambda(end)), H.undecided(); end
                best = best.moved(-(h \ best.gradient()));
            end
            h = best.hessian();
            rates = zeros(size(h, 1), p); N = zeros(n, k, p); de = zeros(1, p);
            % The gradient by the round is zero, so only the points change the error: sum w ((rho - r) u.Q'x' + b.V'x').
            toward = best.Q * ((best.Rho - best.R) .* best.U) + best.V * best.B;
            for i = 1:p
                rates(:, i) = -(h \ best.gradientRates(d.dx(:, :, i) / unit));
                N(:, :, i) = best.V * reshape(rates(n + 1:end - 1, i), n - k, k);
                de(i) = 2 * unit * sum(sum(d.w.' .* toward .* d.dx(:, :, i)));
            end
            e = best.residuals();
            % The rates are for the coordinates with the unit 1/unit, and the origin stays fixed.
            r = struct('Center', H.vector(d, origin + unit * best.C, unit * rates(1:n, :)), 'Attitude', H.blade(d, best.Q, N), ...
                'Radius', H.number(d, unit * best.R, unit * rates(end, :)), 'SquaredError', H.number(d, unit ^ 2 * sum(e .^ 2), de), ...
                'IsConverged', fit.IsConverged);
        end
    end

    methods (Static, Hidden)
        function undecided(), error('nuga:ValueError', 'The points do not decide the round.'); end

        function d = read(points, weights)
            %READ The points as the columns of a matrix, their rates as pages, the weights and the space.
            if isnumeric(points), points = num2cell(points, 1); end
            m = numel(points);
            if m == 0, error('nuga:ValueError', 'Expected at least one point.'); end
            lead = find(cellfun(@(x) isa(x, 'nuga.calculus.VectorTangent'), points), 1);
            plain = @(x) double(x(:));
            if isempty(lead)
                n = numel(points{1}); p = 0;
                space = nuga.EuclideanQuadraticSpace.euclidean(n);
            else
                space = points{lead}.Space; n = space.Dimensions; p = points{lead}.DirectionCount;
                if ~nuga.calculus.Tangent.isFlat(space), error('nuga:ValueError', 'The fits need points of a Euclidean space.'); end
            end
            d = struct('x', zeros(n, m), 'dx', zeros(n, m, p), 'w', ones(m, 1), 'space', space, 'hasRates', ~isempty(lead));
            for i = 1:m
                v = points{i};
                if isa(v, 'nuga.calculus.VectorTangent')
                    v = points{lead}.constant(v);
                    d.dx(:, i, :) = reshape(v.Rates, n, 1, p);
                    v = v.Value;
                end
                if numel(v) ~= n || ~all(isfinite(v(:))), error('nuga:ValueError', 'Expected finite points with the same number of components.'); end
                d.x(:, i) = plain(v);
            end
            if ~isempty(weights), d.w = double(weights(:)); end
            if numel(d.w) ~= m || ~all(d.w >= 0) || ~any(d.w > 0)
                error('nuga:ValueError', 'Expected one weight for each point, at least one of them positive.');
            end
        end

        function [c, dc] = weighted(d, share)
            %WEIGHTED The weighted sum of the points, and its rates.
            c = d.x * share;
            dc = zeros(numel(c), size(d.dx, 3));
            for k = 1:size(dc, 2), dc(:, k) = d.dx(:, :, k) * share; end
        end

        function v = vector(d, v, dv)
            if d.hasRates, v = nuga.calculus.VectorTangent(d.space, v, dv); end
        end

        function s = number(d, s, ds)
            if d.hasRates, s = nuga.calculus.ScalarJet.fromRates(s, ds); end
        end

        function a = blade(d, Q, N)
            a = d.space.subspace(Q, 1);
            if ~d.hasRates, return; end
            T = Q.' * a.BasisMatrix;
            a = nuga.calculus.SubspaceTangent(a, zeros(1, size(N, 3)), nuga.calculus.MatrixFunctions.pages(@(m) m * T, N));
        end

        function [Q, N, e, de] = mainDirections(A, dA, k)
            %MAINDIRECTIONS The k main left singular vectors, the sum of the other squared singular values, and the rates of both.
            %   The derivative needs only a separation of the kept part from the other part. Equal singular values inside one part
            %   cause no problem, because the subspace does not depend on the choice of their vectors.
            H = nuga.estimation.FittedObjects;
            n = size(A, 1); p = size(dA, 3);
            if k < 0 || k > n, error('nuga:ValueError', 'The dimension must be from 0 to %d.', n); end
            [U, s] = nuga.filtering.Support.fullSvd(A);
            s(end + 1:n, 1) = 0;
            if k > 0 && k < n && s(k) - s(k + 1) <= H.SEPARATION * s(1)
                error('nuga:ValueError', 'The kept part and the other part of the data are not separated, so the best subspace is not unique.');
            end
            Q = H.oriented(U(:, 1:k));
            other = U(:, k + 1:n);
            % The rates of A A' between the two parts, divided by the differences of its eigenvalues.
            Ak = Q.' * A; Ao = other.' * A;
            gaps = (s(1:k).' - s(k + 1:n)) .* (s(1:k).' + s(k + 1:n));
            N = zeros(n, k, p); de = zeros(1, p);
            for i = 1:p
                d = dA(:, :, i);
                if k > 0 && k < n, N(:, :, i) = other * ((other.' * d * Ak.' + Ao * d.' * Q) ./ gaps); end
                de(i) = 2 * sum(sum(Ao .* (other.' * d)));
            end
            e = sum(s(k + 1:n) .^ 2);
        end

        function Q = oriented(Q)
            %ORIENTED The basis with an orientation that depends only on its span: a large k x k minor of the matrix is positive.
            k = size(Q, 2);
            if k == 0, return; end
            rows = zeros(1, k); rest = Q;
            for j = 1:k     % the row that is farthest from the span of the rows so far
                sizes = sum(rest .^ 2, 2);
                rows(j) = find(sizes > (1 - 1e-8) * max(sizes), 1);
                e = rest(rows(j), :) / sqrt(sizes(rows(j)));
                rest = rest - (rest * e.') * e;
            end
            if det(Q(sort(rows), :)) < 0, Q(:, k) = -Q(:, k); end
        end
    end
end
