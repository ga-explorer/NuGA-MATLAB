classdef SpaceOperators
    %SPACEOPERATORS Derivatives of functions of vectors, bivectors, blades and similitudes of the quadratic spaces.
    %   The variable x is a nuga.calculus.SpaceVector, a bivector, a blade, a similitude, or a cell array of such objects for a
    %   function of several variables. The function f receives tangents (nuga.calculus.VectorTangent, BivectorTangent, SubspaceTangent
    %   or SimilitudeTangent), which have the methods of the objects. The derivatives are exact up to rounding, and the cost is
    %   polynomial in the dimension.
    %
    %     differential valueAndDifferential jacobian gradient divergence curl secondDifferential finiteDifference
    %     tangent rateCoordinates rateFromCoordinates rateDimension
    %
    %   Rates are vectors for a SpaceVector, bivectors or coefficient matrices for a bivector, nuga.calculus.QuadraticSubspaceRate
    %   for a blade, and nuga.calculus.QuadraticSimilitudeRate for a similitude.
    %
    %   Example
    %     s = nuga.EuclideanQuadraticSpace.euclidean(3);
    %     a = s.subspace([1 0; 0 1; 0 0.5]); v = [1; 2; 3];
    %     f = @(a) normSquared(a.projectVector(v));
    %     G = nuga.calculus.SpaceOperators.gradient(f, a);      % the direction of steepest ascent
    %     b = G.moveBy(0.1);
    %
    %   See also nuga.calculus.Operators, nuga.calculus.Geodesics, nuga.calculus.Sensitivity.

    methods (Static)
        function d = differential(f, x, rate)
            %DIFFERENTIAL The derivative of f at x along a rate.
            [~, d] = nuga.calculus.SpaceOperators.valueAndDifferential(f, x, rate);
        end

        function [y, d] = valueAndDifferential(f, x, rate)
            %VALUEANDDIFFERENTIAL f(x) and its derivative along a rate from one evaluation of f.
            r = nuga.calculus.SpaceOperators.evaluate(f, x, {rate});
            y = nuga.calculus.SpaceOperators.valueOf(r);
            d = nuga.calculus.SpaceOperators.derivativeOf(r, 1);
        end

        function J = jacobian(f, x)
            %JACOBIAN The matrix of the differential.
            %   Column j holds the rateCoordinates of the derivative along the rate whose coordinate j is 1 and whose others are 0.
            [r, p] = nuga.calculus.SpaceOperators.alongAll(f, x);
            columns = arrayfun(@(j) nuga.calculus.SpaceOperators.rateCoordinates(nuga.calculus.SpaceOperators.derivativeOf(r, j)), 1:p, ...
                'UniformOutput', false);
            J = [columns{:}];
        end

        function g = gradient(f, x, varargin)
            %GRADIENT The gradient of a function with real values.
            %   For a vector it is the vector derivative, and for a bivector the derivative by a bivector. Both use the reciprocal
            %   vectors of the metric, or those of the Euclidean metric with the option 'Pairing', 'euclidean'. For a blade or a
            %   similitude it is the rate G for which the derivative along every rate A is G.innerProduct(A). This inner product is
            %   Euclidean, so G is the direction of steepest ascent for each metric.
            pairing = nuga.calculus.SpaceOperators.option('Pairing', 'metric', varargin);
            [r, p] = nuga.calculus.SpaceOperators.alongAll(f, x);
            if isa(r, 'nuga.calculus.ScalarJet')
                c = r.Coefficients(2:end).';
            elseif isnumeric(r) && isscalar(r)
                c = zeros(p, 1);
            else
                error('nuga:ValueError', 'The gradient needs a function with real values.');
            end
            if iscell(x)
                parts = nuga.calculus.SpaceOperators.split(x, c);
                g = cellfun(@(v, q) nuga.calculus.SpaceOperators.gradientFrom(v, q, pairing), x, parts, 'UniformOutput', false);
            else
                g = nuga.calculus.SpaceOperators.gradientFrom(x, c, pairing);
            end
        end

        function s = divergence(f, x)
            %DIVERGENCE The divergence of a vector field at the SpaceVector x.
            r = nuga.calculus.SpaceOperators.alongAll(f, x);
            s = trace(r.Rates);
        end

        function b = curl(f, x, varargin)
            %CURL The curl of a vector field at the SpaceVector x, a bivector. The option is 'Pairing' as for gradient.
            G = nuga.calculus.SpaceOperators.reciprocalMetric(x.BaseSpace, nuga.calculus.SpaceOperators.option('Pairing', 'metric', varargin));
            r = nuga.calculus.SpaceOperators.alongAll(f, x);
            space = x.BaseSpace;
            b = space.bivector(nuga.calculus.MatrixFunctions.twiceSkew(G * r.Rates.'));
        end

        function [d, err] = secondDifferential(f, x, a, varargin)
            %SECONDDIFFERENTIAL secondDifferential(f, x, a) or (f, x, a, b), with an estimate of the absolute error.
            %   With one rate it is the second derivative along the curve through x with this rate, and with two rates the symmetric second
            %   derivative. The curve is a straight line for vectors and bivectors, a uniform turn with an exponential weight for
            %   blades, and exp(t (sigma + W M)) S for similitudes. f must return a number, a vector or a bivector. The first
            %   derivatives are exact, and the second one comes from differences of them. The option 'Step' is the largest distance
            %   along the curve.
            if mod(numel(varargin), 2) == 1
                b = varargin{1};
                if iscell(a)
                    up = cellfun(@plus, a, b, 'UniformOutput', false); down = cellfun(@minus, a, b, 'UniformOutput', false);
                else
                    up = a + b; down = a - b;
                end
                [p, ep] = nuga.calculus.SpaceOperators.secondDifferential(f, x, up, varargin{2:end});
                [m, em] = nuga.calculus.SpaceOperators.secondDifferential(f, x, down, varargin{2:end});
                d = (p - m) * 0.25;
                err = 0.25 * (ep + em);
                return;
            end
            start = nuga.calculus.SpaceOperators.differential(f, x, a);
            if isa(start, 'nuga.calculus.QuadraticSubspaceRate') || isa(start, 'nuga.calculus.QuadraticSimilitudeRate')
                error('nuga:ValueError', 'secondDifferential needs a function that returns a number, a vector or a bivector.');
            end
            h = nuga.calculus.SpaceOperators.option('Step', [], varargin);
            if isempty(h), h = nuga.calculus.SpaceOperators.stepFor(x, a); end
            if isinf(h), d = start * 0; err = 0; return; end
            [d, err] = nuga.calculus.SpaceOperators.extrapolate(@slope, h);
            if ~isnumeric(start)
                space = start.BaseSpace;
                d = space.bivector(nuga.calculus.MatrixFunctions.skewPart(d));
            end
            function v = slope(t)
                [y, velocity] = nuga.calculus.SpaceOperators.along(x, a, t);
                v = nuga.calculus.Tangent.matrixOf(nuga.calculus.SpaceOperators.differential(f, y, velocity));
            end
        end

        function [d, err] = finiteDifference(f, x, rate, varargin)
            %FINITEDIFFERENCE The derivative of an ordinary function by finite differences, with an estimate of the absolute error.
            %   Use it for a function that cannot work on tangents. f receives and returns the objects of the library, vectors or
            %   numbers; for a SpaceVector it receives the vector. The result is less accurate than differential, about 9 to 11
            %   digits for a smooth function, and it is wrong without a warning if f is not smooth between the points. The option
            %   'Step' is the largest distance along the curve.
            start = call(x);
            h = nuga.calculus.SpaceOperators.option('Step', [], varargin);
            if isempty(h), h = nuga.calculus.SpaceOperators.stepFor(x, rate); end
            if isinf(h), h = 1; end
            [d, err] = nuga.calculus.SpaceOperators.extrapolate( ...
                @(t) nuga.calculus.SpaceOperators.chart(start, call(nuga.calculus.SpaceOperators.along(x, rate, t))), h);
            d = nuga.calculus.SpaceOperators.fromChart(start, d);
            function y = call(z)
                if ~iscell(z), z = {z}; end
                z = cellfun(@nuga.calculus.SpaceOperators.plain, z, 'UniformOutput', false);
                y = f(z{:});
            end
        end

        % ---------------------------------------------------------------- rates and coordinates

        function t = tangent(x, rates)
            %TANGENT The tangent of an object with a cell array of its rates, one for each direction.
            if ~iscell(rates), rates = {rates}; end
            if isa(x, 'nuga.calculus.SpaceVector')
                rates = cellfun(@(r) reshape(r, [], 1), rates, 'UniformOutput', false);
                t = nuga.calculus.VectorTangent(x.BaseSpace, x.Value, [rates{:}]);
            elseif isa(x, 'nuga.GrassmannSubspace')
                cellfun(@(r) nuga.calculus.QuadraticSubspaceRate.same(r, rates{1}), rates);
                N = cellfun(@(r) r.BasisRate, rates, 'UniformOutput', false);
                t = nuga.calculus.SubspaceTangent(x, cellfun(@(r) r.RelativeWeightRate, rates), cat(3, N{:}));
            elseif isa(x, 'nuga.GrassmannSimilitude')
                W = cellfun(@(r) r.BivectorRate, rates, 'UniformOutput', false);
                t = nuga.calculus.SimilitudeTangent(x, cellfun(@(r) r.RelativeScaleRate, rates), cat(3, W{:}));
            else
                t = nuga.calculus.BivectorTangent(x, rates);
            end
        end

        function c = rateCoordinates(rate)
            %RATECOORDINATES The independent numbers of a rate.
            %   They are the components of a vector, the coefficients of e_i ^ e_j with i < j of a bivector, rho and the matrix N in an
            %   orthonormal basis of the orthogonal complement for a blade, or sigma and W(i, j) with i < j for a similitude.
            if iscell(rate)
                parts = cellfun(@nuga.calculus.SpaceOperators.rateCoordinates, rate(:), 'UniformOutput', false);
                c = vertcat(parts{:});
            elseif isnumeric(rate)
                c = double(rate(:));
            elseif isa(rate, 'nuga.calculus.QuadraticSubspaceRate') || isa(rate, 'nuga.calculus.QuadraticSimilitudeRate')
                c = rate.coordinates();
            else
                c = nuga.calculus.MatrixFunctions.skewCoordinates(rate.CoefficientsMatrix);
            end
        end

        function m = rateDimension(x)
            %RATEDIMENSION The number of independent coordinates of the rates of an object.
            if iscell(x), m = sum(cellfun(@nuga.calculus.SpaceOperators.rateDimension, x)); return; end
            n = x.BaseSpace.Dimensions;
            if isa(x, 'nuga.calculus.SpaceVector')
                m = n;
            elseif isa(x, 'nuga.GrassmannSubspace')
                m = x.Grade * (n - x.Grade) + 1;
            else
                m = n * (n - 1) / 2 + isa(x, 'nuga.GrassmannSimilitude');
            end
        end

        function r = rateFromCoordinates(x, c)
            %RATEFROMCOORDINATES The rate of the object x with the given rateCoordinates.
            if iscell(x)
                r = cellfun(@nuga.calculus.SpaceOperators.rateFromCoordinates, x, nuga.calculus.SpaceOperators.split(x, c), 'UniformOutput', false);
                return;
            end
            m = nuga.calculus.SpaceOperators.rateDimension(x);
            if numel(c) ~= m, error('nuga:ValueError', 'Expected %d coordinates, got %d.', m, numel(c)); end
            c = c(:); n = x.BaseSpace.Dimensions;
            if isa(x, 'nuga.calculus.SpaceVector')
                r = c;
            elseif isa(x, 'nuga.GrassmannSubspace')
                V = nuga.calculus.MatrixFunctions.complementBasis(x.BasisMatrix);
                r = nuga.calculus.QuadraticSubspaceRate(x, c(1), V * reshape(c(2:end), size(V, 2), x.Grade));
            elseif isa(x, 'nuga.GrassmannSimilitude')
                r = nuga.calculus.QuadraticSimilitudeRate(x, c(1), nuga.calculus.MatrixFunctions.skewFromCoordinates(c(2:end), n));
            else
                space = x.BaseSpace;
                r = space.bivector(nuga.calculus.MatrixFunctions.skewFromCoordinates(c, n));
            end
        end
    end

    methods (Static, Hidden)
        function v = option(name, default, list)
            %OPTION The value of a name-value pair.
            v = default;
            for i = 1:2:numel(list)
                if ~strcmpi(list{i}, name), error('nuga:ValueError', 'Unknown option ''%s''.', list{i}); end
                v = list{i + 1};
            end
        end

        function y = evaluate(f, x, rates)
            %EVALUATE f of the tangents of x with these rates.
            if iscell(x)
                args = cell(1, numel(x));
                for i = 1:numel(x)
                    args{i} = nuga.calculus.SpaceOperators.tangent(x{i}, cellfun(@(r) r{i}, rates, 'UniformOutput', false));
                end
                y = f(args{:});
            else
                y = f(nuga.calculus.SpaceOperators.tangent(x, rates));
            end
        end

        function [r, p] = alongAll(f, x)
            %ALONGALL f with the rates of all coordinates.
            p = nuga.calculus.SpaceOperators.rateDimension(x);
            if p == 0, error('nuga:ValueError', 'The variable has no directions.'); end
            I = eye(p);
            r = nuga.calculus.SpaceOperators.evaluate(f, x, ...
                arrayfun(@(j) nuga.calculus.SpaceOperators.rateFromCoordinates(x, I(:, j)), 1:p, 'UniformOutput', false));
        end

        function parts = split(x, c)
            %SPLIT The coordinates of each variable of a cell array.
            sizes = cellfun(@nuga.calculus.SpaceOperators.rateDimension, x);
            parts = reshape(mat2cell(c(:), sizes(:), 1), size(x));
        end

        function v = valueOf(r)
            %VALUEOF The value of a result.
            if isa(r, 'nuga.calculus.Tangent') || isa(r, 'nuga.calculus.ScalarJet'), v = r.Value; else, v = r; end
        end

        function d = derivativeOf(r, k)
            %DERIVATIVEOF The derivative of a result, zero for a constant.
            if isa(r, 'nuga.calculus.Tangent') || isa(r, 'nuga.calculus.ScalarJet')
                d = r.derivative(k);
            elseif isnumeric(r)
                d = zeros(size(r));
            elseif isa(r, 'nuga.GrassmannSubspace')
                d = nuga.calculus.QuadraticSubspaceRate(r);
            elseif isa(r, 'nuga.GrassmannSimilitude')
                d = nuga.calculus.QuadraticSimilitudeRate(r);
            else
                d = r * 0;
            end
        end

        function G = reciprocalMetric(space, pairing)
            %RECIPROCALMETRIC The matrix of the products of the reciprocal vectors.
            if strcmp(pairing, 'euclidean'), G = eye(space.Dimensions); return; end
            if ~strcmp(pairing, 'metric'), error('nuga:ValueError', 'Pairing must be ''metric'' or ''euclidean''.'); end
            if ~isa(space, 'nuga.GrassmannSpace') && space.IsDegenerate
                error('nuga:ValueError', 'A degenerate metric has no reciprocal vectors. Use differential or jacobian, or the option ''Pairing'', ''euclidean''.');
            end
            G = space.getMetricMatrixInverse();
        end

        function g = gradientFrom(x, c, pairing)
            %GRADIENTFROM The gradient for the derivatives c along the coordinates.
            if isa(x, 'nuga.GrassmannSubspace') || isa(x, 'nuga.GrassmannSimilitude')
                g = nuga.calculus.SpaceOperators.rateFromCoordinates(x, c);
                return;
            end
            space = x.BaseSpace;
            G = nuga.calculus.SpaceOperators.reciprocalMetric(space, pairing);
            if isa(x, 'nuga.calculus.SpaceVector')
                g = G * c;
            else   % the reciprocal blade of e_i ^ e_j is e^j ^ e^i
                C = nuga.calculus.MatrixFunctions.skewFromCoordinates(c, space.Dimensions);
                g = space.bivector(nuga.calculus.MatrixFunctions.skewPart(-G * C * G.'));
            end
        end

        % ------------------------------------------------------------- differences along curves

        function [best, bestError] = extrapolate(g, h)
            %EXTRAPOLATE The derivative of g at zero by central differences and Ridders' extrapolation.
            ratio = 1.6;
            gap = @(a, b) max([0; abs(a(:) - b(:))]);
            best = []; bestError = Inf; previous = {};
            for i = 0:7
                row = {(g(h) - g(-h)) / (2 * h)};
                factor = ratio ^ 2;
                for j = 1:i
                    row{j + 1} = (row{j} * factor - previous{j}) / (factor - 1); %#ok<AGROW>
                    err = max(gap(row{j + 1}, row{j}), gap(row{j + 1}, previous{j}));
                    factor = factor * ratio ^ 2;
                    if err <= bestError, best = row{j + 1}; bestError = err; end
                end
                if i > 0 && gap(row{end}, previous{end}) >= 2 * bestError, break; end
                previous = row;
                h = h / ratio;
            end
        end

        function [y, velocity] = along(x, rate, t)
            %ALONG The point after the time t on the standard curve, and the rate of the curve there.
            if iscell(x)
                [y, velocity] = cellfun(@(v, r) nuga.calculus.SpaceOperators.along(v, r, t), x, rate, 'UniformOutput', false);
                return;
            end
            velocity = rate;
            if isa(x, 'nuga.calculus.SpaceVector')
                y = nuga.calculus.SpaceVector(x.BaseSpace, x.Value + t * rate(:));
            elseif isa(x, 'nuga.GrassmannSubspace')
                y = rate.moveBy(t);
                velocity = nuga.calculus.QuadraticSubspaceRate(y, rate.RelativeWeightRate);
                if ~isempty(rate.BasisRate)
                    [B, D] = rate.turnedBasis(t);
                    velocity = nuga.calculus.QuadraticSubspaceRate(y, rate.RelativeWeightRate, D * (B.' * y.BasisMatrix));   % both bases have the same span
                end
            elseif isa(x, 'nuga.GrassmannSimilitude')
                y = rate.moveBy(t);
                velocity = nuga.calculus.QuadraticSimilitudeRate(y, rate.RelativeScaleRate, rate.BivectorRate);
            else
                space = x.BaseSpace;
                y = space.bivector(x.CoefficientsMatrix + t * nuga.calculus.Tangent.matrixOf(rate));
            end
        end

        function h = stepFor(x, rate)
            %STEPFOR A step that changes the variable by a moderate part of its size.
            if iscell(x), h = min(cellfun(@nuga.calculus.SpaceOperators.stepFor, x, rate)); return; end
            if isa(x, 'nuga.calculus.SpaceVector')
                len = max(abs(x.Value)); if len == 0, len = 1; end
                speed = max(abs(rate(:)));
            elseif isa(x, 'nuga.GrassmannSubspace') || isa(x, 'nuga.GrassmannSimilitude')
                len = 1; speed = norm(rate);
            else
                len = max(1, max(abs(x.CoefficientsMatrix(:))));
                R = nuga.calculus.Tangent.matrixOf(rate); speed = max(abs(R(:)));
            end
            h = Inf;
            if speed > 0, h = 0.1 * len / speed; end
        end

        function y = plain(x)
            %PLAIN The vector of a SpaceVector, and any other object unchanged.
            if isa(x, 'nuga.calculus.SpaceVector'), y = x.Value; else, y = x; end
        end

        function c = chart(a, y)
            %CHART Coordinates of an object y near a whose derivative at a gives the rate.
            y = nuga.calculus.SpaceOperators.plain(y);
            if isnumeric(y)
                c = y;
            elseif isa(y, 'nuga.GrassmannSubspace')
                Q0 = a.BasisMatrix; Q = y.BasisMatrix;
                if ~isequal(size(Q), size(Q0)) || a.Weight == 0
                    error('nuga:ValueError', 'The grade of the result changes near the point, so it has no derivative.');
                end
                K = Q0.' * Q;
                c = [y.Weight * det(K) / a.Weight - 1; reshape(Q / K - Q0, [], 1)];
            elseif isa(y, 'nuga.GrassmannSimilitude')
                inverse = a.getInverse();
                R = y.getIsometryMatrix() * inverse.getIsometryMatrix();
                c = [y.ScalingFactor / a.ScalingFactor - 1; reshape(R - eye(size(R)), [], 1)];
            else
                c = y.CoefficientsMatrix;
            end
        end

        function r = fromChart(a, d)
            %FROMCHART The rate for the derivative d of the chart.
            a = nuga.calculus.SpaceOperators.plain(a);
            if isnumeric(a)
                r = d;
            elseif isa(a, 'nuga.GrassmannSubspace')
                r = nuga.calculus.QuadraticSubspaceRate(a, d(1), reshape(d(2:end), size(a.BasisMatrix)));
            elseif isa(a, 'nuga.GrassmannSimilitude')
                % Solve W M = H for a skew-symmetric W. In the eigenvectors of M each entry has two equations.
                n = a.SpaceDimensions;
                [V, D] = eig(a.BaseSpace.getMetricMatrix());
                w = diag(D);
                H = (V.' * reshape(d(2:end), n, n) * V) .* w.';
                size_ = w .^ 2 + w.' .^ 2;
                W = (H - H.') ./ max(size_, realmin);
                W(size_ == 0) = 0;
                r = nuga.calculus.QuadraticSimilitudeRate(a, d(1), V * W * V.');
            else
                space = a.BaseSpace;
                r = space.bivector(nuga.calculus.MatrixFunctions.skewPart(d));
            end
        end
    end
end
