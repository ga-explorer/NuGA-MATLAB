classdef ManifoldPoint
    %MANIFOLDPOINT The tangent space and the curvature of a surface at one point.
    %   Create it with nuga.calculus.VectorManifold.
    %
    %   Arguments that are vectors are projected onto the tangent space first. A field is a function of the position vector
    %   x. On a surface with a parametrisation it can also be a function of the coordinates, with the option
    %   'OfCoordinates', true. The option 'Covariant', true projects a derivative onto the tangent space.
    %
    %   Derivatives   directionalDerivative vectorDerivative gradient divergence curl laplacian
    %   Curvature     secondFundamentalForm shapeBivector shapeOperator principalCurvatures meanCurvature
    %                 curvatureBivector sectionalCurvature ricciCurvature scalarCurvature
    %
    %   See also nuga.calculus.VectorManifold.

    properties (SetAccess = private)
        Position            % the position vector
        TangentBlade        % unit blade of the tangent space, with the orientation of the coordinates. For equations the
                            % gradients and the tangent blade together give the orientation of the space.
        GramMatrix          % metric of the surface in the basis TangentVectors
    end

    properties (Dependent)
        Dimension           % dimension of the surface
        Algebra             % the nuga.algebra.GeometricAlgebra
        TangentVectors      % basis of the tangent space (columns): the derivatives by the coordinates, or for equations an
                            % orthonormal basis in the Euclidean metric
        ReciprocalVectors   % reciprocal vectors of TangentVectors
        Normal              % unit normal N of a hypersurface; N ^ TangentBlade has the orientation of the space
        MeanCurvatureVector % mean of the second fundamental form, a normal vector; zero on a minimal surface
    end

    properties (SetAccess = private, Hidden)
        U                   % coordinates, or empty
        T                   % n x m tangent vectors
        Metric
        Inverse             % inverse of GramMatrix
        Reciprocal          % n x m reciprocal vectors
        Christoffel         % m x m x m, index k first
        Second              % n x m x m second fundamental form
        Curves              % n x m x m accelerations
        Volume
        BladeInverse
    end

    methods
        function obj = ManifoldPoint(x, T, curves, u)
            %MANIFOLDPOINT Used by nuga.calculus.VectorManifold.
            if nargin == 0, return; end
            singular = @nuga.calculus.VectorManifold.isSingular;
            [n, m] = size(T);
            M = x.Algebra.metricMatrix(n);
            G = T.' * M * T;
            scale = sqrt(sum(T .^ 2, 1));
            if any(scale == 0) || singular(T ./ scale)
                error('nuga:ValueError', 'The tangent vectors are dependent at this point, so the surface has no tangent space there.');
            end
            if singular(G ./ (scale.' * scale))
                error('nuga:ValueError', 'The tangent space contains a null vector that is orthogonal to it.');
            end
            obj.Position = x;
            obj.U = u;
            obj.T = T;
            obj.Metric = M;
            obj.GramMatrix = 0.5 * (G + G.');
            W = inv(obj.GramMatrix);
            obj.Inverse = 0.5 * (W + W.');
            obj.Reciprocal = T * obj.Inverse;
            % The tangent parts of the accelerations are the Christoffel symbols, the normal parts the second fundamental form.
            flat = reshape(curves, n, m * m);
            C = (M * obj.Reciprocal).' * flat;
            obj.Christoffel = reshape(C, m, m, m);
            obj.Second = reshape(flat - T * C, n, m, m);
            obj.Curves = curves;
            obj.Volume = sqrt(abs(det(obj.GramMatrix)));
            obj.TangentBlade = nuga.calculus.ManifoldPoint.bladeOf(x.Algebra, T) / obj.Volume;
            obj.BladeInverse = obj.TangentBlade.reverse() / obj.TangentBlade.normSquared();
        end

        function m = get.Dimension(obj), m = size(obj.T, 2); end
        function ga = get.Algebra(obj), ga = obj.Position.Algebra; end
        function x = get.TangentVectors(obj), x = obj.Algebra.vectors(obj.T); end
        function x = get.ReciprocalVectors(obj), x = obj.Algebra.vectors(obj.Reciprocal); end
        function x = get.Normal(obj), x = obj.Algebra.vector(obj.normalCoordinates([])); end
        function x = get.MeanCurvatureVector(obj), x = obj.Algebra.vector(obj.trace() / obj.Dimension); end

        function y = project(obj, x)
            %PROJECT The projection of a multivector onto the tangent space.
            if isnumeric(x), x = obj.Algebra.scalar(x); end
            y = gp(lcp(x, obj.TangentBlade), obj.BladeInverse);
        end

        % ------------------------------------------------------------- derivatives of fields

        function d = directionalDerivative(obj, field, a, varargin)
            %DIRECTIONALDERIVATIVE The derivative of a field along a tangent vector a.
            o = nuga.calculus.ManifoldPoint.options(varargin);
            rates = obj.rates(field, o.OfCoordinates);
            d = nuga.calculus.Operators.total(rates * obj.components(a).');
            if o.Covariant, d = obj.project(d); end
        end

        function d = vectorDerivative(obj, field, varargin)
            %VECTORDERIVATIVE The sum of x^i d_i F for the tangent vectors x_i and their reciprocal vectors x^i.
            %   The option 'Part' is 'full' (default), 'inner' or 'outer'. With 'Covariant', true the result is the derivative
            %   of a field in the surface.
            o = nuga.calculus.ManifoldPoint.options(varargin);
            product = nuga.calculus.Operators.partProduct(o.Part);
            d = nuga.calculus.Operators.total(product(obj.ReciprocalVectors, obj.rates(field, o.OfCoordinates)));
            if o.Covariant, d = obj.project(d); end
        end

        function d = gradient(obj, field, varargin)
            %GRADIENT The gradient of a function with real values, a tangent vector.
            d = obj.vectorDerivative(field, varargin{:});
        end

        function d = divergence(obj, field, varargin)
            %DIVERGENCE The covariant divergence of a field in the surface.
            d = obj.vectorDerivative(field, varargin{:}, 'Part', 'inner', 'Covariant', true);
        end

        function d = curl(obj, field, varargin)
            %CURL The covariant curl of a field in the surface.
            d = obj.vectorDerivative(field, varargin{:}, 'Part', 'outer', 'Covariant', true);
        end

        function d = laplacian(obj, field, varargin)
            %LAPLACIAN The Laplacian of the covariant derivative.
            %   For a function with real values this is the Laplace-Beltrami operator. The multivectors of the field must belong
            %   to the surface.
            o = nuga.calculus.ManifoldPoint.options(varargin);
            m = obj.Dimension;
            t = nuga.calculus.Truncation.multilinear(2);
            slope = @nuga.calculus.Operators.derivativeOf;
            first = cell(1, m);
            d = 0;
            for i = 1:m
                for j = i:m
                    r = obj.evaluate(field, t, [2, i; 3, j], obj.Curves(:, i, j), o.OfCoordinates);
                    d = d + slope(r, 3) * (obj.Inverse(i, j) * (2 - (i == j)));
                    if i == j, first{i} = slope(r, 1); end
                end
            end
            contracted = reshape(obj.Christoffel, m, []) * obj.Inverse(:);
            for k = 1:m
                d = d - first{k} * contracted(k);
            end
            if isnumeric(d), return; end
            % The projection turns with the tangent space: P d_i (P d_j F) = P d_i d_j F + P (d_i P) d_j F.
            square = obj.TangentBlade.normSquared();
            unit = eye(m);
            for i = 1:m
                up = obj.Algebra.zero();
                for j = 1:m, up = up + first{j} * obj.Inverse(i, j); end
                rate = obj.bladeRate(unit(:, i));
                d = d + gp(lcp(up, rate), obj.BladeInverse) + gp(lcp(up, obj.TangentBlade), rate.reverse() / square);
            end
            d = obj.project(d);
        end

        % --------------------------------------------------------------------- curvature

        function x = secondFundamentalForm(obj, a, b)
            %SECONDFUNDAMENTALFORM The normal part of the derivative along a of a tangent field with the value b. Symmetric.
            x = obj.Algebra.vector(obj.turned(obj.components(a)) * obj.components(b));
        end

        function S = shapeBivector(obj, a)
            %SHAPEBIVECTOR I^-1 a.dI for the unit tangent blade I: the angular velocity of the tangent space along a.
            %   The second fundamental form of a and b is b.S(a).
            S = grade(gp(obj.BladeInverse, obj.bladeRate(obj.components(a))), 2);
        end

        function x = shapeOperator(obj, a, normal)
            %SHAPEOPERATOR The tangent part of -a.dN for a field N of normal vectors, by default the unit normal.
            %   Its inner product with a tangent vector b is N.secondFundamentalForm(a, b).
            if nargin < 3, normal = []; end
            x = obj.Algebra.vector(obj.Reciprocal * (obj.normalForm(normal) * obj.components(a)));
        end

        function [values, directions] = principalCurvatures(obj, normal)
            %PRINCIPALCURVATURES The eigenvalues of the shape operator, largest first, and the unit vectors of its directions.
            %   The metric of the surface must be positive definite.
            if nargin < 2, normal = []; end
            form = obj.normalForm(normal);
            if min(eig(obj.GramMatrix)) <= 0
                error('nuga:ValueError', 'The principal curvatures need a surface with a positive definite metric.');
            end
            L = chol(obj.Inverse, 'lower');
            form = L.' * form * L;
            [V, w] = eig(0.5 * (form + form.'), 'vector');
            values = flipud(w);
            directions = obj.Algebra.vectors(obj.T * (L * fliplr(V)));
        end

        function h = meanCurvature(obj, normal)
            %MEANCURVATURE The mean of the principal curvatures.
            if nargin < 2, normal = []; end
            h = obj.trace().' * obj.Metric * obj.normalCoordinates(normal) / obj.Dimension;
        end

        function B = curvatureBivector(obj, a, b)
            %CURVATUREBIVECTOR The Riemann curvature as a linear map of the bivector a^b.
            %   (D_a D_b - D_b D_a) c is the inner product of the result with c, for constant coordinates. On a sphere with
            %   the radius r it is a^b / r^2.
            W = obj.turned(obj.components(a)).' * obj.Metric * obj.turned(obj.components(b));
            W = obj.Reciprocal * (W - W.') * obj.Reciprocal.';
            B = obj.Algebra.bivector(0.5 * (W - W.'));
        end

        function k = sectionalCurvature(obj, a, b)
            %SECTIONALCURVATURE The curvature of the surface in the plane of two tangent vectors.
            %   For a surface of dimension 2 it is the Gaussian curvature.
            x = obj.components(a);
            y = obj.components(b);
            G = obj.GramMatrix;
            area = (x.' * G * x) * (y.' * G * y) - (x.' * G * y) ^ 2;
            if abs(area) <= 1e-12 * (x.' * x) * (y.' * y) * max(abs(G(:))) ^ 2
                error('nuga:ValueError', 'The sectional curvature needs two vectors that span a plane that is not degenerate.');
            end
            xy = obj.turned(x) * y;
            k = ((obj.turned(x) * x).' * obj.Metric * (obj.turned(y) * y) - xy.' * obj.Metric * xy) / area;
        end

        function r = ricciCurvature(obj, a, b)
            %RICCICURVATURE The Ricci curvature Ric(a, b); the default for b is a.
            if nargin < 3, b = a; end
            r = obj.components(a).' * obj.ricci() * obj.components(b);
        end

        function s = scalarCurvature(obj)
            %SCALARCURVATURE The trace of the Ricci curvature. For a surface of dimension 2 it is twice the Gaussian curvature.
            s = sum(sum(obj.ricci() .* obj.Inverse));
        end
    end

    methods (Hidden)
        function v = normalCoordinates(obj, normal)
            %NORMALCOORDINATES The given normal vector, or the unit normal of a hypersurface.
            if ~isempty(normal)
                v = normal.toVector(size(obj.T, 1));
                return;
            end
            [n, m] = size(obj.T);
            if m ~= n - 1
                error('nuga:ValueError', 'Only a hypersurface has one normal.');
            end
            [Q, ~] = qr(obj.T);
            v = obj.Metric \ Q(:, end);         % the Euclidean complement of the tangent vectors is M N
            v = v / sqrt(abs(v.' * obj.Metric * v));
            if det([v, obj.T]) < 0, v = -v; end
        end

        function c = components(obj, a)
            %COMPONENTS The components of the tangent part of a vector in the basis of the tangent vectors.
            if isa(a, 'nuga.algebra.Multivector'), a = a.toVector(size(obj.T, 1)); end
            c = obj.Reciprocal.' * (obj.Metric * a(:));
        end

        function r = evaluate(obj, field, t, first, mixed, ofCoordinates)
            %EVALUATE The field on a curve or surface in the manifold. The rows of first are a coefficient and a tangent vector.
            if ofCoordinates
                if isempty(obj.U)
                    error('nuga:ValueError', 'A surface given by equations has no coordinates.');
                end
                jets = cell(1, numel(obj.U));
                for k = 1:numel(obj.U)
                    c = zeros(1, t.Size);
                    c(1) = obj.U(k);
                    c(first(:, 1)) = first(:, 2) == k;
                    jets{k} = nuga.calculus.ScalarJet(t, c);
                end
                r = field(jets{:});
                return;
            end
            c = zeros(size(obj.T, 1), t.Size);
            c(:, 1) = obj.Position.toVector(size(obj.T, 1));
            c(:, first(:, 1)) = obj.T(:, first(:, 2));
            if ~isempty(mixed), c(:, 4) = mixed; end
            r = field(nuga.calculus.MultivectorJet(t, obj.Algebra.vectors(c)));
        end

        function d = rates(obj, field, ofCoordinates)
            %RATES The derivatives of a field along the tangent vectors, one column for each.
            m = obj.Dimension;
            i = (1:m).';
            r = obj.evaluate(field, nuga.calculus.Truncation.directions(m), [i + 1, i], [], ofCoordinates);
            if isa(r, 'nuga.calculus.MultivectorJet')
                d = r.derivative(1:m);
            elseif isa(r, 'nuga.calculus.ScalarJet')
                d = nuga.algebra.Multivector(obj.Algebra, 0, r.Coefficients(2:end));
            else
                d = nuga.algebra.Multivector(obj.Algebra, 0, zeros(1, m));
            end
        end

        function W = turned(obj, a)
            %TURNED The second fundamental form with the first argument a, as a matrix of the second argument.
            [n, m] = size(obj.T);
            W = reshape(reshape(permute(obj.Second, [1, 3, 2]), n * m, m) * a, n, m);
        end

        function F = normalForm(obj, normal)
            %NORMALFORM The inner products of the second fundamental form with a normal vector.
            m = obj.Dimension;
            v = obj.normalCoordinates(normal);
            F = reshape((obj.Metric * v).' * reshape(obj.Second, [], m * m), m, m);
        end

        function d = bladeRate(obj, a)
            %BLADERATE The derivative of the unit tangent blade along the tangent vector with components a.
            W = obj.turned(a);
            d = obj.Algebra.zero();
            for j = 1:obj.Dimension
                columns = obj.T;
                columns(:, j) = W(:, j);
                d = d + nuga.calculus.ManifoldPoint.bladeOf(obj.Algebra, columns);
            end
            d = d / obj.Volume;
        end

        function v = trace(obj)
            %TRACE The trace of the second fundamental form.
            v = reshape(obj.Second, size(obj.T, 1), []) * obj.Inverse(:);
        end

        function R = ricci(obj)
            %RICCI The matrix of the Ricci curvature.
            m = obj.Dimension;
            R = reshape((obj.Metric * obj.trace()).' * reshape(obj.Second, [], m * m), m, m);
            for k = 1:m
                raised = reshape(reshape(obj.Second, [], m) * obj.Inverse(:, k), [], m);
                R = R - obj.Second(:, :, k).' * obj.Metric * raised;
            end
        end
    end

    methods (Static, Hidden)
        function o = options(list)
            %OPTIONS The name-value pairs as a struct.
            o = struct('Part', 'full', 'Covariant', false, 'OfCoordinates', false);
            for k = 1:2:numel(list)
                if ~isfield(o, list{k})
                    error('nuga:ValueError', 'Unknown option %s.', list{k});
                end
                o.(list{k}) = list{k + 1};
            end
        end

        function X = bladeOf(algebra, columns)
            %BLADEOF The outer product of the columns.
            v = algebra.vectors(columns);
            X = v.column(1);
            for k = 2:size(columns, 2), X = op(X, v.column(k)); end
        end
    end
end
