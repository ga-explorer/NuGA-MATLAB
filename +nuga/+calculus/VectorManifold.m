classdef VectorManifold
    %VECTORMANIFOLD A curved surface of any dimension in the vectors of a geometric algebra.
    %   The definitions are those of Hestenes and Sobczyk, "Clifford Algebra to Geometric Calculus", chapters 4 and 5. A
    %   surface is given by a parametrisation or by equations. at(...) is the geometry at one of its points, a
    %   nuga.calculus.ManifoldPoint with the tangent space, the derivatives of fields and the curvature.
    %
    %   The functions work on numbers and multivectors that carry derivatives, so the results are exact up to rounding.
    %   The metric can be indefinite, but the tangent space must not contain a null vector that is orthogonal to it. The
    %   cost grows as 2^n, because fields are multivectors.
    %
    %   Example
    %     ga = nuga.algebra.GeometricAlgebra.euclidean(3);
    %     e = @(i) ga.basisVector(i);
    %     torus = nuga.calculus.VectorManifold.fromParametrization( ...
    %         @(u, v) (2 + 0.5 * cos(v)) * (cos(u) * e(1) + sin(u) * e(2)) + 0.5 * sin(v) * e(3), 2);
    %     p = torus.at(0.3, 1.0);
    %     t = p.TangentVectors;
    %     p.sectionalCurvature(t.column(1), t.column(2))
    %
    %     sphere = nuga.calculus.VectorManifold.fromEquations(@(x) sp(x, x) - 1);
    %     p = sphere.at(e(3));
    %     p.laplacian(@(x) x.coefficient(1))
    %
    %   See also nuga.calculus.ManifoldPoint, nuga.calculus.Operators.

    properties (SetAccess = private, Hidden)
        Locate      % function that computes the ManifoldPoint
    end

    methods
        function p = at(obj, varargin)
            %AT The geometry at one point: at(u1, ..., um) for a parametrisation, or at(x) with a vector x for equations.
            %   For equations f(x) = c the surface goes through the given point, so c is the value of f there.
            p = obj.Locate(varargin);
        end
    end

    methods (Static)
        function m = fromParametrization(f, dimension, n)
            %FROMPARAMETRIZATION The surface of the vectors f(u1, ..., um).
            %   n is the dimension of the space, needed only if the algebra has none.
            if nargin < 3, n = []; end
            if dimension < 1
                error('nuga:ValueError', 'The surface needs at least one dimension.');
            end
            m = nuga.calculus.VectorManifold();
            m.Locate = @(u) nuga.calculus.VectorManifold.parametricPoint(f, dimension, n, [u{:}]);
        end

        function m = fromEquations(f, n)
            %FROMEQUATIONS The surface on which f(x) is constant.
            %   f returns a number or a cell array of numbers. Each number lowers the dimension of the surface by one, and the
            %   gradients must be independent.
            if nargin < 2, n = []; end
            m = nuga.calculus.VectorManifold();
            m.Locate = @(x) nuga.calculus.VectorManifold.implicitPoint(f, n, x{1});
        end
    end

    methods (Static, Hidden)
        function p = parametricPoint(f, m, n, u)
            %PARAMETRICPOINT The point with the coordinates u.
            if numel(u) ~= m
                error('nuga:ValueError', 'Expected %d coordinates.', m);
            end
            t = nuga.calculus.Truncation.multilinear(2);
            for i = 1:m
                for j = i:m
                    jets = arrayfun(@(k) nuga.calculus.ScalarJet(t, [u(k), k == i, k == j, 0]), 1:m, 'UniformOutput', false);
                    r = f(jets{:});
                    if i == 1 && j == 1
                        x = r.Value;
                        d = nuga.calculus.VectorManifold.spaceDimension(x, n);
                        T = zeros(d, m);
                        curves = zeros(d, m, m);
                    end
                    if i == j, T(:, i) = r.derivative(1).toVector(d); end
                    curves(:, i, j) = r.derivative(3).toVector(d);
                    curves(:, j, i) = curves(:, i, j);
                end
            end
            p = nuga.calculus.ManifoldPoint(x, T, curves, u);
        end

        function p = implicitPoint(f, n, x)
            %IMPLICITPOINT The point x of a surface given by equations.
            singular = @nuga.calculus.VectorManifold.isSingular;
            d = nuga.calculus.VectorManifold.spaceDimension(x, n);
            ga = x.Algebra;
            metric = ga.metricMatrix(d);
            values = nuga.calculus.VectorManifold.asList(f(nuga.calculus.MultivectorJet.fromDirections(x, ga.vectors(eye(d)))));
            c = numel(values);
            slopes = zeros(c, d);
            for i = 1:c
                if isa(values{i}, 'nuga.calculus.ScalarJet'), slopes(i, :) = values{i}.Coefficients(2:end); end
            end
            if c >= d
                error('nuga:ValueError', 'There are too many equations for a surface.');
            end
            scale = sqrt(sum(slopes .^ 2, 2));
            if any(scale == 0) || singular(slopes ./ scale)
                error('nuga:ValueError', 'The gradients of the equations are zero or dependent, so the surface has no tangent space.');
            end
            if singular(metric)
                error('nuga:ValueError', 'The curvature of a surface needs a metric that is not degenerate.');
            end
            normals = metric \ slopes.';
            [Q, ~] = qr(slopes.');
            T = Q(:, c + 1:end);
            if det([normals, T]) < 0, T(:, end) = -T(:, end); end
            G = slopes * normals;
            if singular(G ./ (scale * scale.'))
                error('nuga:ValueError', 'The tangent space contains a null vector that is orthogonal to it.');
            end
            % A curve in the surface has f'' = 0, so the normal part of its acceleration follows from the second derivatives.
            m = d - c;
            curves = zeros(d, m, m);
            t = nuga.calculus.Truncation.multilinear(2);
            directions = ga.vectors(T);
            for i = 1:m
                for j = i:m
                    jet = nuga.calculus.MultivectorJet(t, {x, directions.column(i), directions.column(j), ga.zero()});
                    second = cellfun(@(v) nuga.calculus.Operators.derivativeOf(v, 3), nuga.calculus.VectorManifold.asList(f(jet)));
                    curves(:, i, j) = -normals * (G \ second(:));
                    curves(:, j, i) = curves(:, i, j);
                end
            end
            p = nuga.calculus.ManifoldPoint(x, T, curves, []);
        end

        function list = asList(r)
            %ASLIST One result or a cell array of results as a cell array.
            list = r;
            if ~iscell(r), list = {r}; end
        end

        function tf = isSingular(A)
            %ISSINGULAR True if the smallest singular value is negligible.
            s = svd(A);
            tf = ~isempty(s) && ~(s(end) > 1e-12 * s(1));
        end

        function d = spaceDimension(x, n)
            %SPACEDIMENSION The dimension of the space around the surface.
            d = n;
            if isempty(n), d = x.Algebra.Dimension; end
            if isinf(d)
                error('nuga:ValueError', 'The algebra has no fixed dimension; pass n.');
            end
            if ~x.isKVector(1)
                error('nuga:ValueError', 'The points of a surface are vectors.');
            end
        end
    end
end
