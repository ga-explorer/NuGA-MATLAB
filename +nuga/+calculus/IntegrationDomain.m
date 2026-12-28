classdef IntegrationDomain
    %INTEGRATIONDOMAIN A sum of oriented pieces of the same dimension: points, curves, surfaces or solids in the vectors of an algebra.
    %   Domains can be added, subtracted and reversed with + and -. A minus sign reverses the orientation. The order of the parameters
    %   of a piece gives its orientation, and boundary has the orientation of Stokes' theorem.
    %
    %   Factories (static)
    %     fromParametrization curve simplex polyline box mesh
    %   Parts
    %     boundary cone
    %   Integrals
    %     integrate            of f(x) with the length, area or volume
    %     integrateDirected    of f(x, dX) with the directed measure dX, a blade of the tangent space
    %     integrateAdaptive integrateDirectedAdaptive      with an estimate of the error
    %     measure directedMeasure moments
    %
    %   The integrals have the option 'Order' (default 8), the number of Gauss nodes for every coordinate, or a list with a number for
    %   each of them. A periodic coordinate gets four times as many nodes at equal distances.
    %
    %   The function of a parametrization must work on numbers with derivatives (nuga.calculus.ScalarJet), as the usual functions do.
    %
    %   Example
    %     ga = nuga.algebra.GeometricAlgebra.euclidean(3);
    %     e1 = ga.vector(1, 0, 0); e2 = ga.vector(0, 1, 0); e3 = ga.vector(0, 0, 1);
    %     sphere = nuga.calculus.IntegrationDomain.fromParametrization( ...
    %         @(t, p) sin(t) * (cos(p) * e1 + sin(p) * e2) + cos(t) * e3, [0 pi; 0 2 * pi], 'Periodic', [false true]);
    %     sphere.measure()                            % the area 12.5664
    %     ball = sphere.cone(ga.zero());
    %     m = ball.moments([], 'Signed', true);
    %     m.Mass                                      % the volume 4.1888
    %
    %   See also nuga.calculus.QuadratureRule, nuga.calculus.Moments, nuga.forms.DifferentialForm.

    properties (SetAccess = private)
        Algebra         % the algebra of the points
        Dimension       % 0 for points, 1 for curves, 2 for surfaces and 3 for solids
    end

    properties (Dependent)
        Count           % the number of pieces
    end

    properties (Access = private)
        % A struct array of flat simplices, with the corners in the columns of Corners, or of images of boxes and simplices of
        % parameters, where Base + Basis u are the coordinates of the parametrization Map.
        Cells
    end

    methods
        function n = get.Count(obj), n = numel(obj.Cells); end

        % ------------------------------------------------------------------ operators

        function z = plus(x, y)
            %PLUS The sum of two domains.
            if x.Dimension ~= y.Dimension || x.Algebra ~= y.Algebra
                error('nuga:ValueError', 'The pieces of a domain have the same dimension and the same algebra.');
            end
            z = x;
            z.Cells = [x.Cells, y.Cells];
        end

        function z = uminus(x)
            %UMINUS The domain with the opposite orientation.
            z = x;
            for k = 1:numel(z.Cells), z.Cells(k).Sign = -z.Cells(k).Sign; end
        end

        function z = minus(x, y)
            %MINUS x + (-y).
            z = x + (-y);
        end

        function disp(obj)
            %DISP Print the dimension and the number of pieces.
            fprintf('  IntegrationDomain with the dimension %d and %d pieces\n', obj.Dimension, obj.Count);
        end

        % ---------------------------------------------------------------------- parts

        function b = boundary(obj)
            %BOUNDARY The oriented boundary, or [] if the domain has none. Elements of a mesh lose the faces that they share.
            b = [];
            if obj.Dimension == 0, return; end
            isFlat = [obj.Cells.IsFlat];
            curved = arrayfun(@nuga.calculus.IntegrationDomain.mappedFaces, obj.Cells(~isFlat), 'UniformOutput', false);
            faces = [curved{:}, nuga.calculus.IntegrationDomain.flatFaces(obj.Cells(isFlat))];
            if ~isempty(faces), b = obj.with(faces, obj.Dimension - 1); end
        end

        function c = cone(obj, apex)
            %CONE All segments from a point to this domain.
            %   The cone of a closed surface with outward orientation is the solid inside: parts that the segments cover twice have
            %   opposite signs, so the apex can be anywhere. The boundary of the cone of D is D minus the cone of the boundary of D.
            cells = obj.Cells;
            for k = 1:numel(cells)
                a = cells(k);
                if a.IsFlat
                    cells(k).Corners = [nuga.calculus.IntegrationDomain.coordinates(obj.Algebra, apex), a.Corners];
                else
                    if a.IsSimplex
                        error('nuga:ValueError', 'The cone of a curved simplex is not available. Use a box of parameters.');
                    end
                    f = a.Map;
                    cells(k).Map = @(t, varargin) apex + t * (f(varargin{:}) - apex);
                    cells(k).Base = [0; a.Base];
                    cells(k).Basis = blkdiag(1, a.Basis);
                    cells(k).Periodic = [false, a.Periodic];
                end
            end
            c = obj.with(cells, obj.Dimension + 1);
        end

        % ------------------------------------------------------------------ integrals

        function v = integrate(obj, f, varargin)
            %INTEGRATE The integral of f(x) with the length, area or volume. f returns a number, a multivector or an array.
            %   The size of a piece is always positive, so the orientation does not matter. For the boundary points of a curve, use
            %   integrateDirected.
            v = obj.integrateDirected(@(x, blade) f(x) * norm(blade), varargin{:});
        end

        function v = integrateDirected(obj, f, varargin)
            %INTEGRATEDIRECTED The integral of a function f(x, dX) that is linear in the directed measure dX.
            %   dX is a blade of the tangent space. Examples are @(x, dx) sp(F(x), dx) for the work of a force, and @(x, dS) dS * F(x).
            %   The fundamental theorem says that the integral of f(x, dS) over the boundary is the integral of the sum of the
            %   derivatives of f(x, e^i | dX) by x_i over the domain, where the derivatives do not act on dX. For points, dX is the
            %   sign of the point.
            order = obj.orderOf(varargin);
            v = [];
            for k = 1:numel(obj.Cells)
                w = obj.cellIntegral(obj.Cells(k), f, order);
                if k == 1, v = w; else, v = v + w; end
            end
        end

        function r = integrateAdaptive(obj, f, varargin)
            %INTEGRATEADAPTIVE As integrate, with pieces that are cut until the estimated error is within the tolerance.
            %   Use it for functions that change fast in a small region or that are not smooth. The options are 'RelativeTolerance'
            %   (default 1e-10), 'AbsoluteTolerance' (default 1e-14), 'Order', and 'MaxEvaluations' (default 200000). The result is a
            %   struct with Value, Error, Evaluations and Converged. Error is the estimated error. It compares every piece with its
            %   parts, so it is usually much larger than the real error.
            r = obj.integrateDirectedAdaptive(@(x, blade) f(x) * norm(blade), varargin{:});
        end

        function r = integrateDirectedAdaptive(obj, f, varargin)
            %INTEGRATEDIRECTEDADAPTIVE As integrateDirected, with an estimate of the error; see integrateAdaptive.
            o = nuga.calculus.IntegrationDomain.options(struct('RelativeTolerance', 1e-10, 'AbsoluteTolerance', 1e-14, 'Order', 8, ...
                'MaxEvaluations', 200000), varargin);
            if obj.Dimension == 0
                r = struct('Value', obj.integrateDirected(f), 'Error', 0, 'Evaluations', obj.Count, 'Converged', true);
                return;
            end
            evaluations = 0;
            groups = cell(1, obj.Count);
            for k = 1:obj.Count
                [v, n] = obj.cellIntegral(obj.Cells(k), f, o.Order);
                evaluations = evaluations + n;
                [groups{k}, n] = obj.refine(obj.Cells(k), v, f, o.Order);
                evaluations = evaluations + n;
            end
            while true
                errors = cellfun(@(g) g.Error, groups);
                value = groups{1}.Value;
                for k = 2:numel(groups), value = value + groups{k}.Value; end
                total = sum(errors);
                done = total <= max(o.AbsoluteTolerance, o.RelativeTolerance * nuga.calculus.IntegrationDomain.sizeOf(value));
                if done || evaluations >= o.MaxEvaluations, break; end
                % Cut all pieces with an error near the largest one, so that the sum above is not computed for each of them.
                [sorted, index] = sort(errors, 'descend');
                index = index(sorted >= 0.25 * sorted(1));
                fresh = cell(1, numel(index));
                for j = 1:numel(index)
                    if evaluations >= o.MaxEvaluations
                        index = index(1:j - 1);
                        fresh = fresh(1:j - 1);
                        break;
                    end
                    g = groups{index(j)};
                    parts = cell(1, numel(g.Cells));
                    for i = 1:numel(g.Cells)
                        [parts{i}, n] = obj.refine(g.Cells(i), g.Values{i}, f, o.Order);
                        evaluations = evaluations + n;
                    end
                    fresh{j} = parts;
                end
                groups(index) = [];
                groups = [groups, fresh{:}]; %#ok<AGROW>
            end
            r = struct('Value', value, 'Error', total, 'Evaluations', evaluations, 'Converged', done);
        end

        % ---------------------------------------------------------- sizes and moments

        function s = measure(obj, varargin)
            %MEASURE The length, area or volume. For points it is their number.
            order = obj.orderOf(varargin);
            if all([obj.Cells.IsFlat])
                s = sum(norm(obj.blades())) / factorial(obj.Dimension);
            else
                s = obj.integrate(@(x) 1, 'Order', order);
            end
        end

        function x = directedMeasure(obj, varargin)
            %DIRECTEDMEASURE The integral of dX.
            %   For a plane area it is the area times the unit bivector of the plane, and for a closed surface it is zero.
            order = obj.orderOf(varargin);
            if all([obj.Cells.IsFlat])
                x = nuga.calculus.Operators.total(obj.blades()) / factorial(obj.Dimension);
            else
                x = obj.integrateDirected(@(x, blade) blade, 'Order', order);
            end
        end

        function m = moments(obj, density, varargin)
            %MOMENTS The mass, the centroid and the second moments as a nuga.calculus.Moments.
            %   The density is a function of the position, by default or for [] it is 1. The option 'Signed', true counts the volume of
            %   the pieces with the opposite orientation as negative, as the cone of a closed surface needs it. The domain must then
            %   have the dimension of the space. The other option is 'Order'.
            o = nuga.calculus.IntegrationDomain.options(struct('Signed', false, 'Order', 8), varargin);
            n = obj.Algebra.Dimension;
            if isinf(n)
                error('nuga:ValueError', 'The moments need an algebra with a fixed dimension.');
            end
            if o.Signed && obj.Dimension ~= n
                error('nuga:ValueError', 'Signed moments need a domain with the dimension of the space.');
            end
            scale = sqrt(abs(det(obj.Algebra.metricMatrix(n))));
            weight = @(blade) norm(blade);
            if o.Signed, weight = @(blade) blade.coefficient(1:n) * scale; end
            if nargin < 2 || isempty(density)
                if all([obj.Cells.IsFlat]) && obj.Dimension > 0
                    m = nuga.calculus.Moments(obj.Algebra, obj.flatMoments(weight(obj.blades())));
                    return;
                end
                density = @(x) 1;
            end
            f = @(x, blade) weight(blade) * density(x) * ([x.toVector(n); 1] * [x.toVector(n); 1].');
            m = nuga.calculus.Moments(obj.Algebra, obj.integrateDirected(f, 'Order', o.Order));
        end
    end

    methods (Static)
        function d = fromParametrization(f, bounds, varargin)
            %FROMPARAMETRIZATION The points f(u_1, ..., u_m) for coordinates between the given bounds, one row [a b] for each.
            %   f returns a vector of an algebra. The option 'Periodic' says which coordinates close on themselves, as an angle does.
            %   They have no boundary. With 'Simplex', true only the points with sum((u - a) ./ (b - a)) <= 1 belong to the domain.
            o = nuga.calculus.IntegrationDomain.options(struct('Periodic', false, 'Simplex', false), varargin);
            m = size(bounds, 1);
            periodic = reshape(logical(o.Periodic), 1, []);
            if isscalar(periodic), periodic = repmat(periodic, 1, m); end
            if m == 0 || size(bounds, 2) ~= 2 || numel(periodic) ~= m || ~all(isfinite(bounds(:)))
                error('nuga:ValueError', 'Expected two finite bounds for each coordinate, and one periodic flag for each.');
            end
            if o.Simplex && any(periodic)
                error('nuga:ValueError', 'A simplex has no periodic coordinates.');
            end
            start = num2cell(bounds(:, 1));
            first = nuga.calculus.IntegrationDomain.vectorValue(f(start{:}));
            c = nuga.calculus.IntegrationDomain.cellOf(1);
            c.Map = f;
            c.Base = double(bounds(:, 1));
            c.Basis = diag(double(bounds(:, 2) - bounds(:, 1)));
            c.IsSimplex = o.Simplex;
            c.Periodic = periodic;
            d = nuga.calculus.IntegrationDomain.create(first.Algebra, m, c);
        end

        function d = curve(f, first, last, varargin)
            %CURVE The curve f(t) from t = first to t = last. The option is 'Periodic', true for a closed curve.
            d = nuga.calculus.IntegrationDomain.fromParametrization(f, [first, last], varargin{:});
        end

        function d = simplex(points)
            %SIMPLEX The point, segment, triangle, tetrahedron ... with the given corners, in this order.
            %   The points are the columns of a multivector, or a cell array of vectors.
            [ga, P] = nuga.calculus.IntegrationDomain.pointList(points);
            d = nuga.calculus.IntegrationDomain.mesh(ga, P, 1:size(P, 2));
        end

        function d = polyline(points, varargin)
            %POLYLINE The segments from each point to the next one. The option 'Closed', true adds the last one.
            o = nuga.calculus.IntegrationDomain.options(struct('Closed', false), varargin);
            [ga, P] = nuga.calculus.IntegrationDomain.pointList(points);
            n = size(P, 2);
            if n < 2
                error('nuga:ValueError', 'A polyline needs at least two points.');
            end
            pairs = [1:n - 1; 2:n].';
            if o.Closed, pairs(end + 1, :) = [n, 1]; end
            d = nuga.calculus.IntegrationDomain.mesh(ga, P, pairs);
        end

        function d = box(corner, edges)
            %BOX The parallelepiped with the given corner and edges, such as a rectangle or a brick.
            %   The edges are the columns of a multivector, or a cell array of vectors.
            if iscell(edges), edges = nuga.algebra.Multivector.stack(edges); end
            m = edges.Count;
            if m == 0
                error('nuga:ValueError', 'A box needs at least one edge.');
            end
            d = nuga.calculus.IntegrationDomain.fromParametrization( ...
                @(varargin) nuga.calculus.IntegrationDomain.boxPoint(corner, edges, varargin), [zeros(m, 1), ones(m, 1)]);
        end

        function d = mesh(algebra, points, simplices)
            %MESH A mesh of segments, triangles or tetrahedra.
            %   points has one point in each column, and simplices has the numbers of the corners of one element in each row. The order
            %   of the corners gives the orientation. For a triangulation T of MATLAB use mesh(algebra, T.Points.', T.ConnectivityList).
            algebra = nuga.algebra.GeometricAlgebra.fromSpace(algebra);
            points = double(points);
            if ~ismatrix(points) || ~all(isfinite(points(:)))
                error('nuga:ValueError', 'Expected a matrix with the finite coordinates of one point in each column.');
            end
            sorted = sort(simplices, 2);
            if isempty(simplices) || any(simplices(:) ~= fix(simplices(:))) || min(simplices(:)) < 1 || max(simplices(:)) > size(points, 2) ...
                    || any(any(diff(sorted, 1, 2) == 0))
                error('nuga:ValueError', 'Every row of simplices is a list of different numbers of points.');
            end
            cells = repmat(nuga.calculus.IntegrationDomain.cellOf(1), 1, size(simplices, 1));
            for k = 1:numel(cells)
                cells(k).IsFlat = true;
                cells(k).Corners = points(:, simplices(k, :));
            end
            d = nuga.calculus.IntegrationDomain.create(algebra, size(simplices, 2) - 1, cells);
        end
    end

    methods (Access = private)
        function d = with(obj, cells, dimension)
            %WITH Another domain in the same algebra.
            d = nuga.calculus.IntegrationDomain.create(obj.Algebra, dimension, cells);
        end

        function order = orderOf(~, list)
            %ORDEROF The option 'Order'.
            o = nuga.calculus.IntegrationDomain.options(struct('Order', 8), list);
            order = o.Order;
        end

        function b = blades(obj)
            %BLADES The outer products of the edges of all flat simplices, with their signs, one in each column.
            b = obj.Algebra.scalar([obj.Cells.Sign]);
            corners = cat(3, obj.Cells.Corners);
            for i = 2:obj.Dimension + 1
                b = op(b, obj.Algebra.vectors(reshape(corners(:, i, :) - corners(:, 1, :), size(corners, 1), [])));
            end
        end

        function total = flatMoments(obj, sizes)
            %FLATMOMENTS The integral of [x; 1] [x; 1]' over flat simplices.
            %   For the corners v_i and the size V it is V (sum v_i v_i' + s s') / ((m + 1) (m + 2)) with s = sum v_i.
            m = obj.Dimension;
            total = 0;
            for k = 1:numel(obj.Cells)
                x = obj.Cells(k).Corners;
                x(end + 1, :) = 1; %#ok<AGROW>
                s = sum(x, 2);
                total = total + sizes(k) * (x * x.' + s * s.');
            end
            total = total / (factorial(m) * (m + 1) * (m + 2));
        end

        function [total, count] = cellIntegral(obj, c, f, order)
            %CELLINTEGRAL The integral over one piece and the number of nodes.
            m = obj.Dimension;
            rule = nuga.calculus.QuadratureRule(zeros(0, 1), 1);
            if m > 0
                if isscalar(order), order = repmat(order, 1, m); end
                if numel(order) ~= m
                    error('nuga:ValueError', 'Expected one order for each of the %d coordinates.', m);
                end
                if c.IsFlat || c.IsSimplex
                    rule = nuga.calculus.QuadratureRule.simplex(m, max(order));
                else
                    rules = cell(1, m);
                    for i = 1:m
                        if c.Periodic(i)
                            rules{i} = nuga.calculus.QuadratureRule.periodic(4 * order(i));
                        else
                            rules{i} = nuga.calculus.QuadratureRule.gaussLegendre(order(i));
                        end
                    end
                    rule = nuga.calculus.QuadratureRule.product(rules);
                end
            end
            if c.IsFlat
                edges = c.Corners(:, 2:end) - c.Corners(:, 1);
                points = obj.Algebra.vectors(c.Corners(:, 1) + edges * rule.Nodes);
                blade = obj.Algebra.scalar(c.Sign);
                for i = 1:m, blade = op(blade, obj.Algebra.vector(edges(:, i))); end
            else
                points = c.Base + c.Basis * rule.Nodes;
            end
            count = rule.Count;
            total = [];
            for k = 1:count
                if c.IsFlat
                    x = points.column(k);
                else
                    [x, blade] = obj.mappedPoint(c, points(:, k));
                end
                v = f(x, blade) * rule.Weights(k);
                if k == 1, total = v; else, total = total + v; end
            end
        end

        function [x, blade] = mappedPoint(obj, c, u)
            %MAPPEDPOINT The position and the outer product of the tangent vectors of a parametrization.
            m = obj.Dimension;
            blade = obj.Algebra.scalar(c.Sign);
            if m == 0
                u = num2cell(u);
                x = nuga.calculus.IntegrationDomain.vectorValue(c.Map(u{:}));
                return;
            end
            t = nuga.calculus.Truncation.directions(m);
            u = arrayfun(@(i) nuga.calculus.ScalarJet(t, [u(i), c.Basis(i, :)]), 1:numel(u), 'UniformOutput', false);
            r = c.Map(u{:});
            x = nuga.calculus.IntegrationDomain.vectorValue(r);
            for i = 1:m
                if isa(r, 'nuga.calculus.MultivectorJet')
                    blade = op(blade, r.derivative(i));
                else
                    blade = blade * 0;
                end
            end
        end

        function [g, evaluations] = refine(obj, c, value, f, order)
            %REFINE The parts of a piece, their integrals, and the difference of their sum from the integral of the piece.
            cells = nuga.calculus.IntegrationDomain.split(c);
            values = cell(1, numel(cells));
            evaluations = 0;
            for k = 1:numel(cells)
                [values{k}, n] = obj.cellIntegral(cells(k), f, order);
                evaluations = evaluations + n;
                if k == 1, total = values{k}; else, total = total + values{k}; end
            end
            g = struct('Error', nuga.calculus.IntegrationDomain.sizeOf(total - value), 'Value', total, 'Cells', cells, 'Values', {values});
            if ~isfinite(g.Error)
                error('nuga:ValueError', 'The function has values that are not finite.');
            end
        end
    end

    methods (Static, Hidden)
        function d = create(algebra, dimension, cells)
            %CREATE Fill the properties.
            d = nuga.calculus.IntegrationDomain();
            d.Algebra = algebra;
            d.Dimension = dimension;
            d.Cells = cells;
        end

        function c = cellOf(sgn)
            %CELLOF A piece without points.
            c = struct('IsFlat', false, 'Sign', sgn, 'Corners', [], 'Map', [], 'Base', [], 'Basis', [], 'IsSimplex', false, 'Periodic', false(1, 0));
        end

        function o = options(o, list)
            %OPTIONS The name-value pairs in place of the defaults.
            for k = 1:2:numel(list)
                if ~isfield(o, list{k})
                    error('nuga:ValueError', 'Unknown option %s.', list{k});
                end
                o.(list{k}) = list{k + 1};
            end
        end

        function x = vectorValue(x)
            %VECTORVALUE The point without its derivatives; an error if it is not a vector.
            if isa(x, 'nuga.calculus.MultivectorJet'), x = x.Value; end
            if ~isa(x, 'nuga.algebra.Multivector') || ~(x.isZero() || x.isKVector(1))
                error('nuga:ValueError', 'The points of a domain are vectors.');
            end
        end

        function P = coordinates(ga, points)
            %COORDINATES The coordinates of vectors in the columns of a matrix.
            points = nuga.calculus.IntegrationDomain.vectorValue(points);
            n = ga.Dimension;
            if isinf(n), n = points.SpanDimension; end
            P = points.toVector(n);
        end

        function [ga, P] = pointList(points)
            %POINTLIST The algebra and the coordinates of the columns of a multivector or of a cell array of vectors.
            if isempty(points)
                error('nuga:ValueError', 'At least one point is required.');
            end
            if iscell(points), points = nuga.algebra.Multivector.stack(points); end
            ga = points.Algebra;
            P = nuga.calculus.IntegrationDomain.coordinates(ga, points);
        end

        function x = boxPoint(corner, edges, u)
            %BOXPOINT The corner plus the edges times the coordinates.
            x = corner;
            for i = 1:numel(u), x = u{i} * edges.column(i) + x; end
        end

        function s = sizeOf(x)
            %SIZEOF The size of a value of an integral.
            if isnumeric(x), s = norm(x(:)); else, s = enorm(x); end
        end

        function faces = mappedFaces(c)
            %MAPPEDFACES The oriented faces of the image of a box or a simplex.
            m = size(c.Basis, 2);
            faces = repmat(c, 1, 0);
            for i = 1:m + c.IsSimplex
                face = c;
                rest = [1:i - 1, i + 1:m];
                sgn = c.Sign * (-1) ^ (i - 1);
                if c.IsSimplex
                    corners = [c.Base, c.Base + c.Basis];
                    corners(:, i) = [];
                    face.Base = corners(:, 1);
                    face.Basis = corners(:, 2:end) - corners(:, 1);
                    face.IsSimplex = m > 2;
                    face.Periodic = false(1, m - 1);
                    face.Sign = sgn;
                    faces(end + 1) = face; %#ok<AGROW>
                elseif ~c.Periodic(i)       % the two faces of a periodic coordinate are the same and have opposite signs
                    face.Basis = c.Basis(:, rest);
                    face.Periodic = c.Periodic(rest);
                    face.Base = c.Base + c.Basis(:, i);
                    face.Sign = sgn;
                    faces(end + 1) = face; %#ok<AGROW>
                    face.Base = c.Base;
                    face.Sign = -sgn;
                    faces(end + 1) = face; %#ok<AGROW>
                end
            end
        end

        function faces = flatFaces(cells)
            %FLATFACES The faces of flat simplices. Faces with the same corners are the same, and opposite signs cancel.
            faces = cells([]);
            if isempty(cells), return; end
            m = size(cells(1).Corners, 2) - 1;
            count = numel(cells) * (m + 1);
            keys = zeros(count, m * size(cells(1).Corners, 1));
            signs = zeros(count, 1);
            parities = signs;
            all_ = repmat(cells(1), 1, count);
            last = 0;
            for k = 1:numel(cells)
                for i = 1:m + 1
                    last = last + 1;
                    P = cells(k).Corners(:, [1:i - 1, i + 1:m + 1]) + 0.0;      % + 0.0 removes the sign of a negative zero
                    all_(last).Corners = P;
                    [sorted, order] = sortrows(P.');
                    keys(last, :) = sorted(:).';
                    parities(last) = round(det(double(order(:) == 1:m)));
                    signs(last) = cells(k).Sign * (-1) ^ (i - 1);
                end
            end
            [~, first, index] = unique(keys, 'rows');
            totals = accumarray(index(:), signs .* parities);
            for k = find(totals).'
                face = all_(first(k));
                face.Sign = sign(totals(k)) * parities(first(k));
                faces = [faces, repmat(face, 1, round(abs(totals(k))))]; %#ok<AGROW>
            end
        end

        function parts = split(c)
            %SPLIT The parts of a piece: 2^m boxes, or the two halves of a simplex that is cut in the middle of its longest edge.
            if ~c.IsFlat && ~c.IsSimplex
                m = size(c.Basis, 2);
                parts = repmat(c, 1, 2 ^ m);
                for k = 1:2 ^ m
                    parts(k).Base = c.Base + 0.5 * c.Basis * bitget(k - 1, m:-1:1).';
                    parts(k).Basis = 0.5 * c.Basis;
                    parts(k).Periodic = false(1, m);
                end
                return;
            end
            corners = c.Corners;
            if ~c.IsFlat, corners = [c.Base, c.Base + c.Basis]; end
            best = [-1, 0, 0];
            for i = 1:size(corners, 2)
                for j = i + 1:size(corners, 2)
                    d = sum((corners(:, i) - corners(:, j)) .^ 2);
                    if d > best(1), best = [d, i, j]; end
                end
            end
            middle = 0.5 * (corners(:, best(2)) + corners(:, best(3)));
            parts = [c, c];
            for k = 1:2
                P = corners;
                P(:, best(4 - k)) = middle;
                if c.IsFlat
                    parts(k).Corners = P;
                else
                    parts(k).Base = P(:, 1);
                    parts(k).Basis = P(:, 2:end) - P(:, 1);
                end
            end
        end
    end
end
