classdef TransformationFit
    %TRANSFORMATIONFIT Least-squares fits of motors, similarities and conformal maps to measured objects.
    %   fit = nuga.estimation.TransformationFit(space, group)
    %   fit = nuga.estimation.TransformationFit(space, group, 'MaxIterations', 100, 'Tolerance', 1e-10, 'StartCount', 8, 'Prior', [])
    %
    %     points pointsToPlanes lines planes spheres function_
    %
    %   space is a nuga.geometry.PGaGeometricSpace for the groups 'translation', 'rotation' (about the origin) and 'rigid' (the
    %   default), or a conformal space for all groups, which also include 'similarity' and 'conformal'. Points and directions are
    %   the columns of matrices or cell arrays of vectors. The target j belongs to the source j.
    %
    %   Each step multiplies the transformation by the exponential of a small bivector, so the result is always a valid versor. The
    %   residuals are Euclidean distances and differences of unit directions. Without a start, the fits of points, spheres, lines
    %   and planes start from a closed-form estimate. The fits of points to planes and of a function choose the best StartCount
    %   rotations of a fixed set, start from each of them and return the best result.
    %
    %   Prior is what is known about the transformation before the fit: a nuga.filtering.Gaussian of nuga.filtering.MotorStates for
    %   the same space and group. Its error in standard deviations joins the residuals as the last ones, so the weights of the
    %   objects should be the inverse variances of their coordinates. The covariance can have unknown directions but no exact ones.
    %
    %   All fits accept the options 'Weights' and 'Start', a versor. The result is a struct with the fields
    %     Transformation   the versor in the space of the fit
    %     Residuals        the errors of the single coordinates, distances or directions, multiplied by the roots of the weights
    %     Error            the root of the sum of the squared residuals
    %     IsConverged      a fit that does not converge returns the best transformation that it found
    %     Iterations       the number of steps from the best start
    %
    %   Example
    %     pga = nuga.geometry.PGaGeometricSpace.create(3);
    %     fit = nuga.estimation.TransformationFit(pga, 'rigid');
    %     x = [0 1 0 0; 0 0 1 0; 0 0 0 1];
    %     r = fit.points(x, x + [1; 2; 3]);
    %     m = pga.decodeMotion(r.Transformation);
    %     m.Translation
    %
    %   See also nuga.estimation.FittedObjects, nuga.geometry.EuclideanMotion, nuga.filtering.MotorStates.

    properties (SetAccess = private)
        Space
        Group = 'rigid'
        MaxIterations
        Tolerance
        StartCount
        Prior = []
    end

    properties (SetAccess = private, Hidden)
        N               % the Euclidean dimension
        Fields          % the generators of the group
        PriorFactor
    end

    methods
        function obj = TransformationFit(space, group, varargin)
            if nargin == 0, return; end     % MATLAB needs a constructor without arguments for arrays
            if nargin > 1, obj.Group = char(group); end
            o = nuga.filtering.Support.options(struct('MaxIterations', 100, 'Tolerance', 1e-10, 'StartCount', 8, 'Prior', []), varargin);
            obj.Space = space;
            obj.MaxIterations = o.MaxIterations; obj.Tolerance = o.Tolerance; obj.StartCount = o.StartCount;
            obj.N = space.EuclideanSpaceBase.Dimensions;
            obj.Fields = nuga.geometry.VelocityField.ofGroup(obj.Group, obj.N);
            if obj.isPga() && any(strcmp(obj.Group, {'similarity', 'conformal'}))
                error('nuga:ValueError', 'PGA versors are Euclidean motions. Use a conformal space for this group.');
            end
            if ~isempty(o.Prior)
                s = o.Prior.States;
                if ~isa(s, 'nuga.filtering.MotorStates') || ~strcmp(s.Group, obj.Group) || ~strcmp(class(s.Geometry), class(space)) || s.N ~= obj.N
                    error('nuga:ValueError', 'The prior must be an uncertain versor of the space and the group of the fit.');
                end
                obj.Prior = o.Prior;
                obj.PriorFactor = o.Prior.Covariance.whitening();
            end
        end

        % ------------------------------------------------------------- objects
        function r = points(obj, source, target, varargin)
            %POINTS Moves points to points. The residuals are the coordinates of the differences.
            o = obj.options(varargin);
            d = struct('kind', 'points', 'x', obj.columns(source), 'y', obj.columns(target));
            d.roots = obj.roots(o.Weights, d.x, d.y);
            r = obj.fit(d, o.Start);
        end

        function r = pointsToPlanes(obj, points, planePoints, planeNormals, varargin)
            %POINTSTOPLANES Moves points to hyperplanes. The residuals are the signed distances.
            %   A plane has any of its points and a normal of any length.
            o = obj.options(varargin);
            d = struct('kind', 'directed', 'x', obj.columns(points), 'y', obj.columns(planePoints), 'd', [], 'e', obj.units(planeNormals), ...
                'factor', 1, 'isLine', false);
            d.roots = obj.roots(o.Weights, d.x, d.y, d.e);
            r = obj.fit(d, o.Start);
        end

        function r = lines(obj, sourcePoints, sourceDirections, targetPoints, targetDirections, varargin)
            %LINES Moves lines to lines. The directions have an orientation.
            %   The residuals are the vector from the target line to the moved source point, and the difference of the unit directions
            %   times the root of the option 'DirectionWeight' (default 1).
            r = obj.directed(sourcePoints, sourceDirections, targetPoints, targetDirections, varargin, true);
        end

        function r = planes(obj, sourcePoints, sourceNormals, targetPoints, targetNormals, varargin)
            %PLANES Moves hyperplanes to hyperplanes. The normals have an orientation.
            %   The residuals are the distance from the moved source point to the target plane, and the difference of the unit normals
            %   times the root of the option 'DirectionWeight' (default 1).
            r = obj.directed(sourcePoints, sourceNormals, targetPoints, targetNormals, varargin, false);
        end

        function r = spheres(obj, sourceCenters, sourceRadii, targetCenters, targetRadii, varargin)
            %SPHERES Moves spheres to spheres. The residuals are the differences of the centres and of the radii.
            o = obj.options(varargin);
            d = struct('kind', 'spheres', 'x', obj.columns(sourceCenters), 'y', obj.columns(targetCenters), 'r', sourceRadii(:).', 's', targetRadii(:).');
            if any(d.r < 0) || any(d.s < 0), error('nuga:ValueError', 'A radius must not be negative.'); end
            d.roots = obj.roots(o.Weights, d.x, d.y, d.r, d.s);
            r = obj.fit(d, o.Start);
        end

        function r = function_(obj, residuals, varargin)
            %FUNCTION_ Minimises the sum of the squares of the numbers that a function of the versor returns.
            %   r = fit.function_(residuals, 'Start', versor)
            %
            %   The function gets the versor with its rates as a nuga.calculus.SimilitudeTangent. It returns numbers and vectors with
            %   rates, or a cell array of them.
            o = obj.options(varargin);
            g = obj.Space; H = nuga.estimation.TransformationFit;
            list = {o.Start};
            if isempty(o.Start)
                if strcmp(obj.Group, 'translation')
                    list = {g.translation(zeros(obj.N, 1))};
                else
                    list = cellfun(@(R) g.euclideanRotation(R), H.rotationSet(obj.N), 'UniformOutput', false);
                end
                if ~isempty(obj.Prior), list{end + 1} = obj.Prior.Mean; end
            end
            scale = max(cellfun(@(x) norm(evaluate(x)), list));
            best = obj.best(@evaluate, @move, list, scale);
            r = H.result(best.State, best.Residuals, best);

            function [e, J] = evaluate(versor)
                [e, J] = nuga.filtering.NumbersWithRates.read(residuals(g.withVelocityField(versor, obj.Fields)));
                if isempty(J), error('nuga:TypeError', 'The function must return numbers and vectors with rates.'); end
                if ~isempty(obj.Prior)
                    [e2, J2] = obj.priorResiduals(versor);
                    e = [e; e2]; J = [J; J2];
                end
            end

            function versor = move(versor, d)
                step = g.withVelocityField(versor, obj.Fields.combine(d));
                b = step.Value.BaseSpace.bivector(step.BivectorRates);
                versor = b.exp().compose(versor);
            end
        end
    end

    methods (Hidden)
        function tf = isPga(obj), tf = isa(obj.Space, 'nuga.geometry.PGaGeometricSpace'); end

        function o = options(~, values)
            o = nuga.filtering.Support.options(struct('Weights', [], 'Start', [], 'DirectionWeight', 1), values);
        end

        function r = directed(obj, x, d, y, e, values, isLine)
            o = obj.options(values);
            q = struct('kind', 'directed', 'x', obj.columns(x), 'y', obj.columns(y), 'd', obj.units(d), 'e', obj.units(e), ...
                'factor', sqrt(o.DirectionWeight), 'isLine', isLine);
            q.roots = obj.roots(o.Weights, q.x, q.y, q.d, q.e);
            r = obj.fit(q, o.Start);
        end

        function X = columns(obj, X)
            if iscell(X), X = cellfun(@(v) double(v(:)), reshape(X, 1, []), 'UniformOutput', false); X = horzcat(X{:}); end
            if size(X, 1) ~= obj.N || isempty(X), error('nuga:ValueError', 'Expected %d numbers for each object.', obj.N); end
        end

        function X = units(obj, X)
            X = obj.columns(X);
            s = sqrt(sum(X .^ 2, 1));
            if any(s == 0), error('nuga:ValueError', 'A direction must not be zero.'); end
            X = X ./ s;
        end

        function r = fit(obj, d, start)
            %FIT The fit of pairs of objects.
            H = nuga.estimation.TransformationFit;
            isConformal = strcmp(obj.Group, 'conformal');
            if strcmp(d.kind, 'directed') && isConformal, error('nuga:ValueError', 'A conformal map does not keep lines and planes.'); end
            n = obj.N;
            w = d.roots .^ 2;
            scale = sum(sum(w .* (d.x .^ 2 + d.y .^ 2)));
            if strcmp(d.kind, 'spheres'), scale = scale + sum(w .* d.s .^ 2); elseif strcmp(d.kind, 'directed'), scale = scale + sum(w); end
            scale = sqrt(scale);
            % Coordinates near the origin with size 1 keep the equations well conditioned.
            x0 = zeros(n, 1); y0 = x0; unit = 1;
            if any(strcmp(obj.Group, {'rigid', 'similarity', 'conformal'}))
                x0 = d.x * w.' / sum(w); y0 = d.y * w.' / sum(w);
                spread = sqrt(sum(w .* sum((d.y - y0) .^ 2, 1)) / sum(w));
                if spread > 1e-8 * (1 + norm(y0)), unit = spread; end
            end
            local = H.similarity(1 / unit, eye(n), -x0 / unit);
            back = H.similarity(unit, eye(n), y0);
            d.x = (d.x - x0) / unit; d.y = (d.y - y0) / unit;
            if strcmp(d.kind, 'spheres'), d.r = d.r / unit; d.s = d.s / unit; end
            % The weight of the directions belongs to the original length unit.
            if strcmp(d.kind, 'directed'), d.factor = d.factor / unit; end
            inside = @(versor) H.metricTranspose(back) * obj.toNull(versor) * H.metricTranspose(local);
            if isempty(start), list = obj.starts(d); else, list = {inside(start)}; end
            scale = scale / unit;
            hasPrior = ~isempty(obj.Prior);
            if hasPrior
                if isempty(start), list{end + 1} = inside(obj.Prior.Mean); end
                scale = hypot(scale, sqrt(size(obj.PriorFactor, 1)) / unit);
                % The generators of the steps in the coordinates of the world.
                p = numel(obj.Fields.Scale); turn = zeros(p); one = eye(p);
                for k = 1:p, turn(:, k) = obj.readGenerator(back * obj.generator(one(:, k)) * H.metricTranspose(back)); end
            end
            best = obj.best(@evaluate, @move, list, scale);
            r = H.result(obj.fromNull(back * best.State * local), unit * best.Residuals, best);

            function [e, J] = evaluate(m)
                if nargout < 2, e = obj.residuals(d, m); else, [e, J] = obj.residuals(d, m); end
                if ~hasPrior, return; end
                [e2, J2] = obj.priorResiduals(obj.fromNull(back * m * local));
                e = [e; e2 / unit];
                if nargout > 1, J = [J; J2 * turn / unit]; end
            end

            function m = move(m, step)
                m = expm(obj.generator(step)) * m;
                if ~isConformal, return; end
                % A map that moves some points nearly to infinity has large entries, and it cannot be stored accurately.
                if ~(norm(m, 'fro') <= 1e5), error('nuga:ValueError', 'The step leaves the maps that can be stored.'); end
                % A Newton step to the nearest matrix that keeps the metric removes the rounding errors.
                m = m + m * (eye(size(m)) - H.metricTranspose(m) * m) / 2;
            end
        end

        function r = best(obj, evaluate, move, list, scale)
            %BEST The best fit from several starts.
            if numel(list) > obj.StartCount
                [~, order] = sort(cellfun(@(x) norm(evaluate(x)), list));
                list = list(order(1:max(1, obj.StartCount)));
            end
            r = [];
            for i = 1:numel(list)
                q = nuga.estimation.LeastSquares.solve(evaluate, move, list{i}, 'MaxIterations', obj.MaxIterations, 'Tolerance', obj.Tolerance, 'Size', scale);
                if isempty(r) || ~isfinite(r.Error) || q.Error < r.Error * (1 - 1e-12), r = q; end
                if r.IsConverged && r.Error <= 1e-13 * scale, break; end
            end
        end

        function M = generator(obj, d)
            %GENERATOR The generator of a step on the null coordinates (v, w, s) of v + w e_o + s e_inf.
            f = obj.Fields.combine(d);
            a = f.Linear; b = f.Special; s = f.Scale;
            M = [f.Angular, a, b; b.', -s, 0; a.', 0, s];
        end

        function d = readGenerator(obj, M)
            %READGENERATOR The coordinates of a generator of a similarity on the null coordinates, the inverse of generator.
            n = obj.N; f = obj.Fields; p = numel(f.Scale);
            W = M(1:n, 1:n);
            d = f.Linear.' * M(1:n, n + 1) + reshape(f.Angular, n * n, p).' * W(:) / 2 + f.Scale.' * M(n + 2, n + 2);
        end

        function M = toNull(obj, versor)
            if strcmp(obj.Group, 'conformal'), M = obj.Space.nullMatrix(versor); return; end
            m = obj.Space.decodeMotion(versor);
            M = nuga.estimation.TransformationFit.similarity(m.ScalingFactor, m.Rotation, m.Translation);
        end

        function s = fromNull(obj, M)
            g = obj.Space; n = obj.N;
            if strcmp(obj.Group, 'conformal'), s = g.fromNullMatrix(M); return; end
            R = M(1:n, 1:n);
            if strcmp(obj.Group, 'rotation'), s = g.euclideanRotation(R); return; end
            s = g.translation(M(1:n, n + 1) / M(n + 1, n + 1));
            if strcmp(obj.Group, 'translation'), return; end
            s = s.compose(g.euclideanRotation(R));
            if strcmp(obj.Group, 'similarity'), s = s.compose(g.scaling(1 / M(n + 1, n + 1))); end
        end

        function [e, J] = priorResiduals(obj, versor)
            %PRIORRESIDUALS The residuals of the uncertain estimate, and their derivatives by a velocity of the world.
            s = obj.Prior.States;
            d = s.difference(obj.Prior.Mean, versor);
            e = obj.PriorFactor * d;
            if nargout < 2, return; end
            J = inv(s.moveDerivative(obj.Prior.Mean, d));
            if strcmp(s.Side, 'body'), J = J * s.adjointMatrix(versor.getInverse()); end
            J = obj.PriorFactor * J;
        end

        % ------------------------------------------------------------- residuals
        function [e, J] = residuals(obj, d, m)
            %RESIDUALS The residuals of the pairs for the map m, and their Jacobian matrix.
            f = obj.Fields; n = obj.N; count = numel(d.roots); isDirected = strcmp(d.kind, 'directed');
            square = sum(d.x .^ 2, 1);
            if strcmp(d.kind, 'spheres'), square = square - d.r .^ 2; end
            z = m * [d.x; ones(1, count); square / 2];
            w = z(n + 1, :);
            y = z(1:n, :) ./ w;
            withRates = nargout > 1;
            parts = cell(1, count); rates = cell(count, 1); more = []; moreRates = cell(count, 1);
            for i = 1:count
                q = d.roots(i);
                r = y(:, i) - d.y(:, i);
                if isDirected, r = obj.counting(d, i, r); end
                parts{i} = q * r;
                if ~withRates, continue; end
                v = f.at(y(:, i));
                if isDirected
                    v = obj.counting(d, i, v);
                elseif strcmp(d.kind, 'spheres')
                    % The image sphere of a conformal map has the centre velocity v(c) - r^2 b / 2 and the radius rate (s - b.c) r.
                    v = v - (d.r(i) / w(i)) ^ 2 / 2 * f.Special;
                    moreRates{i} = q * d.r(i) / abs(w(i)) * (f.Scale - y(:, i).' * f.Special);
                end
                rates{i} = q * v;
            end
            if strcmp(d.kind, 'spheres')
                more = (d.roots .* (d.r ./ abs(w) - d.s)).';
            elseif isDirected && ~isempty(d.d)
                u = m(1:n, 1:n) * d.d;
                more = reshape(d.factor * d.roots .* (u - d.e), [], 1);
                if withRates
                    for i = 1:count, moreRates{i} = d.factor * d.roots(i) * nuga.geometry.VelocityField.apply(f.Angular, u(:, i)); end
                end
            end
            e = [vertcat(parts{:}); more];
            if withRates, J = [vertcat(rates{:}); vertcat(moreRates{:})]; end
        end

        function z = counting(~, d, i, z)
            %COUNTING The part of the columns of z that counts: across a line, or along the normal of a plane.
            u = d.e(:, i);
            if d.isLine, z = z - u * (u.' * z); else, z = u.' * z; end
        end

        % ------------------------------------------------------------- starts
        function list = starts(obj, d)
            H = nuga.estimation.TransformationFit; w = d.roots .^ 2;
            switch d.kind
                case 'points', list = [{H.bestSimilarity(d.x, d.y, w, obj.Group, [], [])}, obj.projectiveStart(d)];
                case 'spheres', list = {H.bestSimilarity(d.x, d.y, w, obj.Group, d.r, d.s)};
                otherwise
                    if strcmp(obj.Group, 'translation'), list = {eye(obj.N)};
                    elseif ~isempty(d.d), list = {H.nearestRotation((d.e .* w) * d.d.')};
                    else, list = H.rotationSet(obj.N);
                    end
                    list = cellfun(@(R) obj.withRotation(d, R), list, 'UniformOutput', false);
            end
        end

        function M = withRotation(obj, d, R)
            %WITHROTATION The best translation and scaling factor for a rotation. The residuals are linear in both.
            H = nuga.estimation.TransformationFit; n = obj.N;
            if strcmp(obj.Group, 'rotation'), M = H.similarity(1, R, zeros(n, 1)); return; end
            z = R * d.x; hasScale = strcmp(obj.Group, 'similarity');
            A = cell(numel(d.roots), 1); b = A;
            for i = 1:numel(A)
                if hasScale, a = [eye(n), z(:, i)]; r = d.y(:, i); else, a = eye(n); r = d.y(:, i) - z(:, i); end
                A{i} = d.roots(i) * obj.counting(d, i, a);
                b{i} = d.roots(i) * obj.counting(d, i, r);
            end
            u = nuga.estimation.LeastSquares.minimumNorm(vertcat(A{:}), vertcat(b{:}), 1e-10);
            s = 1;
            if hasScale && u(n + 1) > 1e-3, s = u(n + 1); end
            M = H.similarity(s, R, u(1:n));
        end

        function list = projectiveStart(obj, d)
            %PROJECTIVESTART A conformal map from the linear conditions Y ~ M X on the null coordinates.
            list = {}; H = nuga.estimation.TransformationFit;
            [n, count] = size(d.x);
            if ~strcmp(obj.Group, 'conformal') || count * (n + 1) < (n + 2) ^ 2 - 1, return; end
            lift = @(x) [x; ones(1, count); sum(x .^ 2, 1) / 2];
            x = lift(d.x); y = lift(d.y);
            rows = cell(count, 1);
            for i = 1:count     % the projector out of Y must vanish on M X
                rows{i} = d.roots(i) * kron(x(:, i).' / norm(x(:, i)), eye(n + 2) - y(:, i) * y(:, i).' / sum(y(:, i) .^ 2));
            end
            [~, ~, V] = svd(vertcat(rows{:}));
            m = reshape(V(:, end), n + 2, n + 2);
            s = trace(H.metricTranspose(m) * m) / (n + 2);
            if ~(s > 0), return; end
            m = m / sqrt(s);
            if sum(m(n + 1, :) * x) < 0, m = -m; end
            for i = 1:30        % Newton steps to the nearest matrix that keeps the metric
                if ~all(isfinite(m(:))) || cond(m) > 1e8, return; end
                step = (H.metricTranspose(inv(m)) - m) / 2;
                m = m + step;
                if norm(step, 'fro') <= 1e-14 * norm(m, 'fro'), list = {m}; return; end
            end
        end
    end

    methods (Static, Hidden)
        function r = result(versor, residuals, best)
            r = struct('Transformation', versor, 'Residuals', residuals, 'Error', norm(residuals), 'IsConverged', best.IsConverged, 'Iterations', best.Iterations);
        end

        function w = roots(weights, varargin)
            %ROOTS The roots of the weights as a row.
            count = size(varargin{1}, 2);
            if any(cellfun(@(x) size(x, 2), varargin) ~= count)
                error('nuga:ValueError', 'The source and the target need the same number of objects.');
            end
            if isempty(weights), w = ones(1, count); else, w = double(weights(:).'); end
            if numel(w) ~= count || any(w < 0) || ~any(w > 0)
                error('nuga:ValueError', 'Expected one weight for each pair, at least one of them positive.');
            end
            w = sqrt(w);
        end

        function M = similarity(s, R, t)
            %SIMILARITY The matrix of x -> s R x + t on the null coordinates (v, w, s).
            z = zeros(numel(t), 1);
            M = [R, t / s, z; z.', 1 / s, 0; t.' * R, sum(t .^ 2) / 2 / s, s];
        end

        function m = metricTranspose(m)
            %METRICTRANSPOSE The adjoint of a matrix in the metric of the null coordinates. It is the inverse of a conformal map.
            G = eye(size(m));
            G(end - 1:end, end - 1:end) = [0 -1; -1 0];
            m = G * m.' * G;
        end

        function R = nearestRotation(M)
            %NEARESTROTATION The rotation R with the largest trace(R' M).
            [U, ~, V] = svd(M);
            d = ones(1, size(M, 1));
            if det(U) * det(V) < 0, d(end) = -1; end
            R = (U .* d) * V.';
        end

        function M = bestSimilarity(x, y, w, group, r, s)
            %BESTSIMILARITY The optimal translation, rotation, rigid motion or similarity between points.
            H = nuga.estimation.TransformationFit;
            n = size(x, 1);
            a = zeros(n, 1); b = a;
            if ~strcmp(group, 'rotation'), a = x * w.' / sum(w); b = y * w.' / sum(w); end
            if strcmp(group, 'translation'), M = H.similarity(1, eye(n), b - a); return; end
            p = x - a;
            m = ((y - b) .* w) * p.';
            R = H.nearestRotation(m);
            scale = 1;
            if any(strcmp(group, {'similarity', 'conformal'}))
                top = sum(sum(R .* m)); bottom = sum(sum(w .* p .^ 2));
                if ~isempty(r), top = top + sum(w .* r .* s); bottom = bottom + sum(w .* r .^ 2); end
                if top > 0 && bottom > 0, scale = top / bottom; end
            end
            M = H.similarity(scale, R, b - scale * R * a);
        end

        function list = rotationSet(n)
            %ROTATIONSET The identity and a fixed set of rotations that covers the group.
            if n == 2
                list = arrayfun(@(t) [cos(t), -sin(t); sin(t), cos(t)], 2 * pi / 6 * (0:5), 'UniformOutput', false);
                return;
            end
            list = {eye(n)};
            if n == 1, return; end
            count = 12;
            % The fractions of k^2 phi look random, and every language gives the same numbers.
            k = 1:20 * (count - 1) * n * n;
            numbers = reshape(mod(k .^ 2 * 0.6180339887498949, 1) - 0.5, n, n, 20, count - 1);
            for i = 1:count - 1
                best = Inf;
                for j = 1:20    % the candidate farthest from the rotations so far
                    c = nuga.estimation.TransformationFit.nearestRotation(numbers(:, :, j, i).');
                    near = max(cellfun(@(r) sum(sum(c .* r)), list));
                    if near < best, best = near; next = c; end
                end
                list{end + 1} = next; %#ok<AGROW>
            end
        end
    end
end
