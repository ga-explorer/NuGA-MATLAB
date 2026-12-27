classdef ProjectiveMapFit
    %PROJECTIVEMAPFIT Least-squares fits of linear maps, affine maps, homographies and cameras.
    %   fit = nuga.estimation.ProjectiveMapFit(inputSpace, outputSpace, name, value, ...)
    %   r = fit.fit(source, target)
    %   r = fit.fit(source, target, 'SourceLines', lines, 'TargetLines', measured, 'Weights', w, 'LineWeights', v)
    %   r = nuga.estimation.ProjectiveMapFit.fitOutermorphism(inputSpace, source, target, outputSpace, name, value, ...)
    %
    %   The spaces are two nuga.geometry.PGaGeometricSpace; an output space [] is the input space. The map is a homography if they
    %   have the same dimension, and a camera if the output space has one dimension less. The options are
    %     IsAffine             true for an affine map between any two spaces (default false)
    %     Loss                 [] for normal errors, or a loss such as nuga.filtering.StudentTLoss(), which limits the influence
    %                          of wrong measurements
    %     StandardDeviation    of a measured number with the weight 1. Without it, the fit estimates it from the residuals
    %     StartCount           number of small sets of the data from which a fit with a loss starts (default 200)
    %     MaxIterations, Tolerance    see nuga.estimation.LeastSquares (default 100 and 1e-10)
    %
    %   The points are the columns of matrices, and the target j belongs to the source j. The errors are distances in the output
    %   space. Lines need a plane as the output space. SourceLines (n x 2 x k) and TargetLines (2 x 2 x k) hold two points of each
    %   line. The measured points of a line need not be the images of the given ones.
    %
    %   The result is a nuga.estimation.MapFitResult. With a loss, its covariance is an approximation.
    %
    %   Example
    %     pga = nuga.geometry.PGaGeometricSpace.create(2);
    %     x = [0 1 1 0 2; 0 0 1 1 3];
    %     r = nuga.estimation.ProjectiveMapFit(pga, pga, 'IsAffine', true).fit(x, [2 1; 0 1] * x + [1; 2]);
    %     r.Matrix               % [2 1 1; 0 1 2; 0 0 1]
    %
    %   See also nuga.estimation.MapFitResult, nuga.geometry.PGaProjectiveMap, nuga.estimation.TransformationFit.

    properties (SetAccess = private)
        InputSpace
        OutputSpace
        IsAffine
        Loss
        StandardDeviation
        StartCount
        MaxIterations
        Tolerance
    end

    methods
        function obj = ProjectiveMapFit(inputSpace, outputSpace, varargin)
            %PROJECTIVEMAPFIT ProjectiveMapFit(inputSpace, outputSpace, name, value, ...).
            if nargin == 0, return; end
            if nargin < 2 || isempty(outputSpace), outputSpace = inputSpace; end
            o = nuga.filtering.Support.options(setfield(nuga.estimation.ProjectiveMapFit.defaults(), 'IsAffine', false), varargin); %#ok<SFLD>
            obj.InputSpace = inputSpace; obj.OutputSpace = outputSpace; obj.IsAffine = o.IsAffine; obj.Loss = o.Loss;
            obj.StandardDeviation = o.StandardDeviation; obj.StartCount = o.StartCount; obj.MaxIterations = o.MaxIterations;
            obj.Tolerance = o.Tolerance;
        end

        function r = fit(obj, source, target, varargin)
            %FIT The map that fits points and lines together. Without points, source and target are [].
            F = @nuga.estimation.ProjectiveMapFit.columnsOf;
            n = obj.InputSpace.EuclideanSpaceBase.Dimensions; q = obj.OutputSpace.EuclideanSpaceBase.Dimensions;
            o = nuga.filtering.Support.options(struct('SourceLines', [], 'TargetLines', [], 'Weights', [], 'LineWeights', []), varargin);
            x = F(source, n, 'source'); y = F(target, q, 'target');
            lines = o.SourceLines; measured = o.TargetLines;
            if isempty(lines), lines = zeros(n, 2, 0); end
            if isempty(measured), measured = zeros(q, 2, 0); end
            if size(lines, 1) ~= n || size(lines, 2) ~= 2 || size(measured, 1) ~= q || size(measured, 2) ~= 2
                error('nuga:ValueError', 'The lines must have the sizes %d x 2 x k and %d x 2 x k.', n, q);
            end
            if size(x, 2) ~= size(y, 2) || size(lines, 3) ~= size(measured, 3) || size(x, 2) + size(lines, 3) == 0
                error('nuga:ValueError', 'Every source needs one target.');
            end
            if size(lines, 3) > 0 && q ~= 2, error('nuga:ValueError', 'Lines need a plane as the output space.'); end
            W = @nuga.estimation.ProjectiveMapFit.weightsOf;
            d = nuga.estimation.ProjectiveMapFit.dataOf(x, y, lines, measured, W(o.Weights, size(x, 2)), W(o.LineWeights, size(lines, 3)), true);
            if obj.IsAffine, family = nuga.estimation.ProjectiveMapFit.linearFamily(q + 1, n + 1, true);
            else, family = nuga.estimation.ProjectiveMapFit.projectiveFamily(q + 1, n + 1); end
            r = nuga.estimation.ProjectiveMapFit.solve(d, family, obj, ...
                @(A) nuga.geometry.PGaProjectiveMap(obj.InputSpace, obj.OutputSpace, A), 1:(q + 1) * (n + 1));
        end
    end

    methods (Static)
        function r = fitOutermorphism(inputSpace, source, target, outputSpace, varargin)
            %FITOUTERMORPHISM The linear map that takes the columns of source to the ones of target with the smallest errors.
            %   r = fitOutermorphism(inputSpace, source, target, outputSpace, 'Weights', w, name, value, ...). The errors are
            %   differences of coordinates in the output space, which can be []. The class help explains the other options.
            if nargin < 4 || isempty(outputSpace), outputSpace = inputSpace; end
            o = nuga.filtering.Support.options(setfield(nuga.estimation.ProjectiveMapFit.defaults(), 'Weights', []), varargin); %#ok<SFLD>
            n = inputSpace.Dimensions; q = outputSpace.Dimensions;
            x = nuga.estimation.ProjectiveMapFit.columnsOf(source, n, 'source');
            y = nuga.estimation.ProjectiveMapFit.columnsOf(target, q, 'target');
            if size(x, 2) ~= size(y, 2) || isempty(x), error('nuga:ValueError', 'Every source needs one target.'); end
            d = nuga.estimation.ProjectiveMapFit.dataOf(x, y, zeros(n, 2, 0), zeros(q, 2, 0), ...
                nuga.estimation.ProjectiveMapFit.weightsOf(o.Weights, size(x, 2)), zeros(1, 0), false);
            keep = reshape((1:n).' + (n + 1) * (0:q - 1), 1, []);
            r = nuga.estimation.ProjectiveMapFit.solve(d, nuga.estimation.ProjectiveMapFit.linearFamily(q + 1, n + 1, false), o, ...
                @(A) nuga.outermorphisms.Outermorphism.fromMatrix(inputSpace, A(1:q, 1:n), outputSpace), keep);
        end
    end

    methods (Static, Hidden)
        function [u, J] = pointRows(A, X)
            %POINTROWS The images of homogeneous points, and their derivatives by the numbers of the matrix, row by row.
            %   The rows of J are the numbers of u(:).
            h = A * X;
            u = h(1:end - 1, :) ./ h(end, :);
            if nargout < 2, return; end
            [q, N] = size(u); n = size(X, 1);
            % The change of the image is the change of h(1:q) minus u times the one of the depth, divided by the depth.
            x = permute(X ./ h(end, :), [3 2 1]);
            J = zeros(q, N, n, q + 1);
            for i = 1:q, J(i, :, :, i) = x; end
            J(:, :, :, q + 1) = -u .* x;
            J = reshape(J, q * N, n * (q + 1));
        end
    end

    methods (Static, Hidden)
        function o = defaults()
            o = struct('Loss', [], 'StandardDeviation', [], 'StartCount', 200, 'MaxIterations', 100, 'Tolerance', 1e-10);
        end

        function X = columnsOf(X, n, name)
            if isempty(X), X = zeros(n, 0); end
            X = double(X);
            if size(X, 1) ~= n, error('nuga:ValueError', 'The %s must have columns of %d numbers.', name, n); end
        end

        function w = weightsOf(w, count)
            if isempty(w), w = ones(1, count); end
            w = reshape(double(w), 1, []);
            if numel(w) ~= count || ~all(w > 0 & isfinite(w)), error('nuga:ValueError', 'Expected one positive weight for each object.'); end
        end

        function d = dataOf(source, target, lines, targetLines, weights, lineWeights, isCentered)
            %DATAOF Points and lines in coordinates in which their centre is 0 and their size is about 1.
            one = @(X) [X; ones(1, size(X, 2))];
            n = size(source, 1); q = size(target, 1);
            d = struct('Points', size(source, 2), 'Lines', size(lines, 3), 'Rows', q + 1, 'Columns', n + 1);
            d.ToSource = normalization([source, reshape(lines, n, [])], isCentered);
            d.ToTarget = normalization([target, reshape(targetLines, q, [])], isCentered);
            d.X = d.ToSource * one(source);
            u = d.ToTarget * one(target);
            d.U = u(1:q, :);
            d.Start = d.ToSource * one(reshape(lines(:, 1, :), n, []));
            d.End = d.ToSource * one(reshape(lines(:, 2, :), n, []));
            d.First = d.ToTarget * one(reshape(targetLines(:, 1, :), q, []));
            d.Second = d.ToTarget * one(reshape(targetLines(:, 2, :), q, []));
            d.Scale = d.ToTarget(1, 1);
            d.Weights = [weights, lineWeights];
            d.Sizes = [repmat(q, 1, d.Points), repmat(2, 1, d.Lines)];
            d.Count = sum(d.Sizes);
            d.Owner = repelem(1:numel(d.Sizes), d.Sizes);     % the object of each residual
            d.Roots = sqrt(d.Weights(d.Owner)).';
        end

        function E = equations(d)
            %EQUATIONS The rows of the linear equations E vec(A) = 0 for all residuals, divided by their standard deviations.
            q = d.Rows - 1; n = d.Columns; N = d.Points;
            E = zeros(q, N, n, d.Rows);
            x = permute(d.X, [3 2 1]);
            for i = 1:q, E(i, :, :, i) = -x; end
            E(:, :, :, d.Rows) = d.U .* x;
            E = reshape(E, q * N, n * d.Rows);
            if d.Lines > 0
                line = cross(d.First, d.Second, 1);
                sizes = sqrt(sum(line(1:2, :) .^ 2, 1));
                if ~all(sizes > 0), error('nuga:ValueError', 'The two measured points of a line must be different.'); end
                line = permute(line ./ sizes, [3 2 4 1]);
                x = permute(cat(3, d.Start, d.End), [3 2 1]);
                E = [E; reshape(x .* line, 2 * d.Lines, n * d.Rows)];
            end
            E = d.Roots .* E;
        end

        function [r, J] = residuals(d, A)
            %RESIDUALS The residuals of all objects in standard deviations, and their derivatives.
            wants = nargout > 1;
            if wants, [u, J] = nuga.estimation.ProjectiveMapFit.pointRows(A, d.X); else, u = nuga.estimation.ProjectiveMapFit.pointRows(A, d.X); end
            r = reshape(u - d.U, [], 1);
            if d.Lines > 0
                p = A * d.Start; q = A * d.End;
                line = cross(p, q, 1);
                sizes = sqrt(sum(line(1:2, :) .^ 2, 1));
                unit = [line(1:2, :) ./ sizes; zeros(1, d.Lines)];
                distances = zeros(2, d.Lines);
                D = zeros(2, d.Lines, d.Columns, 3);
                ends = {d.First, d.Second};
                for k = 1:2
                    distances(k, :) = sum(ends{k} .* line, 1) ./ sizes;
                    if ~wants, continue; end
                    e = (ends{k} - distances(k, :) .* unit) ./ sizes;
                    byP = permute(cross(q, e, 1), [3 2 4 1]); byQ = permute(cross(e, p, 1), [3 2 4 1]);
                    D(k, :, :, :) = byP .* permute(d.Start, [3 2 1]) + byQ .* permute(d.End, [3 2 1]);
                end
                r = [r; distances(:)];
                if wants, J = [J; reshape(D, 2 * d.Lines, [])]; end
            end
            r = d.Roots .* r;
            if wants, J = d.Roots .* J; end
        end

        function f = linearFamily(rows, columns, hasTranslation)
            %LINEARFAMILY Matrices [L t; 0 1], where t is 0 for a linear map.
            free = true(rows, columns);
            free(rows, :) = false;
            free(:, columns) = free(:, columns) & hasTranslation;
            one = eye(rows * columns);
            fixed = zeros(rows, columns); fixed(rows, columns) = 1;
            f = struct('IsProjective', false, 'Count', nnz(free), 'Free', one(:, reshape(free.', [], 1)), 'Fixed', fixed);
        end

        function f = projectiveFamily(rows, columns)
            %PROJECTIVEFAMILY Matrices of norm 1.
            f = struct('IsProjective', true, 'Count', rows * columns - 1, 'Free', [], 'Fixed', zeros(rows, columns));
        end

        function B = basis(family, A)
            %BASIS The directions of the steps from A, for the numbers of the matrix row by row.
            B = family.Free;
            if ~family.IsProjective, return; end
            % An orthonormal basis of the steps that keep the norm: the columns of a reflection.
            v = reshape(A.', [], 1);
            [~, p] = max(abs(v));
            w = v;
            if v(p) < 0, w(p) = w(p) - 1; else, w(p) = w(p) + 1; end
            B = eye(numel(v)) - w * (2 / (w.' * w) * w.');
            B(:, p) = [];
        end

        function A = linearSolution(family, E)
            %LINEARSOLUTION The matrix that solves the linear equations, or [] if they do not determine it.
            A = [];
            S = size(family.Fixed);
            if family.IsProjective
                % Zero rows make the matrix square, so that the last singular vector exists.
                E = [E; zeros(max(size(E, 2) - size(E, 1), 0), size(E, 2))];
                if ~all(isfinite(E(:))), return; end
                [~, T, V] = svd(E, 0);
                s = diag(T);
                if s(family.Count) > 1e-12 * s(1), A = reshape(V(:, end), S(2), S(1)).'; end
            else
                fixed = reshape(family.Fixed.', [], 1);
                [x, rank] = nuga.estimation.LeastSquares.minimumNorm(E * family.Free, -E * fixed, 1e-12);
                if rank == family.Count, A = family.Fixed + reshape(family.Free * x, S(2), S(1)).'; end
            end
        end

        function [r, J] = robust(d, r, J, deviation, loss)
            %ROBUST Residuals whose sum of squares is the loss, and their derivatives (for two outputs).
            r = r / deviation;
            wants = nargout > 1;
            if wants, J = J / deviation; end
            if isempty(loss), return; end
            owner = d.Owner.';
            s = accumarray(owner, r .^ 2, [numel(d.Sizes), 1]);
            [weight, cost] = nuga.estimation.ProjectiveMapFit.lossValues(d, s, loss);
            small = s < 1e-14;
            k = sqrt(cost ./ s);
            k(small) = sqrt(weight(small));
            if wants
                % The derivative of k by s is (w s - cost) / (2 k s^2).
                slope = (weight .* s - cost) ./ (k .* s .^ 2);
                slope(small) = 0;
                products = r .* J;
                sums = zeros(numel(s), size(J, 2));
                for i = 1:size(J, 2), sums(:, i) = accumarray(owner, products(:, i), [numel(s), 1]); end
                J = k(owner) .* J + (r .* slope(owner)) .* sums(owner, :);
            end
            r = k(owner) .* r;
        end

        function [weight, cost] = lossValues(d, s, loss)
            %LOSSVALUES The weight and the loss of each object for its squared error s.
            weight = zeros(size(s)); cost = weight;
            for m = unique(d.Sizes)
                k = find(d.Sizes == m);
                for i = k(:).'
                    weight(i) = loss.weight(s(i), m);
                    cost(i) = loss.cost(s(i), m);
                end
            end
        end

        function [A, C, weights, sigma, steps, converged] = estimate(d, family, o, deviation)
            %ESTIMATE The matrix, its covariance, the weights, the standard deviation, the number of steps and the success.
            P = @nuga.estimation.ProjectiveMapFit.residuals;
            loss = o.Loss; owner = d.Owner.'; objects = numel(d.Sizes);
            if d.Count < family.Count
                error('nuga:ValueError', 'The map has %d unknown numbers, but the data have only %d.', family.Count, d.Count);
            end
            if ~all(isfinite([d.X(:); d.U(:); d.First(:); d.Second(:); d.Start(:); d.End(:)]))
                error('nuga:ValueError', 'The data must be finite.');
            end
            E = nuga.estimation.ProjectiveMapFit.equations(d);
            units = ones(objects, 1);
            for m = unique(d.Sizes), units(d.Sizes == m) = sqrt(nuga.filtering.Consistency.chiSquaredQuantile(0.5, m)); end
            redundancy = d.Count - family.Count;

            A = nuga.estimation.ProjectiveMapFit.linearSolution(family, E);
            if ~isempty(loss)
                % Small sets of objects, of which some have no wrong measurement. The numbers are the same in every language.
                quality = Inf; first = A; A = [];
                if ~isempty(first), consider(first); end
                k = 0;
                for start = 1:o.StartCount
                    chosen = []; numbers = 0;
                    while numbers < family.Count
                        k = k + 1;
                        turn = k * k * 0.6180339887498949;
                        i = floor(objects * (turn - floor(turn))) + 1;
                        if ~any(chosen == i), chosen(end + 1) = i; numbers = numbers + d.Sizes(i); end %#ok<AGROW>
                    end
                    candidate = nuga.estimation.ProjectiveMapFit.linearSolution(family, E(ismember(owner, chosen), :));
                    if ~isempty(candidate), consider(candidate); end
                end
            end
            unknown = 'The data do not determine the map, for example because the points lie in a plane or on a line.';
            if isempty(A), error('nuga:ValueError', unknown); end

            if isempty(loss) || ~isempty(deviation)
                sigma = 1; if ~isempty(loss), sigma = deviation; end
                result = minimize(A, sigma);
                steps = result.Iterations;
            else
                sigma = medianDeviation(P(d, A)); steps = 0;
                for pass = 1:20
                    result = minimize(A, sigma);
                    A = result.State; last = sigma; steps = steps + result.Iterations;
                    sigma = medianDeviation(P(d, A));
                    if abs(sigma - last) <= 1e-6 * last, break; end
                end
            end
            A = result.State; converged = result.IsConverged;
            [r, J] = P(d, A);
            if ~isempty(deviation)
                sigma = deviation;
            elseif isempty(loss)
                sigma = NaN;
                if redundancy > 0, sigma = sqrt(sum(r .^ 2) / redundancy); end
            end
            weights = ones(objects, 1);
            if ~isempty(loss), weights = nuga.estimation.ProjectiveMapFit.lossValues(d, squares(r) / sigma ^ 2, loss); end
            B = nuga.estimation.ProjectiveMapFit.basis(family, A);
            [~, s, V] = nuga.filtering.Support.thinSvd(sqrt(weights(owner)) .* (J * B));
            if ~(s(end) > 1e-11 * s(1)), error('nuga:ValueError', unknown); end
            if redundancy <= 0 && isempty(deviation), sigma = NaN; end
            root = B * (V .* (sigma ./ s.'));
            C = root * root.';

            function consider(candidate)
                %CONSIDER Keep the matrix if it is better than the best one so far.
                errors = P(d, candidate);
                if ~all(isfinite(errors))
                    q = Inf;
                elseif isempty(deviation)
                    q = medianDeviation(errors);
                else
                    [~, costs] = nuga.estimation.ProjectiveMapFit.lossValues(d, squares(errors) / deviation ^ 2, loss);
                    q = sum(costs);
                end
                if isempty(A) || q < quality, quality = q; A = candidate; end
            end

            function sums = squares(errors)
                %SQUARES The squared length of the residuals of each object.
                sums = accumarray(owner, errors .^ 2, [objects, 1]);
            end

            function v = medianDeviation(errors)
                %MEDIANDEVIATION The standard deviation that explains the median of the errors.
                %   Up to half of the data cannot spoil it.
                v = max(median(sqrt(squares(errors)) ./ units) * sqrt(d.Count / max(redundancy, 1)), 1e-12);
            end

            function best = minimize(from, unit)
                %MINIMIZE The method of Levenberg and Marquardt for a given standard deviation.
                S = size(family.Fixed);
                best = nuga.estimation.LeastSquares.solve(@evaluate, @move, from, 'MaxIterations', o.MaxIterations, ...
                    'Tolerance', o.Tolerance, 'Size', sqrt(d.Count) / unit);

                function [e, G] = evaluate(X)
                    if nargout < 2
                        e = nuga.estimation.ProjectiveMapFit.robust(d, P(d, X), [], unit, loss);
                    else
                        [e, G] = P(d, X);
                        G = G * nuga.estimation.ProjectiveMapFit.basis(family, X);
                        [e, G] = nuga.estimation.ProjectiveMapFit.robust(d, e, G, unit, loss);
                    end
                end

                function X = move(X, step)
                    X = X + reshape(nuga.estimation.ProjectiveMapFit.basis(family, X) * step, S(2), S(1)).';
                    if family.IsProjective, X = X / norm(X, 'fro'); end
                end
            end
        end

        function result = solve(d, family, o, build, keep)
            %SOLVE The fit in the original coordinates.
            deviation = o.StandardDeviation;
            if ~isempty(deviation) && ~(deviation > 0), error('nuga:ValueError', 'The standard deviation must be positive.'); end
            [A, C, weights, sigma, steps, converged] = nuga.estimation.ProjectiveMapFit.estimate(d, family, o, deviation * d.Scale);
            back = inv(d.ToTarget);
            if family.IsProjective && sum(sign(A(end, :) * [d.X, d.Start, d.End])) < 0, A = -A; end
            matrix = back * A * d.ToSource;
            turn = kron(back, d.ToSource.');
            if family.IsProjective
                s = norm(matrix, 'fro');
                matrix = matrix / s;
                v = reshape(matrix.', [], 1);
                turn = (eye(numel(v)) - v * v.') * turn / s;
            end
            C = turn * C * turn.';
            C = 0.5 * (C + C.');
            r = nuga.estimation.ProjectiveMapFit.residuals(d, A) ./ (d.Roots * d.Scale);
            numbers = d.Points * (d.Rows - 1);
            result = nuga.estimation.MapFitResult(build(matrix), C(keep, keep), reshape(r(1:numbers), d.Rows - 1, d.Points), ...
                reshape(r(numbers + 1:end), 2, d.Lines), weights, sigma / d.Scale, converged, steps);
        end
    end
end

function T = normalization(X, isCentered)
%NORMALIZATION The matrix that moves the centre of the points to 0 and gives them the size 1.
n = size(X, 1);
center = zeros(n, 1);
if isCentered, center = mean(X, 2); end
s = sqrt(mean(sum((X - center) .^ 2, 1)) / n);
if ~(s > 0 && isfinite(s)), error('nuga:ValueError', 'The data must be finite, and they must not all be the same point.'); end
T = [eye(n) / s, -center / s; zeros(1, n), 1];
end
