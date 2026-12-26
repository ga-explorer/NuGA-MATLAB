classdef PoseSymmetry
    %POSESYMMETRY The symmetry of the error of a pose that is measured with a set of points.
    %   s = nuga.filtering.PoseSymmetry(states, markers)
    %   s = nuga.filtering.PoseSymmetry(states, markers, kinds, tolerance)
    %     Center       the fixed point of the symmetries: the mean of the markers, or the origin for a group without translations
    %     Rotations    n x n x K array with the orthogonal matrices that map the markers to themselves
    %     ToCenter     the matrix of the change of coordinates to the velocity of the point Center
    %     Modes        the nuga.symmetry.ModeDecomposition of the coordinates at the centre
    %     Pattern      true for the entries of a covariance at the centre that can be different from zero
    %     centerCovariance(P)   the covariance of the coordinates at the centre
    %     defect(P)             the largest entry of a covariance at the centre that does not have the symmetry, relative to its largest
    %     average(P)            the nearest covariance at the centre with the symmetry, in the coordinates of the states
    %     markerSymmetries      (static)
    %
    %   An isometry that maps the set of points to itself acts on the velocities of the body. If the errors of the points are equal in
    %   all directions, then the information of the measurement commutes with this action. So entries of the covariance are zero, and
    %   others are equal, for every size of the errors and every pose.
    %
    %   states is a nuga.filtering.MotorStates. For a pose with the error on the body side, the columns of markers are points of the
    %   body in its own coordinates, which a fixed sensor measures. For the world side, they are fixed points in the coordinates of the
    %   world, which a sensor on the body measures. kinds are numbers. Give points with different variances different ones.
    %
    %   Example: a square of markers does not mix the errors of the position and of the angles
    %     s = nuga.filtering.MotorStates(nuga.geometry.PGaGeometricSpace.create(3));
    %     y = nuga.filtering.PoseSymmetry(s, [1 0 -1 0; 0 1 0 -1; 0 0 0 0]);
    %     y.Pattern
    %
    %   See also nuga.filtering.MotorMeasurements, nuga.symmetry.ModeDecomposition.

    properties (SetAccess = private)
        States
        Center
        Rotations
        ToCenter
        Modes
        Pattern
    end

    methods
        function obj = PoseSymmetry(states, markers, kinds, tolerance)
            if nargin == 0, return; end
            if nargin < 3, kinds = []; end
            if nargin < 4, tolerance = 1e-9; end
            f = states.Fields; d = states.Dimension; n = states.N;
            if size(markers, 1) ~= n, error('nuga:ValueError', 'The markers have the wrong dimension.'); end
            obj.States = states;
            obj.Center = zeros(n, 1);
            obj.ToCenter = eye(d);
            W = reshape(f.Angular, n * n, d);
            if any(f.Linear(:))
                obj.Center = mean(markers, 2);
                velocity = reshape(obj.Center.' * reshape(permute(f.Angular, [2 1 3]), n, []), n, d) + obj.Center * f.Scale;
                obj.ToCenter = eye(d) + f.Linear.' * velocity;
            end
            obj.Rotations = obj.markerSymmetries(markers - obj.Center, kinds, tolerance);
            actions = cell(1, size(obj.Rotations, 3));
            for k = 1:numel(actions)
                R = obj.Rotations(:, :, k);
                actions{k} = f.Linear.' * R * f.Linear + 0.5 * W.' * kron(R, R) * W + f.Scale.' * f.Scale;
            end
            obj.Modes = nuga.symmetry.ModeDecomposition( ...
                nuga.symmetry.FiniteMatrixGroup(sprintf('symmetry of %d markers', size(markers, 2)), fewGenerators(actions)));
            A = nuga.symmetry.ModeDecomposition.scattered(d, 1);
            obj.Pattern = abs(obj.Modes.Group.average(A + A.')) > 1e-9;
        end

        function P = centerCovariance(obj, covariance)
            %CENTERCOVARIANCE The covariance of the coordinates at the centre.
            P = nuga.filtering.Covariance.of(covariance, obj.States.Dimension).map(obj.ToCenter);
        end

        function d = defect(obj, covariance)
            %DEFECT The largest entry of a covariance at the centre that does not have the symmetry, relative to its largest entry.
            d = obj.Modes.defect(obj.centerCovariance(covariance).matrix());
        end

        function P = average(obj, covariance)
            %AVERAGE The nearest covariance at the centre with the symmetry, in the coordinates of the states.
            P = nuga.filtering.CovarianceSymmetry.average(obj.centerCovariance(covariance), obj.Modes.Group).map(inv(obj.ToCenter));
        end
    end

    methods (Static)
        function R = markerSymmetries(markers, kinds, tolerance)
            %MARKERSYMMETRIES The orthogonal matrices, also with reflections, that map a set of points to itself, an n x n x K array.
            %   R = nuga.filtering.PoseSymmetry.markerSymmetries(markers, kinds, tolerance)
            %
            %   The points are the columns of markers. The matrices leave the origin where it is, so subtract the centre of the points
            %   first. kinds are numbers, and only points with the same number can change places. The tolerance is 1e-9 if it is not
            %   given, relative to the largest distance from the origin.
            %
            %   If the points do not span the space, the matrices also act on the directions that are orthogonal to all points. There,
            %   the result contains the signed permutations of an orthonormal basis, which have the same invariant matrices as all
            %   rotations.
            [n, count] = size(markers);
            if nargin < 2 || isempty(kinds), kinds = zeros(1, count); end
            if nargin < 3, tolerance = 1e-9; end
            if numel(kinds) ~= count, error('nuga:ValueError', 'Each marker needs one label.'); end
            kinds = kinds(:).';
            lengths = sqrt(sum(markers .^ 2, 1));
            limit = tolerance * max(lengths);
            % Points that span the same space as all points. The ones with the fewest possible images come first.
            images = arrayfun(@(i) find(kinds == kinds(i) & abs(lengths - lengths(i)) <= limit), 1:count, 'UniformOutput', false);
            [~, order] = sort(cellfun(@numel, images));
            chosen = []; basis = zeros(n, 0);
            for i = order
                rest = markers(:, i) - basis * (basis.' * markers(:, i));
                if norm(rest) > max(1e-6 * lengths(i), limit)
                    chosen(end + 1) = i; basis(:, end + 1) = rest / norm(rest); %#ok<AGROW>
                end
            end
            U = nuga.filtering.Support.fullSvd(basis);
            turns = signedPermutations(U(:, size(basis, 2) + 1:end));
            % All ways to map the chosen points to points with the same distances from each other
            gram = markers.' * markers;
            targets = zeros(1, 0);
            for k = 1:numel(chosen)
                next = zeros(0, k);
                for r = 1:size(targets, 1)
                    for j = images{chosen(k)}
                        if all(abs(gram(chosen(k), chosen(1:k - 1)) - gram(j, targets(r, :))) <= 2 * limit * max(lengths))
                            next(end + 1, :) = [targets(r, :), j]; %#ok<AGROW>
                        end
                    end
                end
                targets = next;
            end
            R = zeros(n, n, 0);
            for r = 1:size(targets, 1)
                T = zeros(n);
                if ~isempty(chosen)
                    % The orthogonal matrix that maps the chosen points to their images.
                    [U, ~, V] = svd(markers(:, targets(r, :)) * pinv(markers(:, chosen)));
                    T = U(:, 1:numel(chosen)) * V(:, 1:numel(chosen)).';
                end
                moved = T * markers;
                isSymmetry = true;
                for i = 1:count
                    [distance, j] = min(sqrt(sum((markers - moved(:, i)) .^ 2, 1)));
                    isSymmetry = isSymmetry && distance <= 10 * limit && kinds(i) == kinds(j);
                end
                if isSymmetry, R = cat(3, R, T + turns); end
            end
        end
    end
end

function T = signedPermutations(across)
%SIGNEDPERMUTATIONS The signed permutations of the orthonormal columns of a matrix, and zero on the other directions.
[n, k] = size(across);
if k == 0, T = zeros(n); return; end
orders = perms(1:k);
T = zeros(n, n, 0);
for r = 1:size(orders, 1)
    for b = 0:2 ^ k - 1
        signs = 1 - 2 * mod(floor(b ./ 2 .^ (0:k - 1)), 2);
        T(:, :, end + 1) = (across(:, orders(r, :)) .* signs) * across.'; %#ok<AGROW>
    end
end
end

function list = fewGenerators(matrices)
%FEWGENERATORS Some of the matrices of a finite group that generate all of it.
key = @(m) reshape(round(m * 1e6) / 1e6 + 0, 1, []);
list = {};
known = key(eye(size(matrices{1})));
for k = 1:numel(matrices)
    if ismember(key(matrices{k}), known, 'rows'), continue; end
    list{end + 1} = matrices{k}; %#ok<AGROW>
    g = nuga.symmetry.FiniteMatrixGroup('', list);
    known = round(reshape(g.Elements, [], g.Order).' * 1e6) / 1e6 + 0;
end
if isempty(list), list = {eye(size(matrices{1}))}; end
end
