classdef PGaProjectiveMap < handle
    %PGAPROJECTIVEMAP A map of points between two Euclidean spaces that takes flats to flats, such as a camera.
    %   f = nuga.geometry.PGaProjectiveMap(inputSpace, outputSpace, A)
    %   f = pga.affineMap(L, t), pga.homography(H), pga.pinholeCamera(K, R, t), pga.motorMap(motor)
    %
    %     mapPoints depths mapFlat mapDualFlat pullBackFlat pullBackDualFlat center
    %     linearPart cameraParameters tryToMotor interpolate compose (g * f) inverse
    %
    %   The matrix A maps the homogeneous coordinates (x, 1) of a point. A rigid motion is also a motor, which is the better
    %   choice for it. Affine maps, homographies and cameras are not versors, so they are outermorphisms here.
    %
    %   PGA has two forms of a flat. In the main form the vectors are planes, and mapFlat maps the blades of point, line,
    %   hyperPlane and flat. In the dual form the vectors are points, and mapDualFlat maps the blades of dualPoint, dualLine,
    %   dualHyperPlane and dualFlat. Both keep the join of flats. The weight of an image point is multiplied by its homogeneous
    %   coordinate, which is the depth for a camera.
    %
    %   Example
    %     pga = nuga.geometry.PGaGeometricSpace.create(3);
    %     camera = pga.pinholeCamera([800 0 320; 0 800 240; 0 0 1]);
    %     camera.mapPoints([1; 0; 5])                               % [480; 240]
    %     line = camera.mapFlat(pga.line([0; 1; 5], [1; 0; 1]));    % the line in the image
    %
    %   See also nuga.geometry.PGaGeometricSpace, nuga.outermorphisms.Outermorphism, nuga.estimation.ProjectiveMapFit.

    properties (SetAccess = private)
        InputSpace          % nuga.geometry.PGaGeometricSpace
        OutputSpace         % nuga.geometry.PGaGeometricSpace
        Outermorphism       % the map of the dual form, whose vectors are homogeneous points
    end

    properties (Dependent)
        Matrix              % the matrix A
        IsAffine            % true if finite points have finite images
    end

    methods
        function obj = PGaProjectiveMap(inputSpace, outputSpace, matrix)
            %PGAPROJECTIVEMAP PGaProjectiveMap(inputSpace, outputSpace, matrix).
            if nargin == 0, return; end
            obj.InputSpace = inputSpace;
            obj.OutputSpace = outputSpace;
            obj.Outermorphism = nuga.outermorphisms.Outermorphism.fromMatrix(inputSpace.GalileanSpaceBase, matrix, outputSpace.GalileanSpaceBase);
        end

        function a = get.Matrix(obj), a = obj.Outermorphism.Matrix; end

        function tf = get.IsAffine(obj)
            last = obj.Matrix(end, :);
            tf = all(last(1:end - 1) == 0) && last(end) ~= 0;
        end

        % ----------------------------------------------------------------- points

        function Y = mapPoints(obj, X)
            %MAPPOINTS The images of points, which are the columns of a matrix.
            h = obj.homogeneousImages(X);
            if any(abs(h(end, :)) <= obj.InputSpace.Tolerances.Zero * sqrt(sum(h .^ 2, 1)))
                error('nuga:ValueError', 'The image of a point lies at infinity.');
            end
            Y = h(1:end - 1, :) ./ h(end, :);
        end

        function d = depths(obj, X)
            %DEPTHS The last homogeneous coordinate of the image of each point. A camera sees a point if its depth is positive.
            h = obj.homogeneousImages(X);
            d = h(end, :);
        end

        % ------------------------------------------------------------------ flats

        function y = mapFlat(obj, flat)
            %MAPFLAT The image of a point, line or other flat in the main form, where vectors are planes.
            y = obj.Outermorphism.map(flat.hodgeDual());
            if isZeroBlade(y), y = obj.OutputSpace.GalileanSpaceBase.scalarZero(); else, y = y.hodgeUndual(); end
        end

        function y = mapDualFlat(obj, dualFlat)
            %MAPDUALFLAT The image of a flat in the dual form, where vectors are points.
            y = obj.Outermorphism.map(dualFlat);
        end

        function y = pullBackFlat(obj, flat)
            %PULLBACKFLAT All points whose image lies in a flat, in the main form.
            %   This is the line of sight of an image point, or the plane of an image line.
            y = obj.Outermorphism.transpose().map(flat);
        end

        function y = pullBackDualFlat(obj, dualFlat)
            %PULLBACKDUALFLAT All points whose image lies in a flat, in the dual form.
            y = obj.Outermorphism.transpose().map(dualFlat.hodgeUndual());
            if isZeroBlade(y), y = obj.InputSpace.GalileanSpaceBase.scalarZero(); else, y = y.hodgeDual(); end
        end

        function c = center(obj)
            %CENTER The centre of a camera, which is the only point without an image.
            kernel = obj.Outermorphism.kernel();
            if kernel.SubspaceDimensions ~= 1, error('nuga:ValueError', 'Only a camera has a centre.'); end
            c = kernel.BasisMatrix(:, 1);
            if abs(c(end)) <= obj.InputSpace.Tolerances.Zero
                error('nuga:ValueError', 'The centre lies at infinity, so this is a parallel projection.');
            end
            c = c(1:end - 1) / c(end);
        end

        % ------------------------------------------------------------------ parts

        function f = linearPart(obj)
            %LINEARPART The matrix L of an affine map x -> L x + t, as an outermorphism between the Euclidean spaces.
            %   Its stretches, polar decomposition and pseudoinverse exist, but not those of the whole map, because the metric of
            %   PGA is degenerate.
            if ~obj.IsAffine, error('nuga:ValueError', 'Only an affine map has a linear part.'); end
            A = obj.Matrix;
            f = nuga.outermorphisms.Outermorphism.fromMatrix(obj.InputSpace.EuclideanSpaceBase, A(1:end - 1, 1:end - 1) / A(end, end), ...
                obj.OutputSpace.EuclideanSpaceBase);
        end

        function c = cameraParameters(obj)
            %CAMERAPARAMETERS The parts of a camera (u, 1) ~ K (R x + t), for example of a fitted one, as a struct.
            %   Calibration is the upper triangular matrix K, with a positive diagonal and the last number 1. Rotation is the
            %   orthogonal matrix R, whose determinant is 1 for a camera of the three-dimensional space. Translation is t.
            P = obj.Matrix;
            n = size(P, 1);
            if size(P, 2) ~= n + 1, error('nuga:ValueError', 'Only a camera has a calibration.'); end
            P = P / norm(P, 'fro');
            if mod(n, 2) == 1 && det(P(:, 1:n)) < 0, P = -P; end
            % The factorization M = K R comes from the QR factorization of the matrix with the opposite order of rows and columns.
            [Q, T] = qr(P(n:-1:1, 1:n).');
            K = T.'; K = K(n:-1:1, n:-1:1);
            R = Q.'; R = R(n:-1:1, :);
            signs = ones(n, 1);
            signs(diag(K) < 0) = -1;
            K = K .* signs.'; R = signs .* R;
            if min(diag(K)) <= obj.InputSpace.Tolerances.Rank * max(abs(K(:)))
                error('nuga:ValueError', 'This camera is a parallel projection, which has no calibration matrix.');
            end
            c = struct('Calibration', K / K(end, end), 'Rotation', R, 'Translation', K \ P(:, n + 1));
        end

        function s = tryToMotor(obj)
            %TRYTOMOTOR The versor with the same effect on points, or [] if the map is not a rigid motion or reflection.
            s = [];
            A = obj.Matrix;
            if ~obj.IsAffine || size(A, 1) ~= size(A, 2), return; end
            linear = obj.linearPart();
            if ~linear.isIsometry(), return; end
            t = A(1:end - 1, end) / A(end, end);
            s = obj.OutputSpace.translation(t).compose(obj.OutputSpace.euclideanRotation(linear.Matrix));
        end

        function h = interpolate(obj, other, t)
            %INTERPOLATE The affine map between this one at t = 0 and another one at t = 1.
            %   See nuga.outermorphisms.Outermorphism.interpolate.
            if ~(obj.IsAffine && other.IsAffine)
                error('nuga:ValueError', 'Only affine maps can be interpolated, because the matrix of a homography has no fixed factor.');
            end
            f = obj.with(obj.Matrix / obj.Matrix(end, end));
            g = other.with(other.Matrix / other.Matrix(end, end));
            A = f.Outermorphism.interpolate(g.Outermorphism, t).Matrix;
            A(end, :) = [zeros(1, size(A, 2) - 1), 1];
            h = obj.with(A);
        end

        % ------------------------------------------------------------- operations

        function h = compose(obj, first)
            %COMPOSE The map "first the map first, then this one".
            if size(first.Matrix, 1) ~= size(obj.Matrix, 2)
                error('nuga:ValueError', 'The output space of the first map must be the input space of the second one.');
            end
            h = nuga.geometry.PGaProjectiveMap(first.InputSpace, obj.OutputSpace, obj.Matrix * first.Matrix);
        end

        function h = mtimes(g, f)
            %MTIMES g * f is the composition "first f, then g".
            if ~isa(g, 'nuga.geometry.PGaProjectiveMap') || ~isa(f, 'nuga.geometry.PGaProjectiveMap')
                error('nuga:TypeError', 'Only two projective maps can be composed.');
            end
            h = g.compose(f);
        end

        function g = inverse(obj)
            %INVERSE The inverse map. It is an error if there is none.
            g = nuga.geometry.PGaProjectiveMap(obj.OutputSpace, obj.InputSpace, obj.Outermorphism.inverse().Matrix);
        end

        function s = toString(obj)
            %TOSTRING The dimensions of the spaces.
            s = sprintf('nuga.geometry.PGaProjectiveMap(%d -> %d)', size(obj.Matrix, 2) - 1, size(obj.Matrix, 1) - 1);
        end

        function disp(obj)
            %DISP The text of toString and the matrix.
            if ~isscalar(obj) || isempty(obj.InputSpace), fprintf('  %s array or object without data\n', class(obj)); return; end
            fprintf('  %s\n', obj.toString());
            disp(obj.Matrix);
        end
    end

    methods (Static, Hidden)
        function A = affineMatrix(n, linear, translation, rows)
            %AFFINEMATRIX The matrix [L t; 0 1]. L, t and the number of rows of L can be [].
            if isempty(linear), linear = eye(n); end
            if size(linear, 2) ~= n || (~isempty(rows) && size(linear, 1) ~= rows)
                error('nuga:ValueError', 'The linear part must have one column for each input dimension and one row for each output dimension.');
            end
            if isempty(translation), translation = zeros(size(linear, 1), 1); end
            A = [double(linear), nuga.geometry.Vectors.vec(translation, size(linear, 1)); zeros(1, n), 1];
        end
    end

    methods (Access = private)
        function f = with(obj, matrix), f = nuga.geometry.PGaProjectiveMap(obj.InputSpace, obj.OutputSpace, matrix); end

        function h = homogeneousImages(obj, X)
            n = size(obj.Matrix, 2) - 1;
            if size(X, 1) ~= n, error('nuga:ValueError', 'Expected points as columns of %d numbers.', n); end
            h = obj.Matrix(:, 1:n) * double(X) + obj.Matrix(:, n + 1);
        end
    end
end

function tf = isZeroBlade(blade)
%ISZEROBLADE True for the zero blade, also as the value of a tangent.
if isa(blade, 'nuga.calculus.SubspaceTangent'), blade = blade.Value; end
tf = blade.isZero();
end
