classdef Quaternion
    %QUATERNION Quaternions as rotors of 3-D space; one object holds any number of quaternions.
    %   q = nuga.linalg.Quaternion(w, x, y, z) is w + x i + y j + z k. The arguments are
    %   scalars or rows of N numbers. q = nuga.linalg.Quaternion(C) takes a 4 x N matrix with
    %   the columns [w; x; y; z]. All methods work on the N quaternions at once, and an object
    %   with one quaternion combines with an object of N quaternions.
    %
    %   Convention (that of NuGA.NET and NuGApy). The rotation by the angle t about the unit
    %   axis n, by the right-hand rule, is
    %
    %       q = cos(t/2) - sin(t/2) * (n1 i + n2 j + n3 k)
    %
    %   The imaginary part is the bivector part of a geometric-algebra rotor. It is the
    %   conjugate of the convention of most graphics libraries and of the MATLAB class
    %   quaternion, for which conjugate(q) is the right value to pass. With this convention the
    %   product a * b rotates by a first and then by b, as a.then(b) says in words.
    %
    %   The methods of nuga.geometry that take a plain 4 x 1 vector [w; x; y; z] read it as
    %   cos(t/2) + sin(t/2) * n. They also accept a Quaternion object and convert it.
    %
    %   Creation (static)
    %     identity, zero, fromScalarVector, fromAxisAngle, fromRotationVector, fromMatrix,
    %     fromYawPitchRoll, between
    %   Components
    %     W, X, Y, Z, Vector, Count, Norm, toArray, at
    %   Arithmetic
    %     + - * / and unary minus, conjugate, inverse, normalized, dot, isNear, isSameRotation
    %   Rotations
    %     rotate, toMatrix, then, angleAndAxis, toRotationVector, lerp, slerp, toMultivector
    %
    %   Example: turn one vector by 91 angles at once
    %     q = nuga.linalg.Quaternion.fromAxisAngle([0; 0; 1], linspace(0, pi/2, 91));
    %     path = q.rotate([1; 0; 0]);            % 3 x 91
    %
    %   Example: compose two rotations
    %     a = nuga.linalg.Quaternion.fromAxisAngle([1; 0; 0], 0.3);
    %     b = nuga.linalg.Quaternion.fromAxisAngle([0; 1; 0], 0.7);
    %     norm(a.then(b).toMatrix() - b.toMatrix() * a.toMatrix())     % about 1e-16
    %
    %   See also nuga.linalg.DualQuaternion, nuga.algebra.GeometricAlgebra.

    properties (SetAccess = immutable)
        Components = zeros(4, 0)    % 4 x N matrix with the rows w, x, y, z
    end

    properties (Constant)
        DEFAULT_TOLERANCE = 1e-12   % default tolerance of isNear and isSameRotation
    end

    properties (Dependent)
        W       % real parts, 1 x N
        X       % coefficients of i, 1 x N
        Y       % coefficients of j, 1 x N
        Z       % coefficients of k, 1 x N
        Vector  % imaginary parts [x; y; z], 3 x N
        Count   % number N of quaternions
        Norm    % Euclidean lengths of the four components, 1 x N
    end

    % ============================================================================= creation
    methods
        function obj = Quaternion(w, x, y, z)
            %QUATERNION Quaternion(w, x, y, z), Quaternion(w) for real quaternions, or Quaternion(C) with C 4 x N.
            if nargin == 0
                return;
            end
            if nargin == 1
                w = double(w);
                if size(w, 1) == 4
                    obj.Components = w;
                    return;
                elseif size(w, 1) ~= 1
                    error('nuga:ValueError', 'The components must be a 4 x N matrix.');
                end
                obj.Components = [w; zeros(3, numel(w))];
                return;
            end
            if nargin < 3, y = 0.0; end
            if nargin < 4, z = 0.0; end
            count = max([numel(w), numel(x), numel(y), numel(z)]);
            obj.Components = zeros(4, count) + [double(w(:).') + zeros(1, count); double(x(:).') + zeros(1, count); ...
                double(y(:).') + zeros(1, count); double(z(:).') + zeros(1, count)];
        end
    end

    methods (Static)
        function q = identity()
            %IDENTITY The quaternion 1 (no rotation).
            q = nuga.linalg.Quaternion([1; 0; 0; 0]);
        end

        function q = zero()
            %ZERO The quaternion 0.
            q = nuga.linalg.Quaternion([0; 0; 0; 0]);
        end

        function q = fromScalarVector(scalar, vector)
            %FROMSCALARVECTOR scalar + v1 i + v2 j + v3 k; scalar is 1 x N and vector 3 x N (or one of them single).
            vector = nuga.linalg.Quaternion.vectors3(vector);
            scalar = double(scalar(:).');
            count = max(numel(scalar), size(vector, 2));
            q = nuga.linalg.Quaternion([scalar + zeros(1, count); vector + zeros(3, count)]);
        end

        function q = fromAxisAngle(axis, angle)
            %FROMAXISANGLE Right-handed rotations by angle (radians, 1 x N) about axis (3 x 1 or 3 x N).
            half = 0.5 * double(angle(:).');
            q = nuga.linalg.Quaternion.fromScalarVector(cos(half), ...
                -sin(half) .* nuga.linalg.Quaternion.unit3(axis, 'axis'));
        end

        function q = fromRotationVector(vector)
            %FROMROTATIONVECTOR The rotations about the columns of vector by their lengths in radians.
            vector = nuga.linalg.Quaternion.vectors3(vector);
            half = 0.5 * nuga.linalg.Quaternion.columnNorm(vector);
            sinc = ones(size(half));
            k = half ~= 0.0;
            sinc(k) = sin(half(k)) ./ half(k);
            q = nuga.linalg.Quaternion.fromScalarVector(cos(half), -0.5 * sinc .* vector);
        end

        function q = fromMatrix(m)
            %FROMMATRIX Quaternions of 3 x 3 x N rotation matrices (Shepperd's method), with the sign that makes w >= 0.
            m = double(m);
            if size(m, 1) ~= 3 || size(m, 2) ~= 3
                error('nuga:ValueError', 'A 3 x 3 matrix is required.');
            end
            count = size(m, 3);
            m = reshape(m, 9, count);               % column-major: m(i, j) is row i + 3 (j - 1)
            t = m(1, :) + m(5, :) + m(9, :);
            [~, largest] = max([t; m(1, :); m(5, :); m(9, :)], [], 1);
            c = zeros(4, count);
            k = largest == 1;                       % the trace is the largest: divide by w
            c(:, k) = [1 + t(k); m(8, k) - m(6, k); m(3, k) - m(7, k); m(4, k) - m(2, k)];
            for i = 1:3                             % the diagonal entry i is the largest
                k = largest == i + 1;
                j = mod(i, 3) + 1;
                l = mod(i + 1, 3) + 1;
                at = @(r, s) m(r + 3 * (s - 1), k);
                c(1, k) = at(j, l) - at(l, j);
                c(1 + i, k) = 1 + at(i, i) - at(j, j) - at(l, l);
                c(1 + j, k) = at(i, j) + at(j, i);
                c(1 + l, k) = at(i, l) + at(l, i);
            end
            c = c ./ nuga.linalg.Quaternion.columnNorm(c);
            flip_ = c(1, :) < 0;
            c(:, flip_) = -c(:, flip_);
            q = nuga.linalg.Quaternion(c);
        end

        function q = fromYawPitchRoll(yaw, pitch, roll)
            %FROMYAWPITCHROLL Roll about z first, then pitch about x, then yaw about y (radians).
            about = @nuga.linalg.Quaternion.fromAxisAngle;
            q = about([0; 0; 1], roll).then(about([1; 0; 0], pitch), about([0; 1; 0], yaw));
        end

        function q = between(source, target)
            %BETWEEN The shortest rotations that take the directions of source to those of target (3 x N).
            %   Opposite vectors are rotated by a half turn about an axis orthogonal to source.
            a = nuga.linalg.Quaternion.unit3(source, 'source vector');
            b = nuga.linalg.Quaternion.unit3(target, 'target vector');
            count = max(size(a, 2), size(b, 2));
            a = a + zeros(3, count);
            b = b + zeros(3, count);
            % The half angle comes from the two diagonals of the rhombus of a and b: this is accurate
            % for nearly equal and for nearly opposite vectors.
            sumNorm = nuga.linalg.Quaternion.columnNorm(a + b);
            differenceNorm = nuga.linalg.Quaternion.columnNorm(b - a);
            other = b - a;
            k = sumNorm < differenceNorm;
            other(:, k) = b(:, k) + a(:, k);
            n = nuga.linalg.Quaternion.cross3(a, other);
            length_ = nuga.linalg.Quaternion.columnNorm(n);
            for j = find(length_ == 0)              % equal or opposite: any axis orthogonal to a
                [~, i] = min(abs(a(:, j)));
                e = zeros(3, 1);
                e(i) = 1.0;
                n(:, j) = nuga.linalg.Quaternion.cross3(a(:, j), e);
                length_(j) = norm(n(:, j));
            end
            q = nuga.linalg.Quaternion([sumNorm; -differenceNorm .* n ./ length_] ./ hypot(sumNorm, differenceNorm));
        end
    end

    % =========================================================================== components
    methods
        function v = get.W(obj), v = obj.Components(1, :); end
        function v = get.X(obj), v = obj.Components(2, :); end
        function v = get.Y(obj), v = obj.Components(3, :); end
        function v = get.Z(obj), v = obj.Components(4, :); end
        function v = get.Vector(obj), v = obj.Components(2:4, :); end
        function n = get.Count(obj), n = size(obj.Components, 2); end
        function n = get.Norm(obj), n = nuga.linalg.Quaternion.columnNorm(obj.Components); end

        function c = toArray(obj)
            %TOARRAY The 4 x N matrix with the columns [w; x; y; z].
            c = obj.Components;
        end

        function q = at(obj, indices)
            %AT The quaternions with the given (1-based or logical) indices.
            q = nuga.linalg.Quaternion(obj.Components(:, indices));
        end

        function d = dot(a, b)
            %DOT Euclidean inner products of the four components, 1 x N.
            d = sum(a.Components .* b.Components, 1);
        end

        function tf = isNear(a, b, tolerance)
            %ISNEAR True where the distance of the components is at most tolerance (default 1e-12).
            if nargin < 3, tolerance = a.DEFAULT_TOLERANCE; end
            tf = nuga.linalg.Quaternion.columnNorm(a.Components - b.Components) <= tolerance;
        end

        function tf = isSameRotation(a, b, tolerance)
            %ISSAMEROTATION True where both are the same rotation (q and -q are the same rotation).
            if nargin < 3, tolerance = a.DEFAULT_TOLERANCE; end
            a = a.normalized();
            b = b.normalized();
            tf = a.isNear(b, tolerance) | a.isNear(-b, tolerance);
        end
    end

    % =========================================================================== arithmetic
    methods
        function q = uminus(a)
            %UMINUS -a.
            q = nuga.linalg.Quaternion(-a.Components);
        end

        function q = plus(a, b)
            %PLUS a + b.
            q = nuga.linalg.Quaternion(a.Components + b.Components);
        end

        function q = minus(a, b)
            %MINUS a - b.
            q = nuga.linalg.Quaternion(a.Components - b.Components);
        end

        function q = mtimes(a, b)
            %MTIMES Hamilton product of two quaternions, or multiplication by a number or a row of N numbers.
            if ~isa(b, 'nuga.linalg.Quaternion')
                q = nuga.linalg.Quaternion(a.Components .* double(b(:).'));
            elseif ~isa(a, 'nuga.linalg.Quaternion')
                q = nuga.linalg.Quaternion(double(a(:).') .* b.Components);
            else
                p = a.Components;
                r = b.Components;
                q = nuga.linalg.Quaternion([ ...
                    p(1, :) .* r(1, :) - p(2, :) .* r(2, :) - p(3, :) .* r(3, :) - p(4, :) .* r(4, :); ...
                    p(1, :) .* r(2, :) + p(2, :) .* r(1, :) + p(3, :) .* r(4, :) - p(4, :) .* r(3, :); ...
                    p(1, :) .* r(3, :) - p(2, :) .* r(4, :) + p(3, :) .* r(1, :) + p(4, :) .* r(2, :); ...
                    p(1, :) .* r(4, :) + p(2, :) .* r(3, :) - p(3, :) .* r(2, :) + p(4, :) .* r(1, :)]);
            end
        end

        function q = times(a, b)
            %TIMES The same as a * b (the product already works quaternion by quaternion).
            q = mtimes(a, b);
        end

        function q = mrdivide(a, b)
            %MRDIVIDE a * inverse(b), or division by a number or a row of N numbers.
            if isa(b, 'nuga.linalg.Quaternion')
                q = a * b.inverse();
            else
                q = nuga.linalg.Quaternion(a.Components ./ double(b(:).'));
            end
        end

        function q = rdivide(a, b)
            %RDIVIDE The same as a / b.
            q = mrdivide(a, b);
        end

        function q = conjugate(a)
            %CONJUGATE w - x i - y j - z k: the opposite rotation of a unit quaternion.
            q = nuga.linalg.Quaternion([a.Components(1, :); -a.Components(2:4, :)]);
        end

        function q = inverse(a)
            %INVERSE conjugate / norm^2.
            n = a.nonZeroNorm('The zero quaternion has no inverse.');
            q = nuga.linalg.Quaternion([a.Components(1, :); -a.Components(2:4, :)] ./ n ./ n);
        end

        function q = normalized(a)
            %NORMALIZED The quaternions divided by their norms.
            n = a.nonZeroNorm('The zero quaternion cannot be normalized.');
            q = nuga.linalg.Quaternion(a.Components ./ n);
        end
    end

    % ============================================================================ rotations
    methods
        function m = toMatrix(obj)
            %TOMATRIX The 3 x 3 x N rotation matrices (the quaternions need not be normalized).
            q = obj.normalized().Components;
            w = q(1, :); x = q(2, :); y = q(3, :); z = q(4, :);
            m = reshape([1 - 2 * (y .* y + z .* z); 2 * (x .* y - w .* z); 2 * (x .* z + w .* y); ...
                2 * (x .* y + w .* z); 1 - 2 * (x .* x + z .* z); 2 * (y .* z - w .* x); ...
                2 * (x .* z - w .* y); 2 * (y .* z + w .* x); 1 - 2 * (x .* x + y .* y)], 3, 3, []);
        end

        function r = rotate(obj, v)
            %ROTATE Rotate the columns of v (3 x M).
            %   One quaternion rotates all M columns. N quaternions rotate N columns one by one, or
            %   one column in N ways. The result has one column per rotated vector.
            v = nuga.linalg.Quaternion.vectors3(v);
            if obj.Count == 1
                r = obj.toMatrix() * v;
                return;
            end
            if size(v, 2) ~= 1 && size(v, 2) ~= obj.Count
                error('nuga:ValueError', 'The numbers of quaternions and vectors must be equal, or one of them 1.');
            end
            q = obj.normalized().Components;
            u = -q(2:4, :);                         % sin(t/2) * axis
            v = v + zeros(3, obj.Count);
            t = 2.0 * nuga.linalg.Quaternion.cross3(u, v);
            r = v + q(1, :) .* t + nuga.linalg.Quaternion.cross3(u, t);
        end

        function q = then(obj, varargin)
            %THEN This rotation followed by the others in order: q1.then(q2, q3, ...).
            q = obj;
            for k = 1:numel(varargin)
                q = q * varargin{k};
            end
        end

        function [angle, axis] = angleAndAxis(obj)
            %ANGLEANDAXIS Angles in [0, 2 pi) (1 x N) and unit axes (3 x N); the identity has the axis (1, 1, 1)/sqrt(3).
            axis = -obj.Vector;
            s = nuga.linalg.Quaternion.columnNorm(axis);
            angle = 2.0 * atan2(s, obj.W);
            k = s == 0;
            angle(k) = 0.0;
            axis = axis ./ s;
            axis(:, k) = 1.0 / sqrt(3.0);
        end

        function v = toRotationVector(obj)
            %TOROTATIONVECTOR axis * angle in radians (3 x N), for the equivalent rotation by at most pi.
            signs = ones(1, obj.Count);
            signs(obj.W < 0) = -1.0;
            [angle, axis] = nuga.linalg.Quaternion(obj.Components .* signs).angleAndAxis();
            v = angle .* axis;
        end

        function q = lerp(obj, other, t)
            %LERP Normalized linear interpolation along the shorter arc, for a number or a row t in [0, 1].
            t = double(t(:).');
            signs = ones(size(obj.dot(other)));
            signs(obj.dot(other) < 0) = -1.0;
            q = nuga.linalg.Quaternion(obj.Components .* (1 - t) + other.Components .* (signs .* t)).normalized();
        end

        function q = slerp(obj, other, t)
            %SLERP Interpolation of two unit quaternions at constant speed along the shorter arc.
            %   t is a number or a row: q1.slerp(q2, linspace(0, 1, 50)) gives 50 rotations.
            t = double(t(:).');
            c = obj.dot(other);
            signs = ones(size(c));
            signs(c < 0) = -1.0;
            a = obj.Components;
            perpendicular = signs .* other.Components - a;
            perpendicular = perpendicular - a .* sum(a .* perpendicular, 1);
            s = nuga.linalg.Quaternion.columnNorm(perpendicular);
            angle = t .* atan2(s, abs(c));
            direction = perpendicular ./ (s + (s == 0));    % 0 for equal rotations
            q = nuga.linalg.Quaternion(a .* cos(angle) + direction .* sin(angle)).normalized();
        end

        function r = toMultivector(obj, algebra)
            %TOMULTIVECTOR The rotor w + z e12 + x e23 + y e31 of a 3-D Euclidean nuga.algebra.GeometricAlgebra.
            %   For a unit quaternion, R v ~R with this rotor equals rotate(v). Only for one quaternion.
            if nargin < 2 || isempty(algebra)
                algebra = nuga.algebra.GeometricAlgebra.euclidean(3);
            end
            if obj.Count ~= 1
                error('nuga:ValueError', 'One quaternion is required.');
            end
            r = algebra.multivector([0, 3, 6, 5], [obj.W, obj.Z, obj.X, -obj.Y]);
        end

        function s = toString(obj)
            %TOSTRING Text "w + x i + y j + z k", one line per quaternion.
            s = strjoin(arrayfun(@(k) sprintf('%.6g %+.6gi %+.6gj %+.6gk', obj.Components(:, k)), 1:obj.Count, ...
                'UniformOutput', false), newline);
        end

        function disp(obj)
            %DISP Print the quaternions.
            fprintf('  %s\n', strrep(obj.toString(), newline, [newline '  ']));
        end
    end

    % ============================================================================== helpers
    methods (Hidden)
        function n = nonZeroNorm(obj, message)
            %NONZERONORM The norms; an error when one of them is 0.
            n = obj.Norm;
            if any(n == 0)
                error('nuga:ZeroDivisionError', '%s', message);
            end
        end
    end

    methods (Static, Hidden)
        function v = vectors3(v)
            %VECTORS3 3 x N columns; a row of three numbers is accepted as one vector.
            v = double(v);
            if isequal(size(v), [1, 3])
                v = v.';
            elseif size(v, 1) ~= 3
                error('nuga:ValueError', 'A 3-D vector is required.');
            end
        end

        function v = unit3(v, what)
            %UNIT3 The columns of v divided by their lengths.
            v = nuga.linalg.Quaternion.vectors3(v);
            n = nuga.linalg.Quaternion.columnNorm(v);
            if any(n == 0)
                error('nuga:ValueError', 'The %s must not be zero.', what);
            end
            v = v ./ n;
        end

        function c = cross3(a, b)
            %CROSS3 Cross products of the columns (faster than cross for small inputs; one column expands).
            c = [a(2, :) .* b(3, :) - a(3, :) .* b(2, :); a(3, :) .* b(1, :) - a(1, :) .* b(3, :); ...
                a(1, :) .* b(2, :) - a(2, :) .* b(1, :)];
        end

        function n = columnNorm(v)
            %COLUMNNORM Lengths of the columns without overflow or underflow of the squares.
            scale = max(abs(v), [], 1);
            divisor = scale;
            divisor(scale == 0 | ~isfinite(scale)) = 1.0;
            n = scale .* sqrt(sum((v ./ divisor) .^ 2, 1));
            n(scale == 0) = 0.0;
            n(isinf(scale)) = Inf;
        end
    end
end
