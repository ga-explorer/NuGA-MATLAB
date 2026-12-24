classdef DualQuaternion
    %DUALQUATERNION Rigid motions, points, lines and planes of 3-D space as dual quaternions real + eps dual.
    %   Real and Dual are nuga.linalg.Quaternion objects. One object holds N dual quaternions,
    %   and the methods work on all of them at once.
    %
    %     motion   Real = unit quaternion, Dual = 1/2 t * Real
    %     point    Real = weight w,        Dual = w * position (imaginary part)
    %     line     Real = direction v,     Dual = moment m = p x v (Pluecker coordinates)
    %     plane    Real = normal n,        Dual = d (real part): the points with n . x + d = 0
    %
    %   Convention. The real part of a motion is cos(t/2) + sin(t/2) * n, the usual convention
    %   for rigid motions and the conjugate of that of nuga.linalg.Quaternion. rotation()
    %   returns the rotation as a nuga.linalg.Quaternion in its own convention. a * b is the
    %   motion b followed by a.
    %
    %   A dual number is a struct with the fields Real and Dual (rows of N numbers).
    %
    %   Creation (static)
    %     identity, translation, motion, fromMatrix, screw, point, line, lineThrough, plane
    %   Algebra
    %     + - * and unary minus, swapped, conjugate, dualConjugate, combinedConjugate, norm,
    %     scalarProduct, screwProduct, inverse, normalized, normalizedFlat, log, exp, power
    %   Motions
    %     isMotion, rotation, translationVector, toMatrix, transformPoints, transformVectors,
    %     transformPoint, transformLine, transformPlane, screwParameters, lerp, sclerp, blend
    %   Points, lines and planes
    %     position, reflectPoint, reflectLine, reflectPlane, and the static methods joinPoints,
    %     joinLinePoint, meetPlanes, meetLinePlane, perpendicularLine, perpendicularPlane,
    %     closestPointToOrigin, distancePointPoint, distancePointLine, distancePointPlane,
    %     distanceLineLine
    %
    %   Example: a screw motion in 60 frames
    %     D = @nuga.linalg.DualQuaternion.screw;
    %     goal = D([0; 0; 1], pi, 0.5, [1; 0; 0]);
    %     frames = nuga.linalg.DualQuaternion.identity().sclerp(goal, linspace(0, 1, 60));
    %     path = frames.transformPoints([2; 0; 0]);       % 3 x 60
    %
    %   See also nuga.linalg.Quaternion, nuga.geometry.PGaGeometricSpace.

    properties (SetAccess = immutable)
        Real    % real parts, nuga.linalg.Quaternion
        Dual    % dual parts, nuga.linalg.Quaternion
    end

    properties (Constant)
        DEFAULT_TOLERANCE = 1e-12   % default tolerance of the decisions of this class
    end

    properties (Dependent)
        Count   % number N of dual quaternions
    end

    % ============================================================================= creation
    methods
        function obj = DualQuaternion(realPart, dualPart)
            %DUALQUATERNION DualQuaternion(real, dual) of two quaternions (or 4 x N matrices); the dual part defaults to 0.
            if nargin == 0
                realPart = zeros(4, 0);
            end
            r = nuga.linalg.DualQuaternion.components(realPart);
            if nargin < 2
                d = zeros(size(r));
            else
                d = nuga.linalg.DualQuaternion.components(dualPart);
            end
            count = max(size(r, 2), size(d, 2)) * (min(size(r, 2), size(d, 2)) > 0);
            obj.Real = nuga.linalg.Quaternion(r + zeros(4, count));
            obj.Dual = nuga.linalg.Quaternion(d + zeros(4, count));
        end
    end

    methods (Static)
        function q = identity()
            %IDENTITY The motion that moves nothing.
            q = nuga.linalg.DualQuaternion([1; 0; 0; 0]);
        end

        function q = point(position, weight)
            %POINT The points position / weight; as in homogeneous coordinates, position is not multiplied by weight.
            if nargin < 2, weight = 1.0; end
            q = nuga.linalg.DualQuaternion(nuga.linalg.Quaternion(double(weight(:).')), ...
                nuga.linalg.Quaternion.fromScalarVector(0, position));
        end

        function q = line(direction, moment)
            %LINE Lines from Pluecker coordinates; direction and moment (3 x N) must be orthogonal.
            v = nuga.linalg.Quaternion.vectors3(direction);
            m = nuga.linalg.Quaternion.vectors3(moment);
            len = @nuga.linalg.Quaternion.columnNorm;
            if any(abs(sum(v .* m, 1)) > 1e-9 * len(v) .* len(m))
                error('nuga:ValueError', 'The direction and moment of a line must be orthogonal.');
            end
            q = nuga.linalg.DualQuaternion(nuga.linalg.Quaternion.fromScalarVector(0, v), ...
                nuga.linalg.Quaternion.fromScalarVector(0, m));
        end

        function q = lineThrough(p, r)
            %LINETHROUGH The lines from the positions p to the positions r (3 x N).
            p = nuga.linalg.Quaternion.vectors3(p);
            v = nuga.linalg.Quaternion.vectors3(r) - p;
            q = nuga.linalg.DualQuaternion.line(v, nuga.linalg.Quaternion.cross3(p, v));
        end

        function q = plane(normal, d)
            %PLANE The planes {x : normal . x + d = 0} (normal 3 x N, d 1 x N).
            q = nuga.linalg.DualQuaternion(nuga.linalg.Quaternion.fromScalarVector(0, normal), ...
                nuga.linalg.Quaternion(double(d(:).')));
        end

        function q = translation(t)
            %TRANSLATION The motions x -> x + t (t is 3 x N).
            q = nuga.linalg.DualQuaternion([1; 0; 0; 0], ...
                nuga.linalg.Quaternion.fromScalarVector(0, 0.5 * nuga.linalg.Quaternion.vectors3(t)));
        end

        function q = motion(translation, rotation)
            %MOTION The motions x -> rotation(x) + translation; rotation is a nuga.linalg.Quaternion.
            r = rotation.normalized().conjugate();
            t = nuga.linalg.Quaternion.fromScalarVector(0, 0.5 * nuga.linalg.Quaternion.vectors3(translation));
            q = nuga.linalg.DualQuaternion(r, t * r);
        end

        function q = fromMatrix(m)
            %FROMMATRIX Motions of 4 x 4 x N rigid transformations acting on column vectors.
            m = double(m);
            if size(m, 1) ~= 4 || size(m, 2) ~= 4
                error('nuga:ValueError', 'A 4 x 4 matrix is required.');
            end
            q = nuga.linalg.DualQuaternion.motion(reshape(m(1:3, 4, :), 3, []), ...
                nuga.linalg.Quaternion.fromMatrix(m(1:3, 1:3, :)));
        end

        function q = screw(axis, angle, pitch, point)
            %SCREW Rotation about the line (point, axis) with the translation pitch * angle along it.
            %   screw(axis, angle, pitch = 0, point = [0; 0; 0]).
            if nargin < 3 || isempty(pitch), pitch = 0.0; end
            if nargin < 4 || isempty(point), point = [0; 0; 0]; end
            n = nuga.linalg.Quaternion.unit3(axis, 'axis');
            m = nuga.linalg.Quaternion.cross3(nuga.linalg.Quaternion.vectors3(point), n);
            half = 0.5 * double(angle(:).');
            distance = double(pitch(:).') .* half;
            s = sin(half);
            c = cos(half);
            q = nuga.linalg.DualQuaternion(nuga.linalg.Quaternion.fromScalarVector(c, s .* n), ...
                nuga.linalg.Quaternion.fromScalarVector(-distance .* s, distance .* c .* n + s .* m));
        end

        function q = blend(motions, weights)
            %BLEND Normalized weighted sum of motions (dual quaternion blending).
            %   motions holds N motions and weights is N x 1 for one result, or N x M for M results
            %   (one column of weights each). q and -q are the same motion: each term gets the sign
            %   that agrees with the sum of the terms before it.
            if isrow(weights), weights = weights(:); end
            weights = double(weights);
            if size(weights, 1) ~= motions.Count
                error('nuga:ValueError', 'Motions and weights must have the same length.');
            end
            r = motions.Real.Components;
            d = motions.Dual.Components;
            realSum = zeros(4, size(weights, 2));
            dualSum = realSum;
            for k = 1:motions.Count
                w = weights(k, :);
                w(r(:, k).' * realSum < 0) = -w(r(:, k).' * realSum < 0);
                realSum = realSum + r(:, k) * w;
                dualSum = dualSum + d(:, k) * w;
            end
            q = nuga.linalg.DualQuaternion(realSum, dualSum).normalized();
        end
    end

    methods
        function n = get.Count(obj), n = obj.Real.Count; end

        function q = at(obj, indices)
            %AT The dual quaternions with the given (1-based or logical) indices.
            q = nuga.linalg.DualQuaternion(obj.Real.at(indices), obj.Dual.at(indices));
        end
    end

    % ============================================================================== algebra
    methods
        function q = uminus(a)
            %UMINUS -a (the same motion).
            q = nuga.linalg.DualQuaternion(-a.Real, -a.Dual);
        end

        function q = plus(a, b)
            %PLUS a + b.
            q = nuga.linalg.DualQuaternion(a.Real + b.Real, a.Dual + b.Dual);
        end

        function q = minus(a, b)
            %MINUS a - b.
            q = nuga.linalg.DualQuaternion(a.Real - b.Real, a.Dual - b.Dual);
        end

        function q = mtimes(a, b)
            %MTIMES Product of dual quaternions, or with a number, a row of N numbers or a dual number (struct).
            if ~isa(a, 'nuga.linalg.DualQuaternion')
                [a, b] = deal(b, a);
            end
            if isa(b, 'nuga.linalg.DualQuaternion') || isstruct(b)
                q = nuga.linalg.DualQuaternion(a.Real * b.Real, a.Real * b.Dual + a.Dual * b.Real);
            else
                q = nuga.linalg.DualQuaternion(a.Real * b, a.Dual * b);
            end
        end

        function q = times(a, b)
            %TIMES The same as a * b (the product already works element by element).
            q = mtimes(a, b);
        end

        function q = swapped(obj)
            %SWAPPED Real and dual part exchanged (the "dual" of NuGA.NET).
            q = nuga.linalg.DualQuaternion(obj.Dual, obj.Real);
        end

        function q = conjugate(obj)
            %CONJUGATE Both parts conjugated: the inverse of a unit motion.
            q = nuga.linalg.DualQuaternion(obj.Real.conjugate(), obj.Dual.conjugate());
        end

        function q = dualConjugate(obj)
            %DUALCONJUGATE The dual part negated.
            q = nuga.linalg.DualQuaternion(obj.Real, -obj.Dual);
        end

        function q = combinedConjugate(obj)
            %COMBINEDCONJUGATE conjugate and dualConjugate together.
            q = nuga.linalg.DualQuaternion(obj.Real.conjugate(), -obj.Dual.conjugate());
        end

        function n = norm(obj)
            %NORM The norm as a dual number: struct with Real and Dual (1 x N).
            r = obj.Real.Norm;
            n = struct('Real', r, 'Dual', obj.Real.dot(obj.Dual) ./ (r + (r == 0)));
        end

        function n = scalarProduct(a, b)
            %SCALARPRODUCT The scalar product as a dual number: struct with Real and Dual (1 x N).
            n = struct('Real', a.Real.dot(b.Real), 'Dual', a.Real.dot(b.Dual) + a.Dual.dot(b.Real));
        end

        function q = screwProduct(a, b)
            %SCREWPRODUCT The dual cross product of two lines: the vector part of a * b.
            p = a * b;
            q = nuga.linalg.DualQuaternion(nuga.linalg.Quaternion.fromScalarVector(0, p.Real.Vector), ...
                nuga.linalg.Quaternion.fromScalarVector(0, p.Dual.Vector));
        end

        function q = inverse(obj)
            %INVERSE The inverse for the product; the real part must not vanish.
            r = obj.Real.inverse();
            q = nuga.linalg.DualQuaternion(r, -(r * obj.Dual * r));
        end

        function q = normalized(obj)
            %NORMALIZED Unit real part, and a dual part orthogonal to it.
            n = obj.Real.nonZeroNorm('The real part is zero.');
            r = obj.Real / n;
            d = obj.Dual / n;
            q = nuga.linalg.DualQuaternion(r, d - r * r.dot(d));
        end

        function q = normalizedFlat(obj)
            %NORMALIZEDFLAT Lines with unit direction, or planes with unit normal.
            n = obj.Real.nonZeroNorm('The direction or normal is zero.');
            q = nuga.linalg.DualQuaternion(obj.Real / n, obj.Dual / n);
        end

        function q = log(obj)
            %LOG The logarithm of a motion (two pure quaternions), for the rotation by at most pi.
            unit = obj.normalized();
            signs = ones(1, obj.Count);
            signs(unit.Real.W < 0) = -1.0;
            r = signs .* unit.Real.Vector;
            d = signs .* unit.Dual.Vector;
            dw = signs .* unit.Dual.W;
            c = signs .* unit.Real.W;
            s = nuga.linalg.Quaternion.columnNorm(r);
            h = atan2(s, c);
            scale = ones(size(h));
            scale(s ~= 0) = h(s ~= 0) ./ s(s ~= 0);
            % (1 - h cot h) / sin(h)^2, by its series for small h, where the closed form cancels
            factor = (1 - scale .* c) ./ (s .* s);
            k = h < 0.1;
            h2 = h(k) .^ 2;
            factor(k) = scale(k) .^ 2 .* (1/3 + h2 .* (1/45 + h2 .* (2/945 + h2 .* (1/4725 + h2 * (2/93555)))));
            q = nuga.linalg.DualQuaternion(nuga.linalg.Quaternion.fromScalarVector(0, scale .* r), ...
                nuga.linalg.Quaternion.fromScalarVector(0, scale .* d - dw .* factor .* r));
        end

        function q = exp(obj)
            %EXP The exponential of pure dual quaternions (the inverse of log).
            a = obj.Real.Vector;
            b = obj.Dual.Vector;
            h = nuga.linalg.Quaternion.columnNorm(a);
            sinc = ones(size(h));
            sinc(h ~= 0) = sin(h(h ~= 0)) ./ h(h ~= 0);
            factor = (cos(h) - sinc) ./ (h .* h);
            k = h < 0.1;
            h2 = h(k) .^ 2;
            factor(k) = -1/3 + h2 .* (1/30 + h2 .* (-1/840 + h2 / 45360));
            ab = sum(a .* b, 1);
            q = nuga.linalg.DualQuaternion(nuga.linalg.Quaternion.fromScalarVector(cos(h), sinc .* a), ...
                nuga.linalg.Quaternion.fromScalarVector(-ab .* sinc, sinc .* b + ab .* factor .* a));
        end

        function q = power(obj, t)
            %POWER exp(t * log): the fraction t (a number or a row) of the screw motion.
            screw = obj.log() * t;
            q = screw.exp();
        end
    end

    % ============================================================================== motions
    methods
        function tf = isMotion(obj, tolerance)
            %ISMOTION True where the real part is a unit quaternion and the dual part is orthogonal to it.
            if nargin < 2, tolerance = obj.DEFAULT_TOLERANCE; end
            tf = abs(obj.Real.Norm - 1) <= tolerance & abs(obj.Real.dot(obj.Dual)) <= tolerance;
        end

        function q = rotation(obj)
            %ROTATION The rotation part, a nuga.linalg.Quaternion in the convention of that class.
            q = obj.Real.normalized().conjugate();
        end

        function t = translationVector(obj)
            %TRANSLATIONVECTOR The translations t of x -> R x + t, 3 x N.
            n = obj.Real.Norm;
            p = (obj.Dual * (2 ./ n)) * (obj.Real.conjugate() / n);
            t = p.Vector;
        end

        function m = toMatrix(obj)
            %TOMATRIX The 4 x 4 x N matrices of the motions, acting on column vectors.
            m = repmat(eye(4), 1, 1, obj.Count);
            m(1:3, 1:3, :) = obj.rotation().toMatrix();
            m(1:3, 4, :) = reshape(obj.translationVector(), 3, 1, []);
        end

        function x = transformPoints(obj, points)
            %TRANSFORMPOINTS Move the positions in the columns of points; see nuga.linalg.Quaternion.rotate for the sizes.
            x = obj.rotation().rotate(points) + obj.translationVector();
        end

        function x = transformVectors(obj, vectors)
            %TRANSFORMVECTORS Rotate free vectors (columns).
            x = obj.rotation().rotate(vectors);
        end

        function q = transformLine(obj, line)
            %TRANSFORMLINE Move lines.
            q = obj * line * obj.conjugate();
        end

        function q = transformPlane(obj, plane)
            %TRANSFORMPLANE Move planes.
            q = obj * plane * obj.combinedConjugate();
        end

        function q = transformPoint(obj, point)
            %TRANSFORMPOINT Move points given as dual quaternions.
            q = obj * point * obj.combinedConjugate();
        end

        function s = screwParameters(obj)
            %SCREWPARAMETERS Axis, angle, pitch and axis point of the screw motions.
            %   A struct with the fields Axis (3 x N), Angle (1 x N, in [0, pi]), Pitch, Point (the
            %   point of the axis nearest to the origin) and Distance (the translation along the axis,
            %   pitch * angle). A pure translation has the angle 0, an infinite pitch, the axis in its
            %   direction and its length in Distance.
            signs = ones(1, obj.Count);
            signs(obj.Real.W < 0) = -1.0;
            t = obj.translationVector();
            r = obj.Real * signs;
            r = r.normalized();
            sine = nuga.linalg.Quaternion.columnNorm(r.Vector);
            angle = 2.0 * atan2(sine, r.W);
            pure = angle < obj.DEFAULT_TOLERANCE;
            sine(pure) = 1.0;                       % the entries of pure translations are set below
            n = r.Vector ./ sine;
            along = sum(n .* t, 1);
            perpendicular = t - along .* n;
            point = 0.5 * (perpendicular + nuga.linalg.Quaternion.cross3(n, perpendicular) .* (r.W ./ sine));
            pitch = along ./ (angle + pure);
            length_ = nuga.linalg.Quaternion.columnNorm(t(:, pure));
            n(:, pure) = t(:, pure) ./ (length_ + (length_ == 0));
            angle(pure) = 0.0;
            point(:, pure) = 0.0;
            along(pure) = length_;
            infinite = zeros(size(length_));
            infinite(length_ > 0) = Inf;
            pitch(pure) = infinite;
            s = struct('Axis', n, 'Angle', angle, 'Pitch', pitch, 'Point', point, 'Distance', along);
        end

        function q = lerp(obj, other, t)
            %LERP Normalized linear interpolation of two motions (dual linear blending); t is a number or a row.
            t = double(t(:).');
            q = nuga.linalg.DualQuaternion.blend(nuga.linalg.DualQuaternion( ...
                [obj.Real.Components, other.Real.Components], [obj.Dual.Components, other.Dual.Components]), [1 - t; t]);
        end

        function q = sclerp(obj, other, t)
            %SCLERP Constant-speed motion along the screw from this motion to the other; t is a number or a row.
            relative = obj.conjugate() * other;
            q = obj * relative.power(t);
            q = q.normalized();
        end
    end

    % ============================================================= points, lines and planes
    methods
        function q = reflectPoint(obj, p)
            %REFLECTPOINT Reflect points in this plane.
            n = obj.normalizedFlat();
            q = -(n * p.conjugate() * n);
        end

        function q = reflectPlane(obj, plane)
            %REFLECTPLANE Reflect planes in this plane.
            n = obj.normalizedFlat();
            q = -(n * plane.conjugate() * n);
        end

        function q = reflectLine(obj, line)
            %REFLECTLINE Reflect lines in this plane.
            n = obj.normalizedFlat();
            q = n * line.combinedConjugate() * n.conjugate();
        end

        function x = position(obj)
            %POSITION The positions of points, 3 x N.
            if any(obj.Real.W == 0)
                error('nuga:ZeroDivisionError', 'A point at infinity has no position.');
            end
            x = obj.Dual.Vector ./ obj.Real.W;
        end
    end

    methods (Static)
        function q = joinPoints(p, r)
            %JOINPOINTS The line through two (weighted) points.
            a = p.Dual.Vector;
            b = r.Dual.Vector;
            q = nuga.linalg.DualQuaternion.line(b .* p.Real.W - a .* r.Real.W, nuga.linalg.Quaternion.cross3(a, b));
        end

        function q = joinLinePoint(line, p)
            %JOINLINEPOINT The plane that contains a line and a point.
            v = line.Real.Vector;
            m = line.Dual.Vector;
            x = p.Dual.Vector;
            q = nuga.linalg.DualQuaternion.plane(nuga.linalg.Quaternion.cross3(v, x) + m .* p.Real.W, -sum(m .* x, 1));
        end

        function q = meetPlanes(a, b)
            %MEETPLANES The line in which two planes meet.
            n1 = a.Real.Vector;
            n2 = b.Real.Vector;
            q = nuga.linalg.DualQuaternion.line(nuga.linalg.Quaternion.cross3(n1, n2), n2 .* a.Dual.W - n1 .* b.Dual.W);
        end

        function q = meetLinePlane(line, plane)
            %MEETLINEPLANE The point in which a line meets a plane; an error for a parallel line.
            v = line.Real.Vector;
            m = line.Dual.Vector;
            n = plane.Real.Vector;
            w = sum(v .* n, 1);
            len = @nuga.linalg.Quaternion.columnNorm;
            if any(abs(w) <= nuga.linalg.DualQuaternion.DEFAULT_TOLERANCE * len(v) .* len(n))
                error('nuga:ValueError', 'The line and plane are parallel and do not intersect.');
            end
            q = nuga.linalg.DualQuaternion.point(nuga.linalg.Quaternion.cross3(n, m) - v .* plane.Dual.W, w);
        end

        function q = perpendicularLine(p, plane)
            %PERPENDICULARLINE The line through a point orthogonal to a plane.
            n = plane.Real.Vector;
            q = nuga.linalg.DualQuaternion.line(n .* p.Real.W, nuga.linalg.Quaternion.cross3(p.Dual.Vector, n));
        end

        function q = perpendicularPlane(p, line)
            %PERPENDICULARPLANE The plane through a point orthogonal to a line.
            v = line.Real.Vector;
            q = nuga.linalg.DualQuaternion.plane(v .* p.Real.W, -sum(v .* p.Dual.Vector, 1));
        end

        function q = closestPointToOrigin(flat)
            %CLOSESTPOINTTOORIGIN The point of a line or plane nearest to the origin.
            n = flat.Real.Vector;
            m = flat.Dual.Vector;
            isPlane = all(m == 0, 1) & flat.Dual.W ~= 0;
            x = nuga.linalg.Quaternion.cross3(n, m);
            planePoint = -flat.Dual.W .* n;
            x(:, isPlane) = planePoint(:, isPlane);
            q = nuga.linalg.DualQuaternion.point(x, sum(n .* n, 1));
        end

        function d = distancePointPoint(p, r)
            %DISTANCEPOINTPOINT The distance of two points.
            d = nuga.linalg.Quaternion.columnNorm(p.position() - r.position());
        end

        function d = distancePointLine(p, line)
            %DISTANCEPOINTLINE The distance of a point from a line.
            v = line.Real.Vector;
            d = nuga.linalg.Quaternion.columnNorm(nuga.linalg.Quaternion.cross3(p.position(), v) - line.Dual.Vector) ...
                ./ nuga.linalg.Quaternion.columnNorm(v);
        end

        function d = distancePointPlane(p, plane)
            %DISTANCEPOINTPLANE The distance of a point from a plane.
            n = plane.Real.Vector;
            d = abs(sum(n .* p.position(), 1) + plane.Dual.W) ./ nuga.linalg.Quaternion.columnNorm(n);
        end

        function d = distanceLineLine(a, b)
            %DISTANCELINELINE The distance of two lines, also for parallel ones.
            a = a.normalizedFlat();
            b = b.normalizedFlat();
            v1 = a.Real.Vector;
            v2 = b.Real.Vector;
            m1 = a.Dual.Vector;
            m2 = b.Dual.Vector;
            sine = nuga.linalg.Quaternion.columnNorm(nuga.linalg.Quaternion.cross3(v1, v2));
            d = abs(sum(v1 .* m2, 1) + sum(v2 .* m1, 1)) ./ sine;
            signs = ones(size(sine));
            signs(sum(v1 .* v2, 1) < 0) = -1.0;
            parallel = nuga.linalg.Quaternion.columnNorm(m1 - m2 .* signs);
            k = sine <= nuga.linalg.DualQuaternion.DEFAULT_TOLERANCE;
            d(k) = parallel(k);
        end
    end

    methods
        function s = toString(obj)
            %TOSTRING Text "(real) + eps (dual)", one line per dual quaternion.
            s = strjoin(arrayfun(@(k) sprintf('(%s) + eps (%s)', obj.Real.at(k).toString(), obj.Dual.at(k).toString()), ...
                1:obj.Count, 'UniformOutput', false), newline);
        end

        function disp(obj)
            %DISP Print the dual quaternions.
            fprintf('  %s\n', strrep(obj.toString(), newline, [newline '  ']));
        end
    end

    methods (Static, Hidden)
        function c = components(q)
            %COMPONENTS The 4 x N matrix of a quaternion object or of a matrix.
            if isa(q, 'nuga.linalg.Quaternion')
                c = q.Components;
            else
                c = double(q);
            end
        end
    end
end
