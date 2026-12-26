classdef CGaCalculus < nuga.geometry.GeometryCalculus
    %CGACALCULUS Versors, encoders and decoders of CGA for arguments with rates.
    %   g = nuga.geometry.CGaCalculus(cga, p) for rates along p directions, or CGaCalculus(cga, x) for the directions of a tangent
    %   x. The functions have the names of the functions of nuga.geometry.CGaGeometricSpaceCore. See
    %   nuga.geometry.GeometryCalculus for the arguments.
    %
    %   Example
    %     cga = nuga.geometry.CanonicalCGaGeometricSpace.create(3);
    %     e = cga.EuclideanSpaceBase;
    %     a = nuga.calculus.VectorTangent(e, [1; 0; 0], [1; 0; 0]);       % the first point moves outwards
    %     g = nuga.geometry.CGaCalculus(cga, a);
    %     circle = g.opnsRealRound(a, [0; 1; 0], [-1; 0; 0]);
    %     s = g.decodeOpnsRoundCenterAndSquaredRadius(circle);
    %     s.Center.Rates                                                  % how the centre moves
    %
    %   See also nuga.geometry.PGaCalculus, nuga.geometry.CanonicalCGaGeometricSpace, nuga.geometry.WittCGaGeometricSpace.

    methods
        function obj = CGaCalculus(cga, count), obj@nuga.geometry.GeometryCalculus(cga, count); end

        % ------------------------------------------------------------- versors
        function F = transversion(obj, vector)
            %TRANSVERSION The transversion by a vector.
            [v, dv] = obj.vector(vector);
            F = obj.moving(obj.Model.transversion(v), 'Special', 2 * dv);
        end

        function F = scaling(obj, center, factor)
            %SCALING scaling(s) about the origin or scaling(center, s).
            if nargin < 3, factor = center; center = zeros(obj.N, 1); end
            [x, dx] = obj.vector(center);
            [s, ds] = obj.number(factor);
            F = obj.moving(obj.Model.scaling(x, s), 'Linear', (1 - s) * dx - x * ds / s, 'Scale', ds / s);
        end

        function F = euclideanSimilitude(obj, similitude)
            %EUCLIDEANSIMILITUDE The versor of a similitude of the Euclidean space.
            if ~isa(similitude, 'nuga.calculus.SimilitudeTangent')
                F = obj.moving(obj.Model.euclideanSimilitude(similitude));
                return;
            end
            F = obj.moving(obj.Model.euclideanSimilitude(similitude.Value), 'Angular', similitude.BivectorRates, 'Scale', similitude.ScaleRates);
        end

        function F = euclideanRotation2d(obj, angle)
            %EUCLIDEANROTATION2D The rotation about the origin of the plane.
            [~, W] = obj.turn2d(angle);
            F = obj.moving(obj.Model.euclideanRotation2d(obj.number(angle)), 'Angular', W);
        end

        function F = euclideanRotation3d(obj, axis, angle)
            %EUCLIDEANROTATION3D The rotation about an axis through the origin.
            [~, W] = obj.turn3d(axis, angle);
            F = obj.moving(obj.Model.euclideanRotation3d(obj.vector(axis), obj.number(angle)), 'Angular', W);
        end

        function F = euclideanRotationFromPlaneAngle(obj, u, v, angle)
            %EUCLIDEANROTATIONFROMPLANEANGLE The rotation about the origin in the plane of u and v, from u towards v.
            [x, dx] = obj.vector(u);
            [y, dy] = obj.vector(v);
            [t, dt] = obj.number(angle);
            [~, W] = nuga.geometry.VelocityField.rotationInPlane(x, dx, y, dy, t, dt, obj.Model.Tolerances.Zero);
            F = obj.moving(obj.Model.euclideanRotationFromPlaneAngle(x, y, t), 'Angular', W);
        end

        function F = sphericalInversion(obj, center, squaredRadius)
            %SPHERICALINVERSION The inversion in a sphere.
            [x, dx] = obj.vector(center);
            [r, dr] = obj.number(squaredRadius);
            versor = obj.Model.sphericalInversion(x, r);
            % The moving centre adds its velocity a and takes away the image of the constant field a, which is the special field of
            % b = 2 a / r about the centre.
            b = 2 * dx / r;
            along = x.' * b - dr / r;
            W = zeros(obj.N, obj.N, obj.DirectionCount);
            for k = 1:obj.DirectionCount, W(:, :, k) = b(:, k) * x.' - x * b(:, k).'; end
            F = obj.moving(versor, 'Linear', dx - sum(x .^ 2) / 2 * b + x * along, 'Angular', W, 'Scale', -along, 'Special', -b);
        end

        % ------------------------------------------------------------- encoders
        function a = point(obj, position, weight)
            %POINT A weighted point.
            if nargin < 3, weight = 1; end
            [x, dx] = obj.vector(position);
            [w, dw] = obj.number(weight);
            a = obj.movedVector(obj.Model.point(x, w), w, dw, dx, x.' * dx);
        end

        function a = ipnsHyperPlane(obj, normal, distance, weight)
            %IPNSHYPERPLANE The plane weight * (normal + distance * e_inf).
            if nargin < 4, weight = 1; end
            [n, dn] = obj.vector(normal);
            [d, dd] = obj.number(distance);
            [w, dw] = obj.number(weight);
            a = obj.movedVector(obj.Model.ipnsHyperPlane(n, d, w), w, dw, dn, dd);
        end

        function a = ipnsHyperSphere(obj, center, squaredRadius, weight)
            %IPNSHYPERSPHERE A weighted sphere.
            if nargin < 4, weight = 1; end
            [x, dx] = obj.vector(center);
            [r, dr] = obj.number(squaredRadius);
            [w, dw] = obj.number(weight);
            a = obj.movedVector(obj.Model.ipnsHyperSphere(x, r, w), w, dw, dx, x.' * dx - dr / 2);
        end

        function a = opnsDirection(obj, attitude, weight)
            %OPNSDIRECTION E ^ e_inf.
            if nargin < 3, weight = 1; end
            e = obj.blade(attitude);
            [w, dw] = obj.number(weight);
            a = obj.moved(obj.Model.opnsDirection(e.Value, w), zeros(obj.N, 1), zeros(obj.N, obj.DirectionCount), obj.spin(e), ...
                e.WeightRates + nuga.calculus.SubspaceTangent.relative(w, dw), [], false);
        end

        function a = opnsFlat(obj, center, attitude, weight)
            %OPNSFLAT A flat through a point with a Euclidean attitude blade.
            if nargin < 4, weight = 1; end
            [x, dx] = obj.vector(center);
            e = obj.blade(attitude);
            [w, dw] = obj.number(weight);
            a = obj.moved(obj.Model.opnsFlat(x, e.Value, w), x, dx, obj.spin(e), ...
                e.WeightRates + nuga.calculus.SubspaceTangent.relative(w, dw), [], true);
        end

        function a = opnsRound(obj, center, attitude, squaredRadius, weight)
            %OPNSROUND A round, such as a circle or a point pair, with a Euclidean attitude blade.
            if nargin < 5, weight = 1; end
            [x, dx] = obj.vector(center);
            e = obj.blade(attitude);
            [r, dr] = obj.number(squaredRadius);
            [w, dw] = obj.number(weight);
            a = obj.moved(obj.Model.opnsRound(x, e.Value, r, w), x, dx, obj.spin(e), ...
                e.WeightRates + nuga.calculus.SubspaceTangent.relative(w, dw), dr, false);
        end

        function a = opnsFlatFromPoints(obj, varargin)
            %OPNSFLATFROMPOINTS The flat through points, given as separate arguments.
            [e, center] = obj.attitudeAndCenter(varargin);
            a = obj.opnsFlat(center, e);
        end

        function a = opnsRealRound(obj, varargin)
            %OPNSREALROUND The round through k + 1 points in general position, given as separate arguments.
            [x, dx] = obj.columns(varargin);
            [attitude, c, radius] = obj.EuclideanSpace.getSubspaceSphere(num2cell(x, 1));
            k = attitude.Grade;
            p = obj.DirectionCount;
            if numel(varargin) ~= k + 1
                error('nuga:ValueError', 'The sphere through points has a derivative only for k + 1 points in general position.');
            end
            origin = x(:, 1);
            dOrigin = reshape(dx(:, 1, :), obj.N, p);
            if k == 0, a = obj.opnsRound(obj.tangent(c, dOrigin), attitude, 0); return; end
            frame = obj.frameOfPoints(x(:, 2:end), dx(:, 2:end, :), attitude, origin, dOrigin);
            % The centre c = p0 + Q y satisfies x_i.(c - p0) = |x_i|^2 / 2 for the differences x_i.
            X = (x(:, 2:end) - origin).';
            Q = attitude.BasisMatrix;
            arm = c - origin;
            y = Q.' * arm;
            steps = zeros(obj.N, p);
            for i = 1:p
                dX = (dx(:, 2:end, i) - dOrigin(:, i)).';
                side = frame.BasisRates(:, :, i) * y;
                steps(:, i) = side + Q * ((X * Q) \ (sum(dX .* X, 2) - dX * arm - X * side));
            end
            a = obj.opnsRound(obj.tangent(c, dOrigin + steps), frame, nuga.calculus.ScalarJet.fromRates(radius ^ 2, 2 * arm.' * steps));
        end

        % ------------------------------------------------------------- decoders
        function c = decodeOpnsFlatCenter(obj, flat, probe)
            %DECODEOPNSFLATCENTER The point of a flat nearest to a probe point or to the origin.
            if nargin < 3, probe = zeros(obj.N, 1); end
            f = obj.blade(flat);
            [x, dx] = obj.vector(probe);
            p = nuga.calculus.VectorTangent(obj.Model.Space, obj.Model.fromNullCoordinates(x, 1, sum(x .^ 2) / 2), ...
                obj.Model.fromNullCoordinates(dx, zeros(1, obj.DirectionCount), x.' * dx));
            [v, w] = obj.nullParts(f.projectVector(p));
            y = v / w;
            c = obj.tangent(obj.Model.decodeOpnsFlatCenter(f.Value, x), y.Rates);
        end

        function a = decodeOpnsFlatVgaAttitude(obj, flat)
            %DECODEOPNSFLATVGAATTITUDE The weighted Euclidean attitude of a flat.
            f = obj.blade(flat);
            % The attitude is, up to a sign, what the contractions with e_inf and e_o leave.
            [o, i] = obj.nullVectors();
            a = obj.euclideanPart(obj.Model.decodeOpnsFlatVgaAttitude(f.Value), f.vectorLeftContraction(i).vectorLeftContraction(o));
        end

        function a = decodeOpnsRoundVgaAttitude(obj, round)
            %DECODEOPNSROUNDVGAATTITUDE The weighted Euclidean attitude of a round.
            b = obj.blade(round);
            [~, i] = obj.nullVectors();
            a = obj.euclideanPart(obj.Model.decodeOpnsRoundVgaAttitude(b.Value), b.vectorLeftContraction(i));
        end

        function s = decodeOpnsRoundCenterAndSquaredRadius(obj, round)
            %DECODEOPNSROUNDCENTERANDSQUAREDRADIUS Struct (Center, SquaredRadius) of a round.
            a = obj.blade(round);
            plain = obj.Model.decodeOpnsRoundCenterAndSquaredRadius(a.Value);
            [v, w, s] = obj.Model.toNullCoordinates(a.Value.BasisMatrix);
            % A reflection of the basis moves all of the weights into the first column.
            h = w;
            w0 = norm(w);
            if w(1) < 0, w0 = -w0; end
            h(1) = h(1) + w0;
            T = eye(numel(w)) - 2 / sum(h .^ 2) * (h.' * h);
            v = v * T; s = s * T; w0 = -w0;
            p = v(:, 1) / w0; z = s(1) / w0;
            D = v(:, 2:end); d = s(2:end).';
            G = D.' * D;
            % c = p + D y with (D'D) y = d - D'p. The rates of the columns of D lose their part with a weight.
            y = G \ (d - D.' * p);
            offset = D * y;
            dc = zeros(obj.N, obj.DirectionCount); dr = zeros(1, obj.DirectionCount);
            for i = 1:obj.DirectionCount
                [dv, dw, ds] = obj.Model.toNullCoordinates(a.BasisRates(:, :, i));
                dv = dv * T; dw = dw * T; ds = ds * T;
                dp = dv(:, 1) / w0 - dw(1) / w0 * p;
                dz = ds(1) / w0 - dw(1) / w0 * z;
                r = dw(2:end) / w0;
                dD = dv(:, 2:end) - v(:, 1) * r;
                inside = dD.' * D;
                across = dD * y + D * (G \ (ds(2:end).' - s(1) * r.' - dD.' * p - D.' * dp - (inside + inside.') * y));
                dc(:, i) = dp + across;
                dr(i) = 2 * (sum(across .* offset) - sum(dp .* p) + dz);
            end
            s = struct('Center', obj.tangent(plain.Center, dc), 'SquaredRadius', nuga.calculus.ScalarJet.fromRates(plain.SquaredRadius, dr));
        end

        function s = decodeIpnsHyperPlane(obj, plane)
            %DECODEIPNSHYPERPLANE Struct (Normal, Distance) of an IPNS hyperplane n + d e_inf.
            [v, ~, z] = obj.nullParts(obj.blade(plane).toVector());
            s = struct('Normal', v, 'Distance', z);
        end

        function s = decodeIpnsHyperSphereCenterAndSquaredRadius(obj, sphere)
            %DECODEIPNSHYPERSPHERECENTERANDSQUAREDRADIUS Struct (Center, SquaredRadius) of an IPNS hypersphere.
            a = obj.blade(sphere);
            plain = obj.Model.decodeIpnsHyperSphereCenterAndSquaredRadius(a.Value);
            [v, w, z] = obj.nullParts(a.toVector());
            y = v / w;
            r = dot(y, y) - 2 * (z / w);
            s = struct('Center', obj.tangent(plain.Center, y.Rates), 'SquaredRadius', ...
                nuga.calculus.ScalarJet.fromRates(plain.SquaredRadius, r.Coefficients(2:end)));
        end

        function d = opnsFlatDistanceToPoint(obj, flat, point)
            %OPNSFLATDISTANCETOPOINT The distance from a point to a flat.
            [x, dx] = obj.vector(point);
            y = obj.tangent(x, dx);
            e = y - obj.decodeOpnsFlatCenter(flat, y);
            d = obj.rootOfSquare(dot(e, e), x);
        end

        function d = opnsRoundDistanceToPoint(obj, round, point)
            %OPNSROUNDDISTANCETOPOINT The distance from a point to a round.
            [x, dx] = obj.vector(point);
            b = obj.blade(round);
            s = obj.decodeOpnsRoundCenterAndSquaredRadius(b);
            arm = obj.tangent(x, dx) - s.Center;
            along = obj.decodeOpnsRoundVgaAttitude(b).projectVector(arm);
            across = arm - along;
            rest = obj.rootOfSquare(dot(along, along), x);
            if s.SquaredRadius.Value > 0, rest = rest - sqrt(s.SquaredRadius); end
            d = obj.rootOfSquare(dot(across, across) + rest * rest, x);
        end
    end

    methods (Hidden)
        function s = planeSign(~), s = 1; end
        function s = lineReflectionOf(obj, varargin), s = obj.Model.pgaLineReflection3d(varargin{:}); end
        function s = glideReflectionOf(obj, varargin), s = obj.Model.pgaGlideReflection(varargin{:}); end
        function s = motorToAlignPlanesOf(obj, varargin), s = obj.Model.pgaMotorToAlignPlanes(varargin{:}); end

        function [o, i] = nullVectors(obj)
            %NULLVECTORS The coordinates of e_o and e_inf.
            z = zeros(obj.N, 1);
            o = obj.Model.fromNullCoordinates(z, 1, 0);
            i = obj.Model.fromNullCoordinates(z, 0, 1);
        end

        function [v, w, s] = nullParts(obj, x)
            %NULLPARTS The parts v, w and s of a vector v + w e_o + s e_inf with rates.
            [v, w, s] = obj.Model.toNullCoordinates(x.Value);
            [dv, dw, ds] = obj.Model.toNullCoordinates(x.Rates);
            v = obj.tangent(v, dv);
            w = nuga.calculus.ScalarJet.fromRates(w, dw);
            s = nuga.calculus.ScalarJet.fromRates(s, ds);
        end

        function a = movedVector(obj, value, w, dw, dv, ds)
            %MOVEDVECTOR The rates of a blade w (v + ... + s e_inf) of grade 1 whose e_o coefficient is constant.
            x = value.toVector();
            if w ~= 0, x = x / w; end
            p = obj.DirectionCount;
            dA = reshape(obj.Model.fromNullCoordinates(dv, zeros(1, p), ds), [], 1, p);
            a = nuga.calculus.SubspaceTangent.fromFrame(value, w, x, dA, nuga.calculus.SubspaceTangent.relative(w, dw));
        end

        function a = moved(obj, value, x, dx, W, rho, dSquare, containsInfinity)
            %MOVED The rates of a CGA blade that turns about a point while the point moves.
            %   dSquare has the rates of r^2 for a direct round (e_o + c + (|c|^2 + r^2)/2 e_inf) ^ ... or is empty.
            Q = value.BasisMatrix;
            k = value.Grade;
            if k == 0, a = nuga.calculus.SubspaceTangent(value, rho, zeros(obj.N + 2, 0, obj.DirectionCount)); return; end
            [v, w, s] = obj.Model.toNullCoordinates(Q);
            arm = v - x * w;
            j = 0;
            if containsInfinity
                [~, i] = obj.nullVectors();
                inside = Q.' * i;
            else
                j = obj.largestOffset(s, w == 0);
            end
            dA = zeros(obj.N + 2, k, obj.DirectionCount);
            for p = 1:obj.DirectionCount
                d = W(:, :, p) * arm + dx(:, p) * w;
                ds = dx(:, p).' * v - (W(:, :, p) * x).' * arm;
                if ~isempty(dSquare), ds = ds + dSquare(p) / 2 * w; end
                if containsInfinity
                    % A flat contains e_inf, so the offsets change only the weight.
                    rho(p) = rho(p) + ds * inside;
                    ds = zeros(1, k);
                elseif j > 0
                    factors = ds / s(j);
                    rho(p) = rho(p) + factors(j);
                    d = d - v(:, j) * factors;
                    ds = zeros(1, k);
                end
                dA(:, :, p) = obj.Model.fromNullCoordinates(d, zeros(1, k), ds);
            end
            a = nuga.calculus.SubspaceTangent.fromFrame(value, value.Weight, Q, dA, rho);
        end

        function b = euclideanPart(obj, value, a)
            %EUCLIDEANPART The rates of the Euclidean part of a blade, for a value that is known up to rounding and a sign.
            if a.Grade == 0, b = nuga.calculus.SubspaceTangent(value, a.WeightRates, zeros(obj.N, 0, obj.DirectionCount)); return; end
            v = obj.Model.toNullCoordinates(a.Value.BasisMatrix);
            c = value.Weight / det(value.BasisMatrix.' * v);
            dv = nuga.calculus.MatrixFunctions.pages(@(x) obj.Model.toNullCoordinates(x), a.BasisRates);
            b = nuga.calculus.SubspaceTangent.fromFrame(value, c, v, dv, a.WeightRates);
        end

        function d = rootOfSquare(obj, squared, x)
            %ROOTOFSQUARE The distance from its square. Below this size only rounding errors decide the direction to the point.
            if squared.Value <= (obj.Model.Tolerances.Geometric * max(1, norm(x))) ^ 2
                error('nuga:ValueError', 'The distance has no derivative where it is zero.');
            end
            d = sqrt(squared);
        end
    end
end
