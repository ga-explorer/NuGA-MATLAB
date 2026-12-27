classdef PGaGeometricSpace < nuga.geometry.MotionModel
    %PGAGEOMETRICSPACE Projective GA (dual / IPNS form) over a Galilean canonical space.
    %   Port of nuga.geometry.pga.PGaGeometricSpace. Points are grade-n blades (meets of
    %   hyperplanes) and hyperplanes are vectors n + delta*e0 of the Galilean space
    %   (+1, ..., +1, 0) whose last basis vector is the null direction e0.
    %
    %   pga = nuga.geometry.PGaGeometricSpace.create(n)
    %   pga = nuga.geometry.PGaGeometricSpace(galileanSpaceBase, euclideanSpaceBase)
    %
    %   Vectors are columns; angles are radians or nuga.geometry.PolarAngle; quaternions are
    %   (w, x, y, z); dual quaternions are nuga.geometry.DualQuaternion. Versors are
    %   nuga.CanonicalSimilitude objects whose last normal (column) acts first.
    %
    %   Example
    %     pga = nuga.geometry.PGaGeometricSpace.create(3);
    %     p = pga.point([1; 2; 3]);
    %     moved = pga.translation([1; 0; 0]).mapSubspace(p);     % the point (2, 2, 3)

    properties (SetAccess = protected)
        GalileanSpaceBase    % nuga.CanonicalQuadraticSpace.galilean(n + 1)
        EuclideanSpaceBase   % nuga.EuclideanQuadraticSpace of dimension n
    end

    properties (Dependent)
        Tolerances           % GalileanSpaceBase.Tolerances
    end

    properties (Dependent, Hidden)
        Dim                  % Python _dim: GalileanSpaceBase.Dimensions
    end

    methods (Static)
        function pga = create(base, euclideanSpaceBase)
            %CREATE create(n), create(euclideanSpace), create(galileanSpace) or create(galileanSpace, euclideanSpace).
            if nargin < 2
                euclideanSpaceBase = [];
            end
            if isnumeric(base) && isscalar(base)
                pga = nuga.geometry.PGaGeometricSpace(nuga.CanonicalQuadraticSpace.galilean(double(base) + 1), ...
                    nuga.EuclideanQuadraticSpace.euclidean(double(base)));
                return;
            end
            if isa(base, 'nuga.EuclideanQuadraticSpace')
                pga = nuga.geometry.PGaGeometricSpace(nuga.CanonicalQuadraticSpace.galilean(base.Dimensions + 1), base);
                return;
            end
            if isempty(euclideanSpaceBase)
                euclideanSpaceBase = nuga.EuclideanQuadraticSpace.euclidean(base.Dimensions - 1);
            end
            pga = nuga.geometry.PGaGeometricSpace(base, euclideanSpaceBase);
        end
    end

    methods
        function obj = PGaGeometricSpace(galileanSpaceBase, euclideanSpaceBase)
            %PGAGEOMETRICSPACE PGA over a Galilean space of dimension n + 1 and a Euclidean space of dimension n.
            if galileanSpaceBase.Dimensions - 1 ~= euclideanSpaceBase.Dimensions
                error('nuga:RuntimeError', 'Galilean space dimensions must be Euclidean dimensions + 1.');
            end
            if ~galileanSpaceBase.IsGalilean
                error('nuga:RuntimeError', 'Quadratic space has a non-Galilean signature.');
            end
            obj.GalileanSpaceBase = galileanSpaceBase;
            obj.EuclideanSpaceBase = euclideanSpaceBase;
        end

        function t = get.Tolerances(obj)
            t = obj.GalileanSpaceBase.Tolerances;
        end

        function d = get.Dim(obj)
            d = obj.GalileanSpaceBase.Dimensions;
        end

        % ------------------------------------------------ elements (dual PGA / IPNS)
        function b = e0(obj, weight)
            %E0 The null basis vector e0 (the last one), times weight.
            if nargin < 2
                weight = 1.0;
            end
            v = zeros(obj.Dim, 1);
            v(end) = 1.0;
            b = obj.GalileanSpaceBase.vector(v, 'Weight', weight);
        end

        function b = euclideanSubspace(obj, euclideanDirection, setUnitWeight)
            %EUCLIDEANSUBSPACE Embeds a Euclidean blade (its basis goes into the first n rows).
            if nargin < 3
                setUnitWeight = false;
            end
            basisE = euclideanDirection.BasisMatrix;
            k = size(basisE, 2);
            if setUnitWeight
                weight = 1.0;
            else
                weight = euclideanDirection.Weight;
            end
            if k == 0
                b = obj.GalileanSpaceBase.scalar(weight);
                return;
            end
            m = zeros(obj.Dim, k);
            m(1:size(basisE, 1), :) = basisE;
            b = obj.GalileanSpaceBase.subspace(m, weight, true);
        end

        function b = point(obj, position, weight)
            %POINT The point (e1 - x1 e0) ^ (e2 - x2 e0) ^ ..., times weight.
            if nargin < 3
                weight = 1.0;
            end
            dim = obj.Dim;
            n = dim - 1;
            p = nuga.geometry.Vectors.vec(position);
            if size(p, 1) ~= n
                error('nuga:ValueError', 'Position dimension must be %d.', n);
            end
            m = zeros(dim, n);
            for i = 1:n
                m(i, i) = 1.0;
                m(dim, i) = -p(i);
            end
            b = obj.GalileanSpaceBase.subspace(m, weight, false);
        end

        function b = hyperPlane(obj, normal, originDistance, weight)
            %HYPERPLANE The hyperplane normal + originDistance * e0, times weight.
            if nargin < 4
                weight = 1.0;
            end
            dim = obj.Dim;
            n = dim - 1;
            nv = nuga.geometry.Vectors.vec(normal);
            if size(nv, 1) ~= n
                error('nuga:ValueError', 'Normal dimension must be %d.', n);
            end
            v = zeros(dim, 1);
            v(1:n) = nv;
            v(dim) = originDistance;
            b = obj.GalileanSpaceBase.vector(v, 'Weight', weight);
        end

        function b = line(obj, position, direction, weight)
            %LINE A line through position with direction.
            if nargin < 4
                weight = 1.0;
            end
            b = obj.flat(position, obj.EuclideanSpaceBase.vector(nuga.geometry.Vectors.vec(direction)), weight);
        end

        function b = lineFromPlucker(obj, direction, moment, weight)
            %LINEFROMPLUCKER A 3D line from its Pluecker coordinates (C# Line(direction, moment)).
            if nargin < 4
                weight = 1.0;
            end
            if obj.Dim ~= 4
                error('nuga:RuntimeError', 'Plücker line creation is only valid in 3D Euclidean spaces (4D PGA).');
            end
            d = nuga.geometry.Vectors.vec(direction, 3);
            m = nuga.geometry.Vectors.vec(moment, 3);
            dirSq = d.' * d;
            if dirSq < obj.Tolerances.Geometric
                error('nuga:ValueError', 'Direction cannot be zero.');
            end
            p = cross(d, m) / dirSq;
            b = obj.line(p, d, weight);
        end

        function b = direction(obj, direction, weight)
            %DIRECTION An ideal point: the Hodge dual of the plane through the origin with this normal.
            if nargin < 3
                weight = 1.0;
            end
            dim = obj.Dim;
            n = dim - 1;
            d = nuga.geometry.Vectors.vec(direction);
            if size(d, 1) ~= n
                error('nuga:ValueError', 'Direction dimension must be %d.', n);
            end
            v = zeros(dim, 1);
            v(1:n) = d;
            b = obj.GalileanSpaceBase.vector(v, 'Weight', weight).hodgeDual();
        end

        function b = idealLine(obj, normalDirection, weight)
            %IDEALLINE hyperPlane(normalDirection, 0) ^ e0, times weight.
            if nargin < 3
                weight = 1.0;
            end
            b = obj.hyperPlane(normalDirection, 0.0).gaOp(obj.e0()).withScaledWeight(weight);
        end

        function b = flat(obj, center, attitude, weight)
            %FLAT A flat through center with the Euclidean attitude blade (see flatFromPoints for points).
            if nargin < 4
                weight = 1.0;
            end
            dim = obj.Dim;
            n = dim - 1;
            k = attitude.SubspaceDimensions;
            if mod(k, 2) == 0
                parity = -1.0;
            else
                parity = 1.0;
            end
            star = attitude.gaDual(parity);
            kStar = star.SubspaceDimensions;
            if kStar == 0
                b = obj.GalileanSpaceBase.scalar(weight * star.Weight);
                return;
            end
            c = nuga.geometry.Vectors.vec(center);
            a = star.BasisMatrix;
            m = zeros(dim, kStar);
            m(1:n, :) = a(1:n, :);
            for col = 1:kStar
                dist = 0.0;
                for row = 1:n
                    dist = dist + c(row) * a(row, col);
                end
                m(dim, col) = -dist;
            end
            b = obj.GalileanSpaceBase.subspace(m, star.Weight * weight, false);
        end

        function b = flatFromPoints(obj, euclideanSpaceBase, varargin)
            %FLATFROMPOINTS The flat through the points (each a vector argument).
            pts = cellfun(@(p) nuga.geometry.Vectors.vec(p), varargin, 'UniformOutput', false);
            [attitude, center] = euclideanSpaceBase.getAffineFlatAttitudeCenter(pts);
            b = obj.flat(center, attitude);
        end

        % ------------------------------------------------------- primal elements
        function b = dualPoint(obj, position, weight)
            %DUALPOINT Hodge dual of point(position, weight).
            if nargin < 3
                weight = 1.0;
            end
            b = obj.point(position, weight).hodgeDual();
        end

        function b = dualHyperPlane(obj, normal, distance, weight)
            %DUALHYPERPLANE Hodge dual of hyperPlane(normal, distance, weight).
            if nargin < 4
                weight = 1.0;
            end
            b = obj.hyperPlane(normal, distance, weight).hodgeDual();
        end

        function b = dualLine(obj, position, direction, weight)
            %DUALLINE Hodge dual of line(position, direction, weight).
            if nargin < 4
                weight = 1.0;
            end
            b = obj.line(position, direction, weight).hodgeDual();
        end

        function b = dualDirection(obj, direction, weight)
            %DUALDIRECTION The Euclidean direction as a vector of the Galilean space.
            if nargin < 3
                weight = 1.0;
            end
            dim = obj.Dim;
            n = dim - 1;
            d = nuga.geometry.Vectors.vec(direction);
            if size(d, 1) ~= n
                error('nuga:ValueError', 'Direction dimension must be %d.', n);
            end
            v = zeros(dim, 1);
            v(1:n) = d;
            b = obj.GalileanSpaceBase.vector(v, 'Weight', weight);
        end

        function b = dualFlat(obj, center, attitude, weight)
            %DUALFLAT Hodge dual of flat(center, attitude, weight).
            if nargin < 4
                weight = 1.0;
            end
            b = obj.flat(center, attitude, weight).hodgeDual();
        end

        % ------------------------------------------------------------- decoders
        function tf = isIdeal(obj, pgaBlade)
            %ISIDEAL True if the element lies at infinity: e0 ^ X = 0, so the blade has no finite point.
            k = pgaBlade.Grade;
            % The blade contains e0 if the Euclidean parts of its vectors are dependent.
            tf = k > 0 && (k >= obj.Dim || min(svd(pgaBlade.BasisMatrix(1:end-1, :))) <= obj.Tolerances.Geometric);
        end

        function c = decodeCenter(obj, pgaFlat, probe)
            %DECODECENTER The point of a flat nearest to a probe point or to the origin.
            if nargin < 3, probe = zeros(obj.Dim - 1, 1); end
            c = nuga.geometry.Vectors.vec(probe, obj.Dim - 1);
            obj.needFinite(pgaFlat);
            if pgaFlat.Grade == 0, return; end
            % The planes n_j . x + d_j = 0 of the flat are the columns of the basis.
            Q = pgaFlat.BasisMatrix;
            [q, r] = qr(Q(1:end-1, :), 0);
            c = c - q * (r.' \ (Q(1:end-1, :).' * c + Q(end, :).'));
        end

        function a = decodeAttitude(obj, pgaFlat)
            %DECODEATTITUDE The weighted Euclidean attitude of a flat, the inverse of flat.
            n = obj.Dim - 1;
            k = pgaFlat.Grade;
            if k == 0
                star = obj.EuclideanSpaceBase.scalar(pgaFlat.Weight);
            else
                obj.needFinite(pgaFlat);
                star = obj.EuclideanSpaceBase.subspace(pgaFlat.BasisMatrix(1:n, :), pgaFlat.Weight);
            end
            a = star.gaUndual(nuga.geometry.PGaGeometricSpace.paritySign(n - k));
        end

        function s = decodeFlat(obj, pgaFlat, varargin)
            %DECODEFLAT Struct (Attitude, Center) of a finite flat. The centre is the point nearest to a probe point or to the origin.
            s = struct('Attitude', obj.decodeAttitude(pgaFlat), 'Center', obj.decodeCenter(pgaFlat, varargin{:}));
        end

        function c = decodePoint(obj, pgaPoint)
            %DECODEPOINT The position of a finite point.
            obj.needGrade(pgaPoint, obj.Dim - 1, 'A point');
            c = obj.decodeCenter(pgaPoint);
        end

        function d = decodeDirection(obj, pgaPoint)
            %DECODEDIRECTION The weighted direction of an ideal point, the inverse of direction.
            obj.needGrade(pgaPoint, obj.Dim - 1, 'An ideal point');
            if ~obj.isIdeal(pgaPoint)
                error('nuga:ValueError', 'The point is finite, so it is not a direction.');
            end
            v = pgaPoint.hodgeUndual().toVector();
            d = v(1:end-1);
        end

        function s = decodeHyperPlane(obj, pgaPlane)
            %DECODEHYPERPLANE Struct (Normal, OriginDistance, Weight) of a finite hyperplane Weight * (Normal + OriginDistance * e0).
            obj.needGrade(pgaPlane, 1, 'A hyperplane');
            obj.needFinite(pgaPlane);
            v = pgaPlane.toVector();
            w = norm(v(1:end-1));
            s = struct('Normal', v(1:end-1) / w, 'OriginDistance', v(end) / w, 'Weight', w);
        end

        function s = decodeLine3d(obj, pgaLine)
            %DECODELINE3D Struct (Direction, Moment, Weight) of a finite line of the three-dimensional space.
            %   The moment is c x d for a point c of the line.
            if obj.Dim ~= 4
                error('nuga:RuntimeError', 'This function is only valid in 3D Euclidean spaces (4D PGA).');
            end
            obj.needGrade(pgaLine, 2, 'A line');
            d = obj.decodeAttitude(pgaLine).toVector();
            w = norm(d);
            s = struct('Direction', d / w, 'Moment', cross(obj.decodeCenter(pgaLine), d / w), 'Weight', w);
        end

        function m = decodeMotion(obj, motor)
            %DECODEMOTION The nuga.geometry.EuclideanMotion x -> R x + t of a versor. det(R) is -1 for an odd versor.
            n = obj.Dim - 1;
            S = motor.getSimilarityMatrix();
            R = S(1:n, 1:n);
            % The versor maps the plane n + d e0 to R n + (d - R n . t) e0.
            m = nuga.geometry.EuclideanMotion(R, -R * S(n + 1, 1:n).');
        end

        function F = withVelocityField(~, versor, f)
            %WITHVELOCITYFIELD The SimilitudeTangent of a versor whose map moves the points with a nuga.geometry.VelocityField.
            [n, p] = size(f.Linear);
            W = zeros(n + 1, n + 1, p);
            W(1:n, 1:n, :) = f.Angular;
            W(1:n, n + 1, :) = reshape(f.Linear, n, 1, p);
            W(n + 1, 1:n, :) = -reshape(f.Linear, 1, n, p);
            F = nuga.calculus.SimilitudeTangent(versor, zeros(1, p), W);
        end

        function f = velocityField(~, versor)
            %VELOCITYFIELD The nuga.geometry.VelocityField of a versor with rates.
            W = versor.BivectorRates;
            n = size(W, 1) - 1;
            f = nuga.geometry.VelocityField(n, size(W, 3), 'Linear', W(1:n, n + 1, :), 'Angular', W(1:n, 1:n, :));
        end

        % ------------------------------------------------------------- versors
        function s = reflection(obj, pgaFlat)
            %REFLECTION The reflection in a finite flat: in a plane, about a line, or in a point.
            if pgaFlat.Grade == 0, s = obj.identity(); return; end
            obj.needFinite(pgaFlat);
            % The reflections in the planes of the flat commute only if their Euclidean normals are orthogonal. The columns of the basis
            % are orthogonal together with their e0 entries, which is a different condition.
            Q = pgaFlat.BasisMatrix;
            [~, R] = qr(Q(1:end-1, :), 0);
            s = obj.sim(Q / R);
        end

        function s = motorFromBivector(obj, pgaBivector)
            %MOTORFROMBIVECTOR Motor exp(B) of a PGA 2-blade read as bivector coefficients C (generator L = C M).
            %   C# passes the coefficient matrix where an isometry generator is expected; in the
            %   degenerate Galilean metric C is not metric-skew, so the result is not the
            %   exponential of B (CSHARP_UPDATES.md item 11).
            if pgaBivector.SubspaceDimensions ~= 2
                error('nuga:ValueError', 'Generator must be a 2-blade (bivector).');
            end
            s = obj.GalileanSpaceBase.similitudeFromBivectorCoefficientsMatrix(pgaBivector.getBivectorMatrix());
        end

        function b = bivectorFromMotor(obj, motor)
            %BIVECTORFROMMOTOR The 2-blade B with exp(B) = motor (inverse of motorFromBivector).
            %   The logarithm must be simple (a rotation about a line or a translation); a
            %   general screw motion has a non-simple logarithm and raises nuga:ValueError.
            lg = motor.getLogarithmBivector();
            if ~lg.isSimpleBlade()
                error('nuga:ValueError', 'The motor logarithm is not a simple bivector (for example a screw motion).');
            end
            b = obj.GalileanSpaceBase.bivectorSubspaceFromMatrix(lg.CoefficientsMatrix);
        end

        function s = motorInterpolate(obj, motorA, motorB, t)
            %MOTORINTERPOLATE exp(t log(motorB motorA^-1)) motorA; motorA for t <= 0, motorB for t >= 1.
            if t <= 0.0
                s = motorA;
                return;
            end
            if t >= 1.0
                s = motorB;
                return;
            end
            mRel = motorB.compose(motorA.getInverse());
            b = mRel.getLogarithmMatrix() * t;
            s = obj.GalileanSpaceBase.similitudeFromBivectorIsometryGeneratorMatrix(b).compose(motorA);
        end

        function s = motorLookAt3d(obj, position, target, up)
            %MOTORLOOKAT3D Motor placing the camera at position with its local -Z axis towards target.
            if obj.Dim ~= 4
                error('nuga:RuntimeError', 'LookAt motor is only valid in 3D Euclidean spaces (4D PGA).');
            end
            p = nuga.geometry.Vectors.vec(position, 3);
            t = nuga.geometry.Vectors.vec(target, 3);
            upv = nuga.geometry.Vectors.vec(up, 3);
            f = t - p;
            fNorm = sqrt(f.' * f);
            if fNorm < obj.Tolerances.Geometric
                error('nuga:ValueError', 'Position and target are too close.');
            end
            f = f / fNorm;
            r = [f(2) * upv(3) - f(3) * upv(2); f(3) * upv(1) - f(1) * upv(3); f(1) * upv(2) - f(2) * upv(1)];
            rNorm = sqrt(r.' * r);
            if rNorm < obj.Tolerances.Geometric
                error('nuga:ValueError', 'Up vector is parallel to forward vector.');
            end
            r = r / rNorm;
            u = [r(2) * f(3) - r(3) * f(2); r(3) * f(1) - r(1) * f(3); r(1) * f(2) - r(2) * f(1)];
            % Local-to-world rotation: its columns are the images of the local x, y and z axes
            % (C# fills them in as rows, CSHARP_UPDATES.md item 11).
            rot = [r, u, -f];
            s = obj.translation(p).compose(obj.euclideanRotation(rot));
        end

        function s = translation(obj, pgaTranslationVector)
            %TRANSLATION Translation by the Euclidean vector (identity below Tolerances.Geometric).
            a = nuga.geometry.Vectors.vec(pgaTranslationVector);
            aNorm = norm(a);
            if aNorm < obj.Tolerances.Geometric
                s = obj.identity();
                return;
            end
            dim = obj.Dim;
            n = dim - 1;
            normals = zeros(dim, 2);
            normals(1:n, 1) = a(1:n) / aNorm;
            normals(1:n, 2) = a(1:n) / aNorm;
            normals(n + 1, 2) = 0.5 * aNorm;
            s = obj.GalileanSpaceBase.similitude(normals);
        end

        function s = translationFromPoints(obj, fromPoint, toPoint)
            %TRANSLATIONFROMPOINTS Translation taking fromPoint to toPoint.
            n = obj.Dim - 1;
            a = nuga.geometry.Vectors.vec(fromPoint);
            b = nuga.geometry.Vectors.vec(toPoint);
            if size(a, 1) ~= n || size(b, 1) ~= n
                error('nuga:ValueError', 'Points must have dimension %d.', n);
            end
            s = obj.translation(b - a);
        end

        function s = hyperPlaneReflection(obj, euclideanNormal, originDistance)
            %HYPERPLANEREFLECTION Reflection in the hyperplane euclideanNormal + originDistance * e0.
            dim = obj.Dim;
            n = dim - 1;
            nv = nuga.geometry.Vectors.vec(euclideanNormal);
            if size(nv, 1) ~= n
                error('nuga:ValueError', 'Normal dimension must be %d.', n);
            end
            m = zeros(dim, 1);
            m(1:n, 1) = nv;
            m(dim, 1) = originDistance;
            s = obj.sim(m);
        end

        function s = euclideanRotationAroundPoint2d(obj, euclideanPoint, angle)
            %EUCLIDEANROTATIONAROUNDPOINT2D Counterclockwise rotation by angle about a 2D point.
            dim = obj.Dim;
            if dim - 1 ~= 2
                error('nuga:RuntimeError', 'This method is only valid for 2D Euclidean spaces.');
            end
            ang = nuga.geometry.Vectors.angle(angle);
            if abs(ang.RadiansValue) < obj.Tolerances.Geometric
                s = obj.identity();
                return;
            end
            [c, sn] = ang.halfPolarAngle();
            p = nuga.geometry.Vectors.vec(euclideanPoint, 2);
            m = zeros(dim, 2);
            % column 1 is applied last: the hyperplane turned by theta/2 (C# lists the two
            % hyperplanes in the other order and rotates by -theta, CSHARP_UPDATES.md item 11)
            m(1, 2) = 1.0;
            m(2, 2) = 0.0;
            m(1, 1) = c;
            m(2, 1) = sn;
            m(dim, 2) = -p(1);
            m(dim, 1) = -(p(1) * c + p(2) * sn);
            s = obj.sim(m);
        end

        function s = euclideanRotationAroundAxis3d(obj, euclideanPoint, axisDirection, angle)
            %EUCLIDEANROTATIONAROUNDAXIS3D Right-hand rotation by angle about the axis through euclideanPoint.
            dim = obj.Dim;
            if dim - 1 ~= 3
                error('nuga:RuntimeError', 'This method is only valid for 3D Euclidean spaces.');
            end
            ang = nuga.geometry.Vectors.angle(angle);
            if abs(ang.RadiansValue) < obj.Tolerances.Geometric
                s = obj.identity();
                return;
            end
            [d, u, v] = nuga.geometry.PGaGeometricSpace.axisFrame3d(axisDirection, obj.Tolerances.Zero);
            if isempty(d)
                error('nuga:ValueError', 'Axis direction cannot be zero.');
            end
            [c, sn] = ang.halfPolarAngle();
            n1 = u;
            n2 = c * u + sn * v;
            p = nuga.geometry.Vectors.vec(euclideanPoint, 3);
            m = zeros(dim, 2);
            % n1 is applied first, so it is the last column (C# applies n2 first and rotates by
            % -theta, CSHARP_UPDATES.md item 11)
            m(1:3, 2) = n1;
            m(1:3, 1) = n2;
            m(dim, 2) = -(p.' * n1);
            m(dim, 1) = -(p.' * n2);
            s = obj.sim(m);
        end

        function s = screwMotion3d(obj, euclideanAxisPoint, axisDirection, rotationAngle, translationDistance)
            %SCREWMOTION3D Rotation about the axis through euclideanAxisPoint followed by a translation along it.
            dim = obj.Dim;
            if dim - 1 ~= 3
                error('nuga:RuntimeError', 'Screw motion is only valid for 3D Euclidean spaces.');
            end
            ang = nuga.geometry.Vectors.angle(rotationAngle);
            needsRot = abs(ang.RadiansValue) > obj.Tolerances.Geometric;
            needsTr = abs(translationDistance) > obj.Tolerances.Geometric;
            if ~needsRot && ~needsTr
                s = obj.identity();
                return;
            end
            [d, u, v] = nuga.geometry.PGaGeometricSpace.axisFrame3d(axisDirection, obj.Tolerances.Zero);
            if isempty(d)
                error('nuga:ValueError', 'Axis direction cannot be zero.');
            end
            cols = zeros(dim, 0);
            if needsRot
                [c, sn] = ang.halfPolarAngle();
                n1 = u;
                n2 = c * u + sn * v;
                p = nuga.geometry.Vectors.vec(euclideanAxisPoint, 3);
                c1 = zeros(dim, 1);
                c1(1:3) = n1;
                c1(dim) = -(p.' * n1);
                c2 = zeros(dim, 1);
                c2(1:3) = n2;
                c2(dim) = -(p.' * n2);
                cols = [cols, c2, c1];   % n1 applied first (see euclideanRotationAroundAxis3d)
            end
            if needsTr
                c1 = zeros(dim, 1);
                c1(1:3) = d;
                c2 = zeros(dim, 1);
                c2(1:3) = d;
                c2(dim) = translationDistance / 2.0;
                cols = [cols, c1, c2];
            end
            s = obj.sim(cols);
        end

        function s = euclideanRotation(obj, euclideanRotation)
            %EUCLIDEANROTATION Versor of an n x n Euclidean rotation matrix (e0 fixed).
            dim = obj.Dim;
            n = dim - 1;
            r = double(euclideanRotation);
            if ~isequal(size(r), [n, n])
                error('nuga:ValueError', 'Rotation matrix must match Euclidean dimensions.');
            end
            m = zeros(dim, dim);
            m(1:n, 1:n) = r;
            m(n + 1, n + 1) = 1.0;
            s = obj.GalileanSpaceBase.similitudeFromIsometryMatrix(m, 1.0);
        end

        function s = euclideanRotationFromQuaternion3d(obj, quaternion)
            %EUCLIDEANROTATIONFROMQUATERNION3D Rotation x -> q*x*conj(q) of a quaternion, normalized first.
            %   quaternion is a numeric [w x y z] or a nuga.linalg.Quaternion.
            if obj.Dim - 1 ~= 3
                error('nuga:RuntimeError', 'This method is only valid for 3D Euclidean spaces.');
            end
            q = nuga.geometry.Vectors.quaternion(quaternion);
            if norm(q) < obj.Tolerances.Zero
                error('nuga:ValueError', 'Quaternion cannot be zero.');
            end
            s = obj.euclideanRotation(nuga.geometry.Vectors.quaternionRotationMatrix(q));
        end

        function s = motorFromDualQuaternion3d(obj, dualQuaternion)
            %MOTORFROMDUALQUATERNION3D Rigid motion of a nuga.geometry.DualQuaternion (rotation, then translation).
            [r, t] = nuga.geometry.Vectors.rotationTranslation(dualQuaternion);
            s = obj.translation(t).compose(obj.euclideanRotationFromQuaternion3d(r));
        end

        function s = pointReflection(obj, euclideanPoint)
            %POINTREFLECTION Reflection in a point: the reflections in the hyperplanes x_i = p_i.
            dim = obj.Dim;
            n = dim - 1;
            p = nuga.geometry.Vectors.vec(euclideanPoint);
            if size(p, 1) ~= n
                error('nuga:ValueError', 'Point dimension must be %d.', n);
            end
            m = zeros(dim, n);
            for i = 1:n
                m(i, i) = 1.0;
                % the hyperplane x_i = p_i is e_i - p_i e0 (C# writes +p_i, CSHARP_UPDATES.md item 11)
                m(dim, i) = -p(i);
            end
            s = obj.sim(m);
        end

        function s = lineReflection3d(obj, pointOnLine, lineDirection)
            %LINEREFLECTION3D Half-turn about the 3D line through pointOnLine with lineDirection.
            dim = obj.Dim;
            if dim - 1 ~= 3
                error('nuga:RuntimeError', 'Line reflection is only valid for 3D Euclidean spaces.');
            end
            [d, u, v] = nuga.geometry.PGaGeometricSpace.axisFrame3d(lineDirection, obj.Tolerances.Zero);
            if isempty(d)
                error('nuga:ValueError', 'Line direction cannot be zero.');
            end
            p = nuga.geometry.Vectors.vec(pointOnLine, 3);
            m = zeros(dim, 2);
            m(1:3, 1) = u;
            m(1:3, 2) = v;
            m(dim, 1) = -(p.' * u);
            m(dim, 2) = -(p.' * v);
            s = obj.sim(m);
        end

        function s = glideReflection(obj, euclideanNormal, originDistance, translationVector)
            %GLIDEREFLECTION Reflection in a hyperplane followed by a translation parallel to it.
            dim = obj.Dim;
            n = dim - 1;
            nv = nuga.geometry.Vectors.vec(euclideanNormal);
            t = nuga.geometry.Vectors.vec(translationVector);
            if size(nv, 1) ~= n || size(t, 1) ~= n
                error('nuga:ValueError', 'Vectors must have dimension %d.', n);
            end
            tNorm = norm(t);
            if tNorm < obj.Tolerances.Geometric
                s = obj.hyperPlaneReflection(nv, originDistance);
                return;
            end
            if abs(nv.' * t) > obj.Tolerances.Geometric
                error('nuga:ValueError', 'Translation vector must be orthogonal to the plane normal for a proper glide reflection.');
            end
            m = zeros(dim, 3);
            m(1:n, 1) = nv;
            m(dim, 1) = originDistance;
            tDir = t / tNorm;
            m(1:n, 2) = tDir;
            m(1:n, 3) = tDir;
            m(dim, 3) = 0.5 * tNorm;
            s = obj.sim(m);
        end

        function s = motorToAlignPlanes(obj, normalA, distA, normalB, distB)
            %MOTORTOALIGNPLANES Motor mapping the oriented plane normalA + distA e0 onto normalB + distB e0 (unit normals).
            %   Generic case: the reflection in plane A, then in the bisector plane
            %   (nA + nB)/|nA + nB|. Anti-parallel normals: a half-turn about a line of the
            %   mid-plane (reflections in nA + (distA - distB)/2 e0 and in a plane orthogonal to
            %   it). See CSHARP_UPDATES.md item 11 for the C# differences.
            dim = obj.Dim;
            n = dim - 1;
            na = nuga.geometry.Vectors.vec(normalA);
            nb = nuga.geometry.Vectors.vec(normalB);
            if size(na, 1) ~= n || size(nb, 1) ~= n
                error('nuga:ValueError', 'Normals must have dimension %d.', n);
            end
            bis = na + nb;
            bisSq = bis.' * bis;
            m = zeros(dim, 2);
            if bisSq < obj.Tolerances.Geometric
                ortho = zeros(n, 1);
                [~, maxIdx] = max(abs(na));
                ortho(mod(maxIdx, n) + 1) = 1.0;
                tangent = ortho - (ortho.' * na) * na;
                tangent = tangent / norm(tangent);
                m(1:n, 2) = na;
                m(dim, 2) = (distA - distB) / 2.0;
                m(1:n, 1) = tangent;
                s = obj.sim(m);
                return;
            end
            mag = sqrt(bisSq);
            % the last column is applied first: plane A, then the bisector plane
            m(1:n, 2) = na;
            m(dim, 2) = distA;
            m(1:n, 1) = bis / mag;
            m(dim, 1) = (distA + distB) / mag;
            s = obj.sim(m);
        end
    end

    methods (Hidden)
        function s = sim(obj, normals)
            %SIM CanonicalSimilitude of the normals (columns) with scale 1.
            s = nuga.CanonicalSimilitude(obj.GalileanSpaceBase, normals, 1.0);
        end

        function s = identity(obj)
            %IDENTITY The identity similitude (no reflections).
            s = obj.GalileanSpaceBase.similitude(zeros(obj.Dim, 0));
        end
    end

    methods
        % ------------------------------------ affine maps, homographies and cameras

        function f = affineMap(obj, linear, translation, outputSpace)
            %AFFINEMAP The nuga.geometry.PGaProjectiveMap x -> L x + t. L and t can be []. L need not be invertible or square.
            if nargin < 2, linear = []; end
            if nargin < 3, translation = []; end
            if nargin < 4, outputSpace = []; end
            rows = [];
            if ~isempty(outputSpace), rows = outputSpace.Dim - 1; end
            A = nuga.geometry.PGaProjectiveMap.affineMatrix(obj.Dim - 1, linear, translation, rows);
            if isempty(outputSpace), outputSpace = obj.ofDimensions(size(A, 1) - 1); end
            f = nuga.geometry.PGaProjectiveMap(obj, outputSpace, A);
        end

        function f = motorMap(obj, motor)
            %MOTORMAP The map of a versor. With it, a motor can be combined with a camera or an affine map.
            m = obj.decodeMotion(motor);
            f = obj.affineMap(m.Rotation, m.Translation);
        end

        function f = homography(obj, matrix, outputSpace)
            %HOMOGRAPHY The map (x, 1) -> H (x, 1) of homogeneous coordinates, for an invertible matrix H.
            if nargin < 3, outputSpace = obj; end
            f = nuga.geometry.PGaProjectiveMap(obj, outputSpace, matrix);
            if ~f.Outermorphism.IsInvertible, error('nuga:ValueError', 'The matrix of a homography must be invertible.'); end
        end

        function f = pinholeCamera(obj, calibration, rotation, translation, imageSpace)
            %PINHOLECAMERA The camera (u, 1) ~ K (R x + t), which maps to a space with one dimension less.
            %   f = pga.pinholeCamera(K, R, t, imageSpace). R and t take the coordinates of the world to those of the camera,
            %   which looks along its last axis. K is the calibration matrix. R and t can be [].
            if nargin < 3, rotation = []; end
            if nargin < 4, translation = []; end
            if nargin < 5, imageSpace = []; end
            n = obj.Dim - 1;
            if n < 2 || ~isequal(size(calibration), [n, n])
                error('nuga:ValueError', 'The calibration matrix must have the size %d x %d.', n, n);
            end
            A = nuga.geometry.PGaProjectiveMap.affineMatrix(n, rotation, translation, n);
            if isempty(imageSpace), imageSpace = obj.ofDimensions(n - 1); end
            f = nuga.geometry.PGaProjectiveMap(obj, imageSpace, double(calibration) * A(1:n, :));
            if f.Outermorphism.Rank < n, error('nuga:ValueError', 'The calibration and the rotation must be invertible.'); end
        end
    end

    methods (Hidden)
        function s = ofDimensions(obj, n)
            %OFDIMENSIONS This space if it has n dimensions, else a new one.
            s = obj;
            if n ~= obj.Dim - 1, s = nuga.geometry.PGaGeometricSpace.create(n); end
        end

        function needFinite(obj, pgaBlade)
            %NEEDFINITE Raise an error for an element at infinity.
            if obj.isIdeal(pgaBlade)
                error('nuga:ValueError', 'The element lies at infinity, so it has no position.');
            end
        end

        function needGrade(~, pgaBlade, k, what)
            %NEEDGRADE Raise an error for a blade of another grade.
            if pgaBlade.Grade ~= k
                error('nuga:ValueError', '%s is a blade of grade %d.', what, k);
            end
        end
    end

    methods (Static, Hidden)
        function s = paritySign(k)
            %PARITYSIGN -1 for an even number and 1 for an odd one, the sign of the dual in flat.
            s = 1 - 2 * (mod(k, 2) == 0);
        end
    end

    methods (Static, Hidden)
        function [d, u, v] = axisFrame3d(axisDirection, zeroTol)
            %AXISFRAME3D Unit axis d and unit u, v with (u, v, d) right-handed (C# inline code); all [] for a zero axis.
            a = nuga.geometry.Vectors.vec(axisDirection, 3);
            axisNorm = norm(a);
            if axisNorm < zeroTol
                d = [];
                u = [];
                v = [];
                return;
            end
            d = a / axisNorm;
            if abs(d(1)) < abs(d(2))
                if abs(d(1)) < abs(d(3))
                    u = [0.0; -d(3); d(2)];
                else
                    u = [-d(2); d(1); 0.0];
                end
            else
                if abs(d(2)) < abs(d(3))
                    u = [d(3); 0.0; -d(1)];
                else
                    u = [-d(2); d(1); 0.0];
                end
            end
            u = u / norm(u);
            v = [d(2) * u(3) - d(3) * u(2); d(3) * u(1) - d(1) * u(3); d(1) * u(2) - d(2) * u(1)];
        end
    end
end
