classdef (Abstract) GeometryCalculus
    %GEOMETRYCALCULUS Versors, encoders and decoders of a geometric space for arguments with rates.
    %   Use the subclasses nuga.geometry.PGaCalculus and nuga.geometry.CGaCalculus. The functions have the names of the functions
    %   of the space.
    %
    %   Positions and directions are vectors, plain or as a nuga.calculus.VectorTangent of the Euclidean space. Numbers and angles
    %   are plain or a nuga.calculus.ScalarJet. Blades are plain or a nuga.calculus.SubspaceTangent. Plain arguments count as
    %   constants.
    %
    %   The value of a result comes from the function of the geometric space. For encoders and versors the rates come from the
    %   velocity field of the moving object. The general outer product would give the same rates with a larger error, because the
    %   vectors of an object far from the origin are nearly parallel.
    %
    %   See also nuga.geometry.PGaCalculus, nuga.geometry.CGaCalculus, nuga.geometry.MotionModel, nuga.calculus.Tangent.

    properties (SetAccess = private)
        Model               % the geometric space
        DirectionCount      % the number of directions of the rates
    end

    properties (Dependent)
        EuclideanSpace
    end

    properties (SetAccess = private, Hidden)
        N                   % the Euclidean dimension
    end

    methods
        function obj = GeometryCalculus(model, count)
            if isa(count, 'nuga.calculus.ScalarJet')
                count = numel(count.Coefficients) - 1;
            elseif isa(count, 'nuga.calculus.Tangent')
                count = count.DirectionCount;
            end
            obj.Model = model;
            obj.DirectionCount = count;
            obj.N = model.EuclideanSpaceBase.Dimensions;
        end

        function s = get.EuclideanSpace(obj), s = obj.Model.EuclideanSpaceBase; end

        % ------------------------------------------------------------- versors of motions
        function F = translation(obj, vector)
            %TRANSLATION The translation by a vector.
            [t, dt] = obj.vector(vector);
            F = obj.moving(obj.Model.translation(t), 'Linear', dt);
        end

        function F = translationFromPoints(obj, fromPoint, toPoint)
            %TRANSLATIONFROMPOINTS The translation that maps one point to another.
            [a, da] = obj.vector(fromPoint);
            [b, db] = obj.vector(toPoint);
            F = obj.translation(obj.tangent(b - a, db - da));
        end

        function F = hyperPlaneReflection(obj, normal, distance)
            %HYPERPLANEREFLECTION The reflection in a plane, with the sign convention of the space for the distance.
            n = obj.vector(normal);
            [~, ~, f] = obj.plane(normal, distance);
            F = obj.Model.withVelocityField(obj.Model.hyperPlaneReflection(n, obj.number(distance)), f);
        end

        function F = pointReflection(obj, point)
            %POINTREFLECTION The reflection in a point.
            [x, dx] = obj.vector(point);
            F = obj.moving(obj.Model.pointReflection(x), 'Linear', 2 * dx);
        end

        function F = euclideanRotationAroundPoint2d(obj, point, angle)
            %EUCLIDEANROTATIONAROUNDPOINT2D The rotation about a point of the plane.
            [x, dx] = obj.vector(point);
            versor = obj.Model.euclideanRotationAroundPoint2d(x, obj.number(angle));
            [R, W] = obj.turn2d(angle);
            F = obj.Model.withVelocityField(versor, nuga.geometry.VelocityField.aboutPoint(W, R, x, dx));
        end

        function F = euclideanRotationAroundAxis3d(obj, point, axis, angle)
            %EUCLIDEANROTATIONAROUNDAXIS3D The rotation about an axis through a point.
            [x, dx] = obj.vector(point);
            versor = obj.Model.euclideanRotationAroundAxis3d(x, obj.vector(axis), obj.number(angle));
            [R, W] = obj.turn3d(axis, angle);
            F = obj.Model.withVelocityField(versor, nuga.geometry.VelocityField.aboutPoint(W, R, x, dx));
        end

        function F = screwMotion3d(obj, point, axis, angle, distance)
            %SCREWMOTION3D The rotation about an axis and the translation by a distance along it.
            [x, dx] = obj.vector(point);
            [a, da] = obj.vector(axis);
            [h, dh] = obj.number(distance);
            versor = obj.Model.screwMotion3d(x, a, obj.number(angle), h);
            [R, W] = obj.turn3d(axis, angle);
            [d, dd] = nuga.geometry.VelocityField.unit(a, da, 0);
            f = nuga.geometry.VelocityField.aboutPoint(W, R, x, dx);
            F = obj.Model.withVelocityField(versor, f.afterTranslation(h * d, d * dh + h * dd));
        end

        function F = euclideanRotation(obj, rotation)
            %EUCLIDEANROTATION The rotation about the origin of a rotation matrix or of a similitude of the Euclidean space with scale 1.
            if isa(rotation, 'nuga.calculus.SimilitudeTangent')
                F = obj.moving(obj.Model.euclideanRotation(rotation.Value.getIsometryMatrix()), 'Angular', rotation.BivectorRates);
            else
                if ~isnumeric(rotation), rotation = rotation.getIsometryMatrix(); end
                F = obj.moving(obj.Model.euclideanRotation(rotation));
            end
        end

        function F = lineReflection3d(obj, point, direction)
            %LINEREFLECTION3D The half turn about a line.
            [x, dx] = obj.vector(point);
            versor = obj.lineReflectionOf(x, obj.vector(direction));
            [R, W] = obj.turn3d(direction, pi);
            F = obj.Model.withVelocityField(versor, nuga.geometry.VelocityField.aboutPoint(W, R, x, dx));
        end

        function F = glideReflection(obj, normal, distance, translation)
            %GLIDEREFLECTION The reflection in a plane and a translation along it.
            [n, dn] = obj.vector(normal);
            [t, dt] = obj.vector(translation);
            largest = @(x) nuga.calculus.Tangent.largest(x);
            if largest(dn.' * t + dt.' * n) > 1e-8 * (norm(n) * largest(dt) + norm(t) * largest(dn))
                error('nuga:ValueError', 'The translation must stay orthogonal to the plane normal.');
            end
            versor = obj.glideReflectionOf(n, obj.number(distance), t);
            [~, ~, f] = obj.plane(normal, distance);
            F = obj.Model.withVelocityField(versor, f.afterTranslation(t, dt));
        end

        function F = motorToAlignPlanes(obj, normalA, distanceA, normalB, distanceB)
            %MOTORTOALIGNPLANES The motor that maps the plane A to the plane B.
            [a, da] = obj.vector(normalA); a = obj.tangent(a, da);
            [b, db] = obj.vector(normalB); b = obj.tangent(b, db);
            x = obj.jet(distanceA); y = obj.jet(distanceB);
            versor = obj.motorToAlignPlanesOf(a.Value, x.Value, b.Value, y.Value);
            x = x / norm(a); a = a / norm(a);
            y = y / norm(b); b = b / norm(b);
            bisector = a + b;
            if norm(bisector.Value) <= sqrt(obj.Model.Tolerances.Geometric)
                error('nuga:ValueError', 'The motor that aligns two opposite planes jumps, so it has no derivative.');
            end
            [R, t, second] = obj.plane(bisector, x + y);
            [~, ~, first] = obj.plane(a, x);
            F = obj.Model.withVelocityField(versor, nuga.geometry.VelocityField.compose(second, R, t, first));
        end
    end

    methods (Abstract, Hidden)
        s = planeSign(obj)      % the sign of the distance of a plane in this space: n.x = s d
    end

    methods (Hidden)
        function s = lineReflectionOf(obj, varargin), s = obj.Model.lineReflection3d(varargin{:}); end
        function s = glideReflectionOf(obj, varargin), s = obj.Model.glideReflection(varargin{:}); end
        function s = motorToAlignPlanesOf(obj, varargin), s = obj.Model.motorToAlignPlanes(varargin{:}); end

        function [x, dx] = vector(obj, v)
            %VECTOR The value and the rates of a vector of the Euclidean space.
            if ~isa(v, 'nuga.calculus.VectorTangent')
                x = nuga.geometry.Vectors.vec(v, obj.N);
                dx = zeros(obj.N, obj.DirectionCount);
                return;
            end
            x = v.Value; dx = v.Rates;
            if ~isequal(size(dx), [obj.N, obj.DirectionCount])
                error('nuga:ValueError', 'The vector needs %d entries and rates for %d directions.', obj.N, obj.DirectionCount);
            end
        end

        function [s, ds] = number(obj, s)
            %NUMBER The value and the rates of a number.
            [s, ds] = nuga.calculus.Tangent.split(s, obj.DirectionCount);
        end

        function s = jet(obj, s)
            %JET A number as a ScalarJet.
            [v, dv] = obj.number(s);
            s = nuga.calculus.ScalarJet.fromRates(v, dv);
        end

        function a = blade(obj, a)
            %BLADE A blade as a SubspaceTangent.
            if ~isa(a, 'nuga.calculus.SubspaceTangent')
                a = nuga.calculus.SubspaceTangent(a, zeros(1, obj.DirectionCount), zeros(a.BaseSpace.Dimensions, a.Grade, obj.DirectionCount));
            elseif a.DirectionCount ~= obj.DirectionCount
                error('nuga:ValueError', 'The arguments have rates for different numbers of directions.');
            end
        end

        function x = tangent(obj, v, dv), x = nuga.calculus.VectorTangent(obj.EuclideanSpace, v, dv); end

        function F = moving(obj, versor, varargin)
            %MOVING A versor whose velocity field has the given parts.
            F = obj.Model.withVelocityField(versor, nuga.geometry.VelocityField(obj.N, obj.DirectionCount, varargin{:}));
        end

        function [R, t, f] = plane(obj, normal, distance)
            %PLANE The reflection in a plane as a Euclidean motion with its field.
            [n, dn] = obj.vector(normal);
            [d, dd] = obj.number(distance);
            s = obj.planeSign();
            [R, t, f] = nuga.geometry.VelocityField.planeReflection(n, dn, s * d, s * dd);
        end

        function [R, W] = turn2d(obj, angle)
            [t, dt] = obj.number(angle);
            z = zeros(2, obj.DirectionCount);
            [R, W] = nuga.geometry.VelocityField.rotationInPlane([1; 0], z, [0; 1], z, t, dt, 0);
        end

        function [R, W] = turn3d(obj, axis, angle)
            [a, da] = obj.vector(axis);
            [t, dt] = obj.number(angle);
            [R, W] = nuga.geometry.VelocityField.rotationAboutAxis(a, da, t, dt, obj.Model.Tolerances.Zero);
        end

        function [a, center] = attitudeAndCenter(obj, points)
            %ATTITUDEANDCENTER The attitude and the centroid of the flat through points.
            [x, dx] = obj.columns(points);
            [attitude, c] = obj.EuclideanSpace.getAffineFlatAttitudeCenter(num2cell(x, 1));
            dc = reshape(mean(dx, 2), obj.N, obj.DirectionCount);
            if attitude.Grade == 0
                a = obj.blade(attitude);
            else
                a = obj.frameOfPoints(x, dx, attitude, c, dc);
            end
            center = obj.tangent(c, dc);
        end

        function [x, dx] = columns(obj, points)
            %COLUMNS Points as the columns of a matrix, and their rates as pages.
            x = zeros(obj.N, numel(points));
            dx = zeros(obj.N, numel(points), obj.DirectionCount);
            for i = 1:numel(points)
                [x(:, i), d] = obj.vector(points{i});
                dx(:, i, :) = reshape(d, obj.N, 1, obj.DirectionCount);
            end
        end

        function a = frameOfPoints(obj, x, dx, attitude, origin, dOrigin)
            %FRAMEOFPOINTS The attitude of the differences of points and an origin, with its rates.
            Q = attitude.BasisMatrix;
            x = x - origin;
            F = Q.' * x;
            inverse = pinv(F); volume = pinv(x);
            p = obj.DirectionCount;
            dN = zeros(obj.N, size(Q, 2), p);
            rho = zeros(1, p);
            limit = 1e-8 * nuga.calculus.Tangent.largest(dx - reshape(dOrigin, obj.N, 1, p));
            for k = 1:p
                d = dx(:, :, k) - dOrigin(:, k);
                across = d - Q * (Q.' * d);
                n = across * inverse;
                if nuga.calculus.Tangent.largest(n * F - across) > limit
                    error('nuga:ValueError', 'The points leave the common flat, whose dimension changes in this direction.');
                end
                dN(:, :, k) = n;
                % The weight is the volume of the differences, the product of their singular values.
                rho(k) = nuga.calculus.MatrixFunctions.traceOfProduct(volume, d);
            end
            a = nuga.calculus.SubspaceTangent(attitude, rho, dN);
        end
    end

    methods (Static, Hidden)
        function W = spin(a)
            %SPIN The angular rates of a blade.
            Q = a.Value.BasisMatrix;
            W = nuga.calculus.MatrixFunctions.pages(@(n) n * Q.' - Q * n.', a.BasisRates);
            if isempty(Q), W = zeros(size(Q, 1), size(Q, 1), a.DirectionCount); end
        end

        function j = largestOffset(offsets, usable)
            %LARGESTOFFSET A basis vector with a large offset, or 0.
            %   The offsets of planes far from the origin are large, and so are their rates. A multiple of this vector can take their
            %   place, which changes the rates only inside the span. Without it, the projection out of the span would lose digits.
            [s, j] = max(abs(offsets(:)) .* usable(:));
            if isempty(j) || ~(s > 0.5), j = 0; end
        end
    end
end
