classdef (Abstract) MotionModel < handle
    %MOTIONMODEL What PGA and CGA have in common: versors as Euclidean motions, and the velocity fields of moving versors.
    %   A nuga.calculus.SimilitudeTangent describes a versor that changes with one or more parameters.
    %
    %   Example
    %     pga = nuga.geometry.PGaGeometricSpace.create(3);
    %     g = nuga.geometry.PGaCalculus(pga, 1);
    %     angle = nuga.calculus.ScalarJet.fromRates(0.3, 2);                   % an angle that grows by 2 per second
    %     v = pga.getVelocity(g.euclideanRotationAroundAxis3d([1; 0; 0], [0; 0; 1], angle));
    %     v.angularSpeed()                                                    % 2
    %
    %   See also nuga.geometry.PGaGeometricSpace, nuga.geometry.CanonicalCGaGeometricSpace, nuga.geometry.GeometryCalculus.

    methods (Abstract)
        m = decodeMotion(obj, versor)
        F = withVelocityField(obj, versor, field)
        f = velocityField(obj, versor)
    end

    methods
        function s = motionVersor(obj, m)
            %MOTIONVERSOR The versor of a nuga.geometry.EuclideanMotion, the inverse of decodeMotion.
            %   PGA has no scaling, so it needs the scaling factor 1.
            s = obj.translation(m.Translation).compose(obj.euclideanRotation(m.Rotation));
            if m.ScalingFactor == 1, return; end
            if isa(obj, 'nuga.geometry.PGaGeometricSpace')
                error('nuga:ValueError', 'PGA versors are Euclidean motions, without scaling.');
            end
            s = s.compose(obj.scaling(m.ScalingFactor));
        end

        function v = getVelocity(obj, versor, direction, inBody)
            %GETVELOCITY getVelocity(versor, k, inBody): the RigidVelocity of a moving body along the direction k (default 1).
            %   The result is in the fixed frame, or in the frame of the body if inBody is true.
            if nargin < 3, direction = 1; end
            f = obj.velocityField(versor);
            a = f.Linear(:, direction); W = f.Angular(:, :, direction); r = f.Scale(direction); b = f.Special(:, direction);
            if max(abs(b)) > obj.Tolerances.Geometric * nuga.calculus.Tangent.largest(a, W, r, b)
                error('nuga:ValueError', 'The map does not stay a Euclidean similarity in this direction.');
            end
            v = nuga.geometry.RigidVelocity(a, W, r);
            if nargin > 3 && inBody, v = v.inBody(obj.decodeMotion(versor.Value)); end
        end
    end
end
