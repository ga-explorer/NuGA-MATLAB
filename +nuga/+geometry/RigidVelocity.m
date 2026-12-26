classdef RigidVelocity
    %RIGIDVELOCITY The velocity of a moving body: the velocity field v(x) = a + W x + r x.
    %   v = nuga.geometry.RigidVelocity(a, W, r). a is the velocity of the point at the origin, W the skew-symmetric angular part,
    %   and r (default 0) the relative rate of the lengths. In three dimensions the field with r = 0 is a screw.
    %
    %   Example
    %     v = nuga.geometry.RigidVelocity([0; 0; 1], [0 -2 0; 2 0 0; 0 0 0]);
    %     v.angularVelocity()     % (0, 0, 2)
    %     v.pitch()               % 0.5
    %
    %   See also nuga.geometry.EuclideanMotion, nuga.geometry.VelocityField.

    properties (SetAccess = private)
        Linear
        Angular
        Scale = 0
    end

    methods
        function obj = RigidVelocity(linear, angular, scale)
            if ~isequal(size(angular), numel(linear) * [1 1])
                error('nuga:ValueError', 'The angular part needs the size of the linear part.');
            end
            obj.Linear = linear(:);
            obj.Angular = angular;
            if nargin > 2, obj.Scale = scale; end
        end

        function v = at(obj, x)
            %AT The velocity of the point of the body that is at the position x now.
            v = obj.Linear + obj.Angular * x(:) + obj.Scale * x(:);
        end

        function s = angularSpeed(obj)
            %ANGULARSPEED The usual angular speed in two and three dimensions.
            s = norm(obj.Angular, 'fro') / sqrt(2);
        end

        function w = angularVelocity(obj)
            %ANGULARVELOCITY The vector w with W x = w x x, in three dimensions.
            if numel(obj.Linear) ~= 3
                error('nuga:RuntimeError', 'This quantity is defined in three dimensions only.');
            end
            w = [obj.Angular(3, 2); obj.Angular(1, 3); obj.Angular(2, 1)];
        end

        function h = pitch(obj)
            %PITCH The advance along the screw axis for each radian. It is infinite for a translation.
            w = obj.angularVelocity();
            if any(w), h = sum(w .* obj.Linear) / sum(w .^ 2);
            elseif any(obj.Linear), h = Inf;
            else, h = 0;
            end
        end

        function c = axisPoint(obj)
            %AXISPOINT The point of the screw axis nearest to the origin.
            w = obj.angularVelocity();
            if ~any(w), error('nuga:ValueError', 'A translation has no screw axis at a finite position.'); end
            c = cross(w, obj.Linear) / sum(w .^ 2);
        end

        function v = inBody(obj, m)
            %INBODY The same velocity in the coordinates of the body, whose position is the EuclideanMotion m.
            R = m.Rotation;
            v = nuga.geometry.RigidVelocity(R.' * obj.at(m.Translation) / m.ScalingFactor, R.' * obj.Angular * R, obj.Scale);
        end
    end
end
