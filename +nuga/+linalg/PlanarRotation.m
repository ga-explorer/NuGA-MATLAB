classdef PlanarRotation < nuga.linalg.DirectedMap
    %PLANARROTATION The rotation of R^n in one oriented plane.
    %   f = nuga.linalg.PlanarRotation(u, v, angle) turns u towards v by angle (radians); u and
    %   v must be orthonormal. All vectors orthogonal to the plane stay fixed.
    %
    %     PlanarRotation.fromSpanningVectors(a, b)          turns the direction of a into that of b
    %     PlanarRotation.fromSpanningVectors(a, b, angle)   from a towards b by the given angle
    %     PlanarRotation.fromAxes(n, i, j, angle)           in the coordinate plane (e_i, e_j)
    %
    %   Example
    %     f = nuga.linalg.PlanarRotation.fromSpanningVectors([1 0 0 0], [1 1 1 1]);
    %     f.apply([1; 0; 0; 0])                  % [0.5; 0.5; 0.5; 0.5]
    %     f.withAngle(-f.Angle).toMatrix() - f.inverse().toMatrix()    % zero
    %
    %   See also nuga.linalg.MapSequence, nuga.linalg.DirectedMap.

    properties (SetAccess = immutable)
        U       % first unit vector of the plane (column)
        V       % second unit vector of the plane, orthogonal to U
        Angle   % angle in radians, from U towards V
    end

    methods
        function obj = PlanarRotation(u, v, angle)
            %PLANARROTATION PlanarRotation(u, v, angle) with orthonormal u and v.
            if nargin > 0
                obj.U = double(u(:));
                obj.V = double(v(:));
                obj.Angle = double(angle);
            end
        end

        function Y = apply(obj, X)
            %APPLY Rotate the columns of X.
            a = obj.U.' * X;
            b = obj.V.' * X;
            s = sin(obj.Angle);
            versine = 2 * sin(obj.Angle / 2) ^ 2;       % 1 - cos(angle) without cancellation
            Y = X + obj.U * (-versine * a - s * b) + obj.V * (s * a - versine * b);
        end

        function g = inverse(obj)
            %INVERSE The rotation by the opposite angle.
            g = nuga.linalg.PlanarRotation(obj.U, obj.V, -obj.Angle);
        end

        function g = withAngle(obj, angle)
            %WITHANGLE The rotation in the same plane by another angle.
            g = nuga.linalg.PlanarRotation(obj.U, obj.V, angle);
        end

        function Y = project(obj, X)
            %PROJECT Orthogonal projections of the columns of X on the plane of rotation.
            Y = obj.U * (obj.U.' * X) + obj.V * (obj.V.' * X);
        end

        function g = reflections(obj)
            %REFLECTIONS The two hyperplane reflections whose product is this rotation, as a MapSequence.
            half = 0.5 * obj.Angle;
            g = nuga.linalg.MapSequence(obj.Dimension, {nuga.linalg.HyperplaneReflection(obj.U), ...
                nuga.linalg.HyperplaneReflection(cos(half) * obj.U + sin(half) * obj.V)});
        end

        function g = interpolateTo(obj, target, t)
            %INTERPOLATETO Turn the plane and the angle of this rotation into those of target, for t from 0 to 1.
            first = nuga.linalg.PlanarRotation.fromSpanningVectors(obj.U, target.U);
            second = nuga.linalg.PlanarRotation.fromSpanningVectors(first.apply(obj.V), target.V);
            % The second turn fixes target.U only if its plane is orthogonal to it. This matters for
            % opposite vectors, where fromSpanningVectors takes any plane.
            if abs(second.V.' * target.U) > 1e-12 && obj.Dimension > 2
                basis = orth([target.U, second.U]);
                [~, order] = sort(abs(target.U) + abs(target.V));
                for i = order.'
                    e = zeros(obj.Dimension, 1);
                    e(i) = 1.0;
                    r = e - basis * (basis.' * e);
                    if norm(r) >= 1e-3
                        break;
                    end
                end
                r = r - basis * (basis.' * r);
                second = nuga.linalg.PlanarRotation(second.U, r / norm(r), second.Angle);
            end
            first = first.withAngle(t * first.Angle);
            second = second.withAngle(t * second.Angle);
            moved = second.apply(first.apply([obj.U, obj.V]));
            u = obj.unit(moved(:, 1));
            g = nuga.linalg.PlanarRotation(u, obj.orthogonalUnit(u, moved(:, 2)), ...
                (1 - t) * obj.Angle + t * target.Angle);
        end
    end

    methods (Static)
        function obj = fromSpanningVectors(a, b, angle)
            %FROMSPANNINGVECTORS In the plane of a and b, from a towards b, by default by the angle between them.
            %   Opposite vectors turn by pi in any plane through a; parallel vectors give the identity.
            u = nuga.linalg.DirectedMap.unit(a, 'source vector');
            w = nuga.linalg.DirectedMap.unit(b, 'target vector');
            v = nuga.linalg.DirectedMap.orthogonalUnit(u, w);
            if isempty(v)
                [~, i] = min(abs(u));
                e = zeros(numel(u), 1);
                e(i) = 1.0;
                v = nuga.linalg.DirectedMap.orthogonalUnit(u, e);
            end
            if nargin < 3 || isempty(angle)
                angle = nuga.linalg.angleBetween(u, w);
            end
            obj = nuga.linalg.PlanarRotation(u, v, angle);
        end

        function obj = fromAxes(n, i, j, angle)
            %FROMAXES In the coordinate plane (e_i, e_j) of R^n (a Givens rotation); i and j are 1-based.
            if i == j
                error('nuga:ValueError', 'The axes must be different.');
            end
            identity = eye(n);
            obj = nuga.linalg.PlanarRotation(identity(:, i), identity(:, j), angle);
        end
    end

    methods (Hidden)
        function n = dimensionImpl(obj), n = numel(obj.U); end
        function tf = swapsHandednessImpl(obj), tf = false; end %#ok<MANU>
    end
end
