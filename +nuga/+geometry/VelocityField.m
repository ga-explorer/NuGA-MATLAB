classdef VelocityField
    %VELOCITYFIELD Velocity fields v(y) = a + W y + r y + |y|^2/2 b - (b.y) y of p directions in n dimensions.
    %   A map of the Euclidean space that changes with a parameter moves its image points with a velocity field. For a conformal
    %   map the field has this form. Rigid motions have r = 0 and b = 0. CGA and PGA store the same field as different bivectors.
    %
    %   f = nuga.geometry.VelocityField(n, p, 'Linear', a, 'Angular', W, 'Scale', r, 'Special', b); parts that are not given
    %   are zero.
    %
    %   See also nuga.geometry.RigidVelocity, nuga.geometry.EuclideanMotion.

    properties (SetAccess = private)
        Linear      % n x p, the vectors a
        Angular     % n x n x p, the skew-symmetric matrices W
        Scale       % 1 x p, the numbers r
        Special     % n x p, the vectors b
    end

    methods
        function obj = VelocityField(n, p, varargin)
            obj.Linear = zeros(n, p);
            obj.Angular = zeros(n, n, p);
            obj.Scale = zeros(1, p);
            obj.Special = zeros(n, p);
            for i = 1:2:numel(varargin)
                value = varargin{i + 1};
                if numel(value) ~= numel(obj.(varargin{i}))
                    error('nuga:ValueError', 'The part %s has the wrong size.', varargin{i});
                end
                obj.(varargin{i}) = reshape(value, size(obj.(varargin{i})));
            end
        end
    end

    methods (Hidden)
        function f = afterTranslation(f, t, dt)
            %AFTERTRANSLATION The field of the map followed by the translation by t, for a field without special part.
            f.Linear = f.Linear + dt - nuga.geometry.VelocityField.apply(f.Angular, t) - t * f.Scale;
        end

        function g = combine(f, d)
            %COMBINE The field of a step with the coordinates d in the generators f.
            [n, p] = size(f.Linear);
            d = d(:);
            g = nuga.geometry.VelocityField(n, 1, 'Linear', f.Linear * d, 'Angular', reshape(f.Angular, n * n, p) * d, ...
                'Scale', f.Scale * d, 'Special', f.Special * d);
        end

        function V = at(f, y)
            %AT The velocities of a point, one column for each direction.
            V = f.Linear + nuga.geometry.VelocityField.apply(f.Angular, y) + y * f.Scale + sum(y .^ 2) / 2 * f.Special - y * (y.' * f.Special);
        end
    end

    methods (Static, Hidden)
        function f = ofGroup(group, n)
            %OFGROUP The velocity fields of the generators of a group: translations, rotations, scaling and special conformal maps.
            nuga.geometry.VelocityField.checkGroup(group);
            isShift = ~strcmp(group, 'rotation');
            pairs = zeros(2, 0);
            if ~strcmp(group, 'translation')
                for i = 1:n
                    for j = i + 1:n, pairs(:, end + 1) = [i; j]; end %#ok<AGROW>
                end
            end
            isScale = any(strcmp(group, {'similarity', 'conformal'}));
            isSpecial = strcmp(group, 'conformal');
            shifts = n * isShift; q = size(pairs, 2);
            p = shifts + q + isScale + n * isSpecial;
            linear = zeros(n, p); angular = zeros(n, n, p); scale = zeros(1, p); special = zeros(n, p);
            linear(:, 1:shifts) = eye(n, shifts);
            for k = 1:q
                angular(pairs(1, k), pairs(2, k), shifts + k) = -1;
                angular(pairs(2, k), pairs(1, k), shifts + k) = 1;
            end
            if isScale, scale(shifts + q + 1) = 1; end
            if isSpecial, special(:, p - n + 1:p) = eye(n); end
            f = nuga.geometry.VelocityField(n, p, 'Linear', linear, 'Angular', angular, 'Scale', scale, 'Special', special);
        end

        function checkGroup(group)
            %CHECKGROUP Raise an error for a name that is not a group of transformations.
            groups = {'translation', 'rotation', 'rigid', 'similarity', 'conformal'};
            if ~any(strcmp(group, groups)), error('nuga:ValueError', 'The group must be one of %s.', strjoin(groups, ', ')); end
        end

        function Y = apply(W, t)
            %APPLY The columns W(:, :, k) * t.
            Y = zeros(size(W, 1), size(W, 3));
            for k = 1:size(W, 3), Y(:, k) = W(:, :, k) * t; end
        end

        function f = aboutPoint(W, R, x, dx)
            %ABOUTPOINT The field of the rotation R about the point x, with R' = W R.
            y = R * x;
            f = nuga.geometry.VelocityField(numel(x), size(dx, 2), 'Angular', W);
            f = f.afterTranslation(x - y, dx - R * dx - nuga.geometry.VelocityField.apply(W, y));
        end

        function f = compose(g, R, t, h)
            %COMPOSE The field of the motion x -> R (M x) + t, where the second motion has the field g and M has the field h.
            W = nuga.calculus.MatrixFunctions.pages(@(w) R * w * R.', h.Angular);
            f = nuga.geometry.VelocityField(size(g.Linear, 1), size(g.Linear, 2), ...
                'Linear', g.Linear + R * h.Linear - nuga.geometry.VelocityField.apply(W, t), 'Angular', g.Angular + W);
        end

        function [d, dd] = unit(a, da, tolerance)
            %UNIT The unit vector along a, and its rates.
            s = norm(a);
            if ~(s > tolerance), error('nuga:ValueError', 'A direction must not be zero.'); end
            d = a / s;
            dd = da / s;
            dd = dd - d * (d.' * dd);
        end

        function [R, W] = rotationInPlane(u, du, v, dv, angle, dAngle, tolerance)
            %ROTATIONINPLANE The rotation in the plane of u and v, from u towards v, and its angular rates R' = W R.
            wedge = @(a, b) a * b.' - b * a.';
            B = wedge(v, u);
            s = norm(B, 'fro') / sqrt(2);
            if ~(s > tolerance), error('nuga:ValueError', 'The vectors must span a plane.'); end
            J = B / s;
            versed = 2 * sin(angle / 2) ^ 2;
            R = eye(numel(u)) + sin(angle) * J + versed * (J * J);
            W = zeros(numel(u), numel(u), numel(dAngle));
            for k = 1:numel(dAngle)
                dJ = (wedge(dv(:, k), u) + wedge(v, du(:, k))) / s;
                dJ = dJ - sum(sum(dJ .* J)) / 2 * J;
                % The part of R' that moves the angle is angle' J R, so only the rate of the plane goes through R'.
                w = (sin(angle) * dJ + versed * (dJ * J + J * dJ)) * R.';
                W(:, :, k) = dAngle(k) * J + (w - w.') / 2;
            end
        end

        function [R, W] = rotationAboutAxis(axis, dAxis, angle, dAngle, tolerance)
            %ROTATIONABOUTAXIS The right-handed rotation about an axis in three dimensions, and its angular rates.
            if numel(axis) ~= 3, error('nuga:ValueError', 'An axis needs three dimensions.'); end
            [d, dd] = nuga.geometry.VelocityField.unit(axis, dAxis, tolerance);
            versed = 2 * sin(angle / 2) ^ 2;
            K = nuga.geometry.VelocityField.crossMatrix(d);
            R = eye(3) + sin(angle) * K + versed * (K * K);
            W = zeros(3, 3, numel(dAngle));
            for k = 1:numel(dAngle)
                W(:, :, k) = nuga.geometry.VelocityField.crossMatrix(dAngle(k) * d + sin(angle) * dd(:, k) + versed * cross(d, dd(:, k)));
            end
        end

        function K = crossMatrix(w)
            %CROSSMATRIX The matrix of x -> w x x.
            K = [0, -w(3), w(2); w(3), 0, -w(1); -w(2), w(1), 0];
        end

        function [R, t, f] = planeReflection(normal, dNormal, distance, dDistance)
            %PLANEREFLECTION The reflection in the plane n.x = d: its matrix, its translation part and its field.
            [n, dn] = nuga.geometry.VelocityField.unit(normal, dNormal, 0);
            s = norm(normal);
            d = distance / s;
            dd = dDistance / s - d * (n.' * dNormal / s);
            R = eye(numel(n)) - 2 * (n * n.');
            t = 2 * d * n;
            W = zeros(numel(n), numel(n), numel(dd));
            for k = 1:numel(dd), W(:, :, k) = 2 * (dn(:, k) * n.' - n * dn(:, k).'); end
            f = nuga.geometry.VelocityField(numel(n), numel(dd), 'Linear', 2 * (n * dd - d * dn), 'Angular', W);
        end
    end
end
