classdef Vectors
    %VECTORS Small helpers standing in for the C# Float64 value types (port of geometry/_vectors.py).
    %   The C# overloads accept LinFloat64Vector2D/3D/4D, LinFloat64PolarAngle,
    %   LinFloat64Quaternion and LinFloat64DualQuaternion. In MATLAB a vector is any numeric
    %   vector (returned as a column), an angle is a number in radians (or a
    %   nuga.geometry.PolarAngle), a quaternion is [w x y z] or a nuga.linalg.Quaternion,
    %   and a dual quaternion is a nuga.geometry.DualQuaternion or a nuga.linalg.DualQuaternion. The module functions are the static methods below.

    methods (Static)
        function x = vec(v, n)
            %VEC Column vector of doubles; with n, raises nuga:ValueError unless it has n entries.
            x = double(v);
            x = x(:);
            if nargin >= 2 && ~isempty(n) && size(x, 1) ~= n
                error('nuga:ValueError', 'expected a %d-vector, got %d entries', n, size(x, 1));
            end
        end

        function a = angle(a)
            %ANGLE The argument as a nuga.geometry.PolarAngle (a number is taken in radians).
            if ~isa(a, 'nuga.geometry.PolarAngle')
                a = nuga.geometry.PolarAngle(double(a));
            end
        end

        function q = quaternion(q)
            %QUATERNION [w; x; y; z] of the rotation x -> q*x*conj(q) (vector part +sin(theta/2)*axis).
            %   A numeric quaternion is returned as a column. A nuga.linalg.Quaternion rotates
            %   by conj(q)*x*q, so its conjugate is taken: both describe the same rotation.
            if isa(q, 'nuga.linalg.Quaternion')
                q = q.conjugate().toArray();
            end
            q = nuga.geometry.Vectors.vec(q, 4);
        end

        function [r, t] = rotationTranslation(motion)
            %ROTATIONTRANSLATION Rotation quaternion [w; x; y; z] and translation of a rigid motion.
            %   motion is a nuga.geometry.DualQuaternion or a nuga.linalg.DualQuaternion.
            if isa(motion, 'nuga.linalg.DualQuaternion')
                r = nuga.geometry.Vectors.quaternion(motion.rotation());
                t = motion.translationVector();
            else
                r = motion.getRotation();
                t = motion.getTranslation();
            end
        end

        function r = quaternionMultiply(a, b)
            %QUATERNIONMULTIPLY Hamilton product a*b of two (w, x, y, z) quaternions.
            w1 = a(1); x1 = a(2); y1 = a(3); z1 = a(4);
            w2 = b(1); x2 = b(2); y2 = b(3); z2 = b(4);
            r = [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2;
                 w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2;
                 w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2;
                 w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2];
        end

        function r = quaternionConjugate(q)
            %QUATERNIONCONJUGATE (w, -x, -y, -z).
            r = [q(1); -q(2); -q(3); -q(4)];
        end

        function r = quaternionRotationMatrix(q)
            %QUATERNIONROTATIONMATRIX 3 x 3 rotation matrix of a quaternion after normalization (C# formula).
            u = nuga.geometry.Vectors.vec(q, 4) / norm(double(q(:)));
            w = u(1); x = u(2); y = u(3); z = u(4);
            r = [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w);
                 2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w);
                 2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)];
        end
    end
end
