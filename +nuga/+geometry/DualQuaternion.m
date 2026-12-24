classdef DualQuaternion
    %DUALQUATERNION Dual quaternion q_r + eps q_d of a rigid motion (port of LinFloat64DualQuaternion).
    %   Rotation first, then translation. Quaternions are (w, x, y, z) 4 x 1 columns.
    %   A value class like the frozen Python dataclass:
    %     dq = nuga.geometry.DualQuaternion(real, dual)
    %     dq = nuga.geometry.DualQuaternion.fromRotationTranslation(rotation, translation)
    %   (The dataclass __eq__ of the Python class compares NumPy arrays and is not usable;
    %   it is not ported.)

    properties (SetAccess = immutable)
        Real   % real part q_r (rotation quaternion), 4 x 1
        Dual   % dual part q_d, 4 x 1
    end

    methods (Static)
        function dq = fromRotationTranslation(rotation, translation)
            %FROMROTATIONTRANSLATION Rotate by the (normalized) quaternion rotation, then translate.
            r = nuga.geometry.Vectors.quaternion(rotation);
            r = r / norm(r);
            t = [0.0; nuga.geometry.Vectors.vec(translation, 3)];
            dq = nuga.geometry.DualQuaternion(r, 0.5 * nuga.geometry.Vectors.quaternionMultiply(t, r));
        end

        function dq = fromTranslationRotation(translation, rotation)
            %FROMTRANSLATIONROTATION LinFloat64DualQuaternion.TranslationRotation(t, r): rotate by r, then translate by t.
            dq = nuga.geometry.DualQuaternion.fromRotationTranslation(rotation, translation);
        end
    end

    methods
        function obj = DualQuaternion(realPart, dualPart)
            %DUALQUATERNION Dual quaternion with real part realPart and dual part dualPart.
            if nargin > 0
                obj.Real = double(realPart(:));
                obj.Dual = double(dualPart(:));
            end
        end

        function r = getRotation(obj)
            %GETROTATION The rotation quaternion (the real part).
            r = double(obj.Real(:));
        end

        function t = getTranslation(obj)
            %GETTRANSLATION The translation 2 q_d conj(q_r) / |q_r|^2 (vector part), 3 x 1.
            r = double(obj.Real(:));
            t = 2.0 * nuga.geometry.Vectors.quaternionMultiply(double(obj.Dual(:)), ...
                nuga.geometry.Vectors.quaternionConjugate(r)) / (r.' * r);
            t = t(2:end);
        end
    end
end
