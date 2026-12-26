classdef EuclideanMotion
    %EUCLIDEANMOTION The map x -> s R x + t. See decodeMotion and motionVersor of the geometric spaces.
    %
    %   Example
    %     pga = nuga.geometry.PGaGeometricSpace.create(3);
    %     m = pga.decodeMotion(pga.translation([1; 0; 0]));
    %     m.Translation
    %
    %   See also nuga.geometry.RigidVelocity, nuga.geometry.VelocityField.

    properties (SetAccess = private)
        Rotation            % n x n orthogonal matrix
        Translation         % column
        ScalingFactor = 1
    end

    methods
        function obj = EuclideanMotion(rotation, translation, scalingFactor)
            obj.Rotation = rotation;
            obj.Translation = translation(:);
            if nargin > 2, obj.ScalingFactor = scalingFactor; end
        end
    end
end
