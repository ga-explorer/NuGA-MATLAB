classdef EuclideanSimilitude < nuga.QuadraticSimilitude
    %EUCLIDEANSIMILITUDE A similitude of a Euclidean quadratic space; getPrimaryRotationAngle is inherited.
    %   Port of nuga.similitudes.euclidean.EuclideanSimilitude (no members beyond nuga.QuadraticSimilitude).
    %
    %   g = nuga.EuclideanSimilitude(space, normalVectors, scalingFactor)   (usually space.similitude(N, s))

    methods
        function obj = EuclideanSimilitude(varargin)
            %EUCLIDEANSIMILITUDE Similitude of space from reflection normals (columns) and a scaling factor.
            obj@nuga.QuadraticSimilitude(varargin{:});
        end
    end
end
