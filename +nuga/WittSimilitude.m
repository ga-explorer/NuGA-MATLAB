classdef WittSimilitude < nuga.QuadraticSimilitude
    %WITTSIMILITUDE A similitude of a nuga.WittQuadraticSpace.
    %   Port of nuga.similitudes.witt.WittSimilitude (no members beyond nuga.QuadraticSimilitude).
    %
    %   g = nuga.WittSimilitude(space, normalVectors, scalingFactor)   (usually space.similitude(N, s))

    methods
        function obj = WittSimilitude(varargin)
            %WITTSIMILITUDE Similitude of space from reflection normals (columns) and a scaling factor.
            obj@nuga.QuadraticSimilitude(varargin{:});
        end
    end
end
