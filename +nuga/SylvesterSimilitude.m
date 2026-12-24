classdef SylvesterSimilitude < nuga.QuadraticSimilitude
    %SYLVESTERSIMILITUDE A similitude of a nuga.SylvesterQuadraticSpace.
    %   Port of nuga.similitudes.sylvester.SylvesterSimilitude (no members beyond nuga.QuadraticSimilitude).
    %
    %   g = nuga.SylvesterSimilitude(space, normalVectors, scalingFactor)   (usually space.similitude(N, s))

    methods
        function obj = SylvesterSimilitude(varargin)
            %SYLVESTERSIMILITUDE Similitude of space from reflection normals (columns) and a scaling factor.
            obj@nuga.QuadraticSimilitude(varargin{:});
        end
    end
end
