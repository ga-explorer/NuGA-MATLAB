classdef CanonicalSimilitude < nuga.QuadraticSimilitude
    %CANONICALSIMILITUDE A similitude of a nuga.CanonicalQuadraticSpace.
    %   Port of nuga.similitudes.canonical.CanonicalSimilitude (no members beyond nuga.QuadraticSimilitude).
    %
    %   g = nuga.CanonicalSimilitude(space, normalVectors, scalingFactor)   (usually space.similitude(N, s))

    methods
        function obj = CanonicalSimilitude(varargin)
            %CANONICALSIMILITUDE Similitude of space from reflection normals (columns) and a scaling factor.
            obj@nuga.QuadraticSimilitude(varargin{:});
        end
    end
end
