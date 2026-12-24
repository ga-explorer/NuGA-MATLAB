classdef WittSubspace < nuga.QuadraticSubspace
    %WITTSUBSPACE A blade of a nuga.WittQuadraticSpace (no overrides in C#).
    %   Port of nuga.subspaces.witt.WittSubspace.
    %
    %   s = nuga.WittSubspace(space, basisVectors, weight, assumeOrthonormal)

    methods
        function obj = WittSubspace(varargin)
            %WITTSUBSPACE Blade spanned by the columns of basisVectors, times weight.
            obj@nuga.QuadraticSubspace(varargin{:});
        end
    end

    methods (Static)
        function s = fromColumnVectors(space, basis, weight, assumeOrthonormal)
            %FROMCOLUMNVECTORS Blade spanned by the columns of basis.
            if nargin < 3 || isempty(weight)
                weight = 1.0;
            end
            if nargin < 4 || isempty(assumeOrthonormal)
                assumeOrthonormal = false;
            end
            s = nuga.WittSubspace(space, basis, weight, assumeOrthonormal);
        end

        function s = fromVectors(space, vectors, weight, assumeOrthonormal)
            %FROMVECTORS Blade spanned by the vectors (columns of a matrix or a cell array of vectors).
            if nargin < 3 || isempty(weight)
                weight = 1.0;
            end
            if nargin < 4 || isempty(assumeOrthonormal)
                assumeOrthonormal = false;
            end
            m = nuga.GrassmannSubspace.stackVectors(vectors, space.Dimensions);
            s = nuga.WittSubspace(space, m, weight, assumeOrthonormal);
        end

        function s = fromPoints(space, points, subspaceDimension, weight)
            %FROMPOINTS Best-fit subspace (through the origin) of dimension at most subspaceDimension.
            if nargin < 4 || isempty(weight)
                weight = 1.0;
            end
            g = nuga.GrassmannSubspace.fromPoints(space, points, subspaceDimension, weight);
            s = nuga.WittSubspace(space, g.BasisMatrix, g.Weight, true);
        end
    end
end
