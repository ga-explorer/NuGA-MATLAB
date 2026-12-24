classdef SylvesterSubspace < nuga.QuadraticSubspace
    %SYLVESTERSUBSPACE A blade of a nuga.SylvesterQuadraticSpace.
    %   Port of nuga.subspaces.sylvester.SylvesterSubspace.
    %
    %   s = nuga.SylvesterSubspace(space, basisVectors, weight, assumeOrthonormal)

    methods
        function obj = SylvesterSubspace(varargin)
            %SYLVESTERSUBSPACE Blade spanned by the columns of basisVectors, times weight.
            obj@nuga.QuadraticSubspace(varargin{:});
        end

        function b = getMetricOrthogonalBasis(obj)
            %GETMETRICORTHOGONALBASIS B*W with W the eigenvectors of the metric Gram matrix B'MB.
            if obj.Space.IsEuclidean
                b = obj.BasisMatrix;
                return;
            end
            [~, w] = nuga.kernels.Utils.eigh(nuga.kernels.Utils.symmetrize(obj.MetricGramMatrix));
            b = obj.BasisMatrix * w;
        end

        function b = getMetricOrthogonalBasisViaMgs(obj)
            %GETMETRICORTHOGONALBASISVIAMGS Metric-orthogonal basis of the span by modified Gram-Schmidt (the space's).
            b = obj.Space.getMetricOrthogonalBasisViaMgs(obj.BasisMatrix);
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
            s = nuga.SylvesterSubspace(space, basis, weight, assumeOrthonormal);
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
            s = nuga.SylvesterSubspace(space, m, weight, assumeOrthonormal);
        end

        function s = fromPoints(space, points, subspaceDimension, weight)
            %FROMPOINTS Best-fit subspace (through the origin) of dimension at most subspaceDimension.
            if nargin < 4 || isempty(weight)
                weight = 1.0;
            end
            g = nuga.GrassmannSubspace.fromPoints(space, points, subspaceDimension, weight);
            s = nuga.SylvesterSubspace(space, g.BasisMatrix, g.Weight, true);
        end
    end
end
