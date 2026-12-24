classdef EuclideanSubspace < nuga.QuadraticSubspace
    %EUCLIDEANSUBSPACE A blade of a Euclidean quadratic space (M = I).
    %   Port of nuga.subspaces.euclidean.EuclideanSubspace. Every metric-aware member of
    %   nuga.QuadraticSubspace short-circuits on IsEuclidean; the Euclidean-only members
    %   below delegate to the Grassmann algorithms as the C# class does.
    %
    %   s = nuga.EuclideanSubspace(space, basisVectors, weight, assumeOrthonormal)

    methods
        function obj = EuclideanSubspace(varargin)
            %EUCLIDEANSUBSPACE Blade spanned by the columns of basisVectors, times weight.
            obj@nuga.QuadraticSubspace(varargin{:});
        end

        function r = alignTo(obj, reflected, target)
            %ALIGNTO Blade reflected rotated by the direct rotation taking its span to the span of target.
            rot = nuga.kernels.Linalg.optimalEuclideanSubspaceRotation(reflected.BasisMatrix, target.BasisMatrix);
            r = nuga.EuclideanSubspace(obj.Space, rot * reflected.BasisMatrix, reflected.Weight, true);
        end

        function R = getOptimalSubspaceRotationMatrix(obj, subspace2, weights)
            %GETOPTIMALSUBSPACEROTATIONMATRIX Direct rotation taking this span to the span of subspace2.
            if nargin < 3
                weights = [];
            end
            R = nuga.kernels.Linalg.optimalEuclideanSubspaceRotation(obj.BasisMatrix, subspace2.BasisMatrix, weights);
        end

        function R = getOptimalBasisRotationMatrix(obj, subspace2, weights)
            %GETOPTIMALBASISROTATIONMATRIX Kabsch rotation taking this basis to the basis of subspace2 (optional column weights).
            if nargin < 3
                weights = [];
            end
            R = nuga.kernels.Linalg.optimalEuclideanFrameRotationWeighted(obj.BasisMatrix, subspace2.BasisMatrix, weights);
        end

        function a = getMinPrincipalAngle(obj, subspace2)
            %GETMINPRINCIPALANGLE First (smallest) principal angle.
            angles = obj.getPrincipalAngles(subspace2);
            a = angles(1);
        end

        function a = getMaxPrincipalAngle(obj, subspace2)
            %GETMAXPRINCIPALANGLE Last (largest) principal angle.
            angles = obj.getPrincipalAngles(subspace2);
            a = angles(end);
        end
    end

    methods (Static)
        function s = fromColumnVectors(space, basis, weight, assumeOrthonormal)
            %FROMCOLUMNVECTORS Blade spanned by the columns of basis (built in the base Grassmann space).
            if nargin < 3 || isempty(weight)
                weight = 1.0;
            end
            if nargin < 4 || isempty(assumeOrthonormal)
                assumeOrthonormal = false;
            end
            g = nuga.GrassmannSubspace.fromColumnVectors(space.BaseGrassmannSpace, basis, weight, assumeOrthonormal);
            s = nuga.EuclideanSubspace.fromGrassmannSubspace(space, g);
        end

        function s = fromVectors(space, vectors, weight, assumeOrthonormal)
            %FROMVECTORS Blade spanned by the vectors (columns of a matrix or a cell array of vectors).
            if nargin < 3 || isempty(weight)
                weight = 1.0;
            end
            if nargin < 4 || isempty(assumeOrthonormal)
                assumeOrthonormal = false;
            end
            g = nuga.GrassmannSubspace.fromVectors(space.BaseGrassmannSpace, vectors, weight, assumeOrthonormal);
            s = nuga.EuclideanSubspace.fromGrassmannSubspace(space, g);
        end

        function s = fromPoints(space, points, subspaceDimension, weight)
            %FROMPOINTS Best-fit subspace (through the origin) of dimension at most subspaceDimension.
            if nargin < 4 || isempty(weight)
                weight = 1.0;
            end
            g = nuga.GrassmannSubspace.fromPoints(space.BaseGrassmannSpace, points, subspaceDimension, weight);
            s = nuga.EuclideanSubspace.fromGrassmannSubspace(space, g);
        end

        function e = getInvariantEigenspaces(space, linearMap)
            %GETINVARIANTEIGENSPACES Generalized eigenspaces of the linear map (struct array Eigenvalue/Subspace).
            e = nuga.GrassmannSubspace.getInvariantEigenspaces(space.BaseGrassmannSpace, linearMap);
            for i = 1:numel(e)
                e(i).Subspace = nuga.EuclideanSubspace.fromGrassmannSubspace(space, e(i).Subspace);
            end
        end
    end

    methods (Static, Hidden)
        function s = fromGrassmannSubspace(space, g)
            %FROMGRASSMANNSUBSPACE The Grassmann blade g as a blade of the Euclidean space (same frame and weight).
            s = nuga.EuclideanSubspace(space, g.BasisMatrix, g.Weight, true);
        end
    end
end
