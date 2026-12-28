classdef MapFitResult < handle
    %MAPFITRESULT A fitted linear, affine or projective map and its uncertainty.
    %   r = nuga.estimation.ProjectiveMapFit(...).fit(...)
    %
    %     r.pointCovariance(x)      covariance of the image of an exact point, because of the uncertainty of the map
    %     r.subspaceCovariance(b)   the image of a blade with its covariance, a nuga.filtering.Gaussian
    %
    %   See also nuga.estimation.ProjectiveMapFit.

    properties (SetAccess = private)
        Map                 % nuga.outermorphisms.Outermorphism or nuga.geometry.PGaProjectiveMap
        Covariance          % covariance of the numbers of the matrix, row by row; NaN if the data have no redundancy
        Residuals           % differences between the image of each source point and its target, one column for each point
        LineResiduals       % distances of the two measured points of each line from the image of the source line, 2 x k
        Weights             % weights of the robust loss, first for the points and then for the lines (column)
        StandardDeviation   % of a measured number with the weight 1: the given one, or the one that the residuals show
        IsConverged
        Iterations
    end

    properties (Dependent)
        Matrix              % of a homography or a camera: with the norm 1 and positive depths of the points
        Error               % the root of the sum of the squared residuals, without weights
    end

    methods
        function obj = MapFitResult(map, covariance, residuals, lineResiduals, weights, standardDeviation, isConverged, iterations)
            %MAPFITRESULT For the fits of nuga.estimation.ProjectiveMapFit.
            if nargin == 0, return; end
            obj.Map = map; obj.Covariance = covariance; obj.Residuals = residuals; obj.LineResiduals = lineResiduals;
            obj.Weights = weights; obj.StandardDeviation = standardDeviation; obj.IsConverged = isConverged; obj.Iterations = iterations;
        end

        function A = get.Matrix(obj), A = obj.Map.Matrix; end
        function e = get.Error(obj), e = norm([obj.Residuals(:); obj.LineResiduals(:)]); end

        function C = pointCovariance(obj, point)
            %POINTCOVARIANCE The covariance of the image of an exact point, because of the uncertainty of the map.
            A = obj.Matrix;
            x = double(point(:));
            if isa(obj.Map, 'nuga.geometry.PGaProjectiveMap')
                [~, J] = nuga.estimation.ProjectiveMapFit.pointRows(A, [x; 1]);
            else
                J = kron(eye(size(A, 1)), x.');
            end
            C = J * obj.Covariance * J.';
        end

        function g = subspaceCovariance(obj, subspace, covariance)
            %SUBSPACECOVARIANCE The image of a subspace and its covariance, because of the uncertainty of the map and of the subspace.
            %   g = r.subspaceCovariance(subspace, covariance)
            %
            %   g is a nuga.filtering.Gaussian with the coordinates of nuga.filtering.SubspaceStates in the output space, whose metric
            %   must be positive definite. covariance is the one of the subspace in the same kind of coordinates in the input space.
            %   Without it the subspace is exact. The two errors are independent.
            %
            %   For a homography or a camera, the subspaces belong to Euclidean spaces of homogeneous coordinates: a point x is the
            %   vector [x; 1], and a line is the span of two of them.
            if nargin < 3, covariance = []; end
            if ~all(isfinite(obj.Covariance(:)))
                error('nuga:ValueError', 'The covariance of the map is not known. Give the standard deviation of the measurements.');
            end
            A = obj.Matrix; Q = subspace.BasisMatrix; [m, n] = size(A); k = size(Q, 2);
            f = obj.Map;
            if isa(f, 'nuga.geometry.PGaProjectiveMap')
                E = @nuga.EuclideanQuadraticSpace.euclidean;
                f = nuga.outermorphisms.Outermorphism.fromMatrix(E(n), A, E(m));
            end
            states = nuga.filtering.SubspaceStates(f.OutputSpace, k);
            image = f.mapSubspace(subspace);
            % The columns A q change by e_i Q(j, :) for the number A(i, j).
            changes = zeros(m, k, m * n);
            for i = 1:m
                for j = 1:n, changes(i, :, (i - 1) * n + j) = Q(j, :); end
            end
            P = nuga.filtering.Covariance.of(obj.Covariance, m * n).map(rates(changes));
            if ~isempty(covariance)
                source = nuga.filtering.SubspaceStates(f.InputSpace, k);
                t = source.withRates(subspace, eye(source.Dimension));
                changes = nuga.calculus.MatrixFunctions.pages(@(x) A * x, t.BasisRates);
                P = P + nuga.filtering.Covariance.of(covariance, source.Dimension).map(rates(changes));
            end
            g = nuga.filtering.Gaussian(states, image, P);
            function J = rates(dA)
                t = nuga.calculus.SubspaceTangent.fromFrame(image, subspace.Weight, A * Q, dA, zeros(1, size(dA, 3)));
                [~, J] = states.readRates(t);
            end
        end
    end
end
