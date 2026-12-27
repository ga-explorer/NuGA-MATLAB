classdef MapFitResult < handle
    %MAPFITRESULT A fitted linear, affine or projective map and its uncertainty.
    %   r = nuga.estimation.ProjectiveMapFit(...).fit(...)
    %
    %     r.pointCovariance(x)      covariance of the image of an exact point, because of the uncertainty of the map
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
    end
end
