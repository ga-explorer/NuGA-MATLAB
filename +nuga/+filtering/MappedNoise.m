classdef MappedNoise
    %MAPPEDNOISE The noise G w for a noise w with an estimated covariance, from nuga.filtering.NoiseEstimate.through.
    %   The filters read the present value of the estimate when they use it.
    %
    %   See also nuga.filtering.NoiseEstimate.

    properties (SetAccess = private)
        Estimate
        Matrix
    end

    properties (Dependent)
        Dimension
        IsFixed
    end

    methods
        function obj = MappedNoise(estimate, matrix)
            if nargin == 0, return; end
            if size(matrix, 2) ~= estimate.Dimension, error('nuga:ValueError', 'The matrix needs one column for each coordinate of the noise.'); end
            obj.Estimate = estimate;
            obj.Matrix = matrix;
        end

        function n = get.Dimension(obj), n = size(obj.Matrix, 1); end
        function tf = get.IsFixed(obj), tf = obj.Estimate.IsFixed; end
    end

    methods (Hidden)
        function P = covarianceFor(obj, n)
            if n ~= obj.Dimension, error('nuga:ValueError', 'Expected a covariance of %d coordinates, not of %d.', n, obj.Dimension); end
            P = nuga.filtering.Covariance(obj.Matrix * obj.Estimate.Root, zeros(n, 0), {obj.Estimate, obj.Matrix});
        end
    end
end
