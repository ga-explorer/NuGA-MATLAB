classdef UpdateResult
    %UPDATERESULT What a measurement said about the state of a filter.
    %
    %   See also nuga.filtering.LinearKalmanFilter, nuga.filtering.KalmanFilter, nuga.filtering.Consistency.

    properties (SetAccess = private)
        Innovation              % the measured values minus their prediction
        NormalizedInnovation    % the innovation as independent numbers with variance 1
        LogLikelihood           % the logarithm of the density of the measurement. Directions that were unknown before add no
                                % infinite constant.
        IsAccepted = true       % false if the outlier test rejected the measurement
        IsConverged = true      % false if the iterated update did not converge
        Weights = []            % with a robust loss, the weight of each group of numbers. A small weight belongs to a wrong
                                % measurement.
    end

    properties (Dependent)
        DegreesOfFreedom
        NormalizedInnovationSquared     % for a correct filter, a sample of the chi-squared distribution
    end

    methods
        function obj = UpdateResult(innovation, normalized, density, isConverged, weights)
            if nargin == 0, return; end
            obj.Innovation = innovation;
            obj.NormalizedInnovation = normalized;
            obj.LogLikelihood = density;
            if nargin > 3, obj.IsConverged = isConverged; end
            if nargin > 4, obj.Weights = weights; end
        end

        function k = get.DegreesOfFreedom(obj), k = numel(obj.NormalizedInnovation); end
        function s = get.NormalizedInnovationSquared(obj), s = sum(obj.NormalizedInnovation .^ 2); end
    end

    methods (Hidden)
        function [obj, tf] = tested(obj, gate)
            %TESTED The result of the outlier test with the probability gate, or [] for no test.
            tf = ~isempty(gate) && obj.DegreesOfFreedom > 0 && ...
                obj.NormalizedInnovationSquared > nuga.filtering.Consistency.chiSquaredQuantile(gate, obj.DegreesOfFreedom);
            obj.IsAccepted = ~tf;
        end
    end
end
