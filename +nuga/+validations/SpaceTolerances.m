classdef SpaceTolerances < handle
    %SPACETOLERANCES Tolerances of a space oracle problem (port of spaces_oracle.SpaceTolerances).
    %   Zero, Geometric, Equivalence and Rank of the Witt space, its MetricCheck tolerance
    %   (MetricCheckTolerance) and the signature counts Positive and Negative (entries of the
    %   canonical metric diagonal above and below 0).

    properties (SetAccess = protected)
        Zero
        Geometric
        Equivalence
        Rank
        MetricCheck     % Python metric_check
        Positive
        Negative
    end

    methods
        function obj = SpaceTolerances(zero, geometric, equivalence, rank, metricCheck, positive, negative)
            %SPACETOLERANCES SpaceTolerances(zero, geometric, equivalence, rank, metricCheck, positive, negative).
            obj.Zero = zero;
            obj.Geometric = geometric;
            obj.Equivalence = equivalence;
            obj.Rank = rank;
            obj.MetricCheck = metricCheck;
            obj.Positive = positive;
            obj.Negative = negative;
        end
    end
end
