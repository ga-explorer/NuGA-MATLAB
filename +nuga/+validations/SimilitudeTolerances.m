classdef SimilitudeTolerances < handle
    %SIMILITUDETOLERANCES Tolerances of a similitude oracle problem (port of similitudes_oracle.SimilitudeTolerances).
    %   Zero, Geometric, Equivalence and Rank of the Witt space under test (the Tol of every
    %   problem record of nuga.validations.SimilitudesAccuracyEvaluator).

    properties (SetAccess = protected)
        Zero
        Geometric
        Equivalence
        Rank
    end

    methods
        function obj = SimilitudeTolerances(zero, geometric, equivalence, rank)
            %SIMILITUDETOLERANCES SimilitudeTolerances(zero, geometric, equivalence, rank).
            obj.Zero = zero;
            obj.Geometric = geometric;
            obj.Equivalence = equivalence;
            obj.Rank = rank;
        end
    end
end
