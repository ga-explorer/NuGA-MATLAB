classdef BivectorTolerances < handle
    %BIVECTORTOLERANCES Tolerances of a bivector oracle problem (port of bivectors_oracle.BivectorTolerances).
    %   Zero, Geometric, Equivalence and Rank of the Witt space, and PseudoEuclidean (the
    %   space's IsPseudoEuclidean flag, which selects the rotor-geodesic Slerp truth).

    properties (SetAccess = protected)
        Zero
        Geometric
        Equivalence
        Rank
        PseudoEuclidean
    end

    methods
        function obj = BivectorTolerances(zero, geometric, equivalence, rank, pseudoEuclidean)
            %BIVECTORTOLERANCES BivectorTolerances(zero, geometric, equivalence, rank, pseudoEuclidean).
            obj.Zero = zero;
            obj.Geometric = geometric;
            obj.Equivalence = equivalence;
            obj.Rank = rank;
            obj.PseudoEuclidean = logical(pseudoEuclidean);
        end
    end
end
