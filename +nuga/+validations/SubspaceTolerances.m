classdef SubspaceTolerances < handle
    %SUBSPACETOLERANCES Tolerances and signature of a subspace oracle problem (port of subspaces_oracle.SubspaceTolerances).
    %   Zero, Geometric, Equivalence and Rank of the Witt space, and the numbers of positive
    %   and negative entries of the canonical metric (Positive, Negative). Definite and
    %   Euclidean are derived from the signature.
    %
    %   t = nuga.validations.SubspaceTolerances(zero, geometric, equivalence, rank, positive, negative)

    properties (SetAccess = protected)
        Zero
        Geometric
        Equivalence
        Rank
        Positive    % number of positive canonical metric entries
        Negative    % number of negative canonical metric entries
    end

    properties (Dependent)
        Definite    % Positive == 0 or Negative == 0
        Euclidean   % Negative == 0
    end

    methods
        function obj = SubspaceTolerances(zero, geometric, equivalence, rank, positive, negative)
            %SUBSPACETOLERANCES SubspaceTolerances(zero, geometric, equivalence, rank, positive, negative).
            obj.Zero = zero;
            obj.Geometric = geometric;
            obj.Equivalence = equivalence;
            obj.Rank = rank;
            obj.Positive = positive;
            obj.Negative = negative;
        end

        function tf = get.Definite(obj)
            tf = obj.Positive == 0 || obj.Negative == 0;
        end

        function tf = get.Euclidean(obj)
            tf = obj.Negative == 0;
        end
    end
end
