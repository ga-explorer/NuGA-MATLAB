classdef CrossWittSubspaceInputs
    %CROSSWITTSUBSPACEINPUTS Random inputs of one trial of the Witt cross-representation subspace evaluator.
    %   Port of the frozen dataclass SubspaceInputs of validations/quadratic_subspaces_witt.py
    %   (renamed: other modules define classes of the same Python name). The inputs are drawn
    %   once per trial, in Witt coordinates; grades cycle through 0..n.
    %
    %   in = nuga.validations.CrossWittSubspaceInputs(a, b, reversed, scaled, factor, isotropic,
    %       hyperplane, ambient, normal, local, inSpan, map, columns, weight, interpolation,
    %       index, seed)
    %
    %   Vectors are columns; Index is a grade / row count in 0..n (not a position), Seed the
    %   seed of the RandomizeBasis draws.

    properties (SetAccess = immutable)
        A               % nuga.WittSubspace: the blade under test
        B               % nuga.WittSubspace: a second blade of the same grade
        Reversed        % A with its orientation reversed (first basis vector negated)
        Scaled          % A.times(-1.7)
        Factor          % the blade of the first grade - 1 basis vectors of A (scalar 1 below grade 2)
        Isotropic       % e1 ^ ... ^ e_grade (scalar 1 for grade 0)
        Hyperplane      % hyperplane of a random Euclidean normal and weight
        Ambient         % random vector (n x 1)
        Normal          % random vector (n x 1)
        Local           % random local coordinates (grade x 1)
        InSpan          % A.toWorldCoordinates(Local)
        Map             % random n x n matrix
        Columns         % random n x min(n, 3) matrix
        Weight          % random signed weight
        Interpolation   % uniform in [0, 1)
        Index           % uniform integer in [0, n]
        Seed            % uniform integer in [0, 2^31 - 1)
    end

    methods
        function obj = CrossWittSubspaceInputs(a, b, reversed, scaled, factor, isotropic, hyperplane, ...
                ambient, normal, local, inSpan, map, columns, weight, interpolation, index, seed)
            %CROSSWITTSUBSPACEINPUTS The inputs in the order of the Python dataclass fields.
            obj.A = a;
            obj.B = b;
            obj.Reversed = reversed;
            obj.Scaled = scaled;
            obj.Factor = factor;
            obj.Isotropic = isotropic;
            obj.Hyperplane = hyperplane;
            obj.Ambient = ambient;
            obj.Normal = normal;
            obj.Local = local;
            obj.InSpan = inSpan;
            obj.Map = map;
            obj.Columns = columns;
            obj.Weight = weight;
            obj.Interpolation = interpolation;
            obj.Index = index;
            obj.Seed = seed;
        end
    end
end
