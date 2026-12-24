classdef CrossWittSimilitudeInputs
    %CROSSWITTSIMILITUDEINPUTS Random inputs of one trial of the Witt similitude cross-representation evaluator.
    %   Port of quadratic_similitudes_witt.SimilitudeInputs (a frozen dataclass), drawn once per
    %   trial in Witt coordinates by nuga.validations.QuadraticSimilitudesWittAccuracyEvaluator.
    %   Named CrossWitt... to keep it apart from the Euclidean evaluator's SimilitudeInputs.
    %
    %   in = nuga.validations.CrossWittSimilitudeInputs(a, b, rotor, zeroScale, subspace, ...
    %            invariantSubspace, bivector, ambient, normal, nullNormal, columns, ...
    %            sameNumbersNormals, scale, index)
    %
    %   A value object with read-only properties; vectors are n x 1 columns. NullNormal is []
    %   when no null normal was found (Python None). Index is 0-based, as in Python (it is
    %   clamped to Count - 1 and shifted by one where a reflection is selected).

    properties (SetAccess = immutable)
        A                   % the similitude under test (nuga.WittSimilitude)
        B                   % second operand
        Rotor               % a rotor (even number of reflections, paired by sign)
        ZeroScale           % A's normals with a zero scaling factor
        Subspace            % a nuga.WittSubspace (possibly a scalar)
        InvariantSubspace   % a nonzero eigenspace of A (or the whole space)
        Bivector            % a nuga.WittBivector
        Ambient             % n x 1 vector
        Normal              % n x 1 non-null normal
        NullNormal          % n x 1 null normal, or [] (Python None)
        Columns             % n x min(n, 3) matrix
        SameNumbersNormals  % n x k normals, non-null in the Witt and canonical metrics
        Scale               % a random signed scale in +-[0.5, 2)
        Index               % reflection index, 0-based (Python value)
    end

    methods
        function obj = CrossWittSimilitudeInputs(a, b, rotor, zeroScale, subspace, invariantSubspace, ...
                bivector, ambient, normal, nullNormal, columns, sameNumbersNormals, scale, index)
            %CROSSWITTSIMILITUDEINPUTS The inputs in the order of the Python dataclass fields.
            obj.A = a;
            obj.B = b;
            obj.Rotor = rotor;
            obj.ZeroScale = zeroScale;
            obj.Subspace = subspace;
            obj.InvariantSubspace = invariantSubspace;
            obj.Bivector = bivector;
            obj.Ambient = ambient;
            obj.Normal = normal;
            obj.NullNormal = nullNormal;
            obj.Columns = columns;
            obj.SameNumbersNormals = sameNumbersNormals;
            obj.Scale = scale;
            obj.Index = index;
        end
    end
end
