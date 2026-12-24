classdef CrossWittBivectorInputs
    %CROSSWITTBIVECTORINPUTS Random inputs of one trial of the Witt bivector cross-representation evaluator.
    %   Port of quadratic_bivectors_witt.BivectorInputs (a frozen dataclass), drawn once per trial
    %   in Witt coordinates by nuga.validations.QuadraticBivectorsWittAccuracyEvaluator. Kinds
    %   cycle through generic, simple, zero and small-norm bivectors. Named CrossWitt... to keep it
    %   apart from the Euclidean evaluator's BivectorInputs.
    %
    %   in = nuga.validations.CrossWittBivectorInputs(a, b, scaled, foreign, vector, normal, ...
    %            support, map, subspace, scalar, interpolation, exponent, krylovDimension)
    %
    %   A value object with read-only properties; vectors are n x 1 columns.

    properties (SetAccess = immutable)
        A                   % the bivector under test (nuga.WittBivector)
        B                   % second operand (nuga.WittBivector)
        Scaled              % A * 0.25
        Foreign             % a bivector of dimension n + 1 (dimension-mismatch checks)
        Vector              % n x 1 vector
        Normal              % n x 1 hyperplane normal
        Support             % n x 1 right-hand side of solveSupport
        Map                 % n x n matrix for mapUsing
        Subspace            % a nuga.WittSubspace (possibly a scalar)
        Scalar              % a random signed scale in +-[0.5, 2)
        Interpolation       % slerp parameter in [0, 1)
        Exponent            % exponential parameter in [-1, 1)
        KrylovDimension     % Krylov subspace dimension in 1..n
    end

    methods
        function obj = CrossWittBivectorInputs(a, b, scaled, foreign, vector, normal, support, map, subspace, ...
                scalar, interpolation, exponent, krylovDimension)
            %CROSSWITTBIVECTORINPUTS The inputs in the order of the Python dataclass fields.
            obj.A = a;
            obj.B = b;
            obj.Scaled = scaled;
            obj.Foreign = foreign;
            obj.Vector = vector;
            obj.Normal = normal;
            obj.Support = support;
            obj.Map = map;
            obj.Subspace = subspace;
            obj.Scalar = scalar;
            obj.Interpolation = interpolation;
            obj.Exponent = exponent;
            obj.KrylovDimension = krylovDimension;
        end
    end
end
