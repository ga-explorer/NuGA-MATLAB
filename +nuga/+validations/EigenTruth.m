classdef EigenTruth < handle
    %EIGENTRUTH One eigenvalue with multiplicities and real bases of its eigenspaces (port of the harness.EigenTruth dataclass).
    %   Lam (DD scalar, complex in general; complex eigenvalues are stored with Im > 0),
    %   IsReal, Algebraic and Geometric multiplicities, Standard and Generalized (orthonormal
    %   real bases as DDMatrix: re/im parts interleaved for a complex eigenvalue) and Ambiguous.

    properties
        Lam
        IsReal
        Algebraic
        Geometric
        Standard
        Generalized
        Ambiguous
    end

    methods
        function obj = EigenTruth(lam, isReal, algebraic, geometric, standard, generalized, ambiguous)
            %EIGENTRUTH EigenTruth(lam, isReal, algebraic, geometric, standard, generalized, ambiguous).
            obj.Lam = lam;
            obj.IsReal = logical(isReal);
            obj.Algebraic = algebraic;
            obj.Geometric = geometric;
            obj.Standard = standard;
            obj.Generalized = generalized;
            obj.Ambiguous = logical(ambiguous);
        end
    end
end
