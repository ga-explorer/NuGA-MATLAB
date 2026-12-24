classdef QuadraticSpaceMetricMatrixKind < int32
    %QUADRATICSPACEMETRICMATRIXKIND How a quadratic space stores its metric matrix.
    %   EUCLIDEAN (identity), DIAGONAL (canonical eta), SYMMETRIC (general
    %   Sylvester M), WITT (null pairs plus a definite tail).
    enumeration
        EUCLIDEAN (0)
        DIAGONAL  (1)
        SYMMETRIC (2)
        WITT      (3)
    end
end
