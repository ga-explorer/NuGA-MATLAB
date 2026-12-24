classdef PlaneExponentialKind < int32
    %PLANEEXPONENTIALKIND How PlaneExponential.analyze writes exp of a 2-blade generator.
    %   IDENTITY (exp(L) = I), REFLECTION_PAIR (a product of two reflections whose
    %   normals are given as (u, v) coefficients), CLOSED_FORM (I + F1*L + F2*L^2 for
    %   nearly null planes). Port of nuga.bivectors.plane_exponential.PlaneExponentialKind.
    enumeration
        IDENTITY        (0)
        REFLECTION_PAIR (1)
        CLOSED_FORM     (2)
    end
end
