classdef EigenEntry < handle
    %EIGENENTRY One eigenvalue with an eigenspace basis (port of the harness.EigenEntry dataclass).

    properties
        Lam         % eigenvalue (DD scalar, complex in general)
        Basis       % nuga.validations.DDMatrix
        Ambiguous   % logical
    end

    methods
        function obj = EigenEntry(lam, basis, ambiguous)
            %EIGENENTRY EigenEntry(lam, basis, ambiguous).
            obj.Lam = lam;
            obj.Basis = basis;
            obj.Ambiguous = logical(ambiguous);
        end
    end
end
