classdef PlaneCase
    %PLANECASE One plane of the PlaneExponential branch check (port of grassmann_checks.py PlaneCase).
    %   An immutable value class (Python frozen dataclass): the plane span{U, V}, a parameter
    %   (angle, rapidity or weight) and whether the parameter is an angle (AngleWeighted).
    %
    %   c = nuga.validations.PlaneCase(name, u, v, parameter, angleWeighted)

    properties (SetAccess = immutable)
        Name            % case label, e.g. 'elliptic(+,+)'
        U               % first spanning vector (column)
        V               % second spanning vector (column)
        Parameter       % angle / rapidity / weight
        AngleWeighted   % true when Parameter is an angle of a non-degenerate plane
    end

    methods
        function obj = PlaneCase(name, u, v, parameter, angleWeighted)
            %PLANECASE PlaneCase(name, u, v, parameter, angleWeighted).
            obj.Name = char(name);
            obj.U = reshape(double(u), [], 1);
            obj.V = reshape(double(v), [], 1);
            obj.Parameter = double(parameter);
            obj.AngleWeighted = logical(angleWeighted);
        end
    end
end
