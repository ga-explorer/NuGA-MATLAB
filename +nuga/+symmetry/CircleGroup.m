classdef CircleGroup < nuga.symmetry.SymmetryGroup
    %CIRCLEGROUP U(1), the matrices expm(phi * J) for a complex structure J with J*J = -I.
    %   g = nuga.symmetry.CircleGroup(name, J). Its average is the complex-linear part
    %   (A - J*A*J) / 2.
    %
    %   See also nuga.symmetry.Groups.quarterTurn.

    properties (SetAccess = private)
        J               % the complex structure
    end

    methods
        function obj = CircleGroup(name, J)
            %CIRCLEGROUP CircleGroup(name, J).
            if norm(J * J + eye(size(J, 1)), 'fro') > 1e-9
                error('nuga:ValueError', 'J must satisfy J*J = -I.');
            end
            obj.Name = name;
            obj.J = J;
            obj.Dimension = size(J, 1);
            obj.Generators = {J};
        end

        function P = average(obj, A)
            %AVERAGE (A - J*A*J) / 2 for each page of A.
            P = obj.commuting(double(A), obj.J);
        end
    end
end
