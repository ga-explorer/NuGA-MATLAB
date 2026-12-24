classdef HyperplaneReflection < nuga.linalg.DirectionalScaling
    %HYPERPLANEREFLECTION The reflection in the hyperplane orthogonal to a normal.
    %   f = nuga.linalg.HyperplaneReflection(normal) is the directional scaling by -1 along
    %   normal. It is its own inverse.
    %
    %   Example
    %     nuga.linalg.HyperplaneReflection([1 -1]).apply([3; 5])    % [5; 3]
    %
    %   See also nuga.linalg.DirectionalScaling, nuga.linalg.MapSequence.reflections.

    properties (Dependent)
        Normal      % unit normal of the hyperplane (column)
    end

    methods
        function obj = HyperplaneReflection(normal)
            %HYPERPLANEREFLECTION HyperplaneReflection(normal); normal need not be a unit vector.
            obj@nuga.linalg.DirectionalScaling(normal, -1.0);
        end

        function n = get.Normal(obj), n = obj.Direction; end

        function g = inverse(obj)
            %INVERSE The same reflection.
            g = obj;
        end
    end
end
