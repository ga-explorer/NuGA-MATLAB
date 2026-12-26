classdef SpaceVector
    %SPACEVECTOR A vector together with its space, for the derivatives by a vector.
    %   Example
    %     x = nuga.calculus.SpaceVector(nuga.EuclideanQuadraticSpace.euclidean(3), [1; 2; 2]);
    %     nuga.calculus.SpaceOperators.gradient(@(x) norm(x), x)
    %
    %   See also nuga.calculus.SpaceOperators, nuga.calculus.VectorTangent.

    properties (SetAccess = private)
        BaseSpace   % the space
        Value       % the vector (n x 1)
    end

    methods
        function obj = SpaceVector(space, x)
            %SPACEVECTOR SpaceVector(space, x).
            if numel(x) ~= space.Dimensions, error('nuga:ValueError', 'The vector needs one entry per dimension.'); end
            obj.BaseSpace = space;
            obj.Value = double(x(:));
        end
    end
end
