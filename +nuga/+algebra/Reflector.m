classdef Reflector < nuga.algebra.SandwichMap
    %REFLECTOR x -> v x v^-1, the reflection in the line of a vector v.
    %   r = nuga.algebra.Reflector(v). Note the sign difference with nuga.algebra.Versor(v), which
    %   reflects in the hyperplane orthogonal to v.
    %
    %   See also nuga.algebra.Versor, nuga.algebra.BladeSubspace.

    methods
        function obj = Reflector(vector)
            %REFLECTOR Reflector(vector); an error for a null vector.
            obj@nuga.algebra.SandwichMap(vector);
            if ~vector.isKVector(1)
                error('nuga:ValueError', 'A reflector needs a vector.');
            end
            obj.Right = vector.versorInverse();
        end

        function Y = apply(obj, X)
            %APPLY The reflection of a multivector.
            Y = obj.sandwich(X);
        end
    end
end
