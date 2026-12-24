classdef (Abstract) SandwichMap < nuga.algebra.LinearMap
    %SANDWICHMAP Base class of the maps x -> A x B on multivectors that keep the grade.
    %   The subclasses are Versor, ScalingRotor, Rotor and Reflector. Their Multivector may hold N
    %   versors. Then the map acts with versor k on column k of X, or with all versors on a
    %   single X.
    %
    %   See also nuga.algebra.Versor, nuga.algebra.Reflector.

    properties (SetAccess = protected)
        Multivector         % the versor A
    end

    properties (SetAccess = protected, Hidden)
        Right               % the right factor B, the inverse or the reverse of A
    end

    methods
        function obj = SandwichMap(multivector)
            %SANDWICHMAP Used by the constructors of the subclasses.
            obj@nuga.algebra.LinearMap(multivector.Algebra);
            obj.Multivector = multivector;
        end
    end

    methods (Hidden)
        function Y = sandwich(obj, X)
            %SANDWICH A X B. A versor maps grade k to grade k; other grades hold only rounding errors and are dropped.
            obj.requireSameAlgebra(X);
            Y = obj.Multivector.gp(X).gp(obj.Right).grade(X.grades());
        end

        function Y = bladeImages(obj, blades)
            %BLADEIMAGES Images of the basis blades, one column each.
            obj.Multivector.requireOne();
            Y = obj.apply(nuga.algebra.Multivector.basisBlades(obj.Algebra, blades));
        end
    end
end
