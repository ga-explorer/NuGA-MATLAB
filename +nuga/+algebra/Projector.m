classdef Projector < nuga.algebra.LinearMap
    %PROJECTOR Orthogonal projection x -> (x . A^-1) . A on a non-null blade A (left contractions).
    %   p = nuga.algebra.Projector(blade); p.apply(X) or p * X.
    %
    %   See also nuga.algebra.BladeSubspace, nuga.algebra.LinearMap.

    properties (SetAccess = private)
        Blade               % the blade A
        BladeInverse        % A^-1
    end

    methods
        function obj = Projector(blade)
            %PROJECTOR Projector(blade); an error for a null blade.
            obj@nuga.algebra.LinearMap(blade.Algebra);
            obj.Blade = blade;
            obj.BladeInverse = blade.versorInverse();
        end

        function Y = apply(obj, X)
            %APPLY The projection of a multivector.
            Y = X.lcp(obj.BladeInverse).lcp(obj.Blade);
        end
    end

    methods (Hidden)
        function Y = bladeImages(obj, blades)
            %BLADEIMAGES Projections of the basis blades, one column each.
            Y = obj.apply(nuga.algebra.Multivector.basisBlades(obj.Algebra, blades));
        end
    end
end
