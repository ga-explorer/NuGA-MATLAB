classdef OperatorClass
    %OPERATORCLASS The algebra of all real-linear operators that commute with a symmetry.
    %   c = nuga.symmetry.OperatorClass(group)
    %     c.basis()               Frobenius-orthonormal basis, D x D x dimension
    %     c.dimension()           number of free real parameters
    %     c.contains(A, tol)      true if A commutes with the group, to a relative tolerance
    %     c.random(rng)           a random member
    %
    %   See also nuga.symmetry.Commutant, nuga.symmetry.SymmetrySignalModel.

    properties (SetAccess = private)
        Symmetry        % the nuga.symmetry.SymmetryGroup
    end

    methods
        function obj = OperatorClass(symmetry)
            %OPERATORCLASS OperatorClass(symmetry).
            obj.Symmetry = symmetry;
        end

        function B = basis(obj)
            %BASIS Frobenius-orthonormal basis (computed at each call).
            B = nuga.symmetry.Commutant.basis(obj.Symmetry);
        end

        function d = dimension(obj)
            %DIMENSION Number of free real parameters.
            d = size(obj.basis(), 3);
        end

        function tf = contains(obj, A, tolerance)
            %CONTAINS True if the commutator of A with each generator is small relative to both.
            if nargin < 3, tolerance = 1e-10; end
            scale = max(1.0, norm(A, 'fro'));
            tf = all(cellfun(@(X) norm(A * X - X * A, 'fro') <= tolerance * scale * max(1.0, norm(X, 'fro')), ...
                obj.Symmetry.Generators));
        end

        function A = random(obj, rng)
            %RANDOM The group average of a matrix with standard normal entries.
            if nargin < 2, rng = []; end
            A = obj.Symmetry.average(randn(nuga.GrassmannSpace.resolveRng(rng), obj.Symmetry.Dimension));
        end
    end
end
