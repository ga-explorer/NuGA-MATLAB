classdef LinearMap
    %LINEARMAP Linear map on the multivectors of a nuga.algebra.GeometricAlgebra.
    %   f = nuga.algebra.LinearMap(algebra, image) is the map with the images image(indices) of the
    %   basis blades; image is a function that takes a row of basis vector indices and returns a
    %   multivector. The other maps are subclasses:
    %
    %     Outermorphism   extension of a matrix on vectors to all grades
    %     Versor          x -> V x^ V^-1, a product of reflections
    %     ScalingRotor    x -> S x ~S, a rotation with scaling
    %     Rotor           x -> R x ~R, a rotation
    %     Reflector       x -> v x v^-1, the reflection in a line
    %     Projector       orthogonal projection on a blade
    %     MapSequence     maps applied one after the other
    %
    %   All maps share these methods. A Multivector with N columns is mapped in one step.
    %     f.apply(X), f * X         the image of X
    %     f * g                     the composition "first g, then f"
    %     f.mapVectors(M)           images of the columns of a matrix, as a matrix
    %     f.toMatrix(n)             matrix of the map on vectors
    %     f.toMultivectorMatrix(n)  matrix on the arrays of Multivector.toArray
    %     f.isGradePreserving(n)    true if every blade is mapped to its own grade
    %
    %   See also nuga.algebra.Outermorphism, nuga.algebra.Rotor, nuga.algebra.Multivector.

    properties (SetAccess = protected)
        Algebra                 % the nuga.algebra.GeometricAlgebra
    end

    properties (SetAccess = protected, Hidden)
        ImageFunction = []      % function handle: row of indices -> Multivector
    end

    methods
        function obj = LinearMap(algebra, image)
            %LINEARMAP LinearMap(algebra, image) from the images of the basis blades.
            if nargin == 0, algebra = nuga.algebra.GeometricAlgebra(); end
            obj.Algebra = nuga.algebra.GeometricAlgebra.fromSpace(algebra);
            if nargin > 1, obj.ImageFunction = image; end
        end

        function Y = apply(obj, X)
            %APPLY The image of a multivector (all its columns).
            obj.requireSameAlgebra(X);
            images = obj.bladeImages(X.Blades);
            Y = X.make(images.Blades, images.Values * X.Values);
        end

        function Y = mapVectors(obj, M)
            %MAPVECTORS Images of the columns of an n x N matrix, as an n x N matrix.
            Y = obj.apply(obj.Algebra.vectors(M)).toVector(size(M, 1));
        end

        function M = toMatrix(obj, n)
            %TOMATRIX Matrix of the map on vectors; column i is the image of e_i.
            if nargin < 2, n = []; end
            n = obj.Algebra.sizeOrDefault(n);
            M = obj.apply(obj.Algebra.basisVector(1:n)).toVector(n);
        end

        function M = toMultivectorMatrix(obj, n)
            %TOMULTIVECTORMATRIX The 2^n x 2^n matrix of the map on the arrays of Multivector.toArray.
            if nargin < 2, n = []; end
            n = obj.Algebra.sizeOrDefault(n);
            if n > 12
                error('nuga:ValueError', 'Multivector matrices are limited to 12 basis vectors.');
            end
            M = obj.bladeImages(uint64(0:2 ^ n - 1)).toArray(n);
        end

        function tf = isGradePreserving(obj, n, tolerance)
            %ISGRADEPRESERVING True if the image of every basis blade has the grade of the blade.
            if nargin < 2, n = []; end
            if nargin < 3, tolerance = 1e-10; end
            blades = uint64(0:2 ^ obj.Algebra.sizeOrDefault(n) - 1);
            Y = obj.bladeImages(blades);
            wrong = nuga.algebra.Basis.gradeOf(Y.Blades(:)) ~= nuga.algebra.Basis.gradeOf(blades);
            tf = all(abs(Y.Values(wrong)) <= tolerance);
        end

        function z = mtimes(f, x)
            %MTIMES f * X is the image of a multivector; f * g is the composition "first g, then f".
            if isa(x, 'nuga.algebra.Multivector')
                z = f.apply(x);
            elseif isa(f, 'nuga.algebra.LinearMap') && isa(x, 'nuga.algebra.LinearMap')
                z = nuga.algebra.MapSequence({x, f});
            else
                error('nuga:TypeError', 'A map can act on a multivector or be composed with another map.');
            end
        end
    end

    methods (Static)
        function f = fromImages(algebra, indexLists, images)
            %FROMIMAGES From the images of some basis blades; all other blades map to 0.
            %   indexLists is a cell array of index rows such as {1, 2, [1 2]}, and images is a
            %   Multivector with one column for each of them.
            algebra = nuga.algebra.GeometricAlgebra.fromSpace(algebra);
            f = nuga.algebra.LinearMap(algebra, ...
                @(indices) nuga.algebra.LinearMap.lookUp(algebra, indexLists, images, indices));
        end

        function f = diagonal(algebra, factor)
            %DIAGONAL Every basis blade is multiplied by factor(indices).
            algebra = nuga.algebra.GeometricAlgebra.fromSpace(algebra);
            f = nuga.algebra.LinearMap(algebra, @(indices) algebra.bladeTerm(indices, factor(indices)));
        end

        function f = identity(algebra)
            %IDENTITY The map that changes nothing.
            f = nuga.algebra.LinearMap.diagonal(algebra, @(indices) 1.0);
        end
    end

    methods (Hidden)
        function Y = bladeImages(obj, blades)
            %BLADEIMAGES One column for the image of each basis blade.
            if isempty(blades)
                Y = nuga.algebra.Multivector(obj.Algebra, zeros(0, 1, 'uint64'), zeros(0, 0));
                return;
            end
            list = arrayfun(@(b) obj.ImageFunction(nuga.algebra.Basis.indicesOf(b)), blades, 'UniformOutput', false);
            Y = nuga.algebra.Multivector.stack(list);
        end

        function requireSameAlgebra(obj, X)
            %REQUIRESAMEALGEBRA Error if a multivector belongs to another algebra.
            if ~isa(X, 'nuga.algebra.Multivector') || X.Algebra ~= obj.Algebra
                error('nuga:ValueError', 'A multivector of the algebra of the map is required.');
            end
        end
    end

    methods (Static, Hidden)
        function y = lookUp(algebra, indexLists, images, indices)
            %LOOKUP The stored image of a basis blade, or 0.
            k = find(cellfun(@(list) isequal(list(:).', indices(:).'), indexLists) ...
                | cellfun(@(list) isempty(list) && isempty(indices), indexLists), 1);
            if isempty(k)
                y = algebra.zero();
            else
                y = images.column(k);
            end
        end
    end
end
