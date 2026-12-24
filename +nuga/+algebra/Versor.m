classdef Versor < nuga.algebra.SandwichMap
    %VERSOR A product V of invertible vectors, acting by x -> V x^ V^-1 with the grade involution x^.
    %   v = nuga.algebra.Versor(multivector). A single vector v gives -v x v^-1, the reflection in
    %   the hyperplane orthogonal to v.
    %
    %   Versor.fromVectors(X)          product of the columns of a Multivector; the last acts first
    %   Versor.fromMatrix(algebra, M)  versor of an orthogonal matrix, for an orthonormal metric
    %   v.inverse(), v.isValid(tolerance)
    %
    %   See also nuga.algebra.Rotor, nuga.algebra.ScalingRotor, nuga.algebra.Reflector.

    methods
        function obj = Versor(multivector)
            %VERSOR Versor(multivector); an error for a null multivector.
            obj@nuga.algebra.SandwichMap(multivector);
            obj.Right = multivector.versorInverse();
        end

        function Y = apply(obj, X)
            %APPLY V X^ V^-1, where X^ is the grade involution of X if V is odd, else X.
            if obj.Multivector.isOdd()
                X = X.gradeInvolution();
            end
            Y = obj.sandwich(X);
        end

        function v = inverse(obj)
            %INVERSE The versor of the inverse map, of the same class.
            v = feval(class(obj), obj.Right);
        end

        function tf = isValid(obj, tolerance)
            %ISVALID True if the multivector satisfies the defining property of the class.
            if nargin < 2, tolerance = 1e-10; end
            tf = obj.Multivector.isVersor(tolerance);
        end
    end

    methods (Static)
        function v = fromVectors(vectors)
            %FROMVECTORS v_1 v_2 ... v_k for the columns of a Multivector; the reflection of the last one acts first.
            if vectors.Count == 0
                error('nuga:ValueError', 'A versor needs at least one vector. Use Rotor.identity for the identity.');
            end
            v = nuga.algebra.Versor(vectors.Algebra.geometricProduct(vectors));
        end

        function v = fromMatrix(algebra, M)
            %FROMMATRIX A versor of an orthogonal map given by its matrix, for a diagonal metric of 1, -1, 0.
            %   The result is a Rotor when the map has an even number of reflections and V ~V > 0.
            algebra = nuga.algebra.GeometricAlgebra.fromSpace(algebra);
            G = algebra.metricMatrix(size(M, 1));
            if ~isequal(G, diag(diag(G)))
                error('nuga:ValueError', 'The basis of the algebra is not orthonormal.');
            end
            space = nuga.CanonicalQuadraticSpace.canonical(diag(G));
            normals = space.similitudeFromIsometryMatrix(M, 1.0).ReflectionVectorsMatrix;
            x = algebra.geometricProduct(algebra.vectors(normals));
            if mod(size(normals, 2), 2) == 0 && x.normSquared() > 0.0
                v = nuga.algebra.Rotor(x);
            else
                v = nuga.algebra.Versor(x);
            end
        end
    end
end
