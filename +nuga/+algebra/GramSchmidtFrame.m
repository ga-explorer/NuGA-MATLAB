classdef GramSchmidtFrame
    %GRAMSCHMIDTFRAME Euclidean orthonormal frame of a list of vectors, from a QR factorization.
    %   g = nuga.algebra.GramSchmidtFrame(vectors) for a VectorFrame or a Multivector with one
    %   vector in each column.
    %
    %   DirectionNorms(i) is the length of the part of vector i that is orthogonal to the vectors
    %   before it. For the derivatives x', x'', ... of a curve with |x'| = 1, the ratios of
    %   consecutive norms are the curvatures, which also scale the Darboux blades.
    %
    %   See also nuga.algebra.VectorFrame.

    properties (SetAccess = private)
        UnitDirections      % VectorFrame with the orthonormal vectors u_i
        DirectionNorms      % 1 x k lengths of the orthogonal parts
    end

    methods
        function obj = GramSchmidtFrame(vectors)
            %GRAMSCHMIDTFRAME GramSchmidtFrame(vectors).
            if ~isa(vectors, 'nuga.algebra.VectorFrame')
                vectors = nuga.algebra.VectorFrame(vectors);
            end
            F = vectors.toMatrix(max(vectors.Count, vectors.Vectors.SpanDimension));
            [Q, R] = qr(F, 0);
            d = diag(R).';
            obj.DirectionNorms = abs(d);
            obj.UnitDirections = nuga.algebra.VectorFrame.fromMatrix(vectors.Algebra, Q .* (1 - 2 * (d < 0.0)));
        end

        function x = directions(obj)
            %DIRECTIONS The orthogonal parts: unit directions times their lengths, one column each.
            x = obj.UnitDirections.Vectors .* obj.DirectionNorms;
        end

        function k = curvatures(obj)
            %CURVATURES Ratios DirectionNorms(i+1) / DirectionNorms(i).
            k = obj.DirectionNorms(2:end) ./ obj.DirectionNorms(1:end - 1);
        end

        function B = darbouxBlades(obj)
            %DARBOUXBLADES The blades k_i u_i ^ u_(i+1), one column each.
            u = obj.UnitDirections.Vectors;
            B = u.column(1:u.Count - 1).op(u.column(2:u.Count)) .* obj.curvatures();
        end

        function B = darbouxBivector(obj)
            %DARBOUXBIVECTOR The sum of the Darboux blades.
            blades = obj.darbouxBlades();
            B = blades.make(blades.Blades, sum(blades.Values, 2));
        end
    end
end
