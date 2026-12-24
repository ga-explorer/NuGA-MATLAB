classdef Convert
    %CONVERT Conversions between multivectors and the matrix classes of NuGA (static methods).
    %   A subspace such as nuga.QuadraticSubspace is a blade w q_1 ^ ... ^ q_k, a bivector is a
    %   grade-2 multivector, and a similitude is a scaling times a product of reflections, which is
    %   a versor.
    %
    %     fromSubspace, toSubspace        fromBivector, toBivector      fromSimilitude, toSimilitude
    %     bladeFromColumns                the blade of the columns of a matrix
    %     bladeFactors                    vectors whose outer product is a given blade
    %
    %   The quadratic spaces work with n x k matrices, so they are the better choice for blades
    %   and orthogonal maps in large dimensions. Multivectors also represent sums of blades of any
    %   grade.
    %
    %   Example
    %     space = nuga.CanonicalQuadraticSpace.minkowski(4);
    %     s = space.subspace(randn(4, 2), 1.5);
    %     X = nuga.algebra.Convert.fromSubspace(s);          % a 2-blade
    %     t = nuga.algebra.Convert.toSubspace(X, space);     % the same subspace
    %
    %   See also nuga.algebra.Multivector, nuga.algebra.BladeSubspace.

    methods (Static)
        function X = bladeFromColumns(space, B, weight)
            %BLADEFROMCOLUMNS weight * b_1 ^ ... ^ b_k for the columns of B; the coefficients are its k x k minors.
            if nargin < 3, weight = 1.0; end
            algebra = nuga.algebra.GeometricAlgebra.fromSpace(space);
            B = double(B);
            if size(B, 2) > size(B, 1)
                X = algebra.zero();
            else
                X = algebra.outerProduct(algebra.vectors(B)) * weight;
            end
        end

        function [c, B] = bladeFactors(blade, tolerance)
            %BLADEFACTORS [c, B] with blade = c * b_1 ^ ... ^ b_k for the columns of the n x k matrix B.
            %   B has a k x k identity block in the rows of the largest coefficient c, and no entry
            %   above 1 in magnitude. An error is raised if the multivector is not a blade to within
            %   the relative tolerance (default 1e-10).
            if nargin < 2, tolerance = 1e-10; end
            [c, B, isBlade] = nuga.algebra.Convert.factorize(blade, tolerance);
            if ~isBlade
                error('nuga:ValueError', 'The multivector is not a blade (an outer product of vectors).');
            end
        end

        function X = fromSubspace(subspace, algebra)
            %FROMSUBSPACE The blade of a subspace such as nuga.QuadraticSubspace.
            if nargin < 2, algebra = nuga.algebra.GeometricAlgebra.fromSpace(subspace.BaseSpace); end
            X = nuga.algebra.Convert.bladeFromColumns(algebra, subspace.BasisMatrix, subspace.Weight);
        end

        function s = toSubspace(blade, space)
            %TOSUBSPACE The subspace of a space for a blade given in the same coordinates.
            nuga.algebra.Convert.checkMetric(blade, space);
            [c, B] = nuga.algebra.Convert.bladeFactors(blade);
            if isempty(B)
                s = space.scalar(c);
            else
                B(end + 1:space.Dimensions, :) = 0.0;
                s = space.subspace(B, c, false);
            end
        end

        function X = fromBivector(bivector, algebra)
            %FROMBIVECTOR The grade-2 multivector of a bivector such as nuga.QuadraticBivector.
            if nargin < 2, algebra = nuga.algebra.GeometricAlgebra.fromSpace(bivector.BaseSpace); end
            X = algebra.bivector(bivector.CoefficientsMatrix);
        end

        function b = toBivector(X, space)
            %TOBIVECTOR The bivector of a space for a grade-2 multivector in the same coordinates.
            nuga.algebra.Convert.checkMetric(X, space);
            if ~X.isKVector(2)
                error('nuga:ValueError', 'The multivector has terms that are not of grade 2.');
            end
            C = X.toSkewMatrix(space.Dimensions);
            if ismethod(space, 'bivectorFromCoefficientsMatrix')
                b = space.bivectorFromCoefficientsMatrix(C);
            else
                b = space.bivector(C);
            end
        end

        function X = fromSimilitude(similitude, algebra)
            %FROMSIMILITUDE The versor n_1 n_2 ... of the reflection normals of a similitude.
            %   Its scaling factor is not part of a versor and is ignored; see
            %   nuga.algebra.ScalingRotor for scaled rotors.
            if nargin < 2, algebra = nuga.algebra.GeometricAlgebra.fromSpace(similitude.BaseSpace); end
            X = algebra.geometricProduct(algebra.vectors(similitude.ReflectionVectorsMatrix));
        end

        function s = toSimilitude(versor, space, scalingFactor)
            %TOSIMILITUDE The similitude x -> scalingFactor * V x^ V^-1 of a space.
            if nargin < 3, scalingFactor = 1.0; end
            nuga.algebra.Convert.checkMetric(versor, space);
            M = nuga.algebra.Versor(versor).toMatrix(space.Dimensions);
            s = space.similitudeFromIsometryMatrix(M, scalingFactor);
        end
    end

    methods (Static, Hidden)
        function tf = isBladeColumn(x, tolerance)
            %ISBLADECOLUMN True if one multivector is a blade.
            [~, ~, tf] = nuga.algebra.Convert.factorize(x, tolerance);
        end

        function [c, B, isBlade] = factorize(blade, tolerance)
            %FACTORIZE The work of bladeFactors, with a flag in place of an error.
            blade.requireOne();
            g = blade.grades();
            n = blade.denseSize([]);
            c = 0.0;
            B = zeros(n, 0);
            isBlade = numel(g) <= 1;
            if isempty(g) || ~isBlade, return; end
            [~, k] = max(abs(blade.Values));
            c = blade.Values(k);
            pivot = blade.Blades(k);
            B = zeros(n, g);
            rows = nuga.algebra.Basis.indicesOf(pivot);
            for j = 1:g
                % Replacing column j of the pivot minor by row m of B gives the coordinate m of b_j:
                % the coefficient of (pivot without e_rows(j)) ^ e_m, up to the sign of the order.
                rest = bitset(pivot, rows(j), 0);
                common = bitand(blade.Blades, rest) == rest;
                extra = bitxor(blade.Blades(common), rest);
                m = round(log2(double(extra))) + 1;
                between = @(i) nuga.algebra.Basis.gradeOf(bitshift(rest, -i));
                passed = arrayfun(between, m(:)) - between(rows(j));
                B(m, j) = blade.Values(common) .* (1 - 2 * mod(passed(:), 2)) / c;
            end
            if g > 1
                rest = nuga.algebra.Convert.bladeFromColumns(blade.Algebra, B, c) - blade;
                isBlade = rest.enorm() <= tolerance * blade.enorm();
            end
        end

        function checkMetric(x, space)
            %CHECKMETRIC Error unless the algebra of x has the metric of the space.
            n = space.Dimensions;
            if x.SpanDimension > n
                error('nuga:ValueError', 'The multivector uses basis vectors beyond the dimension %d of the space.', n);
            end
            other = nuga.algebra.GeometricAlgebra.fromSpace(space);
            if (isfinite(x.Algebra.Dimension) && x.Algebra.Dimension ~= n) ...
                    || ~isequal(x.Algebra.metricMatrix(n), other.metricMatrix(n))
                error('nuga:ValueError', 'The algebra and the space have different metrics.');
            end
        end
    end
end
