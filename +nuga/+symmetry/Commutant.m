classdef Commutant
    %COMMUTANT The operators that commute with a symmetry (static methods).
    %   basis(group)                       orthonormal basis, computed numerically
    %   basisCommutingWith(matrices)       the same for any list of matrices
    %   dimension(group)                   number of free real parameters
    %   projectOntoBasis(A, basis)         the projection, equal to group.average(A)
    %   classifyIrreducible(group)         type of an irreducible representation
    %   schurPrediction(components)        dimension predicted from the decomposition
    %   cyclicDecomposition, quarterTurnDecomposition, cyclicWithQuarterTurnDecomposition,
    %   cyclicWithQuarterTurnAndConjugationDecomposition, specialOrthogonalDecomposition,
    %   torusDecomposition
    %
    %   If the space is a sum of m_i copies of inequivalent real irreducible representations of the
    %   type R, C or H, the commutant is the sum of the m_i x m_i matrices over R, C or H. Its real
    %   dimension is the sum of m_i^2 * t_i with t_i = 1, 2 or 4. A decomposition is a struct array
    %   with the fields Label, Type (t_i), IrrepDimension, Multiplicity (m_i) and
    %   TransferDimension (m_i^2 * t_i).
    %
    %   See also nuga.symmetry.OperatorClass, nuga.symmetry.SymmetryGroup.

    properties (Constant)
        REAL = 1            % real type
        COMPLEX = 2         % complex type
        QUATERNIONIC = 4    % quaternionic type
    end

    methods (Static)
        function B = basis(group, relativeTolerance)
            %BASIS Frobenius-orthonormal basis of the commutant, D x D x dimension.
            if nargin < 2, relativeTolerance = 1e-10; end
            B = nuga.symmetry.Commutant.basisCommutingWith(group.Generators, relativeTolerance);
        end

        function B = basisCommutingWith(matrices, relativeTolerance)
            %BASISCOMMUTINGWITH Frobenius-orthonormal basis of {A : A*X = X*A for every X in the cell array}.
            if nargin < 2, relativeTolerance = 1e-10; end
            if isempty(matrices)
                error('nuga:ValueError', 'At least one matrix is required.');
            end
            D = size(matrices{1}, 1);
            gram = sparse(D * D, D * D);
            for k = 1:numel(matrices)
                C = nuga.symmetry.Kernels.commutationConstraint(matrices{k});
                gram = gram + C.' * C;
            end
            B = reshape(nuga.symmetry.Kernels.nullSpaceOfSymmetricPsd(gram, relativeTolerance), D, D, []);
        end

        function d = dimension(group, relativeTolerance)
            %DIMENSION The dimension of the commutant.
            if nargin < 2, relativeTolerance = 1e-10; end
            d = size(nuga.symmetry.Commutant.basis(group, relativeTolerance), 3);
        end

        function P = projectOntoBasis(A, basis)
            %PROJECTONTOBASIS Orthogonal projection of A on the span of an orthonormal basis (D x D x d).
            B = reshape(basis, numel(A), []);
            P = reshape(B * (B.' * A(:)), size(A));
        end

        function t = classifyIrreducible(group)
            %CLASSIFYIRREDUCIBLE Type (1, 2 or 4) of an irreducible representation, from its commutant dimension.
            t = nuga.symmetry.Commutant.dimension(group);
            if ~any(t == [1, 2, 4])
                error('nuga:ValueError', 'The commutant dimension is %d, so the representation is not irreducible.', t);
            end
        end

        function d = schurPrediction(components)
            %SCHURPREDICTION Dimension of the commutant from a decomposition.
            d = sum([components.TransferDimension]);
        end

        function c = component(label, type, irrepDimension, multiplicity)
            %COMPONENT Struct of one isotypic component.
            c = struct('Label', label, 'Type', type, 'IrrepDimension', irrepDimension, 'Multiplicity', multiplicity, ...
                'TransferDimension', multiplicity ^ 2 * type);
        end

        % ---------------------------------------------------- closed-form decompositions

        function c = cyclicDecomposition(n, copies)
            %CYCLICDECOMPOSITION Z_n on copies of R^n: zero sequence, alternating sequence (even n), planes (k, n-k).
            if nargin < 2, copies = 1; end
            c = nuga.symmetry.Commutant.component('zero sequence', 1, 1, copies);
            if mod(n, 2) == 0
                c(end + 1) = nuga.symmetry.Commutant.component('alternating sequence', 1, 1, copies);
            end
            for k = 1:floor((n - 1) / 2)
                c(end + 1) = nuga.symmetry.Commutant.component(sprintf('sequence pair (%d, %d)', k, n - k), 2, 2, copies); %#ok<AGROW>
            end
        end

        function c = quarterTurnDecomposition(n)
            %QUARTERTURNDECOMPOSITION U(1)_J on R^(2n): n copies of C.
            c = nuga.symmetry.Commutant.component('ℂ with J', 2, 2, n);
        end

        function c = cyclicWithQuarterTurnDecomposition(n)
            %CYCLICWITHQUARTERTURNDECOMPOSITION Z_n x U(1)_J: one complex character per sequence.
            list = arrayfun(@(k) nuga.symmetry.Commutant.component(sprintf('sequence %d', k), 2, 2, 1), 0:n - 1, 'UniformOutput', false);
            c = [list{:}];
        end

        function c = cyclicWithQuarterTurnAndConjugationDecomposition(n)
            %CYCLICWITHQUARTERTURNANDCONJUGATIONDECOMPOSITION Cyclic shifts, quarter turns and conjugation: the real circulants.
            %   The conjugation maps the sequence k to n - k, so these two are one piece of complex type. The zero sequence and, for
            %   even n, the alternating sequence are of real type.
            c = nuga.symmetry.Commutant.component('zero sequence', 1, 2, 1);
            if mod(n, 2) == 0
                c(end + 1) = nuga.symmetry.Commutant.component('alternating sequence', 1, 2, 1);
            end
            for k = 1:floor((n - 1) / 2)
                c(end + 1) = nuga.symmetry.Commutant.component(sprintf('sequence pair (%d, %d)', k, n - k), 2, 4, 1); %#ok<AGROW>
            end
        end

        function c = specialOrthogonalDecomposition(n)
            %SPECIALORTHOGONALDECOMPOSITION SO(n) on R^n: one irreducible, of complex type only for n = 2.
            c = nuga.symmetry.Commutant.component(sprintf('ℝ^%d', n), 1 + (n == 2), n, 1);
        end

        function c = torusDecomposition(planes)
            %TORUSDECOMPOSITION SO(2)^M on R^(2M): M inequivalent planes of complex type.
            list = arrayfun(@(p) nuga.symmetry.Commutant.component(sprintf('plane %d', p), 2, 2, 1), 1:planes, 'UniformOutput', false);
            c = [list{:}];
        end
    end
end
