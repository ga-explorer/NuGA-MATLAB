classdef Dihedral
    %DIHEDRAL Channel symmetry D_n: cyclic phase shift and phase-order reversal (static methods).
    %   Every piece of R^n under D_n is of real type. So on c copies of R^n the commutant is a sum
    %   of full matrix algebras of c x c matrices, one for each piece. With the quarter turn J the
    %   class is that of the balanced reciprocal circuits. Copies are stacked: the index is
    %   (copy - 1) * n + phase.
    %
    %   Groups          group(n), onCopies(n, c), phaseShift(n), phaseShiftWithQuarterTurn(n),
    %                   onCircuits(n, c, includeReversal, includeCircuitSwaps)
    %   Decomposition   pieces(n), decomposition(n, c), circuitDecomposition(n, c)
    %   Transfer        transferBlocks(A, n, c), fromTransferBlocks(M, n)
    %
    %   See also nuga.symmetry.Groups, nuga.symmetry.ClarkeTransform.

    methods (Static)
        function g = onCopies(n, copies)
            %ONCOPIES D_n on stacked copies of R^n.
            nuga.symmetry.Dihedral.check(n);
            space = sprintf('ℝ^%d', n);
            if copies ~= 1, space = sprintf('ℝ^%d ⊗ ℝ^%d', n, copies); end
            I = eye(copies);
            g = nuga.symmetry.FiniteMatrixGroup(sprintf('D%d on %s', n, space), ...
                {kron(I, nuga.symmetry.Groups.cyclicShiftMatrix(n)), kron(I, nuga.symmetry.Groups.reversalMatrix(n))});
        end

        function g = group(n)
            %GROUP D_n on R^n. Commutant: symmetric circulants, dimension floor(n/2) + 1.
            g = nuga.symmetry.Dihedral.onCopies(n, 1);
        end

        function g = phaseShift(n)
            %PHASESHIFT D_n on the phasor space R^(2n), without J. Commutant dimension 4 * (floor(n/2) + 1).
            g = nuga.symmetry.Dihedral.onCopies(n, 2);
        end

        function g = phaseShiftWithQuarterTurn(n)
            %PHASESHIFTWITHQUARTERTURN D_n x U(1)_J: balanced reciprocal circuits, dimension 2 * (floor(n/2) + 1).
            g = nuga.symmetry.ProductGroup(nuga.symmetry.Dihedral.phaseShift(n), nuga.symmetry.Groups.quarterTurn(n), ...
                sprintf('D%d × U(1)_J on ℝ^%d', n, 2 * n));
        end

        function g = onCircuits(n, circuits, includeReversal, includeCircuitSwaps)
            %ONCIRCUITS Symmetry of c stacked n-phase circuits, index (Re | Im) * c*n + (circuit - 1) * n + phase.
            %   Without the reversal: untransposed circuits. includeCircuitSwaps adds all
            %   permutations of identical circuits.
            if nargin < 3, includeReversal = true; end
            if nargin < 4, includeCircuitSwaps = false; end
            nuga.symmetry.Dihedral.check(n);
            if circuits < 1
                error('nuga:ValueError', 'At least one circuit is required.');
            end
            copies = eye(2 * circuits);
            generators = {kron(copies, nuga.symmetry.Groups.cyclicShiftMatrix(n))};
            name = sprintf('ℤ%d', n);
            if includeReversal
                generators{end + 1} = kron(copies, nuga.symmetry.Groups.reversalMatrix(n));
                name = sprintf('D%d', n);
            end
            if includeCircuitSwaps && circuits > 1
                transposition = eye(circuits);
                transposition = transposition([2, 1, 3:circuits], :);
                generators{end + 1} = kron(kron(eye(2), transposition), eye(n));
                if circuits > 2
                    generators{end + 1} = kron(kron(eye(2), nuga.symmetry.Groups.cyclicShiftMatrix(circuits)), eye(n));
                end
                name = sprintf('%s × S%d', name, circuits);
            end
            finite = nuga.symmetry.FiniteMatrixGroup(sprintf('%s on %d circuits', name, circuits), generators);
            g = nuga.symmetry.ProductGroup(finite, nuga.symmetry.Groups.quarterTurn(circuits * n), ...
                sprintf('%s × U(1)_J on ℂ^%d ⊗ ℂ^%d', name, n, circuits));
        end

        function p = pieces(n)
            %PIECES Struct array of the pieces of R^n, with the fields Label, Basis (orthonormal columns) and Projector.
            %   The zero sequence, the planes of the sequences (k, n-k) and, for even n, the
            %   alternating sequence. The bases are rows of the Clarke matrix.
            nuga.symmetry.Dihedral.check(n);
            C = nuga.symmetry.ClarkeTransform(n).Matrix.';
            piece = @(label, B) struct('Label', label, 'Basis', B, 'Projector', B * B.');
            p = piece('zero sequence', C(:, 1));
            for k = 1:floor((n - 1) / 2)
                p(end + 1) = piece(sprintf('plane of sequences (%d, %d)', k, n - k), C(:, 2 * k:2 * k + 1)); %#ok<AGROW>
            end
            if mod(n, 2) == 0
                p(end + 1) = piece('alternating sequence', C(:, n));
            end
        end

        function c = decomposition(n, copies)
            %DECOMPOSITION D_n on copies of R^n: every piece is of real type (see nuga.symmetry.Commutant).
            if nargin < 2, copies = 1; end
            list = arrayfun(@(p) nuga.symmetry.Commutant.component(p.Label, 1, size(p.Basis, 2), copies), nuga.symmetry.Dihedral.pieces(n), 'UniformOutput', false);
            c = [list{:}];
        end

        function c = circuitDecomposition(n, circuits)
            %CIRCUITDECOMPOSITION D_n x U(1)_J on circuits: every piece is one block of complex type.
            if nargin < 2, circuits = 1; end
            list = arrayfun(@(p) nuga.symmetry.Commutant.component(p.Label, 2, 2 * size(p.Basis, 2), circuits), nuga.symmetry.Dihedral.pieces(n), 'UniformOutput', false);
            c = [list{:}];
        end

        function M = transferBlocks(A, n, copies)
            %TRANSFERBLOCKS The c x c matrix of each piece of an operator that commutes with D_n, c x c x pieces.
            %   A is the sum of kron(M(:, :, p), projector of the piece p).
            p = nuga.symmetry.Dihedral.pieces(n);
            M = zeros(copies, copies, numel(p));
            for k = 1:numel(p)
                b = kron(eye(copies), p(k).Basis(:, 1));
                M(:, :, k) = b.' * A * b;
            end
        end

        function A = fromTransferBlocks(M, n)
            %FROMTRANSFERBLOCKS The inverse of transferBlocks.
            p = nuga.symmetry.Dihedral.pieces(n);
            if size(M, 3) ~= numel(p)
                error('nuga:ValueError', 'One block for each piece is required.');
            end
            A = zeros(n * size(M, 1));
            for k = 1:numel(p)
                A = A + kron(M(:, :, k), p(k).Projector);
            end
        end
    end

    methods (Static, Hidden)
        function check(n)
            %CHECK Error for n < 3.
            if n < 3
                error('nuga:ValueError', 'D_n is used here for n >= 3.');
            end
        end
    end
end
