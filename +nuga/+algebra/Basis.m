classdef Basis
    %BASIS Basis blades as bit masks, and the sign rules of their products (static methods).
    %   The basis blade e_i1 ^ ... ^ e_ik with i1 < ... < ik is stored as the uint64 number
    %   whose bits i1, ..., ik are set. Bit 1 is the lowest bit, so
    %
    %     1 -> 0,  e1 -> 1,  e2 -> 2,  e1^e2 -> 3,  e3 -> 4,  e1^e3 -> 5,  e2^e3 -> 6, ...
    %
    %   At most 64 basis vectors are possible. All methods work on whole arrays of blades.
    %
    %   All products are defined from the geometric product of basis blades A and B, by keeping
    %   one grade of the result:
    %
    %     'gp'   geometric product        always
    %     'op'   outer product            A and B share no basis vector
    %     'lcp'  left contraction         A is a subset of B
    %     'rcp'  right contraction        B is a subset of A
    %     'sp'   scalar product           A = B
    %     'fdp'  fat-dot product          A is a subset of B, or B of A
    %     'hip'  Hestenes inner product   the same, and neither is a scalar
    %
    %   See also nuga.algebra.GeometricAlgebra, nuga.algebra.Multivector.

    properties (Constant)
        MAX_DIMENSION = 64      % largest number of basis vectors
        PRODUCTS = {'gp', 'op', 'lcp', 'rcp', 'sp', 'fdp', 'hip'}   % names of the products
    end

    methods (Static)
        function g = gradeOf(blades)
            %GRADEOF Number of basis vectors of each blade (double array of the same size).
            g = nuga.algebra.Basis.bitCount(uint64(blades));
        end

        function indices = indicesOf(blade)
            %INDICESOF Ascending 1-based basis vector indices of one blade (row).
            indices = find(bitget(uint64(blade), 1:64));
        end

        function [sgn, blade] = bladeOf(indices)
            %BLADEOF Sign and bit mask of e_i1 ^ e_i2 ^ ... for indices in the given order; sign 0 for a repeated index.
            indices = double(indices(:).');
            if any(indices < 1 | indices > nuga.algebra.Basis.MAX_DIMENSION | indices ~= fix(indices))
                error('nuga:IndexError', 'Basis indices must be integers from 1 to 64.');
            end
            blade = uint64(0);
            if numel(unique(indices)) < numel(indices)
                sgn = 0;
                return;
            end
            inversions = sum(sum(triu(indices.' > indices)));
            sgn = 1 - 2 * mod(inversions, 2);
            for i = indices
                blade = bitset(blade, i);
            end
        end

        function b = bladesOfGrade(n, k)
            %BLADESOFGRADE All blades of grade k of n basis vectors, as an ascending uint64 column.
            if k < 0 || k > n
                b = zeros(0, 1, 'uint64');
            elseif k == 0
                b = uint64(0);
            else
                b = sort(sum(bitshift(uint64(1), nchoosek(1:n, k) - 1), 2, 'native'));
            end
        end

        function s = euclideanGpSign(a, b)
            %EUCLIDEANGPSIGN Sign (arrays of one size, or a scalar) of e_A e_B = +-e_(A xor B) when all basis vectors square to +1.
            swaps = nuga.algebra.Basis.bitCount(bitand(nuga.algebra.Basis.swapParityMask(uint64(a)), uint64(b)));
            s = 1 - 2 * mod(swaps, 2);
        end

        function s = opSign(a, b)
            %OPSIGN Sign of the wedge of two blades, 0 where they share a basis vector.
            s = nuga.algebra.Basis.euclideanGpSign(a, b) .* (bitand(uint64(a), uint64(b)) == 0);
        end

        function s = reverseSign(grade)
            %REVERSESIGN (-1)^(k(k-1)/2).
            s = 1 - 2 * (mod(grade, 4) >= 2);
        end

        function s = gradeInvolutionSign(grade)
            %GRADEINVOLUTIONSIGN (-1)^k.
            s = 1 - 2 * mod(grade, 2);
        end

        function s = cliffordConjugateSign(grade)
            %CLIFFORDCONJUGATESIGN (-1)^(k(k+1)/2).
            s = nuga.algebra.Basis.reverseSign(grade + 1);
        end

        function m = swapParityMask(a)
            %SWAPPARITYMASK a>>1 xor a>>2 xor ...
            %   Sorting the indices of e_A e_B takes an odd number of swaps exactly when this mask
            %   and B share an odd number of bits.
            m = bitshift(a, -1);
            for shift = [1, 2, 4, 8, 16, 32]
                m = bitxor(m, bitshift(m, -shift));
            end
        end

        function name = bladeName(blade)
            %BLADENAME Text such as e124; with an index above 9, e(1,12); 'e' for the scalar blade.
            indices = nuga.algebra.Basis.indicesOf(blade);
            if any(indices > 9)
                name = ['e(', strjoin(arrayfun(@(i) sprintf('%d', i), indices, 'UniformOutput', false), ','), ')'];
            else
                name = ['e', sprintf('%d', indices)];
            end
        end
    end

    methods (Static, Hidden)
        function n = bitCount(x)
            %BITCOUNT Number of set bits of each element of a uint64 array.
            persistent table                    % bit counts of 0 ... 65535
            if isempty(table)
                table = 0;
                for k = 1:16
                    table = [table, table + 1]; %#ok<AGROW>
                end
            end
            low = uint64(65535);
            n = reshape(table(double(bitand(x, low)) + 1), size(x));
            x = bitshift(x, -16);
            while any(x(:))
                n = n + reshape(table(double(bitand(x, low)) + 1), size(x));
                x = bitshift(x, -16);
            end
        end
    end
end
