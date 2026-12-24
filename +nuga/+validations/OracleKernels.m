classdef OracleKernels
    %ORACLEKERNELS Index subsets, minors, Plucker coordinates and compound matrices in DD (port of harness.OracleKernels).
    %   Subsets are bit masks (doubles, bit i-1 for basis vector i) in increasing order, as in
    %   Python; maskIndices returns 1-based indices. Masks need n <= 52.

    methods (Static)
        function masks = subsets(n, k)
            %SUBSETS Row of the masks of the k-subsets of {1..n}, increasing.
            if n > 52
                error('nuga:OverflowError', 'subsets of more than 52 basis vectors');
            end
            allMasks = 0:(2 ^ n - 1);
            count = zeros(size(allMasks));
            for b = 1:n
                count = count + bitget(allMasks, b);
            end
            masks = allMasks(count == k);
        end

        function idx = maskIndices(mask)
            %MASKINDICES 1-based indices of the bits set in mask, increasing.
            idx = find(bitget(mask, 1:52));
        end

        function d = minor(a, rows, columns)
            %MINOR det(a(rows, columns)) (1 for an empty index set); rows and columns are 1-based.
            if isempty(rows)
                d = nuga.validations.DD.ONE;
                return;
            end
            sub = nuga.validations.DDMatrix.wrap(a.A(rows, columns), numel(rows), numel(columns));
            d = sub.determinant();
        end

        function p = pluckerCoordinates(basis, weight)
            %PLUCKERCOORDINATES weight * det(basis(rows, :)) for every row subset (sym column).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            n = basis.Rows;
            k = basis.Columns;
            masks = nuga.validations.OracleKernels.subsets(n, k);
            p = sym(zeros(numel(masks), 1));
            cols = 1:k;
            for i = 1:numel(masks)
                p(i) = weight * nuga.validations.OracleKernels.minor(basis, ...
                    nuga.validations.OracleKernels.maskIndices(masks(i)), cols);
            end
        end

        function out = compound(t, k)
            %COMPOUND The k-th compound matrix of t (minors over the k-subsets in Python's order).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            masks = nuga.validations.OracleKernels.subsets(t.Rows, k);
            subsets = arrayfun(@(m) nuga.validations.OracleKernels.maskIndices(m), masks, 'UniformOutput', false);
            count = numel(subsets);
            a = sym(zeros(count, count));
            for j = 1:count
                for i = 1:count
                    a(i, j) = nuga.validations.OracleKernels.minor(t, subsets{i}, subsets{j});
                end
            end
            out = nuga.validations.DDMatrix.wrap(a, count, count);
        end
    end
end
