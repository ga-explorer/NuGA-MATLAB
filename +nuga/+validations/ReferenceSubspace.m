classdef ReferenceSubspace
    %REFERENCESUBSPACE Independent Plucker-coordinate model of blades (port of validations/reference_subspace.py).
    %   The ground truth of the subspace evaluators. A grade-k blade of R^n is stored by its
    %   C(n, k) coordinates in the order of the k-subsets of {1, ..., n} encoded as bit masks
    %   (bit i-1 for index i) and enumerated by Gosper's hack (the C# order). The module
    %   functions are Static methods and ZERO is a Constant property.
    %
    %   Porting notes
    %   - Masks are uint64 (Python ints; n <= 62). index(n, k) is a containers.Map from a
    %     uint64 mask to its 1-based position (Python: 0-based). maskToIndices returns the
    %     1-based indices of the set bits as a row (Python: a 0-based tuple).
    %   - blade(subspace) takes any object with BasisMatrix and Weight; blade(basis, weight)
    %     takes an n x k matrix.

    properties (Constant)
        ZERO = nuga.validations.ReferenceBlade(0, 0)   % the zero scalar blade
    end

    methods (Static)
        function m = masks(n, k)
            %MASKS The k-subsets of n indices as uint64 bit masks (row), in Gosper order.
            [m, ~] = nuga.validations.ReferenceSubspace.combinations(n, k);
        end

        function map = index(n, k)
            %INDEX containers.Map from a uint64 mask to its 1-based position in masks(n, k).
            [~, map] = nuga.validations.ReferenceSubspace.combinations(n, k);
        end

        function idx = maskToIndices(mask)
            %MASKTOINDICES 1-based indices of the set bits of a mask (ascending row).
            idx = find(bitget(uint64(mask), 1:64));
        end

        function s = reverseSign(k)
            %REVERSESIGN Sign of the reverse on grade k: (-1)^(k(k-1)/2).
            if mod(k * (k - 1) / 2, 2) == 0
                s = 1;
            else
                s = -1;
            end
        end

        function s = gradeInvolutionSign(k)
            %GRADEINVOLUTIONSIGN (-1)^k.
            if mod(k, 2) == 0
                s = 1;
            else
                s = -1;
            end
        end

        function s = reorderSign(a, b)
            %REORDERSIGN Sign of the permutation that sorts the concatenation of the index sets of masks a and b.
            a = uint64(a);
            b = uint64(b);
            swaps = 0;
            a = bitshift(a, -1);
            while a ~= 0
                swaps = swaps + nuga.validations.ReferenceSubspace.popCount(bitand(a, b));
                a = bitshift(a, -1);
            end
            if mod(swaps, 2) == 0
                s = 1;
            else
                s = -1;
            end
        end

        function x = norm(values)
            %NORM Scaled 2-norm: max|v| * sqrt(sum((v / max|v|)^2)); 0 for no values.
            v = double(values(:));
            if isempty(v)
                x = 0.0;
                return;
            end
            scale = max(abs(v), [], 'includenan');
            if scale == 0.0 || ~isfinite(scale)
                x = scale;
                return;
            end
            y = v / scale;
            x = scale * sqrt(sum(y .* y));
        end

        function d = determinant(a)
            %DETERMINANT Gaussian elimination with partial pivoting (exact-zero pivot gives 0), C# column loop.
            m = double(a);
            if ~ismatrix(m) || size(m, 1) ~= size(m, 2)
                error('nuga:ValueError', 'Square matrix required.');
            end
            sz = size(m, 1);
            d = 1.0;
            for c = 1:sz
                col = abs(m(c:end, c));
                p = find(isnan(col), 1);        % numpy argmax returns the first NaN
                if isempty(p)
                    [~, p] = max(col);
                end
                p = c - 1 + p;
                best = abs(m(p, c));
                if best == 0.0
                    d = 0.0;
                    return;
                end
                if p ~= c
                    m([c, p], c:end) = m([p, c], c:end);
                    d = -d;
                end
                pivot = m(c, c);
                d = d * pivot;
                f = m(c + 1:end, c) / pivot;
                m(c + 1:end, c + 1:end) = m(c + 1:end, c + 1:end) - f * m(c, c + 1:end);
            end
        end

        function b = blade(basis, weight)
            %BLADE Plucker coordinates w*det(B(S, :)) of the blade spanned by the columns of basis.
            %   blade(subspace) uses the subspace's BasisMatrix and Weight.
            if nargin < 2 || isempty(weight)
                sub = basis;
                b = nuga.validations.ReferenceSubspace.blade(sub.BasisMatrix, sub.Weight);
                return;
            end
            bm = double(basis);
            [n, k] = size(bm);
            if k > n
                b = nuga.validations.ReferenceSubspace.ZERO;
                return;
            end
            ms = nuga.validations.ReferenceSubspace.masks(n, k);
            coords = zeros(numel(ms), 1);
            for t = 1:numel(ms)
                rows = nuga.validations.ReferenceSubspace.maskToIndices(ms(t));
                if k
                    coords(t) = weight * nuga.validations.ReferenceSubspace.determinant(bm(rows, :));
                else
                    coords(t) = weight * 1.0;
                end
            end
            b = nuga.validations.ReferenceBlade(k, coords);
        end

        function b = pseudoscalar(n)
            %PSEUDOSCALAR The unit pseudoscalar e1^...^en.
            b = nuga.validations.ReferenceBlade(n, 1.0);
        end

        function r = leftContraction(n, a, b)
            %LEFTCONTRACTION Euclidean left contraction a _| b of two reference blades of R^n.
            if a.Grade > b.Grade
                r = nuga.validations.ReferenceSubspace.ZERO;
                return;
            end
            g = b.Grade - a.Grade;
            masksB = nuga.validations.ReferenceSubspace.masks(n, b.Grade);
            indexA = nuga.validations.ReferenceSubspace.index(n, a.Grade);
            indexG = nuga.validations.ReferenceSubspace.index(n, g);
            result = zeros(numel(nuga.validations.ReferenceSubspace.masks(n, g)), 1);
            for tb = 1:numel(masksB)
                t = masksB(tb);
                beta = b.Coordinates(tb);
                if beta == 0.0
                    continue;
                end
                s = t;
                while true
                    if nuga.validations.ReferenceSubspace.popCount(s) == a.Grade
                        alpha = a.Coordinates(indexA(s));
                        if alpha ~= 0.0
                            pos = indexG(bitand(t, bitcmp(s)));
                            result(pos) = result(pos) + nuga.validations.ReferenceSubspace.reorderSign(s, t) * alpha * beta;
                        end
                    end
                    if s == 0
                        break;
                    end
                    s = bitand(s - 1, t);
                end
            end
            r = nuga.validations.ReferenceBlade(g, result);
        end

        function e = error(actual, expected, scale)
            %ERROR Relative coordinate error ||actual - expected|| / max(||expected||, scale, 5e-324).
            %   Blades of different grades give (||actual|| + ||expected||) / denominator.
            denominator = nuga.validations.GrassmannChecks.pyMax(expected.Norm, scale, 5e-324);
            if actual.Grade ~= expected.Grade || ~isequal(size(actual.Coordinates), size(expected.Coordinates))
                e = (actual.Norm + expected.Norm) / denominator;
                return;
            end
            e = nuga.validations.ReferenceSubspace.norm(actual.Coordinates - expected.Coordinates) / denominator;
        end

        function tf = sameValues(a, b)
            %SAMEVALUES Same shape and bitwise-equal values (NaN differs from NaN).
            tf = isequal(size(a), size(b)) && isequal(a, b);
        end

        function tf = isExactlySymmetric(a)
            %ISEXACTLYSYMMETRIC a equals its transpose exactly.
            tf = isequal(a, a.');
        end

        function c = conditionNumber(a)
            %CONDITIONNUMBER max(1, s_max / s_min) from the singular values (Inf when s_min = 0; 1 when empty).
            a = double(a);
            if isempty(a)
                c = 1.0;
                return;
            end
            if ~all(isfinite(a(:)))
                error('nuga:LinAlgError', 'SVD did not converge');
            end
            s = svd(a);
            smallest = s(end);
            if smallest > 0.0
                c = max(1.0, s(1) / smallest);
            else
                c = Inf;
            end
        end

        function p = spanProjector(q)
            %SPANPROJECTOR Q*Q' (zero matrix for no columns).
            q = double(q);
            if size(q, 2) == 0
                p = zeros(size(q, 1), size(q, 1));
                return;
            end
            p = q * q.';
        end
    end

    methods (Static, Hidden)
        function [m, map] = combinations(n, k)
            %COMBINATIONS Cached (masks, index) of the k-subsets of n indices (Python _combinations).
            persistent cache
            if isempty(cache)
                cache = containers.Map('KeyType', 'char', 'ValueType', 'any');
            end
            if n < 0 || n > 62 || k < 0 || k > n
                error('nuga:ValueError', 'Invalid combination (%d choose %d).', n, k);
            end
            key = sprintf('%d,%d', n, k);
            if isKey(cache, key)
                entry = cache(key);
                m = entry{1};
                map = entry{2};
                return;
            end
            if k == 0
                m = uint64(0);
            else
                count = nchoosek(n, k);
                m = zeros(1, count, 'uint64');
                limit = bitshift(uint64(1), n);
                x = bitshift(uint64(1), k) - 1;
                t = 0;
                while x < limit
                    t = t + 1;
                    m(t) = x;
                    c = bitand(x, bitcmp(x) + 1);
                    r = x + c;
                    x = bitor(idivide(bitshift(bitxor(r, x), -2), c), r);
                end
                m = m(1:t);
            end
            map = containers.Map('KeyType', 'uint64', 'ValueType', 'double');
            for t = 1:numel(m)
                map(m(t)) = t;
            end
            cache(key) = {m, map};
        end

        function c = popCount(x)
            %POPCOUNT Number of set bits of a uint64.
            c = sum(bitget(uint64(x), 1:64));
        end
    end
end
