classdef GeometricAlgebra
    %GEOMETRICALGEBRA A geometric (Clifford) algebra: a metric plus factories for multivectors.
    %   There are two kinds of metric:
    %
    %   ga = nuga.algebra.GeometricAlgebra(q, r)   has an open number of basis vectors (up to 64):
    %       e1 ... eq square to -1, the next r to 0, and all others to +1. Time and memory
    %       depend only on the number of stored terms.
    %   ga = nuga.algebra.GeometricAlgebra.fromMetric(M)   (also fromSignature, fromDiagonal,
    %       fromForm, fromSpace) has a fixed dimension and any symmetric metric matrix, in the
    %       coordinate order of the rest of NuGA. The metric need not be diagonal: coefficients
    %       refer to the outer-product basis, and the geometric product follows from
    %       e_i X = e_i ^ X + e_i . X.
    %
    %   Two algebras are equal (==) if their metrics are equal, and only then can their
    %   multivectors be combined.
    %
    %   Factories of multivectors (columns of a matrix give several multivectors at once)
    %     vector, vectors, scalar, zero, basisVector, bladeTerm, bivector, multivector,
    %     pseudoscalar, pseudoscalarInverse, outerProduct, geometricProduct,
    %     randomVector, randomKVector, randomBlade, randomMultivector
    %
    %   Example: rotate 1000 vectors by the rotor of a bivector
    %     ga = nuga.algebra.GeometricAlgebra.euclidean(3);
    %     R  = exp(ga.bladeTerm([1 2], -pi/8));      % turns e1 towards e2 by pi/4
    %     X  = ga.vectors(randn(3, 1000));           % one object, 1000 columns
    %     Y  = R * X * ~R;                           % one vectorized product
    %
    %   See also nuga.algebra.Multivector, nuga.algebra.Rotor, nuga.algebra.ConformalSpace.

    properties (SetAccess = private)
        Dimension       % number of basis vectors, or Inf if it is open
        IsOrthogonal    % true if the metric is diagonal in the basis
    end

    properties (SetAccess = private, Hidden)
        FormOrEmpty = []            % the QuadraticForm, or [] for an open dimension
        NegativeMask = uint64(0)    % basis vectors with the square -1
        NullMask = uint64(0)        % basis vectors with the square 0
        ScaledIndices = zeros(1, 0) % basis vectors with another square, for a diagonal metric
        ScaledSquares = zeros(1, 0) % their squares
    end

    properties (Dependent)
        Form            % the nuga.algebra.QuadraticForm; an error for an open dimension
    end

    properties (Constant, Hidden)
        PAIRS_PER_BLOCK = 2 ^ 20    % pairs of terms that one vectorized step of a product handles
        MAX_DENSE_BITS = 14         % up to this many basis vectors products are summed in a full array
    end

    methods
        function obj = GeometricAlgebra(q, r)
            %GEOMETRICALGEBRA GeometricAlgebra(q, r): q negative, then r null, then positive basis vectors.
            if nargin < 1, q = 0; end
            if nargin < 2, r = 0; end
            if isa(q, 'nuga.algebra.QuadraticForm')
                obj = obj.setForm(q);
                return;
            end
            if q < 0 || r < 0 || q + r > nuga.algebra.Basis.MAX_DIMENSION
                error('nuga:ValueError', 'Signature counts must not be negative, and their sum not above 64.');
            end
            obj.Dimension = Inf;
            obj.IsOrthogonal = true;
            obj.NegativeMask = nuga.algebra.GeometricAlgebra.lowBits(q);
            obj.NullMask = bitshift(nuga.algebra.GeometricAlgebra.lowBits(r), q);
        end

        function form = get.Form(obj)
            if isempty(obj.FormOrEmpty)
                error('nuga:ValueError', 'This algebra has an open number of basis vectors and no metric matrix.');
            end
            form = obj.FormOrEmpty;
        end

        function M = metricMatrix(obj, n)
            %METRICMATRIX Metric matrix of the first n basis vectors (default: all).
            if nargin < 2, n = []; end
            n = obj.sizeOrDefault(n);
            if isempty(obj.FormOrEmpty)
                M = diag(obj.square(1:n));
            else
                M = obj.FormOrEmpty.Metric(1:n, 1:n);
            end
        end

        function s = square(obj, i)
            %SQUARE Squares of the basis vectors e_i for an array of indices.
            obj.checkIndices(i);
            if isempty(obj.FormOrEmpty)
                bit = reshape(bitshift(uint64(1), double(i(:)) - 1), size(i));
                s = 1 - 2 * (bitand(bit, obj.NegativeMask) ~= 0) - (bitand(bit, obj.NullMask) ~= 0);
            else
                d = diag(obj.FormOrEmpty.Metric);
                s = reshape(d(i), size(i));
            end
        end

        function tf = eq(a, b)
            %EQ True if both algebras have the same metric (and both a fixed or both an open dimension).
            tf = isa(a, 'nuga.algebra.GeometricAlgebra') && isa(b, 'nuga.algebra.GeometricAlgebra') ...
                && isequal(a.Dimension, b.Dimension);
            if tf && isempty(a.FormOrEmpty)
                tf = a.NegativeMask == b.NegativeMask && a.NullMask == b.NullMask;
            elseif tf
                tf = isequal(a.FormOrEmpty.Metric, b.FormOrEmpty.Metric);
            end
        end

        function tf = ne(a, b)
            %NE The negation of a == b.
            tf = ~eq(a, b);
        end

        % --------------------------------------------------------------- multivectors

        function x = multivector(obj, varargin)
            %MULTIVECTOR From blades and coefficients, or from all 2^n coefficients.
            %   multivector(blades, values): K bit masks (see nuga.algebra.Basis) and their
            %   K coefficients, or a K x N matrix for N multivectors. Repeated blades are added.
            %   multivector(C): a vector of 2^n coefficients, or a 2^n x N matrix; the coefficient
            %   of the bit mask m is at m + 1.
            x = nuga.algebra.Multivector(obj, varargin{:});
        end

        function x = zero(obj)
            %ZERO The multivector 0.
            x = nuga.algebra.Multivector(obj, zeros(0, 1, 'uint64'), zeros(0, 1));
        end

        function x = scalar(obj, value)
            %SCALAR Scalars as multivectors: one for each element of value.
            x = nuga.algebra.Multivector(obj, uint64(0), double(value(:).'));
        end

        function x = vector(obj, varargin)
            %VECTOR vector([1 2 3]) or vector(1, 2, 3): one vector from its coordinates.
            if isscalar(varargin)
                c = varargin{1};
            else
                c = [varargin{:}];
            end
            if ~isvector(c) && ~isempty(c)
                error('nuga:ValueError', 'One list of coordinates is required. Use vectors for the columns of a matrix.');
            end
            x = obj.vectors(double(c(:)));
        end

        function x = vectors(obj, M)
            %VECTORS One vector for each column of a matrix, in one Multivector object.
            n = size(M, 1);
            obj.checkIndices(n(n > 0));
            x = nuga.algebra.Multivector(obj, bitshift(uint64(1), (0:n - 1).'), double(M));
        end

        function x = basisVector(obj, i, value)
            %BASISVECTOR value * e_i (value 1 by default); a list of indices gives one multivector for each.
            if nargin < 3, value = 1.0; end
            i = double(i(:).');
            obj.checkIndices(i);
            blades = reshape(bitshift(uint64(1), i - 1), 1, []);
            x = nuga.algebra.Multivector.basisBlades(obj, blades).scaled(value);
        end

        function x = bladeTerm(obj, indices, value)
            %BLADETERM value * e_i1 ^ e_i2 ^ ... for indices in the order given; [] gives a scalar.
            if nargin < 3, value = 1.0; end
            obj.checkIndices(indices);
            [sgn, blade] = nuga.algebra.Basis.bladeOf(indices);
            x = nuga.algebra.Multivector(obj, blade, sgn * double(value(:).'));
        end

        function x = bivector(obj, C)
            %BIVECTOR From a skew matrix C: the sum of C(i, j) e_i ^ e_j over i < j.
            C = double(C);
            if ~ismatrix(C) || size(C, 1) ~= size(C, 2)
                error('nuga:ValueError', 'A bivector needs a square skew-symmetric matrix.');
            end
            if any(abs(C + C.') > 1e-12 * max([1.0; abs(C(:))]), 'all')
                error('nuga:ValueError', 'The matrix is not skew-symmetric.');
            end
            [i, j] = find(triu(true(size(C)), 1));
            obj.checkIndices(j);
            blades = bitor(bitshift(uint64(1), i - 1), bitshift(uint64(1), j - 1));
            S = 0.5 * (C - C.');
            x = nuga.algebra.Multivector(obj, blades, S(sub2ind(size(C), i, j)));
        end

        function x = pseudoscalar(obj, n)
            %PSEUDOSCALAR e1 ^ ... ^ en (default: all basis vectors of a fixed dimension).
            if nargin < 2, n = []; end
            blade = nuga.algebra.GeometricAlgebra.lowBits(obj.sizeOrDefault(n));
            x = nuga.algebra.Multivector(obj, blade, 1.0);
        end

        function x = pseudoscalarInverse(obj, n)
            %PSEUDOSCALARINVERSE The inverse of the pseudoscalar; an error for a degenerate metric.
            if nargin < 2, n = []; end
            x = versorInverse(obj.pseudoscalar(n));
        end

        function x = outerProduct(obj, factors)
            %OUTERPRODUCT The outer product of the columns of a Multivector, or of a cell array of multivectors.
            x = obj.productOf('op', factors);
        end

        function x = geometricProduct(obj, factors)
            %GEOMETRICPRODUCT The geometric product of the columns of a Multivector, or of a cell array.
            x = obj.productOf('gp', factors);
        end

        % --------------------------------------------------------------------- random

        function x = randomVector(obj, rng, n, count)
            %RANDOMVECTOR randomVector(rng, n, count): vectors with coordinates uniform on [-1, 1].
            %   rng is a RandStream, or [] for the global one.
            if nargin < 3, n = []; end
            if nargin < 4, count = 1; end
            n = obj.sizeOrDefault(n);
            x = obj.vectors(2.0 * rand(nuga.GrassmannSpace.resolveRng(rng), n, count) - 1.0);
        end

        function x = randomKVector(obj, rng, grade, n)
            %RANDOMKVECTOR All coefficients of one grade, uniform on [-1, 1]. Not a blade in general.
            if nargin < 4, n = []; end
            blades = nuga.algebra.Basis.bladesOfGrade(obj.sizeOrDefault(n), grade);
            x = obj.multivector(blades, 2.0 * rand(nuga.GrassmannSpace.resolveRng(rng), numel(blades), 1) - 1.0);
        end

        function x = randomBlade(obj, rng, grade, n)
            %RANDOMBLADE The outer product of random vectors.
            if nargin < 4, n = []; end
            x = obj.outerProduct(obj.randomVector(rng, n, grade));
        end

        function x = randomMultivector(obj, rng, n)
            %RANDOMMULTIVECTOR All coefficients of all grades uniform on [-1, 1].
            if nargin < 3, n = []; end
            x = obj.multivector(2.0 * rand(nuga.GrassmannSpace.resolveRng(rng), 2 ^ obj.sizeOrDefault(n), 1) - 1.0);
        end

        function s = toString(obj)
            %TOSTRING Short description.
            if isempty(obj.FormOrEmpty)
                s = sprintf('GeometricAlgebra(q = %d, r = %d, open dimension)', ...
                    nuga.algebra.Basis.gradeOf(obj.NegativeMask), nuga.algebra.Basis.gradeOf(obj.NullMask));
            else
                s = sprintf('GeometricAlgebra(p = %d, q = %d, r = %d)', obj.FormOrEmpty.Signature);
            end
        end

        function disp(obj)
            %DISP Print the description.
            fprintf('  %s\n', obj.toString());
        end
    end

    methods (Static)
        function ga = fromForm(form)
            %FROMFORM The algebra of a nuga.algebra.QuadraticForm, in the same coordinates.
            ga = nuga.algebra.GeometricAlgebra(form);
        end

        function ga = fromMetric(M)
            %FROMMETRIC Any symmetric metric matrix.
            ga = nuga.algebra.GeometricAlgebra(nuga.algebra.QuadraticForm(M));
        end

        function ga = fromDiagonal(d)
            %FROMDIAGONAL Metric diag(d) with any real entries.
            ga = nuga.algebra.GeometricAlgebra(nuga.algebra.QuadraticForm.fromDiagonal(d));
        end

        function ga = fromSignature(p, q, r)
            %FROMSIGNATURE p basis vectors with the square +1, then q with -1, then r with 0.
            if nargin < 2, q = 0; end
            if nargin < 3, r = 0; end
            ga = nuga.algebra.GeometricAlgebra(nuga.algebra.QuadraticForm.fromSignature(p, q, r));
        end

        function ga = fromSpace(space)
            %FROMSPACE The algebra of a quadratic space such as nuga.QuadraticSpace, in the same coordinates.
            %   An algebra is returned as it is, and a QuadraticForm is accepted too.
            if isa(space, 'nuga.algebra.GeometricAlgebra')
                ga = space;
            elseif isa(space, 'nuga.algebra.QuadraticForm')
                ga = nuga.algebra.GeometricAlgebra(space);
            elseif isa(space, 'nuga.QuadraticSpaceBase')
                ga = nuga.algebra.GeometricAlgebra.fromMetric(space.MetricMatrix);
            elseif isa(space, 'nuga.GrassmannSpace')
                ga = nuga.algebra.GeometricAlgebra.fromSignature(space.Dimensions);
            else
                error('nuga:TypeError', 'Cannot make a geometric algebra from an object of class %s.', class(space));
            end
        end

        function ga = euclidean(n)
            %EUCLIDEAN All basis vectors square to +1. Without n the dimension is open.
            if nargin < 1
                ga = nuga.algebra.GeometricAlgebra();
            else
                ga = nuga.algebra.GeometricAlgebra.fromSignature(n);
            end
        end

        function ga = projective()
            %PROJECTIVE e1 squares to 0 and all others to +1; open dimension.
            ga = nuga.algebra.GeometricAlgebra(0, 1);
        end

        function ga = conformal()
            %CONFORMAL e1 squares to -1 and all others to +1; open dimension. See nuga.algebra.ConformalSpace.
            ga = nuga.algebra.GeometricAlgebra(1, 0);
        end
    end

    % ----------------------------------------------------------------- product kernels

    methods (Hidden)
        function [blades, values] = productTerms(obj, kind, ba, va, bb, vb, euclidean, parity)
            %PRODUCTTERMS Terms of a product of two multivectors given by blades (K x 1) and values (K x N).
            %   kind is a name of Basis.PRODUCTS. euclidean = true ignores the metric. parity = 0 (or 1)
            %   keeps only the pairs of basis blades that commute (or anti-commute), which gives the
            %   anti-commutator (or commutator) without cancellation; [] keeps all pairs.
            N = max(size(va, 2), size(vb, 2));
            if isempty(ba) || isempty(bb)
                blades = zeros(0, 1, 'uint64');
                values = zeros(0, N);
            elseif euclidean || strcmp(kind, 'op') || obj.IsOrthogonal
                [blades, values] = obj.orthogonalProduct(kind, ba, va, bb, vb, euclidean || strcmp(kind, 'op'), parity);
            else
                [blades, values] = obj.generalProduct(kind, ba, va, bb, vb);
            end
        end

        function [blades, values] = orthogonalProduct(obj, kind, ba, va, bb, vb, euclidean, parity)
            %ORTHOGONALPRODUCT Product for a diagonal metric.
            %   All pairs of terms are handled at once, in blocks of rows. For one pair,
            %   e_A e_B = sign * (product of the squares of the common vectors) * e_(A xor B).
            %   The sums over equal result blades are sparse matrix products, which also run over
            %   the N columns of the coefficients.
            count = @nuga.algebra.Basis.bitCount;
            na = numel(ba);
            nb = numel(bb);
            bits = nuga.algebra.GeometricAlgebra.bitLength(max(max(ba), max(bb)));
            isDense = bits <= obj.MAX_DENSE_BITS;
            N = max(size(va, 2), size(vb, 2));
            oddSwaps = nuga.algebra.Basis.swapParityMask(ba);
            if isDense
                total = zeros(2 ^ bits, N);
            end
            rowsPerBlock = max(1, floor(obj.PAIRS_PER_BLOCK / nb));
            bladeParts = {};
            valueParts = {};
            for first = 1:rowsPerBlock:na
                rows = (first:min(na, first + rowsPerBlock - 1)).';
                A = ba(rows, ones(1, nb));
                B = reshape(bb, 1, nb);
                B = B(ones(1, numel(rows)), :);
                common = bitand(A, B);
                keep = nuga.algebra.GeometricAlgebra.termsOfProduct(kind, A, B, common);
                if ~euclidean && obj.NullMask
                    keep = keep & bitand(common, obj.NullMask) == 0;
                end
                pairs = find(keep);
                i = mod(pairs - 1, numel(rows)) + first;        % rows of ba and bb of each pair
                j = floor((pairs - 1) / numel(rows)) + 1;
                i = i(:); j = j(:);
                a = ba(i);
                b = bb(j);
                common = common(pairs);
                common = common(:);
                swaps = count(bitand(oddSwaps(i), b));
                if ~isempty(parity)
                    odd = mod(count(a) .* count(b) - count(common), 2);
                    ok = odd == parity;
                    [i, j, a, b, common, swaps] = deal(i(ok), j(ok), a(ok), b(ok), common(ok), swaps(ok));
                end
                if ~euclidean && obj.NegativeMask
                    swaps = swaps + count(bitand(common, obj.NegativeMask));
                end
                c = 1 - 2 * mod(swaps, 2);
                if ~euclidean
                    for s = 1:numel(obj.ScaledIndices)
                        hit = bitget(common, obj.ScaledIndices(s)) == 1;
                        c(hit) = c(hit) * obj.ScaledSquares(s);
                    end
                end
                if isempty(i)
                    continue;
                end
                if isDense
                    target = double(bitxor(a, b)) + 1;
                    m = 2 ^ bits;
                else
                    [ids, ~, target] = unique(bitxor(a, b));
                    m = numel(ids);
                end
                if size(va, 2) == 1
                    block = sparse(target(:), j, c .* va(i), m, nb) * vb;
                elseif size(vb, 2) == 1
                    block = sparse(target(:), i, c .* vb(j), m, na) * va;
                else
                    block = sparse(target(:), (1:numel(i)).', c, m, numel(i)) * (va(i, :) .* vb(j, :));
                end
                if isDense
                    total = total + block;
                else
                    bladeParts{end + 1} = ids(:); %#ok<AGROW>
                    valueParts{end + 1} = full(block); %#ok<AGROW>
                end
            end
            if isDense
                rows = find(any(total ~= 0, 2));
                blades = uint64(rows(:) - 1);
                values = full(total(rows, :));
            elseif isempty(bladeParts)
                blades = zeros(0, 1, 'uint64');
                values = zeros(0, N);
            else
                [blades, values] = nuga.algebra.GeometricAlgebra.collect(vertcat(bladeParts{:}), vertcat(valueParts{:}));
            end
        end

        function [blades, values] = generalProduct(obj, kind, ba, va, bb, vb)
            %GENERALPRODUCT Product for a metric that is not diagonal.
            %   The products other than 'gp' are the parts of one grade of the geometric products of
            %   the grade parts.
            N = max(size(va, 2), size(vb, 2));
            blades = zeros(0, 1, 'uint64');
            values = zeros(0, N);
            if strcmp(kind, 'gp')
                [blades, values] = obj.generalGp(ba, va, bb, vb);
                return;
            end
            ga = nuga.algebra.Basis.gradeOf(ba);
            gb = nuga.algebra.Basis.gradeOf(bb);
            for r = unique(ga(:)).'
                for s = unique(gb(:)).'
                    switch kind
                        case 'lcp', g = s - r;
                        case 'rcp', g = r - s;
                        case 'sp',  g = 0;  if r ~= s, continue; end
                        case 'hip', g = abs(r - s); if r == 0 || s == 0, continue; end
                        otherwise,  g = abs(r - s);
                    end
                    if g < 0, continue; end
                    [b, v] = obj.generalGp(ba(ga == r), va(ga == r, :), bb(gb == s), vb(gb == s, :));
                    ok = nuga.algebra.Basis.gradeOf(b) == g;
                    [blades, values] = nuga.algebra.GeometricAlgebra.collect([blades; b(ok)], [values; v(ok, :)]);
                end
            end
        end

        function [blades, values] = generalGp(obj, ba, va, bb, vb)
            %GENERALGP Geometric product for any metric.
            %   The recursion runs over the basis vectors of the factor that uses fewer of them;
            %   X Y = ~(~Y ~X) exchanges the factors.
            count = @(b) nuga.algebra.Basis.gradeOf(nuga.algebra.GeometricAlgebra.unionOf(b));
            rev = @(b, v) v .* nuga.algebra.GeometricAlgebra.expand(nuga.algebra.Basis.reverseSign(nuga.algebra.Basis.gradeOf(b)), v);
            if count(ba) <= count(bb)
                [blades, values] = obj.gpRecursion(ba, va, bb, vb);
            else
                [blades, values] = obj.gpRecursion(bb, rev(bb, vb), ba, rev(ba, va));
                values = rev(blades, values);
            end
        end

        function [blades, values] = gpRecursion(obj, ba, va, bb, vb)
            %GPRECURSION X Y with X = X0 + e_i ^ X1 and (e_i ^ X1) Y = e_i (X1 Y) - (e_i . X1) Y.
            N = max(size(va, 2), size(vb, 2));
            used = nuga.algebra.GeometricAlgebra.unionOf(ba);
            if isempty(ba) || isempty(bb)
                blades = zeros(0, 1, 'uint64');
                values = zeros(0, N);
                return;
            elseif used == 0
                blades = bb;
                values = va .* vb;
                return;
            end
            i = find(bitget(used, 1:64), 1);
            bit = bitshift(uint64(1), i - 1);
            has = bitget(ba, i) == 1;
            b1 = bitxor(ba(has), bit);              % e_i is the lowest vector, so it is in front
            v1 = va(has, :);
            n = obj.Dimension;
            vecBlades = bitshift(uint64(1), (0:n - 1).');
            row = obj.FormOrEmpty.Metric(:, i);     % e_i . e_j for all j
            contract = @(b, v) obj.orthogonalProduct('lcp', vecBlades(row ~= 0), row(row ~= 0), b, v, true, []);
            % (X0 - e_i . X1) Y
            bc = zeros(0, 1, 'uint64');
            vc = zeros(0, size(va, 2));
            if any(row ~= 0) && any(b1 ~= 0)
                [bc, vc] = contract(b1, v1);
            end
            [blades, values] = nuga.algebra.GeometricAlgebra.collect([ba(~has); bc], [va(~has, :); -vc]);
            [blades, values] = obj.gpRecursion(blades, values, bb, vb);
            % + e_i ^ (X1 Y) + e_i . (X1 Y)
            [b, v] = obj.gpRecursion(b1, v1, bb, vb);
            if isempty(b), return; end
            [bw, vw] = obj.orthogonalProduct('op', bit, 1.0, b, v, true, []);
            bc = zeros(0, 1, 'uint64');
            vc = zeros(0, N);
            if any(row ~= 0)
                [bc, vc] = contract(b, v);
            end
            [blades, values] = nuga.algebra.GeometricAlgebra.collect([blades; bw; bc], [values; vw; vc]);
        end

        function n = sizeOrDefault(obj, n)
            %SIZEORDEFAULT n, or the dimension of the algebra for an empty n.
            if isempty(n)
                n = obj.Dimension;
                if isinf(n)
                    error('nuga:ValueError', 'Give the number of basis vectors, because this algebra has no fixed dimension.');
                end
            elseif n < 0 || n > min(obj.Dimension, nuga.algebra.Basis.MAX_DIMENSION)
                error('nuga:ValueError', 'The number of basis vectors %d is not between 0 and %d.', n, ...
                    min(obj.Dimension, nuga.algebra.Basis.MAX_DIMENSION));
            end
        end

        function checkIndices(obj, i)
            %CHECKINDICES Error for a basis vector index outside 1 ... Dimension.
            limit = min(obj.Dimension, nuga.algebra.Basis.MAX_DIMENSION);
            if any(i(:) < 1 | i(:) > limit)
                error('nuga:IndexError', 'Basis indices must be from 1 to %d.', limit);
            end
        end
    end

    methods (Access = private)
        function obj = setForm(obj, form)
            %SETFORM Fill the properties from a QuadraticForm.
            if form.Dimension > nuga.algebra.Basis.MAX_DIMENSION
                error('nuga:ValueError', 'A geometric algebra can have up to 64 basis vectors.');
            end
            obj.FormOrEmpty = form;
            obj.Dimension = form.Dimension;
            obj.IsOrthogonal = form.IsDiagonal;
            if form.IsDiagonal
                d = diag(form.Metric).';
                obj.NegativeMask = nuga.algebra.GeometricAlgebra.maskOf(find(d == -1));
                obj.NullMask = nuga.algebra.GeometricAlgebra.maskOf(find(d == 0));
                obj.ScaledIndices = find(d ~= -1 & d ~= 0 & d ~= 1);
                obj.ScaledSquares = d(obj.ScaledIndices);
            end
        end

        function x = productOf(obj, kind, factors)
            %PRODUCTOF Product of the columns of a Multivector or of the elements of a cell array; 1 for none.
            x = obj.scalar(1.0);
            if iscell(factors)
                for k = 1:numel(factors)
                    x = product(x, kind, factors{k});
                end
            else
                for k = 1:factors.Count
                    x = product(x, kind, factors.column(k));
                end
            end
        end
    end

    methods (Static, Hidden)
        function keep = termsOfProduct(kind, A, B, common)
            %TERMSOFPRODUCT True for the pairs of basis blades that contribute to a product; see Basis.
            switch kind
                case 'gp',  keep = true(size(A));
                case 'op',  keep = common == 0;
                case 'lcp', keep = common == A;
                case 'rcp', keep = common == B;
                case 'sp',  keep = A == B;
                case 'fdp', keep = common == A | common == B;
                case 'hip', keep = (common == A | common == B) & A ~= 0 & B ~= 0;
                otherwise,  error('nuga:ValueError', 'Unknown product ''%s''.', kind);
            end
        end

        function [blades, values] = collect(blades, values)
            %COLLECT Add the coefficients of equal blades, sort by blade and drop exact zeros.
            blades = blades(:);
            if ~issorted(blades) || any(diff(blades) == 0)
                [blades, ~, k] = unique(blades);
                blades = blades(:);
                values = full(sparse(k(:), (1:numel(k)).', 1.0, numel(blades), numel(k)) * values);
            end
            isZero = ~any(values ~= 0, 2);
            if any(isZero)
                blades = blades(~isZero);
                values = values(~isZero, :);
            end
        end

        function m = lowBits(n)
            %LOWBITS The bit mask of e1 ... en.
            m = uint64(0);
            if n > 0
                m = bitshift(intmax('uint64'), n - 64);
            end
        end

        function m = maskOf(indices)
            %MASKOF The bit mask of a set of basis vectors.
            m = uint64(0);
            for i = indices
                m = bitset(m, i);
            end
        end

        function u = unionOf(blades)
            %UNIONOF Bit mask of all basis vectors that are used.
            u = uint64(0);
            for i = 1:nuga.algebra.GeometricAlgebra.bitLength(max(blades))
                if any(bitget(blades, i))
                    u = bitset(u, i);
                end
            end
        end

        function n = bitLength(blade)
            %BITLENGTH Index of the highest basis vector of a blade, 0 for a scalar.
            n = 0;
            if ~isempty(blade) && blade > 0
                n = find(bitget(blade, 1:64), 1, 'last');
            end
        end

        function s = expand(s, v)
            %EXPAND A column repeated to the number of columns of v.
            s = s(:, ones(1, size(v, 2)));
        end

        function v = times(row, v)
            %TIMES The rows of v (K x N or K x 1) times a 1 x N row or a scalar.
            v = row .* v;
        end
    end
end
