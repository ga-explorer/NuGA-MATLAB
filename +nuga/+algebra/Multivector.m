classdef Multivector
    %MULTIVECTOR Sparse multivectors of a nuga.algebra.GeometricAlgebra.
    %   One object holds N multivectors of the same algebra that share their basis blades:
    %     Blades   K x 1 uint64 bit masks in ascending order (see nuga.algebra.Basis)
    %     Values   K x N coefficients
    %   For N = 1 this is a single multivector. For N > 1 every operation runs over all columns
    %   at once, and an object with one column combines with each column of the other operand.
    %   So a rotor times 100 000 vectors is one call. Objects do not change; every method
    %   returns a new one.
    %
    %   Create multivectors with the factories of nuga.algebra.GeometricAlgebra.
    %
    %   Operators
    %     X * Y    geometric product (or product with a number, or a 1 x N row of numbers)
    %     X ^ Y    outer product; X ^ 3 with a whole number is a power
    %     X | Y    left contraction (weak precedence: use parentheses)
    %     ~X, X'   reverse
    %     X + Y, X - Y, -X, X / number, X == Y (exact)
    %
    %   Products   gp op lcp rcp sp fdp hip cp acp, and with orthonormal basis vectors, whatever
    %              the metric: egp elcp ercp esp efdp ehip ecp eacp. The scalar products sp and
    %              esp return numbers (1 x N).
    %   Parts      grade gradePart evenPart oddPart scalarPart vectorPart coefficient column part
    %   Inverses   versorInverse inverse inverseByMatrix hermitianInverse
    %   Duals      dual undual edual eundual
    %   Functions  exp expByTaylor sin cos sinh cosh power
    %   Norms      normSquared norm enormSquared enorm normalized enormalized
    %   Tests      isZero isNearZero isClose isKVector isEven isOdd isBlade isVersor
    %   Matrices   toArray toVector toSkewMatrix leftProductMatrix rightProductMatrix
    %
    %   Products never drop small terms: an exact zero is removed, a tiny number is kept. Use
    %   dropSmallTerms or isNearZero where rounding errors matter.
    %
    %   Example
    %     ga = nuga.algebra.GeometricAlgebra.fromSignature(3, 1);
    %     a = ga.vector(1, 2, 0, 1);
    %     b = ga.vector(0, 1, 1, 0);
    %     B = a ^ b;                       % a 2-blade
    %     norm(enorm(a*b - (a.sp(b) + B))) % 0: a b = a . b + a ^ b
    %
    %   See also nuga.algebra.GeometricAlgebra, nuga.algebra.Rotor, nuga.algebra.Convert.

    properties (SetAccess = private)
        Algebra         % the nuga.algebra.GeometricAlgebra
        Blades          % K x 1 uint64 bit masks, ascending
        Values          % K x N coefficients; no row is entirely zero
    end

    properties (Dependent)
        Count           % number N of multivectors
        NumTerms        % number K of stored blades
        SpanDimension   % largest basis vector index in use (0 for a scalar)
    end

    properties (Constant, Hidden)
        MAX_DENSE = 20      % toArray makes at most 2^20 rows
        MAX_MATRIX = 12     % largest number of basis vectors for product matrices
    end

    methods
        function obj = Multivector(algebra, blades, values)
            %MULTIVECTOR Multivector(algebra, blades, values) or Multivector(algebra, C); see GeometricAlgebra.multivector.
            if nargin == 0
                obj.Algebra = nuga.algebra.GeometricAlgebra();
                obj.Blades = zeros(0, 1, 'uint64');
                obj.Values = zeros(0, 1);
                return;
            end
            algebra = nuga.algebra.GeometricAlgebra.fromSpace(algebra);
            if nargin == 2
                values = double(blades);
                if isvector(values), values = values(:); end
                n = log2(size(values, 1));
                if isempty(values) || ~ismatrix(values) || n ~= fix(n)
                    error('nuga:ValueError', 'A list of 2^n coefficients, or a matrix with 2^n rows, is required.');
                end
                if isfinite(algebra.Dimension) && n ~= algebra.Dimension
                    error('nuga:ValueError', '%d coefficients are required.', 2 ^ algebra.Dimension);
                end
                blades = uint64((0:2 ^ n - 1).');
            else
                if ~isa(blades, 'uint64') && any(blades(:) < 0 | blades(:) > 2 ^ 53 | blades(:) ~= fix(blades(:)))
                    error('nuga:ValueError', 'Basis blades must be non-negative bit masks (uint64 above 2^53).');
                end
                blades = uint64(blades(:));
                values = double(values);
                if isvector(values) && numel(values) == numel(blades), values = values(:); end
                if size(values, 1) ~= numel(blades) || ~ismatrix(values)
                    error('nuga:ValueError', 'One row of coefficients is required for each blade.');
                end
            end
            obj.Algebra = algebra;
            [obj.Blades, obj.Values] = nuga.algebra.GeometricAlgebra.collect(blades, values);
            if obj.SpanDimension > algebra.Dimension
                error('nuga:IndexError', 'Basis index %d is out of range for the dimension %d.', ...
                    obj.SpanDimension, algebra.Dimension);
            end
        end

        function n = get.Count(obj), n = size(obj.Values, 2); end
        function k = get.NumTerms(obj), k = numel(obj.Blades); end

        function n = get.SpanDimension(obj)
            n = 0;
            if ~isempty(obj.Blades)
                n = nuga.algebra.GeometricAlgebra.bitLength(obj.Blades(end));
            end
        end

        % ---------------------------------------------------------------------- parts

        function c = coefficient(obj, indices)
            %COEFFICIENT Coefficients of e_i1 ^ e_i2 ^ ... (1 x N): coefficient([1 3]); coefficient([]) is the scalar part.
            [sgn, blade] = nuga.algebra.Basis.bladeOf(indices);
            c = zeros(1, obj.Count);
            row = find(obj.Blades == blade);
            if sgn ~= 0 && ~isempty(row)
                c = sgn * obj.Values(row, :);
            end
        end

        function s = scalarPart(obj)
            %SCALARPART Coefficients of grade 0 (1 x N).
            s = obj.coefficient([]);
        end

        function v = vectorPart(obj)
            %VECTORPART Coordinates of the grade-1 part, the same as toVector().
            v = obj.toVector();
        end

        function x = column(obj, k)
            %COLUMN The multivectors number k (an index, a list or a logical mask) as a new object.
            x = obj.make(obj.Blades, obj.Values(:, k));
        end

        function g = grades(obj, tol)
            %GRADES Ascending row of the grades with a coefficient above tol in magnitude (default 0).
            if nargin < 2, tol = 0.0; end
            g = unique(nuga.algebra.Basis.gradeOf(obj.Blades(any(abs(obj.Values) > tol, 2))));
            g = reshape(g, 1, []);
        end

        function x = grade(obj, k)
            %GRADE The part of grade k, or of all grades in the list k.
            x = obj.rows(ismember(nuga.algebra.Basis.gradeOf(obj.Blades), k));
        end

        function x = gradePart(obj, k)
            %GRADEPART The same as grade(k).
            x = obj.grade(k);
        end

        function x = part(obj, predicate)
            %PART Terms for which predicate(indices, coefficients) is true; coefficients is 1 x N.
            keep = false(obj.NumTerms, 1);
            for i = 1:obj.NumTerms
                keep(i) = predicate(nuga.algebra.Basis.indicesOf(obj.Blades(i)), obj.Values(i, :));
            end
            x = obj.rows(keep);
        end

        function x = evenPart(obj)
            %EVENPART The terms of even grade.
            x = obj.rows(mod(nuga.algebra.Basis.gradeOf(obj.Blades), 2) == 0);
        end

        function x = oddPart(obj)
            %ODDPART The terms of odd grade.
            x = obj.rows(mod(nuga.algebra.Basis.gradeOf(obj.Blades), 2) == 1);
        end

        function x = dropSmallTerms(obj, tolerance)
            %DROPSMALLTERMS Set coefficients of magnitude <= tolerance (absolute, default 1e-12) to zero.
            if nargin < 2, tolerance = 1e-12; end
            v = obj.Values;
            v(abs(v) <= tolerance) = 0.0;
            x = obj.make(obj.Blades, v);
        end

        function x = mapCoefficients(obj, f)
            %MAPCOEFFICIENTS The coefficient matrix replaced by f(Values), a function that works on arrays.
            x = obj.make(obj.Blades, double(f(obj.Values)));
        end

        function x = inAlgebra(obj, space)
            %INALGEBRA The same coefficients on the outer-product basis of another algebra or space.
            x = nuga.algebra.Multivector(space, obj.Blades, obj.Values);
        end

        % ---------------------------------------------------------------- involutions

        function x = reverse(obj)
            %REVERSE Grade k is multiplied by (-1)^(k(k-1)/2). The operators ~X and X' do the same.
            x = obj.signed(@nuga.algebra.Basis.reverseSign);
        end

        function x = gradeInvolution(obj)
            %GRADEINVOLUTION Grade k is multiplied by (-1)^k.
            x = obj.signed(@nuga.algebra.Basis.gradeInvolutionSign);
        end

        function x = cliffordConjugate(obj)
            %CLIFFORDCONJUGATE Grade k is multiplied by (-1)^(k(k+1)/2).
            x = obj.signed(@nuga.algebra.Basis.cliffordConjugateSign);
        end

        % ---------------------------------------------------------------------- norms

        function s = normSquared(obj)
            %NORMSQUARED Scalar part of X ~X in the metric (1 x N). It can be negative, or zero for X ~= 0.
            s = obj.sp(obj.reverse());
        end

        function s = norm(obj)
            %NORM sqrt(|normSquared|).
            s = sqrt(abs(obj.normSquared()));
        end

        function s = enormSquared(obj)
            %ENORMSQUARED Sum of the squared coefficients (1 x N). It does not depend on the metric.
            s = sum(obj.Values .^ 2, 1);
        end

        function s = enorm(obj)
            %ENORM Euclidean norm of the coefficients (1 x N), without overflow.
            scale = max(abs(obj.Values), [], 1);
            if isempty(scale) || isempty(obj.Values), scale = zeros(1, obj.Count); end
            unit = scale;
            unit(unit == 0 | ~isfinite(unit)) = 1.0;
            s = unit .* sqrt(sum((obj.Values ./ unit) .^ 2, 1));
        end

        function x = normalized(obj)
            %NORMALIZED X / norm; an error for a null or zero multivector.
            s = obj.norm();
            if ~all(s > 0.0)
                error('nuga:ValueError', 'A null multivector has no normalized form.');
            end
            x = obj / s;
        end

        function x = enormalized(obj)
            %ENORMALIZED X / enorm.
            s = obj.enorm();
            if ~all(s > 0.0)
                error('nuga:ValueError', 'The zero multivector has no normalized form.');
            end
            x = obj / s;
        end

        % ------------------------------------------------------------------- products

        function z = gp(x, y)
            %GP Geometric product X Y.
            z = product(x, 'gp', y);
        end

        function z = op(x, y)
            %OP Outer product X ^ Y.
            z = product(x, 'op', y);
        end

        function z = lcp(x, y)
            %LCP Left contraction: the parts of grade s - r of X_r Y_s.
            z = product(x, 'lcp', y);
        end

        function z = rcp(x, y)
            %RCP Right contraction: the parts of grade r - s of X_r Y_s.
            z = product(x, 'rcp', y);
        end

        function s = sp(x, y)
            %SP Scalar product, the scalar part of X Y (1 x N numbers).
            s = scalarPart(product(x, 'sp', y));
        end

        function z = fdp(x, y)
            %FDP Fat-dot product: the parts of grade |r - s| of X_r Y_s.
            z = product(x, 'fdp', y);
        end

        function z = hip(x, y)
            %HIP Hestenes inner product: the fat-dot product without the scalar parts of X and Y.
            z = product(x, 'hip', y);
        end

        function z = cp(x, y)
            %CP Commutator product (X Y - Y X) / 2.
            z = halfCommutator(x, y, false, 1);
        end

        function z = acp(x, y)
            %ACP Anti-commutator product (X Y + Y X) / 2.
            z = halfCommutator(x, y, false, 0);
        end

        function z = egp(x, y)
            %EGP Geometric product for orthonormal basis vectors, whatever the metric.
            z = product(x, 'gp', y, true);
        end

        function z = elcp(x, y)
            %ELCP Left contraction for orthonormal basis vectors.
            z = product(x, 'lcp', y, true);
        end

        function z = ercp(x, y)
            %ERCP Right contraction for orthonormal basis vectors.
            z = product(x, 'rcp', y, true);
        end

        function s = esp(x, y)
            %ESP Scalar product for orthonormal basis vectors (1 x N numbers).
            s = scalarPart(product(x, 'sp', y, true));
        end

        function z = efdp(x, y)
            %EFDP Fat-dot product for orthonormal basis vectors.
            z = product(x, 'fdp', y, true);
        end

        function z = ehip(x, y)
            %EHIP Hestenes inner product for orthonormal basis vectors.
            z = product(x, 'hip', y, true);
        end

        function z = ecp(x, y)
            %ECP Commutator product for orthonormal basis vectors.
            z = halfCommutator(x, y, true, 1);
        end

        function z = eacp(x, y)
            %EACP Anti-commutator product for orthonormal basis vectors.
            z = halfCommutator(x, y, true, 0);
        end

        % --------------------------------------------------- inverses, powers, duals

        function y = versorInverse(obj)
            %VERSORINVERSE ~X / (X ~X) for a versor or blade. Only the scalar part of X ~X is looked at.
            s = obj.normSquared();
            if ~all(s ~= 0.0 & isfinite(1.0 ./ s))
                error('nuga:ValueError', 'A null multivector has no inverse.');
            end
            y = obj.reverse() / s;
        end

        function y = hermitianInverse(obj)
            %HERMITIANINVERSE ~X / |X|^2 with the Euclidean norm of the coefficients.
            %   For a versor or blade of a Euclidean metric this is the inverse. In other metrics it
            %   is a pseudo-inverse that exists for every X ~= 0.
            s = obj.enormSquared();
            if ~all(s ~= 0.0)
                error('nuga:ValueError', 'The zero multivector has no inverse.');
            end
            y = obj.reverse() / s;
        end

        function y = inverse(obj)
            %INVERSE Y with X Y = Y X = 1; an error if a multivector is not invertible.
            %   Uses ~X / (X ~X) where X ~X is a scalar, and inverseByMatrix for the other columns.
            p = obj.gp(obj.reverse());
            s = p.scalarPart();
            size2 = max(obj.enormSquared(), p.enorm());
            rest = enorm(p - s);
            isScalar = rest <= 1e-12 * abs(s);
            isNull = ~(abs(s) > 1e-12 * size2);
            if any(isNull & (isScalar | rest <= 1e-12 * size2))
                error('nuga:ValueError', 'The multivector is not invertible: it is null.');
            end
            if all(isScalar)
                y = obj.reverse() / s;
                return;
            end
            parts = cell(1, obj.Count);
            for k = 1:obj.Count
                if isScalar(k)
                    parts{k} = obj.column(k).reverse() / s(k);
                else
                    parts{k} = obj.column(k).inverseByMatrix();
                end
            end
            y = nuga.algebra.Multivector.stack(parts);
        end

        function y = inverseByMatrix(obj)
            %INVERSEBYMATRIX Inverse of one invertible multivector, from the linear system X Y = 1.
            %   Only the basis vectors in use enter the system, up to 12 of them.
            obj.requireOne();
            if obj.NumTerms == 0
                error('nuga:ValueError', 'The zero multivector has no inverse.');
            end
            blades = nuga.algebra.Multivector.subBlades(nuga.algebra.GeometricAlgebra.unionOf(obj.Blades));
            if numel(blades) > 2 ^ obj.MAX_MATRIX
                error('nuga:ValueError', 'The multivector uses more than %d basis vectors.', obj.MAX_MATRIX);
            end
            columns = obj.gp(nuga.algebra.Multivector.basisBlades(obj.Algebra, blades));
            [found, row] = ismember(columns.Blades, blades);
            if ~all(found)
                error('nuga:ValueError', 'The metric couples the basis vectors in use to others.');
            end
            m = numel(blades);
            A = zeros(m);
            A(row, :) = columns.Values;
            s = svd(A);
            if ~(s(end) > 8.0 * m * eps * s(1))
                error('nuga:ValueError', 'The multivector is not invertible.');
            end
            one = double((1:m).' == 1);
            v = A \ one;
            v = v + A \ (one - A * v);          % one step of iterative refinement
            v(abs(v) <= eps * norm(v)) = 0.0;
            y = obj.make(blades, v);
        end

        function y = power(obj, n)
            %POWER Whole power for the geometric product; a negative power uses inverse().
            if ~isscalar(n) || n ~= fix(n)
                error('nuga:TypeError', 'The exponent must be a whole number.');
            end
            base = obj;
            if n < 0, base = obj.inverse(); end
            n = abs(n);
            y = obj.make(uint64(0), ones(1, obj.Count));
            while n > 0
                if mod(n, 2) == 1, y = y.gp(base); end
                n = floor(n / 2);
                if n > 0, base = base.gp(base); end
            end
        end

        function y = dual(obj, n)
            %DUAL X . I^-1 with the pseudoscalar I of the first n basis vectors. Not defined for a degenerate metric.
            if nargin < 2, n = []; end
            y = obj.lcp(obj.Algebra.pseudoscalarInverse(n));
        end

        function y = undual(obj, n)
            %UNDUAL X . I, the inverse of dual.
            if nargin < 2, n = []; end
            y = obj.lcp(obj.Algebra.pseudoscalar(n));
        end

        function y = edual(obj, n)
            %EDUAL The dual for orthonormal basis vectors, defined for every metric of the algebra.
            if nargin < 2, n = []; end
            y = obj.elcp(obj.Algebra.pseudoscalar(n).reverse());
        end

        function y = eundual(obj, n)
            %EUNDUAL The inverse of edual.
            if nargin < 2, n = []; end
            y = obj.elcp(obj.Algebra.pseudoscalar(n));
        end

        % ------------------------------------------------------------------ functions

        function y = exp(obj)
            %EXP Exponential for the geometric product.
            %   A scalar part becomes a factor. Columns with a scalar square, such as 2-blades, have a
            %   closed form. The others use the Taylor series with scaling and squaring.
            s = obj.scalarPart();
            x = obj - s;
            x2 = x.gp(x);
            q = x2.scalarPart();
            % Dropping the rest N of X^2 changes exp(X) by about N/2, so N is compared with the size
            % of exp(X), which is at least 1.
            closed = enorm(x2 - q) <= 8.0 * eps * max(1.0, x.enormSquared());
            a = sqrt(abs(q));
            c = ones(size(a));
            f = c;
            k = q < 0;
            c(k) = cos(a(k));   f(k) = sin(a(k)) ./ a(k);
            k = q > 0;
            c(k) = cosh(a(k));  f(k) = sinh(a(k)) ./ a(k);
            if all(closed)
                y = (x .* f + c) .* exp(s);
                return;
            end
            y = nuga.algebra.Multivector.stack({x.column(closed) .* f(closed) + c(closed), ...
                x.column(~closed).expByTaylor()});
            order = [find(closed), find(~closed)];
            back(order) = 1:obj.Count;
            y = y.column(back) .* exp(s);
        end

        function y = expByTaylor(obj, tolerance)
            %EXPBYTAYLOR exp(X / 2^s)^(2^s) with |X / 2^s| <= 1/2.
            if nargin < 2, tolerance = eps; end
            m = max([0.0, obj.enorm()]);
            if ~isfinite(m)
                error('nuga:ValueError', 'The exponential needs finite coefficients.');
            end
            s = 0;
            if m > 0.5, s = max(0, ceil(log2(2.0 * m))); end
            x = obj .* 2 ^ -s;
            y = x.powerSeries(0, 1, @(n) 1.0 / n, tolerance * 1e-3);
            for k = 1:s
                y = y.gp(y);
            end
        end

        function y = sin(obj)
            %SIN X - X^3/3! + ...
            y = obj.powerSeries(1, 2, @(n) -1.0 / (2 * n * (2 * n + 1)), eps);
        end

        function y = cos(obj)
            %COS 1 - X^2/2! + ...
            y = obj.powerSeries(0, 2, @(n) -1.0 / ((2 * n - 1) * 2 * n), eps);
        end

        function y = sinh(obj)
            %SINH X + X^3/3! + ...
            y = obj.powerSeries(1, 2, @(n) 1.0 / (2 * n * (2 * n + 1)), eps);
        end

        function y = cosh(obj)
            %COSH 1 + X^2/2! + ...
            y = obj.powerSeries(0, 2, @(n) 1.0 / ((2 * n - 1) * 2 * n), eps);
        end

        % --------------------------------------------------------------- conversions

        function C = toArray(obj, n)
            %TOARRAY All 2^n coefficients (2^n x N); the coefficient of the bit mask m is in row m + 1.
            if nargin < 2, n = []; end
            n = obj.denseSize(n);
            if n > obj.MAX_DENSE
                error('nuga:ValueError', 'An array of 2^%d coefficients is too large.', n);
            end
            C = zeros(2 ^ n, obj.Count);
            C(double(obj.Blades) + 1, :) = obj.Values;
        end

        function V = toVector(obj, n)
            %TOVECTOR Coordinates of the grade-1 part (n x N).
            if nargin < 2, n = []; end
            V = zeros(obj.denseSize(n), obj.Count);
            isVector = nuga.algebra.Basis.gradeOf(obj.Blades) == 1;
            V(round(log2(double(obj.Blades(isVector)))) + 1, :) = obj.Values(isVector, :);
        end

        function C = toSkewMatrix(obj, n)
            %TOSKEWMATRIX Skew matrix of the grade-2 part, the sum of C(i, j) e_i ^ e_j over i < j (n x n x N).
            if nargin < 2, n = []; end
            n = obj.denseSize(n);
            C = zeros(n, n, obj.Count);
            for k = find(nuga.algebra.Basis.gradeOf(obj.Blades) == 2).'
                ij = nuga.algebra.Basis.indicesOf(obj.Blades(k));
                C(ij(1), ij(2), :) = obj.Values(k, :);
                C(ij(2), ij(1), :) = -obj.Values(k, :);
            end
        end

        function M = leftProductMatrix(obj, name, n)
            %LEFTPRODUCTMATRIX Matrix of Y -> product(X, Y) on the arrays of toArray.
            %   name is a product method such as 'gp' (default), 'op', 'lcp' or 'egp'.
            if nargin < 2 || isempty(name), name = 'gp'; end
            if nargin < 3, n = []; end
            [n, basis] = obj.allBasisBlades(n);
            M = nuga.algebra.Multivector.productRows(feval(name, obj, basis), n);
        end

        function M = rightProductMatrix(obj, name, n)
            %RIGHTPRODUCTMATRIX Matrix of Y -> product(Y, X) on the arrays of toArray.
            if nargin < 2 || isempty(name), name = 'gp'; end
            if nargin < 3, n = []; end
            [n, basis] = obj.allBasisBlades(n);
            M = nuga.algebra.Multivector.productRows(feval(name, basis, obj), n);
        end

        % -------------------------------------------------------------------- tests

        function tf = isZero(obj)
            %ISZERO True if no term is stored. This test is exact.
            tf = obj.NumTerms == 0;
        end

        function tf = isNearZero(obj, tolerance)
            %ISNEARZERO True if all coefficients are at most tolerance in magnitude (absolute, default 1e-12).
            if nargin < 2, tolerance = 1e-12; end
            tf = all(abs(obj.Values(:)) <= tolerance);
        end

        function tf = isClose(obj, other, rtol, atol)
            %ISCLOSE True if every coefficient differs by at most atol + rtol * |coefficient of other|.
            %   The defaults are rtol = 1e-9 and atol = 1e-12.
            if nargin < 3 || isempty(rtol), rtol = 1e-9; end
            if nargin < 4 || isempty(atol), atol = 1e-12; end
            if isa(other, 'nuga.algebra.Multivector') && obj.Algebra ~= other.Algebra
                tf = false;
                return;
            end
            [~, a, b] = align(obj, other);
            tf = all(abs(a(:) - b(:)) <= atol + rtol * abs(b(:)));
        end

        function tf = isKVector(obj, k)
            %ISKVECTOR True if all terms have the same grade (or the grade k). Zero counts as every grade.
            g = obj.grades();
            tf = isempty(g) || (isscalar(g) && (nargin < 2 || g == k));
        end

        function tf = isEven(obj)
            %ISEVEN True if all grades are even.
            tf = all(mod(obj.grades(), 2) == 0);
        end

        function tf = isOdd(obj)
            %ISODD True if all grades are odd.
            tf = all(mod(obj.grades(), 2) == 1);
        end

        function tf = isBlade(obj, tolerance)
            %ISBLADE True if each column is an outer product of vectors, to a relative tolerance (default 1e-10).
            if nargin < 2, tolerance = 1e-10; end
            tf = true;
            for k = 1:obj.Count
                tf = tf && nuga.algebra.Convert.isBladeColumn(obj.column(k), tolerance);
            end
        end

        function tf = isVersor(obj, tolerance)
            %ISVERSOR True if X has one parity, X ~X is a non-zero scalar, and X v ~X is a vector for every vector v.
            if nargin < 2, tolerance = 1e-10; end
            tf = ~obj.isZero() && (obj.isEven() || obj.isOdd());
            for k = 1:obj.Count
                if ~tf, return; end
                x = obj.column(k);
                p = x.gp(x.reverse());
                s = p.scalarPart();
                size2 = x.enormSquared();
                tf = abs(s) > tolerance * size2 && enorm(p - s) <= tolerance * size2;
                if tf && x.SpanDimension > 0
                    y = x.gp(x.Algebra.basisVector(1:x.SpanDimension)).gp(x.reverse());
                    tf = all(enorm(y - y.grade(1)) <= tolerance * size2);
                end
            end
        end

        function tf = eq(x, y)
            %EQ True if both have exactly the same algebra and coefficients.
            if isnumeric(x)
                tf = eq(y, x);
            elseif isnumeric(y)
                y = y(:).';
                tf = numel(y) == x.Count && (isequal(x.Blades, uint64(0)) || x.isZero()) && isequal(x.scalarPart(), y);
            else
                tf = isa(x, 'nuga.algebra.Multivector') && isa(y, 'nuga.algebra.Multivector') ...
                    && x.Algebra == y.Algebra && isequal(x.Blades, y.Blades) && isequal(x.Values, y.Values);
            end
        end

        function tf = ne(x, y)
            %NE The negation of x == y.
            tf = ~eq(x, y);
        end

        % ---------------------------------------------------------------- operators

        function z = plus(x, y)
            %PLUS x + y; a number is added to the scalar part.
            [blades, a, b, like] = align(x, y);
            z = like.make(blades, a + b);
        end

        function z = minus(x, y)
            %MINUS x - y.
            [blades, a, b, like] = align(x, y);
            z = like.make(blades, a - b);
        end

        function z = uminus(x), z = x; z.Values = -x.Values; end
        function z = uplus(x), z = x; end

        function z = mtimes(x, y)
            %MTIMES Geometric product, or the product with a number or a 1 x N row of numbers.
            if isnumeric(x)
                z = y.scaled(x);
            elseif isnumeric(y)
                z = x.scaled(y);
            else
                z = product(x, 'gp', y);
            end
        end

        function z = times(x, y)
            %TIMES x .* numbers (a scalar or a 1 x N row), the same as x * numbers.
            z = mtimes(x, y);
        end

        function z = mrdivide(x, y)
            %MRDIVIDE x / number, or a 1 x N row of numbers.
            if ~isnumeric(y)
                error('nuga:TypeError', 'Division needs a number. Use X * inverse(Y) for multivectors.');
            end
            z = x.make(x.Blades, x.Values ./ reshape(double(y), 1, []));
        end

        function z = rdivide(x, y)
            %RDIVIDE The same as x / y.
            z = mrdivide(x, y);
        end

        function z = mpower(x, y)
            %MPOWER x ^ y: the outer product of two multivectors, or a whole power of x.
            if isa(x, 'nuga.algebra.Multivector') && isnumeric(y)
                z = x.power(y);
            else
                z = product(x, 'op', y);
            end
        end

        function z = or(x, y)
            %OR x | y is the left contraction.
            z = product(x, 'lcp', y);
        end

        function z = not(x)
            %NOT ~x is the reverse.
            z = x.reverse();
        end

        function z = ctranspose(x)
            %CTRANSPOSE x' is the reverse.
            z = x.reverse();
        end

        % --------------------------------------------------------------------- text

        function s = toString(obj)
            %TOSTRING Text such as "2 + 3 e13", one line for each multivector, sorted by grade.
            s = obj.asText('%g', 'e%s', ' ', false);
        end

        function s = toLatex(obj)
            %TOLATEX LaTeX text such as 2 + 3 \boldsymbol{e}_{1,3}, one line for each multivector.
            s = obj.asText('%.10g', '\\boldsymbol{e}_{%s}', ' ', true);
        end

        function disp(obj)
            %DISP Print the terms; only the size for more than 10 multivectors.
            if obj.Count > 10
                fprintf('  %d multivectors with %d basis blades\n', obj.Count, obj.NumTerms);
            else
                fprintf('  %s\n', strrep(obj.toString(), newline, [newline, '  ']));
            end
        end
    end

    methods (Static)
        function x = stack(list)
            %STACK One object with the columns of all multivectors of a cell array.
            list = list(:).';
            algebra = list{1}.Algebra;
            counts = cellfun(@(m) m.Count, list);
            blades = zeros(0, 1, 'uint64');
            for k = 1:numel(list)
                if list{k}.Algebra ~= algebra
                    error('nuga:ValueError', 'The multivectors belong to different algebras.');
                end
                blades = [blades; list{k}.Blades]; %#ok<AGROW>
            end
            blades = unique(blades);
            values = zeros(numel(blades), sum(counts));
            last = 0;
            for k = 1:numel(list)
                [~, row] = ismember(list{k}.Blades, blades);
                values(row, last + (1:counts(k))) = list{k}.Values;
                last = last + counts(k);
            end
            x = nuga.algebra.Multivector(algebra, blades(:), values);
        end

        function x = basisBlades(algebra, blades)
            %BASISBLADES One multivector for each bit mask, with the coefficient 1.
            n = numel(blades);
            x = nuga.algebra.Multivector(algebra, reshape(blades, [], 1), eye(n));
        end
    end

    methods (Hidden)
        function z = product(x, kind, y, euclidean)
            %PRODUCT One of the products of Basis.PRODUCTS; numbers count as scalars.
            if nargin < 4, euclidean = false; end
            [x, y] = operands(x, y);
            [blades, values] = x.Algebra.productTerms(kind, x.Blades, x.Values, y.Blades, y.Values, euclidean, []);
            z = x.wrap(blades, values);
        end

        function z = halfCommutator(x, y, euclidean, parity)
            %HALFCOMMUTATOR (X Y - Y X)/2 for parity = 1 and (X Y + Y X)/2 for parity = 0.
            [x, y] = operands(x, y);
            if euclidean || x.Algebra.IsOrthogonal
                % Pairs of basis blades either commute or anti-commute, so nothing cancels.
                [blades, values] = x.Algebra.productTerms('gp', x.Blades, x.Values, y.Blades, y.Values, euclidean, parity);
                z = x.wrap(blades, values);
            elseif parity == 1
                z = (x.gp(y) - y.gp(x)) * 0.5;
            else
                z = (x.gp(y) + y.gp(x)) * 0.5;
            end
        end

        function x = make(obj, blades, values)
            %MAKE A multivector of the same algebra; zero rows are dropped.
            [blades, values] = nuga.algebra.GeometricAlgebra.collect(blades, values);
            x = obj.wrap(blades, values);
        end

        function x = wrap(obj, blades, values)
            %WRAP A multivector of the same algebra from terms that are already sorted, without zero rows.
            x = obj;
            x.Blades = blades;
            x.Values = values;
        end

        function x = rows(obj, keep)
            %ROWS The terms with keep = true.
            x = obj.wrap(obj.Blades(keep), obj.Values(keep, :));
        end

        function x = scaled(obj, s)
            %SCALED The columns times a number or a 1 x N row of numbers.
            x = obj.make(obj.Blades, obj.Values .* reshape(double(s), 1, []));
        end

        function x = signed(obj, signOfGrade)
            %SIGNED Each grade times its sign.
            x = obj.wrap(obj.Blades, obj.Values .* reshape(signOfGrade(nuga.algebra.Basis.gradeOf(obj.Blades)), [], 1));
        end

        function y = powerSeries(obj, first, step, ratio, tolerance)
            %POWERSERIES Sum of c_n X^(first + step n) with c_n / c_(n-1) = ratio(n).
            %   It stops when a term is negligible against the sum, which also ends it for nilpotent
            %   X, whose powers become exactly zero.
            base = obj;
            if step == 2, base = obj.gp(obj); end
            p = obj;
            if first == 0, p = obj.make(uint64(0), ones(1, obj.Count)); end
            c = 1.0;
            y = p;
            for n = 1:300
                c = c * ratio(n);
                p = base.gp(p);
                term = p * c;
                y = y + term;
                if all(term.enorm() <= tolerance * max(1.0, y.enorm()))
                    return;
                end
            end
            error('nuga:ArithmeticError', 'The power series did not converge.');
        end

        function n = denseSize(obj, n)
            %DENSESIZE n, or the dimension of the algebra, or the vectors in use for an open dimension.
            if isempty(n)
                n = obj.Algebra.Dimension;
                if isinf(n), n = obj.SpanDimension; end
            end
            if n < obj.SpanDimension
                error('nuga:ValueError', 'The multivector uses the basis index %d, so n = %d is too small.', obj.SpanDimension, n);
            end
        end

        function requireOne(obj)
            %REQUIREONE Error unless the object holds one multivector.
            if obj.Count ~= 1
                error('nuga:ValueError', 'One multivector is required. Use column(k) to choose one.');
            end
        end

        function s = asText(obj, numberFormat, bladeFormat, gap, latex)
            %ASTEXT Shared code of toString and toLatex.
            [~, order] = sortrows([nuga.algebra.Basis.gradeOf(obj.Blades), (1:obj.NumTerms).']);
            lines = cell(1, obj.Count);
            for k = 1:obj.Count
                text = '';
                for i = order(:).'
                    v = obj.Values(i, k);
                    if v == 0, continue; end
                    indices = nuga.algebra.Basis.indicesOf(obj.Blades(i));
                    term = sprintf(numberFormat, abs(v));
                    if ~isempty(indices)
                        if latex
                            name = strjoin(arrayfun(@(j) sprintf('%d', j), indices, 'UniformOutput', false), ',');
                        else
                            name = nuga.algebra.Basis.bladeName(obj.Blades(i));
                            name = name(2:end);
                        end
                        term = [term, gap, sprintf(bladeFormat, name)]; %#ok<AGROW>
                    end
                    if isempty(text)
                        if v < 0, term = ['-', term]; end %#ok<AGROW>
                        text = term;
                    elseif v < 0
                        text = [text, ' - ', term]; %#ok<AGROW>
                    else
                        text = [text, ' + ', term]; %#ok<AGROW>
                    end
                end
                if isempty(text), text = '0'; end
                lines{k} = text;
            end
            s = strjoin(lines, newline);
        end
    end

    methods (Access = private)
        function [x, y] = operands(x, y)
            %OPERANDS Both operands as multivectors of one algebra with matching numbers of columns.
            if isnumeric(x), x = y.wrap(uint64(0), double(reshape(x, 1, []))); end
            if isnumeric(y), y = x.wrap(uint64(0), double(reshape(y, 1, []))); end
            if ~isa(x, 'nuga.algebra.Multivector') || ~isa(y, 'nuga.algebra.Multivector')
                error('nuga:TypeError', 'Cannot combine a %s with a %s.', class(x), class(y));
            end
            if x.Algebra ~= y.Algebra
                error('nuga:ValueError', 'The multivectors belong to different algebras.');
            end
            if x.Count ~= y.Count && x.Count ~= 1 && y.Count ~= 1
                error('nuga:ValueError', 'The numbers of multivectors %d and %d do not match.', x.Count, y.Count);
            end
        end

        function [blades, a, b, like] = align(x, y)
            %ALIGN Coefficient matrices of both operands on the union of their blades.
            [x, y] = operands(x, y);
            like = x;
            if isequal(x.Blades, y.Blades)
                blades = x.Blades;
                a = x.Values;
                b = y.Values;
                return;
            end
            blades = unique([x.Blades; y.Blades]);
            a = zeros(numel(blades), x.Count);
            b = zeros(numel(blades), y.Count);
            [~, row] = ismember(x.Blades, blades);
            a(row, :) = x.Values;
            [~, row] = ismember(y.Blades, blades);
            b(row, :) = y.Values;
        end

        function [n, x] = allBasisBlades(obj, n)
            %ALLBASISBLADES All 2^n basis blades in one object, for the product matrices.
            obj.requireOne();
            n = obj.denseSize(n);
            if n > obj.MAX_MATRIX
                error('nuga:ValueError', 'Product matrices are limited to %d basis vectors.', obj.MAX_MATRIX);
            end
            x = nuga.algebra.Multivector.basisBlades(obj.Algebra, uint64(0:2 ^ n - 1));
        end
    end

    methods (Static, Hidden)
        function M = productRows(r, n)
            %PRODUCTROWS The array of a product with all basis blades; a scalar product fills the first row.
            if isnumeric(r)
                M = [r; zeros(2 ^ n - 1, numel(r))];
            else
                M = r.toArray(n);
            end
        end

        function blades = subBlades(union)
            %SUBBLADES All blades made of the basis vectors in a bit mask, in ascending order.
            blades = uint64(0);
            for i = nuga.algebra.Basis.indicesOf(union)
                blades = [blades; bitset(blades, i)]; %#ok<AGROW>
            end
        end
    end
end
