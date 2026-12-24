classdef DDMatrix
    %DDMATRIX A dense matrix of double-double (vpa) scalars, Float128Matrix (port of dd.DDMatrix).
    %   A value class around a sym matrix A of vpa numbers (the Python attribute a, an object
    %   array of mpf). Vectors are n x 1 matrices. Needs the Symbolic Math Toolbox, as every
    %   oracle class (see nuga.validations.DD); the nuga library never does.
    %
    %   m = nuga.validations.DDMatrix(rows, cols)   zero matrix
    %   m = nuga.validations.DDMatrix(symMatrix)     wraps a sym matrix (use fromReal for doubles)
    %
    %   Value semantics. Python mutates DDMatrix objects in place (out.a[i, j] = v,
    %   set_column); here the property A is public and assignments act on the variable:
    %   out.A(i, j) = v, or out = out.setItem(i, j, v), out = out.setColumn(j, v).
    %   Indices are 1-based.
    %
    %   Operators: + - (unary and binary), * (matrix product, or scaling by a scalar on either
    %   side), / by a scalar, .' and ' (both the plain transpose, as Python's .T).
    %
    %   Assumed definitions (from dd.py; the GAFL sources are not available):
    %   * relativeDistance(a, t) = |a - t|_F / |t|_F, or |a|_F when t = 0;
    %   * orthonormalize is rank revealing: Gram-Schmidt with one re-orthogonalisation pass that
    %     drops a column whose remaining norm is at most 1e-20 of its own norm;
    %   * spanDistance(a, b) = |Q_a - Q_b*(Q_b'*Q_a)|_2 = sine of the largest principal angle,
    %     +Inf when the spans have different dimensions;
    %   * containmentResidual(s, q) = |q - Q_s*(Q_s'*q)|_F / |q|_F;
    %   * principalLog is the real part of the principal logm.
    %
    %   Differences from Python, all at the 1e-33 rounding level of the oracle: whole-matrix
    %   operations replace Python's entry loops (the Frobenius norm is the engine's, its square
    %   is the squared norm; orthonormalize uses classical Gram-Schmidt with two passes per
    %   column instead of modified Gram-Schmidt), because each symbolic call costs 0.2-1 ms.
    %   solve and inverse raise nuga:ZeroDivisionError ('matrix is numerically singular',
    %   mpmath's error) when the symbolic engine reports a singular system or returns
    %   non-finite entries. expm/logm of vpa matrices are the Symbolic Math Toolbox functions
    %   (checked to agree with an 80-digit Taylor reference to 1e-40 on rotor generators,
    %   Jordan blocks and nilpotent generators).
    %
    %   Speed. The hot operations call the symbolic engine directly (feval(symengine, ...),
    %   2-3x faster than the sym operators) and the matrix size is cached (size() of a sym is a
    %   call into the engine). Assigning A from outside drops the cached size (set.A).

    properties
        A   % sym matrix of vpa numbers (Python: a)
    end

    properties (Dependent)
        Rows        % number of rows
        Columns     % number of columns
        Shape       % [rows, columns]
        T           % transpose (Python .T)
        Norm        % |A|_F as a double (Float128Matrix.Norm)
    end

    properties (Hidden)
        NRows = []              % cached size ([]: unknown)
        NCols = []
        FiniteKnown = false     % true when built from finite doubles (isFinite needs no engine call)
    end

    methods
        function obj = DDMatrix(rowsOrArray, cols)
            %DDMATRIX DDMatrix(rows, cols) zero matrix, or DDMatrix(symMatrix) wrapping a 2-D sym array.
            if nargin == 0
                return;   % used by wrap
            end
            if nargin >= 2 && ~isempty(cols)
                r = double(rowsOrArray);
                c = double(cols);
                obj.A = sym(zeros(r, c));
                obj.NRows = r;
                obj.NCols = c;
                obj.FiniteKnown = true;
                return;
            end
            arr = rowsOrArray;
            if ~isa(arr, 'sym')
                error('nuga:TypeError', 'DDMatrix expects an object array; use DDMatrix.from_real');
            end
            if ~ismatrix(arr)
                error('nuga:ValueError', 'DDMatrix expects a 2-D array');
            end
            obj.A = arr;
        end

        function obj = set.A(obj, value)
            obj.A = value;
            obj.NRows = []; %#ok<MCSUP>
            obj.NCols = []; %#ok<MCSUP>
            obj.FiniteKnown = false; %#ok<MCSUP>
        end

        % ---------------------------------------------------------------- shape and access

        function r = get.Rows(obj)
            r = obj.NRows;
            if isempty(r)
                r = size(obj.A, 1);
            end
        end

        function c = get.Columns(obj)
            c = obj.NCols;
            if isempty(c)
                c = size(obj.A, 2);
            end
        end

        function s = get.Shape(obj)
            s = [obj.Rows, obj.Columns];
        end

        function t = get.T(obj)
            t = obj.transpose();
        end

        function x = get.Norm(obj)
            x = nuga.validations.DD.toDouble(obj.frobeniusNorm());
        end

        function m = copy(obj)
            %COPY A copy (DDMatrix is a value class: the object itself).
            m = obj;
        end

        function x = getItem(obj, i, j)
            %GETITEM Entry (i, j) (Python m[i, j], 1-based).
            x = obj.A(i, j);
        end

        function obj = setItem(obj, i, j, value)
            %SETITEM The matrix with entry (i, j) set to value (doubles are converted exactly).
            if ~isa(value, 'sym')
                value = nuga.validations.DD.dd(value);
            end
            r = obj.Rows;
            c = obj.Columns;
            obj.A(i, j) = value;
            if i <= r && j <= c
                obj.NRows = r;
                obj.NCols = c;
            end
        end

        function c = column(obj, j)
            %COLUMN Column j as an n x 1 DDMatrix.
            c = nuga.validations.DDMatrix.wrap(obj.A(:, j), obj.Rows, 1);
        end

        function obj = setColumn(obj, j, v)
            %SETCOLUMN The matrix with column j replaced by the n x 1 DDMatrix v.
            r = obj.Rows;
            c = obj.Columns;
            obj.A(:, j) = v.A(:, 1);
            obj.NRows = r;
            obj.NCols = max(c, j);
        end

        function m = subColumns(obj, start, count)
            %SUBCOLUMNS Columns start .. start + count - 1.
            m = nuga.validations.DDMatrix.wrap(obj.A(:, start:start + count - 1), obj.Rows, count);
        end

        function m = subMatrix(obj, r0, nr, c0, nc)
            %SUBMATRIX Rows r0 .. r0 + nr - 1, columns c0 .. c0 + nc - 1.
            m = nuga.validations.DDMatrix.wrap(obj.A(r0:r0 + nr - 1, c0:c0 + nc - 1), nr, nc);
        end

        function m = append(obj, other)
            %APPEND Columns of this matrix followed by the columns of other.
            m = nuga.validations.DDMatrix.wrap([obj.A, other.A], obj.Rows, obj.Columns + other.Columns);
        end

        function e = entries(obj)
            %ENTRIES The entries in column-major order (sym column).
            e = obj.A(:);
        end

        % ---------------------------------------------------------------- arithmetic

        function t = transpose(obj)
            %TRANSPOSE Plain transpose (no conjugation).
            r = obj.Rows;
            c = obj.Columns;
            if r * c <= 1
                t = nuga.validations.DDMatrix.wrap(obj.A, c, r);
            else
                t = nuga.validations.DDMatrix.wrap(feval(symengine, 'transpose', obj.A), c, r);
            end
        end

        function t = ctranspose(obj)
            %CTRANSPOSE Same as transpose (Python has no conjugate transpose on DDMatrix).
            t = obj.transpose();
        end

        function r = plus(a, b)
            %PLUS Entrywise sum of two DDMatrix.
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            if isequal(a.Shape, b.Shape) && a.Rows * a.Columns > 0
                r = nuga.validations.DDMatrix.wrap(feval(symengine, '_plus', a.A, b.A), a.Rows, a.Columns);
            else
                r = nuga.validations.DDMatrix(a.A + b.A);
            end
        end

        function r = minus(a, b)
            %MINUS Entrywise difference of two DDMatrix.
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            if isequal(a.Shape, b.Shape) && a.Rows * a.Columns > 0
                r = nuga.validations.DDMatrix.wrap(feval(symengine, '_subtract', a.A, b.A), a.Rows, a.Columns);
            else
                r = nuga.validations.DDMatrix(a.A - b.A);
            end
        end

        function r = uminus(a)
            %UMINUS Negated matrix.
            if a.Rows * a.Columns > 0
                r = nuga.validations.DDMatrix.wrap(feval(symengine, '_negate', a.A), a.Rows, a.Columns);
            else
                r = a;
            end
        end

        function r = mtimes(a, b)
            %MTIMES Matrix product of two DDMatrix, or the scaling of a DDMatrix by a scalar (either side).
            if isa(a, 'nuga.validations.DDMatrix') && isa(b, 'nuga.validations.DDMatrix')
                r = a.matmul(b);
            elseif isa(a, 'nuga.validations.DDMatrix')
                r = a.scale(b);
            else
                r = b.scale(a);
            end
        end

        function r = mrdivide(a, s)
            %MRDIVIDE Division of every entry by the scalar s.
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            if ~isa(s, 'sym')
                s = nuga.validations.DD.dd(s);
            end
            r = nuga.validations.DDMatrix.wrap(a.A / s, a.Rows, a.Columns);
        end

        function r = matmul(obj, other)
            %MATMUL Matrix product; nuga:ValueError on a shape mismatch.
            if obj.Columns ~= other.Rows
                error('nuga:ValueError', 'shape mismatch (%d, %d) * (%d, %d)', obj.Rows, obj.Columns, ...
                    other.Rows, other.Columns);
            end
            if obj.Columns == 0 || obj.Rows == 0 || other.Columns == 0
                r = nuga.validations.DDMatrix(obj.Rows, other.Columns);
                return;
            end
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            r = nuga.validations.DDMatrix.wrap(feval(symengine, '_mult', obj.A, other.A), obj.Rows, other.Columns);
        end

        function r = scale(obj, s)
            %SCALE Every entry times the scalar s (a DD value or a double, converted exactly).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            if ~isa(s, 'sym')
                s = nuga.validations.DD.dd(s);
            end
            if obj.Rows * obj.Columns == 0
                r = obj;
                return;
            end
            r = nuga.validations.DDMatrix.wrap(feval(symengine, '_mult', obj.A, s), obj.Rows, obj.Columns);
        end

        function r = map(obj, f)
            %MAP The matrix of f(x) over the entries, visited in row-major order (Python ravel order).
            %   f may draw random numbers: the visiting order is Python's. Each entry costs a
            %   symbolic call; prefer whole-matrix operations in hot paths.
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            n = obj.Rows;
            m = obj.Columns;
            out = sym(zeros(n, m));
            for i = 1:n
                for j = 1:m
                    out(i, j) = f(obj.A(i, j));
                end
            end
            r = nuga.validations.DDMatrix.wrap(out, n, m);
        end

        % ---------------------------------------------------------------- norms

        function s = frobeniusNormSquared(obj)
            %FROBENIUSNORMSQUARED Sum of |x|^2 over the entries (a DD scalar).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            s = obj.frobeniusNorm() ^ 2;
        end

        function s = frobeniusNorm(obj)
            %FROBENIUSNORM |A|_F (a DD scalar).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            s = nuga.validations.DDMatrix.froOf(obj.A, obj.Rows, obj.Columns);
        end

        function x = maxAbs(obj)
            %MAXABS max |x| over the entries as a double (0 for an empty matrix).
            if obj.Rows * obj.Columns == 0
                x = 0.0;
                return;
            end
            x = max(abs(reshape(double(obj.A), [], 1)));
        end

        function tf = isFinite(obj)
            %ISFINITE True when every entry is finite.
            if obj.FiniteKnown || obj.Rows * obj.Columns == 0
                tf = true;
                return;
            end
            tf = all(isfinite(obj.A(:)));
        end

        % ---------------------------------------------------------------- conversion

        function m = toReal(obj)
            %TOREAL The matrix rounded to doubles.
            if obj.Rows * obj.Columns == 0
                m = zeros(obj.Rows, obj.Columns);
                return;
            end
            m = double(obj.A);
        end

        function v = toRealVector(obj)
            %TOREALVECTOR The entries rounded to doubles, row-major, as a column (Python reshape(-1)).
            m = obj.toReal();
            v = reshape(m.', [], 1);
        end

        function v = toColumnMajorArray(obj)
            %TOCOLUMNMAJORARRAY The entries rounded to doubles in column-major order (column).
            m = obj.toReal();
            v = m(:);
        end

        function s = toString(obj)
            %TOSTRING 'DDMatrix(RxC: [[...] ...])' with 6 significant digits per entry.
            %   Python prints np.array2string(precision=6); this is a simplified rendering.
            m = obj.toReal();
            rowsText = cell(1, size(m, 1));
            for i = 1:size(m, 1)
                items = arrayfun(@(x) sprintf('%.6g', x), m(i, :), 'UniformOutput', false);
                rowsText{i} = ['[', strjoin(items, ' '), ']'];
            end
            s = sprintf('DDMatrix(%dx%d: [%s])', obj.Rows, obj.Columns, strjoin(rowsText, ' '));
        end

        function disp(obj)
            %DISP Print toString.
            if isscalar(obj)
                fprintf('  %s\n', obj.toString());
            else
                builtin('disp', obj);
            end
        end

        % ---------------------------------------------------------------- linear algebra

        function d = determinant(obj)
            %DETERMINANT det(A) as a DD scalar (1 for 0 x 0); nuga:ValueError for a non-square matrix.
            if obj.Rows ~= obj.Columns
                error('nuga:ValueError', 'determinant of a non-square matrix');
            end
            if obj.Rows == 0
                d = nuga.validations.DD.ONE;
                return;
            end
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            if obj.Rows == 1
                d = obj.A(1, 1);    % a scalar: a 1 x 1 product of feval(symengine, '_mult') is a MuPAD matrix
                return;
            end
            % mpmath's det returns 0 when its pivoted LU_decomp declares the matrix numerically
            % singular (pivot or row sum <= ||A||_1 * 2^-105); decided on the rounded matrix.
            if nuga.validations.KVector.numericallySingular(obj.toReal())
                d = nuga.validations.DD.ZERO;
                return;
            end
            d = feval(symengine, 'det', obj.A);
        end

        function r = inverse(obj)
            %INVERSE A^-1; nuga:ZeroDivisionError when A is numerically singular.
            if obj.Rows == 0
                r = nuga.validations.DDMatrix(0, 0);
                return;
            end
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            x = nuga.validations.DDMatrix.checkedCall(@() inv(obj.A));
            r = nuga.validations.DDMatrix.wrap(real(x), obj.Rows, obj.Columns);
        end

        function x = solve(obj, b)
            %SOLVE X with A*X = B (A square); nuga:ZeroDivisionError when A is numerically singular.
            if obj.Rows == 0
                x = nuga.validations.DDMatrix(0, b.Columns);
                return;
            end
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            if b.Columns == 0
                x = nuga.validations.DDMatrix(obj.Columns, 0);
                return;
            end
            x = nuga.validations.DDMatrix.wrap(nuga.validations.DDMatrix.checkedCall(@() obj.A \ b.A), ...
                obj.Columns, b.Columns);
        end

        function q = orthonormalize(obj, relativeTolerance)
            %ORTHONORMALIZE Rank-revealing Gram-Schmidt with re-orthogonalisation; dependent columns are dropped.
            %   A column is kept when its remaining norm exceeds relativeTolerance (default 1e-20)
            %   times its own norm.
            if nargin < 2
                relativeTolerance = 1e-20;
            end
            n = obj.Rows;
            m = obj.Columns;
            if m == 0 || n == 0
                q = nuga.validations.DDMatrix(n, 0);
                return;
            end
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            e = symengine;
            qm = [];
            k = 0;
            for j = 1:m
                if m == 1
                    v = obj.A;
                else
                    v = obj.A(:, j);
                end
                scale = nuga.validations.DD.toDouble(nuga.validations.DDMatrix.froOf(v, n, 1));
                if k > 0
                    for pass = 1:2
                        v = feval(e, '_subtract', v, feval(e, '_mult', qm, feval(e, '_mult', feval(e, 'transpose', qm), v)));
                    end
                end
                nrm = nuga.validations.DDMatrix.froOf(v, n, 1);
                if ~(nuga.validations.DD.toDouble(nrm) > relativeTolerance * scale) || scale == 0.0
                    continue;
                end
                if k == 0
                    qm = v / nrm;
                else
                    qm = [qm, v / nrm]; %#ok<AGROW>
                end
                k = k + 1;
            end
            if k == 0
                q = nuga.validations.DDMatrix(n, 0);
            else
                q = nuga.validations.DDMatrix.wrap(qm, n, k);
            end
        end

        function tf = sizeZero(obj)
            %SIZEZERO True for a matrix without entries.
            tf = obj.Rows * obj.Columns == 0;
        end
    end

    methods (Static)
        % ---------------------------------------------------------------- construction

        function m = fromReal(x)
            %FROMREAL The DDMatrix with exactly the values of the double matrix x (a vector keeps its shape).
            x = double(x);
            [r, c] = size(x);
            if r * c == 0
                m = nuga.validations.DDMatrix(r, c);
                return;
            end
            m = nuga.validations.DDMatrix.wrap(nuga.validations.DDMatrix.exactSym(x), r, c);
            m.FiniteKnown = all(isfinite(x(:)));
        end

        function m = fromVector(v)
            %FROMVECTOR The n x 1 DDMatrix of the double vector v (row or column).
            v = double(v);
            m = nuga.validations.DDMatrix.fromReal(v(:));
        end

        function m = fromValues(values)
            %FROMVALUES A DDMatrix from rows of values: a numeric or sym matrix, or a cell array of rows.
            if iscell(values)
                rows = numel(values);
                if rows == 0
                    m = nuga.validations.DDMatrix(0, 0);
                    return;
                end
                cols = numel(values{1});
                out = sym(zeros(rows, cols));
                for i = 1:rows
                    for j = 1:cols
                        item = values{i};
                        if iscell(item)
                            out(i, j) = nuga.validations.DD.dd(item{j});
                        else
                            out(i, j) = nuga.validations.DD.dd(item(j));
                        end
                    end
                end
                m = nuga.validations.DDMatrix.wrap(out, rows, cols);
            elseif isa(values, 'sym')
                m = nuga.validations.DDMatrix(nuga.validations.DD.dd(values));
            else
                m = nuga.validations.DDMatrix.fromReal(values);
            end
        end

        function m = fromColumns(columns, rows)
            %FROMCOLUMNS The n x 1 DDMatrix columns (a cell array) side by side; rows x 0 when empty.
            if nargin < 2
                rows = [];
            end
            if isempty(columns)
                if isempty(rows)
                    rows = 0;
                end
                m = nuga.validations.DDMatrix(rows, 0);
                return;
            end
            parts = cellfun(@(c) c.A, columns, 'UniformOutput', false);
            m = nuga.validations.DDMatrix.wrap(horzcat(parts{:}), columns{1}.Rows, ...
                sum(cellfun(@(c) c.Columns, columns)));
        end

        function m = identity(n)
            %IDENTITY The n x n identity.
            m = nuga.validations.DDMatrix.wrap(sym(eye(n)), n, n);
            m.FiniteKnown = true;
        end

        function m = zeros(rows, cols)
            %ZEROS The rows x cols zero matrix.
            m = nuga.validations.DDMatrix(rows, cols);
        end

        % ---------------------------------------------------------------- matrix functions

        function r = exp(a)
            %EXP Matrix exponential (real part, as Python's _from_mp(real=True)).
            if a.Rows == 0
                r = nuga.validations.DDMatrix(0, 0);
                return;
            end
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            if a.Rows == 1
                r = nuga.validations.DDMatrix.wrap(real(exp(a.A)), 1, 1);
                return;
            end
            r = nuga.validations.DDMatrix.wrap(real(feval(symengine, 'expm', a.A)), a.Rows, a.Columns);
        end

        function r = principalLog(a, extraDigits)
            %PRINCIPALLOG Real part of the principal matrix logarithm (computed with extraDigits more digits).
            if a.Rows == 0
                r = nuga.validations.DDMatrix(0, 0);
                return;
            end
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            if nargin > 1 && extraDigits > 0
                old = digits(nuga.validations.DD.DIGITS + extraDigits);
                restore = onCleanup(@() digits(old)); %#ok<NASGU>
            end
            r = nuga.validations.DDMatrix.wrap(real(logm(a.A)), a.Rows, a.Columns);
        end

        % ---------------------------------------------------------------- distances

        function d = relativeDistance(a, t)
            %RELATIVEDISTANCE |a - t|_F / |t|_F (|a - t|_F when t = 0), +Inf for different shapes.
            if ~isequal(a.Shape, t.Shape)
                d = Inf;
                return;
            end
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            difference = a - t;
            d = difference.Norm;
            s = t.Norm;
            if s > 0.0
                d = d / s;
            end
        end

        function d = spanDistance(a, b)
            %SPANDISTANCE Sine of the largest principal angle between the spans (+Inf for different dimensions).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            qa = a.orthonormalize();
            qb = b.orthonormalize();
            if qa.Columns ~= qb.Columns
                d = Inf;
                return;
            end
            if qa.Columns == 0
                d = 0.0;
                return;
            end
            r = qa - qb * (qb.transpose() * qa);
            d = nuga.validations.DDMatrix.spectralNorm(r);
        end

        function d = containmentResidual(s, q)
            %CONTAINMENTRESIDUAL |q - Q_s*(Q_s'*q)|_F / |q|_F (0 for q = 0).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            qs = s.orthonormalize();
            nq = q.Norm;
            if nq == 0.0
                d = 0.0;
                return;
            end
            if qs.Columns
                r = q - qs * (qs.transpose() * q);
            else
                r = q;
            end
            d = r.Norm / nq;
        end
    end

    methods (Static, Hidden)
        function m = wrap(a, rows, cols)
            %WRAP A DDMatrix of the sym matrix a whose size rows x cols is known (no size() call).
            m = nuga.validations.DDMatrix();
            m.A = a;
            m.NRows = rows;
            m.NCols = cols;
        end

        function s = froOf(a, rows, cols)
            %FROOF Frobenius norm of the sym matrix a of known size (|a| for a scalar, 0 when empty).
            if rows * cols == 0
                s = nuga.validations.DD.ZERO;
            elseif rows * cols == 1
                s = abs(a(1));      % a(1): a scalar even when a is a 1 x 1 MuPAD matrix
            else
                s = feval(symengine, 'norm', a, 'Frobenius');
            end
        end

        function y = exactSym(x)
            %EXACTSYM vpa of the exact binary values of a double array (one engine call after sym(x, 'f')).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            y = feval(symengine, 'float', sym(x, 'f'));
        end

        function d = spectralNorm(r)
            %SPECTRALNORM Largest singular value through the eigenvalues of r'*r in doubles (_spectral_norm).
            if r.sizeZero()
                d = 0.0;
                return;
            end
            rr = r.transpose() * r;
            gm = rr.toReal();
            w = sort(eig((gm + gm.') / 2));
            d = sqrt(max(w(end), 0.0));
        end

        function m = fromSym(x, realOnly)
            %FROMSYM A DDMatrix of a sym result, keeping the real parts when realOnly (Python _from_mp).
            if nargin < 2
                realOnly = true;
            end
            if realOnly
                x = real(x);
            end
            m = nuga.validations.DDMatrix(x);
        end

        function x = checkedCall(f)
            %CHECKEDCALL Run a symbolic solve/inverse; nuga:ZeroDivisionError on a singular system.
            %   The symbolic engine warns (rank-deficient or inconsistent system) or returns
            %   non-finite entries where mpmath raises ZeroDivisionError.
            [oldMessage, oldId] = lastwarn;
            lastwarn('');
            state = warning('off', 'all');
            restore = onCleanup(@() warning(state));
            x = f();
            [~, id] = lastwarn;
            delete(restore);
            singular = ~isempty(id) && startsWith(id, 'symbolic:');
            if isempty(id)
                lastwarn(oldMessage, oldId);
            end
            if singular || ~all(isfinite(x(:)))
                error('nuga:ZeroDivisionError', 'matrix is numerically singular');
            end
        end
    end
end
