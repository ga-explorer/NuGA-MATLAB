classdef CgaCommon
    %CGACOMMON Shared helpers of the ported Geometry (CGA / PGA) validation classes (port of validations/cga_common.py).
    %   The C# validations use Math.NET vectors and matrices, GAFL Random extensions and
    %   FluentAssertions. These static helpers give the ports the same vocabulary:
    %     - nuga.validations.CgaRandom (separate file): NextDouble, Next, GetFloat64,
    %       GetMathNetRealVector and friends;
    %     - vector helpers (l2, dot, fro, ...) and the GAFL vector extension maps (apply*);
    %     - check / checkApprox / checkEqual / checkBeOneOf raise nuga:AssertionError like
    %       FluentAssertions.
    %   The module re-exports PolarAngle and DualQuaternion: in MATLAB they are
    %   nuga.geometry.PolarAngle and nuga.geometry.DualQuaternion; quaternion is
    %   nuga.validations.CgaCommon.quaternion (= nuga.geometry.Vectors.quaternion).
    %
    %   Mappings (see PORTING_CONVENTIONS.md):
    %     - 1-D arrays are n x 1 columns; row or column inputs are accepted;
    %     - subVector takes a 1-based start (Python start + 1);
    %     - the callables of dense / vdense / mdense receive 1-based indices and are called in
    %       Python's order (row by row);
    %     - a scalar first argument of dense / vdense is a length (MATLAB cannot tell 5 from [5]);
    %     - sincos returns two outputs [s, c];
    %     - checkBeOneOf takes the options as trailing arguments and the message as a trailing
    %       'Message', msg pair (Python keyword-only argument).

    properties (Constant)
        DEFAULT_TOLERANCE = 1e-12   % Float64Utils.DefaultTolerance
    end

    % ============================================================== assertions
    methods (Static)
        function check(condition, message)
            %CHECK Raise nuga:AssertionError unless condition is true.
            if nargin < 2, message = ''; end
            if ~nuga.validations.CgaCommon.truth(condition)
                if isempty(message)
                    message = 'Expected condition to be true.';
                end
                error('nuga:AssertionError', '%s', message);
            end
        end

        function checkApprox(actual, expected, tolerance, message)
            %CHECKAPPROX Raise nuga:AssertionError unless |actual - expected| <= tolerance (NaN fails).
            if nargin < 4, message = ''; end
            a = nuga.validations.CgaCommon.toFloat(actual);
            e = nuga.validations.CgaCommon.toFloat(expected);
            if ~(abs(a - e) <= tolerance)
                r = @nuga.PlaneExponential.pyFloatRepr;
                error('nuga:AssertionError', '%s', sprintf('%s (expected %s +/- %s, got %s)', ...
                    message, r(e), r(double(tolerance)), r(a)));
            end
        end

        function checkEqual(actual, expected, message)
            %CHECKEQUAL Raise nuga:AssertionError unless actual equals expected (Python !=).
            if nargin < 3, message = ''; end
            if ~nuga.validations.CgaCommon.pyEqual(actual, expected)
                error('nuga:AssertionError', '%s', sprintf('%s (expected %s, got %s)', message, ...
                    nuga.validations.CgaCommon.pyRepr(expected), nuga.validations.CgaCommon.pyRepr(actual)));
            end
        end

        function checkBeOneOf(actual, varargin)
            %CHECKBEONEOF checkBeOneOf(actual, option1, option2, ..., 'Message', msg): actual must equal one option.
            message = '';
            options = varargin;
            if numel(options) >= 2 && (ischar(options{end - 1}) || isstring(options{end - 1})) ...
                    && strcmpi(options{end - 1}, 'Message')
                message = char(options{end});
                options = options(1:end - 2);
            end
            for i = 1:numel(options)
                if nuga.validations.CgaCommon.pyEqual(actual, options{i})
                    return;
                end
            end
            parts = cellfun(@nuga.validations.CgaCommon.pyRepr, options, 'UniformOutput', false);
            if numel(parts) == 1
                text = ['(' parts{1} ',)'];
            else
                text = ['(' strjoin(parts, ', ') ')'];
            end
            error('nuga:AssertionError', '%s', sprintf('%s (expected one of %s, got %s)', message, text, ...
                nuga.validations.CgaCommon.pyRepr(actual)));
        end
    end

    % ============================================================== numerics
    methods (Static)
        function x = l2(v)
            %L2 Euclidean norm of the flattened array.
            x = norm(reshape(double(v), [], 1));
        end

        function x = dot(a, b)
            %DOT Dot product of the flattened arrays (nuga:ValueError when the lengths differ).
            a = reshape(double(a), [], 1);
            b = reshape(double(b), [], 1);
            if numel(a) ~= numel(b)
                error('nuga:ValueError', 'shapes (%d,) and (%d,) not aligned: %d (dim 0) != %d (dim 0)', ...
                    numel(a), numel(b), numel(a), numel(b));
            end
            x = a.' * b;
        end

        function x = fro(m)
            %FRO Frobenius norm (2-norm for vectors), NumPy's default np.linalg.norm.
            x = norm(double(m), 'fro');
        end

        function d = det(m)
            %DET Determinant; 1 for an empty matrix.
            m = double(m);
            if isempty(m)
                d = 1.0;
            else
                d = det(m);
            end
        end

        function x = linf(v)
            %LINF Largest absolute entry (NaN propagates); 0 for an empty array.
            v = double(v);
            if isempty(v)
                x = 0.0;
            else
                x = max(abs(v(:)), [], 'includenan');
            end
        end

        function tf = isNearZero(x, tolerance)
            %ISNEARZERO GAFL IsNearZero: |x| <= tolerance (arrays: every entry).
            if nargin < 2 || isempty(tolerance)
                tolerance = nuga.validations.CgaCommon.DEFAULT_TOLERANCE;
            end
            if ~isscalar(x)
                tf = nuga.validations.CgaCommon.linf(x) <= tolerance;
            else
                tf = abs(nuga.validations.CgaCommon.toFloat(x)) <= tolerance;
            end
        end

        function tf = isNearEqual(a, b, tolerance)
            %ISNEAREQUAL GAFL IsNearEqual: scalars by |a - b|; arrays by the 2-norm of a - b.
            %   Equal scalars (including equal infinities) are near equal.
            if nargin < 3 || isempty(tolerance)
                tolerance = nuga.validations.CgaCommon.DEFAULT_TOLERANCE;
            end
            if isscalar(a) && isscalar(b)
                a = nuga.validations.CgaCommon.toFloat(a);
                b = nuga.validations.CgaCommon.toFloat(b);
                if a == b
                    tf = true;
                    return;
                end
                tf = abs(a - b) <= tolerance;
                return;
            end
            tf = nuga.validations.CgaCommon.l2(nuga.validations.CgaCommon.npSub(a, b)) <= tolerance;
        end

        function r = dense(varargin)
            %DENSE Vector.Build.Dense(n) / DenseOfArray(a) / Matrix.Build.Dense(r, c[, value | f]).
            %   dense(n): n x 1 zeros; dense(a): copy of a (vectors as columns);
            %   dense(r, f): [f(1); ...; f(r)]; dense(r, c): zeros; dense(r, c, f): f(i, j) row by row;
            %   dense(r, c, value): constant matrix.
            switch numel(varargin)
                case 1
                    a = varargin{1};
                    if isscalar(a) && isnumeric(a)
                        r = zeros(double(a), 1);
                    else
                        r = nuga.validations.CgaCommon.asArray(a);
                    end
                case 2
                    [rows, c] = varargin{:};
                    if isa(c, 'function_handle')
                        r = nuga.validations.CgaCommon.fillVector(double(rows), c);
                    else
                        r = zeros(double(rows), double(c));
                    end
                case 3
                    [rows, cols, f] = varargin{:};
                    if isa(f, 'function_handle')
                        r = nuga.validations.CgaCommon.fillMatrix(double(rows), double(cols), f);
                    else
                        r = repmat(double(f), double(rows), double(cols));
                    end
                otherwise
                    error('nuga:TypeError', 'dense() takes 1 to 3 positional arguments but %d were given', ...
                        numel(varargin));
            end
        end

        function r = vdense(n, value)
            %VDENSE Vector.Build.Dense(n[, value | f]): n x 1 constant (default 0), [f(1); ...; f(n)], or a copy of a vector n.
            if nargin < 2, value = 0.0; end
            if ~isscalar(n)
                r = reshape(double(n), [], 1);
                return;
            end
            if isa(value, 'function_handle')
                r = nuga.validations.CgaCommon.fillVector(double(n), value);
            else
                r = repmat(double(value), double(n), 1);
            end
        end

        function r = mdense(rows, cols, value)
            %MDENSE Matrix.Build.Dense(r, c[, value | f]): constant (default 0) or f(i, j) evaluated row by row.
            if nargin < 3, value = 0.0; end
            if isa(value, 'function_handle')
                r = reshape(nuga.validations.CgaCommon.fillMatrix(double(rows), double(cols), value), ...
                    double(rows), double(cols));
            else
                r = repmat(double(value), double(rows), double(cols));
            end
        end

        function m = columns(varargin)
            %COLUMNS Matrix.Build.DenseOfColumnVectors: columns(v1, v2, ...) or columns({v1, v2, ...}).
            %   As in Python, a single non-vector numeric argument is iterated by rows (its rows become
            %   the columns), a single [] is one empty column (0 x 1) and no vectors give 0 x 0.
            vectors = varargin;
            if numel(vectors) == 1
                v = vectors{1};
                if iscell(v)
                    vectors = v;
                elseif ~(isvector(v) || isempty(v))
                    vectors = num2cell(double(v), 2);
                end
            end
            if isempty(vectors)
                m = zeros(0, 0);
                return;
            end
            cols = cellfun(@(v) reshape(double(v), [], 1), vectors, 'UniformOutput', false);
            lengths = cellfun(@numel, cols);
            if any(lengths ~= lengths(1))
                error('nuga:ValueError', ['all the input array dimensions except for the concatenation axis ' ...
                    'must match exactly']);
            end
            m = [cols{:}];
            m = reshape(m, lengths(1), numel(cols));
        end

        function v = vecOf(varargin)
            %VECOF Column vector of the scalar arguments.
            v = zeros(numel(varargin), 1);
            for i = 1:numel(varargin)
                v(i) = nuga.validations.CgaCommon.toFloat(varargin{i});
            end
        end

        function r = subVector(v, start, count)
            %SUBVECTOR count entries of v from the 1-based index start (Python v[start:start + count], clipped at the end).
            v = reshape(double(v), [], 1);
            first = double(start);
            last = min(first + double(count) - 1, numel(v));
            r = v(first:last);
        end

        function r = trimEnd(v, k)
            %TRIMEND v without its last k entries (Python v[:len(v) - k], a negative stop counting from the end).
            v = reshape(double(v), [], 1);
            stop = numel(v) - double(k);
            if stop < 0
                stop = max(0, numel(v) + stop);
            end
            r = v(1:min(stop, numel(v)));
        end

        function q = quat(w, x, y, z)
            %QUAT LinFloat64Quaternion.Create(w, x, y, z) as the 4 x 1 column (w, x, y, z).
            q = [double(w); double(x); double(y); double(z)];
        end

        function q = quaternion(q)
            %QUATERNION (w, x, y, z) as a 4 x 1 column (re-export of nuga.geometry.Vectors.quaternion).
            q = nuga.geometry.Vectors.quaternion(q);
        end

        function y = normalized(x)
            %NORMALIZED .Normalize(): x.normalize() for objects that have it, else x / norm(x) (Frobenius for matrices).
            if isobject(x) && ismethod(x, 'normalize')
                y = x.normalize();
                return;
            end
            x = double(x);
            if isvector(x)
                x = x(:);
            end
            y = x / norm(x, 'fro');
        end

        function [s, c] = sincos(x)
            %SINCOS [sin(x), cos(x)].
            s = sin(x);
            c = cos(x);
        end

        function s = sign(x)
            %SIGN (x > 0) - (x < 0) as a double (0 for 0 and NaN).
            s = double(x > 0) - double(x < 0);
        end

        function y = clamp(x, lo, hi)
            %CLAMP lo if x < lo, hi if x > hi, else x.
            if x < lo
                y = lo;
            elseif x > hi
                y = hi;
            else
                y = x;
            end
        end

        function tf = isBlank(s)
            %ISBLANK True for [] (None) and for text that is empty after trimming white space.
            if isempty(s) && ~isstring(s)
                tf = true;
                return;
            end
            if isstring(s)
                s = char(strjoin(s, ''));
            elseif ~ischar(s)
                if isnumeric(s) || islogical(s)
                    s = nuga.validations.CgaCommon.pyRepr(s);
                else
                    s = char(string(s));
                end
            end
            tf = isempty(strtrim(s));
        end

        function a = rad(x)
            %RAD nuga.geometry.PolarAngle of x radians.
            a = nuga.geometry.PolarAngle(double(x));
        end
    end

    % ============================================================== GAFL vector maps
    methods (Static)
        function r = applyTranslation(p, t)
            %APPLYTRANSLATION p + t.
            r = nuga.validations.CgaCommon.npAdd(p, t);
        end

        function r = applyUniformScaling(p, s, c)
            %APPLYUNIFORMSCALING c + s (p - c).
            c = nuga.validations.CgaCommon.asArray(c);
            r = nuga.validations.CgaCommon.npAdd(c, s * nuga.validations.CgaCommon.npSub(p, c));
        end

        function r = applyLinearMap(p, m)
            %APPLYLINEARMAP m * p.
            r = double(m) * nuga.validations.CgaCommon.asArray(p);
        end

        function r = applyHyperPlaneReflection(p, distance, normal)
            %APPLYHYPERPLANEREFLECTION Reflection in {x : n.x = d}: x - 2 (n.x - d) / |n|^2 n.
            p = reshape(double(p), [], 1);
            n = reshape(double(normal), [], 1);
            r = nuga.validations.CgaCommon.npSub(p, 2.0 * (n.' * p - distance) / (n.' * n) * n);
        end

        function r = applyPointReflection(p, c)
            %APPLYPOINTREFLECTION 2 c - p.
            r = nuga.validations.CgaCommon.npSub(2.0 * nuga.validations.CgaCommon.asArray(c), p);
        end

        function r = applyConformalTransversion(p, t)
            %APPLYCONFORMALTRANSVERSION x -> (x + |x|^2 t) / (1 + 2 t.x + |t|^2 |x|^2), the special conformal transformation.
            p = reshape(double(p), [], 1);
            t = reshape(double(t), [], 1);
            xx = p.' * p;
            r = nuga.validations.CgaCommon.npAdd(p, xx * t) / (1.0 + 2.0 * (t.' * p) + (t.' * t) * xx);
        end
    end

    % ============================================================== private helpers
    methods (Static, Hidden)
        function a = asArray(a)
            %ASARRAY np.asarray(a, dtype=float): vectors as columns, matrices unchanged.
            a = double(a);
            if isvector(a)
                a = a(:);
            end
        end

        function r = npSub(a, b)
            %NPSUB NumPy a - b: vectors elementwise (a length-1 operand broadcasts), same-size arrays elementwise.
            r = nuga.validations.CgaCommon.npBinary(a, b, @minus);
        end

        function r = npAdd(a, b)
            %NPADD NumPy a + b with the broadcasting rules of npSub.
            r = nuga.validations.CgaCommon.npBinary(a, b, @plus);
        end

        function r = npBinary(a, b, op)
            %NPBINARY Elementwise op with NumPy's 1-D rules (nuga:ValueError where NumPy cannot broadcast).
            a = double(a);
            b = double(b);
            if isscalar(a) || isscalar(b)
                r = op(nuga.validations.CgaCommon.asArray(a), nuga.validations.CgaCommon.asArray(b));
                return;
            end
            if isvector(a) && isvector(b)
                if numel(a) ~= numel(b)
                    error('nuga:ValueError', 'operands could not be broadcast together with shapes (%d,) (%d,) ', ...
                        numel(a), numel(b));
                end
                r = op(a(:), b(:));
                return;
            end
            if ~isequal(size(a), size(b))
                error('nuga:ValueError', 'operands could not be broadcast together with shapes (%d,%d) (%d,%d) ', ...
                    size(a, 1), size(a, 2), size(b, 1), size(b, 2));
            end
            r = op(a, b);
        end

        function v = fillVector(n, f)
            %FILLVECTOR [f(1); ...; f(n)] (each value converted to double).
            v = zeros(n, 1);
            for i = 1:n
                v(i) = nuga.validations.CgaCommon.toFloat(f(i));
            end
        end

        function m = fillMatrix(rows, cols, f)
            %FILLMATRIX m(i, j) = f(i, j), evaluated row by row as the Python list comprehension.
            m = zeros(rows, cols);
            for i = 1:rows
                for j = 1:cols
                    m(i, j) = nuga.validations.CgaCommon.toFloat(f(i, j));
                end
            end
        end

        function x = toFloat(x)
            %TOFLOAT Python float(x): a numeric or logical scalar (nuga:TypeError otherwise).
            if (isnumeric(x) || islogical(x)) && isscalar(x)
                x = double(x);
            else
                error('nuga:TypeError', 'only length-1 arrays can be converted to Python scalars');
            end
        end

        function tf = truth(condition)
            %TRUTH Python bool(condition) for scalars (non-empty, non-zero); arrays must have one entry.
            if isempty(condition)
                tf = false;
            elseif isscalar(condition)
                tf = logical(condition);
            else
                error('nuga:ValueError', ['The truth value of an array with more than one element is ambiguous. ' ...
                    'Use a.any() or a.all()']);
            end
        end

        function tf = pyEqual(a, b)
            %PYEQUAL Python a == b for scalars, text and enumerations (isequal; NaN is never equal).
            if (ischar(a) || isstring(a)) && (ischar(b) || isstring(b))
                tf = strcmp(char(a), char(b));
            elseif (isobject(a) || isobject(b)) && ~(isenum(a) || isenum(b))
                try
                    tf = isscalar(a == b) && logical(a == b);   % handles: identity, value classes: their eq
                catch
                    tf = false;
                end
            else
                tf = isequal(a, b);
            end
        end

        function s = pyRepr(x)
            %PYREPR Python repr of a scalar, text, enumeration member or [] (None), for assertion messages.
            %   MATLAB numbers have no int / float distinction: integral values print as Python ints.
            if isempty(x) && isnumeric(x)
                s = 'None';
            elseif ischar(x) || isstring(x)
                s = ['''' char(x) ''''];
            elseif islogical(x) && isscalar(x)
                if x, s = 'True'; else, s = 'False'; end
            elseif isenum(x) && isscalar(x)
                s = sprintf('<%s.%s: %d>', nuga.validations.EvaluatorBase.shortClassName(x), char(x), int64(x));
            elseif isnumeric(x) && isscalar(x)
                x = double(x);
                if isfinite(x) && x == round(x) && abs(x) < 2^53
                    s = sprintf('%d', x);
                else
                    s = nuga.PlaneExponential.pyFloatRepr(x);
                end
            elseif isobject(x) && ismethod(x, 'toString')
                s = char(x.toString());
            else
                s = mat2str(x);
            end
        end
    end
end
