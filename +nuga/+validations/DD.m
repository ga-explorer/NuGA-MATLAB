classdef DD
    %DD Double-double oracle scalars on the Symbolic Math Toolbox (port of validations/dd.py).
    %   The C# oracle evaluators compute their ground truth in GAFL's double-double type (about
    %   106 significant bits); NuGApy uses an mpmath context with a 106-bit mantissa. This port
    %   uses variable-precision arithmetic (vpa) of the Symbolic Math Toolbox at DD.DIGITS = 34
    %   significant decimal digits (about 113 bits, guard digits included). The oracle's own
    %   error is then about kappa*1e-33, far below the double-precision errors being measured.
    %
    %   ONLY THE ORACLE VALIDATIONS NEED THE SYMBOLIC MATH TOOLBOX. The nuga library itself, and
    %   every other validation, never depend on it.
    %
    %   Values. A DD scalar is a 1 x 1 sym holding a vpa number (real or complex: sym has one
    %   type for both, so Python's mpf/mpc distinction is gone; where Python prints an mpc,
    %   DD.describe takes an explicit isComplex flag). Matrices are nuga.validations.DDMatrix,
    %   a value class around a sym matrix (property A, the Python attribute a).
    %   DD.dd(x) converts a double EXACTLY as mpmath's ctx.mpf(float) does: sym(x, 'f') is the
    %   exact binary value, rounded once to DIGITS decimal digits by vpa (relative error below
    %   5e-35, inside the 106-bit precision). Never use vpa(x) on a double: it first rationalises
    %   x (vpa(0.1) is 1/10, not the double 0.1).
    %
    %   Precision. vpa arithmetic runs at the current digits setting. Every DD / DDMatrix
    %   function, and every oracle entry point (AccuracyEvaluatorBase.run, replayTrial, ...),
    %   sets digits to DIGITS locally and restores the caller's setting on return
    %   (DD.usePrecision). Raw sym arithmetic written outside those entry points (a + b on two
    %   DD scalars at the command line) runs at the caller's digits: wrap it in
    %       g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
    %
    %   mpmath -> MATLAB map: ctx.mpf(x) -> DD.dd(x); ctx.mpc(a, b) -> DD.mpc(a, b);
    %   ctx.sqrt/exp/log/sin/cos/atan -> sqrt/exp/log/sin/cos/atan on sym (complex results for
    %   negative arguments, as mpmath); ctx.pi -> DD.PI; ctx.isfinite -> DD.isFinite;
    %   ctx.nstr -> DD.nstr; ctx.conj -> conj; float(x) -> double(x) (DD.hi);
    %   ctx.det/inverse/lu_solve/expm/logm -> DDMatrix.determinant/inverse/solve/exp/principalLog.
    %
    %   Speed: every sym operation is a call into the symbolic engine (about 0.3-2 ms, against
    %   about 1-5 us for mpmath), so the oracle code works on whole matrices and converts to
    %   double once per matrix; see DDMatrix.
    %
    %   Assumed definitions inherited from dd.py (GAFL sources unavailable): see DDMatrix.

    properties (Constant)
        DIGITS = 34     % significant decimal digits of the oracle arithmetic (Python: ctx.prec = 106 bits)
        PREC = 106      % mantissa bits of the Python mpmath context (for reference)
        ZERO = nuga.validations.DD.constant(0)   % ctx.mpf(0)
        ONE = nuga.validations.DD.constant(1)    % ctx.mpf(1)
        PI = nuga.validations.DD.constant('pi')  % ctx.pi at DIGITS digits
    end

    methods (Static)
        % ------------------------------------------------------------------ precision

        function guard = usePrecision()
            %USEPRECISION Set digits to DD.DIGITS until the returned guard is cleared.
            %   g = nuga.validations.DD.usePrecision(); sets the precision for the rest of the
            %   calling function; the caller's digits come back when g goes out of scope. Returns
            %   [] (nothing to restore) when digits already equals DD.DIGITS.
            old = digits;
            if old == nuga.validations.DD.DIGITS
                guard = [];
            else
                digits(nuga.validations.DD.DIGITS);
                guard = onCleanup(@() digits(old));
            end
        end

        % ------------------------------------------------------------------ scalars

        function y = dd(x)
            %DD A DD scalar (or array) with exactly the value of x (a double, integer, logical or sym).
            %   Doubles go through sym(x, 'f') (the exact binary value); sym values are made vpa.
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            if isa(x, 'sym')
                y = vpa(x);
            else
                y = vpa(sym(double(x), 'f'));
            end
        end

        function z = ddc(re, im)
            %DDC The complex DD scalar dd(re) + i*dd(im) (im defaults to 0).
            if nargin < 2
                im = 0.0;
            end
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            z = nuga.validations.DD.dd(re) + 1i * nuga.validations.DD.dd(im);
        end

        function z = mpc(re, im)
            %MPC ctx.mpc(re, im): a complex DD scalar from DD/double parts (a complex double z alone works too).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            if nargin < 2
                if ~isa(re, 'sym') && ~isreal(re)
                    z = nuga.validations.DD.fromComplex(re);
                else
                    z = nuga.validations.DD.dd(re);
                end
                return;
            end
            z = nuga.validations.DD.dd(re) + 1i * nuga.validations.DD.dd(im);
        end

        function z = fromComplex(z)
            %FROMCOMPLEX The complex DD scalar with exactly the parts of the complex double z.
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            z = vpa(sym(real(z), 'f')) + 1i * vpa(sym(imag(z), 'f'));
        end

        function d = hi(x)
            %HI The leading double of a DD value (Float128.High): the value rounded to the nearest double.
            d = nuga.validations.DD.toDouble(x);
        end

        function d = toDouble(x)
            %TODOUBLE float(x) of a DD scalar: the value rounded to a double.
            %   Reads the DIGITS-digit decimal text of x (3x faster than double() on a sym scalar;
            %   the same double except within 1e-34 of a rounding tie). Non-scalars use double().
            if ~isa(x, 'sym')
                d = double(x);
                return;
            end
            text = char(x);
            d = str2double(text);
            if isnan(d) && ~strcmp(text, 'NaN')
                d = double(x);
            end
        end

        function tf = isZero(x)
            %ISZERO x == 0 (exact).
            tf = logical(x == 0);
        end

        function tf = isFinite(x)
            %ISFINITE True when x (real or complex, or every entry of an array) is finite.
            tf = all(isfinite(x(:)));
        end

        function y = ddAbs(x)
            %DDABS |x|.
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            y = abs(x);
        end

        function y = ddSqrt(x)
            %DDSQRT sqrt(x) (complex for a negative x, as ctx.sqrt).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            y = sqrt(x);
        end

        function y = invSqrt(x)
            %INVSQRT 1/sqrt(x).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            y = nuga.validations.DD.ONE / sqrt(x);
        end

        function s = sign(x)
            %SIGN 0 for x == 0, 1 for x > 0, otherwise -1 (a double; NaN gives -1, as in Python).
            d = double(x);
            if isnan(d)
                s = -1;
            elseif d > 0
                s = 1;
            elseif d < 0
                s = -1;
            elseif logical(x == 0)
                s = 0;
            else
                s = double(sign(x));   % below the double range
            end
        end

        function d = absDouble(z)
            %ABSDOUBLE float(|z|).
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            d = nuga.validations.DD.toDouble(abs(z));
        end

        function y = absSquared(z)
            %ABSSQUARED re(z)^2 + im(z)^2 (z*z for a real z), elementwise.
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            y = real(z).^2 + imag(z).^2;
        end

        function y = re(z)
            %RE Real part.
            y = real(z);
        end

        function y = im(z)
            %IM Imaginary part (zero for a real value).
            y = imag(z);
        end

        function y = conj(z)
            %CONJ Complex conjugate (x itself for a real value).
            y = conj(z);
        end

        function s = describe(x, isComplex)
            %DESCRIBE Text of a DD value with 17 significant digits: 'x' or 're+imi' / 're-imi'.
            %   isComplex (default: imag(x) ~= 0) selects the complex form; pass true for values
            %   that are mpc in Python (eigenvalues), which print '1.0+0.0i' even when real.
            if nargin < 2
                isComplex = double(imag(x)) ~= 0;
            end
            if isComplex
                im = imag(x);
                if double(im) >= 0
                    signText = '+';
                else
                    signText = '-';
                end
                s = [nuga.validations.DD.nstr(real(x), 17), signText, nuga.validations.DD.nstr(abs(im), 17), 'i'];
            else
                s = nuga.validations.DD.nstr(x, 17);
            end
        end

        function s = nstr(x, n)
            %NSTR mpmath nstr(x, n) of a real value: n significant digits, trailing zeros stripped.
            %   Fixed notation when the decimal exponent e satisfies min(-(n//3), -5) < e < n,
            %   otherwise 'd.ddde+XX' (mpmath's to_str with its defaults).
            if nargin < 2
                n = 6;
            end
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            if ~isa(x, 'sym')
                x = nuga.validations.DD.dd(x);
            end
            d = double(x);
            if isnan(d)
                s = 'nan';
                return;
            end
            if logical(x == 0)
                s = '0.0';
                return;
            end
            if isinf(d) && ~isfinite(x)
                if d > 0
                    s = 'inf';
                else
                    s = '-inf';
                end
                return;
            end
            [negative, digitsText, exponent] = nuga.validations.DD.decimalDigits(x, n);
            minFixed = min(-floor(n / 3), -5);
            maxFixed = n;
            if minFixed < exponent && exponent < maxFixed
                if exponent < 0
                    digitsText = [repmat('0', 1, -exponent), digitsText];
                    split = 1;
                else
                    split = exponent + 1;
                    if split > n
                        digitsText = [digitsText, repmat('0', 1, split - n)];
                    end
                end
                exponent = 0;
            else
                split = 1;
            end
            body = [digitsText(1:split), '.', digitsText(split + 1:end)];
            body = regexprep(body, '0+$', '');
            if body(end) == '.'
                body = [body, '0'];
            end
            if negative
                body = ['-', body];
            end
            if exponent == 0
                s = body;
            else
                s = sprintf('%se%+d', body, exponent);
            end
        end

        % ------------------------------------------------------------------ module functions

        function m = ddMatrix(x)
            %DDMATRIX Coerce a double matrix / vector or a DDMatrix into a DDMatrix (dd_matrix).
            if isa(x, 'nuga.validations.DDMatrix')
                m = x;
            else
                m = nuga.validations.DDMatrix.fromReal(x);
            end
        end

        function m = hstack(blocks, rows)
            %HSTACK The columns of the DDMatrix blocks (a cell array) side by side; rows x 0 when empty.
            if isempty(blocks)
                m = nuga.validations.DDMatrix(rows, 0);
                return;
            end
            parts = cellfun(@(b) b.A, blocks, 'UniformOutput', false);
            m = nuga.validations.DDMatrix.wrap(horzcat(parts{:}), blocks{1}.Rows, sum(cellfun(@(b) b.Columns, blocks)));
        end
    end

    methods (Static, Hidden)
        function v = constant(name)
            %CONSTANT Value of a class constant, computed at DIGITS digits (0, 1 or 'pi').
            g = nuga.validations.DD.usePrecisionDigits(); %#ok<NASGU>
            if ischar(name)   % 'pi': sym(pi) is the exact constant (sym('pi') would be a variable)
                v = vpa(sym(pi));
            else
                v = vpa(sym(name, 'f'));
            end
        end

        function guard = usePrecisionDigits()
            %USEPRECISIONDIGITS usePrecision without reading the DIGITS constant (for constant initialisers).
            old = digits;
            if old == 34
                guard = [];
            else
                digits(34);
                guard = onCleanup(@() digits(old));
            end
        end

        function [negative, digitsText, exponent] = decimalDigits(x, n)
            %DECIMALDIGITS Sign, n correctly rounded significant digits and decimal exponent of x ~= 0.
            negative = double(x) < 0;
            text = char(vpa(abs(x), n + 10));
            text = lower(strtrim(text));
            e = 0;
            k = strfind(text, 'e');
            if ~isempty(k)
                e = str2double(text(k + 1:end));
                text = text(1:k - 1);
            end
            dot = strfind(text, '.');
            if isempty(dot)
                intPart = text;
                fracPart = '';
            else
                intPart = text(1:dot - 1);
                fracPart = text(dot + 1:end);
            end
            allDigits = [intPart, fracPart];
            first = find(allDigits ~= '0', 1);
            % value = 0.allDigits * 10^(numel(intPart) + e); leading digit at position first
            exponent = numel(intPart) + e - first;
            mant = allDigits(first:end);
            if numel(mant) < n + 1
                mant = [mant, repmat('0', 1, n + 1 - numel(mant))];
            end
            keep = mant(1:n) - '0';
            rest = mant(n + 1:end);
            roundUp = rest(1) > '5' || (rest(1) == '5' && any(rest(2:end) ~= '0')) ...
                || (rest(1) == '5' && all(rest(2:end) == '0') && mod(keep(end), 2) == 1);
            if roundUp
                k = n;
                while k >= 1
                    keep(k) = keep(k) + 1;
                    if keep(k) < 10
                        break;
                    end
                    keep(k) = 0;
                    k = k - 1;
                end
                if k == 0
                    keep = [1, keep(1:end - 1)];
                    exponent = exponent + 1;
                end
            end
            digitsText = char(keep + '0');
        end
    end
end
