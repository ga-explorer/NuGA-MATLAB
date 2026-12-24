classdef DeterminantData
    %DETERMINANTDATA A real number stored as a mantissa and a separate binary exponent.
    %   D represents Mantissa * 2^Exponent with 1 <= |Mantissa| < 2, or exactly 0.
    %   It holds determinants and other long products.
    %
    %   Why not logarithms? A product of many factors can leave the range of a double
    %   although the final result does not. Adding logarithms avoids that, but an error of
    %   eps*|log x| in the logarithm is a relative error of the same size in x, so digits are
    %   lost. A mantissa with an integer exponent has neither problem.
    %
    %   Creation
    %     D = nuga.kernels.DeterminantData(value)            value
    %     D = nuga.kernels.DeterminantData(value, exponent)  value * 2^exponent
    %     D = nuga.kernels.DeterminantData.fromProduct(f)    prod(f), without over/underflow
    %     D = nuga.kernels.DeterminantData.fromSquareMatrix(A, pivotTolerance)   det(A)
    %     p = nuga.kernels.DeterminantData.scaledProduct(f)  the product as a plain double
    %
    %   Reading
    %     D.Value   the number as a double (+-Inf on overflow, 0 on underflow)
    %     D.Sign, D.LogAbs, D.sqrtOfAbs(), D.toRow() = [Sign, LogAbs, Value]
    %
    %   Arithmetic: D.times(x) or D * x, D.divide(x) or D / x, -D, abs(D), D1 == D2, where x
    %   is a DeterminantData or a double. It is a value class: every operation returns a new
    %   object.
    %
    %   Example
    %     D = nuga.kernels.DeterminantData.fromProduct([1e200, 1e200, 1e-300]);
    %     D.Value        % 1e100, although 1e200 * 1e200 overflows
    %
    %   See also nuga.kernels.Utils, nuga.QuadraticSubspace.

    properties (SetAccess = private)
        Mantissa = 1.0      % 0, or a number with 1 <= |Mantissa| < 2
        Exponent = 0        % integer exponent of 2
    end

    properties (Dependent)
        Sign                % -1, 0 or 1
        LogAbs              % natural logarithm of the absolute value (-Inf for zero)
        Value               % the number as a double
    end

    methods
        function obj = DeterminantData(value, exponent)
            %DETERMINANTDATA The number value * 2^exponent (default 1 and 0).
            if nargin < 1
                return;
            end
            if nargin < 2
                exponent = 0;
            end
            if value == 0.0
                obj.Mantissa = 0.0;
            elseif ~isfinite(value)
                obj.Mantissa = value;
            else
                [m, e] = log2(value);           % |m| in [0.5, 1)
                obj.Mantissa = 2.0 * m;
                obj.Exponent = exponent + e - 1;
            end
        end

        function s = get.Sign(obj)
            s = double(obj.Mantissa > 0.0) - double(obj.Mantissa < 0.0);
        end

        function v = get.Value(obj)
            v = nuga.kernels.DeterminantData.scale(obj.Mantissa, obj.Exponent);
        end

        function v = get.LogAbs(obj)
            if obj.Mantissa == 0.0
                v = -Inf;
            elseif abs(obj.Exponent) < 1000
                v = log(abs(obj.Value));
            else
                v = log(abs(obj.Mantissa)) + obj.Exponent * 0.69314718055994530942;   % log(2)
            end
        end

        function v = sqrtOfAbs(obj)
            %SQRTOFABS sqrt(|x|), also when x itself overflows or underflows.
            m = abs(obj.Mantissa);
            if mod(obj.Exponent, 2) == 1
                m = 2.0 * m;
            end
            v = nuga.kernels.DeterminantData.scale(sqrt(m), floor(obj.Exponent / 2));
        end

        function row = toRow(obj)
            %TOROW The 1 x 3 row [Sign, LogAbs, Value].
            row = [obj.Sign, obj.LogAbs, obj.Value];
        end

        function r = times(a, b)
            %TIMES Product of two numbers, each a DeterminantData or a double.
            a = nuga.kernels.DeterminantData.of(a);
            b = nuga.kernels.DeterminantData.of(b);
            r = nuga.kernels.DeterminantData(a.Mantissa * b.Mantissa, a.Exponent + b.Exponent);
        end

        function r = mtimes(a, b)
            %MTIMES a * b, the same as times(a, b).
            r = times(a, b);
        end

        function r = divide(a, b)
            %DIVIDE Quotient a / b. Raises nuga:ZeroDivisionError for b = 0.
            a = nuga.kernels.DeterminantData.of(a);
            b = nuga.kernels.DeterminantData.of(b);
            if b.Mantissa == 0.0
                error('nuga:ZeroDivisionError', 'Cannot divide by a zero determinant.');
            end
            r = nuga.kernels.DeterminantData(a.Mantissa / b.Mantissa, a.Exponent - b.Exponent);
        end

        function r = mrdivide(a, b)
            %MRDIVIDE a / b, the same as divide(a, b).
            r = divide(a, b);
        end

        function r = uminus(obj)
            %UMINUS The number with the opposite sign.
            r = obj;
            r.Mantissa = -obj.Mantissa;
        end

        function r = abs(obj)
            %ABS The absolute value, as a DeterminantData.
            r = obj;
            r.Mantissa = abs(obj.Mantissa);
        end

        function tf = eq(a, b)
            %EQ Exact equality of mantissa and exponent.
            a = nuga.kernels.DeterminantData.of(a);
            b = nuga.kernels.DeterminantData.of(b);
            tf = a.Mantissa == b.Mantissa && a.Exponent == b.Exponent;
        end

        function tf = ne(a, b)
            %NE Not equal; see eq.
            tf = ~eq(a, b);
        end

        function disp(obj)
            %DISP One line of text, as NuGApy prints the object.
            fprintf('  DeterminantData: %.17g (%.17g * 2^%d)\n', obj.Value, obj.Mantissa, obj.Exponent);
        end
    end

    methods (Static)
        function r = fromProduct(factors)
            %FROMPRODUCT Product of all elements of an array (1 for an empty array).
            %   The mantissas are multiplied and the exponents are added, so no partial
            %   product can leave the range of a double.
            f = factors(:);
            if ~all(isfinite(f))
                r = nuga.kernels.DeterminantData(prod(f));
                return;
            end
            [m, e] = log2(f);
            % Each mantissa is at least 0.5, so 1000 of them cannot underflow.
            r = nuga.kernels.DeterminantData(1.0, sum(e));
            for first = 1:1000:numel(m)
                r = r.times(prod(m(first:min(first + 999, end))));
            end
        end

        function p = scaledProduct(factors)
            %SCALEDPRODUCT Product of all elements as a double, without over/underflow in between.
            r = nuga.kernels.DeterminantData.fromProduct(factors);
            p = r.Value;
        end

        function r = fromSquareMatrix(A, pivotTolerance)
            %FROMSQUAREMATRIX Determinant by LU factorization with partial pivoting.
            %   The result is exactly zero if a pivot is not larger than pivotTolerance
            %   (default 0). The determinant of an empty matrix is 1.
            if nargin < 2
                pivotTolerance = 0.0;
            end
            if isempty(A)
                r = nuga.kernels.DeterminantData(1.0);
                return;
            end
            [~, U, p] = lu(double(A), 'vector');
            pivots = U(1:size(U, 1) + 1:end).';
            if ~all(abs(pivots) > pivotTolerance)
                r = nuga.kernels.DeterminantData(0.0);
                return;
            end
            r = nuga.kernels.DeterminantData.fromProduct([nuga.kernels.Utils.permutationSign(p); pivots]);
        end
    end

    methods (Static, Access = private)
        function x = of(x)
            % The argument as a DeterminantData.
            if ~isa(x, 'nuga.kernels.DeterminantData')
                x = nuga.kernels.DeterminantData(x);
            end
        end

        function v = scale(mantissa, exponent)
            % mantissa * 2^exponent, with +-Inf or 0 outside the range of a double.
            v = pow2(mantissa, max(-10000, min(10000, exponent)));
        end
    end
end
