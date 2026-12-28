classdef (InferiorClasses = {?nuga.algebra.Multivector}) ScalarJet
    %SCALARJET A number that carries its derivatives.
    %   The derivatives are stored as the coefficients of a truncated series (see nuga.calculus.Truncation).
    %   x.Value is the number and x.derivative(k) its derivative k. The operators + - * / ^ and the functions exp log
    %   sqrt sin cos tan sinh cosh tanh asin acos atan asinh acosh atanh atan2 abs work on jets, so a formula that is
    %   written for numbers also gives its exact derivatives. Comparisons use the value only.
    %
    %   Create one with ScalarJet.variable, ScalarJet.fromRates or ScalarJet.constant.
    %
    %   Example
    %     x = nuga.calculus.ScalarJet.variable(0.5, 1, 3);     % 0.5 + t, up to t^3
    %     y = sin(x) / x;
    %     y.derivative(2)
    %
    %   See also nuga.calculus.MultivectorJet, nuga.calculus.Truncation.

    properties (SetAccess = private)
        Truncation      % the nuga.calculus.Truncation
        Coefficients    % 1 x K coefficients; the first is the value
    end

    properties (Dependent)
        Value           % the number without its derivatives
    end

    methods
        function obj = ScalarJet(truncation, coefficients)
            %SCALARJET ScalarJet(truncation, coefficients).
            if nargin == 0
                truncation = nuga.calculus.Truncation.taylor(0);
                coefficients = 0.0;
            end
            if numel(coefficients) ~= truncation.Size
                error('nuga:ValueError', 'Expected %d coefficients, got %d.', truncation.Size, numel(coefficients));
            end
            obj.Truncation = truncation;
            obj.Coefficients = reshape(double(coefficients), 1, []);
        end

        function v = get.Value(obj), v = obj.Coefficients(1); end

        function d = derivative(obj, k)
            %DERIVATIVE Derivative k (default 1): of a Taylor jet the k-th derivative, otherwise the one along direction k.
            if nargin < 2, k = 1; end
            d = obj.Coefficients(k + 1) * obj.Truncation.Factors(k + 1);
        end

        function y = innerDerivative(obj, k)
            %INNERDERIVATIVE Derivative k (default 1) of the inner series of a product, as a series in the outer variables.
            if nargin < 2, k = 1; end
            t = obj.Truncation;
            y = nuga.calculus.ScalarJet(t.Outer, obj.Coefficients(k + 1:t.Inner.Size:end) * t.Inner.Factors(k + 1));
        end

        % ------------------------------------------------------------------ operators

        function z = plus(x, y)
            %PLUS x + y.
            if other(x, y)
                [x, y] = nuga.calculus.MultivectorJet.pair(x, y);
                z = x + y;
                return;
            end
            [x, y] = nuga.calculus.ScalarJet.pair(x, y);
            z = x.with(x.Coefficients + y.Coefficients);
        end

        function z = minus(x, y)
            %MINUS x - y.
            z = x + (-y);
        end

        function z = uminus(x), z = x.with(-x.Coefficients); end
        function z = uplus(x), z = x; end

        function z = mtimes(x, y)
            %MTIMES The product with a number, a jet or a multivector.
            if other(x, y)
                [x, y] = nuga.calculus.MultivectorJet.pair(x, y);
                z = x * y;
            elseif isnumeric(x)
                z = y.with(y.Coefficients * x);
            elseif isnumeric(y)
                z = x.with(x.Coefficients * y);
            else
                [x, y] = nuga.calculus.ScalarJet.pair(x, y);
                p = x.Truncation.Pairs;
                products = x.Coefficients(p(:, 1)) .* y.Coefficients(p(:, 2));
                z = x.with(accumarray(p(:, 3), products(:), [x.Truncation.Size, 1]).');
            end
        end

        function z = times(x, y)
            %TIMES The same as x * y.
            z = mtimes(x, y);
        end

        function z = mrdivide(x, y)
            %MRDIVIDE x / y.
            if isnumeric(y)
                z = x.with(x.Coefficients / y);
                return;
            elseif isa(x, 'nuga.algebra.Multivector')
                z = nuga.calculus.MultivectorJet.constant(y.Truncation, x) / y;
                return;
            end
            [x, y] = nuga.calculus.ScalarJet.pair(x, y);
            a = x.Coefficients;
            b = y.Coefficients;
            q = zeros(size(a));
            p = x.Truncation.Pairs;
            for k = 1:numel(a)
                known = p(p(:, 3) == k & p(:, 2) > 1, :);
                q(k) = (a(k) - sum(q(known(:, 1)) .* b(known(:, 2)))) / b(1);
            end
            z = x.with(q);
        end

        function z = rdivide(x, y)
            %RDIVIDE The same as x / y.
            z = mrdivide(x, y);
        end

        function z = mpower(x, p)
            %MPOWER x ^ p for a number p, or for two jets.
            if ~isnumeric(p) || ~isnumeric(x) && ~isscalar(p)
                z = exp(p * log(x));
                return;
            end
            v = x.Value;
            whole = p == fix(p);
            if v < 0 && ~whole
                error('nuga:ValueError', 'A negative number has no real power with a fractional exponent.');
            end
            m = x.Truncation.Order;
            series = zeros(1, m + 1);
            binomial = 1.0;
            for k = 0:m
                if k > 0, binomial = binomial * (p - k + 1) / k; end
                if whole && p >= 0 && p < k, break; end
                if v == 0 && p < k
                    error('nuga:ValueError', 'x^%g has no derivative of order %d at zero.', p, k);
                end
                series(k + 1) = binomial * v ^ (p - k);
            end
            z = x.compose(series);
        end

        function z = power(x, p)
            %POWER The same as x ^ p.
            z = mpower(x, p);
        end

        function tf = lt(x, y), tf = nuga.calculus.ScalarJet.valueOf(x) < nuga.calculus.ScalarJet.valueOf(y); end
        function tf = le(x, y), tf = nuga.calculus.ScalarJet.valueOf(x) <= nuga.calculus.ScalarJet.valueOf(y); end
        function tf = gt(x, y), tf = nuga.calculus.ScalarJet.valueOf(x) > nuga.calculus.ScalarJet.valueOf(y); end
        function tf = ge(x, y), tf = nuga.calculus.ScalarJet.valueOf(x) >= nuga.calculus.ScalarJet.valueOf(y); end

        % ------------------------------------------------------------------ functions

        function y = abs(x)
            %ABS The absolute value; an error at zero, where it has no derivative.
            if x.Value == 0 && any(x.Coefficients)
                error('nuga:ValueError', '|x| has no derivative at zero.');
            end
            y = x;
            if x.Value < 0, y = -x; end
        end

        function y = exp(x)
            %EXP The exponential function.
            y = x.periodic(exp(x.Value));
        end

        function y = log(x)
            %LOG The natural logarithm.
            y = x.byIntegration(log(x.Value), @(t) 1 / t);
        end

        function y = sqrt(x)
            %SQRT The square root.
            y = x ^ 0.5;
        end

        function y = sin(x)
            %SIN The sine.
            s = sin(x.Value); c = cos(x.Value);
            y = x.periodic([s, c, -s, -c]);
        end

        function y = cos(x)
            %COS The cosine.
            s = sin(x.Value); c = cos(x.Value);
            y = x.periodic([c, -s, -c, s]);
        end

        function y = tan(x)
            %TAN The tangent.
            y = x.riccati(tan(x.Value), 1);
        end

        function y = sinh(x)
            %SINH The hyperbolic sine.
            y = x.periodic([sinh(x.Value), cosh(x.Value)]);
        end

        function y = cosh(x)
            %COSH The hyperbolic cosine.
            y = x.periodic([cosh(x.Value), sinh(x.Value)]);
        end

        function y = tanh(x)
            %TANH The hyperbolic tangent.
            y = x.riccati(tanh(x.Value), -1);
        end

        function y = asin(x)
            %ASIN The inverse sine.
            y = x.byIntegration(asin(x.Value), @(t) ((1 - t) * (1 + t)) ^ -0.5);
        end

        function y = acos(x)
            %ACOS The inverse cosine.
            y = x.byIntegration(acos(x.Value), @(t) -(((1 - t) * (1 + t)) ^ -0.5));
        end

        function y = atan(x)
            %ATAN The inverse tangent.
            y = x.byIntegration(atan(x.Value), @(t) 1 / (1 + t * t));
        end

        function y = asinh(x)
            %ASINH The inverse hyperbolic sine.
            y = x.byIntegration(asinh(x.Value), @(t) (1 + t * t) ^ -0.5);
        end

        function y = acosh(x)
            %ACOSH The inverse hyperbolic cosine.
            y = x.byIntegration(acosh(x.Value), @(t) ((t - 1) * (t + 1)) ^ -0.5);
        end

        function y = atanh(x)
            %ATANH The inverse hyperbolic tangent.
            y = x.byIntegration(atanh(x.Value), @(t) 1 / ((1 - t) * (1 + t)));
        end

        function a = atan2(y, x)
            %ATAN2 The angle of the point (x, y); an error at the origin, where it has no derivative.
            [y, x] = nuga.calculus.ScalarJet.pair(y, x);
            size2 = hypot(x.Value, y.Value);
            if size2 == 0
                error('nuga:ValueError', 'The angle has no derivative at the origin.');
            end
            c = x.Value / size2;
            s = y.Value / size2;
            % The rotation by -angle puts the point on the positive x axis, where only the tangent of a tiny angle is left.
            a = atan((y * c - x * s) / (x * c + y * s));
            a.Coefficients(1) = atan2(y.Value, x.Value);
        end

        function disp(x)
            %DISP Print the coefficients.
            fprintf('  ScalarJet(%s)\n', strjoin(arrayfun(@(c) sprintf('%g', c), x.Coefficients, 'UniformOutput', false), ', '));
        end
    end

    methods (Static)
        function x = constant(truncation, value)
            %CONSTANT A number whose derivatives are zero.
            x = nuga.calculus.ScalarJet(truncation, [value, zeros(1, truncation.Size - 1)]);
        end

        function x = variable(value, rate, order)
            %VARIABLE value + rate t up to the given order in t (defaults: rate 1, order 1).
            if nargin < 2, rate = 1; end
            if nargin < 3, order = 1; end
            c = [value, rate, zeros(1, order)];
            x = nuga.calculus.ScalarJet(nuga.calculus.Truncation.taylor(order), c(1:order + 1));
        end

        function x = fromRates(value, rates)
            %FROMRATES A number with its first derivatives along several directions.
            x = nuga.calculus.ScalarJet(nuga.calculus.Truncation.directions(numel(rates)), [value; rates(:)]);
        end
    end

    methods (Hidden)
        function y = with(x, coefficients)
            %WITH A jet with the same truncation.
            y = x;
            y.Coefficients = coefficients;
        end

        function y = embedded(x, truncation)
            %EMBEDDED The same number in a product that begins with its truncation. It does not depend on the other variables.
            y = x;
            if truncation == x.Truncation, return; end
            y.Truncation = truncation;
            y.Coefficients = zeros(1, truncation.Size);
            y.Coefficients(1:x.Truncation.strideIn(truncation):end) = x.Coefficients;
        end

        function tf = other(x, y)
            %OTHER True if one operand is a multivector or a multivector jet.
            tf = ~isnumeric(x) && ~isnumeric(y) && ~(isa(x, 'nuga.calculus.ScalarJet') && isa(y, 'nuga.calculus.ScalarJet'));
        end

        function y = compose(x, series)
            %COMPOSE The sum of series(k) (x - value)^(k-1), the function with these Taylor coefficients at the value.
            nilpotent = x;
            nilpotent.Coefficients(1) = 0;
            y = nuga.calculus.ScalarJet.constant(x.Truncation, series(end));
            for k = numel(series) - 1:-1:1
                y = y * nilpotent;
                y.Coefficients(1) = y.Coefficients(1) + series(k);
            end
            y.Coefficients(1) = series(1);
        end

        function y = byIntegration(x, value, slope)
            %BYINTEGRATION The function with the given value whose derivative is the function slope.
            m = x.Truncation.Order;
            if m == 0
                y = nuga.calculus.ScalarJet.constant(x.Truncation, value);
                return;
            end
            d = slope(nuga.calculus.ScalarJet.variable(x.Value, 1, m - 1));
            y = x.compose([value, d.Coefficients ./ (1:m)]);
        end

        function y = periodic(x, cycle)
            %PERIODIC A function whose derivatives repeat the given values.
            k = 0:x.Truncation.Order;
            y = x.compose(cycle(mod(k, numel(cycle)) + 1) ./ factorial(k));
        end

        function y = riccati(x, value, sgn)
            %RICCATI The solution of y' = 1 + sgn y^2.
            c = value;
            for k = 1:x.Truncation.Order
                c(k + 1) = (double(k == 1) + sgn * sum(c .* fliplr(c))) / k;
            end
            y = x.compose(c);
        end
    end

    methods (Static, Hidden)
        function [x, y] = pair(x, y)
            %PAIR Both operands as jets with the same truncation.
            if isnumeric(x), x = nuga.calculus.ScalarJet.constant(y.Truncation, x); end
            if isnumeric(y), y = nuga.calculus.ScalarJet.constant(x.Truncation, y); end
            if x.Truncation ~= y.Truncation
                t = nuga.calculus.Truncation.common(x.Truncation, y.Truncation);
                x = x.embedded(t);
                y = y.embedded(t);
            end
        end

        function v = valueOf(x)
            %VALUEOF The value of a jet or a number.
            v = x;
            if isa(x, 'nuga.calculus.ScalarJet'), v = x.Value; end
        end
    end
end
