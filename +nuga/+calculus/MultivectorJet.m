classdef (InferiorClasses = {?nuga.algebra.Multivector, ?nuga.calculus.ScalarJet}) MultivectorJet
    %MULTIVECTORJET A multivector that carries its derivatives.
    %   The derivatives are stored as the coefficients of a truncated series (see nuga.calculus.Truncation).
    %   Coefficients is one nuga.algebra.Multivector with a column for each coefficient; the first column is the value.
    %
    %   A function written with the methods and operators of nuga.algebra.Multivector also accepts a jet, and then returns
    %   its value together with its exact derivatives. The products keep the order of the factors. Results that are
    %   numbers are nuga.calculus.ScalarJet objects.
    %
    %   Create one with MultivectorJet.variable, MultivectorJet.fromDirections or MultivectorJet.constant.
    %
    %   Example
    %     ga = nuga.algebra.GeometricAlgebra.euclidean(3);
    %     X = nuga.calculus.MultivectorJet.variable(ga.vector(1, 2, 0), ga.vector(0, 0, 1));
    %     Y = X * X * X;
    %     Y.derivative(1)
    %
    %   See also nuga.calculus.Operators, nuga.calculus.ScalarJet.

    properties (SetAccess = private)
        Truncation      % the nuga.calculus.Truncation
        Coefficients    % nuga.algebra.Multivector with K columns
    end

    properties (Dependent)
        Value           % the multivector without its derivatives
        Algebra         % the nuga.algebra.GeometricAlgebra
        SpanDimension   % the number of basis vectors that the value and the derivatives need
    end

    methods
        function obj = MultivectorJet(truncation, coefficients)
            %MULTIVECTORJET MultivectorJet(truncation, X) for a multivector with one column for each coefficient.
            if nargin == 0
                truncation = nuga.calculus.Truncation.taylor(0);
                coefficients = nuga.algebra.Multivector();
            end
            if iscell(coefficients), coefficients = nuga.algebra.Multivector.stack(coefficients); end
            if coefficients.Count ~= truncation.Size
                error('nuga:ValueError', 'Expected %d coefficients, got %d.', truncation.Size, coefficients.Count);
            end
            obj.Truncation = truncation;
            obj.Coefficients = coefficients;
        end

        function x = get.Value(obj), x = obj.Coefficients.column(1); end
        function ga = get.Algebra(obj), ga = obj.Coefficients.Algebra; end
        function n = get.SpanDimension(obj), n = obj.Coefficients.SpanDimension; end

        function x = derivative(obj, k)
            %DERIVATIVE Derivative k (default 1): of a Taylor jet the k-th derivative, otherwise the one along direction k.
            %   A list k gives one column for each entry.
            if nargin < 2, k = 1; end
            x = obj.Coefficients.column(k + 1) * obj.Truncation.Factors(k + 1);
        end

        function y = innerDerivative(obj, k)
            %INNERDERIVATIVE Derivative k (default 1) of the inner series of a product, as a series in the outer variables.
            if nargin < 2, k = 1; end
            t = obj.Truncation;
            c = obj.Coefficients.column(k + 1:t.Inner.Size:t.Size);
            y = nuga.calculus.MultivectorJet(t.Outer, c * t.Inner.Factors(k + 1));
        end

        function tf = isKVector(obj, varargin)
            %ISKVECTOR True if the value and the derivatives have only this grade.
            tf = obj.Coefficients.isKVector(varargin{:});
        end

        function s = coefficient(obj, indices)
            %COEFFICIENT The coefficient of one basis blade as a ScalarJet.
            s = nuga.calculus.ScalarJet(obj.Truncation, obj.Coefficients.coefficient(indices));
        end

        function s = scalarPart(obj)
            %SCALARPART The part of grade 0 as a ScalarJet.
            s = obj.coefficient([]);
        end

        % --------------------------------------------------------------- linear maps

        function y = map(obj, f)
            %MAP The image under a fixed linear map f, a function that works on all columns of a multivector.
            %   The map is applied to every coefficient, so the result is wrong for a function that is not linear.
            y = obj.with(f(obj.Coefficients));
        end

        function y = grade(obj, k), y = obj.with(obj.Coefficients.grade(k)); end
        function y = gradePart(obj, k), y = obj.grade(k); end
        function y = evenPart(obj), y = obj.with(obj.Coefficients.evenPart()); end
        function y = oddPart(obj), y = obj.with(obj.Coefficients.oddPart()); end
        function y = reverse(obj), y = obj.with(obj.Coefficients.reverse()); end
        function y = gradeInvolution(obj), y = obj.with(obj.Coefficients.gradeInvolution()); end
        function y = cliffordConjugate(obj), y = obj.with(obj.Coefficients.cliffordConjugate()); end
        function y = dual(obj, varargin), y = obj.with(obj.Coefficients.dual(varargin{:})); end
        function y = undual(obj, varargin), y = obj.with(obj.Coefficients.undual(varargin{:})); end
        function y = edual(obj, varargin), y = obj.with(obj.Coefficients.edual(varargin{:})); end
        function y = eundual(obj, varargin), y = obj.with(obj.Coefficients.eundual(varargin{:})); end

        % ------------------------------------------------------------------ products

        function z = bilinear(x, y, f)
            %BILINEAR Any product z = f(x, y) that is linear in both factors, by the product rule.
            %   f gets multivectors with several columns and combines them column by column.
            [x, y] = nuga.calculus.MultivectorJet.pair(x, y);
            p = x.Truncation.Pairs;
            z = f(x.Coefficients.column(p(:, 1)), y.Coefficients.column(p(:, 2)));
            sums = double(p(:, 3) == 1:x.Truncation.Size);
            z = x.with(z.make(z.Blades, z.Values * sums));
        end

        function s = sp(x, y)
            %SP Scalar product, a ScalarJet.
            s = scalarPart(bilinear(x, y, @(a, b) product(a, 'sp', b)));
        end

        function s = esp(x, y)
            %ESP Scalar product for orthonormal basis vectors.
            s = scalarPart(bilinear(x, y, @(a, b) product(a, 'sp', b, true)));
        end

        function z = gp(x, y), z = bilinear(x, y, @gp); end
        function z = op(x, y), z = bilinear(x, y, @op); end
        function z = lcp(x, y), z = bilinear(x, y, @lcp); end
        function z = rcp(x, y), z = bilinear(x, y, @rcp); end
        function z = fdp(x, y), z = bilinear(x, y, @fdp); end
        function z = hip(x, y), z = bilinear(x, y, @hip); end
        function z = cp(x, y), z = bilinear(x, y, @cp); end
        function z = acp(x, y), z = bilinear(x, y, @acp); end
        function z = egp(x, y), z = bilinear(x, y, @egp); end
        function z = elcp(x, y), z = bilinear(x, y, @elcp); end
        function z = ercp(x, y), z = bilinear(x, y, @ercp); end
        function z = efdp(x, y), z = bilinear(x, y, @efdp); end
        function z = ehip(x, y), z = bilinear(x, y, @ehip); end
        function z = ecp(x, y), z = bilinear(x, y, @ecp); end
        function z = eacp(x, y), z = bilinear(x, y, @eacp); end

        % --------------------------------------------------------------------- norms

        function s = normSquared(obj)
            %NORMSQUARED Scalar part of X ~X in the metric.
            s = obj.sp(obj.reverse());
        end

        function s = norm(obj)
            %NORM sqrt(|normSquared|); an error at a null multivector, where it has no derivative.
            s = sqrt(abs(obj.normSquared()));
        end

        function s = enormSquared(obj)
            %ENORMSQUARED Sum of the squared coefficients.
            s = obj.esp(obj.reverse());
        end

        function s = enorm(obj)
            %ENORM Euclidean norm of the coefficients.
            s = sqrt(obj.enormSquared());
        end

        function y = normalized(obj)
            %NORMALIZED X / norm.
            y = obj / obj.norm();
        end

        function y = enormalized(obj)
            %ENORMALIZED X / enorm.
            y = obj / obj.enorm();
        end

        % -------------------------------------------------------- inverses and powers

        function y = versorInverse(obj)
            %VERSORINVERSE ~X / (X ~X).
            %   This is the inverse only while X stays a versor or a blade; use inverse if the derivatives point out of
            %   the set of versors.
            y = obj.reverse() / obj.normSquared();
        end

        function y = hermitianInverse(obj)
            %HERMITIANINVERSE ~X / |X|^2 with the Euclidean norm of the coefficients.
            y = obj.reverse() / obj.enormSquared();
        end

        function y = inverse(obj)
            %INVERSE The inverse Y of any invertible multivector, with the derivatives from (X Y)' = 0.
            x = obj.Coefficients;
            columns = {inverse(x.column(1))};
            p = obj.Truncation.Pairs;
            for k = 2:obj.Truncation.Size
                terms = p(p(:, 3) == k & p(:, 1) > 1, :);
                known = nuga.algebra.Multivector.stack(columns);
                total = gp(x.column(terms(:, 1)), known.column(terms(:, 2)));
                total = total.make(total.Blades, sum(total.Values, 2));
                columns{k} = -gp(columns{1}, total);
            end
            y = obj.with(nuga.algebra.Multivector.stack(columns));
        end

        function y = power(obj, n)
            %POWER Whole power for the geometric product.
            if ~(isnumeric(n) && isscalar(n) && n == fix(n))
                error('nuga:TypeError', 'The exponent must be a whole number.');
            end
            base = obj;
            if n < 0, base = obj.inverse(); end
            n = abs(n);
            y = obj.lifted(1);
            while n > 0
                if mod(n, 2) == 1, y = y.gp(base); end
                n = floor(n / 2);
                if n > 0, base = base.gp(base); end
            end
        end

        % ----------------------------------------------------------------- functions

        function y = exp(obj)
            %EXP Exponential for the geometric product.
            %   The derivatives are right for arguments that do not commute with their derivatives.
            s = obj.scalarPart();
            x = obj - s;
            m = enorm(x.Value);
            if ~isfinite(m)
                error('nuga:ValueError', 'The exponential needs finite coefficients.');
            end
            halvings = 0;
            if m > 0.5, halvings = max(0, ceil(log2(2 * m))); end
            y = powerSeries(x * 2 ^ -halvings, 0, 1, @(n) 1 / n);
            for k = 1:halvings
                y = y.gp(y);
            end
            y = y * exp(s);
            y = y.withValue(exp(obj.Value));
        end

        function y = sin(obj)
            %SIN X - X^3/3! + ...
            y = obj.powerSeries(1, 2, @(n) -1 / (2 * n * (2 * n + 1)));
        end

        function y = cos(obj)
            %COS 1 - X^2/2! + ...
            y = obj.powerSeries(0, 2, @(n) -1 / ((2 * n - 1) * 2 * n));
        end

        function y = sinh(obj)
            %SINH X + X^3/3! + ...
            y = obj.powerSeries(1, 2, @(n) 1 / (2 * n * (2 * n + 1)));
        end

        function y = cosh(obj)
            %COSH 1 + X^2/2! + ...
            y = obj.powerSeries(0, 2, @(n) 1 / ((2 * n - 1) * 2 * n));
        end

        % ----------------------------------------------------------------- operators

        function z = plus(x, y)
            %PLUS x + y; numbers are added to the scalar part.
            [x, y] = nuga.calculus.MultivectorJet.pair(x, y);
            z = x.with(x.Coefficients + y.Coefficients);
        end

        function z = minus(x, y)
            %MINUS x - y.
            [x, y] = nuga.calculus.MultivectorJet.pair(x, y);
            z = x.with(x.Coefficients - y.Coefficients);
        end

        function z = uminus(x), z = x.with(-x.Coefficients); end
        function z = uplus(x), z = x; end

        function z = mtimes(x, y)
            %MTIMES Geometric product, or the product with a number.
            if isnumeric(x)
                z = y.with(y.Coefficients * x);
            elseif isnumeric(y)
                z = x.with(x.Coefficients * y);
            else
                z = gp(x, y);
            end
        end

        function z = times(x, y)
            %TIMES The same as x * y.
            z = mtimes(x, y);
        end

        function z = mrdivide(x, y)
            %MRDIVIDE x / y for a number or a ScalarJet y.
            if isnumeric(y)
                z = x.with(x.Coefficients / y);
            elseif isa(y, 'nuga.calculus.ScalarJet')
                z = gp(x, 1 / y);
                z = z.withValue(x.Value / y.Value);
            else
                error('nuga:TypeError', 'Division needs a number. Use X * inverse(Y) for multivectors.');
            end
        end

        function z = rdivide(x, y)
            %RDIVIDE The same as x / y.
            z = mrdivide(x, y);
        end

        function z = mpower(x, y)
            %MPOWER x ^ y: the outer product of two multivectors, or a whole power of x.
            if isa(x, 'nuga.calculus.MultivectorJet') && isnumeric(y)
                z = x.power(y);
            else
                z = op(x, y);
            end
        end

        function z = or(x, y)
            %OR x | y is the left contraction.
            z = lcp(x, y);
        end

        function z = not(x)
            %NOT ~x is the reverse.
            z = x.reverse();
        end

        function z = ctranspose(x)
            %CTRANSPOSE x' is the reverse.
            z = x.reverse();
        end

        function disp(obj)
            %DISP Print the coefficients, one line for each.
            disp(obj.Coefficients);
        end
    end

    methods (Static)
        function x = constant(truncation, value)
            %CONSTANT A multivector whose derivatives are zero.
            zeros1 = zeros(value.NumTerms, truncation.Size - 1);
            x = nuga.calculus.MultivectorJet(truncation, value.wrap(value.Blades, [value.Values, zeros1]));
        end

        function x = variable(value, direction, order)
            %VARIABLE value + t direction up to the given order in t (default 1).
            if nargin < 3, order = 1; end
            c = nuga.algebra.Multivector.stack({value, direction});
            c = c.make(c.Blades, [c.Values, zeros(c.NumTerms, order)]);
            x = nuga.calculus.MultivectorJet(nuga.calculus.Truncation.taylor(order), c.column(1:order + 1));
        end

        function x = fromDirections(value, directions)
            %FROMDIRECTIONS value + the sum of t_i directions.column(i) to first order.
            t = nuga.calculus.Truncation.directions(directions.Count);
            x = nuga.calculus.MultivectorJet(t, nuga.algebra.Multivector.stack({value, directions}));
        end

        function x = fromScalarJet(algebra, s)
            %FROMSCALARJET The jet of a number as a multivector of grade 0.
            x = nuga.calculus.MultivectorJet(s.Truncation, nuga.algebra.Multivector(algebra, 0, s.Coefficients));
        end

        function y = versorMap(versor, x)
            %VERSORMAP V X V^-1, with the grade involution of X for an odd V.
            %   The versor, the multivector or both may be jets.
            value = versor;
            if isa(versor, 'nuga.calculus.MultivectorJet'), value = versor.Value; end
            if ~(value.isEven() || value.isOdd())
                error('nuga:ValueError', 'A versor is even or odd.');
            end
            if value.isOdd(), x = x.gradeInvolution(); end
            y = gp(gp(versor, x), versor.versorInverse());
        end

        function y = outermorphism(images, x)
            %OUTERMORPHISM The outermorphism that maps the basis vector i to images{i}, applied to x.
            %   The images, x or both may be jets, so this differentiates with respect to the linear map as well. The images may
            %   belong to another algebra than x.
            parts = x;
            if isa(x, 'nuga.calculus.MultivectorJet'), parts = x.Coefficients; end
            algebra = parts.Algebra;
            if ~isempty(images), algebra = images{1}.Algebra; end
            y = algebra.zero();
            for b = parts.Blades.'
                indices = nuga.algebra.Basis.indicesOf(b);
                if ~isempty(indices) && indices(end) > numel(images)
                    error('nuga:ValueError', 'x uses basis vectors without an image.');
                end
                term = nuga.calculus.MultivectorJet.fromNumber(algebra, x.coefficient(indices));
                for i = indices, term = op(term, images{i}); end
                y = term + y;
            end
            if isa(x, 'nuga.calculus.MultivectorJet') && ~isa(y, 'nuga.calculus.MultivectorJet'), y = nuga.calculus.MultivectorJet.constant(x.Truncation, y); end
        end

        function y = fromNumber(algebra, s)
            %FROMNUMBER A number, a row of numbers or a ScalarJet as the scalar part of a multivector. A multivector stays as it is.
            y = s;
            if isa(s, 'nuga.calculus.ScalarJet')
                y = nuga.calculus.MultivectorJet.fromScalarJet(algebra, s);
            elseif isnumeric(s)
                y = algebra.scalar(s);
            end
        end

        function z = lift(x, like)
            %LIFT A number, a multivector or a ScalarJet as a jet with the truncation of like.
            if isa(x, 'nuga.calculus.MultivectorJet')
                z = x;
            elseif isa(x, 'nuga.algebra.Multivector')
                z = nuga.calculus.MultivectorJet.constant(like.Truncation, x);
            elseif isa(x, 'nuga.calculus.ScalarJet')
                z = nuga.calculus.MultivectorJet.fromScalarJet(like.Algebra, x);
            else
                z = like.lifted(x);
            end
            if z.Truncation ~= like.Truncation
                if ~z.Truncation.strideIn(like.Truncation)
                    error('nuga:ValueError', 'The jets have different truncations.');
                end
                z = z.embedded(like.Truncation);
            end
        end

        function jets = nested(truncation, values, terms, outer)
            %NESTED For each value a jet, the value plus the sum of the given coefficients.
            %   terms{i} is {} or {k, X}: column j of X, or X{j}, is the coefficient k(j) + 1 of the jet number i. The values and the
            %   coefficients may carry derivatives already. The results then have the truncation product(outer, truncation), and
            %   innerDerivative gives the new derivatives as jets. outer is a truncation that the results must begin with, or [].
            if nargin < 4, outer = []; end
            parts = cell(1, numel(values));
            for i = 1:numel(values)
                pieces = values(i);
                k = 0;
                if ~isempty(terms{i})
                    k = [0, terms{i}{1}];
                    x = terms{i}{2};
                    if ~iscell(x), x = {x}; end
                    pieces = [pieces, x(:).']; %#ok<AGROW>
                end
                for j = 1:numel(pieces)
                    if ~isa(pieces{j}, 'nuga.calculus.MultivectorJet'), continue; end
                    if isempty(outer)
                        outer = pieces{j}.Truncation;
                    else
                        outer = nuga.calculus.Truncation.common(outer, pieces{j}.Truncation);
                    end
                end
                parts{i} = {k, pieces};
            end
            t = truncation;
            if ~isempty(outer), t = nuga.calculus.Truncation.product(outer, truncation); end
            jets = cell(1, numel(values));
            for i = 1:numel(values)
                [k, pieces] = parts{i}{:};
                positions = cell(1, numel(pieces));
                last = 0;
                for j = 1:numel(pieces)
                    if isa(pieces{j}, 'nuga.calculus.MultivectorJet')
                        x = pieces{j}.embedded(outer);
                        pieces{j} = x.Coefficients;
                        positions{j} = k(last + 1) + 1:truncation.Size:t.Size;
                        last = last + 1;
                    else
                        positions{j} = k(last + (1:pieces{j}.Count)) + 1;
                        last = last + pieces{j}.Count;
                    end
                end
                c = nuga.algebra.Multivector.stack(pieces);
                V = zeros(c.NumTerms, t.Size);
                V(:, [positions{:}]) = c.Values;
                jets{i} = nuga.calculus.MultivectorJet(t, c.make(c.Blades, V));
            end
        end
    end

    methods (Hidden)
        function y = with(obj, coefficients)
            %WITH A jet with the same truncation.
            y = obj;
            y.Coefficients = coefficients;
        end

        function y = embedded(obj, truncation)
            %EMBEDDED The same multivector in a product that begins with its truncation. It does not depend on the other variables.
            y = obj;
            if truncation == obj.Truncation, return; end
            c = obj.Coefficients;
            V = zeros(c.NumTerms, truncation.Size);
            V(:, 1:obj.Truncation.strideIn(truncation):end) = c.Values;
            y = nuga.calculus.MultivectorJet(truncation, c.wrap(c.Blades, V));
        end

        function y = withValue(obj, value)
            %WITHVALUE The same derivatives with another value.
            c = obj.Coefficients;
            y = obj.with(nuga.algebra.Multivector.stack({value, c.column(2:c.Count)}));
        end

        function y = lifted(obj, s)
            %LIFTED A number as a jet of the same kind.
            y = nuga.calculus.MultivectorJet.constant(obj.Truncation, obj.Algebra.scalar(s));
        end

        function y = powerSeries(obj, first, step, ratio)
            %POWERSERIES Sum of c_n X^(first + step n) with c_n / c_(n-1) = ratio(n), until every coefficient has converged.
            base = obj;
            if step == 2, base = obj.gp(obj); end
            p = obj;
            if first == 0, p = obj.lifted(1); end
            c = 1.0;
            y = p;
            for n = 1:300
                c = c * ratio(n);
                p = base.gp(p);
                term = p * c;
                y = y + term;
                if all(enorm(term.Coefficients) <= 1e-3 * eps * enorm(y.Coefficients))
                    return;
                end
            end
            error('nuga:ArithmeticError', 'The power series did not converge.');
        end
    end

    methods (Static, Hidden)
        function [x, y] = pair(x, y)
            %PAIR Both operands as jets with the same truncation. At least one of them is a jet.
            jet = @(v) isa(v, 'nuga.calculus.MultivectorJet') || isa(v, 'nuga.calculus.ScalarJet');
            if isa(x, 'nuga.calculus.ScalarJet'), x = nuga.calculus.MultivectorJet.fromScalarJet(y.Algebra, x); end
            if isa(y, 'nuga.calculus.ScalarJet'), y = nuga.calculus.MultivectorJet.fromScalarJet(x.Algebra, y); end
            if ~jet(y)
                y = nuga.calculus.MultivectorJet.lift(y, x);
            elseif ~jet(x)
                x = nuga.calculus.MultivectorJet.lift(x, y);
            elseif x.Truncation ~= y.Truncation
                t = nuga.calculus.Truncation.common(x.Truncation, y.Truncation);
                x = x.embedded(t);
                y = y.embedded(t);
            end
        end
    end
end
