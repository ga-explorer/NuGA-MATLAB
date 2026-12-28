classdef BilinearForm < handle
    %BILINEARFORM A number b(x, y) = x' B y for two vectors, linear in both, such as an inertia, a stiffness, a weight or a power.
    %   b = nuga.forms.BilinearForm(space, B)
    %
    %   A form belongs to a space, but its values do not depend on the metric. So it works in every space, including the degenerate
    %   ones of PGA. The metric matters only for the conversions to operators and bivectors, and for the principal axes. The object
    %   cannot be changed.
    %
    %   Factories (static)
    %     fromMatrix fromMetric fromOperator fromBivector
    %   Values
    %     b.evaluate(x, y)       x and y can have several columns; the result then has all pairs
    %     quadratic evaluateBlades compoundMatrix
    %   Parts and tests
    %     transpose symmetricPart skewPart signature radical orthogonalComplement
    %     isSymmetric isSkew isPositiveDefinite isPositiveSemidefinite isIndefinite
    %   Maps and conversions
    %     pullBack toOperator toBivector toQuadraticSpace
    %   Principal axes
    %     principalAxes nearestPositive
    %   Arithmetic
    %     b + c, b - c, -b, s * b, b / s, b.'
    %
    %   Example
    %     s = nuga.EuclideanQuadraticSpace.euclidean(2);
    %     stiffness = nuga.forms.BilinearForm(s, [2 -1; -1 2]);
    %     mass = nuga.forms.BilinearForm(s, diag([1 1]));
    %     modes = stiffness.principalAxes(mass);
    %     sqrt(modes.Values).'      % the angular frequencies 1 and 1.7321
    %
    %   See also nuga.forms.PrincipalAxes, nuga.outermorphisms.OperatorOutermorphism.

    properties (SetAccess = private)
        Space
        Matrix          % the matrix B with the numbers b(e_i, e_j)
    end

    properties (Dependent)
        Rank            % the rank of B, which does not depend on the units of the coordinates
        IsDegenerate    % true if there is a vector x ~= 0 with b(x, y) = 0 for all y
    end

    properties (Access = private, Transient)
        FactorsCache = []
        SignatureCache = []
    end

    methods
        function obj = BilinearForm(space, matrix)
            %BILINEARFORM BilinearForm(space, matrix).
            if nargin == 0, return; end
            B = full(double(matrix));
            if ~isequal(size(B), [1 1] * space.Dimensions) || ~all(isfinite(B(:)))
                error('nuga:ValueError', 'Expected a finite square matrix of the dimension of the space.');
            end
            obj.Space = space;
            obj.Matrix = B;
        end

        % ----------------------------------------------------------------- values

        function v = evaluate(obj, x, y)
            %EVALUATE The number b(x, y), or the matrix of all b(x_i, y_j) for the columns of two matrices.
            %   Without y both arguments are the same.
            x = obj.columnsOf(x);
            if nargin < 3, y = x; else, y = obj.columnsOf(y); end
            v = x.' * obj.Matrix * y;
        end

        function v = quadratic(obj, x)
            %QUADRATIC The number b(x, x) for each column of x, as a row. Only the symmetric part contributes.
            x = obj.columnsOf(x);
            v = sum(x .* (obj.Matrix * x), 1);
        end

        function v = evaluateBlades(obj, x, y)
            %EVALUATEBLADES The extension to blades of the same grade: the determinant of the numbers b(x_i, y_j).
            %   The blades are x_1 ^ ... ^ x_k and y_1 ^ ... ^ y_k. The value is 0 for different grades. For the metric it is the scalar
            %   product with the reverse, so the value of two equal blades is the square of their volume.
            obj.check(x.BaseSpace); obj.check(y.BaseSpace);
            v = 0;
            if x.Grade ~= y.Grade, return; end
            v = x.Weight * y.Weight;
            if x.Grade > 0, v = v * det(x.BasisMatrix.' * obj.Matrix * y.BasisMatrix); end
        end

        function C = compoundMatrix(obj, grade)
            %COMPOUNDMATRIX The matrix of evaluateBlades for the basis blades of a grade, in the order of ascending bit masks.
            C = nuga.outermorphisms.OperatorOutermorphism(obj.Space, obj.Matrix).compoundMatrix(grade);
        end

        % ------------------------------------------------------------- arithmetic

        function c = plus(a, b), a.check(b.Space); c = a.with(a.Matrix + b.Matrix); end
        function c = minus(a, b), a.check(b.Space); c = a.with(a.Matrix - b.Matrix); end
        function c = uminus(a), c = a.with(-a.Matrix); end
        function c = mrdivide(a, s), c = a.with(a.Matrix / s); end

        function c = mtimes(a, s)
            %MTIMES The product with a number.
            if isnumeric(a), [a, s] = deal(s, a); end
            if ~isnumeric(s) || ~isscalar(s), error('nuga:TypeError', 'A form can only be multiplied by a number.'); end
            c = a.with(a.Matrix * s);
        end

        % --------------------------------------------------------- parts and tests

        function c = transpose(obj)
            %TRANSPOSE The form b(y, x), also b.'.
            c = obj.with(obj.Matrix.');
        end

        function c = symmetricPart(obj)
            %SYMMETRICPART The form (b(x, y) + b(y, x)) / 2.
            c = obj.with(0.5 * (obj.Matrix + obj.Matrix.'));
        end

        function c = skewPart(obj)
            %SKEWPART The form (b(x, y) - b(y, x)) / 2.
            c = obj.with(0.5 * (obj.Matrix - obj.Matrix.'));
        end

        function tf = isSymmetric(obj)
            %ISSYMMETRIC True if b(x, y) = b(y, x).
            tf = obj.isSmall(obj.Matrix - obj.Matrix.');
        end

        function tf = isSkew(obj)
            %ISSKEW True if b(x, x) = 0.
            tf = obj.isSmall(obj.Matrix + obj.Matrix.');
        end

        function r = get.Rank(obj)
            [~, s] = obj.factors();
            r = sum(s > obj.Space.Tolerances.Rank * s(1));
        end

        function tf = get.IsDegenerate(obj), tf = obj.Rank < size(obj.Matrix, 1); end

        function s = radical(obj)
            %RADICAL The subspace of all x with b(y, x) = 0 for all y, with weight 1. It is the scalar 1 if there is none.
            %   radical(b.') is the one of the first argument. Both are equal for symmetric and skew forms.
            [V, ~, d] = obj.factors();
            r = obj.Rank;
            if r == size(obj.Matrix, 1), s = obj.Space.scalar(1.0); return; end
            [Q, ~] = qr(d .* V(:, r + 1:end), 0);
            s = obj.Space.subspace(Q, 1.0, true);
        end

        function s = orthogonalComplement(obj, subspace)
            %ORTHOGONALCOMPLEMENT The subspace of all y with b(x, y) = 0 for all x of a subspace, with weight 1.
            obj.check(subspace.BaseSpace);
            n = size(obj.Matrix, 1);
            rows = [subspace.BasisMatrix.' * obj.Matrix; zeros(n - subspace.Grade, n)];
            s = nuga.outermorphisms.OperatorOutermorphism(obj.Space, rows).kernel();
        end

        function [p, q, r] = signature(obj)
            %SIGNATURE The numbers of positive, negative and zero squares of the symmetric part, the same in every basis.
            %   [p, q, r] = b.signature() or pqr = b.signature() with a row.
            if isempty(obj.SignatureCache)
                S = 0.5 * (obj.Matrix + obj.Matrix.');
                d = nuga.forms.BilinearForm.balance(S);
                e = eig(d .* S .* d.');
                limit = obj.Space.Tolerances.Rank * max(abs(e));
                obj.SignatureCache = [sum(e > limit), sum(e < -limit), sum(abs(e) <= limit)];
            end
            p = obj.SignatureCache;
            if nargout > 1, q = p(2); r = p(3); p = p(1); end
        end

        function tf = isPositiveDefinite(obj)
            %ISPOSITIVEDEFINITE True if b(x, x) > 0 for all x ~= 0.
            s = obj.signature(); tf = s(1) == sum(s);
        end

        function tf = isPositiveSemidefinite(obj)
            %ISPOSITIVESEMIDEFINITE True if b(x, x) >= 0 for all x.
            s = obj.signature(); tf = s(2) == 0;
        end

        function tf = isIndefinite(obj)
            %ISINDEFINITE True if b(x, x) takes both signs.
            s = obj.signature(); tf = s(1) > 0 && s(2) > 0;
        end

        % --------------------------------------------------- maps and conversions

        function c = pullBack(obj, f)
            %PULLBACK The form b(f(x), f(y)) on the input space of a nuga.outermorphisms.Outermorphism.
            obj.check(f.OutputSpace);
            c = nuga.forms.BilinearForm(f.InputSpace, f.Matrix.' * obj.Matrix * f.Matrix);
        end

        function f = toOperator(obj)
            %TOOPERATOR The operator f for which b(x, y) is the inner product of x and f(y). The metric must not be degenerate.
            if obj.Space.IsDegenerate
                error('nuga:ValueError', 'The metric is degenerate, so the form belongs to no operator.');
            end
            f = nuga.outermorphisms.OperatorOutermorphism(obj.Space, double(obj.Space.MetricMatrixInverse) * obj.Matrix);
        end

        function c = toBivector(obj)
            %TOBIVECTOR The bivector C for which the skew part is the inner product of x and C.y. The metric must not be degenerate.
            c = obj.toOperator().skewBivector();
        end

        function s = toQuadraticSpace(obj)
            %TOQUADRATICSPACE The nuga.SylvesterQuadraticSpace with the symmetric part as its metric.
            s = nuga.SylvesterQuadraticSpace.sylvester(0.5 * (obj.Matrix + obj.Matrix.'));
        end

        % --------------------------------------------------------- principal axes

        function a = principalAxes(obj, relativeTo)
            %PRINCIPALAXES The solutions of b(x, v) = lambda m(x, v) for all x, a nuga.forms.PrincipalAxes.
            %   a = b.principalAxes(m). b must be symmetric. m is a second form, symmetric and positive definite, or the metric if it is
            %   not given. For a stiffness b and a mass m, the vectors are the modes of the vibration and sqrt(lambda) are the
            %   angular frequencies.
            if nargin < 2, relativeTo = []; end
            if ~obj.isSymmetric()
                error('nuga:ValueError', 'Only a symmetric form has principal axes. Use symmetricPart.');
            end
            if isempty(relativeTo)
                [to, back] = nuga.outermorphisms.Outermorphism.orthonormalCoordinates(obj.Space);
            else
                obj.check(relativeTo.Space);
                if ~(relativeTo.isSymmetric() && relativeTo.isPositiveDefinite())
                    error('nuga:ValueError', 'The second form must be symmetric and positive definite.');
                end
                M = 0.5 * (relativeTo.Matrix + relativeTo.Matrix.');
                d = 1 ./ sqrt(diag(M));
                S = d .* M .* d.';
                R = chol(0.5 * (S + S.'));
                to = R ./ d.';
                back = d .* (R \ eye(numel(d)));
            end
            A = back.' * obj.Matrix * back;
            [V, D] = eig(0.5 * (A + A.'));
            [values, order] = sort(diag(D)); V = V(:, order);
            a = nuga.forms.PrincipalAxes(obj.Space, values, back * V, V.' * to);
        end

        function c = nearestPositive(obj, lowerLimit, relativeTo)
            %NEARESTPOSITIVE The nearest symmetric form whose principal values are not below a limit (default 0).
            %   c = b.nearestPositive(lowerLimit, relativeTo). The principal values below the limit are raised to it. Distances are those
            %   of the metric or of the second form, as in principalAxes. A form that is not symmetric first loses its skew part.
            if nargin < 2 || isempty(lowerLimit), lowerLimit = 0; end
            if nargin < 3, relativeTo = []; end
            axes = obj.symmetricPart().principalAxes(relativeTo);
            c = axes.toForm(max(axes.Values, lowerLimit));
        end

        function s = toString(obj)
            %TOSTRING The class and the dimension of the space.
            s = sprintf('BilinearForm(%s(%d))', class(obj.Space), size(obj.Matrix, 1));
        end

        function disp(obj)
            %DISP The text of toString and the matrix.
            if ~isscalar(obj) || isempty(obj.Space), fprintf('  %s array or object without data\n', class(obj)); return; end
            fprintf('  %s\n', obj.toString());
            disp(obj.Matrix);
        end
    end

    methods (Static)
        function b = fromMatrix(space, matrix)
            %FROMMATRIX The form x' B y.
            b = nuga.forms.BilinearForm(space, matrix);
        end

        function b = fromMetric(space)
            %FROMMETRIC The inner product of the space.
            b = nuga.forms.BilinearForm(space, space.MetricMatrix);
        end

        function b = fromOperator(f)
            %FROMOPERATOR The inner product of x and f(y) for a nuga.outermorphisms.OperatorOutermorphism.
            %   The form is symmetric if f is self-adjoint.
            b = nuga.forms.BilinearForm(f.InputSpace, f.InputSpace.getMetricWeightedColumnVectors(f.Matrix));
        end

        function b = fromBivector(bivector)
            %FROMBIVECTOR The skew form that is the inner product of x and C.y for a bivector C.
            b = nuga.forms.BilinearForm.fromOperator(nuga.outermorphisms.Outermorphism.fromBivector(bivector));
        end
    end

    methods (Access = private)
        function b = with(obj, matrix), b = nuga.forms.BilinearForm(obj.Space, matrix); end

        function check(obj, space)
            if ~nuga.outermorphisms.Outermorphism.sameMetric(obj.Space, space)
                error('nuga:ValueError', 'The two spaces need the same dimension and the same metric matrix.');
            end
        end

        function x = columnsOf(obj, x)
            %COLUMNSOF Vectors as columns. A single vector can also be a row.
            n = size(obj.Matrix, 1);
            if size(x, 1) ~= n && isrow(x), x = x.'; end
            if size(x, 1) ~= n, error('nuga:ValueError', 'Expected vectors of the length %d.', n); end
            x = double(x);
        end

        function tf = isSmall(obj, difference)
            tf = norm(difference, 'fro') <= obj.Space.Tolerances.Geometric * norm(obj.Matrix, 'fro');
        end

        function [V, s, d] = factors(obj)
            %FACTORS The singular values s and right vectors V of d .* B .* d', where d brings all rows and columns to the size 1.
            if isempty(obj.FactorsCache)
                d = nuga.forms.BilinearForm.balance(obj.Matrix);
                [~, s, V] = nuga.filtering.Support.fullSvd(d .* obj.Matrix .* d.');
                obj.FactorsCache = {V, s, d};
            end
            [V, s, d] = obj.FactorsCache{:};
        end
    end

    methods (Static, Access = private)
        function d = balance(B)
            %BALANCE Powers of two d, so that the largest entries of the rows and columns of d .* B .* d' have about the size 1.
            A = abs(B); d = ones(size(B, 1), 1);
            for k = 1:8
                sizes = max(max(A, [], 1).', max(A, [], 2));
                step = ones(size(sizes)); used = sizes > 0;
                step(used) = 2 .^ round(-0.5 * log2(sizes(used)));
                if all(step == 1), break; end
                A = step .* A .* step.'; d = d .* step;
            end
        end
    end
end
