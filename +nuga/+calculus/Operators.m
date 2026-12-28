classdef Operators
    %OPERATORS Derivatives of functions of multivectors.
    %   The definitions are those of Hestenes and Sobczyk, "Clifford Algebra to Geometric Calculus", chapter 2, and of
    %   Hitzer, "Multivector Differential Calculus" (2002). A * B below is the scalar part of A B.
    %
    %   The functions f given to these methods must work on nuga.calculus.MultivectorJet arguments. Any function written
    %   with the methods and operators of multivectors does. This includes the derivatives of this class, because their point can
    %   carry derivatives: D.curl(@(y) D.curl(f, y), x) with D = nuga.calculus.Operators is an exact second derivative.
    %
    %     differential valueAndDifferential higherDifferential mixedDifferential secondDifferential
    %     derivative vectorDerivative gradient divergence curl laplacian adjoint simplicialDerivative jacobian
    %     basisAndReciprocals
    %
    %   Options of the derivatives, as name-value pairs
    %     'Grades'    the grades of the variable (default: all)
    %     'Within'    a blade; the variable stays in its subspace
    %     'N'         the dimension, for an algebra without a fixed one
    %     'Pairing'   'metric' (default) or 'euclidean': the metric that gives the reciprocal vectors. A degenerate metric
    %                 has none, which is an error; 'euclidean' then works. All products still use the metric of the algebra.
    %     'Side'      'left' (default) or 'right', only for derivative: the side of the reciprocal blades
    %
    %   Example
    %     ga = nuga.algebra.GeometricAlgebra.euclidean(3);
    %     nuga.calculus.Operators.gradient(@(x) norm(x), ga.vector(1, 2, 2))     % x / |x|
    %
    %   See also nuga.calculus.MultivectorJet, nuga.calculus.SpaceOperators, nuga.calculus.VectorManifold.

    properties (Constant, Hidden)
        MAX_BLADES = 2 ^ 14
    end

    methods (Static)
        % ---------------------------------------------------------------- differentials

        function d = differential(f, x, a)
            %DIFFERENTIAL A * df(X), the derivative of f at X in the direction A.
            %   For a function of several multivectors, x and a are cell arrays of the same length.
            [~, d] = nuga.calculus.Operators.valueAndDifferential(f, x, a);
        end

        function [y, d] = valueAndDifferential(f, x, a)
            %VALUEANDDIFFERENTIAL f(X) and A * df(X) from one evaluation of f.
            r = nuga.calculus.Operators.along(f, x, a, 1);
            y = r.derivative(0);
            d = r.derivative(1);
        end

        function d = higherDifferential(f, x, a, order)
            %HIGHERDIFFERENTIAL (A * d)^order f(X), the derivative of the given order along one direction.
            r = nuga.calculus.Operators.along(f, x, a, order);
            d = r.derivative(order);
        end

        function d = mixedDifferential(f, x, directions)
            %MIXEDDIFFERENTIAL A_1*d A_2*d ... f(X) for the columns A_i of directions (or a cell array).
            r = numel(directions);
            if ~iscell(directions), r = directions.Count; end
            t = nuga.calculus.Truncation.multilinear(r);
            y = nuga.calculus.Evaluation(f, t, {x}, {{2 .^ (0:r - 1), directions}});
            d = y.derivative(t.Size - 1);
        end

        function d = secondDifferential(f, x, a, b)
            %SECONDDIFFERENTIAL B*d A*d f(X). It is symmetric in A and B.
            d = nuga.calculus.Operators.mixedDifferential(f, x, {a, b});
        end

        % ------------------------------------------------------- the multivector derivative

        function [low, up] = basisAndReciprocals(algebra, n, varargin)
            %BASISANDRECIPROCALS The basis blades a_J of the space of a multivector variable and their reciprocal blades a^J.
            %   a^J * a_K is 1 for J = K and 0 otherwise. Both results have one column for each blade.
            o = nuga.calculus.Operators.options(varargin);
            [frame, reciprocal] = nuga.calculus.Operators.frames(algebra, n, o);
            ks = nuga.calculus.Operators.gradeList(size(frame, 2), o.Grades);
            [low, up] = nuga.calculus.Operators.bladePairs(algebra, n, ks, frame, reciprocal);
        end

        function d = derivative(f, x, varargin)
            %DERIVATIVE The multivector derivative df(X), the sum of a^J (a_J * df).
            %   The result depends on the space that X can vary in, by default the whole algebra.
            o = nuga.calculus.Operators.options(varargin);
            if ~any(strcmp(o.Side, {'left', 'right'}))
                error('nuga:ValueError', 'Side must be ''left'' or ''right''.');
            end
            [up, slopes] = nuga.calculus.Operators.slopes(f, x, o);
            product = @gp;
            if strcmp(o.Side, 'right'), product = @(u, s) gp(s, u); end
            d = nuga.calculus.Operators.contract(product, up, slopes);
        end

        function d = vectorDerivative(f, x, varargin)
            %VECTORDERIVATIVE df(x) for a vector variable.
            %   The option 'Part' is 'full' (default), 'inner' for the divergence or 'outer' for the curl.
            o = nuga.calculus.Operators.options(varargin);
            product = nuga.calculus.Operators.partProduct(o.Part);
            nuga.calculus.Operators.checkVector(x);
            o.Grades = 1;
            [up, slopes] = nuga.calculus.Operators.slopes(f, x, o);
            d = nuga.calculus.Operators.contract(product, up, slopes);
        end

        function d = gradient(f, x, varargin)
            %GRADIENT The derivative of a function with real values and a vector variable.
            d = nuga.calculus.Operators.vectorDerivative(f, x, varargin{:});
        end

        function d = divergence(f, x, varargin)
            %DIVERGENCE The inner part of the vector derivative, by the left contraction. It lowers every grade by one.
            d = nuga.calculus.Operators.vectorDerivative(f, x, varargin{:}, 'Part', 'inner');
        end

        function d = curl(f, x, varargin)
            %CURL The outer part of the vector derivative. It raises every grade by one.
            d = nuga.calculus.Operators.vectorDerivative(f, x, varargin{:}, 'Part', 'outer');
        end

        function d = laplacian(f, x, varargin)
            %LAPLACIAN The square of the vector derivative. It keeps the grades of f.
            o = nuga.calculus.Operators.options(varargin);
            nuga.calculus.Operators.checkVector(x);
            n = nuga.calculus.Operators.dimension(x, o.N);
            [frame, reciprocal] = nuga.calculus.Operators.frames(x.Algebra, n, o);
            % d^2 is the sum of g^ij a_i.d a_j.d. In the eigenvectors of g^ij only second derivatives along one direction are left.
            G = nuga.calculus.Operators.gram(x.Algebra, reciprocal, o.Pairing);
            [V, w] = eig(0.5 * (G + G.'), 'vector');
            directions = x.Algebra.vectors(frame * V);
            d = 0;
            for i = 1:numel(w)
                d = nuga.calculus.Operators.higherDifferential(f, x, directions.column(i), 2) * w(i) + d;
            end
        end

        function d = adjoint(f, x, b, varargin)
            %ADJOINT The adjoint F'(B) = df * B of the differential, for which B * F(A) = F'(B) * A.
            o = nuga.calculus.Operators.options(varargin);
            [up, slopes] = nuga.calculus.Operators.slopes(f, x, o);
            d = nuga.calculus.Operators.contract(@(u, s) u * sp(s, b), up, slopes);
        end

        function d = simplicialDerivative(f, vectors, varargin)
            %SIMPLICIALDERIVATIVE (1/r!) d_r ^ ... ^ d_1 f(a_1, ..., a_r) of a function of r vectors (a cell array).
            %   For f = L(a_1 ^ ... ^ a_r) with a linear L, this is the derivative of L by an r-vector. The cost grows as n^r.
            o = nuga.calculus.Operators.options(varargin);
            r = numel(vectors);
            if r == 0
                error('nuga:ValueError', 'The function needs at least one vector.');
            end
            ga = vectors{1}.Algebra;
            n = nuga.calculus.Operators.dimension(vectors{1}, o.N);
            o.Grades = 1;
            [low, up] = nuga.calculus.Operators.summationBasis(ga, n, o, r);
            t = nuga.calculus.Truncation.multilinear(r);
            d = ga.zero();
            for index = nuga.calculus.Operators.arrangements(n, r).'
                % Equal indices are left out, because the outer product of equal reciprocal vectors is zero.
                terms = arrayfun(@(i) {2 ^ (i - 1), low.column(index(i))}, 1:r, 'UniformOutput', false);
                y = nuga.calculus.Evaluation(f, t, vectors, terms);
                blade = ga.scalar(1);
                for i = 1:r, blade = op(up.column(index(i)), blade); end
                d = blade * y.derivative(t.Size - 1) + d;
            end
            d = d / factorial(r);
        end

        function [M, outputBlades, inputBlades] = jacobian(f, x, varargin)
            %JACOBIAN The matrix of the differential in the basis blades. It exists for every metric.
            %   M(i, j) is the coefficient of the blade outputBlades(i) in the derivative along inputBlades(j). Blades are bit
            %   masks; see nuga.algebra.Basis.indicesOf. The option 'OutputGrades' keeps only these grades of the result.
            if isa(x, 'nuga.calculus.MultivectorJet')
                error('nuga:TypeError', 'The Jacobian matrix has numbers without derivatives. Use differential inside of other derivatives.');
            end
            o = nuga.calculus.Operators.options(varargin);
            n = nuga.calculus.Operators.dimension(x, o.N);
            blades = @(g) nuga.calculus.Operators.bladesOf(n, nuga.calculus.Operators.gradeList(n, g));
            inputBlades = blades(o.Grades);
            outputBlades = blades(o.OutputGrades);
            if numel(inputBlades) > nuga.calculus.Operators.MAX_BLADES
                error('nuga:ValueError', 'The variable has more than %d components; restrict its grades.', nuga.calculus.Operators.MAX_BLADES);
            end
            columns = nuga.calculus.Operators.directional(f, x, nuga.algebra.Multivector.basisBlades(x.Algebra, inputBlades));
            [found, row] = ismember(columns.Blades, outputBlades);
            if isempty(o.OutputGrades) && ~all(found)
                error('nuga:ValueError', 'The result has a blade outside dimension %d.', n);
            end
            M = zeros(numel(outputBlades), numel(inputBlades));
            M(row(found), :) = columns.Values(found, :);
        end
    end

    methods (Static, Hidden)
        function o = options(list)
            %OPTIONS The name-value pairs as a struct.
            o = struct('Grades', [], 'Within', [], 'N', [], 'Pairing', 'metric', 'Side', 'left', 'Part', 'full', 'OutputGrades', []);
            for k = 1:2:numel(list)
                if ~isfield(o, list{k})
                    error('nuga:ValueError', 'Unknown option %s.', list{k});
                end
                o.(list{k}) = list{k + 1};
            end
        end

        function r = along(f, x, a, order)
            %ALONG f on the line X + t A, or with several arguments, as a nuga.calculus.Evaluation.
            if ~iscell(x), x = {x}; a = {a}; end
            if numel(x) ~= numel(a)
                error('nuga:ValueError', 'Each argument needs a direction.');
            end
            if isempty(x)
                error('nuga:ValueError', 'The function needs at least one argument.');
            end
            terms = cell(1, numel(x));
            if order > 0, terms = cellfun(@(d) {1, {d}}, a, 'UniformOutput', false); end
            r = nuga.calculus.Evaluation(f, nuga.calculus.Truncation.taylor(order), x, terms);
        end

        function d = derivativeOf(r, k)
            %DERIVATIVEOF Derivative k of the result of a function; zero if the function returned a constant.
            if isa(r, 'nuga.calculus.MultivectorJet') || isa(r, 'nuga.calculus.ScalarJet')
                d = r.derivative(k);
            elseif iscell(r)
                d = cellfun(@(x) nuga.calculus.Operators.derivativeOf(x, k), r, 'UniformOutput', false);
            elseif isa(r, 'nuga.algebra.Multivector')
                d = r * 0;
            elseif isnumeric(r)
                d = 0;
            else
                error('nuga:TypeError', 'The function returned a %s, which has no derivative.', class(r));
            end
        end

        function d = directional(f, x, directions)
            %DIRECTIONAL The derivatives of f along the columns of directions, from one evaluation.
            %   They are one multivector with several columns, or a cell array if the results carry other derivatives.
            m = directions.Count;
            if m == 0
                d = directions;
                return;
            end
            r = nuga.calculus.Evaluation(f, nuga.calculus.Truncation.directions(m), {x}, {{1:m, directions}});
            d = arrayfun(@(k) nuga.calculus.MultivectorJet.fromNumber(x.Algebra, r.derivative(k)), 1:m, 'UniformOutput', false);
            if ~any(cellfun(@(v) isa(v, 'nuga.calculus.MultivectorJet'), d)), d = nuga.algebra.Multivector.stack(d); end
        end

        function d = contract(product, up, slopes)
            %CONTRACT The sum of product(up.column(i), slope i).
            if ~iscell(slopes)
                d = nuga.calculus.Operators.total(product(up, slopes));
                return;
            end
            d = up.Algebra.zero();
            for i = 1:numel(slopes)
                d = product(up.column(i), slopes{i}) + d;
            end
        end

        function [up, d] = slopes(f, x, o)
            %SLOPES The reciprocal blades and the derivatives of f along the basis blades.
            n = nuga.calculus.Operators.dimension(x, o.N);
            [low, up] = nuga.calculus.Operators.summationBasis(x.Algebra, n, o, 1);
            d = nuga.calculus.Operators.directional(f, x, low);
        end

        function y = total(x)
            %TOTAL The sum of the columns.
            y = x.make(x.Blades, sum(x.Values, 2));
        end

        function checkVector(x)
            %CHECKVECTOR Error unless x is a vector.
            if ~x.isKVector(1)
                error('nuga:ValueError', 'x must be a vector.');
            end
        end

        function f = partProduct(part)
            %PARTPRODUCT The product for one part of the vector derivative.
            switch part
                case 'full', f = @gp;
                case 'inner', f = @lcp;
                case 'outer', f = @op;
                otherwise, error('nuga:ValueError', 'Part must be ''full'', ''inner'' or ''outer''.');
            end
        end

        function n = dimension(x, n)
            %DIMENSION The dimension of the space of the variable.
            d = x.Algebra.Dimension;
            if isempty(n), n = d; end
            if isinf(n)
                error('nuga:ValueError', 'The algebra has no fixed dimension; pass the option N.');
            end
            if n > d || x.SpanDimension > n
                error('nuga:ValueError', 'The dimension %d does not fit the multivector and its algebra.', n);
            end
        end

        function G = gram(algebra, frame, pairing)
            %GRAM The inner products of the columns of a frame.
            switch pairing
                case 'euclidean', G = frame.' * frame;
                case 'metric', G = frame.' * algebra.metricMatrix(size(frame, 1)) * frame;
                otherwise, error('nuga:ValueError', 'Pairing must be ''metric'' or ''euclidean''.');
            end
        end

        function [frame, reciprocal] = frames(algebra, n, o)
            %FRAMES Vectors and their reciprocal vectors, as columns.
            frame = eye(n);
            if ~isempty(o.Within)
                [~, frame] = nuga.algebra.Convert.bladeFactors(o.Within);
                frame = [frame; zeros(n - size(frame, 1), size(frame, 2))];
            end
            reciprocal = frame;
            G = nuga.calculus.Operators.gram(algebra, frame, o.Pairing);
            if isempty(G), return; end
            s = svd(G);
            if ~(s(end) > 1e-12 * s(1))
                error('nuga:ValueError', ['The derivative needs reciprocal vectors, which a degenerate metric does not have. ', ...
                    'Use differential or jacobian, or the option ''Pairing'', ''euclidean''.']);
            end
            reciprocal = (G \ frame.').';
        end

        function ks = gradeList(d, grades)
            %GRADELIST The grades of a variable in ascending order.
            ks = unique(reshape(grades, 1, []));
            if isempty(grades), ks = 0:d; end
        end

        function b = bladesOf(n, ks)
            %BLADESOF The bit masks of all basis blades of the given grades. Those of one grade are in the order of their index lists.
            b = zeros(0, 1, 'uint64');
            for k = ks
                index = nuga.calculus.Operators.combinations(n, k);
                b = [b; uint64(sum(2 .^ (index - 1), 2))]; %#ok<AGROW>
            end
        end

        function c = combinations(n, k)
            %COMBINATIONS The lists of k different indices up to n, one in each row.
            if k == 0
                c = zeros(1, 0);
            elseif k > n
                c = zeros(0, k);
            elseif n == 1
                c = 1;
            else
                c = nchoosek(1:n, k);
            end
        end

        function a = arrangements(n, r)
            %ARRANGEMENTS All lists of r different indices up to n in any order, one in each row.
            a = zeros(1, 0);
            for k = 1:r
                [i, row] = ndgrid(1:n, 1:size(a, 1));
                a = [a(row(:), :), i(:)];
                a = a(all(a(:, 1:k - 1) ~= a(:, k), 2), :);
            end
        end

        function [low, up] = summationBasis(algebra, n, o, products)
            %SUMMATIONBASIS Basis blades and reciprocal blades for a sum that does not depend on the choice of the basis.
            %   If the metric is not diagonal and nearly degenerate, the reciprocal vectors are nearly parallel, and their outer
            %   products lose digits. An orthogonal frame avoids this. products is the number of reciprocal blades that the sum
            %   multiplies.
            [frame, reciprocal] = nuga.calculus.Operators.frames(algebra, n, o);
            ks = nuga.calculus.Operators.gradeList(size(frame, 2), o.Grades);
            if max([ks, 0]) * products > 1
                G = nuga.calculus.Operators.gram(algebra, frame, o.Pairing);
                if ~isdiag(G)
                    [V, w] = eig(0.5 * (G + G.'), 'vector');
                    frame = frame * V;
                    reciprocal = frame ./ w.';
                end
            end
            [low, up] = nuga.calculus.Operators.bladePairs(algebra, n, ks, frame, reciprocal);
        end

        function [low, up] = bladePairs(algebra, n, ks, frame, reciprocal)
            %BLADEPAIRS The outer products of k vectors of a frame and of the reciprocal frame in reverse order.
            if any(ks > n | ks < 0)
                error('nuga:ValueError', 'There is no grade %d in dimension %d.', max(ks), n);
            end
            d = size(frame, 2);
            lower = algebra.vectors(frame);
            upper = algebra.vectors(reciprocal);
            lows = cell(1, numel(ks));
            ups = lows;
            count = 0;
            for m = 1:numel(ks)
                index = nuga.calculus.Operators.combinations(d, ks(m));
                count = count + size(index, 1);
                if count > nuga.calculus.Operators.MAX_BLADES
                    error('nuga:ValueError', 'The variable has more than %d components; restrict its grades.', nuga.calculus.Operators.MAX_BLADES);
                end
                lows{m} = algebra.scalar(ones(1, size(index, 1)));
                ups{m} = lows{m};
                for i = 1:ks(m)
                    lows{m} = op(lows{m}, lower.column(index(:, i)));
                    ups{m} = op(upper.column(index(:, i)), ups{m});
                end
            end
            low = nuga.algebra.Multivector.stack(lows);
            up = nuga.algebra.Multivector.stack(ups);
        end
    end
end
