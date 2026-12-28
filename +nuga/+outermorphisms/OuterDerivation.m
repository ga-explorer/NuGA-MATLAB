classdef OuterDerivation < handle
    %OUTERDERIVATION The extension D(a ^ b) = D(a) ^ b + a ^ D(b) of a linear operator x -> D x.
    %   D = nuga.outermorphisms.OuterDerivation(space, matrix)
    %   D = nuga.outermorphisms.OuterDerivation.fromBivector(bivector)
    %
    %     D.exp(t)               the nuga.outermorphisms.OperatorOutermorphism that moves every object by the time t
    %     magnusExp, magnusExpOfSamples (static)   the flow of a derivation that depends on the time
    %     mapVector mapBivector mapMultivector rateOf compoundMatrix
    %     commutator trace symmetricPart skewBivector generatesIsometries toOutermorphism
    %     D + E, D - E, -D, c * D, D / c
    %
    %   It is the velocity of a flow: if vectors move by x' = D x, every blade, bivector and multivector X moves by X' = D(X).
    %   The object cannot be changed.
    %
    %   Example
    %     s = nuga.EuclideanQuadraticSpace.euclidean(2);
    %     D = nuga.outermorphisms.OuterDerivation(s, [0 1; 0 0]);
    %     D.exp(2).Matrix        % the shear [1 2; 0 1]
    %
    %   See also nuga.outermorphisms.OperatorOutermorphism, nuga.calculus.SubspaceTangent.

    properties (SetAccess = private)
        Space
        Matrix          % the n x n matrix D
    end

    properties (Access = private)
        Operator
    end

    methods
        function obj = OuterDerivation(space, matrix)
            %OUTERDERIVATION OuterDerivation(space, matrix).
            if nargin == 0, return; end
            obj.Operator = nuga.outermorphisms.OperatorOutermorphism(space, matrix);
            obj.Space = space;
            obj.Matrix = obj.Operator.Matrix;
        end

        function f = toOutermorphism(obj)
            %TOOUTERMORPHISM The outermorphism of the same operator. It has the same effect on vectors but not on other objects.
            f = obj.Operator;
        end

        % -------------------------------------------------------- maps of objects

        function y = mapVector(obj, x)
            %MAPVECTOR D x.
            y = obj.Matrix * nuga.kernels.Utils.asVector(x, size(obj.Matrix, 2));
        end

        function b = mapBivector(obj, bivector)
            %MAPBIVECTOR The bivector with the coefficients D C + C D.'.
            obj.check(bivector.BaseSpace);
            X = obj.Matrix * bivector.CoefficientsMatrix;
            b = obj.Space.bivectorFromCoefficientsMatrix(X - X.');
        end

        function Y = mapMultivector(obj, X)
            %MAPMULTIVECTOR The derivation of the columns of a multivector of GeometricAlgebra.fromSpace(Space).
            nuga.algebra.Convert.checkMetric(X, obj.Space);
            [blades, source, factors] = obj.replacements(X.Blades);
            Y = nuga.algebra.Multivector(nuga.algebra.GeometricAlgebra.fromSpace(obj.Space), blades, factors .* X.Values(source, :));
        end

        function t = rateOf(obj, subspace)
            %RATEOF A blade with its rate D(B), as a nuga.calculus.SubspaceTangent with one direction.
            %   The derivation of a blade is not a blade in general, so the rate consists of the relative rate of the weight and
            %   the motion of the basis.
            obj.check(subspace.BaseSpace);
            Q = subspace.BasisMatrix;
            X = obj.Matrix * Q;
            inside = Q.' * X;
            t = nuga.calculus.SubspaceTangent(subspace, trace(inside), X - Q * inside);
        end

        function C = compoundMatrix(obj, grade)
            %COMPOUNDMATRIX The matrix of the derivation on k-vectors. The basis blades are in the order of ascending bit masks.
            n = size(obj.Matrix, 1);
            if grade < 0, error('nuga:ValueError', 'The grade must not be negative.'); end
            if grade > n, C = zeros(0); return; end
            count = round(prod((n - grade + 1:n) ./ (1:grade)));
            if count ^ 2 > nuga.outermorphisms.Outermorphism.MAX_COMPOUND_ENTRIES
                error('nuga:ValueError', 'The compound matrix is too large.');
            end
            blades = nuga.algebra.Basis.bladesOfGrade(n, grade);
            [images, column, factors] = obj.replacements(blades);
            [~, row] = ismember(images, blades);
            C = zeros(count);
            if ~isempty(row), C = accumarray([row(:), column(:)], factors(:), [count, count]); end
        end

        % ------------------------------------------------------------- operations

        function f = exp(obj, time)
            %EXP The flow exp(t D), which moves every object by the time t (default 1).
            if nargin < 2, time = 1.0; end
            E = @nuga.kernels.Linalg.matrixExponential;
            f = nuga.outermorphisms.OperatorOutermorphism(obj.Space, E(time * obj.Matrix), E(-time * obj.Matrix));
        end

        function d = commutator(obj, other)
            %COMMUTATOR The derivation D E - E D.
            obj.check(other.Space);
            d = obj.with(obj.Matrix * other.Matrix - other.Matrix * obj.Matrix);
        end

        function d = plus(a, b), a.check(b.Space); d = a.with(a.Matrix + b.Matrix); end
        function d = minus(a, b), a.check(b.Space); d = a.with(a.Matrix - b.Matrix); end
        function d = uminus(a), d = a.with(-a.Matrix); end
        function d = mrdivide(a, s), d = a.with(a.Matrix / s); end

        function d = mtimes(a, s)
            %MTIMES The product with a number.
            if isnumeric(a), [a, s] = deal(s, a); end
            if ~isnumeric(s) || ~isscalar(s), error('nuga:TypeError', 'A derivation can only be multiplied by a number.'); end
            d = a.with(a.Matrix * s);
        end

        % ------------------------------------------------------------- properties

        function t = trace(obj)
            %TRACE The relative rate of the volume, D(I) = trace(D) I.
            t = trace(obj.Matrix);
        end

        function d = symmetricPart(obj)
            %SYMMETRICPART The self-adjoint part, which changes lengths and angles (the rate of strain).
            %   The metric must not be degenerate.
            d = obj.with(obj.Operator.symmetricPart().Matrix);
        end

        function b = skewBivector(obj)
            %SKEWBIVECTOR The bivector of the skew-adjoint part, which is the angular velocity.
            %   The metric must not be degenerate.
            b = obj.Operator.skewBivector();
        end

        function tf = generatesIsometries(obj)
            %GENERATESISOMETRIES True if the flow keeps all inner products.
            tf = obj.Operator.isSkewAdjoint();
        end

        function s = toString(obj)
            %TOSTRING The class and the dimension of the space.
            s = sprintf('nuga.outermorphisms.OuterDerivation(%s(%d))', class(obj.Space), size(obj.Matrix, 1));
        end

        function disp(obj)
            %DISP The text of toString and the matrix.
            if ~isscalar(obj) || isempty(obj.Space), fprintf('  %s array or object without data\n', class(obj)); return; end
            fprintf('  %s\n', obj.toString());
            disp(obj.Matrix);
        end
    end

    methods (Static)
        function d = fromMatrix(space, matrix)
            %FROMMATRIX The derivation with a given matrix D.
            d = nuga.outermorphisms.OuterDerivation(space, matrix);
        end

        function d = fromBivector(bivector)
            %FROMBIVECTOR The derivation x -> B.x of a bivector. Its flow is the rotation exp(t B).
            d = nuga.outermorphisms.OuterDerivation(bivector.BaseSpace, bivector.GeneratorMatrix);
        end

        function f = magnusExp(derivation, start, stop, steps)
            %MAGNUSEXP The flow from one time to another of a derivation that depends on the time.
            %   f = nuga.outermorphisms.OuterDerivation.magnusExp(@(t) derivation, start, stop, steps)
            %
            %   Objects that move by X' = D(t)(X) have the value f(X) at the end. Each step uses the Magnus expansion of fourth order:
            %   D at two times and one commutator. The error falls with the fourth power of the number of steps (default 1). If all
            %   D(t) generate isometries, the result is an isometry for any number of steps.
            if nargin < 4, steps = 1; end
            if ~(steps >= 1), error('nuga:ValueError', 'Expected at least one step.'); end
            f = nuga.outermorphisms.OuterDerivation.magnus(derivation, linspace(start, stop, steps + 1));
        end

        function f = magnusExpOfSamples(times, derivations)
            %MAGNUSEXPOFSAMPLES magnusExp from the first to the last time, for a derivation that is known at these times.
            %   f = nuga.outermorphisms.OuterDerivation.magnusExpOfSamples(times, {d1, d2, ...})
            %
            %   Between the samples it is a cubic polynomial through the four nearest ones, so the error falls with the fourth power of
            %   their distance. The times must increase.
            t = double(times(:).'); n = numel(t);
            if n < 2 || numel(derivations) ~= n || ~all(diff(t) > 0)
                error('nuga:ValueError', 'Expected at least two samples with increasing times.');
            end
            cellfun(@(d) derivations{1}.check(d.Space), derivations);
            f = nuga.outermorphisms.OuterDerivation.magnus(@interpolated, t);
            function d = interpolated(time)
                count = min(4, n);
                first = min(max(sum(t < time) - 1, 1), n - count + 1);
                nodes = first:first + count - 1;
                matrix = 0;
                for i = nodes
                    others = t(nodes(nodes ~= i));
                    matrix = matrix + prod((time - others) ./ (t(i) - others)) * derivations{i}.Matrix;
                end
                d = nuga.outermorphisms.OuterDerivation(derivations{1}.Space, matrix);
            end
        end
    end

    methods (Access = private)
        function d = with(obj, matrix), d = nuga.outermorphisms.OuterDerivation(obj.Space, matrix); end

        function check(obj, space)
            if ~nuga.outermorphisms.Outermorphism.sameMetric(obj.Space, space)
                error('nuga:ValueError', 'The object must belong to the space of the derivation.');
            end
        end

        function [images, source, factors] = replacements(obj, blades)
            %REPLACEMENTS The terms of the derivation of basis blades: the blade, the number of its source and the coefficient.
            blades = blades(:);
            parts = {zeros(0, 1, 'uint64'), zeros(0, 1), zeros(0, 1)};
            for j = 1:size(obj.Matrix, 1)
                k = find(bitget(blades, j));
                % The vector j is replaced by its image. The parts of the image along the other vectors of the blade vanish.
                rest = bitset(blades(k), j, 0);
                for i = reshape(find(obj.Matrix(:, j)), 1, [])
                    free = ~bitget(rest, i);
                    between = bitshift(uint64(1), max(i, j) - 1) - bitshift(uint64(1), min(i, j) - 1);
                    swaps = nuga.algebra.Basis.gradeOf(bitand(rest(free), between));
                    parts(end + 1, :) = {bitset(rest(free), i, 1), k(free), obj.Matrix(i, j) * (-1) .^ double(swaps(:))}; %#ok<AGROW>
                end
            end
            images = vertcat(parts{:, 1}); source = vertcat(parts{:, 2}); factors = vertcat(parts{:, 3});
        end
    end

    methods (Static, Access = private)
        function f = magnus(derivation, times)
            E = @nuga.kernels.Linalg.matrixExponential;
            result = []; inverse = [];
            for k = 1:numel(times) - 1
                h = times(k + 1) - times(k); middle = 0.5 * (times(k) + times(k + 1));
                first = derivation(middle - h * sqrt(3) / 6); A = first.Matrix;
                second = derivation(middle + h * sqrt(3) / 6); B = second.Matrix;
                exponent = 0.5 * h * (A + B) + sqrt(3) / 12 * h ^ 2 * (B * A - A * B);
                if k == 1
                    result = E(exponent); inverse = E(-exponent);
                else
                    result = E(exponent) * result; inverse = inverse * E(-exponent);
                end
            end
            f = nuga.outermorphisms.OperatorOutermorphism(first.Space, result, inverse);
        end
    end
end
