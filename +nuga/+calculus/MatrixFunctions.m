classdef MatrixFunctions
    %MATRIXFUNCTIONS Derivatives of the matrix functions behind the bivectors and the similitudes.
    %   Rates are arrays n x k x p with one page for each of the p directions.
    %
    %     exponentialRates logarithmRates logarithmDerivative adjugateAndDeterminant pages
    %
    %   Example
    %     L = [0 -1 0; 1 0 -2; 0 2 0];
    %     W = nuga.calculus.MatrixFunctions.exponentialRates(L, [0 1 0; -1 0 0; 0 0 0]);
    %
    %   See also nuga.calculus.BivectorTangent, nuga.calculus.SimilitudeTangent, nuga.calculus.Sensitivity.

    properties (Constant, Hidden)
        % B_k / k! of the series x / (exp(x) - 1)
        BERNOULLI = [1, -1 / 2, 1 / 12, 0, -1 / 720, 0, 1 / 30240, 0, -1 / 1209600, 0, 1 / 47900160, 0, -691 / 1307674368000, 0, ...
            1 / 74724249600, 0, -3617 / 10670622842880000]
    end

    methods (Static)
        function W = exponentialRates(L, rates)
            %EXPONENTIALRATES The integral of exp(s L) C' exp(s L') over s from 0 to 1 for every page C' of rates.
            %   For L = C M with a skew-symmetric C and a symmetric M, the derivative of R = exp(C M) along C' is W M R with
            %   this skew-symmetric integral W. No inverse of M is needed.
            if isempty(L), W = rates; return; end
            steps = nuga.calculus.MatrixFunctions.halvings(L, 0.5);
            h = 2 ^ -steps;
            step = L * h;
            first = expm(step);
            W = nuga.calculus.MatrixFunctions.pages(@one, rates);
            function total = one(rate)
                term = rate * h;
                total = term;
                for k = 2:29
                    term = nuga.calculus.MatrixFunctions.twiceSkew(step * term) / k;   % the terms are skew-symmetric, so T L' = -(L T)'
                    total = total + term;
                    if max(abs(term(:))) <= 1e-18 * max(abs(total(:))), break; end
                end
                factor = first;
                for k = 1:steps   % W(2h) = W(h) + exp(hL) W(h) exp(hL)'
                    total = total + factor * total * factor.';
                    factor = factor * factor;
                end
                total = nuga.calculus.MatrixFunctions.skewPart(total);
            end
        end

        function C = logarithmRates(L, rates)
            %LOGARITHMRATES The inverse of exponentialRates: the rates C' of the logarithm for the rates W of exp(L).
            %   At a half turn the logarithm jumps from one branch to another, which is an error.
            n = size(L, 1);
            if n == 0 || isempty(rates), C = rates; return; end
            [U, T] = schur(complex(L), 'complex');
            if min(abs(exp(diag(T)) + 1)) <= 1e-12 * n
                error('nuga:ValueError', 'The logarithm has no derivative at a half turn.');
            end
            steps = nuga.calculus.MatrixFunctions.halvings(L, 0.25);
            factors = cell(steps, 2);
            for i = 1:steps
                factors(i, :) = {expm(T * 2 ^ -i), expm(T * -(2 ^ -i))};
            end
            h = 2 ^ -steps;
            step = L * h;
            C = nuga.calculus.MatrixFunctions.pages(@one, rates);
            function total = one(rate)
                y = U' * rate * conj(U);
                for k = 1:steps   % solve W(2h) = W(h) + E W(h) E.' with E = exp(hL) for W(h)
                    y = sylvester(factors{k, 2}, factors{k, 1}.', factors{k, 2} * y);
                end
                term = nuga.calculus.MatrixFunctions.skewPart(real(U * y * U.'));
                total = term;
                for c = nuga.calculus.MatrixFunctions.BERNOULLI(2:end)
                    term = nuga.calculus.MatrixFunctions.twiceSkew(step * term);
                    total = total + c * term;
                end
                total = nuga.calculus.MatrixFunctions.skewPart(total) / h;
            end
        end

        function D = logarithmDerivative(L, change)
            %LOGARITHMDERIVATIVE The derivative of the principal matrix logarithm at exp(L) for a change of exp(L).
            [U, T] = schur(complex(L), 'complex');
            y = U' * change * U;
            steps = nuga.calculus.MatrixFunctions.halvings(L, 0.25);
            for i = 1:steps   % solve E(2h) = F E(h) + E(h) F with F = exp(hL) for E(h)
                F = expm(T * 2 ^ -i);
                y = sylvester(F, F, y);
            end
            h = 2 ^ -steps;
            step = L * h;
            term = real(U * y * U') * expm(-step);
            D = term;
            for c = nuga.calculus.MatrixFunctions.BERNOULLI(2:end)
                term = step * term - term * step;
                D = D + c * term;
            end
            D = D / h;
        end

        function [A, d] = adjugateAndDeterminant(K)
            %ADJUGATEANDDETERMINANT The adjugate and the determinant of a square matrix, which may be singular.
            m = size(K, 1);
            if m == 0, A = zeros(0); d = 1; return; end
            [U, S, V] = svd(K);
            s = diag(S);
            if s(end) > 1e-3 * s(1)   % the inverse has smaller rounding errors than the singular vectors here
                d = det(K);
                A = inv(K) * d;
                return;
            end
            sgn = sign(det(U) * det(V));
            others = zeros(1, m);
            for i = 1:m, others(i) = prod(s([1:i - 1, i + 1:m])); end
            A = sgn * (V .* others) * U.';
            d = sgn * prod(s);
        end

        function R = pages(f, varargin)
            %PAGES The array whose page i is f of the pages i of the arguments.
            p = size(varargin{1}, 3);
            list = cell(1, max(p, 1));
            for i = 1:numel(list)
                if p == 0
                    page = cellfun(@(x) zeros(size(x, 1), size(x, 2)), varargin, 'UniformOutput', false);   % only for the size
                else
                    page = cellfun(@(x) x(:, :, i), varargin, 'UniformOutput', false);
                end
                list{i} = f(page{:});
            end
            R = cat(3, list{:});
            if p == 0, R = zeros(size(R, 1), size(R, 2), 0); end
        end
    end

    methods (Static, Hidden)
        function r = numbers(f, varargin)
            %NUMBERS As pages for a function whose results are numbers: a row with one number for each page.
            r = reshape(nuga.calculus.MatrixFunctions.pages(f, varargin{:}), 1, []);
        end

        function s = skewPart(a), s = 0.5 * (a - a.'); end
        function s = twiceSkew(a), s = a - a.'; end
        function t = traceOfProduct(a, b), t = sum(sum(a .* b.')); end
        function r = byNumbers(a, d)
            %BYNUMBERS The pages a * d(i).
            r = a .* reshape(d, 1, 1, []);
        end

        function k = halvings(L, limit)
            %HALVINGS How often L must be halved to get a norm below the limit.
            n = norm(L, Inf);
            if ~isfinite(n), error('nuga:OverflowError', 'The generator is not finite.'); end
            [~, e] = log2(n / limit);
            k = max(0, e);
            if n == 0, k = 0; end
        end

        function V = complementBasis(Q)
            %COMPLEMENTBASIS An orthonormal basis of the Euclidean complement of the span of orthonormal columns.
            [n, k] = size(Q);
            if k == 0, V = eye(n); return; end
            [H, ~] = qr(Q);
            V = H(:, k + 1:n);
        end

        function c = skewCoordinates(W)
            %SKEWCOORDINATES The entries W(i, j) with i < j, row by row.
            W = W.';
            c = W(tril(true(size(W)), -1));
        end

        function W = skewFromCoordinates(c, n)
            %SKEWFROMCOORDINATES The skew-symmetric matrix with these coordinates.
            if numel(c) ~= n * (n - 1) / 2
                error('nuga:ValueError', 'Expected %d bivector coordinates, got %d.', n * (n - 1) / 2, numel(c));
            end
            W = zeros(n);
            W(tril(true(n), -1)) = c;
            W = W.' - W;
        end
    end
end
