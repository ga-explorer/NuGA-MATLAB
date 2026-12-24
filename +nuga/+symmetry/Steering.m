classdef Steering
    %STEERING Steering fields: rotations that take the first axis to given unit vectors (static methods).
    %   A steering field maps unit vectors u (n x M) to rotations F (n x n x M) with F * e_1 = u.
    %     minimalRotor(U)             the rotation in the plane of e_1 and u
    %     leftMultiplication(U)       v -> u*v in R, C, H or O; only for n = 1, 2, 4, 8
    %     forEach(f)                  a field from a function f that takes one vector
    %   Others: cayleyDicksonProduct(a, b), linearSteeringExists(n), randomRotation(n, rng),
    %   stabilizerFactor(field, g, u)
    %
    %   See also nuga.symmetry.SteeredConvolution, nuga.signals.VectorSignals.

    methods (Static)
        function F = minimalRotor(U)
            %MINIMALROTOR Rotations in the planes of e_1 and u that take e_1 to u.
            %   For u = -e_1 the plane is not defined, and the half-turn in the plane of e_1 and e_2
            %   is returned.
            [n, M] = size(U);
            c = reshape(U(1, :), 1, 1, M);
            W = U;
            W(1, :) = 0.0;
            s = sqrt(sum(W .^ 2, 1));
            degenerate = s < 1e-15;
            V = reshape(W ./ (s + degenerate), n, 1, M);
            s = reshape(s, 1, 1, M);
            F = eye(n) + (c - 1.0) .* V .* permute(V, [2, 1, 3]);
            F(1, 1, :) = c;
            F(:, 1, :) = F(:, 1, :) + s .* V;
            F(1, :, :) = F(1, :, :) - s .* permute(V, [2, 1, 3]);
            for k = find(degenerate)
                F(:, :, k) = eye(n);
                if U(1, k) <= 0.0
                    F(1:min(2, n), 1:min(2, n), k) = -eye(min(2, n));
                end
            end
        end

        function F = leftMultiplication(U)
            %LEFTMULTIPLICATION Matrices of v -> u*v in the real numbers, complex numbers, quaternions or octonions.
            [n, M] = size(U);
            if ~nuga.symmetry.Steering.linearSteeringExists(n)
                error('nuga:ValueError', 'Normed division algebras exist only for N = 1, 2, 4, 8.');
            end
            F = zeros(n, n, M);
            I = eye(n);
            for k = 1:n
                F(:, k, :) = nuga.symmetry.Steering.cayleyDicksonProduct(U, I(:, k * ones(1, M)));
            end
        end

        function field = forEach(f)
            %FOREACH The steering field of a function that maps one unit vector to one matrix.
            field = @(U) nuga.symmetry.Steering.pages(f, U);
        end

        function c = cayleyDicksonProduct(a, b)
            %CAYLEYDICKSONPRODUCT Products of the columns of a and b in R, C, H, O, ... with e_1 = 1.
            n = size(a, 1);
            if n == 1 && size(b, 1) == 1
                c = a .* b;
                return;
            elseif mod(n, 2) ~= 0 || size(b, 1) ~= n
                error('nuga:ValueError', 'The lengths must be equal powers of two.');
            end
            mul = @nuga.symmetry.Steering.cayleyDicksonProduct;
            conj1 = @(v) [v(1, :); -v(2:end, :)];
            h = n / 2;
            a1 = a(1:h, :); a2 = a(h + 1:n, :);
            b1 = b(1:h, :); b2 = b(h + 1:n, :);
            c = [mul(a1, b1) - mul(conj1(b2), a2); mul(b2, a1) + mul(a2, conj1(b1))];
        end

        function tf = linearSteeringExists(n)
            %LINEARSTEERINGEXISTS True for n = 1, 2, 4, 8 (theorem of Hurwitz).
            tf = any(n == [1, 2, 4, 8]);
        end

        function Q = randomRotation(n, rng)
            %RANDOMROTATION A uniformly distributed random rotation of R^n.
            if nargin < 2, rng = []; end
            [Q, R] = qr(randn(nuga.GrassmannSpace.resolveRng(rng), n));
            Q = Q .* (1 - 2 * (diag(R).' < 0));
            if det(Q) < 0
                Q(:, 1) = -Q(:, 1);
            end
        end

        function S = stabilizerFactor(field, g, u)
            %STABILIZERFACTOR field(u)' * g' * field(g*u), a rotation that fixes e_1.
            S = field(u(:)).' * g.' * field(g * u(:));
        end
    end

    methods (Static, Hidden)
        function F = pages(f, U)
            %PAGES f(u) for each column u.
            F = zeros(size(U, 1), size(U, 1), size(U, 2));
            for k = 1:size(U, 2)
                F(:, :, k) = f(U(:, k));
            end
        end
    end
end
