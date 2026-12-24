classdef Kernels
    %KERNELS Small linear-algebra functions shared by the package nuga.symmetry (static methods).
    %   See also nuga.symmetry.SymmetryGroup, nuga.symmetry.Transforms.

    methods (Static)
        function s = frobeniusInner(A, B)
            %FROBENIUSINNER trace(A' * B), the inner product in which a group average is an orthogonal projection.
            if ~isequal(size(A), size(B))
                error('nuga:ValueError', 'The matrices must have the same size.');
            end
            s = real(sum(conj(A(:)) .* B(:)));
        end

        function C = commutator(A, X)
            %COMMUTATOR A*X - X*A.
            C = A * X - X * A;
        end

        function C = commutationConstraint(X)
            %COMMUTATIONCONSTRAINT kron(X.', I) - kron(I, X), whose null space is {A(:) : A*X = X*A} (sparse).
            I = speye(size(X, 1));
            C = kron(sparse(X.'), I) - kron(I, sparse(X));
        end

        function N = nullSpaceOfSymmetricPsd(M, relativeTolerance)
            %NULLSPACEOFSYMMETRICPSD Orthonormal basis (columns) of the null space of a positive semidefinite matrix.
            if nargin < 2, relativeTolerance = 1e-10; end
            M = full(M);
            [V, D] = eig(0.5 * (M + M'));
            d = abs(diag(D));
            N = V(:, d <= relativeTolerance * max([1.0; d]));
        end

        function R = realify(M)
            %REALIFY The real matrix [Re M, -Im M; Im M, Re M] that acts on [Re u; Im u].
            R = [real(M), -imag(M); imag(M), real(M)];
        end

        function r = complexRank(M, relativeTolerance)
            %COMPLEXRANK Number of singular values above relativeTolerance * max(1, largest one).
            if nargin < 2, relativeTolerance = 1e-10; end
            s = svd(M);
            r = sum(s > relativeTolerance * max([1.0; s]));
        end

        function s = bilinearDot(a, b)
            %BILINEARDOT Sums a(i) * b(i) of the columns, without conjugation.
            s = sum(a .* b, 1);
        end

        function w = unitRoots(order, exponents, sgn)
            %UNITROOTS exp(sgn * 2*pi*i * exponents / order); the whole exponents are reduced modulo order first.
            if nargin < 3, sgn = 1; end
            w = exp(sgn * 2i * pi * mod(exponents, order) / order);
        end

        function Y = pageMultiply(L, A, R)
            %PAGEMULTIPLY L * A(:, :, k) * R for every page k.
            n = size(A, 1);
            [~, m, K] = size(A);
            Y = permute(reshape(L * reshape(A, n, m * K), size(L, 1), m, K), [2, 1, 3]);
            Y = reshape(R.' * reshape(Y, m, size(L, 1) * K), size(R, 2), size(L, 1), K);
            Y = permute(Y, [2, 1, 3]);
        end
    end
end
