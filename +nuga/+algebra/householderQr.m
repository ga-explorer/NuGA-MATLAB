function [versor, upper] = householderQr(outermorphism, n)
    %HOUSEHOLDERQR Factorization f = Q R of an outermorphism into reflections and a triangular map.
    %   [Q, R] = nuga.algebra.householderQr(f) returns a nuga.algebra.Versor Q made of Euclidean
    %   reflections and an Outermorphism R with an upper triangular matrix and a non-negative
    %   diagonal. Q is [] when no reflection is needed.
    %
    %   [Q, R] = nuga.algebra.householderQr(f, n) uses the n x n matrix of f.
    %
    %   See also nuga.algebra.Outermorphism, nuga.algebra.Versor.
    if nargin < 2, n = []; end
    R = outermorphism.toMatrix(n);
    [rows, cols] = size(R);
    ga = outermorphism.Algebra;
    normals = zeros(rows, 0);
    for i = 1:min(rows, cols)
        x = R(i:end, i);
        rest = norm(x(2:end));
        len = hypot(x(1), rest);
        if x(1) > 0.0                           % x(1) - |x| without cancellation
            x(1) = -rest * (rest / (x(1) + len));
        else
            x(1) = x(1) - len;
        end
        size1 = norm(x);
        if size1 > 0.0
            u = [zeros(i - 1, 1); x / size1];
            R = R - 2.0 * u * (u.' * R);
            normals(:, end + 1) = u; %#ok<AGROW>
        end
        R(i, i) = len;
        R(i + 1:end, i) = 0.0;
    end
    versor = [];
    if ~isempty(normals)
        versor = nuga.algebra.Versor.fromVectors(ga.vectors(normals));
    end
    upper = nuga.algebra.Outermorphism(ga, R);
end
