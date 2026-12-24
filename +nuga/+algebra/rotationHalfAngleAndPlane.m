function [c, s, plane] = rotationHalfAngleAndPlane(source, target, fixed)
    %ROTATIONHALFANGLEANDPLANE Half angle and plane of the rotation between two directions.
    %   [c, s, P] = nuga.algebra.rotationHalfAngleAndPlane(source, target) returns c = cos(a/2),
    %   s = sin(a/2) and the unit blade P, such that the rotor c + s P takes the direction of
    %   source to that of target. source and target are vectors, or multivectors with N columns.
    %
    %   [...] = rotationHalfAngleAndPlane(source, target, fixed) chooses the plane of opposite
    %   vectors orthogonal to the columns of fixed, which must be orthonormal and orthogonal to
    %   source.
    %
    %   The angle comes from atan2, so it is accurate for nearly equal and nearly opposite
    %   vectors.
    %
    %   See also nuga.algebra.Rotor.
    if nargin < 3, fixed = []; end
    a = source.enorm();
    b = target.enorm();
    if ~all(isfinite(a) & a > 0.0) || ~all(isfinite(b) & b > 0.0)
        error('nuga:ValueError', 'The source and target vectors must be finite and not zero.');
    end
    ga = source.Algebra;
    n = max(source.SpanDimension, target.SpanDimension);
    rows = n;
    if isfinite(ga.Dimension), rows = ga.Dimension; end
    U = source.toVector(rows) ./ a;
    V = target.toVector(rows) ./ b;
    if size(U, 2) < size(V, 2), U = U(:, ones(1, size(V, 2))); end
    if size(V, 2) < size(U, 2), V = V(:, ones(1, size(U, 2))); end
    cosine = sum(U .* V, 1);
    towards = 1 - 2 * (cosine < 0.0);
    W = V - towards .* U;                       % the short difference or sum
    for pass = 1:2
        W = W - U .* sum(U .* W, 1);
    end
    size1 = sqrt(sum(W .^ 2, 1));
    W = W ./ (size1 + (size1 == 0));
    W = W - U .* sum(U .* W, 1);
    W = W ./ (sqrt(sum(W .^ 2, 1)) + (size1 == 0));
    for k = find(size1 == 0 & cosine <= 0.0)    % opposite vectors
        others = ga.vectors(U(:, k));
        if ~isempty(fixed) && fixed.Count > 0
            others = nuga.algebra.Multivector.stack({others, fixed});
        end
        normal = nuga.algebra.euclideanUnitNormal(others);
        w = normal.toVector(max(normal.SpanDimension, size(W, 1)));
        W(end + 1:numel(w), :) = 0.0;
        U(end + 1:numel(w), :) = 0.0;
        V(end + 1:numel(w), :) = 0.0;
        W(:, k) = w;
    end
    half = 0.5 * atan2(sum(V .* W, 1), cosine);
    c = cos(half);
    s = sin(half);
    plane = ga.vectors(W).op(ga.vectors(U));
end
