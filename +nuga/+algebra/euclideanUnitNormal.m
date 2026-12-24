function normal = euclideanUnitNormal(vectors)
    %EUCLIDEANUNITNORMAL A unit vector orthogonal to orthonormal vectors (Euclidean metric).
    %   normal = nuga.algebra.euclideanUnitNormal(vectors) for a Multivector with one vector in each
    %   column. It starts from the basis vector that is farthest from their span. In an algebra
    %   with an open dimension it may use one more basis vector.
    %
    %   See also nuga.algebra.rotationHalfAngleAndPlane.
    ga = vectors.Algebra;
    n = vectors.SpanDimension;
    F = vectors.toVector(n);
    if isfinite(ga.Dimension)
        F(end + 1:ga.Dimension, :) = 0.0;
    end
    [weight, k] = min(sum(F .^ 2, 2));          % squared length of the projection of each e_k
    if weight > 1.0 - 1.0 / (2 * n + 2)
        if isfinite(ga.Dimension)
            error('nuga:ValueError', 'The vectors span the whole space, so they have no normal.');
        end
        k = n + 1;
        F(k, :) = 0.0;
    end
    x = double((1:size(F, 1)).' == k);
    for pass = 1:2                              % the second pass removes rounding errors
        x = x - F * (F.' * x);
    end
    normal = ga.vectors(x / norm(x));
end
