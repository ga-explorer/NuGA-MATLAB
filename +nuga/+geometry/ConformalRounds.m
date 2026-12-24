classdef ConformalRounds
    %CONFORMALROUNDS Well-conditioned bases of conformal rounds and tangents, and their decoding.
    %   Port of nuga.geometry._rounds (C# ConformalRoundUtils). The canonical (e_+, e_-) and
    %   the Witt (e_o, e_inf) models of CGA share it: both describe a matrix of CGA column
    %   vectors by three arrays, the "null coordinates"
    %
    %       column i = euclidean(:, i) + weights(i)*e_o + infinities(i)*e_inf.
    %
    %   Geometry. The span of a round of centre c, attitude E (dimension k) and squared radius
    %   rho^2 contains one direction P with a nonzero weight w, and k directions
    %   d_i + delta_i*e_inf of weight 0. The centre satisfies c.d_i = delta_i, and c - p lies in
    %   the span of the d_i, where p = v/w for P = v + w*e_o + s*e_inf. The squared radius is
    %   |c - p|^2 - P^2/w^2 for a direct (OPNS) blade and its negative for a dual (IPNS) one.
    %
    %   Accuracy. If every basis vector had a weight, the rounding errors of the coefficients
    %   would become errors of about eps*|c|^2 relative to c. createBasis puts the weight in
    %   one vector only and makes that vector as short as possible, so rounds far from the
    %   origin keep their accuracy.
    %
    %   See also nuga.geometry.CGaGeometricSpaceCore

    methods (Static)
        function [euclidean, weights, infinities, factor] = createBasis(center, attitude, squaredRadius, nullSquaredNorms)
            %CREATEBASIS Orthonormal basis of the round (e_o + c + (|c|^2 + rho^2)/2*e_inf) ^ T_c[E].
            %   center            n x 1 centre c
            %   attitude          matrix whose first n rows hold an orthonormal basis of E (k columns)
            %   squaredRadius     rho^2 (0 gives a tangent, negative an imaginary round)
            %   nullSquaredNorms  Euclidean squared norms of the coordinates of [e_o, e_inf]
            %
            %   Returns the null coordinates of k + 1 columns that are orthonormal in the
            %   Euclidean metric of the coordinates, and the factor between the blade and the
            %   wedge of these columns.
            n = numel(center);
            if size(attitude, 1) < n
                error('nuga:ValueError', 'The attitude vectors must have %d Euclidean coordinates.', n);
            end
            a = attitude(1:n, :);                   % a CGA attitude keeps its Euclidean rows
            k = size(a, 2);
            infinityNorm = nullSquaredNorms(2);
            y = a.' * center;
            p = center - a * y;                     % part of c orthogonal to E
            factor = 1.0;

            % Reflect the attitude basis so that only its first vector has a component along c.
            pivot = 0.0;
            if k == 1
                pivot = y;
            elseif k > 1
                pivot = norm(y);
                if pivot > 0.0
                    if y(1) >= 0.0
                        pivot = -pivot;             % no cancellation in h(1)
                    end
                    h = y;
                    h(1) = h(1) - pivot;
                    a = a - (a * h) * ((2.0 / (h.' * h)) * h.');
                    factor = -1.0;
                end
            end

            % P = e_o + p + (|c|^2 + rho^2)/2*e_inf + pivot*a1, minus its projection on the
            % translated vector a1 + pivot*e_inf.
            translatedSquared = 1.0 + infinityNorm * pivot * pivot;
            s = 0.5 * (p.' * p - pivot * pivot + squaredRadius) / translatedSquared;
            weights = zeros(1, k + 1);
            infinities = zeros(1, k + 1);
            if k > 0
                translated = sqrt(translatedSquared);
                p = p - (s * infinityNorm * pivot) * a(:, 1);
                a(:, 1) = a(:, 1) / translated;
                infinities(2) = pivot / translated;
                factor = factor * translated;
            end
            len = sqrt(nullSquaredNorms(1) + infinityNorm * s * s + p.' * p);
            weights(1) = 1.0 / len;
            infinities(1) = s / len;
            euclidean = [p / len, a];
            factor = factor * len;
        end

        function [center, squaredRadius] = decode(euclidean, weights, infinities, isTangent)
            %DECODE Centre and squared radius of the round spanned by columns in null coordinates.
            %   squaredRadius has the sign of a direct (OPNS) blade. Both results do not depend
            %   on the weight of the blade. isTangent = true returns squaredRadius = 0 and, for
            %   a single null vector, takes its weight from w = |v|^2/(2 s), which has no
            %   cancellation when the point is far from the origin.
            k = size(euclidean, 2);
            len = norm(weights);
            % The coefficients of a unit vector have rounding errors of about eps, so a smaller
            % weight carries no information.
            if k == 0 || ~(len > 64.0 * eps) || ~isfinite(len)
                error('nuga:RuntimeError', ['Degenerate round: ' char(8734) char(8971) ...
                    'X vanishes, so the blade has no centre.']);
            end

            if k > size(euclidean, 1) + 1
                error('nuga:RuntimeError', 'A blade of grade n + 2 is the whole space, not a round.');
            end

            % The reflection I - 2*h*h'/(h'*h) maps the weights to (+-len, 0, ..., 0).
            if weights(1) >= 0.0
                w = -len;
            else
                w = len;
            end
            h = weights(:);
            h(1) = h(1) - w;
            scaled = (2.0 / (h.' * h)) * h.';
            v = euclidean - (euclidean * h) * scaled;
            s = infinities - (infinities * h) * scaled;

            square = v(:, 1).' * v(:, 1);
            if isTangent && k == 1 && abs(s(1)) > abs(w)
                w = square / (2.0 * s(1));
            end
            center = v(:, 1) / w;
            pointSquare = square / w / w - 2.0 * (s(1) / w);
            offsetSquare = 0.0;
            if k > 1
                % c = p + D*inv(D'*D)*(delta - D'*p); with D = Q*R this is p + Q*(R' \ (delta - D'*p)).
                d = v(:, 2:end);
                [q, r] = qr(d, 'econ');
                % R' is nearly singular for a flat, a round with its centre at infinity. The second
                % output turns off MATLAB's warning about it.
                [y, ~] = linsolve(r.', s(2:end).' - d.' * center, struct('LT', true));
                offset = q * y;
                center = center + offset;
                offsetSquare = offset.' * offset;
            end
            if isTangent
                squaredRadius = 0.0;
            else
                squaredRadius = offsetSquare - pointSquare;
            end
        end
    end
end
