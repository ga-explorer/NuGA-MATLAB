classdef BivectorAlgorithms
    %BIVECTORALGORITHMS Numerical algorithms on bivectors of Euclidean algebras (static methods).
    %     invariantPlanes(B)        orthogonal planes with B = sum of w u ^ v
    %     clusteringIndex(B)        how well separated these planes are
    %     isNearTridiagonal(B)      true if only terms e_i ^ e_(i+1) are present
    %     tridiagonalize(B)         such a bivector T and an orthogonal matrix that maps T to B
    %     exp4D(B)                  closed form of exp(B) in 4-D
    %     align4D(A, B)             two rotors that rotate one 4-D bivector onto another
    %
    %   See also nuga.algebra.Multivector, nuga.algebra.Rotor.

    properties (Constant, Hidden)
        CONGRUENCE_TOLERANCE = 1e-8     % relative difference of the parts that align4D accepts
    end

    methods (Static)
        function planes = invariantPlanes(B)
            %INVARIANTPLANES Struct array with the fields U1, U2 (orthonormal columns) and W > 0, with B = sum of W U1 ^ U2.
            %   The planes are mutually orthogonal, so their terms commute and exp(B) is the product
            %   of the exponentials of the terms.
            B.requireOne();
            planes = nuga.kernels.Linalg.skewPlanes(B.toSkewMatrix());
        end

        function d = clusteringIndex(B)
            %CLUSTERINGINDEX Smallest distance between two eigenvalues +-i w of the skew matrix of B.
            %   A small value means that the invariant planes are not well determined.
            B.requireOne();
            C = 1i * B.toSkewMatrix();
            w = sort(real(eig(0.5 * (C + C'))));
            d = Inf;
            if numel(w) > 1, d = min(diff(w)); end
        end

        function tf = isNearTridiagonal(B, tolerance)
            %ISNEARTRIDIAGONAL True if all terms other than e_i ^ e_(i+1) are at most tolerance in magnitude.
            if nargin < 2, tolerance = 1e-12; end
            % Factors of each blade whose predecessor is not a factor: one for e_i ^ e_(i+1)
            low = bitand(B.Blades, bitxor(B.Blades, bitshift(B.Blades, 1)));
            neighbours = nuga.algebra.Basis.gradeOf(B.Blades) == 2 & nuga.algebra.Basis.gradeOf(low) == 1;
            tf = all(all(abs(B.Values(~neighbours, :)) <= tolerance));
        end

        function [T, Q] = tridiagonalize(B)
            %TRIDIAGONALIZE [T, Q]: T has only terms e_i ^ e_(i+1), and the outermorphism of the orthogonal matrix Q maps T to B.
            B.requireOne();
            [Q, H] = hess(B.toSkewMatrix());
            d = 0.5 * (diag(H, 1) - diag(H, -1));
            T = B.Algebra.bivector(diag(d, 1) - diag(d, -1));
        end

        function R = exp4D(B)
            %EXP4D Closed form of exp(B) for bivectors of 4-D Euclidean space (all columns at once).
            %   The self-dual part of B, on the basis (e12 + e34, e13 - e24, e14 + e23), commutes with
            %   the anti-self-dual part, and each exponential is, up to an idempotent factor, that of
            %   a quaternion.
            [P, M] = nuga.algebra.BivectorAlgorithms.split(nuga.algebra.BivectorAlgorithms.coefficients(B));
            np = sqrt(sum(P .^ 2, 1));
            nm = sqrt(sum(M .^ 2, 1));
            sinc = @(x) sin(x) ./ (x + (x == 0)) + (x == 0);
            J = nuga.algebra.BivectorAlgorithms.join(P .* (0.5 * sinc(np)), M .* (0.5 * sinc(nm)));
            s = 0.5 * (np + nm);
            d = 0.5 * (np - nm);
            R = nuga.algebra.BivectorAlgorithms.fromCoefficients(B.Algebra, J) ...
                + B.Algebra.multivector(uint64([0; 15]), [cos(s) .* cos(d); sin(s) .* sin(d)]);
        end

        function sequence = align4D(source, target)
            %ALIGN4D Two simple rotors of 4-D Euclidean space that together rotate source onto target.
            %   The bivectors must be congruent up to their length. The self-dual and anti-self-dual
            %   parts are aligned as 3-D vectors, which stays accurate for nearly equal and nearly
            %   opposite bivectors. The result is a nuga.algebra.MapSequence.
            b = [nuga.algebra.BivectorAlgorithms.coefficients(source), nuga.algebra.BivectorAlgorithms.coefficients(target)];
            len = sqrt(sum(b .^ 2, 1));
            if size(b, 2) ~= 2 || ~all(len > 0.0 & isfinite(len))
                error('nuga:ValueError', 'Two finite and non-zero bivectors are required.');
            end
            [P, M] = nuga.algebra.BivectorAlgorithms.split(b ./ len);
            tolerance = nuga.algebra.BivectorAlgorithms.CONGRUENCE_TOLERANCE;
            if abs(norm(P(:, 1)) - norm(P(:, 2))) > tolerance || abs(norm(M(:, 1)) - norm(M(:, 2))) > tolerance
                error('nuga:ValueError', 'No rotation takes the first bivector to the second one.');
            end
            % Products of the self-dual basis elements have the opposite handedness of the others
            [axisP, angleP] = nuga.algebra.BivectorAlgorithms.axisAngle(P(:, 2), P(:, 1), tolerance);
            [axisM, angleM] = nuga.algebra.BivectorAlgorithms.axisAngle(M(:, 1), M(:, 2), tolerance);
            rotors = cell(1, 2);
            signs = [1.0, -1.0];
            for k = 1:2
                half = 0.25 * (angleP + signs(k) * angleM);
                plane = nuga.algebra.BivectorAlgorithms.fromCoefficients(source.Algebra, nuga.algebra.BivectorAlgorithms.join(0.5 * axisP, 0.5 * signs(k) * axisM));
                rotors{k} = nuga.algebra.Rotor(plane * sin(half) + cos(half));
            end
            sequence = nuga.algebra.MapSequence(rotors);
        end
    end

    methods (Static, Hidden)
        function b = coefficients(B)
            %COEFFICIENTS Coefficients of (e12, e13, e14, e23, e24, e34), 6 x N.
            ga = B.Algebra;
            if B.SpanDimension > 4 || ~B.isKVector(2)
                error('nuga:ValueError', 'A bivector of 4-D space is required.');
            end
            if any(ga.square(1:min(4, ga.Dimension)) ~= 1.0)
                error('nuga:ValueError', 'This algorithm needs a Euclidean metric.');
            end
            b = zeros(6, B.Count);
            [~, row] = ismember(B.Blades, uint64([3; 5; 9; 6; 10; 12]));
            b(row, :) = B.Values;
        end

        function B = fromCoefficients(algebra, b)
            %FROMCOEFFICIENTS The inverse of coefficients.
            B = algebra.multivector(uint64([3; 5; 9; 6; 10; 12]), b);
        end

        function [P, M] = split(b)
            %SPLIT Self-dual and anti-self-dual parts, 3 x N each.
            P = [b(1, :) + b(6, :); b(2, :) - b(5, :); b(3, :) + b(4, :)];
            M = [b(1, :) - b(6, :); b(2, :) + b(5, :); b(3, :) - b(4, :)];
        end

        function b = join(P, M)
            %JOIN Sum of a self-dual and an anti-self-dual part.
            b = [P + M; P(3, :) - M(3, :); M(2, :) - P(2, :); P(1, :) - M(1, :)];
        end

        function [axis, angle] = axisAngle(u, v, tolerance)
            %AXISANGLE Unit axis and angle of a 3-D rotation from the direction of u to that of v.
            axis = [1.0; 0.0; 0.0];
            angle = 0.0;
            % Parts this small are rounding errors in a unit bivector and need no rotation
            if norm(u) <= tolerance || norm(v) <= tolerance, return; end
            u = u / norm(u);
            v = v / norm(v);
            c = u.' * v;
            angle = atan2(norm(cross(u, v)), c);
            % The short sum or difference keeps the axis orthogonal to nearly parallel vectors
            if c < 0.0
                axis = cross(u, v + u);
            else
                axis = cross(u, v - u);
            end
            if ~(norm(axis) > 0.0)
                [~, k] = min(abs(u));
                axis = cross(u, double((1:3).' == k));
            end
            axis = axis / norm(axis);
        end
    end
end
