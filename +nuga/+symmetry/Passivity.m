classdef Passivity
    %PASSIVITY Passivity and gain of real operators, and certificates from symmetry classes (static methods).
    %   An operator A is passive when x' * A * x >= 0 for every x. The projection on a symmetry
    %   class never lowers the margin, the smallest eigenvalue of (A + A')/2, and never raises the
    %   gain norm(A).
    %     symmetricPart(A), margin(A), isPassive(A, tol), gain(A)
    %     certify(A, group)            bound of the margin from the projection on the class
    %     operatorFromSurface(H)       real operator of a transfer surface H(k, m)
    %     symmetrizeSurface(H), minRealPart(H)
    %
    %   See also nuga.symmetry.MemorylessPassivity, nuga.symmetry.BalancedStability.

    methods (Static)
        function S = symmetricPart(A)
            %SYMMETRICPART (A + A') / 2.
            S = 0.5 * (A + A.');
        end

        function m = margin(A)
            %MARGIN Passivity margin, the smallest eigenvalue of the symmetric part; negative when A is not passive.
            m = min(eig(nuga.symmetry.Passivity.symmetricPart(A)));
        end

        function tf = isPassive(A, tolerance)
            %ISPASSIVE True if the symmetric part of A is positive semidefinite.
            if nargin < 2, tolerance = 1e-12; end
            tf = nuga.symmetry.Passivity.margin(A) >= -tolerance;
        end

        function g = gain(A)
            %GAIN The largest singular value of A.
            g = norm(A);
        end

        function c = certify(A, group)
            %CERTIFY Passivity of A from its projection P on the class of a group.
            %   margin(A) >= margin(P) - norm(A - P). Struct with the fields Margin (of P), Residual
            %   (2-norm of A - P), FrobeniusResidual, LowerBound = Margin - Residual, Certified
            %   (Residual < Margin, so A is strictly passive) and FrobeniusCertified, a cheaper
            %   sufficient condition.
            P = group.average(A);
            c.Margin = nuga.symmetry.Passivity.margin(P);
            c.Residual = norm(A - P);
            c.FrobeniusResidual = norm(A - P, 'fro');
            c.LowerBound = c.Margin - c.Residual;
            c.Certified = c.Residual < c.Margin;
            c.FrobeniusCertified = c.FrobeniusResidual < c.Margin;
        end

        function A = operatorFromSurface(H)
            %OPERATORFROMSURFACE Real operator on x(:) of a balanced periodic convolution with the N x T surface H(k, m).
            %   It is passive exactly when real(H) >= 0 everywhere.
            [n, T] = size(H);
            W = kron(nuga.symmetry.Transforms.dftMatrix(T), nuga.symmetry.Transforms.dftMatrix(n));
            A = W' * (H(:) .* W);
            if max(abs(imag(A(:)))) > 1e-9 * max(1.0, max(abs(A(:))))
                error('nuga:ValueError', 'The surface must satisfy H(-k, -m) = conj(H(k, m)) for a real operator.');
            end
            A = real(A);
        end

        function r = minRealPart(H)
            %MINREALPART Smallest real part of a transfer surface.
            r = min(real(H(:)));
        end

        function H = symmetrizeSurface(H)
            %SYMMETRIZESURFACE (H(k, m) + conj(H(-k, -m))) / 2, the surface of a real operator.
            H = 0.5 * (H + conj(nuga.symmetry.Operators.mirror(H)));
        end
    end
end
