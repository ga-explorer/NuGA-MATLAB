classdef Sensitivity
    %SENSITIVITY How errors of the arguments change the exponential and the logarithm of bivectors.
    %   A condition number says how many digits a result can lose: a relative error e of the argument can cause a relative error
    %   of the condition number times e. Errors are measured by the root of the sum of the squared matrix entries. The estimates
    %   need only a few derivatives, not the matrix of the derivative for all directions.
    %
    %     exponentialAdjoint logarithmAdjoint exponentialCondition logarithmCondition
    %
    %   Example
    %     s = nuga.CanonicalQuadraticSpace.fromSignature(2, 1);
    %     nuga.calculus.Sensitivity.exponentialCondition(s.bivector([0 0 5; 0 0 0; -5 0 0]))
    %
    %   See also nuga.calculus.MatrixFunctions, nuga.calculus.BivectorTangent.

    methods (Static)
        function C = exponentialAdjoint(b, Y)
            %EXPONENTIALADJOINT The adjoint derivative of the exponential.
            %   For each bivector rate C' (a skew-symmetric matrix) and each matrix Y the sum of the products of the entries of Y and of
            %   the derivative of the matrix exp(b) along C' equals the sum for the result and C'. If Y is the gradient of a
            %   function by the entries of exp(b), the result is its gradient by the coefficient matrix of b.
            f = b.exp();
            M = b.BaseSpace.getMetricMatrix();
            C = nuga.calculus.MatrixFunctions.exponentialRates(b.GeneratorMatrix.', ...
                nuga.calculus.MatrixFunctions.skewPart(Y * (M * f.getIsometryMatrix()).'));
        end

        function C = logarithmAdjoint(f, Y)
            %LOGARITHMADJOINT The adjoint derivative of the logarithm.
            %   For each angular velocity W of the similitude f and each skew-symmetric matrix Y the sum of the products of the entries of
            %   Y and of the rate of getLogarithmBivector equals the sum for the result and W. It is an error at a half turn.
            b = f.getLogarithmBivector();
            C = nuga.calculus.MatrixFunctions.logarithmRates(b.GeneratorMatrix.', nuga.calculus.MatrixFunctions.skewPart(Y));
        end

        function k = exponentialCondition(b)
            %EXPONENTIALCONDITION An estimate of the relative condition number of exp(b), a lower bound within about 1%.
            n = b.BaseSpace.Dimensions;
            len = norm(b.CoefficientsMatrix, 'fro');
            if n < 2 || len == 0, k = 0; return; end
            L = b.GeneratorMatrix;
            f = b.exp();
            R = f.getIsometryMatrix();
            G = b.BaseSpace.getMetricMatrix() * R;
            G = G * G.';
            E = @nuga.calculus.MatrixFunctions.exponentialRates;
            k = nuga.calculus.Sensitivity.largest(@(c) E(L.', nuga.calculus.MatrixFunctions.skewPart(E(L, c) * G)), n) * len / norm(R, 'fro');
        end

        function k = logarithmCondition(f)
            %LOGARITHMCONDITION An estimate of the relative condition number of f.getLogarithmBivector().
            %   It holds for errors that keep the similitude an isometry times a number, and is a lower bound, in general within 1%. It
            %   is infinite at a half turn, where the logarithm jumps, and at the identity, where the logarithm is zero.
            b = f.getLogarithmBivector();
            n = f.SpaceDimensions;
            len = norm(b.CoefficientsMatrix, 'fro');
            if n < 2, k = 0; return; end
            if len == 0, k = Inf; return; end
            if ~isa(f.BaseSpace, 'nuga.GrassmannSpace') && f.BaseSpace.IsDegenerate
                error('nuga:ValueError', 'The condition number of the logarithm needs a metric that is not degenerate.');
            end
            L = b.GeneratorMatrix;
            R = f.getIsometryMatrix();
            MR = f.BaseSpace.getMetricMatrix() * R;
            % The squared size of the change W M R of the matrix is a quadratic form of W with the matrix G = M R R' M.
            G = MR * MR.';
            [V, D] = eig(0.5 * (G + G.'));
            w = diag(D);
            logRates = @nuga.calculus.MatrixFunctions.logarithmRates;
            try
                k = nuga.calculus.Sensitivity.largest(@apply, n) * norm(R, 'fro') / len;
            catch problem
                if ~strcmp(problem.identifier, 'nuga:ValueError'), rethrow(problem); end
                k = Inf;
            end
            function c = apply(W)   % L^-T G^-1 L^-1 for the derivative L^-1 of the logarithm
                X = V.' * logRates(L.', W) * V;
                c = logRates(L, nuga.calculus.MatrixFunctions.skewPart(V * (2 * X ./ (w + w.')) * V.'));
            end
        end
    end

    methods (Static, Hidden)
        function r = largest(apply, n)
            %LARGEST The root of the largest eigenvalue of a symmetric operator on the skew-symmetric matrices, by power iteration.
            % The fractions of k^2 phi look random, and every language gives the same numbers.
            k = reshape(0:n * n - 1, n, n).' + 1;
            X = nuga.calculus.MatrixFunctions.skewPart(mod(k .^ 2 * 0.6180339887498949, 1) - 0.5);
            last = 0;
            for i = 1:100
                X = apply(X / norm(X, 'fro'));
                new = norm(X, 'fro');
                if ~isfinite(new) || new == 0, r = new; return; end
                if abs(new - last) <= 1e-4 * new, break; end
                last = new;
            end
            r = sqrt(new);
        end
    end
end
