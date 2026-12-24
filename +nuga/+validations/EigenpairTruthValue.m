classdef EigenpairTruthValue < nuga.validations.OracleValue
    %EIGENPAIRTRUTHVALUE Truth for eigenpairs (port of harness.EigenpairTruthValue).
    %   Real entries satisfy A*v = lambda*v; a complex pair is given as consecutive entries
    %   (a + ib, vRe), (a - ib, vIm). The error is the largest eigenvalue distance and the
    %   relative residual of every pair.

    properties (SetAccess = protected)
        Matrix      % nuga.validations.DDMatrix
        Source      % nuga.validations.EigenSetValue
        Truths      % 1 x k cell of nuga.validations.EigenTruth
    end

    methods
        function obj = EigenpairTruthValue(matrix, source, truths)
            %EIGENPAIRTRUTHVALUE EigenpairTruthValue(matrix, source, truths).
            obj.Matrix = matrix;
            obj.Source = source;
            obj.Truths = truths;
        end

        function s = compare(obj, actual)
            %COMPARE Eigenvalue distances and pair residuals; structural for wrong counts or broken conjugate pairs.
            if ~isa(actual, 'nuga.validations.EigenpairListValue')
                s = nuga.validations.Harness.typeMismatch(actual);
                return;
            end
            g = nuga.validations.DD.usePrecision(); %#ok<NASGU>
            anyAmb = any(cellfun(@(t) t.Ambiguous, obj.Truths));
            expectedReal = 0;
            expectedComplex = 0;
            for k = 1:numel(obj.Truths)
                t = obj.Truths{k};
                if t.IsReal
                    expectedReal = expectedReal + t.Geometric;
                else
                    expectedComplex = expectedComplex + 2 * t.Geometric;
                end
            end
            pairs = actual.Pairs;
            isRealMu = false(1, numel(pairs));
            for k = 1:numel(pairs)
                isRealMu(k) = logical(imag(pairs(k).Mu) == 0);
            end
            realCount = sum(isRealMu);
            complexCount = numel(pairs) - realCount;
            if realCount ~= expectedReal || complexCount ~= expectedComplex
                s = nuga.validations.Score(Inf, sprintf('%d real and %d complex entries, expected %d and %d', ...
                    realCount, complexCount, expectedReal, expectedComplex), anyAmb);
                return;
            end
            normA = double(obj.Matrix.frobeniusNorm());
            err = 0.0;
            for i = 1:numel(pairs)
                mu = pairs(i).Mu;
                v = pairs(i).Vector;
                [t, d] = obj.Source.match(mu);
                if t < 1
                    s = nuga.validations.Score(Inf, sprintf('eigenvalue %s has no match', ...
                        nuga.validations.DD.describe(mu, true)), anyAmb);
                    return;
                end
                err = max(err, d);
                lam = obj.Source.Entries{t}.Lam;
                if isRealMu(i)
                    r = obj.Matrix * v - v.scale(real(lam));
                    err = max(err, r.Norm / ((normA + nuga.validations.DD.absDouble(lam)) * max(v.Norm, 1e-300)));
                    continue;
                end
                if double(imag(mu)) < 0
                    continue;
                end
                if i + 1 > numel(pairs) || nuga.validations.EigenSetValue.eigenvalueDistance(pairs(i + 1).Mu, conj(mu)) ...
                        > nuga.validations.EigenSetValue.MATCH_TOLERANCE
                    s = nuga.validations.Score(Inf, sprintf('complex eigenvalue %s is not followed by its conjugate', ...
                        nuga.validations.DD.describe(mu, true)), anyAmb);
                    return;
                end
                x = v;
                y = pairs(i + 1).Vector;
                if double(imag(lam)) < 0
                    lm = conj(lam);
                else
                    lm = lam;
                end
                r1 = obj.Matrix * x - (x.scale(real(lm)) - y.scale(imag(lm)));
                r2 = obj.Matrix * y - (x.scale(imag(lm)) + y.scale(real(lm)));
                scale = (normA + nuga.validations.DD.absDouble(lm)) * max(sqrt(x.Norm ^ 2 + y.Norm ^ 2), 1e-300);
                err = max(err, sqrt(r1.Norm ^ 2 + r2.Norm ^ 2) / scale);
            end
            s = nuga.validations.Score(err);
        end

        function d = distance(obj, perturbedTruth)
            %DISTANCE The eigen-set error of the perturbed source (NaN for another type).
            if isa(perturbedTruth, 'nuga.validations.EigenpairTruthValue')
                d = obj.Source.compare(perturbedTruth.Source).Error;
            else
                d = NaN;
            end
        end
    end
end
