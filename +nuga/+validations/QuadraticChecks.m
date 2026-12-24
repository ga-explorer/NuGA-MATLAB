classdef QuadraticChecks < nuga.validations.GrassmannChecks
    %QUADRATICCHECKS Representation-independent checks of the quadratic-space evaluators (port of validations/quadratic_checks.py).
    %   Port of QuadraticSpaceAccuracyChecks, shared by the Euclidean, canonical, Sylvester and
    %   Witt space evaluators. Most checks are textually the Grassmann ones: Python re-exports
    %   them from grassmann_checks, here the class derives from nuga.validations.GrassmannChecks
    %   and inherits them (Static methods and Constant properties, e.g.
    %   nuga.validations.QuadraticChecks.referenceExp, .ARGUMENT_EXCEPTION). The members below
    %   differ only in calling the metric-aware API names (isMetricIsometry,
    %   similitudeFromBivectorCoefficientsMatrix, ...) or are new.
    %
    %   Porting note: storagePathConsistency feeds the alternative "storage paths" a MATLAB
    %   caller can produce. MATLAB has one dense storage, so the Python list path is a row
    %   vector (or the same matrix) and the Fortran-ordered and strided paths are the same
    %   array; every result must still be bit-identical.

    methods (Static)
        function errors = factorizationContractErrors(space, reference)
            %FACTORIZATIONCONTRACTERRORS Degenerate metrics: radical scaling is an isometry, but not factorable (RuntimeError).
            if reference.RadicalCount == 0
                errors = 0.0;
                return;
            end
            INVALID = nuga.validations.QuadraticChecks.INVALID_OPERATION_EXCEPTION;
            T = @nuga.validations.QuadraticChecks.expectThrows;
            errors = 0.0;
            radicalScaling = nuga.validations.QuadraticChecks.radicalScalingIsometry(reference);
            minusIdentity = -eye(reference.Dimensions);
            if ~space.isMetricIsometry(radicalScaling)
                errors = errors + 1.0;
            end
            errors = errors + T(INVALID, @() space.similitudeFromIsometryMatrix(radicalScaling, 1.0));
            errors = errors + T(INVALID, @() space.similitudeFromIsometryMatrix(minusIdentity, 1.0));
        end

        function errors = inputValidationErrors(space, reference, random)
            %INPUTVALIDATIONERRORS Unmet argument / state contracts of the quadratic-space API (count).
            K = nuga.validations.QuadraticChecks();
            T = @nuga.validations.QuadraticChecks.expectThrows;
            n = reference.Dimensions;
            rank = reference.Rank;
            identity = eye(n);
            wrongSize = eye(n + 1);
            dense = K.randomDense(random, n, n);
            errors = 0.0;
            arg = K.ARGUMENT_EXCEPTION;

            if rank > 0
                errors = errors + T(arg, @() space.similitudeFromIsometryMatrix(dense, 1.0));
            end
            errors = errors + T(arg, @() space.similitudeFromIsometryMatrix(wrongSize, 1.0));
            errors = errors + T(arg, @() space.similitudeFromIsometryMatrix(identity, NaN));
            errors = errors + T(arg, @() space.similitudeFromIsometryMatrix(identity, Inf));

            withNan = eye(n);
            withNan(1, 1) = NaN;
            errors = errors + T(arg, @() space.similitudeFromIsometryMatrix(withNan, 1.0));

            if n >= 2
                errors = errors + T(arg, @() space.similitudeFromBivectorCoefficientsMatrix(dense));
            end
            errors = errors + T(arg, @() space.similitudeFromBivectorCoefficientsMatrix(zeros(n + 1, n + 1)));
            if rank > 0 && n >= 2
                errors = errors + T(arg, @() space.similitudeFromBivectorIsometryGeneratorMatrix(dense));
            end
            errors = errors + T(arg, @() space.similitudeFromBivectorIsometryGeneratorMatrix(zeros(n + 1, n + 1)));

            if rank > 0
                errors = errors + T(arg, @() space.similitudeFromSimilarityMatrix(dense));
            end
            errors = errors + T(arg, @() space.similitudeFromSimilarityMatrix(zeros(n, n)));
            if ~isnan(space.estimateSimilarityScale(zeros(n, n)))
                errors = errors + 1.0;
            end

            if n >= 2
                errors = errors + T(arg, @() space.bivectorSubspaceFromMatrix(dense));
                try
                    zero = space.bivectorSubspaceFromMatrix(zeros(n, n));
                    if ~(zero.Weight == 0.0 && zero.SubspaceDimensions == 2)
                        errors = errors + 1.0;
                    end
                catch ME
                    nuga.validations.QuadraticChecks.rethrowIfMemory(ME);
                    errors = errors + 1.0;
                end
            end

            if n >= 4
                nonSimple = zeros(n, n);
                nonSimple(1, 2) = 1.0;
                nonSimple(2, 1) = -1.0;
                nonSimple(3, 4) = 1.0;
                nonSimple(4, 3) = -1.0;
                errors = errors + T(arg, @() space.bivectorSubspaceFromMatrix(nonSimple));
            end

            errors = errors + T(arg, @() space.randomSimilitude(random.Generator, 0, 1.0));
            errors = errors + T(arg, @() space.randomSimilitude(random.Generator, n + 1, 1.0));
            if rank < n
                errors = errors + T(arg, @() space.randomSimilitude(random.Generator, rank + 1, 1.0));
            end

            if rank > 0
                normal = K.randomNonNullNormal(reference, random, 0.25);
                errors = errors + T(arg, @() space.bivectorFromRotorSimilitude(space.similitude(normal, 1.0)));
            end

            u = K.randomVector(random, n);
            longer = K.randomVector(random, n + 1);
            errors = errors + T(arg, @() space.innerProduct(u, longer));
            errors = errors + T(arg, @() space.distanceSquared(longer, u));

            try
                if space.isMetricIsometry(wrongSize), errors = errors + 1.0; end
                if space.isMetricSkewSymmetric(wrongSize), errors = errors + 1.0; end
                if space.isAntiIsometryMap(wrongSize), errors = errors + 1.0; end
            catch ME
                nuga.validations.QuadraticChecks.rethrowIfMemory(ME);
                errors = errors + 3.0;
            end

            if n >= 2
                vector = space.vector(K.randomVector(random, n));
                errors = errors + T(K.INVALID_OPERATION_EXCEPTION, @() space.similitudeFromBivector(vector, 1.0));
                v1 = K.randomVector(random, n);
                v2 = K.randomVector(random, n);
                plane = space.bivectorSubspace(v1, v2, 0.5);
                errors = errors + T(arg, @() space.similitudeFromBivector(plane, NaN));
            end

            nonSquare = K.randomDense(random, n, n + 1);
            errors = errors + T(arg, @() space.getGeneralizedEigenspaces(nonSquare));
            errors = errors + T(arg, @() space.getStandardEigenspaces(nonSquare));
            errors = errors + T(arg, @() space.getGeneralizedEigenspaces(withNan));
        end

        function err = generatorConversionError(space, reference, random)
            %GENERATORCONVERSIONERROR C <-> L conversions: L = C*M, C = 1/2(LM+ - (LM+)') off the radical, rotor log (10 = error).
            if reference.Rank == 0 || reference.Dimensions < 2
                err = 0.0;
                return;
            end
            K = nuga.validations.QuadraticChecks();
            F = @nuga.validations.QuadraticChecks.frobenius;
            try
                n = reference.Dimensions;
                p = reference.RadicalProjector;
                [c, l] = K.randomGenerator(reference, random, 1.0);
                cNorm = K.pyMax(F(c), 5e-324);
                expected = c - p * c * p;
                err = F(space.bivectorIsometryGeneratorFromCoefficientsMatrix(c) - l) / (cNorm * reference.MetricScale);
                err = err + F(space.bivectorCoefficientsFromIsometryGeneratorMatrix(l) - expected) / cNorm;
                if ~space.isMetricSkewSymmetric(l), err = err + 1.0; end
                if reference.IsNonDegenerate
                    s = K.randomDense(random, n, n);
                    s = s + s.';
                    e = reference.MetricPseudoInverse * s;
                    e = e * (F(l) / K.pyMax(F(e), 5e-324));
                    err = err + F(space.bivectorCoefficientsFromIsometryGeneratorMatrix(l + e) - c) / cNorm;
                    if space.isMetricSkewSymmetric(l + e), err = err + 1.0; end
                end
                [c2, l2] = K.randomGenerator(reference, random, 0.2);
                c2Norm = K.pyMax(F(c2), 5e-324);
                fromRotor = space.bivectorCoefficientsMatrixFromRotorMatrix(K.referenceExp(l2));
                err = err + F(fromRotor - (c2 - p * c2 * p)) / c2Norm;
            catch ME
                nuga.validations.QuadraticChecks.rethrowIfMemory(ME);
                err = 10.0;
            end
        end

        function [mismatches, deviation] = storagePathConsistency(space, random)
            %STORAGEPATHCONSISTENCY Bit mismatches between storage paths of the same data, and the generator deviation.
            %   MATLAB analog of the C# dense-vs-sparse check (Python: lists, Fortran copies,
            %   strided views). The alternative path here is a row vector for the vector API
            %   and the same matrix otherwise.
            K = nuga.validations.QuadraticChecks();
            B = @nuga.validations.QuadraticChecks.bitDiffers;
            n = space.Dimensions;

            ud = withZeros();
            vd = withZeros();
            us = ud.';      % Python ud.tolist()
            vs = vd;        % Python strided view
            mismatches = 0.0;
            ip = space.innerProduct(ud, vd);
            mismatches = mismatches + B(space.innerProduct(us, vs), ip);
            mismatches = mismatches + B(space.innerProduct(ud, vs), ip);
            mismatches = mismatches + B(space.normSquared(us), space.normSquared(ud));
            mismatches = mismatches + B(space.distanceSquared(us, vs), space.distanceSquared(ud, vd));
            if space.isNullVector(us) ~= space.isNullVector(ud), mismatches = mismatches + 1.0; end
            wd = space.getMetricWeightedVector(ud);
            ws = space.getMetricWeightedVector(us);
            for i = 1:n
                mismatches = mismatches + B(ws(i), wd(i));
            end

            k = min(n, 4);
            bd = K.randomDense(random, n, k);
            for j = 1:k
                for i = 1:n
                    if random.next(3) == 0
                        bd(i, j) = 0.0;
                    end
                end
            end
            bs = bd;        % Python np.asfortranarray(bd) / bd.tolist()
            cd = space.getMetricWeightedColumnVectors(bd);
            cs = space.getMetricWeightedColumnVectors(bs);
            gd = space.getMetricGramMatrix(bd);
            gs = space.getMetricGramMatrix(bs);
            for j = 1:k
                for i = 1:n
                    mismatches = mismatches + B(cs(i, j), cd(i, j));
                end
                for i = 1:k
                    mismatches = mismatches + B(gs(i, j), gd(i, j));
                end
            end

            square = K.randomDense(random, n, n);
            if space.isMetricIsometry(square) ~= space.isMetricIsometry(square), mismatches = mismatches + 1.0; end
            c = K.randomSkew(random, n, 1.0);
            for j = 2:n
                for i = 1:j - 1
                    if random.next(3) == 0
                        c(i, j) = 0.0;
                        c(j, i) = 0.0;
                    end
                end
            end
            gDense = space.bivectorIsometryGeneratorFromCoefficientsMatrix(c);
            gOther = space.bivectorIsometryGeneratorFromCoefficientsMatrix(c);
            deviation = K.frobenius(gOther - gDense) / K.pyMax(K.frobenius(gDense), 5e-324);

            function x = withZeros()
                %WITHZEROS Random vector in which some entries are zero.
                x = K.randomVector(random, n);
                for t = 1:n
                    if random.next(3) == 0
                        x(t) = 0.0;
                    end
                end
            end
        end

        function err = randomGeneratorsError(space, reference, random)
            %RANDOMGENERATORSERROR Contracts of the random generators (skew, orthogonal, randomSimilitude); 10 = error.
            F = @nuga.validations.QuadraticChecks.frobenius;
            I = @nuga.validations.QuadraticChecks.isometryError;
            try
                err = 0.0;
                l = space.randomBivectorIsometryGeneratorMatrix(random.Generator);
                ml = reference.Metric * l;
                err = err + F(ml + ml.') / (reference.MetricScale * nuga.validations.QuadraticChecks.pyMax(F(l), 5e-324));
                if ~space.isMetricSkewSymmetric(l), err = err + 1.0; end

                r1 = space.randomOrthonormalMatrix(random.Generator);
                err = err + I(reference, r1) + double(~space.isIsometryMap(r1));
                r0 = space.randomOrthonormalMatrix();
                err = err + I(reference, r0) + double(~space.isIsometryMap(r0));

                if reference.Rank > 0
                    scale = 1.5;
                    k = 1 + random.next(reference.Rank);
                    similitude = space.randomSimilitude(random.Generator, k, scale);
                    err = err + I(reference, similitude.getSimilarityMatrix() / scale);
                    if size(similitude.ReflectionVectorsMatrix, 2) ~= k, err = err + 1.0; end
                    err = err + abs(similitude.ScalingFactor - scale) / scale;
                end

                coefficients = space.randomBivector(random.Generator).CoefficientsMatrix;
                if F(coefficients + coefficients.') ~= 0.0, err = err + 1.0; end
            catch ME
                nuga.validations.QuadraticChecks.rethrowIfMemory(ME);
                err = 10.0;
            end
        end

        function [err, improper] = optimalFrameMapsError(space, reference, random)
            %OPTIMALFRAMEMAPSERROR Fit errors of getOptimalFrame{Rotation,Isometry}Matrix[ViaNewton], and the improper-rotation rate.
            %   [10, 1] on an error.
            if ~reference.IsNonDegenerate || reference.Dimensions < 2
                err = 0.0;
                improper = 0.0;
                return;
            end
            K = nuga.validations.QuadraticChecks();
            n = reference.Dimensions;
            k = min(n, 4);
            try
                a = K.randomDense(random, n, k);
                [~, l] = K.randomGenerator(reference, random, 0.3);
                b = K.referenceExp(l) * a;
                if random.next(2) == 0
                    pick = 1;
                else
                    pick = 3;
                end
                count = bitor(min(reference.Rank, pick), 1);
                reflections = K.randomReflectionProduct(reference, random, count, 0.5);
                bImproper = reflections * a;

                F = @nuga.validations.QuadraticChecks.frobenius;
                fit = @(x, target) nuga.validations.QuadraticChecks.isometryError(reference, x) + F(x * a - target) / max(1.0, F(target));

                rotation = space.getOptimalFrameRotationMatrix(a, b);
                rotationNewton = space.getOptimalFrameRotationMatrixViaNewton(a, b);
                isometry = space.getOptimalFrameIsometryMatrix(a, bImproper);
                isometryNewton = space.getOptimalFrameIsometryMatrixViaNewton(a, bImproper);

                err = fit(rotation, b) + fit(rotationNewton, b) + fit(isometry, bImproper) + fit(isometryNewton, bImproper);
                improper = 0.5 * double(~(det(rotation) > 0.0)) + 0.5 * double(~(det(rotationNewton) > 0.0));
            catch ME
                nuga.validations.QuadraticChecks.rethrowIfMemory(ME);
                err = 10.0;
                improper = 1.0;
            end
        end
    end
end
