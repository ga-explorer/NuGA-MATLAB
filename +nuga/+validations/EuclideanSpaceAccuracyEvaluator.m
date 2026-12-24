classdef EuclideanSpaceAccuracyEvaluator < nuga.validations.GrassmannSpaceAccuracyEvaluator
    %EUCLIDEANSPACEACCURACYEVALUATOR Accuracy and contract benchmarks of nuga.EuclideanQuadraticSpace (port of validations/euclidean_space.py).
    %   Port of Validations/Spaces/EuclideanSpaceAccuracyEvaluator.cs: the Grassmann evaluator
    %   with the metric-aware API names, the nuga.validations.QuadraticChecks helpers and nine
    %   additional benchmarks (metric inverse and determinant, generator conversion, coordinate
    %   transform, accessors, storage kind, derived properties, storage paths). The class
    %   extends nuga.validations.GrassmannSpaceAccuracyEvaluator and overrides exactly the
    %   benchmarks whose C# text differs.
    %
    %   e = nuga.validations.EuclideanSpaceAccuracyEvaluator(dimensions, trials = 1000, seed = 42, verbose = false)
    %   results = nuga.validations.EuclideanSpaceAccuracyEvaluator.runFullBenchmarks(dimensionsList, trials, seed, verbose)

    methods
        function obj = EuclideanSpaceAccuracyEvaluator(dimensions, trials, seed, verbose)
            %EUCLIDEANSPACEACCURACYEVALUATOR EuclideanSpaceAccuracyEvaluator(dimensions, trials = 1000, seed = 42, verbose = false)
            if nargin < 2, trials = []; end
            if nargin < 3, seed = []; end
            if nargin < 4, verbose = []; end
            obj@nuga.validations.GrassmannSpaceAccuracyEvaluator(dimensions, trials, seed, verbose);
            obj.Chk = nuga.validations.QuadraticChecks();
            obj.Space = nuga.EuclideanQuadraticSpace.euclidean(dimensions);
            obj.Reference = nuga.validations.ReferenceMetricContext.fromDiagonalSigns(ones(dimensions, 1));
        end

        % ------------------------------------------------------------------------ metric data
        function runMetricMatrixStructureBenchmark(obj)
            %RUNMETRICMATRIXSTRUCTUREBENCHMARK ||M - I||_F (MetricMatrix property).
            s = nuga.validations.DataStatistics();
            s.add(obj.frobenius(obj.Space.MetricMatrix - eye(obj.N)));
            obj.printResults('Metric Matrix Identity Structure (‖M - I‖_F)', s);
        end

        function runMetricMatrixInverseBenchmark(obj)
            %RUNMETRICMATRIXINVERSEBENCHMARK ||M*M^-1 - I||_F.
            s = nuga.validations.DataStatistics();
            s.add(obj.frobenius(obj.Space.MetricMatrix * obj.Space.MetricMatrixInverse - eye(obj.N)));
            obj.printResults('Metric Matrix Inverse (‖M·M⁻¹ - I‖_F)', s);
        end

        function runMetricMatrixDeterminantBenchmark(obj)
            %RUNMETRICMATRIXDETERMINANTBENCHMARK MetricMatrixDeterminant value / inverse / log against det(M).
            s = nuga.validations.DataStatistics();
            data = obj.Space.MetricMatrixDeterminant;
            logAbs = data(2);
            value = data(3);
            expected = det(obj.Space.MetricMatrix);
            err = abs(value - expected);
            if abs(expected) > obj.Space.Tolerances.Zero
                err = err + abs(1.0 / value - 1.0 / expected);
            end
            if expected > 0
                err = err + abs(logAbs - log(expected));
            end
            s.add(err);
            obj.printResults('Metric Determinant Data (value / inverse / log)', s);
        end

        % ------------------------------------------------------------------ optimal rotations
        function runOptimalFrameRotationMatrixBenchmark(obj)
            %RUNOPTIMALFRAMEROTATIONMATRIXBENCHMARK getOptimalFrameRotationMatrix: isometry + reconstruction error, improper rate.
            s = nuga.validations.DataStatistics();
            proper = nuga.validations.DataStatistics();
            k = min(obj.N, 5);
            m = obj.Space.getMetricMatrix();
            for trial = 1:obj.Trials
                a = obj.rm(obj.N, k);
                b = obj.randomProperRotation() * a;
                r = obj.Space.getOptimalFrameRotationMatrix(a, b);
                s.add(obj.frobenius(r.' * m * r - m) + obj.frobenius(r * a - b) / max(1.0, obj.frobenius(b)));
                proper.add(double(~(det(r) > 0.0)));
            end
            obj.printResults('Optimal Frame Rotation (isometry + reconstruction error)', s);
            obj.printResults('Optimal Frame Rotation (improper result rate, det ≤ 0)', proper);
        end

        function runOptimalSubspaceRotationMatrixBenchmark(obj)
            %RUNOPTIMALSUBSPACEROTATIONMATRIXBENCHMARK getOptimalSubspaceRotationMatrix: isometry + span-mapping error, improper rate.
            s = nuga.validations.DataStatistics();
            proper = nuga.validations.DataStatistics();
            k = min(obj.N, 3);
            m = obj.Space.getMetricMatrix();
            for trial = 1:obj.Trials
                a = obj.rm(obj.N, k);
                b = obj.rm(obj.N, k);
                r = obj.Space.getOptimalSubspaceRotationMatrix(a, b);
                ra = r * a;
                projected = b * (nuga.kernels.Utils.pinv(b) * ra);
                s.add(obj.frobenius(r.' * m * r - m) + obj.frobenius(ra - projected) / obj.frobenius(a));
                proper.add(double(~(det(r) > 0.0)));
            end
            obj.printResults('Optimal Subspace Rotation (isometry + span-mapping error)', s);
            obj.printResults('Optimal Subspace Rotation (improper result rate, det ≤ 0)', proper);
        end

        function runOptimalFrameRotationMatrixViaNewtonBenchmark(obj)
            %RUNOPTIMALFRAMEROTATIONMATRIXVIANEWTONBENCHMARK getOptimalFrameRotationMatrixViaNewton on random and rotated frames.
            s = nuga.validations.DataStatistics();
            proper = nuga.validations.DataStatistics();
            k = min(obj.N, 4);
            m = obj.Space.getMetricMatrix();
            for trial = 1:obj.Trials
                a1 = obj.rm(obj.N, k);
                b1 = obj.rm(obj.N, k);
                r1 = obj.Space.getOptimalFrameRotationMatrixViaNewton(a1, b1);
                a2 = obj.rm(obj.N, k);
                b2 = obj.randomProperRotation() * a2;
                r2 = obj.Space.getOptimalFrameRotationMatrixViaNewton(a2, b2);
                err = obj.frobenius(r1.' * m * r1 - m) + obj.frobenius(r2.' * m * r2 - m);
                err = err + obj.frobenius(r2 * a2 - b2) / max(1.0, obj.frobenius(b2));
                s.add(err);
                proper.add(0.5 * double(~(det(r1) > 0.0)) + 0.5 * double(~(det(r2) > 0.0)));
            end
            obj.printResults('Optimal Frame Rotation via Newton (isometry + reconstruction error)', s);
            obj.printResults('Optimal Frame Rotation via Newton (improper result rate, det ≤ 0)', proper);
        end

        function runOptimalFrameMapsBenchmark(obj)
            %RUNOPTIMALFRAMEMAPSBENCHMARK Space optimal frame maps (+ViaNewton) reconstruction and improper rate.
            s = nuga.validations.DataStatistics();
            improper = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials
                [e, i] = obj.Chk.optimalFrameMapsError(obj.Space, obj.Reference, obj.Random);
                s.add(e);
                improper.add(i);
            end
            obj.printResults('Optimal Frame Rotation/Isometry (+ViaNewton) reconstruction (isometry variants were untested)', s);
            obj.printResults('Optimal Frame Rotation/Isometry (improper rotation rate)', improper);
        end

        % -------------------------------------------------------------------- subspace creation
        function runHyperplaneFromEuclideanNormalBenchmark(obj)
            %RUNHYPERPLANEFROMEUCLIDEANNORMALBENCHMARK hyperplaneFromEuclideanNormal: grade, orthogonality, weight.
            s = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials
                normal = obj.rv();
                weight = 2.0;
                hyper = obj.Space.hyperplaneFromEuclideanNormal(normal, weight);
                err = double(hyper.SubspaceDimensions ~= obj.N - 1);
                err = err + sum(abs(normal.' * hyper.BasisMatrix));
                err = err + abs(hyper.Weight - weight * norm(normal));
                s.add(err);
            end
            obj.printResults('Hyperplane From Euclidean Normal', s);
        end

        function runSimilitudeFromBivectorMatrixBenchmark(obj)
            %RUNSIMILITUDEFROMBIVECTORMATRIXBENCHMARK ||R - exp(L)|| for similitudeFromBivectorIsometryGeneratorMatrix.
            s = nuga.validations.DataStatistics();
            m = obj.Space.getMetricMatrix();
            sqrtN = sqrt(obj.N);
            for trial = 1:obj.Trials
                l = obj.Space.randomBivector(obj.Random.Generator).getIsometryGeneratorMatrix();
                sim = obj.Space.similitudeFromBivectorIsometryGeneratorMatrix(l);
                r = sim.getSimilarityMatrix();
                err = obj.frobenius(r - obj.Chk.referenceExp(l)) / sqrtN;
                err = err + obj.frobenius(r.' * m * r - m) + abs(sim.ScalingFactor - 1.0);
                s.add(err);
            end
            obj.printResults('Similitude From Bivector Isometry Generator Matrix (‖R - exp(L)‖)', s);
        end

        % ----------------------------------------------------------------------- new benchmarks
        function runBivectorGeneratorConversionBenchmark(obj)
            %RUNBIVECTORGENERATORCONVERSIONBENCHMARK generatorConversionError per trial.
            s = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials
                s.add(obj.Chk.generatorConversionError(obj.Space, obj.Reference, obj.Random));
            end
            obj.printResults('Bivector ↔ Generator Conversion (identity, symmetric part discarded, rotor log)', s);
        end

        function runMetricCoordinateTransformBenchmark(obj)
            %RUNMETRICCOORDINATETRANSFORMBENCHMARK L'L = M with unit diagonal.
            s = nuga.validations.DataStatistics();
            lt = obj.Space.getMetricCoordinateTransform();
            err = sum(abs(diag(lt) - 1.0));
            err = err + obj.frobenius(lt.' * lt - obj.Space.MetricMatrix);
            s.add(err);
            obj.printResults('Metric Coordinate Transform (LᵀL = M)', s);
        end

        function runValidityAndMatrixItemsBenchmark(obj)
            %RUNVALIDITYANDMATRIXITEMSBENCHMARK isValid and the metric item accessors.
            s = nuga.validations.DataStatistics();
            err = double(~obj.Space.isValid());
            for i = 1:obj.N
                err = err + abs(obj.Space.metricMatrixDiagonalItem(i) - 1.0);
                for j = 1:obj.N
                    err = err + abs(obj.Space.metricMatrixItem(i, j) - double(i == j));
                end
            end
            s.add(err);
            obj.printResults('Validity & Metric Matrix Item Accessors', s);
        end

        function runMetricMatrixAccessorConsistencyBenchmark(obj)
            %RUNMETRICMATRIXACCESSORCONSISTENCYBENCHMARK getMetricMatrix[Inverse]() agree with the properties.
            s = nuga.validations.DataStatistics();
            err = obj.frobenius(obj.Space.getMetricMatrix() - obj.Space.MetricMatrix);
            err = err + obj.frobenius(obj.Space.getMetricMatrixInverse() - obj.Space.MetricMatrixInverse);
            s.add(err);
            obj.printResults('Metric Matrix Accessor Consistency', s);
        end

        function runStorageKindBenchmark(obj)
            %RUNSTORAGEKINDBENCHMARK MetricMatrixKind is EUCLIDEAN.
            s = nuga.validations.DataStatistics();
            s.add(double(obj.Space.MetricMatrixKind ~= nuga.QuadraticSpaceMetricMatrixKind.EUCLIDEAN));
            obj.printResults('Storage Kind Is Euclidean', s);
        end

        function runDerivedPropertiesBenchmark(obj)
            %RUNDERIVEDPROPERTIESBENCHMARK Derived and classification properties of M = I.
            sp = obj.Space;
            s = nuga.validations.DataStatistics();
            err = 0.0;
            err = err + double(sp.IsNonEuclidean ~= ~sp.IsEuclidean);
            err = err + double(sp.IsNonEuclideanDiagonal ~= (sp.IsDiagonal && ~sp.IsEuclidean));
            err = err + double(sp.IsNonDiagonal ~= ~sp.IsDiagonal);
            err = err + double(~sp.IsEuclidean);
            err = err + double(~sp.IsDiagonal);
            err = err + double(~sp.IsPositiveDefinite);
            err = err + double(~sp.IsDefinite);
            err = err + double(sp.IsNegativeDefinite);
            err = err + double(sp.IsDegenerate);
            err = err + double(sp.IsGalilean);
            err = err + double(sp.IsMinkowski);
            err = err + double(sp.MetricRank ~= obj.N);
            if obj.N > 0
                err = err + abs(sp.MetricEntryScale - 1.0);
            end
            s.add(err);
            obj.printResults('Derived & Classification Properties Consistency', s);
        end

        function runStoragePathConsistencyBenchmark(obj)
            %RUNSTORAGEPATHCONSISTENCYBENCHMARK storagePathConsistency per trial (10 = error).
            mism = nuga.validations.DataStatistics();
            dev = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials
                try
                    [m, d] = obj.Chk.storagePathConsistency(obj.Space, obj.Random);
                    mism.add(m);
                    dev.add(d);
                catch
                    mism.add(10.0);
                    dev.add(10.0);
                end
            end
            obj.printResults('Storage Paths: dense vs sparse (bit mismatches)', mism);
            obj.printResults('Storage Paths: generator dense vs sparse (relative deviation)', dev);
        end

        % ---------------------------------------------------------------- cross-representation
        function runCrossRepresentationConsistencyBenchmark(obj)
            %RUNCROSSREPRESENTATIONCONSISTENCYBENCHMARK Euclidean vs Canonical/Sylvester/Witt: bit-identical products and decisions.
            K = obj.Chk;
            n = obj.N;
            rnd = obj.Random;
            canonical = nuga.CanonicalQuadraticSpace.euclidean(n);
            sylvester = nuga.SylvesterQuadraticSpace.euclidean(n);
            witt = nuga.WittQuadraticSpace.euclidean(n);
            others = {canonical, sylvester, witt};
            space = obj.Space;
            bm = @nuga.validations.GrassmannSpaceAccuracyEvaluator.bitMismatches;
            bitsS = nuga.validations.DataStatistics();
            decisionsS = nuga.validations.DataStatistics();
            deviationS = nuga.validations.DataStatistics();
            isoTol = max(space.Tolerances.Geometric, 64.0 * K.MACHINE_EPSILON * max(1, n));
            for trial = 1:obj.Trials
                try
                    bits = 0.0;
                    decisions = 0.0;
                    u = K.randomWideRangeArray(rnd, n);
                    v = K.randomWideRangeArray(rnd, n);
                    b = obj.rm(n, min(n, 4));
                    r = K.referenceExp(K.randomSkew(rnd, n, 1.0));
                    nearIsometry = (1.0 + 2.0 * rnd.nextDouble() * isoTol) * r;
                    nearZero = v * (2.0 * rnd.nextDouble() * space.Tolerances.Zero / norm(v));
                    skew = K.randomSkew(rnd, n, 1.0);
                    symmetric = K.randomDense(rnd, n, n);
                    nearSkew = skew + (rnd.nextDouble() * space.Tolerances.Zero) * (symmetric + symmetric.');
                    for t = 1:numel(others)
                        other = others{t};
                        bits = bits + double(space.innerProduct(u, v) ~= other.innerProduct(u, v));
                        bits = bits + double(space.normSquared(v) ~= other.normSquared(v));
                        bits = bits + double(space.distanceSquared(u, v) ~= other.distanceSquared(u, v));
                        bits = bits + bm(space.getMetricGramMatrix(b), other.getMetricGramMatrix(b));
                        decisions = decisions + double(space.isMetricIsometry(nearIsometry) ~= other.isMetricIsometry(nearIsometry));
                        decisions = decisions + double(space.isNullVector(nearZero) ~= other.isNullVector(nearZero));
                        decisions = decisions + double(space.isMetricSkewSymmetric(nearSkew) ~= other.isMetricSkewSymmetric(nearSkew));
                    end
                    if n >= 2
                        planeBasis = K.randomOrthonormalColumns(rnd, n, 2);
                        weight = 4.0 * rnd.nextDouble() - 2.0;
                        normals = space.similitudeFromBivector(space.subspace(planeBasis, weight, true)).ReflectionVectorsMatrix;
                        for t = 1:numel(others)
                            other = others{t};
                            bits = bits + bm(other.similitudeFromBivector(other.subspace(planeBasis, weight, true)).ReflectionVectorsMatrix, normals);
                        end
                    end
                    genNormals = space.similitudeFromBivectorIsometryGeneratorMatrix(skew).ReflectionVectorsMatrix;
                    bits = bits + bm(canonical.similitudeFromBivectorIsometryGeneratorMatrix(skew).ReflectionVectorsMatrix, genNormals);
                    bits = bits + bm(witt.similitudeFromBivectorIsometryGeneratorMatrix(skew).ReflectionVectorsMatrix, genNormals);
                    perturbed = skew + 1e-3 * symmetric;
                    coefficients = space.bivectorCoefficientsFromIsometryGeneratorMatrix(perturbed);
                    bits = bits + bm(canonical.bivectorCoefficientsFromIsometryGeneratorMatrix(perturbed), coefficients);
                    bits = bits + bm(witt.bivectorCoefficientsFromIsometryGeneratorMatrix(perturbed), coefficients);
                    bitsS.add(bits);
                    decisionsS.add(decisions);
                    expected = space.similitudeFromBivectorIsometryGeneratorMatrix(skew).getSimilarityMatrix();
                    deviation = obj.frobenius(sylvester.similitudeFromBivectorIsometryGeneratorMatrix(skew).getSimilarityMatrix() - expected) / sqrt(n);
                    logE = space.bivectorIsometryGeneratorMatrixFromRotorMatrix(r);
                    for t = 1:numel(others)
                        deviation = deviation + obj.frobenius(others{t}.bivectorIsometryGeneratorMatrixFromRotorMatrix(r) - logE) ...
                            / max(1.0, obj.frobenius(logE));
                    end
                    deviationS.add(deviation);
                catch
                    bitsS.add(10.0);
                    decisionsS.add(10.0);
                    deviationS.add(10.0);
                end
            end
            obj.printResults('Cross-Representation: Euclidean vs Canonical/Sylvester/Witt (bit mismatches)', bitsS);
            obj.printResults('Cross-Representation: decisions near thresholds (disagreements)', decisionsS);
            obj.printResults('Cross-Representation: Sylvester exp and all logs (relative deviation)', deviationS);
        end
    end

    methods (Hidden)
        function g = benchmarkNames(obj)
            %BENCHMARKNAMES The Grassmann list with the Euclidean replacements and insertions (Python benchmarks()).
            g = benchmarkNames@nuga.validations.GrassmannSpaceAccuracyEvaluator(obj);
            g{strcmp(g, 'runHyperplaneFromGrassmannNormalBenchmark')} = 'runHyperplaneFromEuclideanNormalBenchmark';
            A = @nuga.validations.EuclideanSpaceAccuracyEvaluator.after;
            g = A(g, 'runMetricMatrixStructureBenchmark', {'runMetricMatrixInverseBenchmark', 'runMetricMatrixDeterminantBenchmark'});
            g = A(g, 'runBivectorFromRotorSimilitudeBenchmark', {'runBivectorGeneratorConversionBenchmark'});
            g = A(g, 'runGeneralizedEigenspacesBenchmark', {'runMetricCoordinateTransformBenchmark'});
            g = A(g, 'runGaTextAndLatexBenchmark', {'runValidityAndMatrixItemsBenchmark', 'runMetricMatrixAccessorConsistencyBenchmark'});
            g = A(g, 'runRandomGeneratorContractsBenchmark', {'runStorageKindBenchmark'});
            g = A(g, 'runSimilitudeWithNormalsBenchmark', {'runDerivedPropertiesBenchmark'});
            g = A(g, 'runKernelDeterminismBenchmark', {'runStoragePathConsistencyBenchmark'});
        end
    end

    methods (Static)
        function results = runFullBenchmarks(dimensionsList, trials, seed, verbose, minDimensions, maxDimensions)
            %RUNFULLBENCHMARKS Run the evaluator for each dimension (default minDimensions..maxDimensions = 2..13); cell of results.
            if nargin < 2 || isempty(trials), trials = 1000; end
            if nargin < 3 || isempty(seed), seed = 42; end
            if nargin < 4 || isempty(verbose), verbose = true; end
            if nargin < 5 || isempty(minDimensions), minDimensions = 2; end
            if nargin < 6 || isempty(maxDimensions), maxDimensions = 13; end
            if nargin < 1 || isempty(dimensionsList)
                dimensionsList = minDimensions:maxDimensions;
            end
            results = {};
            for n = dimensionsList(:).'
                evaluator = nuga.validations.EuclideanSpaceAccuracyEvaluator(n, trials, seed, verbose);
                results = [results, evaluator.runFullBenchmark()]; %#ok<AGROW>
            end
        end
    end

    methods (Static, Hidden)
        function g = after(g, name, extra)
            %AFTER Insert the names in extra right after name (Python local helper after()).
            i = find(strcmp(g, name), 1);
            if isempty(i)
                error('nuga:StopIteration', '%s', name);
            end
            g = [g(1:i), extra, g(i + 1:end)];
        end
    end
end
