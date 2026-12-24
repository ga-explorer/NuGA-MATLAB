classdef GrassmannSpaceAccuracyEvaluator < nuga.validations.EvaluatorBase
    %GRASSMANNSPACEACCURACYEVALUATOR Accuracy and contract benchmarks of nuga.GrassmannSpace (port of validations/grassmann_space.py).
    %   Port of Validations/Spaces/GrassmannSpaceAccuracyEvaluator.cs. Every benchmark keeps the
    %   C# reference formula, error definition and report line. Differences from C# (as in
    %   Python): RunAlignBasesBenchmark builds the map from the returned orthogonal matrix S
    %   (aligned = S*source); RunMetricWeightedVector/Columns call getMetricWeightedVector /
    %   getMetricWeightedColumnVectors; the cross-representation benchmark compares with the
    %   Canonical, Sylvester and Witt spaces.
    %
    %   e = nuga.validations.GrassmannSpaceAccuracyEvaluator(dimensions, trials = 1000, seed = 42, verbose = false)
    %   results = e.runFullBenchmark()                  (cell of nuga.validations.BenchmarkResult)
    %   results = nuga.validations.GrassmannSpaceAccuracyEvaluator.runFullBenchmarks(dimensionsList, trials, seed, verbose)
    %
    %   Porting notes
    %   - The Python class attribute chk (the checks module) is the Hidden property Chk, an
    %     instance of nuga.validations.GrassmannChecks (nuga.validations.QuadraticChecks in
    %     EuclideanSpaceAccuracyEvaluator) whose Static methods are called through it.
    %   - benchmarks() builds its function handles from the Hidden benchmarkNames(), the list
    %     of benchmark method names in Python order; subclasses edit that list (Python edits
    %     the list of bound methods and finds entries by __name__).
    %   - Loops over trials whose index enters a check (case index, grade) run over the
    %     0-based trial numbers, as in Python.
    %   - The module functions of grassmann_space.py are Static methods.

    properties (SetAccess = protected)
        Space           % the space under test (nuga.GrassmannSpace)
        Reference       % nuga.validations.ReferenceMetricContext of the identity metric
    end

    properties (Hidden, SetAccess = protected)
        Chk             % checks class instance (Python class attribute chk)
    end

    properties (Dependent)
        N               % Dimensions
    end

    methods
        function obj = GrassmannSpaceAccuracyEvaluator(dimensions, trials, seed, verbose)
            %GRASSMANNSPACEACCURACYEVALUATOR GrassmannSpaceAccuracyEvaluator(dimensions, trials = 1000, seed = 42, verbose = false)
            if nargin < 2, trials = []; end
            if nargin < 3, seed = []; end
            if nargin < 4, verbose = []; end
            obj@nuga.validations.EvaluatorBase(dimensions, trials, seed, verbose);
            obj.Chk = nuga.validations.GrassmannChecks();
            obj.Space = nuga.GrassmannSpace.grassmann(dimensions);
            obj.Reference = nuga.validations.ReferenceMetricContext.fromDiagonalSigns(ones(dimensions, 1));
        end

        function n = get.N(obj)
            n = obj.Dimensions;
        end

        function list = benchmarks(obj)
            %BENCHMARKS Cell of function handles, one per benchmark, in report order.
            names = obj.benchmarkNames();
            list = cell(1, numel(names));
            for i = 1:numel(names)
                name = names{i};
                list{i} = @() feval(name, obj);
            end
        end

        % =================================================================== 1. Metric properties
        function runMetricMatrixStructureBenchmark(obj)
            %RUNMETRICMATRIXSTRUCTUREBENCHMARK ||M - I||_F.
            s = nuga.validations.DataStatistics();
            s.add(obj.frobenius(obj.Space.getMetricMatrix() - eye(obj.N)));
            obj.printResults('Metric Matrix Identity Structure (‖M - I‖_F)', s);
        end

        % =================================================================== 2. Inner product etc.
        function runInnerProductFormulaBenchmark(obj)
            %RUNINNERPRODUCTFORMULABENCHMARK |<u,v> - sum u_i v_i|.
            s = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials
                u = obj.rv();
                v = obj.rv();
                expected = 0.0;
                for i = 1:obj.N
                    expected = expected + u(i) * v(i);
                end
                s.add(abs(obj.Space.innerProduct(u, v) - expected));
            end
            obj.printResults('Inner Product Formula (|⟨u,v⟩ - Σuᵢvᵢ|)', s);
        end

        function runNormSquaredConsistencyBenchmark(obj)
            %RUNNORMSQUAREDCONSISTENCYBENCHMARK |normSquared(v) - <v,v>|.
            s = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials
                v = obj.rv();
                s.add(abs(obj.Space.normSquared(v) - obj.Space.innerProduct(v, v)));
            end
            obj.printResults('Norm Squared Consistency (|‖v‖² - ⟨v,v⟩|)', s);
        end

        function runDistanceSquaredFormulaBenchmark(obj)
            %RUNDISTANCESQUAREDFORMULABENCHMARK |d^2 - <u-v,u-v>|.
            s = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials
                u = obj.rv();
                v = obj.rv();
                d = u - v;
                s.add(abs(obj.Space.distanceSquared(u, v) - obj.Space.innerProduct(d, d)));
            end
            obj.printResults('Distance Squared Formula (|d² - ⟨u-v,u-v⟩|)', s);
        end

        function runDistanceNormRelationBenchmark(obj)
            %RUNDISTANCENORMRELATIONBENCHMARK |d - sqrt|d^2|| + |norm - sqrt|norm^2||.
            s = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials
                u = obj.rv();
                v = obj.rv();
                distErr = abs(obj.Space.distance(u, v) - sqrt(abs(obj.Space.distanceSquared(u, v))));
                normErr = abs(obj.Space.norm(u) - sqrt(abs(obj.Space.normSquared(u))));
                s.add(distErr + normErr);
            end
            obj.printResults('Distance/Norm Relation (|d-√d²| + |‖v‖-√‖v‖²|)', s);
        end

        function runNullVectorDetectionBenchmark(obj)
            %RUNNULLVECTORDETECTIONBENCHMARK Wrong isNullVector decisions per trial.
            s = nuga.validations.DataStatistics();
            zeroTol = obj.Space.Tolerances.Zero;
            zeroVector = zeros(obj.N, 1);
            for trial = 1:obj.Trials
                v = obj.rv();
                direction = v / norm(v);
                m = 0.0;
                m = m + double(~obj.Space.isNullVector(zeroVector));
                m = m + double(~obj.Space.isNullVector(direction * (0.5 * zeroTol)));
                m = m + double(obj.Space.isNullVector(direction * (2.0 * zeroTol)));
                m = m + double(obj.Space.isNullVector(v));
                s.add(m);
            end
            obj.printResults('Null Vector Detection (wrong decisions per trial)', s);
        end

        % =================================================================== 3. Basis construction
        function runBasisSubspaceParamsBenchmark(obj)
            %RUNBASISSUBSPACEPARAMSBENCHMARK basisSubspace(1, n/2 + 1, n) structure.
            s = nuga.validations.DataStatistics();
            n = obj.N;
            indices = unique([1, floor(n / 2) + 1, n], 'stable');
            sub = obj.Space.basisSubspace(indices);
            err = double(sub.SubspaceDimensions ~= numel(indices));
            if sub.SubspaceDimensions == numel(indices)
                basis = sub.BasisMatrix;
                for r = 1:n
                    for c = 1:numel(indices)
                        err = err + abs(basis(r, c) - double(r == indices(c)));
                    end
                end
            end
            s.add(err);
            obj.printResults('Basis Subspace From Explicit Indices', s);
        end

        function runBasisVectorBenchmark(obj)
            %RUNBASISVECTORBENCHMARK max |e_ij - delta_ij|.
            s = nuga.validations.DataStatistics();
            maxErr = 0.0;
            for i = 1:obj.N
                e = obj.Space.basisVector(i);
                for j = 1:obj.N
                    maxErr = max(maxErr, abs(e(j) - double(i == j)));
                end
            end
            s.add(maxErr);
            obj.printResults('Basis Vector Structure (max |eᵢⱼ - δᵢⱼ|)', s);
        end

        function runBasisColumnVectorsBenchmark(obj)
            %RUNBASISCOLUMNVECTORSBENCHMARK max |M_ij - delta| of basisColumnVectors(1..min(n,3)).
            s = nuga.validations.DataStatistics();
            indices = 1:min(obj.N, 3);
            mat = obj.Space.basisColumnVectors(indices);
            maxErr = 0.0;
            for col = 1:numel(indices)
                for row = 1:obj.N
                    maxErr = max(maxErr, abs(mat(row, col) - double(row == indices(col))));
                end
            end
            s.add(maxErr);
            obj.printResults('Basis Column Vectors Structure (max |Mᵢⱼ - δ|)', s);
        end

        function runConcatenateBasesBenchmark(obj)
            %RUNCONCATENATEBASESBENCHMARK sum |combined - subspace bases|.
            s = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials
                count = min(obj.N, 4);
                subspaces = cell(1, count);
                for k = 1:count
                    subspaces{k} = obj.Space.subspace(obj.Random.orthogonalMatrix(obj.N, k), 1.0, true);
                end
                combined = obj.Space.concatenateBases(subspaces{:});
                err = 0.0;
                offset = 0;
                for t = 1:count
                    sub = subspaces{t};
                    k = sub.SubspaceDimensions;
                    err = err + sum(abs(combined(:, offset + 1:offset + k) - sub.BasisMatrix), 'all');
                    offset = offset + k;
                end
                s.add(err);
            end
            obj.printResults('Concatenate Bases Consistency (Σ|combined - subspace|)', s);
        end

        % =================================================================== 4. Metric-weighted ops
        function runMetricWeightedVectorBenchmark(obj)
            %RUNMETRICWEIGHTEDVECTORBENCHMARK ||M*v - getMetricWeightedVector(v)||.
            s = nuga.validations.DataStatistics();
            m = obj.Space.getMetricMatrix();
            for trial = 1:obj.Trials
                v = obj.rv();
                s.add(norm(obj.Space.getMetricWeightedVector(v) - m * v));
            end
            obj.printResults('Metric-Weighted Vector (‖M·v - result‖₂)', s);
        end

        function runMetricWeightedColumnsBenchmark(obj)
            %RUNMETRICWEIGHTEDCOLUMNSBENCHMARK ||M*B - getMetricWeightedColumnVectors(B)||_F.
            s = nuga.validations.DataStatistics();
            m = obj.Space.getMetricMatrix();
            cols = min(obj.N, 5);
            for trial = 1:obj.Trials
                b = obj.rm(obj.N, cols);
                s.add(obj.frobenius(obj.Space.getMetricWeightedColumnVectors(b) - m * b));
            end
            obj.printResults('Metric-Weighted Columns (‖M·B - result‖_F)', s);
        end

        function runMetricGramMatrixBenchmark(obj)
            %RUNMETRICGRAMMATRIXBENCHMARK ||G - B'MB||_F.
            s = nuga.validations.DataStatistics();
            m = obj.Space.getMetricMatrix();
            cols = min(obj.N, 4);
            for trial = 1:obj.Trials
                b = obj.rm(obj.N, cols);
                s.add(obj.frobenius(obj.Space.getMetricGramMatrix(b) - b.' * m * b));
            end
            obj.printResults('Metric Gram Matrix (‖G - BᵀMB‖_F)', s);
        end

        function runReciprocalFrameBenchmark(obj)
            %RUNRECIPROCALFRAMEBENCHMARK ||A'M*A_recip - I||_F.
            s = nuga.validations.DataStatistics();
            m = obj.Space.getMetricMatrix();
            cols = min(obj.N, 4);
            for trial = 1:obj.Trials
                a = obj.rm(obj.N, cols);
                rec = obj.Space.getReciprocalFrame(a);
                s.add(obj.frobenius(a.' * m * rec - eye(cols)));
            end
            obj.printResults('Reciprocal Frame (‖AᵀM·A_recip - I‖_F)', s);
        end

        % =================================================================== 5. Orthogonality
        function runMetricOrthonormalityBenchmark(obj)
            %RUNMETRICORTHONORMALITYBENCHMARK Gram-Schmidt frame: ||Gram - I||_F + isOrthonormal mismatch.
            s = nuga.validations.DataStatistics();
            k = min(obj.N, 3);
            zero = obj.Space.Tolerances.Zero;
            for trial = 1:obj.Trials
                ortho = obj.rm(obj.N, k);
                for j = 1:k
                    for i = 1:j - 1
                        dt = obj.Space.innerProduct(ortho(:, j), ortho(:, i));
                        normI = obj.Space.normSquared(ortho(:, i));
                        if abs(normI) > zero
                            ortho(:, j) = ortho(:, j) - (dt / normI) * ortho(:, i);
                        end
                    end
                    normJ = obj.Space.normSquared(ortho(:, j));
                    if abs(normJ) > zero
                        ortho(:, j) = ortho(:, j) * (1.0 / sqrt(abs(normJ)));
                    end
                end
                gramErr = obj.frobenius(obj.Space.getMetricGramMatrix(ortho) - eye(k));
                s.add(gramErr + double(~obj.Space.isOrthonormal(ortho)));
            end
            obj.printResults('Metric Orthonormality (‖Gram-I‖_F + predicate mismatch)', s);
        end

        function runAlignBasesBenchmark(obj)
            %RUNALIGNBASESBENCHMARK alignBases: isometry + alignment + mapping error.
            s = nuga.validations.DataStatistics();
            k = min(obj.N, 3);
            m = obj.Space.getMetricMatrix();
            for trial = 1:obj.Trials
                bs = obj.Space.randomBivector(obj.Random.Generator) * 1.5;
                source = bs.expAsMatrix();
                source = source(:, 1:k);
                bt = obj.Space.randomBivector(obj.Random.Generator) * 0.1;
                target = bt.expAsMatrix() * source;
                [aligned, t] = obj.Space.alignBases(source, target);
                targetNorm = obj.frobenius(target);
                iso = obj.frobenius(t.' * m * t - m);
                alignment = obj.frobenius(aligned - target) / targetNorm;
                mapping = obj.frobenius(t * source - aligned) / targetNorm;
                s.add(iso + alignment + mapping);
            end
            obj.printResults('Align Bases (isometry + alignment + mapping error)', s);
        end

        % =================================================================== 6. Isometry / similarity
        function runIsometryMapBenchmark(obj)
            %RUNISOMETRYMAPBENCHMARK ||R'MR - M||_F + isIsometry decision errors.
            s = nuga.validations.DataStatistics();
            m = obj.Space.getMetricMatrix();
            for trial = 1:obj.Trials
                r = obj.Space.randomBivector(obj.Random.Generator).expAsMatrix();
                q = obj.Random.orthogonalMatrix(obj.N);
                err = obj.frobenius(r.' * m * r - m);
                err = err + double(~obj.Space.isIsometry(r));
                err = err + double(~obj.Space.isIsometry(q));
                err = err + double(obj.Space.isIsometry((1.0 + 1e-3) * q));
                s.add(err);
            end
            obj.printResults('Isometry Map (‖RᵀMR - M‖_F + predicate errors)', s);
        end

        function runIsometryMapRejectionBenchmark(obj)
            %RUNISOMETRYMAPREJECTIONBENCHMARK False-positive rate of isIsometry on random matrices.
            s = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials
                s.add(double(obj.Space.isIsometry(obj.rm(obj.N, obj.N))));
            end
            obj.printResults('Isometry Map Rejection (false-positive rate)', s);
        end

        function runAntiIsometryMapBenchmark(obj)
            %RUNANTIISOMETRYMAPBENCHMARK isAntiIsometry(-I) must be false (M = I).
            s = nuga.validations.DataStatistics();
            s.add(double(obj.Space.isAntiIsometry(-eye(obj.N))));
            obj.printResults('Anti-Isometry Rejection of -I', s);
        end

        function runAntiIsometryMapRobustnessBenchmark(obj)
            %RUNANTIISOMETRYMAPROBUSTNESSBENCHMARK Error rate of isAntiIsometry on random matrices.
            s = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials
                a = obj.rm(obj.N, obj.N);
                try
                    obj.Space.isAntiIsometry(a);
                    s.add(0.0);
                catch
                    s.add(1.0);
                end
            end
            obj.printResults('Anti-Isometry Robustness (exception rate)', s);
        end

        function runSimilarityMapRatioBenchmark(obj)
            %RUNSIMILARITYMAPRATIOBENCHMARK getSimilarityMapRatio of s*Q: relative residual + |sigma - s^2|/s^2.
            s = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials
                scale = 1.0 + obj.Random.nextDouble();
                sq = scale * scale;
                [residual, sigma] = obj.Space.getSimilarityMapRatio(scale * obj.Random.orthogonalMatrix(obj.N));
                s.add(residual / sq + abs(sigma - sq) / sq);
            end
            obj.printResults('Similarity Map Ratio (relative residual + |σ-scale²|/scale²)', s);
        end

        function runSimilarityMapRatioRobustnessBenchmark(obj)
            %RUNSIMILARITYMAPRATIOROBUSTNESSBENCHMARK NaN rate of the ratio on random matrices.
            s = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials
                [~, sigma] = obj.Space.getSimilarityMapRatio(obj.rm(obj.N, obj.N));
                s.add(double(isnan(sigma)));
            end
            obj.printResults('Similarity Map Ratio Robustness (NaN rate)', s);
        end

        function runEstimateSimilarityScaleBenchmark(obj)
            %RUNESTIMATESIMILARITYSCALEBENCHMARK |s - est|/s + |s^2 - est^2|/s^2.
            s = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials
                scale = 1.0 + obj.Random.nextDouble();
                sq = scale * scale;
                m = scale * obj.Random.orthogonalMatrix(obj.N);
                est = obj.Space.estimateSimilarityScale(m);
                estSq = obj.Space.estimateSimilarityScaleSquared(m);
                s.add(abs(est - scale) / scale + abs(estSq - sq) / sq);
            end
            obj.printResults('Estimate Similarity Scale (|s-est|/s + |s²-est²|/s²)', s);
        end

        function runExpImageDecisionBenchmark(obj)
            %RUNEXPIMAGEDECISIONBENCHMARK Wrong isBivectorExp decisions per trial (10 = error).
            s = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials
                try
                    s.add(obj.Chk.expImageDecisionErrors(obj.Space, obj.Reference, obj.Random));
                catch
                    s.add(10.0);
                end
            end
            obj.printResults('IsBivectorExp (det sign, −I parity, reflection products)', s);
        end

        function runSimilarityMapDetectionBenchmark(obj)
            %RUNSIMILARITYMAPDETECTIONBENCHMARK 2I and s*Q accepted with sigma; random matrices rejected.
            s = nuga.validations.DataStatistics();
            n = obj.N;
            for trial = 1:obj.Trials
                [ok, sigma] = obj.Space.isSimilarity(2.0 * eye(n));
                err = double(~ok);
                if isnan(sigma)
                    err = err + 1.0;
                else
                    err = err + abs(sigma - 4.0) / 4.0;
                end
                scale = 0.5 + 1.5 * obj.Random.nextDouble();
                count = 1 + 2 * obj.Random.next(max(1, floor((n + 1) / 2)));
                q = obj.Chk.randomReflectionProduct(obj.Reference, obj.Random, count, 0.5);
                [ok2, sigma2] = obj.Space.isSimilarity(scale * q);
                err = err + double(~ok2);
                err = err + abs(sigma2 - scale * scale) / (scale * scale);
                err = err + double(obj.Space.isSimilarity(obj.rm(n, n)));
                s.add(err);
            end
            obj.printResults('Similarity Map Detection (2·I, s·Q accepted with σ; random rejected)', s);
        end

        % =================================================================== 7. Optimal rotations
        function runOptimalFrameRotationMatrixBenchmark(obj)
            %RUNOPTIMALFRAMEROTATIONMATRIXBENCHMARK Kabsch rotation: isometry + reconstruction error, improper rate.
            s = nuga.validations.DataStatistics();
            proper = nuga.validations.DataStatistics();
            k = min(obj.N, 5);
            m = obj.Space.getMetricMatrix();
            for trial = 1:obj.Trials
                a = obj.rm(obj.N, k);
                b = obj.randomProperRotation() * a;
                r = nuga.kernels.Linalg.optimalEuclideanFrameRotation(a, b);
                s.add(obj.frobenius(r.' * m * r - m) + obj.frobenius(r * a - b) / max(1.0, obj.frobenius(b)));
                proper.add(double(~(det(r) > 0.0)));
            end
            obj.printResults('Optimal Frame Rotation (isometry + reconstruction error)', s);
            obj.printResults('Optimal Frame Rotation (improper result rate, det ≤ 0)', proper);
        end

        function runOptimalSubspaceRotationMatrixBenchmark(obj)
            %RUNOPTIMALSUBSPACEROTATIONMATRIXBENCHMARK Subspace rotation: isometry + span-mapping error, improper rate.
            s = nuga.validations.DataStatistics();
            proper = nuga.validations.DataStatistics();
            k = min(obj.N, 3);
            m = obj.Space.getMetricMatrix();
            for trial = 1:obj.Trials
                a = obj.rm(obj.N, k);
                b = obj.rm(obj.N, k);
                r = nuga.kernels.Linalg.optimalEuclideanSubspaceRotation(nuga.kernels.Linalg.orthonormalFrame(a), ...
                    nuga.kernels.Linalg.orthonormalFrame(b));
                ra = r * a;
                projected = b * (nuga.kernels.Utils.pinv(b) * ra);
                s.add(obj.frobenius(r.' * m * r - m) + obj.frobenius(ra - projected) / obj.frobenius(a));
                proper.add(double(~(det(r) > 0.0)));
            end
            obj.printResults('Optimal Subspace Rotation (isometry + span-mapping error)', s);
            obj.printResults('Optimal Subspace Rotation (improper result rate, det ≤ 0)', proper);
        end

        function runOptimalFrameRotationMatrixViaNewtonBenchmark(obj)
            %RUNOPTIMALFRAMEROTATIONMATRIXVIANEWTONBENCHMARK getOptimalFrameRotationMatrix on random and rotated frames.
            s = nuga.validations.DataStatistics();
            proper = nuga.validations.DataStatistics();
            k = min(obj.N, 4);
            m = obj.Space.getMetricMatrix();
            for trial = 1:obj.Trials
                a1 = obj.rm(obj.N, k);
                b1 = obj.rm(obj.N, k);
                r1 = obj.Space.getOptimalFrameRotationMatrix(a1, b1);
                a2 = obj.rm(obj.N, k);
                b2 = obj.randomProperRotation() * a2;
                r2 = obj.Space.getOptimalFrameRotationMatrix(a2, b2);
                err = obj.frobenius(r1.' * m * r1 - m) + obj.frobenius(r2.' * m * r2 - m);
                err = err + obj.frobenius(r2 * a2 - b2) / max(1.0, obj.frobenius(b2));
                s.add(err);
                proper.add(0.5 * double(~(det(r1) > 0.0)) + 0.5 * double(~(det(r2) > 0.0)));
            end
            obj.printResults('Optimal Frame Rotation via Newton (isometry + reconstruction error)', s);
            obj.printResults('Optimal Frame Rotation via Newton (improper result rate, det ≤ 0)', proper);
        end

        function runOptimalFrameMapsBenchmark(obj)
            %RUNOPTIMALFRAMEMAPSBENCHMARK Optimal frame rotation / isometry reconstruction and improper rate.
            s = nuga.validations.DataStatistics();
            improper = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials
                [e, i] = obj.Chk.optimalFrameMapsError(obj.Space, obj.Reference, obj.Random, ...
                    @nuga.kernels.Linalg.optimalEuclideanFrameRotation, @nuga.kernels.Linalg.optimalEuclideanFrameIsometry);
                s.add(e);
                improper.add(i);
            end
            obj.printResults('Optimal Frame Rotation/Isometry (+ViaNewton) reconstruction (isometry variants were untested)', s);
            obj.printResults('Optimal Frame Rotation/Isometry (improper rotation rate)', improper);
        end

        % =================================================================== 8. Subspace creation
        function runScalarAndPseudoscalarBenchmark(obj)
            %RUNSCALARANDPSEUDOSCALARBENCHMARK scalar(2.5) and pseudoscalar(3) structure.
            s = nuga.validations.DataStatistics();
            scalar = obj.Space.scalar(2.5);
            err = double(scalar.SubspaceDimensions ~= 0) + abs(scalar.Weight - 2.5);
            ps = obj.Space.pseudoscalar(3.0);
            err = err + double(ps.SubspaceDimensions ~= obj.N) + abs(ps.Weight - 3.0);
            err = err + obj.frobenius(ps.BasisMatrix - eye(obj.N));
            s.add(err);
            obj.printResults('Scalar & Pseudoscalar Construction', s);
        end

        function runSubspaceAndVectorBenchmark(obj)
            %RUNSUBSPACEANDVECTORBENCHMARK vector(v, Weight 2) and subspace(B, 1.5) structure.
            s = nuga.validations.DataStatistics();
            k = min(obj.N, 3);
            for trial = 1:obj.Trials
                v = obj.rv();
                vec = obj.Space.vector(v, 'Weight', 2.0);
                err = double(vec.SubspaceDimensions ~= 1);
                err = err + abs(vec.Weight - 2.0 * norm(v));
                err = err + abs(norm(vec.BasisMatrix(:, 1)) - 1.0);
                sub = obj.Space.subspace(obj.rm(obj.N, k), 1.5);
                err = err + double(sub.SubspaceDimensions ~= k);
                g = sub.BasisMatrix.' * sub.BasisMatrix;
                for i = 1:k
                    for j = i:k
                        err = err + abs(g(i, j) - double(i == j));
                    end
                end
                s.add(err);
            end
            obj.printResults('Subspace & Vector Construction', s);
        end

        function runHyperplaneFromGrassmannNormalBenchmark(obj)
            %RUNHYPERPLANEFROMGRASSMANNNORMALBENCHMARK hyperplaneFromNormal: grade, orthogonality, weight.
            s = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials
                normal = obj.rv();
                weight = 2.0;
                hyper = obj.Space.hyperplaneFromNormal(normal, weight);
                err = double(hyper.SubspaceDimensions ~= obj.N - 1);
                err = err + sum(abs(normal.' * hyper.BasisMatrix));
                err = err + abs(hyper.Weight - weight * norm(normal));
                s.add(err);
            end
            obj.printResults('Hyperplane From Grassmann Normal', s);
        end

        function runBivectorSubspaceFromMatrixBenchmark(obj)
            %RUNBIVECTORSUBSPACEFROMMATRIXBENCHMARK bivectorSubspaceFromMatrix reconstruction.
            s = nuga.validations.DataStatistics();
            if obj.N < 2
                return;
            end
            for trial = 1:obj.Trials
                biv = obj.Space.randomBivectorSubspace(obj.Random.Generator);
                sub = obj.Space.bivectorSubspaceFromMatrix(biv.getBivectorMatrix());
                err = double(sub.SubspaceDimensions ~= 2);
                err = err + obj.frobenius(sub.getBivectorMatrix() - biv.getBivectorMatrix());
                err = err + abs(sub.Weight ^ 2 * det(biv.MetricGramMatrix) - biv.magnitudeSquared());
                s.add(err);
            end
            obj.printResults('Bivector Subspace From Matrix Reconstruction', s);
        end

        % =================================================================== 9. Similitudes
        function runSimilitudeFromBivectorMatrixBenchmark(obj)
            %RUNSIMILITUDEFROMBIVECTORMATRIXBENCHMARK ||R - exp(L)|| for similitudeFromBivectorMatrix.
            s = nuga.validations.DataStatistics();
            m = obj.Space.getMetricMatrix();
            sqrtN = sqrt(obj.N);
            for trial = 1:obj.Trials
                l = obj.Space.randomBivector(obj.Random.Generator).getIsometryGeneratorMatrix();
                sim = obj.Space.similitudeFromBivectorMatrix(l);
                r = sim.getSimilarityMatrix();
                err = obj.frobenius(r - obj.Chk.referenceExp(l)) / sqrtN;
                err = err + obj.frobenius(r.' * m * r - m) + abs(sim.ScalingFactor - 1.0);
                s.add(err);
            end
            obj.printResults('Similitude From Bivector Isometry Generator Matrix (‖R - exp(L)‖)', s);
        end

        function runSimilitudeFromBivectorBenchmark(obj)
            %RUNSIMILITUDEFROMBIVECTORBENCHMARK ||R - s*exp(C)|| for a 2-blade.
            s = nuga.validations.DataStatistics();
            scale = 1.5;
            m = obj.Space.getMetricMatrix();
            sqrtN = sqrt(obj.N);
            if obj.N < 2
                return;
            end
            for trial = 1:obj.Trials
                u = obj.Space.randomVector(obj.Random.Generator).BasisMatrix(:, 1);
                v = obj.Space.randomVector(obj.Random.Generator).BasisMatrix(:, 1);
                sub = obj.Space.bivectorSubspace(u, v, 2.0);
                sim = obj.Space.similitudeFromBivector(sub, scale);
                r = sim.getSimilarityMatrix();
                a = sub.BasisMatrix(:, 1);
                b = sub.BasisMatrix(:, 2);
                c = sub.Weight * (a * b.' - b * a.');
                expected = scale * obj.Chk.referenceExp(c);
                err = obj.frobenius(r - expected) / (scale * sqrtN);
                err = err + obj.frobenius(r.' * m * r - scale * scale * m) / (scale * scale);
                err = err + abs(sim.ScalingFactor - scale);
                s.add(err);
            end
            obj.printResults('Similitude From Bivector Subspace (‖R - s·exp(C)‖)', s);
        end

        function runSimilitudeWithNormalsBenchmark(obj)
            %RUNSIMILITUDEWITHNORMALSBENCHMARK ||R - s*prod H(n_i)|| for explicit normals.
            s = nuga.validations.DataStatistics();
            k = min(obj.N, 3);
            scale = 1.5;
            m = obj.Space.getMetricMatrix();
            sqrtN = sqrt(obj.N);
            for trial = 1:obj.Trials
                normals = obj.rm(obj.N, k);
                expected = nuga.validations.GrassmannSpaceAccuracyEvaluator.referenceReflectionProduct(normals, scale);
                sim = obj.Space.similitude(normals, scale);
                r = sim.getSimilarityMatrix();
                err = obj.frobenius(r - expected) / (scale * sqrtN);
                err = err + obj.frobenius(r.' * m * r - scale * scale * m) / (scale * scale);
                err = err + abs(sim.ScalingFactor - scale);
                s.add(err);
            end
            obj.printResults('Similitude With Explicit Reflection Normals (‖R - s·ΠH(nᵢ)‖)', s);
        end

        function runSimilitudeFromIsometryMatrixBenchmark(obj)
            %RUNSIMILITUDEFROMISOMETRYMATRIXBENCHMARK similitudeFromIsometryMatrix roundtrip.
            s = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials
                biv = obj.Space.randomBivector(obj.Random.Generator) * 0.1;
                r = biv.expAsMatrix();
                s.add(obj.frobenius(r - obj.Space.similitudeFromIsometryMatrix(r, 1.0).getSimilarityMatrix()));
            end
            obj.printResults('Similitude From Isometry Matrix Roundtrip', s);
        end

        function runIsometryFactorizationStressBenchmark(obj)
            %RUNISOMETRYFACTORIZATIONSTRESSBENCHMARK isometryFactorizationError over the five case families.
            s = nuga.validations.DataStatistics();
            for trial = 0:obj.Trials - 1
                s.add(obj.Chk.isometryFactorizationError(obj.Space, obj.Reference, obj.Random, trial));
            end
            obj.printResults('Isometry Factorization Stress (improper, permutations, −I, large angles; + parity)', s);
        end

        function runSimilitudeFromSimilarityMatrixBenchmark(obj)
            %RUNSIMILITUDEFROMSIMILARITYMATRIXBENCHMARK similitudeFromSimilarityMatrix(s*R) extraction.
            s = nuga.validations.DataStatistics();
            scale = 1.5;
            for trial = 1:obj.Trials
                biv = obj.Space.randomBivector(obj.Random.Generator) * 0.1;
                r = biv.expAsMatrix();
                sim = obj.Space.similitudeFromSimilarityMatrix(scale * r);
                s.add(obj.frobenius(scale * r - sim.getSimilarityMatrix()) + abs(sim.ScalingFactor - scale));
            end
            obj.printResults('Similitude From Similarity Matrix Extraction', s);
        end

        function runPlaneExponentialBranchesBenchmark(obj)
            %RUNPLANEEXPONENTIALBRANCHESBENCHMARK Worst plane-case error per trial.
            s = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials
                s.add(obj.Chk.planeExponentialBranchesError(obj.Space, obj.Reference, obj.Random));
            end
            obj.printResults('Similitude From Bivector — angles up to 3.1 rad (worst case per trial)', s);
        end

        function runIdentitySimilitudeBenchmark(obj)
            %RUNIDENTITYSIMILITUDEBENCHMARK ||R - scale*I||_F.
            s = nuga.validations.DataStatistics();
            f = 2.435;
            sim = obj.Space.identitySimilitude(f);
            s.add(obj.frobenius(sim.getSimilarityMatrix() - f * eye(obj.N)) + abs(sim.ScalingFactor - f));
            obj.printResults('Identity Similitude (‖R - scale·I‖_F)', s);
        end

        % =================================================================== 10. Rotor <-> bivector
        function runBivectorFromRotorMatrixRoundtripBenchmark(obj)
            %RUNBIVECTORFROMROTORMATRIXROUNDTRIPBENCHMARK exp(log(R)) = R and the principal log recovers C.
            s = nuga.validations.DataStatistics();
            principal = nuga.validations.DataStatistics();
            sqrtN = sqrt(obj.N);
            for trial = 1:obj.Trials
                biv = obj.Space.randomBivector(obj.Random.Generator);
                r = biv.expAsMatrix();
                recovered = obj.Space.bivectorFromRotorMatrix(r);
                s.add(obj.frobenius(r - obj.Chk.referenceExp(recovered.CoefficientsMatrix)) / sqrtN);

                [c, l] = obj.Chk.randomGenerator(obj.Reference, obj.Random, 0.5);
                p = obj.Space.bivectorFromRotorMatrix(obj.Chk.referenceExp(l)).CoefficientsMatrix;
                if obj.N >= 2
                    principal.add(obj.frobenius(p - c) / obj.Chk.pyMax(obj.frobenius(c), 5e-324));
                else
                    principal.add(0.0);
                end
            end
            obj.printResults('Bivector From Rotor Matrix Roundtrip (‖exp(log(R)) - R‖_F/√n)', s);
            obj.printResults('Bivector From Rotor Matrix (principal log recovers C, relative)', principal);
        end

        function runBivectorFromRotorSimilitudeBenchmark(obj)
            %RUNBIVECTORFROMROTORSIMILITUDEBENCHMARK bivectorFromRotorSimilitude(exp(B)) roundtrip.
            s = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials
                biv = obj.Space.randomBivector(obj.Random.Generator);
                recovered = obj.Space.bivectorFromRotorSimilitude(biv.exp());
                s.add(obj.frobenius(biv.expAsMatrix() - recovered.expAsMatrix()));
            end
            obj.printResults('Bivector From Rotor Similitude Roundtrip', s);
        end

        % =================================================================== 11. Eigenspaces
        function runStandardEigenspacesBenchmark(obj)
            %RUNSTANDARDEIGENSPACESBENCHMARK Standard eigenspaces of random and defective maps.
            s = nuga.validations.DataStatistics();
            d = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials
                a = obj.rm(obj.N, obj.N);
                s.add(obj.Chk.standardEigenspaceError(a, obj.Space.getStandardEigenspaces(a)));
                dm = obj.defectiveMap();
                res = obj.Space.getStandardEigenspaces(dm);
                err = obj.Chk.standardEigenspaceError(dm, res);
                % One Jordan block (2 x 2 for n >= 2, 1 x 1 for n = 1): its standard eigenspace is a line.
                err = err + double(obj.Chk.eigenspaceDimensionAt(res, 0.5) ~= 1);
                d.add(err);
            end
            obj.printResults('Standard Eigenspaces (random maps: structure + residual)', s);
            obj.printResults('Standard Eigenspaces (defective map: structure + residual)', d);
        end

        function runInvariantEigenspacesBenchmark(obj)
            %RUNINVARIANTEIGENSPACESBENCHMARK getInvariantEigenspaces of random and defective maps.
            obj.generalizedLike(@(x) obj.Space.getInvariantEigenspaces(x), 'Invariant');
        end

        function runGeneralizedEigenspacesBenchmark(obj)
            %RUNGENERALIZEDEIGENSPACESBENCHMARK getGeneralizedEigenspaces of random and defective maps.
            obj.generalizedLike(@(x) obj.Space.getGeneralizedEigenspaces(x), 'Generalized');
        end

        % =================================================================== 13. Text export
        function runGaTextAndLatexBenchmark(obj)
            %RUNGATEXTANDLATEXBENCHMARK Error rate of toGaText / toGaLatex.
            s = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials
                v = obj.rv();
                err = 0.0;
                try
                    obj.Space.toGaText(v);
                catch
                    err = err + 1.0;
                end
                try
                    obj.Space.toGaLatex(v);
                catch
                    err = err + 1.0;
                end
                s.add(err);
            end
            obj.printResults('GA Text/LaTeX Export Robustness (exception rate)', s);
        end

        % =================================================================== 14. Base properties
        function runInversePseudoscalarWeightBenchmark(obj)
            %RUNINVERSEPSEUDOSCALARWEIGHTBENCHMARK inversePseudoscalarWeight = +-1 by the reverse sign.
            s = nuga.validations.DataStatistics();
            if nuga.kernels.Utils.reverseIsNegativeOfGrade(obj.N)
                expected = -1.0;
            else
                expected = 1.0;
            end
            s.add(abs(obj.Space.inversePseudoscalarWeight() - expected));
            obj.printResults('Inverse Pseudoscalar Weight (±1)', s);
        end

        function runSameMetricBenchmark(obj)
            %RUNSAMEMETRICBENCHMARK isSameMetric(space) is true.
            s = nuga.validations.DataStatistics();
            s.add(double(~obj.Space.isSameMetric(obj.Space)));
            obj.printResults('Same-Metric Reflexivity', s);
        end

        % =================================================================== 15. Utility subspaces
        function runZeroSubspacesBenchmark(obj)
            %RUNZEROSUBSPACESBENCHMARK scalarZero / vectorZero structure.
            s = nuga.validations.DataStatistics();
            sz = obj.Space.scalarZero();
            err = double(sz.SubspaceDimensions ~= 0) + abs(sz.Weight);
            vz = obj.Space.vectorZero();
            err = err + double(vz.SubspaceDimensions ~= 0) + abs(vz.Weight);
            s.add(err);
            obj.printResults('Zero Scalar/Vector Subspaces', s);
        end

        function runBasisSubspacesBenchmark(obj)
            %RUNBASISSUBSPACESBENCHMARK basisSubspace / basisSubspaces structure.
            s = nuga.validations.DataStatistics();
            err = double(obj.Space.basisSubspace(1).SubspaceDimensions ~= 1);
            if obj.N >= 2
                err = err + double(obj.Space.basisSubspace(1, 2).SubspaceDimensions ~= 2);
            end
            err = err + double(numel(obj.Space.basisSubspaces()) ~= 2 ^ obj.N);
            if obj.N >= 2
                subs = obj.Space.basisSubspaces(2);
                for t = 1:numel(subs)
                    err = err + double(subs{t}.SubspaceDimensions ~= 2);
                end
            end
            s.add(err);
            obj.printResults('Basis Subspaces Structure', s);
        end

        function runSubspaceFromRowsColumnsEnumerableBenchmark(obj)
            %RUNSUBSPACEFROMROWSCOLUMNSENUMERABLEBENCHMARK subspaceFromColumns / FromRows / from a list agree on the grade.
            s = nuga.validations.DataStatistics();
            k = min(obj.N, 2);
            for trial = 1:obj.Trials
                m = obj.rm(obj.N, k);
                err = double(obj.Space.subspaceFromColumns(m).SubspaceDimensions ~= k);
                err = err + double(obj.Space.subspaceFromRows(m.').SubspaceDimensions ~= k);
                err = err + double(obj.Space.subspace(num2cell(m, 1)).SubspaceDimensions ~= k);
                s.add(err);
            end
            obj.printResults('Subspace From Rows/Columns/Enumerable Consistency', s);
        end

        function runSubspaceFromDictionaryBenchmark(obj)
            %RUNSUBSPACEFROMDICTIONARYBENCHMARK Empty blade terms, and Plucker coordinates of all grades.
            empty = nuga.validations.DataStatistics();
            sub = obj.Space.subspace(struct('Indices', {}, 'Value', {}));
            empty.add(double(sub.SubspaceDimensions ~= 0) + abs(sub.Weight));
            obj.printResults('Subspace From Empty Dictionary', empty);

            trials = min(obj.Trials, 20 * (obj.N + 1));
            s = nuga.validations.DataStatistics();
            for trial = 0:trials - 1
                s.add(obj.Chk.bladeTermsError(obj.Space, obj.Random, mod(trial, obj.N + 1)));
            end
            obj.printResults('Subspace From Blade Terms (Plücker coordinates reproduced, all grades)', s);
        end

        % =================================================================== 16. Bivector construction
        function runBivectorAndMultivectorBenchmark(obj)
            %RUNBIVECTORANDMULTIVECTORBENCHMARK Coefficient deviations of the bivector factories.
            s = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials
                err = obj.frobenius(obj.Space.zeroBivector().CoefficientsMatrix);
                u = obj.Space.randomVector(obj.Random.Generator).BasisMatrix(:, 1);
                v = obj.Space.randomVector(obj.Random.Generator).BasisMatrix(:, 1);
                wedge = u * v.' - v * u.';
                err = err + obj.frobenius(obj.Space.bivectorFromOuterProduct(u, v).CoefficientsMatrix - wedge);
                if obj.N >= 2
                    sub = obj.Space.bivectorSubspace(u, v);
                    a = sub.BasisMatrix(:, 1);
                    b = sub.BasisMatrix(:, 2);
                    expected = sub.Weight * (a * b.' - b * a.');
                    err = err + obj.frobenius(obj.Space.bivectorFromSubspace(sub).CoefficientsMatrix - expected);
                    err = err + obj.frobenius(obj.Space.bivectorFromSubspaceSum({sub, sub}).CoefficientsMatrix - 2.0 * expected);
                end
                if obj.N == 2
                    err = err + double(obj.Space.bivectorSubspace2d(2.0).SubspaceDimensions ~= 2);
                end
                if obj.N == 3
                    err = err + double(obj.Space.bivectorSubspace3d(1.0, 2.0, 3.0).SubspaceDimensions ~= 2);
                    err = err + double(obj.Space.trivector3d(5.0).SubspaceDimensions ~= 3);
                end
                s.add(err);
            end
            obj.printResults('Bivector & Multivector Construction (coefficient deviations)', s);
        end

        % =================================================================== 17. Random generators
        function runRandomGeneratorsBenchmark(obj)
            %RUNRANDOMGENERATORSBENCHMARK Grades of the random blade generators.
            s = nuga.validations.DataStatistics();
            g = obj.Random.Generator;
            for trial = 1:obj.Trials
                err = double(obj.Space.randomScalar(g).SubspaceDimensions ~= 0);
                err = err + double(obj.Space.randomVector(g).SubspaceDimensions ~= 1);
                if obj.N >= 2
                    err = err + double(obj.Space.randomBivectorSubspace(g).SubspaceDimensions ~= 2);
                end
                if obj.N >= 1
                    err = err + double(obj.Space.randomHyperplane(g).SubspaceDimensions ~= obj.N - 1);
                end
                k = min(obj.N, 3);
                err = err + double(obj.Space.randomSubspace(k, g).SubspaceDimensions ~= k);
                s.add(err);
            end
            obj.printResults('Random Generators Dimension Consistency', s);
        end

        function runRandomGeneratorContractsBenchmark(obj)
            %RUNRANDOMGENERATORCONTRACTSBENCHMARK randomGeneratorsError per trial.
            s = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials
                s.add(obj.Chk.randomGeneratorsError(obj.Space, obj.Reference, obj.Random));
            end
            obj.printResults('Random Generator Contracts (skew, orthogonal, RandomSimilitude; 10 = exception)', s);
        end

        function runTolerancesValidityBenchmark(obj)
            %RUNTOLERANCESVALIDITYBENCHMARK Tolerances exist and are valid.
            s = nuga.validations.DataStatistics();
            t = obj.Space.Tolerances;
            if isempty(t)
                s.add(1.0);
            else
                s.add(double(~t.isValid()));
            end
            obj.printResults('Tolerances Validity', s);
        end

        function runVectorFromDoubleArrayBenchmark(obj)
            %RUNVECTORFROMDOUBLEARRAYBENCHMARK vector(array), vector(shorter array), vector().
            s = nuga.validations.DataStatistics();
            n = obj.N;
            for trial = 1:obj.Trials
                err = 0.0;
                array = zeros(n, 1);
                for i = 1:n
                    array(i) = obj.Random.nextDouble();
                end
                sub = obj.Space.vector(array);
                nrm = sqrt(sum(array .* array));
                if nrm > obj.Space.Tolerances.Zero
                    err = err + double(sub.SubspaceDimensions ~= 1);
                    err = err + abs(sub.BasisMatrix(:, 1).' * (array / nrm) - 1.0);
                else
                    err = err + double(sub.SubspaceDimensions ~= 0);
                end
                if n >= 2
                    sub2 = obj.Space.vector(array(1:n - 1));
                    err = err + double(sub2.SubspaceDimensions ~= 1);
                    err = err + abs(sub2.BasisMatrix(n, 1));
                end
                err = err + double(obj.Space.vector().SubspaceDimensions ~= 0);
                s.add(err);
            end
            obj.printResults('Vector From Double Array', s);
        end

        % =================================================================== 18. Geometric API
        function runRotationBenchmark(obj)
            %RUNROTATIONBENCHMARK rotation(plane, theta) against the plane rotation; zero angle; grade contract.
            s = nuga.validations.DataStatistics();
            sqrtN = sqrt(obj.N);
            if obj.N < 2
                return;
            end
            arg = obj.Chk.ARGUMENT_EXCEPTION;
            for trial = 1:obj.Trials
                try
                    basis = obj.Chk.randomOrthonormalColumns(obj.Random, obj.N, 2);
                    plane = obj.Space.subspace(basis, 1.0, true);
                    theta = -3.0 + 6.0 * obj.Random.nextDouble();
                    sim = obj.Space.rotation(plane, theta);
                    r = sim.getSimilarityMatrix();
                    expected = nuga.validations.GrassmannSpaceAccuracyEvaluator.referencePlaneRotation( ...
                        plane.BasisMatrix(:, 1), plane.BasisMatrix(:, 2), theta);
                    err = obj.frobenius(r - expected) / sqrtN;
                    err = err + abs(det(r) - 1.0) + abs(sim.ScalingFactor - 1.0);
                    zero = obj.Space.rotation(plane, 0.0);
                    err = err + obj.frobenius(zero.getSimilarityMatrix() - eye(obj.N));
                    err = err + double(size(zero.ReflectionVectorsMatrix, 2) ~= 0);
                    line = obj.Space.subspace(obj.Chk.randomOrthonormalColumns(obj.Random, obj.N, 1), 1.0, true);
                    err = err + obj.Chk.expectThrows(arg, @() obj.Space.rotation(line, theta));
                    s.add(err);
                catch
                    s.add(10.0);
                end
            end
            obj.printResults('Rotation(plane, θ) (vs plane rotation; zero angle; grade contract)', s);
        end

        function runReflectionBenchmark(obj)
            %RUNREFLECTIONBENCHMARK reflection(subspace) = 2*P_S - I for every grade.
            s = nuga.validations.DataStatistics();
            sqrtN = sqrt(obj.N);
            for trial = 0:obj.Trials - 1
                try
                    k = mod(trial, obj.N + 1);
                    basis = obj.Chk.randomOrthonormalColumns(obj.Random, obj.N, k);
                    if k == 0
                        subspace = obj.Space.scalar();
                    else
                        subspace = obj.Space.subspace(basis, 1.0, true);
                    end
                    sim = obj.Space.reflection(subspace);
                    r = sim.getSimilarityMatrix();
                    err = obj.frobenius(r - nuga.validations.GrassmannSpaceAccuracyEvaluator.referenceSubspaceReflection(basis, obj.N)) / sqrtN;
                    if mod(obj.N - k, 2) == 0
                        expectedDet = 1.0;
                    else
                        expectedDet = -1.0;
                    end
                    err = err + abs(det(r) - expectedDet);
                    err = err + abs(sim.ScalingFactor - 1.0);
                    if k == obj.N
                        err = err + double(size(sim.ReflectionVectorsMatrix, 2) ~= 0);
                    end
                    s.add(err);
                catch
                    s.add(10.0);
                end
            end
            obj.printResults('Reflection(subspace) = 2·P_S − I (all grades)', s);
        end

        function runCompositeTransformsBenchmark(obj)
            %RUNCOMPOSITETRANSFORMSBENCHMARK compositeRotation / compositeReflection order and empty-list contract.
            s = nuga.validations.DataStatistics();
            sqrtN = sqrt(obj.N);
            if obj.N < 2
                return;
            end
            arg = obj.Chk.ARGUMENT_EXCEPTION;
            for trial = 0:obj.Trials - 1
                try
                    count = 2 + mod(trial, 2);
                    pairs = cell(1, 0);
                    expectedRotation = eye(obj.N);
                    for i = 0:count - 1
                        plane = obj.Space.subspace(obj.Chk.randomOrthonormalColumns(obj.Random, obj.N, 2), 1.0, true);
                        if i == 0 && mod(trial, 3) == 0
                            theta = 0.0;
                        else
                            theta = -3.0 + 6.0 * obj.Random.nextDouble();
                        end
                        pairs{end + 1} = {plane, theta}; %#ok<AGROW>
                        expectedRotation = nuga.validations.GrassmannSpaceAccuracyEvaluator.referencePlaneRotation(plane.BasisMatrix(:, 1), ...
                            plane.BasisMatrix(:, 2), theta) * expectedRotation;
                    end
                    err = obj.frobenius(obj.Space.compositeRotation(pairs).getSimilarityMatrix() - expectedRotation) / sqrtN;

                    subspaces = cell(1, 0);
                    expectedReflection = eye(obj.N);
                    for i = 1:count
                        k = obj.Random.next(obj.N + 1);
                        basis = obj.Chk.randomOrthonormalColumns(obj.Random, obj.N, k);
                        if k == 0
                            subspaces{end + 1} = obj.Space.scalar(); %#ok<AGROW>
                        else
                            subspaces{end + 1} = obj.Space.subspace(basis, 1.0, true); %#ok<AGROW>
                        end
                        expectedReflection = nuga.validations.GrassmannSpaceAccuracyEvaluator.referenceSubspaceReflection(basis, obj.N) * expectedReflection;
                    end
                    err = err + obj.frobenius(obj.Space.compositeReflection(subspaces).getSimilarityMatrix() - expectedReflection) / sqrtN;

                    err = err + obj.Chk.expectThrows(arg, @() obj.Space.compositeRotation({}));
                    err = err + obj.Chk.expectThrows(arg, @() obj.Space.compositeReflection({}));
                    s.add(err);
                catch
                    s.add(10.0);
                end
            end
            obj.printResults('Composite Rotation / Reflection (order F_last⋯F_0, zero angle, empty-list contract)', s);
        end

        function runRandomSimilitudeWithLogBenchmark(obj)
            %RUNRANDOMSIMILITUDEWITHLOGBENCHMARK randomSimilitudeWithLog: proper, orthogonal, count, scale; contracts.
            s = nuga.validations.DataStatistics();
            g = obj.Random.Generator;
            arg = obj.Chk.ARGUMENT_EXCEPTION;
            for trial = 1:obj.Trials
                try
                    count = 2 * (1 + obj.Random.next(max(1, floor(obj.N / 2))));
                    scale = 0.5 + 1.5 * obj.Random.nextDouble();
                    sim = obj.Space.randomSimilitudeWithLog(g, count, scale);
                    m = sim.getSimilarityMatrix();
                    err = obj.Chk.isometryError(obj.Reference, m / scale);
                    err = err + double(~(det(m) > 0.0));
                    err = err + abs(sim.ScalingFactor - scale) / scale;
                    err = err + double(size(sim.ReflectionVectorsMatrix, 2) ~= count);
                    err = err + obj.Chk.expectThrows(arg, @() obj.Space.randomSimilitudeWithLog(g, count + 1, scale));
                    err = err + obj.Chk.expectThrows(arg, @() obj.Space.randomSimilitudeWithLog(g, count, 0.0));
                    err = err + obj.Chk.expectThrows(arg, @() obj.Space.randomSimilitudeWithLog(g, count, -scale));
                    s.add(err);
                catch
                    s.add(10.0);
                end
            end
            obj.printResults('RandomSimilitudeWithLog (proper, orthogonal, count, scale; contracts)', s);
        end

        function runPointFittingBenchmark(obj)
            %RUNPOINTFITTINGBENCHMARK subspaceFromPoints, affine flats and spheres through random points.
            n = obj.N;
            lin = nuga.validations.DataStatistics();
            aff = nuga.validations.DataStatistics();
            hyp = nuga.validations.DataStatistics();
            sph = nuga.validations.DataStatistics();
            rnd = obj.Random;
            K = obj.Chk;
            mismatch = @nuga.validations.GrassmannSpaceAccuracyEvaluator.spanMismatch;
            for trial = 1:obj.Trials
                k = max(1, min(n - 1, 3));
                dBasis = K.randomOrthonormalColumns(rnd, n, k);

                try
                    points = cell(1, k + 3);
                    for t = 1:k + 3
                        points{t} = dBasis * K.randomVector(rnd, k);
                    end
                    sub = obj.Space.subspaceFromPoints(points, k);
                    lin.add(mismatch(sub.BasisMatrix, dBasis));
                catch
                    lin.add(10.0);
                end

                try
                    c0 = 3.0 * K.randomVector(rnd, n);
                    points = cell(1, k + 3);
                    for t = 1:k + 3
                        points{t} = c0 + dBasis * K.randomVector(rnd, k);
                    end
                    meanPoint = sum([points{:}], 2) / numel(points);
                    [attitude, center] = obj.Space.getAffineFlatAttitudeCenter(points);
                    err = norm(center - meanPoint) / max(1.0, norm(meanPoint));
                    err = err + mismatch(attitude.BasisMatrix, dBasis);
                    aff.add(err);
                catch
                    aff.add(10.0);
                end

                try
                    frame = K.randomOrthonormalColumns(rnd, n, n);
                    normal = frame(:, 1);
                    tangent = frame(:, 2:end);
                    if rnd.next(2) == 0
                        sgn = -1.0;
                    else
                        sgn = 1.0;
                    end
                    d = sgn * (0.2 + 1.8 * rnd.nextDouble());
                    points = cell(1, n + 2);
                    for t = 1:n + 2
                        if n > 1
                            points{t} = d * normal + tangent * K.randomVector(rnd, n - 1);
                        else
                            points{t} = d * normal + zeros(n, 1);
                        end
                    end
                    [normalSubspace, distance] = obj.Space.getAffineFlatNormalDistance(points);
                    if normalSubspace.SubspaceDimensions ~= 1
                        err = 1.0;
                    else
                        b0 = normalSubspace.BasisMatrix(:, 1);
                        alignment = b0.' * normal;
                        err = 1.0 - abs(alignment);
                        err = err + abs(distance - d * sign(alignment)) / abs(d);
                    end
                    hyp.add(err);
                catch
                    hyp.add(10.0);
                end

                try
                    if n < 2
                        error('nuga:ValueError', 'circle needs n >= 2');
                    end
                    center = 2.0 * K.randomVector(rnd, n);
                    radius = 0.5 + 1.5 * rnd.nextDouble();
                    plane = K.randomOrthonormalColumns(rnd, n, 2);
                    a = plane(:, 1);
                    b = plane(:, 2);
                    circle = cell(1, 5);
                    for i = 0:4
                        t = 2.0 * pi * (i + 0.3 * rnd.nextDouble()) / 5.0;
                        circle{i + 1} = center + radius * (cos(t) * a + sin(t) * b);
                    end
                    [circleSub, circleCenter, circleRadius] = obj.Space.getSubspaceSphere(circle);
                    err = norm(circleCenter - center) / radius;
                    err = err + abs(circleRadius - radius) / radius;
                    err = err + mismatch(circleSub.BasisMatrix, plane);

                    sphere = cell(1, n + 2);
                    for t = 1:n + 2
                        direction = K.randomVector(rnd, n);
                        sphere{t} = center + radius * direction / norm(direction);
                    end
                    [sphereSub, sphereCenter, sphereRadius] = obj.Space.getSubspaceSphere(sphere);
                    err = err + norm(sphereCenter - center) / radius;
                    err = err + abs(sphereRadius - radius) / radius;
                    err = err + double(sphereSub.SubspaceDimensions ~= n);
                    sph.add(err);
                catch
                    sph.add(10.0);
                end
            end
            obj.printResults('SubspaceFromPoints (span of the points)', lin);
            obj.printResults('GetAffineFlatAttitudeCenter (mean + attitude span)', aff);
            obj.printResults('GetAffineFlatNormalDistance (normal direction + signed distance)', hyp);
            obj.printResults('GetSubspaceSphere (circle and full sphere: center, radius, span)', sph);
        end

        % =================================================================== 19. Contracts etc.
        function runInputValidationContractsBenchmark(obj)
            %RUNINPUTVALIDATIONCONTRACTSBENCHMARK Unmet input contracts (100 = error).
            s = nuga.validations.DataStatistics();
            try
                s.add(obj.Chk.inputValidationErrors(obj.Space, obj.Reference, obj.Random));
            catch
                s.add(100.0);
            end
            obj.printResults('Input Validation Contracts (unmet expectations)', s);
        end

        function runKernelDeterminismBenchmark(obj)
            %RUNKERNELDETERMINISMBENCHMARK Bit mismatches against the documented lane order.
            s = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials
                s.add(obj.Chk.kernelDeterminismMismatches(obj.Space, @(x) x, obj.Random));
            end
            obj.printResults('Kernel Determinism (bit mismatches vs documented lane order)', s);
        end

        function runCrossRepresentationConsistencyBenchmark(obj)
            %RUNCROSSREPRESENTATIONCONSISTENCYBENCHMARK Grassmann vs Canonical/Sylvester/Witt: bit-identical products and decisions.
            n = obj.N;
            rnd = obj.Random;
            K = obj.Chk;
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
                    nearSkew = skew + rnd.nextDouble() * space.Tolerances.Zero * (symmetric + symmetric.');

                    for t = 1:numel(others)
                        other = others{t};
                        bits = bits + double(space.innerProduct(u, v) ~= other.innerProduct(u, v));
                        bits = bits + double(space.normSquared(v) ~= other.normSquared(v));
                        bits = bits + double(space.distanceSquared(u, v) ~= other.distanceSquared(u, v));
                        bits = bits + bm(space.getMetricGramMatrix(b), other.getMetricGramMatrix(b));
                        decisions = decisions + double(space.isIsometry(nearIsometry) ~= other.isMetricIsometry(nearIsometry));
                        decisions = decisions + double(space.isNullVector(nearZero) ~= other.isNullVector(nearZero));
                        decisions = decisions + double(space.isSkewSymmetric(nearSkew) ~= other.isMetricSkewSymmetric(nearSkew));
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

                    generatorNormals = space.similitudeFromBivectorMatrix(skew).ReflectionVectorsMatrix;
                    bits = bits + bm(canonical.similitudeFromBivectorIsometryGeneratorMatrix(skew).ReflectionVectorsMatrix, generatorNormals);
                    bits = bits + bm(witt.similitudeFromBivectorIsometryGeneratorMatrix(skew).ReflectionVectorsMatrix, generatorNormals);

                    bitsS.add(bits);
                    decisionsS.add(decisions);

                    expected = space.similitudeFromBivectorMatrix(skew).getSimilarityMatrix();
                    deviation = obj.frobenius(sylvester.similitudeFromBivectorIsometryGeneratorMatrix(skew).getSimilarityMatrix() - expected) / sqrt(n);
                    logGrassmann = space.bivectorMatrixFromRotorMatrix(r);
                    for t = 1:numel(others)
                        deviation = deviation + obj.frobenius(others{t}.bivectorIsometryGeneratorMatrixFromRotorMatrix(r) - logGrassmann) ...
                            / max(1.0, obj.frobenius(logGrassmann));
                    end
                    deviationS.add(deviation);
                catch
                    bitsS.add(10.0);
                    decisionsS.add(10.0);
                    deviationS.add(10.0);
                end
            end

            obj.printResults('Cross-Representation: Grassmann vs Canonical/Sylvester/Witt (bit mismatches)', bitsS);
            obj.printResults('Cross-Representation: decisions near thresholds (disagreements)', decisionsS);
            obj.printResults('Cross-Representation: Sylvester exp and all logs (relative deviation)', deviationS);
        end
    end

    % =============================================================================== helpers
    methods (Hidden)
        function names = benchmarkNames(obj) %#ok<MANU>
            %BENCHMARKNAMES Benchmark method names in report order (Python benchmarks()).
            names = { ...
                ... % 1. Metric properties
                'runMetricMatrixStructureBenchmark', ...
                ... % 2. Inner product, norm, distance
                'runInnerProductFormulaBenchmark', ...
                'runNormSquaredConsistencyBenchmark', ...
                'runDistanceSquaredFormulaBenchmark', ...
                'runDistanceNormRelationBenchmark', ...
                'runNullVectorDetectionBenchmark', ...
                ... % 3. Basis and subspace construction
                'runBasisVectorBenchmark', ...
                'runBasisColumnVectorsBenchmark', ...
                'runConcatenateBasesBenchmark', ...
                ... % 4. Metric-weighted operations
                'runMetricWeightedVectorBenchmark', ...
                'runMetricWeightedColumnsBenchmark', ...
                'runMetricGramMatrixBenchmark', ...
                'runReciprocalFrameBenchmark', ...
                ... % 5. Orthogonality and alignment
                'runMetricOrthonormalityBenchmark', ...
                'runAlignBasesBenchmark', ...
                ... % 6. Isometry and similarity checks
                'runIsometryMapBenchmark', ...
                'runIsometryMapRejectionBenchmark', ...
                'runAntiIsometryMapBenchmark', ...
                'runAntiIsometryMapRobustnessBenchmark', ...
                'runSimilarityMapRatioBenchmark', ...
                'runSimilarityMapRatioRobustnessBenchmark', ...
                'runEstimateSimilarityScaleBenchmark', ...
                'runExpImageDecisionBenchmark', ...
                ... % 7. Optimal rotation methods
                'runOptimalFrameRotationMatrixBenchmark', ...
                'runOptimalSubspaceRotationMatrixBenchmark', ...
                'runOptimalFrameRotationMatrixViaNewtonBenchmark', ...
                'runOptimalFrameMapsBenchmark', ...
                ... % 8. Subspace creation methods
                'runScalarAndPseudoscalarBenchmark', ...
                'runSubspaceAndVectorBenchmark', ...
                'runHyperplaneFromGrassmannNormalBenchmark', ...
                'runBivectorSubspaceFromMatrixBenchmark', ...
                ... % 9. Similitude and bivector methods
                'runSimilitudeFromBivectorMatrixBenchmark', ...
                'runSimilitudeFromIsometryMatrixBenchmark', ...
                'runIsometryFactorizationStressBenchmark', ...
                'runSimilitudeFromSimilarityMatrixBenchmark', ...
                'runSimilitudeFromBivectorBenchmark', ...
                'runPlaneExponentialBranchesBenchmark', ...
                'runIdentitySimilitudeBenchmark', ...
                ... % 10. Rotor <-> bivector roundtrips
                'runBivectorFromRotorMatrixRoundtripBenchmark', ...
                'runBivectorFromRotorSimilitudeBenchmark', ...
                ... % 11. Eigenspaces
                'runStandardEigenspacesBenchmark', ...
                'runInvariantEigenspacesBenchmark', ...
                'runGeneralizedEigenspacesBenchmark', ...
                ... % 13. Text / LaTeX export
                'runGaTextAndLatexBenchmark', ...
                ... % 14. Base space properties
                'runInversePseudoscalarWeightBenchmark', ...
                'runSameMetricBenchmark', ...
                'runSimilarityMapDetectionBenchmark', ...
                ... % 15. Utility subspaces
                'runZeroSubspacesBenchmark', ...
                'runBasisSubspacesBenchmark', ...
                'runSubspaceFromRowsColumnsEnumerableBenchmark', ...
                'runSubspaceFromDictionaryBenchmark', ...
                ... % 16. Bivector & multivector construction
                'runBivectorAndMultivectorBenchmark', ...
                ... % 17. Random generators & misc accessors
                'runRandomGeneratorsBenchmark', ...
                'runRandomGeneratorContractsBenchmark', ...
                'runTolerancesValidityBenchmark', ...
                'runVectorFromDoubleArrayBenchmark', ...
                'runBasisSubspaceParamsBenchmark', ...
                'runSimilitudeWithNormalsBenchmark', ...
                ... % 18. Grassmann geometric API
                'runRotationBenchmark', ...
                'runReflectionBenchmark', ...
                'runCompositeTransformsBenchmark', ...
                'runRandomSimilitudeWithLogBenchmark', ...
                'runPointFittingBenchmark', ...
                ... % 19. Contracts, determinism, cross-representation consistency
                'runInputValidationContractsBenchmark', ...
                'runKernelDeterminismBenchmark', ...
                'runCrossRepresentationConsistencyBenchmark'};
        end

        function v = rv(obj, n)
            %RV Random vector, entries uniform in [-1, 1) (Python _rv).
            if nargin < 2 || isempty(n)
                n = obj.N;
            end
            v = obj.Random.realVector(n);
        end

        function m = rm(obj, rows, cols)
            %RM Random matrix, entries uniform in [-1, 1) (Python _rm).
            m = obj.Random.realMatrix(rows, cols);
        end

        function q = randomProperRotation(obj)
            %RANDOMPROPERROTATION Random orthogonal matrix with det > 0 (Python _random_proper_rotation).
            q = obj.Random.orthogonalMatrix(obj.N);
            if det(q) < 0.0
                q(:, 1) = -q(:, 1);
            end
        end

        function m = defectiveMap(obj)
            %DEFECTIVEMAP Q*J*Q' with a 2x2 Jordan block at 0.5 (Python _defective_map).
            n = obj.N;
            j = zeros(n, n);
            j(1, 1) = 0.5;
            if n >= 2
                j(2, 2) = 0.5;
                j(1, 2) = 1.0;
            end
            for i = 2:n - 1
                j(i + 1, i + 1) = i;
            end
            q = obj.Random.orthogonalMatrix(n);
            m = q * j * q.';
        end

        function generalizedLike(obj, fn, label)
            %GENERALIZEDLIKE Shared body of the invariant / generalized eigenspace benchmarks (Python _generalized_like).
            s = nuga.validations.DataStatistics();
            d = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials
                a = obj.rm(obj.N, obj.N);
                s.add(obj.Chk.generalizedEigenspaceError(a, fn(a)));
                dm = obj.defectiveMap();
                res = fn(dm);
                err = obj.Chk.generalizedEigenspaceError(dm, res);
                if obj.N >= 2
                    expected = 2;
                else
                    expected = 1;
                end
                err = err + double(obj.Chk.eigenspaceDimensionAt(res, 0.5) ~= expected);
                d.add(err);
            end
            obj.printResults(sprintf('%s Eigenspaces (random maps: structure + invariance)', label), s);
            obj.printResults(sprintf('%s Eigenspaces (defective map: structure + invariance)', label), d);
        end
    end

    methods (Static)
        function r = referencePlaneRotation(a, b, theta)
            %REFERENCEPLANEROTATION I + (cos t - 1)(aa' + bb') + sin t (ba' - ab'): rotates a toward b by t.
            a = a(:);
            b = b(:);
            n = numel(a);
            r = eye(n) + (cos(theta) - 1.0) * (a * a.' + b * b.') + sin(theta) * (b * a.' - a * b.');
        end

        function r = referenceSubspaceReflection(orthonormalBasis, n)
            %REFERENCESUBSPACEREFLECTION 2*B*B' - I (-I for an empty B).
            if size(orthonormalBasis, 2) == 0
                r = -eye(n);
                return;
            end
            r = 2.0 * (orthonormalBasis * orthonormalBasis.') - eye(n);
        end

        function x = spanMismatch(basis, expected)
            %SPANMISMATCH Symmetric relative residual of projecting each span onto the other (1 for different dimensions).
            if size(basis, 2) ~= size(expected, 2)
                x = 1.0;
                return;
            end
            if size(expected, 2) == 0
                x = 0.0;
                return;
            end
            x = residual(basis, expected) + residual(expected, basis);

            function y = residual(b, z)
                %RESIDUAL Residual of the approximation at the step epsilon.
                y = norm(z - b * (nuga.kernels.Utils.pinv(b) * z), 'fro') / ...
                    nuga.validations.GrassmannChecks.pyMax(norm(z, 'fro'), 5e-324);
            end
        end

        function c = bitMismatches(a, b)
            %BITMISMATCHES Number of differing entries (1 + max size when the shapes differ).
            if ~isequal(size(a), size(b))
                c = 1.0 + max(numel(a), numel(b));
                return;
            end
            c = sum(a(:) ~= b(:));
        end

        function result = referenceReflectionProduct(normals, scale)
            %REFERENCEREFLECTIONPRODUCT s*H(n_1)*H(n_2)*...*H(n_k), H(n) = I - 2nn'/(n'n).
            n = size(normals, 1);
            result = eye(n);
            for c = 1:size(normals, 2)
                v = normals(:, c);
                result = result * (eye(n) - 2.0 / (v.' * v) * (v * v.'));
            end
            result = scale * result;
        end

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
                evaluator = nuga.validations.GrassmannSpaceAccuracyEvaluator(n, trials, seed, verbose);
                results = [results, evaluator.runFullBenchmark()]; %#ok<AGROW>
            end
        end
    end
end
