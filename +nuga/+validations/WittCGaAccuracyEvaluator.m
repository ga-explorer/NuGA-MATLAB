classdef WittCGaAccuracyEvaluator < handle
    %WITTCGAACCURACYEVALUATOR Accuracy benchmarks of the Witt-basis CGA space, including agreement with the canonical layout.
    %   Port of validations/witt_cga_accuracy.py (C# WittCGaAccuracyEvaluator.cs). Each benchmark
    %   runs Trials random trials on nuga.geometry.WittCGaGeometricSpace.create(n); a trial returns
    %   an error score (0 is exact) and a thrown error scores FAILURE_SCORE (C# Guard). A benchmark
    %   fails when its maximum error exceeds DisplayTolerance (1e-7), the condition under which C#
    %   prints it. The last benchmark maps every blade and versor to the canonical layout
    %   (nuga.geometry.CanonicalCGaGeometricSpace) and compares.
    %
    %   e = nuga.validations.WittCGaAccuracyEvaluator(n, trials = 1000, seed = 42, verbose = false);
    %   e.runFullBenchmark();  f = e.failures();
    %   list = nuga.validations.WittCGaAccuracyEvaluator.runFullBenchmarks(trials, seed, minDims, maxDims);
    %   bad = nuga.validations.WittCGaAccuracyEvaluator.runWittCgaAccuracy(minDims, maxDims, trials, seed);
    %
    %   Porting notes
    %   - The module constant SPACE_NAME and the class constants FAILURE_SCORE and KIND_* keep
    %     their Python names; eo_index / euclidean_offset are EoIndex = 1 (1-based row of e_o)
    %     and EuclideanOffset = 2 (Euclidean coordinate i is row EuclideanOffset + i).
    %   - unitBasisVector(index) takes a 1-based index; randomOrthonormalPair returns [u, v];
    %     affinelyIndependentPoints returns the points as matrix columns; componentsError takes
    %     [] for an absent centre (Python None).
    %   - Python passes the CgaRandom itself to random_orthonormal_matrix; MATLAB passes its
    %     RandStream (Random.Generator).
    %   - Every trial body is a nested function of its benchmark method (the Python closure).
    %   - guard keeps the errors it caught in the Hidden GuardErrors (MATLAB-only diagnostic).
    %
    %   Python behaviour kept as is
    %   - runFullBenchmark returns nothing (Python returns None); the results are in Results.
    %   - The screw-motion, translation-from-points and line-reflection benchmarks read the
    %     Euclidean rows of the image without dividing by its e_o coefficient.
    %   - The IPNS hyperplane benchmarks build the plane from the normal of a reflection versor
    %     (hyperPlaneReflection(...).ReflectionVectorsMatrix(:, 1)).
    %   - The dual-quaternion motor benchmarks use the identity rotation only.
    %   - The plane-alignment benchmark uses opposite normals on every 10th trial counted from 0.
    %   - The n < 2 guards of some benchmarks never trigger (dimensions start at 2).

    properties (Constant)
        SPACE_NAME = 'Witt CGa {n}+2'   % Python module constant (str.format template)
        FAILURE_SCORE = 10.0            % score of a trial that throws (C# Guard)
        KIND_DIRECTION = nuga.geometry.CGaBladeKind.DIRECTION
        KIND_FLAT = nuga.geometry.CGaBladeKind.FLAT
        KIND_TANGENT = nuga.geometry.CGaBladeKind.TANGENT
        KIND_ROUND = nuga.geometry.CGaBladeKind.ROUND
        EoIndex = 1                     % row of e_o (Python eo_index = 0)
        EuclideanOffset = 2             % Euclidean coordinate i (1-based) is row EuclideanOffset + i
    end

    properties (SetAccess = protected)
        EuclideanDimensions     % n
        Trials                  % random trials per benchmark
        Verbose = false         % print the header and the failing benchmarks
        Space                   % nuga.geometry.WittCGaGeometricSpace.create(n)
        CanonicalSpace          % nuga.geometry.CanonicalCGaGeometricSpace.create(n)
        SpaceName               % 'Witt CGa <n>+2' (the BenchmarkResult note)
        DisplayTolerance = 1e-7 % a benchmark passes when its maximum error is at most this
        Results = {}            % cell of nuga.validations.BenchmarkResult
    end

    properties (Hidden, SetAccess = protected)
        Random                  % nuga.validations.CgaRandom(seed + n) (Python _random)
        GuardErrors = {}        % MException objects caught by guard (MATLAB-only diagnostic)
    end

    % ============================================================== construction
    methods
        function obj = WittCGaAccuracyEvaluator(euclideanDimensions, trials, seed, verbose)
            %WITTCGAACCURACYEVALUATOR Evaluator of the Witt CGA of dimension n + 2: (n, trials = 1000, seed = 42, verbose = false).
            if nargin < 2 || isempty(trials), trials = 1000; end
            if nargin < 3 || isempty(seed), seed = 42; end
            if nargin < 4 || isempty(verbose), verbose = false; end
            obj.EuclideanDimensions = double(fix(euclideanDimensions));
            obj.Trials = double(fix(trials));
            obj.Verbose = logical(verbose);
            obj.Random = nuga.validations.CgaRandom(seed + euclideanDimensions);
            obj.Space = nuga.geometry.WittCGaGeometricSpace.create(obj.EuclideanDimensions);
            obj.CanonicalSpace = nuga.geometry.CanonicalCGaGeometricSpace.create(obj.EuclideanDimensions);
            obj.SpaceName = strrep(nuga.validations.WittCGaAccuracyEvaluator.SPACE_NAME, '{n}', ...
                sprintf('%d', obj.EuclideanDimensions));
            obj.DisplayTolerance = 1e-7;
            obj.Results = {};
        end
    end

    methods (Static)
        function evaluators = runFullBenchmarks(trials, seed, minDimensions, maxDimensions, verbose)
            %RUNFULLBENCHMARKS Run the full benchmark for n = max(2, minDimensions) .. maxDimensions; returns a cell of evaluators.
            %   runFullBenchmarks(trials = 1000, seed = 42, minDimensions = 2, maxDimensions = 12, verbose = false)
            if nargin < 1 || isempty(trials), trials = 1000; end
            if nargin < 2 || isempty(seed), seed = 42; end
            if nargin < 3 || isempty(minDimensions), minDimensions = 2; end
            if nargin < 4 || isempty(maxDimensions), maxDimensions = 12; end
            if nargin < 5 || isempty(verbose), verbose = false; end
            evaluators = {};
            for n = max(2, minDimensions):maxDimensions
                e = nuga.validations.WittCGaAccuracyEvaluator(n, trials, seed, verbose);
                e.runFullBenchmark();
                evaluators{end + 1} = e; %#ok<AGROW>
            end
        end

        function [bad, evaluators] = runWittCgaAccuracy(minDimensions, maxDimensions, trials, seed)
            %RUNWITTCGAACCURACY The "witt-cga-accuracy" command-line suite (validations/__main__.py, _oracle).
            %   runWittCgaAccuracy(minDimensions = 2, maxDimensions = 8, trials = 1000, seed = 42):
            %   runs runFullBenchmarks over the Euclidean dimensions [minDimensions, maxDimensions],
            %   returns the number of failing benchmarks and prints
            %   "witt-cga-accuracy: <bad> unexpected failures".
            if nargin < 1 || isempty(minDimensions), minDimensions = 2; end
            if nargin < 2 || isempty(maxDimensions), maxDimensions = 8; end
            if nargin < 3 || isempty(trials), trials = 1000; end
            if nargin < 4 || isempty(seed), seed = 42; end
            evaluators = nuga.validations.WittCGaAccuracyEvaluator.runFullBenchmarks(trials, seed, ...
                minDimensions, maxDimensions);
            bad = 0;
            for k = 1:numel(evaluators)
                bad = bad + numel(evaluators{k}.failures());
            end
            fprintf('witt-cga-accuracy: %d unexpected failures\n', bad);
        end
    end

    % ============================================================== reporting
    methods
        function result = printResults(obj, testName, stats)
            %PRINTRESULTS Record the result; print it (Verbose only) when the maximum error exceeds DisplayTolerance.
            result = nuga.validations.BenchmarkResult(obj.EuclideanDimensions, testName, stats, ...
                obj.DisplayTolerance, obj.SpaceName);
            obj.Results{end + 1} = result;
            if obj.Verbose && ~result.Passed
                fprintf('%s\n', result.format());
            end
        end

        function f = failures(obj)
            %FAILURES The results that did not pass.
            f = obj.Results(cellfun(@(r) ~r.Passed, obj.Results));
        end

        function runFullBenchmark(obj)
            %RUNFULLBENCHMARK Run every benchmark in the C# order (results in Results).
            obj.printInternal(sprintf(['--- Accuracy Benchmark: Witt CGa [%s] (Euclidean dim=%d) over %d ' ...
                'trials, geometric tolerance %.3E ---'], obj.SpaceName, obj.EuclideanDimensions, obj.Trials, ...
                obj.Space.Tolerances.Geometric));
            obj.runIpnsPointsRenderBenchmark();
            obj.runCgaBasisVectorsBenchmark();
            obj.runCgaPointConstructionBenchmark();
            obj.runCgaPointNullConditionBenchmark();
            obj.runIpnsHyperPlaneConstructionBenchmark();
            obj.runOpnsHyperPlaneConstructionBenchmark();
            obj.runHyperPlaneRoundTripBenchmark();
            obj.runBladeClassificationBenchmark();
            obj.runDirectionClassificationBenchmark();
            obj.runFlatClassificationBenchmark();
            obj.runTangentClassificationBenchmark();
            obj.runAttitudeExtractionBenchmark();
            obj.runWeightExtractionBenchmark();
            obj.runCenterExtractionBenchmark();
            obj.runRadiusExtractionBenchmark();
            obj.runTranslationVersorBenchmark();
            obj.runRotationVersorBenchmark();
            obj.runDilationVersorBenchmark();
            obj.runVersorCompositionBenchmark();
            obj.runVersorInverseBenchmark();
            obj.runBivectorSimilitudeBenchmark();
            obj.runMusicalIsomorphismBenchmark();
            obj.runPointTranslationBenchmark();
            obj.runEmbedEuclideanSimilitudeBenchmark();
            obj.runTranslationFromPointsBenchmark();
            obj.runSphereDilationBenchmark();
            obj.runDilationAboutArbitraryCenterBenchmark();
            obj.runPlaneReflectionBenchmark();
            obj.runPointReflectionBenchmark();
            obj.runPointInversionBenchmark();
            obj.runOriginReflectionBenchmark();
            obj.runCircularRotationBenchmark();
            obj.runScaledRigidBodyMotionBenchmark();
            obj.runCircleReflectionBenchmark();
            obj.runRotationAroundPoint2dBenchmark();
            obj.runRotationAroundAxis3dBenchmark();
            obj.runRotationFromQuaternionBenchmark();
            obj.runMotorFromDualQuaternionBenchmark();
            obj.runScrewMotionBenchmark();
            obj.runLoxodromicTransformationBenchmark();
            obj.runTransversionBenchmark();
            obj.runProjectionOnPlaneBenchmark();
            obj.runRejectionFromPlaneBenchmark();
            obj.runPointPlaneDistanceBenchmark();
            obj.runContractionConsistencyBenchmark();
            obj.runCircleConstructionBenchmark();
            obj.runPointPairConstructionBenchmark();
            obj.runLineConstructionBenchmark();
            obj.runPgaTranslationBenchmark();
            obj.runPgaRotationBenchmark();
            obj.runPgaPlaneReflectionBenchmark();
            obj.runPgaPointReflectionBenchmark();
            obj.runPgaLineReflectionBenchmark();
            obj.runPgaGlideReflectionBenchmark();
            obj.runPgaMotorToAlignPlanesBenchmark();
            obj.runPgaScrewMotionBenchmark();
            obj.runPgaRotationAroundAxis3dBenchmark();
            obj.runPgaMotorFromDualQuaternionBenchmark();
            obj.runDecoderKindConsistencyBenchmark();
            obj.runDecodeEncodeSymmetryBenchmark();
            obj.runHyperSphereVsRoundDecoderBenchmark();
            obj.runEncodeDecodeRoundTripBenchmark();
            obj.runRepresentationClassificationBenchmark();
            obj.runDualityConsistencyBenchmark();
            obj.runScaleInvarianceBenchmark();
            obj.runWeightAndNormalizationBenchmark();
            obj.runBladeConversionBenchmark();
            obj.runConstructionFromPointsBenchmark();
            obj.runContainmentAndDistanceBenchmark();
            obj.runRigidMotionCovarianceBenchmark();
            obj.runSimilitudeCovarianceBenchmark();
            obj.runBladeComponentsReencodeBenchmark();
            obj.runPointPairAndSupportingPointsBenchmark();
            obj.runVersorMetricConsistencyBenchmark();
            obj.runAdditionalVersorMapsBenchmark();
            obj.runWittCanonicalAgreementBenchmark();
        end
    end

    methods (Hidden)
        function printInternal(obj, varargin)
            %PRINTINTERNAL Print the arguments separated by spaces when Verbose (Python _print).
            if obj.Verbose
                parts = cellfun(@(a) char(string(a)), varargin, 'UniformOutput', false);
                fprintf('%s\n', strjoin(parts, ' '));
            end
        end
    end

    % ============================================================== helpers
    methods
        function x = flag(obj, condition) %#ok<INUSL>
            %FLAG 0 when condition holds, else 1.
            if condition
                x = 0.0;
            else
                x = 1.0;
            end
        end

        function x = guard(obj, trial)
            %GUARD trial() or FAILURE_SCORE when it throws (C# Guard: any exception).
            try
                x = trial();
            catch me
                obj.GuardErrors{end + 1} = me;
                x = nuga.validations.WittCGaAccuracyEvaluator.FAILURE_SCORE;
            end
        end

        function c = coordinates(obj, p) %#ok<INUSL>
            %COORDINATES The first three coordinates of p as a 3 x 1 column.
            c = [p(1); p(2); p(3)];
        end

        function v = randomVector(obj, scale)
            %RANDOMVECTOR n x 1 vector uniform in [-scale, scale) (scale = 1).
            if nargin < 2 || isempty(scale), scale = 1.0; end
            v = obj.Random.getMathNetRealVector(obj.EuclideanDimensions, scale);
        end

        function v = randomPoint(obj)
            %RANDOMPOINT n x 1 vector uniform in [-5, 5).
            v = obj.Random.getMathNetRealVector(obj.EuclideanDimensions, 5.0);
        end

        function v = randomUnitVector(obj)
            %RANDOMUNITVECTOR randomVector(1) normalized.
            v = obj.randomVector(1.0);
            v = v / nuga.validations.CgaCommon.l2(v);
        end

        function y = randomUnitVectorK(obj, k)
            %RANDOMUNITVECTORK Random unit k-vector (redrawn while its norm is at most 1e-3).
            while true
                y = obj.Random.getMathNetRealVector(k, 1.0);
                nrm = nuga.validations.CgaCommon.l2(y);
                if nrm > 1e-3
                    y = y / nrm;
                    return;
                end
            end
        end

        function vec = randomNonZeroVector(obj, scale)
            %RANDOMNONZEROVECTOR randomVector(scale) redrawn while its norm is below 1e-6.
            if nargin < 2 || isempty(scale), scale = 1.0; end
            while true
                vec = obj.randomVector(scale);
                if ~(nuga.validations.CgaCommon.l2(vec) < 1e-6)
                    break;
                end
            end
        end

        function r = randomSquaredRadius(obj)
            %RANDOMSQUAREDRADIUS Uniform in [0.1, 10.1).
            r = obj.Random.nextDouble() * 10.0 + 0.1;
        end

        function e = toEuclidean(obj, conformal)
            %TOEUCLIDEAN Euclidean rows of a Witt CGA vector divided by its e_o coefficient.
            off = nuga.validations.WittCGaAccuracyEvaluator.EuclideanOffset;
            e = nuga.validations.CgaCommon.subVector(conformal, off + 1, numel(conformal) - off) ...
                / conformal(obj.EoIndex);
        end

        function y = mapPoint(obj, versor, x)
            %MAPPOINT Image of the Euclidean point x under a CGA versor, back in Euclidean coordinates.
            y = obj.toEuclidean(versor.mapVector(obj.Space.point(x).toVector()));
        end

        function r = relativeError(obj, actual, expected) %#ok<INUSL>
            %RELATIVEERROR |actual - expected| / max(1, |expected|).
            r = nuga.validations.CgaCommon.l2(actual - expected) / max(1.0, nuga.validations.CgaCommon.l2(expected));
        end

        function y = rotateInPlane(obj, x, u, v, angle) %#ok<INUSL>
            %ROTATEINPLANE Rotation of x by angle in the plane of the orthonormal pair (u, v), u turning towards v.
            xu = nuga.validations.CgaCommon.dot(x, u);
            xv = nuga.validations.CgaCommon.dot(x, v);
            [s, c] = nuga.validations.CgaCommon.sincos(angle);
            y = x + ((c - 1.0) * xu - s * xv) * u + (s * xu + (c - 1.0) * xv) * v;
        end

        function t = randomUnitOrthogonalTo(obj, n)
            %RANDOMUNITORTHOGONALTO Random unit vector orthogonal to the unit vector n.
            while true
                t = obj.randomVector();
                t = t - nuga.validations.CgaCommon.dot(t, n) * n;
                if ~(nuga.validations.CgaCommon.l2(t) < 1e-3)
                    break;
                end
            end
            t = t / nuga.validations.CgaCommon.l2(t);
        end

        function [u, v] = randomOrthonormalPair(obj)
            %RANDOMORTHONORMALPAIR Random orthonormal pair [u, v].
            u = obj.randomUnitVector();
            v = obj.randomUnitOrthogonalTo(u);
        end

        function e = unitBasisVector(obj, index)
            %UNITBASISVECTOR The Euclidean basis vector e_index (1-based).
            e = nuga.validations.CgaCommon.vdense(obj.EuclideanDimensions);
            e(index) = 1.0;
        end

        function a = randomAttitude(obj, k)
            %RANDOMATTITUDE Euclidean k-blade spanned by a random n x k matrix (entries uniform in [-1, 1)).
            a = obj.Space.EuclideanSpaceBase.subspace(nuga.validations.CgaCommon.mdense(obj.EuclideanDimensions, k, ...
                @(varargin) 2.0 * obj.Random.nextDouble() - 1.0));
        end

        function err = componentsError(obj, components, expectedKind, expectedAttitude, expectedCenter, expectedSquaredRadius)
            %COMPONENTSERROR Kind flag + oriented attitude error + centre error (skipped for []) + relative radius error.
            err = obj.flag(components.Kind == expectedKind);
            err = err + obj.attitudeError(components.getVgaAttitude(), expectedAttitude);
            if ~isempty(expectedCenter)
                err = err + obj.relativeError(components.Center, expectedCenter);
            end
            err = err + abs(components.SquaredRadius - expectedSquaredRadius) / max(1.0, abs(expectedSquaredRadius));
        end

        function k = randomFlatGrade(obj)
            %RANDOMFLATGRADE Uniform in 1 .. n - 1.
            k = 1 + obj.Random.next(obj.EuclideanDimensions - 1);
        end

        function k = randomRoundGrade(obj)
            %RANDOMROUNDGRADE Uniform in 1 .. n.
            k = 1 + obj.Random.next(obj.EuclideanDimensions);
        end

        function q = randomOrthonormalBasis(obj, k)
            %RANDOMORTHONORMALBASIS n x k orthonormal columns by Gram-Schmidt of a random matrix (redrawn when a column is nearly dependent).
            n = obj.EuclideanDimensions;
            while true
                q = nuga.validations.CgaCommon.mdense(n, k, @(varargin) 2.0 * obj.Random.nextDouble() - 1.0);
                ok = true;
                for j = 1:k
                    v = q(:, j);
                    for i = 1:j - 1
                        v = v - nuga.validations.CgaCommon.dot(v, q(:, i)) * q(:, i);
                    end
                    nrm = nuga.validations.CgaCommon.l2(v);
                    if nrm < 1e-3
                        ok = false;
                        break;
                    end
                    q(:, j) = v / nrm;
                end
                if ok
                    return;
                end
            end
        end

        function p = projectOnto(obj, q, v) %#ok<INUSL>
            %PROJECTONTO q (q' v): projection onto the span of the orthonormal columns of q.
            p = q * (q.' * v);
        end

        function f = footPoint(obj, q, c)
            %FOOTPOINT c minus its projection onto the span of q.
            f = c - obj.projectOnto(q, c);
        end

        function e = subspaceError(obj, actual, expectedBasis) %#ok<INUSL>
            %SUBSPACEERROR |E - Qa Qa' E|_F for the expected orthonormal basis E (1 when the dimensions differ).
            if actual.SubspaceDimensions ~= size(expectedBasis, 2)
                e = 1.0;
                return;
            end
            if size(expectedBasis, 2) == 0
                e = 0.0;
                return;
            end
            qa = actual.BasisMatrix;
            e = nuga.validations.CgaCommon.fro(expectedBasis - qa * (qa.' * expectedBasis));
        end

        function d = distanceToRound(obj, q, c, radius, x)
            %DISTANCETOROUND Distance from x to the round of centre c, radius and orthonormal carrier basis q.
            v = x - c;
            parallel = obj.projectOnto(q, v);
            perpendicularSq = nuga.validations.CgaCommon.dot(v - parallel, v - parallel);
            radial = nuga.validations.CgaCommon.l2(parallel) - radius;
            d = sqrt(perpendicularSq + radial * radial);
        end

        function r = rotateAttitude(obj, attitude, u, v, angle)
            %ROTATEATTITUDE The attitude with every basis column rotated in the (u, v) plane, same weight.
            basis = attitude.BasisMatrix;
            rotated = nuga.validations.CgaCommon.mdense(size(basis, 1), size(basis, 2));
            for j = 1:size(basis, 2)
                rotated(:, j) = obj.rotateInPlane(basis(:, j), u, v, angle);
            end
            r = obj.Space.EuclideanSpaceBase.subspace(rotated, attitude.Weight, true);
        end

        function e = scalarError(obj, actual, expected) %#ok<INUSL>
            %SCALARERROR |actual - expected| / max(1, |expected|).
            e = abs(actual - expected) / max(1.0, abs(expected));
        end

        function points = affinelyIndependentPoints(obj, origin, basis)
            %AFFINELYINDEPENDENTPOINTS origin and origin + s_i b_i (|s_i| in [1, 5), random sign), as matrix columns.
            k = size(basis, 2);
            points = zeros(numel(origin), k + 1);
            points(:, 1) = origin;
            for i = 2:k + 1
                magnitude = 1.0 + 4.0 * obj.Random.nextDouble();
                if obj.Random.nextDouble() < 0.5
                    sgn = -1.0;
                else
                    sgn = 1.0;
                end
                points(:, i) = origin + (magnitude * sgn) * basis(:, i - 1);
            end
        end

        function e = attitudeError(obj, actual, expected) %#ok<INUSL>
            %ATTITUDEERROR Subspace error plus the relative error of the oriented weight (1 when the grades differ).
            k = expected.SubspaceDimensions;
            if actual.SubspaceDimensions ~= k
                e = 1.0;
                return;
            end
            scale = max(1.0, abs(expected.Weight));
            if k == 0
                e = abs(actual.Weight - expected.Weight) / scale;
                return;
            end
            qa = actual.BasisMatrix;
            qe = expected.BasisMatrix;
            cross = qa.' * qe;
            subspaceErr = nuga.validations.CgaCommon.fro(qe - qa * cross);
            orientedWeight = actual.Weight * nuga.validations.CgaCommon.sign(nuga.validations.CgaCommon.det(cross));
            e = subspaceErr + abs(orientedWeight - expected.Weight) / scale;
        end

        function labels = wittBasisSubscripts(obj, latex)
            %WITTBASISSUBSCRIPTS Basis labels {'o', '-inf' (or LaTeX), '1', ..., 'n'} as a cell of char.
            labels = repmat({''}, 1, obj.EuclideanDimensions + 2);
            labels{1} = 'o';
            if latex
                labels{2} = '\bar{\infty}';
            else
                labels{2} = ['-' char(8734)];
            end
            for i = 1:obj.EuclideanDimensions
                labels{obj.EuclideanOffset + i} = sprintf('%d', i);
            end
        end

        function result = wittToCanonicalVector(obj, v)
            %WITTTOCANONICALVECTOR Witt coordinates (e_o, -e_inf, e_1..e_n) to canonical (e_1..e_n, e_+, e_-).
            n = obj.EuclideanDimensions;
            result = nuga.validations.CgaCommon.vdense(n + 2);
            for i = 1:n
                result(i) = v(obj.EuclideanOffset + i);
            end
            a = v(1);
            b = v(2);
            result(n + 1) = -0.5 * a - b;
            result(n + 2) = 0.5 * a - b;
        end

        function result = wittToCanonicalColumns(obj, columns)
            %WITTTOCANONICALCOLUMNS wittToCanonicalVector applied to every column.
            result = nuga.validations.CgaCommon.mdense(obj.EuclideanDimensions + 2, size(columns, 2));
            for j = 1:size(columns, 2)
                result(:, j) = obj.wittToCanonicalVector(columns(:, j));
            end
        end

        function e = bladeError(obj, actual, expected) %#ok<INUSL>
            %BLADEERROR Subspace error plus the relative error of the oriented weight (1 when the grades differ).
            k = expected.SubspaceDimensions;
            if actual.SubspaceDimensions ~= k
                e = 1.0;
                return;
            end
            scale = max(1.0, abs(expected.Weight));
            if k == 0
                e = abs(actual.Weight - expected.Weight) / scale;
                return;
            end
            qa = actual.BasisMatrix;
            qe = expected.BasisMatrix;
            cross = qa.' * qe;
            orientedWeight = actual.Weight * nuga.validations.CgaCommon.sign(nuga.validations.CgaCommon.det(cross));
            e = nuga.validations.CgaCommon.fro(qe - qa * cross) + abs(orientedWeight - expected.Weight) / scale;
        end
    end

    methods (Static, Hidden)
        function r = pyMin(a, b)
            %PYMIN Python min(a, b): a unless b < a (NaN in a is kept).
            if b < a
                r = b;
            else
                r = a;
            end
        end
    end

    % ============================================================== benchmarks
    methods
        function runIpnsPointsRenderBenchmark(obj)
            %RUNIPNSPOINTSRENDERBENCHMARK Text and LaTeX rendering of an OPNS point pair (default and Witt subscripts).
            sp = obj.Space;
            isBlank = @nuga.validations.CgaCommon.isBlank;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('OPNS point pair rendering (empty output counts 1 per format)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runIpnsPointsRenderBenchmark: returns its error.
                pair = sp.point(obj.randomVector()).gaOp(sp.point(obj.randomVector()));
                err = obj.flag(~isBlank(pair.toGaText())) + obj.flag(~isBlank(pair.toGaLatex())) ...
                    + obj.flag(~isBlank(pair.toGaText(obj.wittBasisSubscripts(false)))) ...
                    + obj.flag(~isBlank(pair.toGaLatex(obj.wittBasisSubscripts(true))));
            end
        end

        function runCgaBasisVectorsBenchmark(obj)
            %RUNCGABASISVECTORSBENCHMARK e_o and e_inf are null and e_o . e_inf = -1.
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(1);
            stats.add(obj.guard(@trialBody));
            obj.printResults(['e_o, e_' char(8734) ' null and e_o ' char(183) ' e_' char(8734) ' = -1'], stats);

            function err = trialBody()
                %TRIALBODY One trial of runCgaBasisVectorsBenchmark: returns its error.
                eo = sp.eo();
                ei = sp.ei();
                metric = sp.MinkowskiSpaceBase;
                err = abs(metric.innerProduct(eo.toVector(), eo.toVector()));
                err = err + abs(metric.innerProduct(ei.toVector(), ei.toVector()));
                err = err + abs(metric.innerProduct(eo.toVector(), ei.toVector()) + 1.0);
            end
        end

        function runCgaPointConstructionBenchmark(obj)
            %RUNCGAPOINTCONSTRUCTIONBENCHMARK A CGA point is a vector whose Euclidean part is the point.
            sp = obj.Space;
            n = obj.EuclideanDimensions;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('CGa point construction (grade 1, Euclidean part)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runCgaPointConstructionBenchmark: returns its error.
                p = obj.randomPoint();
                cgaPoint = sp.point(p);
                err = obj.flag(cgaPoint.SubspaceDimensions == 1);
                extracted = sp.getCgaEuclideanPart(cgaPoint).toVector();
                for i = 1:n
                    err = err + abs(extracted(i) - p(i));
                end
            end
        end

        function runCgaPointNullConditionBenchmark(obj)
            %RUNCGAPOINTNULLCONDITIONBENCHMARK p . p = 0 for a CGA point.
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults(['CGa point null condition p ' char(183) ' p = 0'], stats);

            function err = trialBody()
                %TRIALBODY One trial of runCgaPointNullConditionBenchmark: returns its error.
                pointVector = sp.point(obj.randomPoint()).toVector();
                err = abs(sp.MinkowskiSpaceBase.innerProduct(pointVector, pointVector));
            end
        end

        function runIpnsHyperPlaneConstructionBenchmark(obj)
            %RUNIPNSHYPERPLANECONSTRUCTIONBENCHMARK The normal of a hyperplane reflection decodes as an IPNS flat of zero radius.
            sp = obj.Space;
            rnd = obj.Random;
            n = obj.EuclideanDimensions;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('IPNS hyperplane construction (Flat, zero radius)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runIpnsHyperPlaneConstructionBenchmark: returns its error.
                normal = rnd.getMathNetRealVector(n, 1.0);
                distance = rnd.nextDouble() * 5.0;
                plane = sp.hyperPlaneReflection(normal, distance);
                planeBlade = sp.MinkowskiSpaceBase.vector(double(plane.ReflectionVectorsMatrix(:, 1)));
                components = sp.decodeIpnsHyperPlane(planeBlade);
                err = obj.flag(components.Kind == nuga.geometry.CGaBladeKind.FLAT) + abs(components.SquaredRadius);
            end
        end

        function runOpnsHyperPlaneConstructionBenchmark(obj)
            %RUNOPNSHYPERPLANECONSTRUCTIONBENCHMARK The undual of an IPNS hyperplane decodes with its foot point and normal.
            sp = obj.Space;
            rnd = obj.Random;
            l2 = @nuga.validations.CgaCommon.l2;
            dot = @nuga.validations.CgaCommon.dot;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('OPNS hyperplane (Flat, foot point, normal)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runOpnsHyperPlaneConstructionBenchmark: returns its error.
                normal = obj.randomUnitVector();
                distance = rnd.nextDouble() * 5.0;
                opnsPlane = sp.ipnsHyperPlane(normal, distance).gaUndual();
                components = sp.decodeOpnsHyperPlane(opnsPlane);
                err = obj.flag(components.Kind == nuga.geometry.CGaBladeKind.FLAT);
                err = err + obj.relativeError(components.Center, normal * distance);
                decodedNormal = components.getVgaNormal().toVector();
                err = err + l2(decodedNormal - dot(decodedNormal, normal) * normal) / l2(decodedNormal);
            end
        end

        function runHyperPlaneRoundTripBenchmark(obj)
            %RUNHYPERPLANEROUNDTRIPBENCHMARK IPNS and OPNS hyperplane decoders agree.
            sp = obj.Space;
            rnd = obj.Random;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('IPNS / OPNS hyperplane round trip (kind, weight, center, attitude)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runHyperPlaneRoundTripBenchmark: returns its error.
                normal = obj.randomNonZeroVector();
                distance = rnd.nextDouble() * 5.0;
                ipnsBlade = sp.ipnsHyperPlane(normal, distance);
                opnsBlade = ipnsBlade.gaUndual();
                ipnsComponents = sp.decodeIpnsHyperPlane(ipnsBlade);
                opnsComponents = sp.decodeOpnsHyperPlane(opnsBlade);
                err = obj.flag(ipnsComponents.Kind == opnsComponents.Kind) ...
                    + abs(ipnsComponents.getWeight() - opnsComponents.getWeight()) ...
                    + obj.relativeError(opnsComponents.Center, ipnsComponents.Center) ...
                    + obj.flag(ipnsComponents.isSameAs(opnsComponents, sp.Tolerances.Geometric));
            end
        end

        function runBladeClassificationBenchmark(obj)
            %RUNBLADECLASSIFICATIONBENCHMARK Sphere, point and direction predicates, also for tiny and huge weights.
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Blade classification (sphere, point, direction, weight invariance)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runBladeClassificationBenchmark: returns its error.
                center = obj.randomPoint();
                sphere = sp.ipnsHyperSphere(center, obj.randomSquaredRadius());
                err = obj.flag(sp.isRound(sphere));
                err = err + obj.flag(~sp.isFlat(sphere));
                err = err + obj.flag(~sp.isTangent(sphere));
                err = err + obj.flag(~sp.isDirection(sphere));
                point = sp.ipnsHyperSphere(center, 0.0);
                err = err + obj.flag(sp.getIpnsBladeKind(point) == nuga.geometry.CGaBladeKind.TANGENT);
                err = err + obj.flag(sp.isRound(sphere.times(1e-9)));
                err = err + obj.flag(sp.isRound(sphere.times(1e9)));
                err = err + obj.flag(sp.isTangent(point.times(1e-9)));
                err = err + obj.flag(sp.isTangent(point.times(1e9)));
                dirBlade = sp.ei().gaOp(sp.euclideanPseudoscalar());
                err = err + obj.flag(sp.isDirection(dirBlade));
            end
        end

        function runDirectionClassificationBenchmark(obj)
            %RUNDIRECTIONCLASSIFICATIONBENCHMARK E ^ e_inf is a direction (and nothing else) that contains e_inf.
            sp = obj.Space;
            n = obj.EuclideanDimensions;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults(['Direction classification (E ' char(8743) ' e_' char(8734) ')'], stats);

            function err = trialBody()
                %TRIALBODY One trial of runDirectionClassificationBenchmark: returns its error.
                euclideanDir = nuga.EuclideanQuadraticSpace.euclidean(n).vector(obj.randomVector(1.0));
                cgaDir = sp.euclideanSubspace(euclideanDir);
                direction = cgaDir.gaOp(sp.ei());
                err = obj.flag(sp.isDirection(direction));
                err = err + obj.flag(~sp.isFlat(direction));
                err = err + obj.flag(~sp.isRound(direction));
                err = err + obj.flag(~sp.isTangent(direction));
                infWedgeDir = sp.ei().gaOp(direction);
                err = err + abs(infWedgeDir.magnitudeSquared());
                err = err + obj.flag(direction.contains(sp.ei()));
            end
        end

        function runFlatClassificationBenchmark(obj)
            %RUNFLATCLASSIFICATIONBENCHMARK A hyperplane is a flat only.
            sp = obj.Space;
            rnd = obj.Random;
            n = obj.EuclideanDimensions;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Flat classification (hyperplane)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runFlatClassificationBenchmark: returns its error.
                normal = rnd.getMathNetRealVector(n, 1.0);
                distance = rnd.nextDouble() * 5.0;
                plane = sp.hyperPlaneReflection(normal, distance);
                planeBlade = sp.MinkowskiSpaceBase.vector(double(plane.ReflectionVectorsMatrix(:, 1)));
                err = obj.flag(sp.isFlat(planeBlade));
                err = err + obj.flag(~sp.isDirection(planeBlade));
                err = err + obj.flag(~sp.isRound(planeBlade));
                err = err + obj.flag(~sp.isTangent(planeBlade));
            end
        end

        function runTangentClassificationBenchmark(obj)
            %RUNTANGENTCLASSIFICATIONBENCHMARK Exact tangents classify as tangents, rounds as rounds.
            sp = obj.Space;
            rnd = obj.Random;
            n = obj.EuclideanDimensions;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Tangent classification (exact tangents vs rounds)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runTangentClassificationBenchmark: returns its error.
                center = obj.randomPoint();
                k = 1 + rnd.next(n);
                attitude = sp.EuclideanSpaceBase.subspace(nuga.validations.CgaCommon.mdense(n, k, ...
                    @(varargin) 2.0 * rnd.nextDouble() - 1.0));
                opnsTangent = sp.opnsTangent(center, attitude);
                err = obj.flag(sp.getOpnsBladeKind(opnsTangent) == nuga.geometry.CGaBladeKind.TANGENT);
                err = err + obj.relativeError(sp.decodeOpnsTangentCenter(opnsTangent), center);
                ipnsTangent = sp.ipnsTangent(center, attitude);
                err = err + obj.flag(sp.getIpnsBladeKind(ipnsTangent) == nuga.geometry.CGaBladeKind.TANGENT);
                opnsRound = sp.opnsRound(center, attitude, obj.randomSquaredRadius());
                err = err + obj.flag(sp.getOpnsBladeKind(opnsRound) == nuga.geometry.CGaBladeKind.ROUND);
            end
        end

        function runAttitudeExtractionBenchmark(obj)
            %RUNATTITUDEEXTRACTIONBENCHMARK A hypersphere's attitude spans the Euclidean space.
            sp = obj.Space;
            n = obj.EuclideanDimensions;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Sphere attitude spans Euclidean space', stats);

            function err = trialBody()
                %TRIALBODY One trial of runAttitudeExtractionBenchmark: returns its error.
                sphere = sp.ipnsHyperSphere(obj.randomPoint(), obj.randomSquaredRadius());
                attitude = sp.decodeIpnsHyperSphereVgaAttitude(sphere);
                err = obj.flag(attitude.SubspaceDimensions == n);
            end
        end

        function runWeightExtractionBenchmark(obj)
            %RUNWEIGHTEXTRACTIONBENCHMARK The weight of an IPNS hypersphere is decoded.
            sp = obj.Space;
            rnd = obj.Random;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Sphere weight extraction', stats);

            function err = trialBody()
                %TRIALBODY One trial of runWeightExtractionBenchmark: returns its error.
                weight = rnd.nextDouble() * 2.0 + 0.5;
                sphere = sp.ipnsHyperSphere(obj.randomPoint(), obj.randomSquaredRadius(), weight);
                decodedWeight = sp.decodeIpnsHyperSphereWeight(sphere);
                err = abs(decodedWeight - weight);
            end
        end

        function runCenterExtractionBenchmark(obj)
            %RUNCENTEREXTRACTIONBENCHMARK The centre of an IPNS hypersphere is decoded.
            sp = obj.Space;
            n = obj.EuclideanDimensions;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Sphere center extraction', stats);

            function err = trialBody()
                %TRIALBODY One trial of runCenterExtractionBenchmark: returns its error.
                center = obj.randomPoint();
                sphere = sp.ipnsHyperSphere(center, obj.randomSquaredRadius());
                extractedCenter = sp.decodeIpnsHyperSphereCenter(sphere);
                err = 0.0;
                for i = 1:n
                    err = err + abs(extractedCenter(i) - center(i));
                end
            end
        end

        function runRadiusExtractionBenchmark(obj)
            %RUNRADIUSEXTRACTIONBENCHMARK Real, imaginary and zero squared radii are decoded.
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Sphere squared radius extraction (real, imaginary, point)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runRadiusExtractionBenchmark: returns its error.
                center = obj.randomPoint();
                rSq = obj.randomSquaredRadius();
                realSphere = sp.ipnsHyperSphere(center, rSq);
                err = abs(sp.decodeIpnsHyperSphereSquaredRadius(realSphere) - rSq);
                imagRSq = -obj.randomSquaredRadius();
                imagSphere = sp.ipnsHyperSphere(center, imagRSq);
                err = err + abs(sp.decodeIpnsHyperSphereSquaredRadius(imagSphere) - imagRSq);
                pointSphere = sp.ipnsHyperSphere(center, 0.0);
                err = err + abs(sp.decodeIpnsHyperSphereSquaredRadius(pointSphere));
            end
        end

        function runTranslationVersorBenchmark(obj)
            %RUNTRANSLATIONVERSORBENCHMARK A translator is even with unit scale.
            sp = obj.Space;
            rnd = obj.Random;
            n = obj.EuclideanDimensions;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Translation versor (even, unit scale)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runTranslationVersorBenchmark: returns its error.
                translator = sp.translation(rnd.getMathNetRealVector(n, 3.0));
                err = obj.flag(mod(translator.Count, 2) == 0);
                err = err + abs(translator.ScalingFactor - 1.0);
            end
        end

        function runRotationVersorBenchmark(obj)
            %RUNROTATIONVERSORBENCHMARK Rotors from a plane and angle (and the 2D / 3D shortcuts) rotate points.
            if obj.EuclideanDimensions < 2
                return;
            end
            sp = obj.Space;
            rnd = obj.Random;
            n = obj.EuclideanDimensions;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults(['Rotation versor (even, unit scale, rotates u ' char(8594) ' v)'], stats);

            function err = trialBody()
                %TRIALBODY One trial of runRotationVersorBenchmark: returns its error.
                radians = rnd.nextDouble() * pi * 2;
                angle = nuga.validations.CgaCommon.rad(radians);
                x = obj.randomPoint();
                [u, v] = obj.randomOrthonormalPair();
                rotor = sp.euclideanRotationFromPlaneAngle(u, v, angle);
                err = obj.flag(mod(rotor.Count, 2) == 0) + abs(rotor.ScalingFactor - 1.0);
                err = err + obj.relativeError(obj.mapPoint(rotor, x), obj.rotateInPlane(x, u, v, radians));
                e1 = obj.unitBasisVector(1);
                e2 = obj.unitBasisVector(2);
                if n == 2
                    rotor2 = sp.euclideanRotation2d(angle);
                    err = err + obj.flag(mod(rotor2.Count, 2) == 0);
                    err = err + obj.relativeError(obj.mapPoint(rotor2, x), obj.rotateInPlane(x, e1, e2, radians));
                end
                if n == 3
                    rotor3 = sp.euclideanRotation3d(nuga.validations.CgaCommon.vecOf(0, 0, 1), angle);
                    err = err + obj.flag(mod(rotor3.Count, 2) == 0);
                    err = err + obj.relativeError(obj.mapPoint(rotor3, x), obj.rotateInPlane(x, e1, e2, radians));
                end
            end
        end

        function point = randomPointAwayFromOrigin(obj)
            %RANDOMPOINTAWAYFROMORIGIN A random point with norm above 1e-6 (at most 100 draws, then (1, ..., 1)).
            for attempt = 1:100
                point = obj.randomPoint();
                if norm(point) > 1e-6
                    return;
                end
            end
            point = ones(obj.EuclideanDimensions, 1);
        end

        function runDilationVersorBenchmark(obj)
            %RUNDILATIONVERSORBENCHMARK A dilator is even and scales distances from the origin.
            sp = obj.Space;
            rnd = obj.Random;
            n = obj.EuclideanDimensions;
            l2 = @nuga.validations.CgaCommon.l2;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Dilation versor (even; distances scale from origin)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runDilationVersorBenchmark: returns its error.
                scale = rnd.nextDouble() * 3.0 + 0.5;
                dilator = sp.scaling(scale);
                err = obj.flag(mod(dilator.Count, 2) == 0);
                point = obj.randomPointAwayFromOrigin();
                cgaPoint = sp.point(point);
                mapped = double(cgaPoint.toVector());
                mapped(:) = dilator.mapVector(cgaPoint.toVector());
                eoCoeff = mapped(obj.EoIndex);
                if abs(eoCoeff) <= sp.Tolerances.Zero
                    err = 1.0;      % an image at infinity is a failure, never a silent pass
                    return;
                end
                mappedEuclidean = nuga.validations.CgaCommon.subVector(mapped, obj.EuclideanOffset + 1, n) / eoCoeff;
                err = err + abs(l2(mappedEuclidean) - l2(point) * scale);
            end
        end

        function runVersorCompositionBenchmark(obj)
            %RUNVERSORCOMPOSITIONBENCHMARK T(t1) o T(t2) = T(t1 + t2).
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults(['Versor composition (T(t' char(8321) ')' char(8728) 'T(t' char(8322) ') = T(t' ...
                char(8321) ' + t' char(8322) '))'], stats);

            function err = trialBody()
                %TRIALBODY One trial of runVersorCompositionBenchmark: returns its error.
                t1 = obj.randomVector(2.0);
                t2 = obj.randomVector(2.0);
                composed = sp.translation(t1).compose(sp.translation(t2));
                x = obj.randomPoint();
                err = obj.flag(mod(composed.Count, 2) == 0) + obj.relativeError(obj.mapPoint(composed, x), x + t1 + t2);
            end
        end

        function runVersorInverseBenchmark(obj)
            %RUNVERSORINVERSEBENCHMARK V V^-1 is the identity on points.
            if obj.EuclideanDimensions < 2
                return;
            end
            sp = obj.Space;
            rnd = obj.Random;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults(['Versor inverse (V' char(183) 'V' char(8315) char(185) ' = identity on points)'], stats);

            function err = trialBody()
                %TRIALBODY One trial of runVersorInverseBenchmark: returns its error.
                [u, v] = obj.randomOrthonormalPair();
                angle = nuga.validations.CgaCommon.rad(rnd.nextDouble() * pi * 2);
                versor = sp.translation(obj.randomVector(2.0)).compose(sp.euclideanRotationFromPlaneAngle(u, v, angle));
                ident = versor.compose(versor.getInverse());
                x = obj.randomPoint();
                err = abs(ident.ScalingFactor - 1.0) + obj.relativeError(obj.mapPoint(ident, x), x);
            end
        end

        function runBivectorSimilitudeBenchmark(obj)
            %RUNBIVECTORSIMILITUDEBENCHMARK The exponential of the e1 e2 blade of weight theta rotates by theta.
            if obj.EuclideanDimensions < 2
                return;
            end
            sp = obj.Space;
            rnd = obj.Random;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults(['Bivector similitude (even, scale 1, rotation by ' char(952) ' in e' char(8321) ...
                'e' char(8322) ')'], stats);

            function err = trialBody()
                %TRIALBODY One trial of runBivectorSimilitudeBenchmark: returns its error.
                conformalDim = sp.MinkowskiSpaceBase.Dimensions;
                bivectorBasis = nuga.validations.CgaCommon.mdense(conformalDim, 2);
                bivectorBasis(obj.EuclideanOffset + 1, 1) = 1.0;
                bivectorBasis(obj.EuclideanOffset + 2, 2) = 1.0;
                radians = rnd.nextDouble() * pi;
                bivector = sp.MinkowskiSpaceBase.subspace(bivectorBasis, radians, true);
                similitude = sp.MinkowskiSpaceBase.similitudeFromBivector(bivector);
                err = abs(similitude.ScalingFactor - 1.0);
                err = err + obj.flag(mod(similitude.Count, 2) == 0);
                x = obj.randomPoint();
                image = obj.mapPoint(similitude, x);
                e1 = obj.unitBasisVector(1);
                e2 = obj.unitBasisVector(2);
                err = err + nuga.validations.WittCGaAccuracyEvaluator.pyMin( ...
                    obj.relativeError(image, obj.rotateInPlane(x, e1, e2, radians)), ...
                    obj.relativeError(image, obj.rotateInPlane(x, e1, e2, -radians)));
            end
        end

        function runMusicalIsomorphismBenchmark(obj)
            %RUNMUSICALISOMORPHISMBENCHMARK The musical isomorphism maps e_inf to -e_o and e_o to -e_inf.
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(1);
            stats.add(obj.guard(@trialBody));
            obj.printResults(['Musical isomorphism e_' char(8734) ' ' char(8614) ' -e_o, e_o ' char(8614) ...
                ' -e_' char(8734)], stats);

            function err = trialBody()
                %TRIALBODY One trial of runMusicalIsomorphismBenchmark: returns its error.
                musicalIso = sp.musicalIsomorphism();
                ei = sp.ei();
                eo = sp.eo();
                conformalDim = sp.MinkowskiSpaceBase.Dimensions;
                mappedEi = double(ei.toVector());
                mappedEi(:) = musicalIso.mapVector(ei.toVector());
                expectedEiMap = eo.toVector() * -1.0;
                mappedEo = double(eo.toVector());
                mappedEo(:) = musicalIso.mapVector(eo.toVector());
                expectedEoMap = ei.toVector() * -1.0;
                err = 0.0;
                for i = 1:conformalDim
                    err = err + abs(mappedEi(i) - expectedEiMap(i));
                    err = err + abs(mappedEo(i) - expectedEoMap(i));
                end
            end
        end

        function runPointTranslationBenchmark(obj)
            %RUNPOINTTRANSLATIONBENCHMARK A translated point stays a vector and recovers both positions.
            sp = obj.Space;
            rnd = obj.Random;
            n = obj.EuclideanDimensions;
            l2 = @nuga.validations.CgaCommon.l2;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Point translation (grade 1, recovered positions)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runPointTranslationBenchmark: returns its error.
                p = rnd.getMathNetRealVector(n, 1.0) * rnd.getFloat64(-10, 10);
                t = rnd.getMathNetRealVector(n, 1.0) * rnd.getFloat64(-10, 10);
                q = p + t;
                cgaQ = sp.translation(t).mapSubspace(sp.point(p));
                qVector = cgaQ.toVector();
                cgaQeoScalar = qVector(obj.EoIndex);
                err = obj.flag(cgaQ.Grade == 1);
                err = err + obj.flag(cgaQeoScalar > 1e-8);
                q1 = nuga.validations.CgaCommon.subVector(cgaQ.toVector(), obj.EuclideanOffset + 1, n) / cgaQeoScalar;
                p1 = q1 - t;
                err = err + l2(q1 - q);
                err = err + l2(p1 - p);
            end
        end

        function runEmbedEuclideanSimilitudeBenchmark(obj)
            %RUNEMBEDEUCLIDEANSIMILITUDEBENCHMARK An embedded Euclidean similitude maps x to s R x and fixes the origin.
            if obj.EuclideanDimensions < 2
                return;
            end
            sp = obj.Space;
            rnd = obj.Random;
            n = obj.EuclideanDimensions;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults(['Embedded Euclidean similitude (x ' char(8614) ' sRx, origin fixed)'], stats);

            function err = trialBody()
                %TRIALBODY One trial of runEmbedEuclideanSimilitudeBenchmark: returns its error.
                euclideanSpace = nuga.EuclideanQuadraticSpace.euclidean(n);
                angle = nuga.validations.CgaCommon.rad(rnd.nextDouble() * pi);
                rotationMatrix = eye(n);
                rotationMatrix(1, 1) = angle.CosValue;
                rotationMatrix(1, 2) = -angle.SinValue;
                rotationMatrix(2, 1) = angle.SinValue;
                rotationMatrix(2, 2) = angle.CosValue;
                magnitude = rnd.nextDouble() * 2.0 + 0.5;
                if rnd.nextDouble() < 0.5
                    sgn = -1.0;
                else
                    sgn = 1.0;
                end
                scale = magnitude * sgn;
                euclideanSimilitude = euclideanSpace.similitudeFromIsometryMatrix(rotationMatrix, scale);
                cgaSimilitude = sp.euclideanSimilitude(euclideanSimilitude);
                x = obj.randomPoint();
                err = obj.relativeError(obj.mapPoint(cgaSimilitude, x), scale * (rotationMatrix * x));
                origin = nuga.validations.CgaCommon.vdense(n);
                mappedOrigin = cgaSimilitude.mapVector(sp.point(origin).toVector());
                err = err + abs(sp.MinkowskiSpaceBase.innerProduct(mappedOrigin, mappedOrigin));
                err = err + nuga.validations.CgaCommon.l2(obj.toEuclidean(mappedOrigin));
            end
        end

        function runTranslationFromPointsBenchmark(obj)
            %RUNTRANSLATIONFROMPOINTSBENCHMARK The translator from two points maps the first to the second.
            sp = obj.Space;
            n = obj.EuclideanDimensions;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults(['Translation from points (fromPoint ' char(8614) ' toPoint)'], stats);

            function err = trialBody()
                %TRIALBODY One trial of runTranslationFromPointsBenchmark: returns its error.
                fromPoint = obj.randomPoint();
                toPoint = obj.randomPoint();
                translator = sp.translationFromPoints(fromPoint, toPoint);
                cgaFrom = sp.point(fromPoint);
                mapped = double(cgaFrom.toVector());
                mapped(:) = translator.mapVector(cgaFrom.toVector());
                mappedEuclidean = nuga.validations.CgaCommon.subVector(mapped, obj.EuclideanOffset + 1, n);
                err = 0.0;
                for i = 1:n
                    err = err + abs(mappedEuclidean(i) - toPoint(i));
                end
            end
        end

        function runSphereDilationBenchmark(obj)
            %RUNSPHEREDILATIONBENCHMARK Dilation about the origin scales the radius and the centre.
            sp = obj.Space;
            rnd = obj.Random;
            n = obj.EuclideanDimensions;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Sphere dilation about origin (radius and center scale)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runSphereDilationBenchmark: returns its error.
                rSq = obj.randomSquaredRadius();
                scale = rnd.nextDouble() * 2.0 + 0.5;
                expectedRSq = rSq * scale * scale;
                dilator = sp.scaling(scale);
                originCenter = nuga.validations.CgaCommon.vdense(n);
                originSphere = sp.ipnsHyperSphere(originCenter, rSq);
                mappedOriginSphere = dilator.mapSubspace(originSphere);
                err = obj.flag(mappedOriginSphere.SubspaceDimensions == originSphere.SubspaceDimensions);
                originComponents = sp.decodeIpnsHyperSphere(mappedOriginSphere);
                err = err + abs(originComponents.SquaredRadius - expectedRSq);
                for i = 1:n
                    err = err + abs(originComponents.Center(i));
                end
                offCenter = obj.randomPoint();
                offCenterSphere = sp.ipnsHyperSphere(offCenter, rSq);
                mappedOffCenterSphere = dilator.mapSubspace(offCenterSphere);
                offCenterComponents = sp.decodeIpnsHyperSphere(mappedOffCenterSphere);
                err = err + abs(offCenterComponents.SquaredRadius - expectedRSq);
                expectedCenter = offCenter * scale;
                for i = 1:n
                    err = err + abs(offCenterComponents.Center(i) - expectedCenter(i));
                end
            end
        end

        function runDilationAboutArbitraryCenterBenchmark(obj)
            %RUNDILATIONABOUTARBITRARYCENTERBENCHMARK Dilation about a sphere's centre keeps the centre and scales the radius.
            sp = obj.Space;
            rnd = obj.Random;
            n = obj.EuclideanDimensions;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Dilation about arbitrary center (center kept, radius scales)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runDilationAboutArbitraryCenterBenchmark: returns its error.
                center = obj.randomPoint();
                scale = rnd.nextDouble() * 2.0 + 0.5;
                rSq = obj.randomSquaredRadius();
                sphere = sp.ipnsHyperSphere(center, rSq);
                dilator = sp.dilation(scale, center);
                mappedSphere = dilator.mapSubspace(sphere);
                components = sp.decodeIpnsHyperSphere(mappedSphere);
                err = 0.0;
                for i = 1:n
                    err = err + abs(components.Center(i) - center(i));
                end
                err = err + abs(components.SquaredRadius - rSq * scale * scale);
            end
        end

        function runPlaneReflectionBenchmark(obj)
            %RUNPLANEREFLECTIONBENCHMARK Hyperplane reflection keeps points null and puts the midpoint on the plane.
            sp = obj.Space;
            rnd = obj.Random;
            n = obj.EuclideanDimensions;
            dot = @nuga.validations.CgaCommon.dot;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Hyperplane reflection (null kept, midpoint on plane)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runPlaneReflectionBenchmark: returns its error.
                normal = obj.randomUnitVector();
                distance = rnd.nextDouble() * 3.0;
                point = obj.randomPoint();
                reflector = sp.hyperPlaneReflection(normal, distance);
                cgaPoint = sp.point(point);
                reflected = double(cgaPoint.toVector());
                reflected(:) = reflector.mapVector(cgaPoint.toVector());
                err = abs(sp.MinkowskiSpaceBase.innerProduct(reflected, reflected));
                reflectedEuclidean = nuga.validations.CgaCommon.subVector(reflected, obj.EuclideanOffset + 1, n);
                midpoint = (point + reflectedEuclidean) / 2.0;
                err = err + abs(dot(normal, midpoint) - distance);
                diff = reflectedEuclidean - point;
                diffPerp = diff - dot(diff, normal) * normal;
                err = err + nuga.validations.CgaCommon.l2(diffPerp);
            end
        end

        function runPointReflectionBenchmark(obj)
            %RUNPOINTREFLECTIONBENCHMARK The centre of a point reflection is the midpoint of a point and its image.
            sp = obj.Space;
            n = obj.EuclideanDimensions;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Point reflection (center is midpoint)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runPointReflectionBenchmark: returns its error.
                center = obj.randomPoint();
                target = obj.randomPoint();
                reflector = sp.pointReflection(center);
                cgaTarget = sp.point(target);
                reflected = double(cgaTarget.toVector());
                reflected(:) = reflector.mapVector(cgaTarget.toVector());
                err = abs(sp.MinkowskiSpaceBase.innerProduct(reflected, reflected));
                reflectedEuclidean = nuga.validations.CgaCommon.subVector(reflected, obj.EuclideanOffset + 1, n);
                midpoint = (target + reflectedEuclidean) / 2.0;
                for i = 1:n
                    err = err + abs(midpoint(i) - center(i));
                end
            end
        end

        function runPointInversionBenchmark(obj)
            %RUNPOINTINVERSIONBENCHMARK Spherical inversion p' = c + r^2 (p - c) / |p - c|^2.
            sp = obj.Space;
            l2 = @nuga.validations.CgaCommon.l2;
            dot = @nuga.validations.CgaCommon.dot;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults(['Spherical inversion (p' char(8242) ' = c + r' char(178) '(p ' char(8722) ...
                ' c)/|p ' char(8722) ' c|' char(178) ')'], stats);

            function err = trialBody()
                %TRIALBODY One trial of runPointInversionBenchmark: returns its error.
                center = obj.randomPoint();
                rSq = obj.randomSquaredRadius();
                point = obj.randomPoint();
                while l2(point - center) < 1e-3
                    point = obj.randomPoint();
                end
                inversion = sp.sphericalInversion(center, rSq);
                inverted = inversion.mapVector(sp.point(point).toVector());
                err = abs(sp.MinkowskiSpaceBase.innerProduct(inverted, inverted)) / dot(inverted, inverted);
                offset = point - center;
                expected = center + rSq / dot(offset, offset) * offset;
                err = err + obj.relativeError(obj.toEuclidean(inverted), expected);
            end
        end

        function runOriginReflectionBenchmark(obj)
            %RUNORIGINREFLECTIONBENCHMARK The origin reflection maps x to -x.
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults(['Origin reflection (x ' char(8614) ' -x)'], stats);

            function err = trialBody()
                %TRIALBODY One trial of runOriginReflectionBenchmark: returns its error.
                reflector = sp.originReflection();
                point1 = obj.randomPoint();
                p = sp.point(point1);
                q = reflector.mapSubspace(p);
                qVector = q.toVector();
                q = q / qVector(obj.EoIndex);
                point2 = sp.getCgaEuclideanPart(q).toVector();
                err = nuga.validations.CgaCommon.l2(point1 + point2);
            end
        end

        function runCircularRotationBenchmark(obj)
            %RUNCIRCULARROTATIONBENCHMARK A circular rotation fixes its circle and R(theta)^2 = R(2 theta).
            if obj.EuclideanDimensions < 3
                return;
            end
            sp = obj.Space;
            rnd = obj.Random;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults(['Circular rotation (circle fixed, R(' char(952) ')' char(178) ' = R(2' char(952) '))'], stats);

            function err = trialBody()
                %TRIALBODY One trial of runCircularRotationBenchmark: returns its error.
                rad = @nuga.validations.CgaCommon.rad;
                center = obj.randomPoint();
                radius = sqrt(obj.randomSquaredRadius());
                normal = obj.randomNonZeroVector();
                radians = rnd.nextDouble() * pi;
                rotor = sp.circularRotation(center, radius, normal, rad(radians));
                rotor2 = sp.circularRotation(center, radius, normal, rad(2.0 * radians));
                err = obj.flag(mod(rotor.Count, 2) == 0);
                circlePoint = center + radius * obj.randomUnitOrthogonalTo(normal / nuga.validations.CgaCommon.l2(normal));
                err = err + obj.relativeError(obj.mapPoint(rotor, circlePoint), circlePoint);
                x = sp.point(obj.randomPoint()).toVector();
                twice = obj.toEuclidean(rotor.mapVector(rotor.mapVector(x)));
                err = err + obj.relativeError(twice, obj.toEuclidean(rotor2.mapVector(x)));
            end
        end

        function runScaledRigidBodyMotionBenchmark(obj)
            %RUNSCALEDRIGIDBODYMOTIONBENCHMARK x -> s R(x) + t about a pivot on the rotation plane.
            if obj.EuclideanDimensions < 2
                return;
            end
            sp = obj.Space;
            rnd = obj.Random;
            n = obj.EuclideanDimensions;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults(['Scaled rigid body motion (x ' char(8614) ' sR(x) + t)'], stats);

            function err = trialBody()
                %TRIALBODY One trial of runScaledRigidBodyMotionBenchmark: returns its error.
                scale = rnd.nextDouble() * 2.0 + 0.5;
                translation = obj.randomVector(2.0);
                radians = rnd.nextDouble() * pi;
                pivotDistance = 2.0 * rnd.nextDouble() - 1.0;
                [a, b] = obj.randomOrthonormalPair();
                rotationPlane = nuga.EuclideanQuadraticSpace.euclidean(n).subspace(nuga.validations.CgaCommon.columns(a, b));
                trs = sp.scaledRigidBodyMotion(scale, translation, rotationPlane, pivotDistance, ...
                    nuga.validations.CgaCommon.rad(radians));
                u = rotationPlane.basisVector(1);
                v = rotationPlane.basisVector(2);
                signedAngle = nuga.validations.CgaCommon.sign(rotationPlane.Weight) * radians;
                pivot = pivotDistance * u;
                x = obj.randomPoint();
                expected = scale * (pivot + obj.rotateInPlane(x - pivot, u, v, signedAngle)) + translation;
                err = obj.relativeError(obj.mapPoint(trs, x), expected);
            end
        end

        function runCircleReflectionBenchmark(obj)
            %RUNCIRCLEREFLECTIONBENCHMARK A circle reflection is an involution that fixes its circle.
            if obj.EuclideanDimensions < 3
                return;
            end
            sp = obj.Space;
            n = obj.EuclideanDimensions;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Circle reflection (involution, circle fixed)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runCircleReflectionBenchmark: returns its error.
                sphereCenter = obj.randomPoint();
                sphereRSq = obj.randomSquaredRadius();
                planeNormal = obj.randomUnitVector();
                planeDist = nuga.validations.CgaCommon.dot(sphereCenter, planeNormal);
                planeBivector = nuga.EuclideanQuadraticSpace.euclidean(n).vector(planeNormal).gaUndual();
                reflector = sp.circleReflection(sphereCenter, sphereRSq, planeBivector, planeDist);
                circlePoint = sphereCenter + sqrt(sphereRSq) * obj.randomUnitOrthogonalTo(planeNormal);
                err = obj.relativeError(obj.mapPoint(reflector, circlePoint), circlePoint);
                x = sp.point(obj.randomPoint()).toVector();
                twice = reflector.mapVector(reflector.mapVector(x));
                err = err + obj.relativeError(obj.toEuclidean(twice), obj.toEuclidean(x));
            end
        end

        function runRotationAroundPoint2dBenchmark(obj)
            %RUNROTATIONAROUNDPOINT2DBENCHMARK 2D rotation around a point fixes it and turns counter-clockwise.
            if obj.EuclideanDimensions ~= 2
                return;
            end
            sp = obj.Space;
            rnd = obj.Random;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('2D rotation around point (point fixed, counter-clockwise)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runRotationAroundPoint2dBenchmark: returns its error.
                px = rnd.nextDouble() * 5.0;
                py = rnd.nextDouble() * 5.0;
                radians = rnd.nextDouble() * pi * 2;
                rotor = sp.euclideanRotationAroundPoint2d(nuga.validations.CgaCommon.vecOf(px, py), ...
                    nuga.validations.CgaCommon.rad(radians));
                err = obj.flag(mod(rotor.Count, 2) == 0);
                p = [px; py];
                err = err + obj.relativeError(obj.mapPoint(rotor, p), p);
                [s, c] = nuga.validations.CgaCommon.sincos(radians);
                err = err + obj.relativeError(obj.mapPoint(rotor, p + obj.unitBasisVector(1)), p + [c; s]);
            end
        end

        function runRotationAroundAxis3dBenchmark(obj)
            %RUNROTATIONAROUNDAXIS3DBENCHMARK 3D rotation around an axis fixes the axis and is right-handed.
            if obj.EuclideanDimensions ~= 3
                return;
            end
            sp = obj.Space;
            rnd = obj.Random;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('3D rotation around axis (axis fixed, right-handed)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runRotationAroundAxis3dBenchmark: returns its error.
                axisPoint = nuga.validations.CgaCommon.vecOf(rnd.nextDouble() * 5.0, rnd.nextDouble() * 5.0, ...
                    rnd.nextDouble() * 5.0);
                axisDir = nuga.validations.CgaCommon.vecOf(0, 0, 1);
                radians = rnd.nextDouble() * pi * 2;
                rotor = sp.euclideanRotationAroundAxis3d(axisPoint, axisDir, nuga.validations.CgaCommon.rad(radians));
                err = obj.flag(mod(rotor.Count, 2) == 0);
                p = obj.coordinates(axisPoint);
                onAxis = p + 2.0 * obj.unitBasisVector(3);
                err = err + obj.relativeError(obj.mapPoint(rotor, onAxis), onAxis);
                [s, c] = nuga.validations.CgaCommon.sincos(radians);
                err = err + obj.relativeError(obj.mapPoint(rotor, p + obj.unitBasisVector(1)), p + [c; s; 0.0]);
            end
        end

        function runRotationFromQuaternionBenchmark(obj)
            %RUNROTATIONFROMQUATERNIONBENCHMARK The quaternion and axis-angle rotors give the same map.
            if obj.EuclideanDimensions ~= 3
                return;
            end
            sp = obj.Space;
            rnd = obj.Random;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults(['Rotation from quaternion vs axis' char(8211) 'angle (same map)'], stats);

            function err = trialBody()
                %TRIALBODY One trial of runRotationFromQuaternionBenchmark: returns its error.
                axis = obj.randomUnitVector();
                radians = rnd.nextDouble() * pi * 2;
                [sinHalf, cosHalf] = nuga.validations.CgaCommon.sincos(0.5 * radians);
                quaternion = nuga.validations.CgaCommon.quat(cosHalf, sinHalf * axis(1), sinHalf * axis(2), sinHalf * axis(3));
                fromQuaternion = sp.euclideanRotationFromQuaternion3d(quaternion);
                fromAxisAngle = sp.euclideanRotationFromAxisAngle3d(nuga.validations.CgaCommon.vecOf(axis(1), axis(2), ...
                    axis(3)), nuga.validations.CgaCommon.rad(radians));
                x = obj.randomPoint();
                err = obj.relativeError(obj.mapPoint(fromQuaternion, x), obj.mapPoint(fromAxisAngle, x));
            end
        end

        function runMotorFromDualQuaternionBenchmark(obj)
            %RUNMOTORFROMDUALQUATERNIONBENCHMARK The motor of a dual quaternion maps x to R x + t (one trial).
            if obj.EuclideanDimensions ~= 3
                return;
            end
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(1);
            stats.add(obj.guard(@trialBody));
            obj.printResults('Motor from dual quaternion (rotation exercised)', stats);

            function err = trialBody()
                % A random unit rotation with the translation (1, 2, 3), checked on the origin and on a
                % second point (the origin alone does not see the rotation).
                q = arrayfun(@(~) obj.Random.nextDouble() - 0.5, 1:4);
                q = q(:) / norm(q);
                translation = [1; 2; 3];
                dualQuaternion = nuga.geometry.DualQuaternion.fromTranslationRotation(translation, q);
                motor = sp.motorFromDualQuaternion3d(dualQuaternion);
                w = q(1);
                v = q(2:4);
                cross_ = [0, -v(3), v(2); v(3), 0, -v(1); -v(2), v(1), 0];
                rotation = (w * w - v.' * v) * eye(3) + 2.0 * (v * v.') + 2.0 * w * cross_;
                probe = [0.3; -0.7; 1.1];
                err = sum(abs(obj.mapPoint(motor, zeros(3, 1)) - translation)) ...
                    + norm(obj.mapPoint(motor, probe) - (rotation * probe + translation));
            end
        end

        function runScrewMotionBenchmark(obj)
            %RUNSCREWMOTIONBENCHMARK A screw motion translates the points of its axis along the axis.
            if obj.EuclideanDimensions ~= 3
                return;
            end
            sp = obj.Space;
            rnd = obj.Random;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Screw motion (even; axis points translated)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runScrewMotionBenchmark: returns its error.
                axisPoint = nuga.validations.CgaCommon.vecOf(rnd.nextDouble(), rnd.nextDouble(), rnd.nextDouble());
                axisDir = nuga.validations.CgaCommon.vecOf(0, 0, 1);
                angle = nuga.validations.CgaCommon.rad(rnd.nextDouble() * pi);
                distance = rnd.nextDouble() * 2.0;
                screw = sp.screwMotion3d(axisPoint, axisDir, angle, distance);
                err = obj.flag(mod(screw.Count, 2) == 0);
                testPoint = axisPoint + 1.0 * axisDir;
                cgaPoint = sp.point(obj.coordinates(testPoint));
                mapped = double(cgaPoint.toVector());
                mapped(:) = screw.mapVector(cgaPoint.toVector());
                mappedEuclidean = nuga.validations.CgaCommon.subVector(mapped, obj.EuclideanOffset + 1, 3) / mapped(obj.EoIndex);
                expectedZ = testPoint(3) + distance;
                err = err + abs(mappedEuclidean(1) - testPoint(1));
                err = err + abs(mappedEuclidean(2) - testPoint(2));
                err = err + abs(mappedEuclidean(3) - expectedZ);
            end
        end

        function runLoxodromicTransformationBenchmark(obj)
            %RUNLOXODROMICTRANSFORMATIONBENCHMARK Fixed source and sink; the distance ratio is multiplied by e^f.
            sp = obj.Space;
            rnd = obj.Random;
            l2 = @nuga.validations.CgaCommon.l2;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Loxodromic transformation (fixed points, multiplier e^f)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runLoxodromicTransformationBenchmark: returns its error.
                source = obj.randomPoint();
                sink = obj.randomPoint();
                while l2(source - sink) < 1e-2
                    sink = obj.randomPoint();
                end
                factor = 2.0 * rnd.nextDouble() - 1.0;
                loxodromic = sp.loxodromicTransformation(source, sink, factor);
                err = obj.relativeError(obj.mapPoint(loxodromic, source), source);
                err = err + obj.relativeError(obj.mapPoint(loxodromic, sink), sink);
                x = obj.randomPoint();
                y = obj.mapPoint(loxodromic, x);
                ratioX = l2(x - source) / l2(x - sink);
                ratioY = l2(y - source) / l2(y - sink);
                err = err + abs(ratioY / ratioX - exp(factor));
            end
        end

        function runTransversionBenchmark(obj)
            %RUNTRANSVERSIONBENCHMARK A transversor is even and maps points by the special conformal transformation.
            sp = obj.Space;
            dot = @nuga.validations.CgaCommon.dot;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Transversion (even, special conformal map)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runTransversionBenchmark: returns its error.
                v = obj.randomVector(0.2);
                transversor = sp.transversion(v);
                x = obj.randomVector(2.0);
                xSq = dot(x, x);
                expected = (x + xSq * v) / (1.0 + 2.0 * dot(v, x) + dot(v, v) * xSq);
                err = obj.flag(mod(transversor.Count, 2) == 0) + obj.relativeError(obj.mapPoint(transversor, x), expected);
            end
        end

        function runProjectionOnPlaneBenchmark(obj)
            %RUNPROJECTIONONPLANEBENCHMARK Projecting a point onto an OPNS plane gives its foot point.
            sp = obj.Space;
            rnd = obj.Random;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Projection onto plane (foot point)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runProjectionOnPlaneBenchmark: returns its error.
                normal = obj.randomUnitVector();
                distance = rnd.nextDouble() * 3.0;
                x = obj.randomPoint();
                opnsPlane = sp.ipnsHyperPlane(normal, distance).gaUndual();
                foot = obj.toEuclidean(opnsPlane.projectVector(sp.point(x).toVector()));
                expected = x - (nuga.validations.CgaCommon.dot(normal, x) - distance) * normal;
                err = obj.relativeError(foot, expected);
            end
        end

        function runRejectionFromPlaneBenchmark(obj)
            %RUNREJECTIONFROMPLANEBENCHMARK The rejection of a point from an OPNS plane lies in the IPNS plane.
            sp = obj.Space;
            rnd = obj.Random;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Rejection from plane (along the plane''s dual vector)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runRejectionFromPlaneBenchmark: returns its error.
                normal = obj.randomUnitVector();
                distance = rnd.nextDouble() * 3.0;
                ipnsPlane = sp.ipnsHyperPlane(normal, distance);
                opnsPlane = ipnsPlane.gaUndual();
                rejected = opnsPlane.rejectVector(sp.point(obj.randomPoint()).toVector());
                err = obj.flag(ipnsPlane.containsVector(rejected));
            end
        end

        function runPointPlaneDistanceBenchmark(obj)
            %RUNPOINTPLANEDISTANCEBENCHMARK X . pi is the signed distance of the point to the plane.
            sp = obj.Space;
            rnd = obj.Random;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults(['Point-to-plane signed distance (X' char(183) char(960) ')'], stats);

            function err = trialBody()
                %TRIALBODY One trial of runPointPlaneDistanceBenchmark: returns its error.
                normal = obj.randomUnitVector();
                distance = rnd.nextDouble() * 3.0 + 1.0;
                x = obj.randomPoint();
                plane = sp.ipnsHyperPlane(normal, distance).toVector();
                signedDistance = sp.MinkowskiSpaceBase.innerProduct(sp.point(x).toVector(), plane);
                err = abs(signedDistance - (nuga.validations.CgaCommon.dot(normal, x) - distance));
            end
        end

        function runContractionConsistencyBenchmark(obj)
            %RUNCONTRACTIONCONSISTENCYBENCHMARK a _| b is the inner product and c _| (a ^ b) = (c.a) b - (c.b) a.
            if obj.EuclideanDimensions < 2
                return;
            end
            sp = obj.Space;
            l2 = @nuga.validations.CgaCommon.l2;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults(['Contraction consistency (a' char(8971) 'b, c' char(8971) '(a' char(8743) 'b))'], stats);

            function err = trialBody()
                %TRIALBODY One trial of runContractionConsistencyBenchmark: returns its error.
                metric = sp.MinkowskiSpaceBase;
                p1 = sp.point(obj.randomPoint());
                p2 = sp.point(obj.randomPoint());
                p3 = sp.point(obj.randomPoint());
                a = p1.toVector();
                b = p2.toVector();
                c = p3.toVector();
                leftContraction = p1.leftContraction(p2);
                innerProduct = metric.innerProduct(a, b);
                err = obj.flag(leftContraction.SubspaceDimensions == 0);
                err = err + abs(leftContraction.Weight - innerProduct) / max(1.0, abs(innerProduct));
                contracted = p3.leftContraction(p1.gaOp(p2));
                expected = metric.innerProduct(c, a) * b - metric.innerProduct(c, b) * a;
                err = err + obj.flag(contracted.SubspaceDimensions == 1);
                err = err + l2(contracted.toVector() - expected) / max(1.0, l2(expected));
            end
        end

        function runCircleConstructionBenchmark(obj)
            %RUNCIRCLECONSTRUCTIONBENCHMARK sphere ^ plane through its centre is a round with the sphere's radius and centre.
            if obj.EuclideanDimensions < 3
                return;
            end
            sp = obj.Space;
            n = obj.EuclideanDimensions;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults(['Circle construction (sphere ' char(8743) ' plane, Round)'], stats);

            function err = trialBody()
                %TRIALBODY One trial of runCircleConstructionBenchmark: returns its error.
                center = obj.randomPoint();
                rSq = obj.randomSquaredRadius();
                normal = obj.randomUnitVector();
                sphere = sp.ipnsHyperSphere(center, rSq);
                plane = sp.hyperPlaneReflection(normal, nuga.validations.CgaCommon.dot(center, normal));
                planeBlade = sp.MinkowskiSpaceBase.vector(double(plane.ReflectionVectorsMatrix(:, 1)));
                circle = sphere.gaOp(planeBlade);
                err = obj.flag(circle.SubspaceDimensions == 2);
                components = sp.decodeIpnsRound(circle);
                err = err + obj.flag(components.Kind == nuga.geometry.CGaBladeKind.ROUND);
                err = err + abs(components.SquaredRadius - rSq);
                for i = 1:n
                    err = err + abs(components.Center(i) - center(i));
                end
            end
        end

        function runPointPairConstructionBenchmark(obj)
            %RUNPOINTPAIRCONSTRUCTIONBENCHMARK p1 ^ p2 decodes as an OPNS round with the two points as endpoints.
            sp = obj.Space;
            l2 = @nuga.validations.CgaCommon.l2;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Point pair construction (OPNS Round, endpoints)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runPointPairConstructionBenchmark: returns its error.
                p1 = obj.randomPoint();
                p2 = obj.randomPoint();
                while l2(p1 - p2) < 1e-3
                    p2 = obj.randomPoint();
                end
                cp1 = sp.point(p1);
                cp2 = sp.point(p2);
                opnsPointPair = cp1.gaOp(cp2);
                err = obj.flag(opnsPointPair.SubspaceDimensions == 2);
                components = sp.decodeOpnsRound(opnsPointPair);
                err = err + obj.flag(components.Kind == nuga.geometry.CGaBladeKind.ROUND);
                expectedDistSq = nuga.validations.CgaCommon.dot(p1 - p2, p1 - p2);
                err = err + abs(components.SquaredRadius - expectedDistSq / 4.0);
                [end0, end1] = components.getPointPairEndpoints();
                dist1 = l2(end0 - p1) + l2(end1 - p2);
                dist2 = l2(end0 - p2) + l2(end1 - p1);
                err = err + nuga.validations.WittCGaAccuracyEvaluator.pyMin(dist1, dist2);
            end
        end

        function runLineConstructionBenchmark(obj)
            %RUNLINECONSTRUCTIONBENCHMARK point ^ direction ^ e_inf is a grade-3 OPNS flat.
            sp = obj.Space;
            n = obj.EuclideanDimensions;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Line construction (grade 3, Flat)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runLineConstructionBenchmark: returns its error.
                point = obj.randomPoint();
                direction = obj.randomUnitVector();
                cgaPoint = sp.point(point);
                euclideanDir = nuga.EuclideanQuadraticSpace.euclidean(n).vector(direction);
                cgaDir = sp.euclideanSubspace(euclideanDir);
                lineBlade = cgaPoint.gaOp(cgaDir).gaOp(sp.ei());
                err = obj.flag(lineBlade.SubspaceDimensions == 3);
                components = sp.decodeOpnsFlat(lineBlade);
                err = err + obj.flag(components.Kind == nuga.geometry.CGaBladeKind.FLAT);
            end
        end

        function runPgaTranslationBenchmark(obj)
            %RUNPGATRANSLATIONBENCHMARK The PGA translator is even and maps x to x + a.
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults(['PGA translation (even, x ' char(8614) ' x + a)'], stats);

            function err = trialBody()
                %TRIALBODY One trial of runPgaTranslationBenchmark: returns its error.
                a = obj.randomVector(2.0);
                translator = sp.pgaTranslation(a);
                x = obj.randomPoint();
                err = obj.flag(mod(translator.Count, 2) == 0) + obj.relativeError(obj.mapPoint(translator, x), x + a);
            end
        end

        function runPgaRotationBenchmark(obj)
            %RUNPGAROTATIONBENCHMARK PGA 2D rotation around a point fixes it and turns counter-clockwise.
            if obj.EuclideanDimensions ~= 2
                return;
            end
            sp = obj.Space;
            rnd = obj.Random;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('PGA 2D rotation around point (point fixed, counter-clockwise)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runPgaRotationBenchmark: returns its error.
                radians = rnd.nextDouble() * pi * 2;
                px = rnd.nextDouble() * 5.0;
                py = rnd.nextDouble() * 5.0;
                rotor = sp.pgaEuclideanRotationAroundPoint2d(nuga.validations.CgaCommon.vecOf(px, py), ...
                    nuga.validations.CgaCommon.rad(radians));
                err = obj.flag(mod(rotor.Count, 2) == 0);
                p = [px; py];
                err = err + obj.relativeError(obj.mapPoint(rotor, p), p);
                [s, c] = nuga.validations.CgaCommon.sincos(radians);
                err = err + obj.relativeError(obj.mapPoint(rotor, p + obj.unitBasisVector(1)), p + [c; s]);
            end
        end

        function runPgaPlaneReflectionBenchmark(obj)
            %RUNPGAPLANEREFLECTIONBENCHMARK The PGA plane reflection is odd and reflects points in n . x = delta.
            sp = obj.Space;
            rnd = obj.Random;
            dot = @nuga.validations.CgaCommon.dot;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults(['PGA plane reflection (odd, x ' char(8614) ' x ' char(8722) ' 2(n' char(183) 'x ' ...
                char(8722) ' ' char(948) ')n/|n|' char(178) ')'], stats);

            function err = trialBody()
                %TRIALBODY One trial of runPgaPlaneReflectionBenchmark: returns its error.
                normal = obj.randomNonZeroVector(2.0);
                distance = rnd.nextDouble() * 3.0;
                reflector = sp.pgaHyperPlaneReflection(normal, distance);
                x = obj.randomPoint();
                nSq = dot(normal, normal);
                expected = x - 2.0 * (dot(normal, x) - distance) / nSq * normal;
                err = obj.flag(mod(reflector.Count, 2) == 1) + obj.relativeError(obj.mapPoint(reflector, x), expected);
            end
        end

        function runPgaPointReflectionBenchmark(obj)
            %RUNPGAPOINTREFLECTIONBENCHMARK The PGA point reflection fixes its centre and maps x to 2p - x.
            sp = obj.Space;
            rnd = obj.Random;
            n = obj.EuclideanDimensions;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults(['PGA point reflection (fixes center, x ' char(8614) ' 2p ' char(8722) ' x)'], stats);

            function err = trialBody()
                %TRIALBODY One trial of runPgaPointReflectionBenchmark: returns its error.
                point = obj.randomPoint();
                reflector = sp.pgaPointReflection(point);
                mappedCenter = reflector.mapVector(sp.point(point).toVector());
                err = abs(sp.MinkowskiSpaceBase.innerProduct(mappedCenter, mappedCenter)) ...
                    / nuga.validations.CgaCommon.dot(mappedCenter, mappedCenter);
                err = err + obj.relativeError(obj.toEuclidean(mappedCenter), point);
                x = point + rnd.getMathNetRealVector(n, 1.0);
                err = err + obj.relativeError(obj.mapPoint(reflector, x), 2.0 * point - x);
            end
        end

        function runPgaLineReflectionBenchmark(obj)
            %RUNPGALINEREFLECTIONBENCHMARK The PGA 3D line reflection fixes the points of its line.
            if obj.EuclideanDimensions ~= 3
                return;
            end
            sp = obj.Space;
            rnd = obj.Random;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('PGA line reflection 3D (line points fixed)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runPgaLineReflectionBenchmark: returns its error.
                pointOnLine = nuga.validations.CgaCommon.vecOf(rnd.nextDouble() * 5.0, rnd.nextDouble() * 5.0, ...
                    rnd.nextDouble() * 5.0);
                lineDir = nuga.validations.CgaCommon.vecOf(0, 0, 1);
                lineReflector = sp.pgaLineReflection3d(pointOnLine, lineDir);
                testPoint = pointOnLine + 2.0 * lineDir;
                cgaPoint = sp.point(obj.coordinates(testPoint));
                mapped = double(cgaPoint.toVector());
                mapped(:) = lineReflector.mapVector(cgaPoint.toVector());
                mappedEuclidean = nuga.validations.CgaCommon.subVector(mapped, obj.EuclideanOffset + 1, 3) / mapped(obj.EoIndex);
                err = abs(mappedEuclidean(1) - testPoint(1)) + abs(mappedEuclidean(2) - testPoint(2)) ...
                    + abs(mappedEuclidean(3) - testPoint(3));
            end
        end

        function runPgaGlideReflectionBenchmark(obj)
            %RUNPGAGLIDEREFLECTIONBENCHMARK A glide reflection reflects in the plane and translates parallel to it.
            sp = obj.Space;
            rnd = obj.Random;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('PGA glide reflection (reflect + parallel translation)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runPgaGlideReflectionBenchmark: returns its error.
                normal = obj.randomUnitVector();
                distance = rnd.nextDouble() * 3.0;
                translation = 2.0 * obj.randomUnitOrthogonalTo(normal) * rnd.nextDouble();
                glide = sp.pgaGlideReflection(normal, distance, translation);
                x = obj.randomPoint();
                expected = x - 2.0 * (nuga.validations.CgaCommon.dot(normal, x) - distance) * normal + translation;
                err = obj.relativeError(obj.mapPoint(glide, x), expected);
            end
        end

        function runPgaMotorToAlignPlanesBenchmark(obj)
            %RUNPGAMOTORTOALIGNPLANESBENCHMARK The aligning motor maps plane A onto plane B with its orientation.
            sp = obj.Space;
            rnd = obj.Random;
            n = obj.EuclideanDimensions;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults(['PGA motor aligning planes (A ' char(8614) ' B, oriented)'], stats);

            function err = trialBody()
                %TRIALBODY One trial of runPgaMotorToAlignPlanesBenchmark: returns its error.
                normalA = obj.randomUnitVector();
                distA = rnd.nextDouble() * 3.0;
                if mod(trial, 10) == 0
                    normalB = -normalA;
                else
                    normalB = obj.randomUnitVector();
                end
                distB = rnd.nextDouble() * 3.0;
                motor = sp.pgaMotorToAlignPlanes(normalA, distA, normalB, distB);
                err = obj.flag(mod(motor.Count, 2) == 0);
                image = motor.mapVector(sp.ipnsHyperPlane(normalA, distA).toVector());
                image = image / nuga.validations.CgaCommon.l2(nuga.validations.CgaCommon.subVector(image, ...
                    obj.EuclideanOffset + 1, n));
                err = err + obj.relativeError(image, sp.ipnsHyperPlane(normalB, distB).toVector());
            end
        end

        function runPgaScrewMotionBenchmark(obj)
            %RUNPGASCREWMOTIONBENCHMARK The PGA screw motion translates the points of its axis along the axis.
            if obj.EuclideanDimensions ~= 3
                return;
            end
            sp = obj.Space;
            rnd = obj.Random;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('PGA screw motion 3D (even; axis points translated)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runPgaScrewMotionBenchmark: returns its error.
                axisPoint = nuga.validations.CgaCommon.vecOf(rnd.nextDouble() * 5.0, rnd.nextDouble() * 5.0, ...
                    rnd.nextDouble() * 5.0);
                axisDir = nuga.validations.CgaCommon.vecOf(0, 0, 1);
                angle = nuga.validations.CgaCommon.rad(rnd.nextDouble() * pi);
                distance = rnd.nextDouble() * 2.0;
                screw = sp.pgaScrewMotion3d(axisPoint, axisDir, angle, distance);
                err = obj.flag(mod(screw.Count, 2) == 0);
                testPoint = axisPoint + 1.0 * axisDir;
                cgaPoint = sp.point(obj.coordinates(testPoint));
                mapped = double(cgaPoint.toVector());
                mapped(:) = screw.mapVector(cgaPoint.toVector());
                mappedEuclidean = nuga.validations.CgaCommon.subVector(mapped, obj.EuclideanOffset + 1, 3) / mapped(obj.EoIndex);
                expectedZ = testPoint(3) + distance;
                err = err + abs(mappedEuclidean(1) - testPoint(1));
                err = err + abs(mappedEuclidean(2) - testPoint(2));
                err = err + abs(mappedEuclidean(3) - expectedZ);
            end
        end

        function runPgaRotationAroundAxis3dBenchmark(obj)
            %RUNPGAROTATIONAROUNDAXIS3DBENCHMARK The PGA 3D rotation around an axis is even and fixes the axis.
            if obj.EuclideanDimensions ~= 3
                return;
            end
            sp = obj.Space;
            rnd = obj.Random;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('PGA rotation around axis 3D (even; axis points fixed)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runPgaRotationAroundAxis3dBenchmark: returns its error.
                axisPoint = nuga.validations.CgaCommon.vecOf(rnd.nextDouble() * 5.0, rnd.nextDouble() * 5.0, ...
                    rnd.nextDouble() * 5.0);
                axisDir = nuga.validations.CgaCommon.vecOf(0, 0, 1);
                angle = nuga.validations.CgaCommon.rad(rnd.nextDouble() * pi);
                rotor = sp.pgaEuclideanRotationAroundAxis3d(axisPoint, axisDir, angle);
                err = obj.flag(mod(rotor.Count, 2) == 0);
                testPoint = axisPoint + 2.0 * axisDir;
                cgaPoint = sp.point(obj.coordinates(testPoint));
                mapped = double(cgaPoint.toVector());
                mapped(:) = rotor.mapVector(cgaPoint.toVector());
                mappedEuclidean = nuga.validations.CgaCommon.subVector(mapped, obj.EuclideanOffset + 1, 3) / mapped(obj.EoIndex);
                err = err + abs(mappedEuclidean(1) - testPoint(1));
                err = err + abs(mappedEuclidean(2) - testPoint(2));
                err = err + abs(mappedEuclidean(3) - testPoint(3));
            end
        end

        function runPgaMotorFromDualQuaternionBenchmark(obj)
            %RUNPGAMOTORFROMDUALQUATERNIONBENCHMARK The PGA motor of the dual quaternion (identity, (1, 2, 3)) maps the origin to (1, 2, 3).
            if obj.EuclideanDimensions ~= 3
                return;
            end
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(1);
            stats.add(obj.guard(@trialBody));
            obj.printResults(['PGA motor from dual quaternion (origin ' char(8614) ' (1, 2, 3))'], stats);

            function err = trialBody()
                %TRIALBODY One trial of runPgaMotorFromDualQuaternionBenchmark: returns its error.
                rotation = nuga.validations.CgaCommon.normalized(nuga.validations.CgaCommon.quat(1, 0, 0, 0));
                translation = nuga.validations.CgaCommon.vecOf(1, 2, 3);
                dualQuaternion = nuga.geometry.DualQuaternion.fromTranslationRotation(translation, rotation);
                motor = sp.pgaMotorFromDualQuaternion3d(dualQuaternion);
                point = [0.0; 0.0; 0.0];
                cgaPoint = sp.point(point);
                mapped = double(cgaPoint.toVector());
                mapped(:) = motor.mapVector(cgaPoint.toVector());
                eoScalar = mapped(obj.EoIndex);
                mappedEuclidean = nuga.validations.CgaCommon.subVector(mapped, obj.EuclideanOffset + 1, 3) / eoScalar;
                err = abs(mappedEuclidean(1) - 1.0) + abs(mappedEuclidean(2) - 2.0) + abs(mappedEuclidean(3) - 3.0);
            end
        end

        function runDecoderKindConsistencyBenchmark(obj)
            %RUNDECODERKINDCONSISTENCYBENCHMARK Kind predicates agree with getBladeKind; IPNS and OPNS kinds agree.
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Decoder kind consistency (predicates, IPNS vs OPNS)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runDecoderKindConsistencyBenchmark: returns its error.
                ipnsSphere = sp.ipnsHyperSphere(obj.randomPoint(), obj.randomSquaredRadius());
                kind = sp.getBladeKind(ipnsSphere);
                err = 0.0;
                if kind == nuga.geometry.CGaBladeKind.ROUND
                    err = err + obj.flag(sp.isRound(ipnsSphere));
                    err = err + obj.flag(~sp.isFlat(ipnsSphere));
                    err = err + obj.flag(~sp.isDirection(ipnsSphere));
                    err = err + obj.flag(~sp.isTangent(ipnsSphere));
                end
                opnsSphere = ipnsSphere.gaUndual();
                err = err + obj.flag(sp.getIpnsBladeKind(ipnsSphere) == sp.getOpnsBladeKind(opnsSphere));
            end
        end

        function runDecodeEncodeSymmetryBenchmark(obj)
            %RUNDECODEENCODESYMMETRYBENCHMARK Decoding and re-encoding a sphere gives a proportional blade.
            sp = obj.Space;
            n = obj.EuclideanDimensions;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Decode / encode symmetry (kind, radius, center, proportionality)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runDecodeEncodeSymmetryBenchmark: returns its error.
                ipnsSphere = sp.ipnsHyperSphere(obj.randomPoint(), obj.randomSquaredRadius());
                components = sp.decodeIpnsHyperSphere(ipnsSphere);
                reconstructed = components.getIpnsRoundBlade();
                reComponents = sp.decodeIpnsRound(reconstructed);
                err = obj.flag(reComponents.Kind == components.Kind);
                err = err + abs(reComponents.SquaredRadius - components.SquaredRadius);
                for i = 1:n
                    err = err + abs(reComponents.Center(i) - components.Center(i));
                end
                reconstructedVector = reconstructed.toVector();
                originalVector = ipnsSphere.toVector();
                scaleRatio = 0.0;
                for i = 1:numel(originalVector)
                    if abs(originalVector(i)) > sp.Tolerances.Zero
                        scaleRatio = reconstructedVector(i) / originalVector(i);
                        break;
                    end
                end
                for i = 1:numel(originalVector)
                    if abs(originalVector(i)) > sp.Tolerances.Zero
                        ratio = reconstructedVector(i) / originalVector(i);
                        err = err + abs(ratio - scaleRatio);
                    end
                end
            end
        end

        function runHyperSphereVsRoundDecoderBenchmark(obj)
            %RUNHYPERSPHEREVSROUNDDECODERBENCHMARK The hypersphere and round decoders agree, attitude included.
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Hypersphere decoder vs round decoder (agree, attitude included)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runHyperSphereVsRoundDecoderBenchmark: returns its error.
                sphere = sp.ipnsHyperSphere(obj.randomPoint(), obj.randomSquaredRadius());
                hyperSphereComponents = sp.decodeIpnsHyperSphere(sphere);
                roundComponents = sp.decodeIpnsRound(sphere);
                err = obj.flag(hyperSphereComponents.Kind == roundComponents.Kind);
                err = err + abs(hyperSphereComponents.SquaredRadius - roundComponents.SquaredRadius);
                err = err + obj.relativeError(hyperSphereComponents.Center, roundComponents.Center);
                err = err + obj.flag(hyperSphereComponents.getVgaAttitude().isSameSubspace(roundComponents.getVgaAttitude()));
            end
        end

        function runEncodeDecodeRoundTripBenchmark(obj)
            %RUNENCODEDECODEROUNDTRIPBENCHMARK Every kind, OPNS and IPNS, decodes to its kind, oriented attitude, centre and radius.
            sp = obj.Space;
            rnd = obj.Random;
            n = obj.EuclideanDimensions;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Encode / decode round trip (all kinds, OPNS & IPNS, oriented attitude)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runEncodeDecodeRoundTripBenchmark: returns its error.
                center = obj.randomPoint();
                rSq = obj.randomSquaredRadius();
                flatAttitude = obj.randomAttitude(1 + rnd.next(n - 1));
                roundAttitude = obj.randomAttitude(1 + rnd.next(n));
                foot = center - flatAttitude.projectVector(center);
                direction = nuga.geometry.CGaBladeKind.DIRECTION;
                flat = nuga.geometry.CGaBladeKind.FLAT;
                tangent = nuga.geometry.CGaBladeKind.TANGENT;
                roundKind = nuga.geometry.CGaBladeKind.ROUND;
                err = 0.0;
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsDirection(flatAttitude)), direction, flatAttitude, [], 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsDirection(flatAttitude)), direction, flatAttitude, [], 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsFlat(center, flatAttitude)), flat, flatAttitude, foot, 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsFlat(center, flatAttitude)), flat, flatAttitude, foot, 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsTangent(center, roundAttitude)), tangent, roundAttitude, center, 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsTangent(center, roundAttitude)), tangent, roundAttitude, center, 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsRound(center, roundAttitude, rSq)), roundKind, roundAttitude, center, rSq);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsRound(center, roundAttitude, rSq)), roundKind, roundAttitude, center, rSq);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsRound(center, roundAttitude, -rSq)), roundKind, roundAttitude, center, -rSq);
            end
        end

        function runRepresentationClassificationBenchmark(obj)
            %RUNREPRESENTATIONCLASSIFICATIONBENCHMARK The OPNS- and IPNS-specific predicates classify each encoding.
            sp = obj.Space;
            rnd = obj.Random;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Representation-specific classification (OPNS vs IPNS predicates)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runRepresentationClassificationBenchmark: returns its error.
                kFlat = nuga.validations.WittCGaAccuracyEvaluator.KIND_FLAT;
                kTangent = nuga.validations.WittCGaAccuracyEvaluator.KIND_TANGENT;
                kRound = nuga.validations.WittCGaAccuracyEvaluator.KIND_ROUND;
                center = obj.randomPoint();
                rSq = obj.randomSquaredRadius();
                flatAttitude = obj.randomAttitude(obj.randomFlatGrade());
                roundAttitude = obj.randomAttitude(obj.randomRoundGrade());
                err = 0.0;
                opnsFlat = sp.opnsFlat(center, flatAttitude);
                err = err + obj.flag(sp.isOpnsFlat(opnsFlat)) + obj.flag(~sp.isIpnsFlat(opnsFlat));
                err = err + obj.flag(sp.getOpnsBladeKind(opnsFlat) == kFlat);
                ipnsFlat = sp.ipnsFlat(center, flatAttitude);
                err = err + obj.flag(sp.isIpnsFlat(ipnsFlat)) + obj.flag(~sp.isOpnsFlat(ipnsFlat));
                err = err + obj.flag(sp.getIpnsBladeKind(ipnsFlat) == kFlat);
                err = err + obj.flag(sp.isOpnsDirection(sp.opnsDirection(flatAttitude)));
                err = err + obj.flag(sp.isIpnsDirection(sp.ipnsDirection(flatAttitude)));
                opnsTangent = sp.opnsTangent(center, roundAttitude);
                err = err + obj.flag(sp.isOpnsTangent(opnsTangent)) + obj.flag(~sp.isRound(opnsTangent));
                err = err + obj.flag(sp.getOpnsBladeKind(opnsTangent) == kTangent);
                ipnsTangent = sp.ipnsTangent(center, roundAttitude);
                err = err + obj.flag(sp.isIpnsTangent(ipnsTangent));
                err = err + obj.flag(sp.getIpnsBladeKind(ipnsTangent) == kTangent);
                opnsRound = sp.opnsRound(center, roundAttitude, rSq);
                err = err + obj.flag(sp.isOpnsRound(opnsRound)) + obj.flag(~sp.isTangent(opnsRound));
                err = err + obj.flag(sp.getOpnsBladeKind(opnsRound) == kRound);
                ipnsRound = sp.ipnsRound(center, roundAttitude, -rSq);
                err = err + obj.flag(sp.isIpnsRound(ipnsRound));
                err = err + obj.flag(sp.getIpnsBladeKind(ipnsRound) == kRound);
                ipnsPlane = sp.ipnsHyperPlane(obj.randomUnitVector(), rnd.nextDouble() * 3.0);
                opnsPlane = ipnsPlane.gaUndual();
                err = err + obj.flag(sp.isIpnsHyperPlane(ipnsPlane)) + obj.flag(sp.isHyperPlane(ipnsPlane)) ...
                    + obj.flag(~sp.isOpnsHyperPlane(ipnsPlane));
                err = err + obj.flag(sp.isOpnsHyperPlane(opnsPlane)) + obj.flag(sp.isHyperPlane(opnsPlane)) ...
                    + obj.flag(~sp.isIpnsHyperPlane(opnsPlane));
                err = err + obj.flag(~sp.isHyperPlane(sp.ei()));
                ipnsSphere = sp.ipnsHyperSphere(center, rSq);
                err = err + obj.flag(sp.isIpnsHyperSphere(ipnsSphere)) + obj.flag(sp.isPointOrHyperSphere(ipnsSphere));
                err = err + obj.flag(sp.isOpnsHyperSphere(ipnsSphere.gaUndual()));
                ipnsPoint = sp.ipnsHyperSphere(center, 0.0);
                err = err + obj.flag(sp.isIpnsPointOrHyperSphere(ipnsPoint)) + obj.flag(~sp.isIpnsHyperSphere(ipnsPoint));
            end
        end

        function runDualityConsistencyBenchmark(obj)
            %RUNDUALITYCONSISTENCYBENCHMARK Decoding X as OPNS and X* as IPNS gives the same components.
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('OPNS / IPNS duality (Decode(X) = Decode(X*))', stats);

            function err = trialBody()
                %TRIALBODY One trial of runDualityConsistencyBenchmark: returns its error.
                center = obj.randomPoint();
                rSq = obj.randomSquaredRadius();
                flatAttitude = obj.randomAttitude(obj.randomFlatGrade());
                roundAttitude = obj.randomAttitude(obj.randomRoundGrade());
                blades = {sp.opnsDirection(flatAttitude), sp.opnsFlat(center, flatAttitude), ...
                    sp.opnsTangent(center, roundAttitude), sp.opnsRound(center, roundAttitude, rSq), ...
                    sp.opnsRound(center, roundAttitude, -rSq)};
                err = 0.0;
                for b = 1:numel(blades)
                    blade = blades{b};
                    opns = sp.decodeOpnsBlade(blade);
                    ipns = sp.decodeIpnsBlade(blade.gaDual());
                    err = err + obj.flag(opns.Kind == ipns.Kind);
                    err = err + obj.attitudeError(ipns.getVgaAttitude(), opns.getVgaAttitude());
                    err = err + obj.scalarError(ipns.SquaredRadius, opns.SquaredRadius);
                    if opns.Kind ~= nuga.validations.WittCGaAccuracyEvaluator.KIND_DIRECTION
                        err = err + obj.relativeError(ipns.Center, opns.Center);
                    end
                end
            end
        end

        function runScaleInvarianceBenchmark(obj)
            %RUNSCALEINVARIANCEBENCHMARK Decode(s X) has the same geometry and the attitude times s.
            sp = obj.Space;
            rnd = obj.Random;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults(['Weight covariance (Decode(sX): same geometry, attitude ' char(215) ' s)'], stats);

            function err = trialBody()
                %TRIALBODY One trial of runScaleInvarianceBenchmark: returns its error.
                kDirection = nuga.validations.WittCGaAccuracyEvaluator.KIND_DIRECTION;
                kFlat = nuga.validations.WittCGaAccuracyEvaluator.KIND_FLAT;
                kTangent = nuga.validations.WittCGaAccuracyEvaluator.KIND_TANGENT;
                kRound = nuga.validations.WittCGaAccuracyEvaluator.KIND_ROUND;
                center = obj.randomPoint();
                rSq = obj.randomSquaredRadius();
                flatAttitude = obj.randomAttitude(obj.randomFlatGrade());
                roundAttitude = obj.randomAttitude(obj.randomRoundGrade());
                magnitude = 10.0 ^ (6.0 * rnd.nextDouble() - 3.0);
                if rnd.nextDouble() < 0.5
                    sgn = -1.0;
                else
                    sgn = 1.0;
                end
                s = magnitude * sgn;
                flatFoot = center - flatAttitude.projectVector(center);
                err = 0.0;
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsDirection(flatAttitude).times(s)), kDirection, flatAttitude.times(s), [], 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsDirection(flatAttitude).times(s)), kDirection, flatAttitude.times(s), [], 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsFlat(center, flatAttitude).times(s)), kFlat, flatAttitude.times(s), flatFoot, 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsFlat(center, flatAttitude).times(s)), kFlat, flatAttitude.times(s), flatFoot, 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsTangent(center, roundAttitude).times(s)), kTangent, roundAttitude.times(s), center, 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsTangent(center, roundAttitude).times(s)), kTangent, roundAttitude.times(s), center, 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsRound(center, roundAttitude, rSq).times(s)), kRound, roundAttitude.times(s), center, rSq);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsRound(center, roundAttitude, rSq).times(s)), kRound, roundAttitude.times(s), center, rSq);
            end
        end

        function runWeightAndNormalizationBenchmark(obj)
            %RUNWEIGHTANDNORMALIZATIONBENCHMARK Blade weights are |E|, then 1 after Normalize*, with the geometry kept.
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Blade weights and Normalize* (weight |E|, then 1; geometry kept)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runWeightAndNormalizationBenchmark: returns its error.
                kDirection = nuga.validations.WittCGaAccuracyEvaluator.KIND_DIRECTION;
                center = obj.randomPoint();
                rSq = obj.randomSquaredRadius();
                flatAttitude = obj.randomAttitude(obj.randomFlatGrade());
                roundAttitude = obj.randomAttitude(obj.randomRoundGrade());
                opnsBlades = {sp.opnsDirection(flatAttitude), flatAttitude.magnitude(); ...
                    sp.opnsFlat(center, flatAttitude), flatAttitude.magnitude(); ...
                    sp.opnsTangent(center, roundAttitude), roundAttitude.magnitude(); ...
                    sp.opnsRound(center, roundAttitude, rSq), roundAttitude.magnitude()};
                ipnsBlades = {sp.ipnsDirection(flatAttitude), flatAttitude.magnitude(); ...
                    sp.ipnsFlat(center, flatAttitude), flatAttitude.magnitude(); ...
                    sp.ipnsTangent(center, roundAttitude), roundAttitude.magnitude(); ...
                    sp.ipnsRound(center, roundAttitude, rSq), roundAttitude.magnitude()};
                err = 0.0;
                for b = 1:size(opnsBlades, 1)
                    blade = opnsBlades{b, 1};
                    weight = opnsBlades{b, 2};
                    err = err + obj.scalarError(sp.decodeOpnsBladeWeight(blade), weight);
                    err = err + obj.scalarError(sp.decodeBladeWeight(blade), weight);
                    normalizedBlade = sp.normalizeOpnsBlade(blade);
                    err = err + obj.scalarError(sp.decodeOpnsBladeWeight(normalizedBlade), 1.0);
                    err = err + obj.scalarError(sp.decodeBladeWeight(sp.normalizeBlade(blade)), 1.0);
                    before = sp.decodeOpnsBlade(blade);
                    after = sp.decodeOpnsBlade(normalizedBlade);
                    err = err + obj.scalarError(after.SquaredRadius, before.SquaredRadius);
                    if before.Kind ~= kDirection
                        err = err + obj.relativeError(after.Center, before.Center);
                    end
                end
                for b = 1:size(ipnsBlades, 1)
                    blade = ipnsBlades{b, 1};
                    weight = ipnsBlades{b, 2};
                    err = err + obj.scalarError(sp.decodeIpnsBladeWeight(blade), weight);
                    normalizedBlade = sp.normalizeIpnsBlade(blade);
                    err = err + obj.scalarError(sp.decodeIpnsBladeWeight(normalizedBlade), 1.0);
                    before = sp.decodeIpnsBlade(blade);
                    after = sp.decodeIpnsBlade(normalizedBlade);
                    err = err + obj.scalarError(after.SquaredRadius, before.SquaredRadius);
                    if before.Kind ~= kDirection
                        err = err + obj.relativeError(after.Center, before.Center);
                    end
                end
            end
        end

        function runBladeConversionBenchmark(obj)
            %RUNBLADECONVERSIONBENCHMARK Conversions between direction, flat, tangent and round, OPNS and IPNS.
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Blade conversions (direction / flat / tangent / round, OPNS & IPNS)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runBladeConversionBenchmark: returns its error.
                kD = nuga.validations.WittCGaAccuracyEvaluator.KIND_DIRECTION;
                kF = nuga.validations.WittCGaAccuracyEvaluator.KIND_FLAT;
                kT = nuga.validations.WittCGaAccuracyEvaluator.KIND_TANGENT;
                kR = nuga.validations.WittCGaAccuracyEvaluator.KIND_ROUND;
                c = obj.randomPoint();
                rSq = obj.randomSquaredRadius();
                e = obj.randomAttitude(obj.randomFlatGrade());
                foot = c - e.projectVector(c);
                err = 0.0;
                oDir = sp.opnsDirection(e);
                oFlat = sp.opnsFlat(c, e);
                oTan = sp.opnsTangent(c, e);
                oRound = sp.opnsRound(c, e, rSq);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsDirectionToFlat(oDir, c)), kF, e, foot, 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsDirectionToTangent(oDir, c)), kT, e, c, 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsDirectionToRound(oDir, c, rSq)), kR, e, c, rSq);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsFlatToDirection(oFlat)), kD, e, [], 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsFlatToTangent(oFlat)), kT, e, foot, 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsFlatToRound(oFlat, rSq)), kR, e, foot, rSq);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsTangentToDirection(oTan)), kD, e, [], 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsTangentToFlat(oTan)), kF, e, foot, 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsTangentToRound(oTan, rSq)), kR, e, c, rSq);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsRoundToDirection(oRound)), kD, e, [], 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsRoundToFlat(oRound)), kF, e, foot, 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsRoundToTangent(oRound)), kT, e, c, 0.0);
                iDir = sp.ipnsDirection(e);
                iFlat = sp.ipnsFlat(c, e);
                iTan = sp.ipnsTangent(c, e);
                iRound = sp.ipnsRound(c, e, rSq);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsDirectionToFlat(iDir, c)), kF, e, foot, 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsDirectionToTangent(iDir, c)), kT, e, c, 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsDirectionToRound(iDir, c, rSq)), kR, e, c, rSq);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsFlatToDirection(iFlat)), kD, e, [], 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsFlatToTangent(iFlat)), kT, e, foot, 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsFlatToRound(iFlat, rSq)), kR, e, foot, rSq);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsTangentToDirection(iTan)), kD, e, [], 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsTangentToFlat(iTan)), kF, e, foot, 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsTangentToRound(iTan, rSq)), kR, e, c, rSq);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsRoundToDirection(iRound)), kD, e, [], 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsRoundToFlat(iRound)), kF, e, foot, 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsRoundToTangent(iRound)), kT, e, c, 0.0);
            end
        end

        function runConstructionFromPointsBenchmark(obj)
            %RUNCONSTRUCTIONFROMPOINTSBENCHMARK Rounds and flats through points, and IpnsFlat(delta, normal).
            sp = obj.Space;
            rnd = obj.Random;
            n = obj.EuclideanDimensions;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults(['Construction from points (rounds, flats, IpnsFlat(' char(948) ', normal))'], stats);

            function err = trialBody()
                %TRIALBODY One trial of runConstructionFromPointsBenchmark: returns its error.
                failureScore = nuga.validations.WittCGaAccuracyEvaluator.FAILURE_SCORE;
                kRound = nuga.validations.WittCGaAccuracyEvaluator.KIND_ROUND;
                euclidean = sp.EuclideanSpaceBase;
                err = 0.0;
                kRoundGrade = obj.randomRoundGrade();
                qRound = obj.randomOrthonormalBasis(kRoundGrade);
                c = obj.randomPoint();
                radius = sqrt(obj.randomSquaredRadius());
                roundPoints = cell(1, kRoundGrade + 1);
                for i = 0:kRoundGrade
                    if kRoundGrade == 1
                        if i == 0
                            y = nuga.validations.CgaCommon.vdense(1, 1.0);
                        else
                            y = nuga.validations.CgaCommon.vdense(1, -1.0);
                        end
                    else
                        y = obj.randomUnitVectorK(kRoundGrade);
                    end
                    roundPoints{i + 1} = c + radius * (qRound * y);
                end
                opnsReal = sp.opnsRealRound(euclidean, roundPoints{:});
                if sp.getBladeKind(opnsReal) ~= kRound
                    err = failureScore;
                    return;
                end
                opnsRealComponents = sp.decodeOpnsBlade(opnsReal);
                err = err + obj.relativeError(opnsRealComponents.Center, c);
                err = err + obj.scalarError(opnsRealComponents.SquaredRadius, radius * radius);
                err = err + obj.subspaceError(opnsRealComponents.getVgaAttitude(), qRound);
                for i = 1:numel(roundPoints)
                    err = err + obj.flag(sp.opnsRoundContainsPoint(opnsReal, roundPoints{i}));
                end
                opnsImaginary = sp.opnsImaginaryRound(euclidean, roundPoints{:});
                if sp.getBladeKind(opnsImaginary) ~= kRound
                    err = failureScore;
                    return;
                end
                opnsImaginaryComponents = sp.decodeOpnsBlade(opnsImaginary);
                err = err + obj.relativeError(opnsImaginaryComponents.Center, c);
                err = err + obj.scalarError(opnsImaginaryComponents.SquaredRadius, -radius * radius);
                ipnsReal = sp.ipnsRealRound(euclidean, roundPoints{:});
                if sp.getBladeKind(ipnsReal) ~= kRound
                    err = failureScore;
                    return;
                end
                ipnsRealComponents = sp.decodeIpnsBlade(ipnsReal);
                err = err + obj.relativeError(ipnsRealComponents.Center, c);
                err = err + obj.scalarError(ipnsRealComponents.SquaredRadius, radius * radius);
                err = err + obj.subspaceError(ipnsRealComponents.getVgaAttitude(), qRound);
                for i = 1:numel(roundPoints)
                    err = err + obj.flag(sp.ipnsRoundContainsPoint(ipnsReal, roundPoints{i}));
                end
                ipnsImaginary = sp.ipnsImaginaryRound(euclidean, roundPoints{:});
                if sp.getBladeKind(ipnsImaginary) ~= kRound
                    err = failureScore;
                    return;
                end
                ipnsImaginaryComponents = sp.decodeIpnsBlade(ipnsImaginary);
                err = err + obj.relativeError(ipnsImaginaryComponents.Center, c);
                err = err + obj.scalarError(ipnsImaginaryComponents.SquaredRadius, -radius * radius);
                kFlatGrade = obj.randomFlatGrade();
                qFlat = obj.randomOrthonormalBasis(kFlatGrade);
                flatPoint = obj.randomPoint();
                foot = obj.footPoint(qFlat, flatPoint);
                flatPoints = num2cell(obj.affinelyIndependentPoints(flatPoint, qFlat), 1);
                opnsFlat = sp.opnsFlatFromPoints(euclidean, flatPoints{:});
                if ~sp.isOpnsFlat(opnsFlat)
                    err = failureScore;
                    return;
                end
                opnsFlatComponents = sp.decodeOpnsBlade(opnsFlat);
                err = err + obj.relativeError(opnsFlatComponents.Center, foot);
                err = err + obj.subspaceError(opnsFlatComponents.getVgaAttitude(), qFlat);
                for i = 1:numel(flatPoints)
                    err = err + obj.flag(sp.opnsFlatContainsPoint(opnsFlat, flatPoints{i}));
                end
                ipnsFlat = sp.ipnsFlatFromPoints(euclidean, flatPoints{:});
                if ~sp.isIpnsFlat(ipnsFlat)
                    err = failureScore;
                    return;
                end
                ipnsFlatComponents = sp.decodeIpnsBlade(ipnsFlat);
                err = err + obj.relativeError(ipnsFlatComponents.Center, foot);
                err = err + obj.subspaceError(ipnsFlatComponents.getVgaAttitude(), qFlat);
                for i = 1:numel(flatPoints)
                    err = err + obj.flag(sp.ipnsFlatContainsPoint(ipnsFlat, flatPoints{i}));
                end
                m = 1 + rnd.next(n - 1);
                qNormal = obj.randomOrthonormalBasis(m);
                delta = 6.0 * rnd.nextDouble() - 3.0;
                normal = euclidean.subspace(qNormal, 1.0, true);
                byDistanceBlade = sp.ipnsFlatFromNormal(delta, normal);
                if ~sp.isIpnsFlat(byDistanceBlade)
                    err = failureScore;
                    return;
                end
                byDistance = sp.decodeIpnsBlade(byDistanceBlade);
                err = err + obj.relativeError(byDistance.Center, delta * qNormal(:, 1));
                attitude = byDistance.getVgaAttitude();
                err = err + obj.flag(attitude.SubspaceDimensions == n - m);
                if attitude.SubspaceDimensions > 0
                    err = err + nuga.validations.CgaCommon.fro(qNormal.' * attitude.BasisMatrix);
                end
            end
        end

        function runContainmentAndDistanceBenchmark(obj)
            %RUNCONTAINMENTANDDISTANCEBENCHMARK Containment predicates and point distances of rounds, flats and tangents.
            sp = obj.Space;
            rnd = obj.Random;
            l2 = @nuga.validations.CgaCommon.l2;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Containment and point distances (rounds, flats, tangents)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runContainmentAndDistanceBenchmark: returns its error.
                err = 0.0;
                c = obj.randomPoint();
                x = obj.randomPoint();
                kRound = obj.randomRoundGrade();
                qRound = obj.randomOrthonormalBasis(kRound);
                roundAttitude = sp.EuclideanSpaceBase.subspace(qRound, 1.0, true);
                radius = sqrt(obj.randomSquaredRadius());
                opnsRound = sp.opnsRound(c, roundAttitude, radius * radius);
                ipnsRound = sp.ipnsRound(c, roundAttitude, radius * radius);
                onRound = c + radius * (qRound * obj.randomUnitVectorK(kRound));
                roundDistance = obj.distanceToRound(qRound, c, radius, x);
                err = err + obj.flag(sp.opnsRoundContainsPoint(opnsRound, onRound)) ...
                    + obj.flag(~sp.opnsRoundContainsPoint(opnsRound, x));
                err = err + obj.flag(sp.ipnsRoundContainsPoint(ipnsRound, onRound)) ...
                    + obj.flag(~sp.ipnsRoundContainsPoint(ipnsRound, x));
                err = err + obj.scalarError(sp.opnsRoundDistanceToPoint(opnsRound, x), roundDistance);
                err = err + obj.scalarError(sp.ipnsRoundDistanceToPoint(ipnsRound, x), roundDistance);
                err = err + sp.opnsRoundDistanceToPoint(opnsRound, onRound) + sp.ipnsRoundDistanceToPoint(ipnsRound, onRound);
                kFlat = obj.randomFlatGrade();
                qFlat = obj.randomOrthonormalBasis(kFlat);
                flatAttitude = sp.EuclideanSpaceBase.subspace(qFlat, 1.0, true);
                opnsFlat = sp.opnsFlat(c, flatAttitude);
                ipnsFlat = sp.ipnsFlat(c, flatAttitude);
                onFlat = c + qFlat * rnd.getMathNetRealVector(kFlat, 5.0);
                offset = x - c;
                flatDistance = l2(offset - obj.projectOnto(qFlat, offset));
                err = err + obj.flag(sp.opnsFlatContainsPoint(opnsFlat, onFlat)) ...
                    + obj.flag(~sp.opnsFlatContainsPoint(opnsFlat, x));
                err = err + obj.flag(sp.ipnsFlatContainsPoint(ipnsFlat, onFlat)) ...
                    + obj.flag(~sp.ipnsFlatContainsPoint(ipnsFlat, x));
                err = err + obj.scalarError(sp.opnsFlatDistanceToPoint(opnsFlat, x), flatDistance);
                err = err + obj.scalarError(sp.ipnsFlatDistanceToPoint(ipnsFlat, x), flatDistance);
                tangentAttitude = obj.randomAttitude(obj.randomRoundGrade());
                tangentDistance = l2(x - c);
                err = err + obj.scalarError(sp.opnsTangentDistanceToPoint(sp.opnsTangent(c, tangentAttitude), x), tangentDistance);
                err = err + obj.scalarError(sp.ipnsTangentDistanceToPoint(sp.ipnsTangent(c, tangentAttitude), x), tangentDistance);
            end
        end

        function runRigidMotionCovarianceBenchmark(obj)
            %RUNRIGIDMOTIONCOVARIANCEBENCHMARK Decode(M X) = M(Decode X) for a rigid motion M, orientation included.
            sp = obj.Space;
            rnd = obj.Random;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Rigid-motion covariance (Decode(M X) = M(Decode X), oriented)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runRigidMotionCovarianceBenchmark: returns its error.
                kD = nuga.validations.WittCGaAccuracyEvaluator.KIND_DIRECTION;
                kF = nuga.validations.WittCGaAccuracyEvaluator.KIND_FLAT;
                kT = nuga.validations.WittCGaAccuracyEvaluator.KIND_TANGENT;
                kR = nuga.validations.WittCGaAccuracyEvaluator.KIND_ROUND;
                translation = obj.randomVector(2.0);
                radians = rnd.nextDouble() * pi;
                pivotDistance = 2.0 * rnd.nextDouble() - 1.0;
                [a, b] = obj.randomOrthonormalPair();
                plane = sp.EuclideanSpaceBase.subspace(nuga.validations.CgaCommon.columns(a, b));
                motion = sp.scaledRigidBodyMotion(1.0, translation, plane, pivotDistance, nuga.validations.CgaCommon.rad(radians));
                u = plane.basisVector(1);
                v = plane.basisVector(2);
                signedAngle = nuga.validations.CgaCommon.sign(plane.Weight) * radians;
                pivot = pivotDistance * u;
                move = @(p) pivot + obj.rotateInPlane(p - pivot, u, v, signedAngle) + translation;
                c = obj.randomPoint();
                rSq = obj.randomSquaredRadius();
                flatAttitude = obj.randomAttitude(obj.randomFlatGrade());
                roundAttitude = obj.randomAttitude(obj.randomRoundGrade());
                movedFlatAttitude = obj.rotateAttitude(flatAttitude, u, v, signedAngle);
                movedRoundAttitude = obj.rotateAttitude(roundAttitude, u, v, signedAngle);
                movedCenter = move(c);
                movedFoot = movedCenter - movedFlatAttitude.projectVector(movedCenter);
                err = 0.0;
                err = err + obj.componentsError(sp.decodeOpnsBlade(motion.mapSubspace(sp.opnsDirection(flatAttitude))), kD, movedFlatAttitude, [], 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(motion.mapSubspace(sp.ipnsDirection(flatAttitude))), kD, movedFlatAttitude, [], 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(motion.mapSubspace(sp.opnsFlat(c, flatAttitude))), kF, movedFlatAttitude, movedFoot, 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(motion.mapSubspace(sp.ipnsFlat(c, flatAttitude))), kF, movedFlatAttitude, movedFoot, 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(motion.mapSubspace(sp.opnsTangent(c, roundAttitude))), kT, movedRoundAttitude, movedCenter, 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(motion.mapSubspace(sp.ipnsTangent(c, roundAttitude))), kT, movedRoundAttitude, movedCenter, 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(motion.mapSubspace(sp.opnsRound(c, roundAttitude, rSq))), kR, movedRoundAttitude, movedCenter, rSq);
                err = err + obj.componentsError(sp.decodeIpnsBlade(motion.mapSubspace(sp.ipnsRound(c, roundAttitude, rSq))), kR, movedRoundAttitude, movedCenter, rSq);
            end
        end

        function runSimilitudeCovarianceBenchmark(obj)
            %RUNSIMILITUDECOVARIANCEBENCHMARK A similitude maps centre to s R(c) + t, radius^2 to s^2 rho^2 and the carrier to R(E).
            sp = obj.Space;
            rnd = obj.Random;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults(['Similitude covariance (center sR(c)+t, radius' char(178) ' s' char(178) char(961) ...
                char(178) ', carrier R(E))'], stats);

            function err = trialBody()
                %TRIALBODY One trial of runSimilitudeCovarianceBenchmark: returns its error.
                kF = nuga.validations.WittCGaAccuracyEvaluator.KIND_FLAT;
                kT = nuga.validations.WittCGaAccuracyEvaluator.KIND_TANGENT;
                kR = nuga.validations.WittCGaAccuracyEvaluator.KIND_ROUND;
                scale = rnd.nextDouble() * 2.0 + 0.5;
                translation = obj.randomVector(2.0);
                radians = rnd.nextDouble() * pi;
                [a, b] = obj.randomOrthonormalPair();
                plane = sp.EuclideanSpaceBase.subspace(nuga.validations.CgaCommon.columns(a, b));
                simMap = sp.scaledRigidBodyMotion(scale, translation, plane, 0.0, nuga.validations.CgaCommon.rad(radians));
                u = plane.basisVector(1);
                v = plane.basisVector(2);
                signedAngle = nuga.validations.CgaCommon.sign(plane.Weight) * radians;
                move = @(p) scale * obj.rotateInPlane(p, u, v, signedAngle) + translation;
                c = obj.randomPoint();
                rSq = obj.randomSquaredRadius();
                kRound = obj.randomRoundGrade();
                kFlat = obj.randomFlatGrade();
                qRound = obj.randomOrthonormalBasis(kRound);
                qFlat = obj.randomOrthonormalBasis(kFlat);
                roundAttitude = sp.EuclideanSpaceBase.subspace(qRound, 1.0, true);
                flatAttitude = sp.EuclideanSpaceBase.subspace(qFlat, 1.0, true);
                movedRoundBasis = obj.rotateAttitude(roundAttitude, u, v, signedAngle).BasisMatrix;
                movedFlatBasis = obj.rotateAttitude(flatAttitude, u, v, signedAngle).BasisMatrix;
                movedCenter = move(c);
                movedFoot = obj.footPoint(movedFlatBasis, movedCenter);
                err = 0.0;
                list = {sp.decodeOpnsBlade(simMap.mapSubspace(sp.opnsRound(c, roundAttitude, rSq))), ...
                    sp.decodeIpnsBlade(simMap.mapSubspace(sp.ipnsRound(c, roundAttitude, rSq)))};
                for i = 1:numel(list)
                    components = list{i};
                    err = err + obj.flag(components.Kind == kR);
                    err = err + obj.relativeError(components.Center, movedCenter);
                    err = err + obj.scalarError(components.SquaredRadius, scale * scale * rSq);
                    err = err + obj.subspaceError(components.getVgaAttitude(), movedRoundBasis);
                end
                list = {sp.decodeOpnsBlade(simMap.mapSubspace(sp.opnsFlat(c, flatAttitude))), ...
                    sp.decodeIpnsBlade(simMap.mapSubspace(sp.ipnsFlat(c, flatAttitude)))};
                for i = 1:numel(list)
                    components = list{i};
                    err = err + obj.flag(components.Kind == kF);
                    err = err + obj.relativeError(components.Center, movedFoot);
                    err = err + obj.subspaceError(components.getVgaAttitude(), movedFlatBasis);
                end
                list = {sp.decodeOpnsBlade(simMap.mapSubspace(sp.opnsTangent(c, roundAttitude))), ...
                    sp.decodeIpnsBlade(simMap.mapSubspace(sp.ipnsTangent(c, roundAttitude)))};
                for i = 1:numel(list)
                    components = list{i};
                    err = err + obj.flag(components.Kind == kT);
                    err = err + obj.relativeError(components.Center, movedCenter);
                    err = err + obj.subspaceError(components.getVgaAttitude(), movedRoundBasis);
                end
            end
        end

        function runBladeComponentsReencodeBenchmark(obj)
            %RUNBLADECOMPONENTSREENCODEBENCHMARK Re-encoding, normal/attitude duality, normalize and isSameAs of the components.
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('WittCGaBladeComponents (re-encode, normal/attitude duality, Normalize, IsSameAs)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runBladeComponentsReencodeBenchmark: returns its error.
                kD = nuga.validations.WittCGaAccuracyEvaluator.KIND_DIRECTION;
                kF = nuga.validations.WittCGaAccuracyEvaluator.KIND_FLAT;
                kT = nuga.validations.WittCGaAccuracyEvaluator.KIND_TANGENT;
                kR = nuga.validations.WittCGaAccuracyEvaluator.KIND_ROUND;
                c = obj.randomPoint();
                rSq = obj.randomSquaredRadius();
                flatAttitude = obj.randomAttitude(obj.randomFlatGrade());
                roundAttitude = obj.randomAttitude(obj.randomRoundGrade());
                direction = sp.decodeOpnsBlade(sp.opnsDirection(flatAttitude));
                flat = sp.decodeOpnsBlade(sp.opnsFlat(c, flatAttitude));
                tangent = sp.decodeOpnsBlade(sp.opnsTangent(c, roundAttitude));
                roundComponents = sp.decodeOpnsBlade(sp.opnsRound(c, roundAttitude, rSq));
                err = 0.0;
                err = err + obj.componentsError(sp.decodeOpnsBlade(direction.getOpnsDirectionBlade()), kD, flatAttitude, [], 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(direction.getIpnsDirectionBlade()), kD, flatAttitude, [], 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(flat.getOpnsFlatBlade()), kF, flatAttitude, flat.Center, 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(flat.getIpnsFlatBlade()), kF, flatAttitude, flat.Center, 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(tangent.getOpnsTangentBlade()), kT, roundAttitude, c, 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(tangent.getIpnsTangentBlade()), kT, roundAttitude, c, 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(roundComponents.getOpnsRoundBlade()), kR, roundAttitude, c, rSq);
                err = err + obj.componentsError(sp.decodeIpnsBlade(roundComponents.getIpnsRoundBlade()), kR, roundAttitude, c, rSq);
                err = err + obj.componentsError(sp.decodeOpnsBlade(roundComponents.getOpnsRoundBlade(-rSq)), kR, roundAttitude, c, -rSq);
                err = err + obj.componentsError(sp.decodeIpnsBlade(roundComponents.getIpnsRoundBlade(-rSq)), kR, roundAttitude, c, -rSq);
                list = {direction, flat, tangent, roundComponents};
                for i = 1:numel(list)
                    components = list{i};
                    err = err + obj.attitudeError(components.getVgaNormal().gaUndual(), components.getVgaAttitude());
                    err = err + obj.attitudeError(components.getVgaAttitude().gaDual(), components.getVgaNormal());
                    normalizedComponents = nuga.validations.CgaCommon.normalized(components);
                    err = err + obj.scalarError(normalizedComponents.getWeight(), 1.0);
                    err = err + obj.scalarError(normalizedComponents.SquaredRadius, components.SquaredRadius);
                    err = err + obj.relativeError(normalizedComponents.Center, components.Center);
                    err = err + obj.attitudeError(normalizedComponents.getVgaAttitude(), components.getVgaAttitude(true));
                    err = err + obj.flag(components.isAttitudeSameAs(components.getVgaAttitude()));
                end
                roundAgain = sp.decodeIpnsBlade(roundComponents.getIpnsRoundBlade());
                err = err + obj.flag(roundComponents.isSameAs(roundAgain, 1e-8));
                err = err + obj.flag(~roundComponents.isSameAs(sp.decodeOpnsBlade(sp.opnsRound(c + obj.randomUnitVector(), ...
                    roundAttitude, rSq)), 1e-8));
            end
        end

        function runPointPairAndSupportingPointsBenchmark(obj)
            %RUNPOINTPAIRANDSUPPORTINGPOINTSBENCHMARK Point-pair endpoints, the supporting simplex and supporting points.
            sp = obj.Space;
            n = obj.EuclideanDimensions;
            l2 = @nuga.validations.CgaCommon.l2;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Point-pair endpoints and supporting points', stats);

            function err = trialBody()
                %TRIALBODY One trial of runPointPairAndSupportingPointsBenchmark: returns its error.
                err = 0.0;
                c = obj.randomPoint();
                rSq = obj.randomSquaredRadius();
                radius = sqrt(rSq);
                d = obj.randomUnitVector();
                pairAttitude = sp.EuclideanSpaceBase.vector(d);
                pairs = {sp.decodeOpnsBlade(sp.opnsRound(c, pairAttitude, rSq)), ...
                    sp.decodeIpnsBlade(sp.ipnsRound(c, pairAttitude, rSq))};
                for i = 1:numel(pairs)
                    [end0, end1] = pairs{i}.getPointPairEndpoints();
                    err = err + obj.relativeError(end0, c + radius * d);
                    err = err + obj.relativeError(end1, c - radius * d);
                end
                imaginaryPair = sp.decodeOpnsBlade(sp.opnsRound(c, pairAttitude, -rSq));
                threw = false;
                try
                    imaginaryPair.getPointPairEndpoints();
                catch me
                    if strcmp(me.identifier, 'nuga:RuntimeError')
                        threw = true;
                    else
                        rethrow(me);
                    end
                end
                err = err + obj.flag(threw);
                k = obj.randomRoundGrade();
                opnsRound = sp.opnsRound(c, obj.randomAttitude(k), rSq);
                roundComponents = sp.decodeOpnsBlade(opnsRound);
                simplex = roundComponents.getSupportingSimplexPoints();
                count = size(simplex, 2);
                err = err + obj.flag(count == k + 1);
                expectedEdge = radius * sqrt(2.0 * (k + 1) / k);
                centroid = nuga.validations.CgaCommon.vdense(n);
                for i = 1:count
                    centroid = centroid + simplex(:, i) / count;
                    err = err + sp.opnsRoundDistanceToPoint(opnsRound, simplex(:, i)) / radius;
                    for j = i + 1:count
                        err = err + obj.scalarError(l2(simplex(:, i) - simplex(:, j)), expectedEdge);
                    end
                end
                err = err + obj.relativeError(centroid, c);
                points = roundComponents.getSupportingPoints(k + 5);
                err = err + obj.flag(size(points, 2) == k + 5);
                for i = 1:size(points, 2)
                    err = err + sp.opnsRoundDistanceToPoint(opnsRound, points(:, i)) / radius;
                end
                opnsFlat = sp.opnsFlat(c, obj.randomAttitude(obj.randomFlatGrade()));
                flat = sp.decodeOpnsBlade(opnsFlat);
                flatPoints = flat.getSupportingSimplexPoints();
                for i = 1:size(flatPoints, 2)
                    p = flatPoints(:, i);
                    err = err + sp.opnsFlatDistanceToPoint(opnsFlat, p);
                    err = err + obj.scalarError(l2(p - flat.Center), 1.0);
                end
            end
        end

        function runVersorMetricConsistencyBenchmark(obj)
            %RUNVERSORMETRICCONSISTENCYBENCHMARK <V a, V b> = s^2 <a, b> and V^-1 V = 1 for every versor constructor.
            sp = obj.Space;
            rnd = obj.Random;
            l2 = @nuga.validations.CgaCommon.l2;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults(['Versor metric consistency (' char(10216) 'Va,Vb' char(10217) ' = s' char(178) ...
                char(10216) 'a,b' char(10217) ', V' char(8315) char(185) 'V = 1) for all constructors'], stats);

            function err = trialBody()
                %TRIALBODY One trial of runVersorMetricConsistencyBenchmark: returns its error.
                n = obj.EuclideanDimensions;
                vecOf = @nuga.validations.CgaCommon.vecOf;
                angle = nuga.validations.CgaCommon.rad(rnd.nextDouble() * pi * 2);
                [u, v] = obj.randomOrthonormalPair();
                plane = sp.EuclideanSpaceBase.subspace(nuga.validations.CgaCommon.columns(u, v));
                normal = obj.randomUnitVector();
                center = obj.randomPoint();
                source = obj.randomPoint();
                sink = source + obj.randomUnitVector() * (1.0 + rnd.nextDouble());
                versors = {};
                versors{end + 1} = sp.translation(obj.randomVector(2.0));
                versors{end + 1} = sp.transversion(obj.randomVector(0.2));
                versors{end + 1} = sp.scaling(rnd.nextDouble() * 2.0 + 0.5);
                versors{end + 1} = sp.scaling(center, rnd.nextDouble() * 2.0 + 0.5);
                versors{end + 1} = sp.dilation(rnd.nextDouble() * 2.0 + 0.5, center);
                versors{end + 1} = sp.euclideanRotationFromPlaneAngle(u, v, angle);
                versors{end + 1} = sp.euclideanRotationFromPlaneAngle(plane, angle);
                versors{end + 1} = sp.euclideanRotation(sp.EuclideanSpaceBase.randomOrthonormalMatrix(rnd.Generator));
                versors{end + 1} = sp.hyperPlaneReflection(normal, rnd.nextDouble() * 3.0);
                versors{end + 1} = sp.originHyperPlaneReflection(normal);
                versors{end + 1} = sp.pointReflection(center);
                versors{end + 1} = sp.originReflection();
                versors{end + 1} = sp.sphericalInversion(center, obj.randomSquaredRadius());
                versors{end + 1} = sp.loxodromicTransformation(source, sink, 2.0 * rnd.nextDouble() - 1.0);
                loxDistance = 2.0 * rnd.nextDouble() - 1.0;
                loxScale = rnd.nextDouble() * 2.0 + 0.5;
                versors{end + 1} = sp.loxodromicTransformation(normal, loxDistance, loxScale);
                srbScale = rnd.nextDouble() * 2.0 + 0.5;
                versors{end + 1} = sp.scaledRigidBodyMotion(srbScale, obj.randomVector(2.0), plane, 0.5, angle);
                versors{end + 1} = sp.musicalIsomorphism();
                versors{end + 1} = sp.pgaGlideReflection(normal, 1.0, 2.0 * obj.randomUnitOrthogonalTo(normal));
                versors{end + 1} = sp.pgaMotorToAlignPlanes(normal, 1.0, obj.randomUnitVector(), 2.0);
                versors{end + 1} = sp.translationFromPoints(source, sink);
                if n >= 3
                    versors{end + 1} = sp.circularRotation(center, sqrt(obj.randomSquaredRadius()), normal, angle);
                    circleRSq = obj.randomSquaredRadius();
                    versors{end + 1} = sp.circleReflection(center, circleRSq, ...
                        sp.EuclideanSpaceBase.vector(normal).gaUndual(), nuga.validations.CgaCommon.dot(normal, center));
                end
                if n == 2
                    versors{end + 1} = sp.euclideanRotation2d(angle);
                    versors{end + 1} = sp.euclideanRotationAroundPoint2d(vecOf(center(1), center(2)), angle);
                end
                if n == 3
                    axisPoint = vecOf(center(1), center(2), center(3));
                    axis = vecOf(normal(1), normal(2), normal(3));
                    versors{end + 1} = sp.euclideanRotation3d(axis, angle);
                    versors{end + 1} = sp.euclideanRotationAroundAxis3d(axisPoint, axis, angle);
                    versors{end + 1} = sp.screwMotion3d(axisPoint, axis, angle, 1.5);
                    versors{end + 1} = sp.pgaLineReflection3d(axisPoint, axis);
                end
                metric = sp.MinkowskiSpaceBase;
                err = 0.0;
                for i = 1:numel(versors)
                    versor = versors{i};
                    p = rnd.getMathNetRealVector(metric.Dimensions, 1.0);
                    q = rnd.getMathNetRealVector(metric.Dimensions, 1.0);
                    vp = versor.mapVector(p);
                    vq = versor.mapVector(q);
                    s2 = versor.ScalingFactor * versor.ScalingFactor;
                    vNormSq = max(1.0, nuga.validations.CgaCommon.fro(versor.getSimilarityMatrix()) ^ 2);
                    err = err + abs(metric.innerProduct(vp, vq) - s2 * metric.innerProduct(p, q)) ...
                        / (vNormSq * max(1.0, l2(p) * l2(q)));
                    err = err + l2(versor.getInverse().mapVector(vp) - p) / (vNormSq * max(1.0, l2(p)));
                end
            end
        end

        function runAdditionalVersorMapsBenchmark(obj)
            %RUNADDITIONALVERSORMAPSBENCHMARK Origin plane, matrix, centred scaling, loxodromic and PGA alias maps on points.
            sp = obj.Space;
            rnd = obj.Random;
            dot = @nuga.validations.CgaCommon.dot;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults('Additional versor maps (origin plane, matrix, centred scaling, loxodromic, PGA aliases)', stats);

            function err = trialBody()
                %TRIALBODY One trial of runAdditionalVersorMapsBenchmark: returns its error.
                x = obj.randomPoint();
                err = 0.0;
                normal = obj.randomNonZeroVector(2.0);
                err = err + obj.relativeError(obj.mapPoint(sp.originHyperPlaneReflection(normal), x), ...
                    x - 2.0 * dot(normal, x) / dot(normal, normal) * normal);
                rotation = sp.EuclideanSpaceBase.randomOrthonormalMatrix(rnd.Generator);
                err = err + obj.relativeError(obj.mapPoint(sp.euclideanRotation(rotation), x), rotation * x);
                center = obj.randomPoint();
                scale = rnd.nextDouble() * 2.0 + 0.5;
                err = err + obj.relativeError(obj.mapPoint(sp.scaling(center, scale), x), center + scale * (x - center));
                direction = obj.randomNonZeroVector();
                distance = 4.0 * rnd.nextDouble() - 2.0;
                err = err + obj.relativeError(obj.mapPoint(sp.loxodromicTransformation(direction, distance, scale), x), ...
                    scale * x + distance / nuga.validations.CgaCommon.l2(direction) * direction);
                radians = rnd.nextDouble() * pi * 2;
                angle = nuga.validations.CgaCommon.rad(radians);
                [a, b] = obj.randomOrthonormalPair();
                plane = sp.EuclideanSpaceBase.subspace(nuga.validations.CgaCommon.columns(a, b));
                signedAngle = nuga.validations.CgaCommon.sign(plane.Weight) * radians;
                err = err + obj.relativeError(obj.mapPoint(sp.euclideanRotationFromPlaneAngle(plane, angle), x), ...
                    obj.rotateInPlane(x, plane.basisVector(1), plane.basisVector(2), signedAngle));
                fromPoint = obj.randomPoint();
                toPoint = obj.randomPoint();
                err = err + obj.relativeError(obj.mapPoint(sp.pgaTranslationFromPoints(fromPoint, toPoint), fromPoint), toPoint);
                translation = obj.randomVector(2.0);
                rigid = sp.pgaRigidBodyMotion(translation, plane, 0.0, angle);
                err = err + obj.relativeError(obj.mapPoint(rigid, x), ...
                    obj.rotateInPlane(x, plane.basisVector(1), plane.basisVector(2), signedAngle) + translation);
                if obj.EuclideanDimensions >= 3
                    unitNormal = obj.randomUnitVector();
                    r = sqrt(obj.randomSquaredRadius());
                    byNormal = sp.circularRotation(center, r, unitNormal, angle);
                    byPlane = sp.circularRotation(center, r * r, sp.EuclideanSpaceBase.vector(unitNormal).gaUndual(), ...
                        dot(unitNormal, center), angle);
                    err = err + obj.relativeError(obj.mapPoint(byPlane, x), obj.mapPoint(byNormal, x));
                end
            end
        end

        function runWittCanonicalAgreementBenchmark(obj)
            %RUNWITTCANONICALAGREEMENTBENCHMARK Witt blades, decoded components and versor maps agree with the canonical layout.
            ws = obj.Space;
            cs = obj.CanonicalSpace;
            rnd = obj.Random;
            l2 = @nuga.validations.CgaCommon.l2;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1
                stats.add(obj.guard(@trialBody));
            end
            obj.printResults(['Witt ' char(8596) ' canonical agreement (blades, decoded components, versor maps)'], stats);

            function err = trialBody()
                %TRIALBODY One trial of runWittCanonicalAgreementBenchmark: returns its error.
                center = obj.randomPoint();
                rSq = obj.randomSquaredRadius();
                flatAttitude = obj.randomAttitude(obj.randomFlatGrade());
                roundAttitude = obj.randomAttitude(obj.randomRoundGrade());
                normal = obj.randomNonZeroVector(2.0);
                distance = 6.0 * rnd.nextDouble() - 3.0;
                blades = cell(0, 3);
                blades(end + 1, :) = {ws.opnsDirection(flatAttitude), cs.opnsDirection(flatAttitude), false};
                blades(end + 1, :) = {ws.ipnsDirection(flatAttitude), cs.ipnsDirection(flatAttitude), true};
                blades(end + 1, :) = {ws.opnsFlat(center, flatAttitude), cs.opnsFlat(center, flatAttitude), false};
                blades(end + 1, :) = {ws.ipnsFlat(center, flatAttitude), cs.ipnsFlat(center, flatAttitude), true};
                blades(end + 1, :) = {ws.opnsTangent(center, roundAttitude), cs.opnsTangent(center, roundAttitude), false};
                blades(end + 1, :) = {ws.ipnsTangent(center, roundAttitude), cs.ipnsTangent(center, roundAttitude), true};
                blades(end + 1, :) = {ws.opnsRound(center, roundAttitude, rSq), cs.opnsRound(center, roundAttitude, rSq), false};
                blades(end + 1, :) = {ws.ipnsRound(center, roundAttitude, -rSq), cs.ipnsRound(center, roundAttitude, -rSq), true};
                blades(end + 1, :) = {ws.ipnsHyperSphere(center, rSq), cs.ipnsHyperSphere(center, rSq), true};
                blades(end + 1, :) = {ws.ipnsHyperPlane(normal, distance), cs.ipnsHyperPlane(normal, distance), true};
                blades(end + 1, :) = {ws.point(center), cs.point(center), true};
                err = 0.0;
                for i = 1:size(blades, 1)
                    wittBlade = blades{i, 1};
                    canonicalBlade = blades{i, 2};
                    isIpns = blades{i, 3};
                    mapped = cs.MinkowskiSpaceBase.subspace(obj.wittToCanonicalColumns(wittBlade.BasisMatrix), ...
                        wittBlade.Weight, false);
                    err = err + obj.bladeError(mapped, canonicalBlade);
                    kind = ws.getBladeKind(wittBlade);
                    if kind ~= cs.getBladeKind(canonicalBlade)
                        err = err + 1.0;
                        continue;
                    end
                    if isIpns
                        wittComponents = ws.decodeIpnsBlade(wittBlade);
                        canonicalComponents = cs.decodeIpnsBlade(canonicalBlade);
                    else
                        wittComponents = ws.decodeOpnsBlade(wittBlade);
                        canonicalComponents = cs.decodeOpnsBlade(canonicalBlade);
                    end
                    err = err + obj.flag(wittComponents.Kind == canonicalComponents.Kind);
                    err = err + obj.attitudeError(wittComponents.getVgaAttitude(), canonicalComponents.getVgaAttitude());
                    err = err + obj.scalarError(wittComponents.SquaredRadius, canonicalComponents.SquaredRadius);
                    if canonicalComponents.Kind ~= nuga.geometry.CGaBladeKind.DIRECTION
                        err = err + obj.relativeError(wittComponents.Center, canonicalComponents.Center);
                    end
                end
                angle = nuga.validations.CgaCommon.rad(rnd.nextDouble() * pi * 2);
                [u, v] = obj.randomOrthonormalPair();
                plane = ws.EuclideanSpaceBase.subspace(nuga.validations.CgaCommon.columns(u, v));
                unitNormal = obj.randomUnitVector();
                translation = obj.randomVector(2.0);
                transversion = obj.randomVector(0.2);
                scale = rnd.nextDouble() * 2.0 + 0.5;
                sink = center + obj.randomUnitVector() * (1.0 + rnd.nextDouble());
                factor = 2.0 * rnd.nextDouble() - 1.0;
                glide = 2.0 * obj.randomUnitOrthogonalTo(unitNormal);
                versors = cell(0, 2);
                versors(end + 1, :) = {ws.translation(translation), cs.translation(translation)};
                versors(end + 1, :) = {ws.transversion(transversion), cs.transversion(transversion)};
                versors(end + 1, :) = {ws.scaling(scale), cs.scaling(scale)};
                versors(end + 1, :) = {ws.scaling(center, scale), cs.scaling(center, scale)};
                versors(end + 1, :) = {ws.dilation(scale, center), cs.dilation(scale, center)};
                versors(end + 1, :) = {ws.euclideanRotationFromPlaneAngle(u, v, angle), cs.euclideanRotationFromPlaneAngle(u, v, angle)};
                versors(end + 1, :) = {ws.euclideanRotationFromPlaneAngle(plane, angle), cs.euclideanRotationFromPlaneAngle(plane, angle)};
                versors(end + 1, :) = {ws.hyperPlaneReflection(normal, distance), cs.hyperPlaneReflection(normal, distance)};
                versors(end + 1, :) = {ws.originHyperPlaneReflection(normal), cs.originHyperPlaneReflection(normal)};
                versors(end + 1, :) = {ws.pointReflection(center), cs.pointReflection(center)};
                versors(end + 1, :) = {ws.originReflection(), cs.originReflection()};
                versors(end + 1, :) = {ws.sphericalInversion(center, rSq), cs.sphericalInversion(center, rSq)};
                versors(end + 1, :) = {ws.loxodromicTransformation(center, sink, factor), cs.loxodromicTransformation(center, sink, factor)};
                versors(end + 1, :) = {ws.loxodromicTransformation(unitNormal, distance, scale), ...
                    cs.loxodromicTransformation(unitNormal, distance, scale)};
                versors(end + 1, :) = {ws.scaledRigidBodyMotion(scale, translation, plane, 0.5, angle), ...
                    cs.scaledRigidBodyMotion(scale, translation, plane, 0.5, angle)};
                versors(end + 1, :) = {ws.musicalIsomorphism(), cs.musicalIsomorphism()};
                versors(end + 1, :) = {ws.pgaGlideReflection(unitNormal, distance, glide), cs.pgaGlideReflection(unitNormal, distance, glide)};
                versors(end + 1, :) = {ws.pgaMotorToAlignPlanes(unitNormal, 1.0, normal, distance), ...
                    cs.pgaMotorToAlignPlanes(unitNormal, 1.0, normal, distance)};
                if obj.EuclideanDimensions >= 3
                    radius = sqrt(rSq);
                    versors(end + 1, :) = {ws.circularRotation(center, radius, unitNormal, angle), ...
                        cs.circularRotation(center, radius, unitNormal, angle)};
                    planeDistance = nuga.validations.CgaCommon.dot(unitNormal, center);
                    versors(end + 1, :) = {ws.circleReflection(center, rSq, ws.EuclideanSpaceBase.vector(unitNormal).gaUndual(), planeDistance), ...
                        cs.circleReflection(center, rSq, cs.EuclideanSpaceBase.vector(unitNormal).gaUndual(), planeDistance)};
                end
                for i = 1:size(versors, 1)
                    wittVersor = versors{i, 1};
                    canonicalVersor = versors{i, 2};
                    p = rnd.getMathNetRealVector(obj.EuclideanDimensions + 2, 1.0);
                    wittImage = obj.wittToCanonicalVector(wittVersor.mapVector(p));
                    canonicalImage = canonicalVersor.mapVector(obj.wittToCanonicalVector(p));
                    vNormSq = max(1.0, nuga.validations.CgaCommon.fro(canonicalVersor.getSimilarityMatrix()) ^ 2);
                    err = err + l2(wittImage - canonicalImage) / (vNormSq * max(1.0, l2(p)));
                end
            end
        end
    end
end
