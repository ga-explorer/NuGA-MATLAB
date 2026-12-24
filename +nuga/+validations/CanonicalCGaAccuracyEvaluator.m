classdef CanonicalCGaAccuracyEvaluator < handle
    %CANONICALCGAACCURACYEVALUATOR Empirical accuracy of the canonical CGA space (port of validations/canonical_cga_accuracy.py).
    %   Port of Validations/Geometry/CanonicalCGaAccuracyEvaluator.cs. Each benchmark runs Trials
    %   random trials; a trial returns an error score (0 is exact) and a thrown error scores
    %   FAILURE_SCORE (C# Guard). A benchmark fails when its maximum error exceeds the display
    %   tolerance (1e-7), the condition under which C# prints it.
    %
    %   e = nuga.validations.CanonicalCGaAccuracyEvaluator(n, trials, seed, verbose);
    %   e.runFullBenchmark();  f = e.failures();
    %   nuga.validations.CanonicalCGaAccuracyEvaluator.runCanonicalCgaAccuracy(2, 4, 5)
    %
    %   Porting notes
    %   - Results is a cell of nuga.validations.BenchmarkResult (the note is SpaceName).
    %   - The Python _trial closures are nested functions; guard catches every MATLAB error.
    %   - Index arguments are 1-based (unitBasisVector(1) is e_1); lists of points are n x k
    %     matrices with the points as columns (affinelyIndependentPoints); tuples are multiple
    %     outputs (randomOrthonormalPair).
    %   - Where Python passes the CgaRandom to a library random method, the RandStream
    %     Random.Generator is passed.
    %   - SPACE_NAME is the sprintf format 'CGa %d+2' (Python "CGa {n}+2".format(n=...)).
    %   - MATLAB only: LastGuardError (Hidden) keeps the last error caught by guard.

    properties (Constant)
        SPACE_NAME = 'CGa %d+2'     % Python SPACE_NAME = "CGa {n}+2" (sprintf format)
        FAILURE_SCORE = 10.0        % score of a trial that throws
        KIND_DIRECTION = nuga.geometry.CGaBladeKind.DIRECTION
        KIND_FLAT = nuga.geometry.CGaBladeKind.FLAT
        KIND_TANGENT = nuga.geometry.CGaBladeKind.TANGENT
        KIND_ROUND = nuga.geometry.CGaBladeKind.ROUND
    end

    properties (SetAccess = protected)
        EuclideanDimensions     % n
        Trials                  % trials per benchmark
        Verbose                 % print failing results while running
        Space                   % nuga.geometry.CanonicalCGaGeometricSpace of dimension n
        SpaceName               % 'CGa n+2'
        DisplayTolerance = 1e-7 % pass threshold of the maximum error
        Results = {}            % cell of nuga.validations.BenchmarkResult
    end

    properties (Hidden, SetAccess = protected)
        Random                  % nuga.validations.CgaRandom seeded seed + n (Python _random)
    end

    properties (Hidden)
        LastGuardError = []     % MATLAB only: the last MException caught by guard ([] if none)
    end

    % =====================================================================================
    methods
        function obj = CanonicalCGaAccuracyEvaluator(euclideanDimensions, trials, seed, verbose)
            %CANONICALCGAACCURACYEVALUATOR CanonicalCGaAccuracyEvaluator(n, trials = 1000, seed = 42, verbose = false).
            if nargin < 2 || isempty(trials), trials = 1000; end
            if nargin < 3 || isempty(seed), seed = 42; end
            if nargin < 4 || isempty(verbose), verbose = false; end
            obj.EuclideanDimensions = double(fix(euclideanDimensions));
            obj.Trials = double(fix(trials));
            obj.Verbose = logical(verbose);
            obj.Random = nuga.validations.CgaRandom(seed + euclideanDimensions);
            obj.Space = nuga.geometry.CanonicalCGaGeometricSpace.create(obj.EuclideanDimensions);
            obj.SpaceName = sprintf(nuga.validations.CanonicalCGaAccuracyEvaluator.SPACE_NAME, obj.EuclideanDimensions);
            obj.DisplayTolerance = 1e-7;
            obj.Results = {};
        end

        function result = printResults(obj, testName, stats)
            %PRINTRESULTS Records the result; prints it (verbose only) when the maximum error exceeds the display tolerance.
            result = nuga.validations.BenchmarkResult(obj.EuclideanDimensions, testName, stats, ...
                obj.DisplayTolerance, obj.SpaceName);
            obj.Results{end + 1} = result;
            if obj.Verbose && ~result.Passed
                fprintf('%s\n', result.format());
            end
        end

        function f = failures(obj)
            %FAILURES The results that did not pass (cell).
            f = obj.Results(cellfun(@(r) ~r.Passed, obj.Results));
        end

        function runFullBenchmark(obj)
            %RUNFULLBENCHMARK Run every benchmark in the C# order (results in Results).
            obj.print(sprintf(['--- Accuracy Benchmark: CGa [%s] (Euclidean dim=%d) over %d trials, ' ...
                'geometric tolerance %.3E ---'], obj.SpaceName, obj.EuclideanDimensions, obj.Trials, ...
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
        end

        % ================================================================= helpers
        function a = randomAttitude(obj, k)
            %RANDOMATTITUDE Euclidean k-blade spanned by an n x k matrix with entries uniform in [-1, 1).
            a = obj.Space.EuclideanSpaceBase.subspace(nuga.validations.CgaCommon.mdense(obj.EuclideanDimensions, k, ...
                @(varargin) 2.0 * obj.Random.nextDouble() - 1.0));
        end

        function err = componentsError(obj, components, expectedKind, expectedAttitude, expectedCenter, expectedSquaredRadius)
            %COMPONENTSERROR Kind flag + attitude error + relative centre error ([] skips it) + relative squared-radius error.
            err = obj.flag(components.Kind == expectedKind);
            err = err + obj.attitudeError(components.getVgaAttitude(), expectedAttitude);
            if ~isempty(expectedCenter)
                err = err + obj.relativeError(components.Center, expectedCenter);
            end
            err = err + abs(components.SquaredRadius - expectedSquaredRadius) / max(1.0, abs(expectedSquaredRadius));
        end

        function err = attitudeError(obj, actual, expected) %#ok<INUSL>
            %ATTITUDEERROR Subspace mismatch plus the relative error of the oriented weight (1 for a grade mismatch).
            k = expected.SubspaceDimensions;
            if actual.SubspaceDimensions ~= k
                err = 1.0;
                return;
            end
            scale = max(1.0, abs(expected.Weight));
            if k == 0
                err = abs(actual.Weight - expected.Weight) / scale;
                return;
            end
            qa = actual.BasisMatrix;
            qe = expected.BasisMatrix;
            cross = qa.' * qe;
            subspaceErr = nuga.validations.CgaCommon.fro(qe - qa * cross);
            orientedWeight = actual.Weight * nuga.validations.CgaCommon.sign(nuga.validations.CgaCommon.det(cross));
            err = subspaceErr + abs(orientedWeight - expected.Weight) / scale;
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
            %RANDOMORTHONORMALBASIS n x k orthonormal columns (Gram-Schmidt of a random matrix; redrawn when a column norm < 1e-3).
            C = nuga.validations.CgaCommon;
            n = obj.EuclideanDimensions;
            while true
                q = C.mdense(n, k, @(varargin) 2.0 * obj.Random.nextDouble() - 1.0);
                ok = true;
                for j = 1:k
                    v = q(:, j);
                    for i = 1:(j - 1)
                        v = v - C.dot(v, q(:, i)) * q(:, i);
                    end
                    nrm = C.l2(v);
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

        function y = randomUnitVectorK(obj, k)
            %RANDOMUNITVECTORK Random unit k-vector (redrawn when its norm <= 1e-3).
            while true
                y = obj.Random.getMathNetRealVector(k, 1.0);
                nrm = nuga.validations.CgaCommon.l2(y);
                if nrm > 1e-3
                    y = y / nrm;
                    return;
                end
            end
        end

        function p = projectOnto(obj, q, v) %#ok<INUSL>
            %PROJECTONTO q (q' v): projection on the span of the orthonormal columns q.
            p = q * (q.' * v(:));
        end

        function f = footPoint(obj, q, c)
            %FOOTPOINT c minus its projection on span(q): the foot of the flat through c with directions q.
            f = c(:) - obj.projectOnto(q, c);
        end

        function err = subspaceError(obj, actual, expectedBasis) %#ok<INUSL>
            %SUBSPACEERROR ||E - Qa Qa' E||_F (1 for a dimension mismatch, 0 for empty bases).
            if actual.SubspaceDimensions ~= size(expectedBasis, 2)
                err = 1.0;
                return;
            end
            if size(expectedBasis, 2) == 0
                err = 0.0;
                return;
            end
            qa = actual.BasisMatrix;
            err = nuga.validations.CgaCommon.fro(expectedBasis - qa * (qa.' * expectedBasis));
        end

        function d = distanceToRound(obj, q, c, radius, x)
            %DISTANCETOROUND Distance from x to the round of centre c, radius and orthonormal carrier q.
            C = nuga.validations.CgaCommon;
            v = C.npSub(x, c);
            parallel = obj.projectOnto(q, v);
            perpendicularSq = C.dot(v - parallel, v - parallel);
            radial = C.l2(parallel) - radius;
            d = sqrt(perpendicularSq + radial * radial);
        end

        function r = rotateAttitude(obj, attitude, u, v, angle)
            %ROTATEATTITUDE The attitude with every basis column rotated in the (u, v) plane (weight kept, taken as orthonormal).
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

        function f = flag(obj, condition) %#ok<INUSL>
            %FLAG 0 when condition holds, else 1.
            if condition
                f = 0.0;
            else
                f = 1.0;
            end
        end

        function v = guard(obj, trial)
            %GUARD trial() or FAILURE_SCORE when it throws (C# Guard).
            try
                v = trial();
            catch me
                obj.LastGuardError = me;
                v = obj.FAILURE_SCORE;
            end
        end

        function c = coordinates(obj, p) %#ok<INUSL>
            %COORDINATES The first three entries of p as a column.
            c = [p(1); p(2); p(3)];
        end

        function v = randomVector(obj, scale)
            %RANDOMVECTOR randomVector(scale = 1): n x 1, entries uniform in [-scale, scale).
            if nargin < 2 || isempty(scale), scale = 1.0; end
            v = obj.Random.getMathNetRealVector(obj.EuclideanDimensions, scale);
        end

        function v = randomPoint(obj)
            %RANDOMPOINT n x 1, entries uniform in [-5, 5).
            v = obj.Random.getMathNetRealVector(obj.EuclideanDimensions, 5.0);
        end

        function v = randomUnitVector(obj)
            %RANDOMUNITVECTOR randomVector(1) normalized.
            v = obj.randomVector(1.0);
            v = v / nuga.validations.CgaCommon.l2(v);
        end

        function vec = randomNonZeroVector(obj, scale)
            %RANDOMNONZEROVECTOR randomVector(scale = 1) redrawn while its norm < 1e-6.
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

        function x = toEuclidean(obj, conformal) %#ok<INUSL>
            %TOEUCLIDEAN Euclidean point of canonical CGA coordinates: x(1:n) / (x_- - x_+).
            conformal = conformal(:);
            dim = numel(conformal);
            w = conformal(dim) - conformal(dim - 1);
            x = nuga.validations.CgaCommon.subVector(conformal, 1, dim - 2) / w;
        end

        function y = mapPoint(obj, versor, x)
            %MAPPOINT Euclidean image of the point x under the CGA versor.
            y = obj.toEuclidean(versor.mapVector(obj.Space.point(x).toVector()));
        end

        function e = relativeError(obj, actual, expected) %#ok<INUSL>
            %RELATIVEERROR ||actual - expected|| / max(1, ||expected||).
            C = nuga.validations.CgaCommon;
            e = C.l2(C.npSub(actual, expected)) / max(1.0, C.l2(expected));
        end

        function r = rotateInPlane(obj, x, u, v, angle) %#ok<INUSL>
            %ROTATEINPLANE Rotation of x by angle in the plane of the orthonormal u, v (u turns towards v).
            C = nuga.validations.CgaCommon;
            x = x(:);
            u = u(:);
            v = v(:);
            xu = C.dot(x, u);
            xv = C.dot(x, v);
            [s, c] = C.sincos(angle);
            r = x + ((c - 1.0) * xu - s * xv) * u + (s * xu + (c - 1.0) * xv) * v;
        end

        function t = randomUnitOrthogonalTo(obj, n)
            %RANDOMUNITORTHOGONALTO Random unit vector orthogonal to the unit vector n.
            C = nuga.validations.CgaCommon;
            n = n(:);
            while true
                t = obj.randomVector();
                t = t - C.dot(t, n) * n;
                if ~(C.l2(t) < 1e-3)
                    break;
                end
            end
            t = t / C.l2(t);
        end

        function [u, v] = randomOrthonormalPair(obj)
            %RANDOMORTHONORMALPAIR Two random orthonormal vectors.
            u = obj.randomUnitVector();
            v = obj.randomUnitOrthogonalTo(u);
        end

        function e = unitBasisVector(obj, index)
            %UNITBASISVECTOR e_index (1-based) of the Euclidean space.
            e = nuga.validations.CgaCommon.vdense(obj.EuclideanDimensions);
            e(index) = 1.0;
        end

        function points = affinelyIndependentPoints(obj, origin, basis)
            %AFFINELYINDEPENDENTPOINTS origin and origin + s_i basis(:, i), |s_i| in [1, 5), as the columns of an n x (k + 1) matrix.
            k = size(basis, 2);
            origin = double(origin(:));
            points = zeros(numel(origin), k + 1);
            points(:, 1) = origin;
            for i = 1:k
                magnitude = 1.0 + 4.0 * obj.Random.nextDouble();
                if obj.Random.nextDouble() < 0.5
                    sgn = -1.0;
                else
                    sgn = 1.0;
                end
                s = magnitude * sgn;
                points(:, i + 1) = origin + s * basis(:, i);
            end
        end

        % ================================================================= benchmarks
        function runBivectorSimilitudeBenchmark(obj)
            %RUNBIVECTORSIMILITUDEBENCHMARK Bivector similitude (even, scale 1, rotation by theta in e1 e2).
            if obj.EuclideanDimensions < 2
                return;
            end
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Bivector similitude (even, scale 1, rotation by θ in e₁e₂)', stats);

            function err = trialFn()
                %TRIALFN One trial of runBivectorSimilitudeBenchmark: returns its error.
                conformalDim = sp.MinkowskiSpaceBase.Dimensions;
                bivectorBasis = nuga.validations.CgaCommon.mdense(conformalDim, 2);
                bivectorBasis(1, 1) = 1.0;
                bivectorBasis(2, 2) = 1.0;
                radians = obj.Random.nextDouble() * pi;
                bivector = sp.MinkowskiSpaceBase.subspace(bivectorBasis, radians, true);
                similitude = sp.MinkowskiSpaceBase.similitudeFromBivector(bivector);
                err = abs(similitude.ScalingFactor - 1.0);
                err = err + obj.flag(mod(similitude.Count, 2) == 0);
                x = obj.randomPoint();
                image = obj.mapPoint(similitude, x);
                e1 = obj.unitBasisVector(1);
                e2 = obj.unitBasisVector(2);
                err = err + nuga.validations.CanonicalCGaAccuracyEvaluator.pyMin( ...
                    obj.relativeError(image, obj.rotateInPlane(x, e1, e2, radians)), ...
                    obj.relativeError(image, obj.rotateInPlane(x, e1, e2, -radians)));
            end
        end

        function runPgaRotationBenchmark(obj)
            %RUNPGAROTATIONBENCHMARK PGA 2D rotation around a point (point fixed, counter-clockwise).
            if obj.EuclideanDimensions ~= 2
                return;
            end
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('PGA 2D rotation around point (point fixed, counter-clockwise)', stats);

            function err = trialFn()
                %TRIALFN One trial of runPgaRotationBenchmark: returns its error.
                radians = obj.Random.nextDouble() * pi * 2;
                px = obj.Random.nextDouble() * 5.0;
                py = obj.Random.nextDouble() * 5.0;
                rotor = sp.pgaEuclideanRotationAroundPoint2d(C.vecOf(px, py), C.rad(radians));
                err = obj.flag(mod(rotor.Count, 2) == 0);
                p = [px; py];
                err = err + obj.relativeError(obj.mapPoint(rotor, p), p);
                [s, c] = C.sincos(radians);
                err = err + obj.relativeError(obj.mapPoint(rotor, p + obj.unitBasisVector(1)), p + [c; s]);
            end
        end

        function runPgaPlaneReflectionBenchmark(obj)
            %RUNPGAPLANEREFLECTIONBENCHMARK PGA plane reflection (odd, x -> x - 2(n.x - delta) n / |n|^2).
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('PGA plane reflection (odd, x ↦ x − 2(n·x − δ)n/|n|²)', stats);

            function err = trialFn()
                %TRIALFN One trial of runPgaPlaneReflectionBenchmark: returns its error.
                normal = obj.randomNonZeroVector(2.0);
                distance = obj.Random.nextDouble() * 3.0;
                reflector = sp.pgaHyperPlaneReflection(normal, distance);
                x = obj.randomPoint();
                nSq = C.dot(normal, normal);
                expected = x - 2.0 * (C.dot(normal, x) - distance) / nSq * normal;
                err = obj.flag(mod(reflector.Count, 2) == 1) + obj.relativeError(obj.mapPoint(reflector, x), expected);
            end
        end

        function runPgaPointReflectionBenchmark(obj)
            %RUNPGAPOINTREFLECTIONBENCHMARK PGA point reflection (fixes the centre, x -> 2p - x).
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('PGA point reflection (fixes center, x ↦ 2p − x)', stats);

            function err = trialFn()
                %TRIALFN One trial of runPgaPointReflectionBenchmark: returns its error.
                point = obj.randomPoint();
                reflector = sp.pgaPointReflection(point);
                mappedCenter = reflector.mapVector(sp.point(point).toVector());
                err = abs(sp.MinkowskiSpaceBase.innerProduct(mappedCenter, mappedCenter)) / C.dot(mappedCenter, mappedCenter);
                err = err + obj.relativeError(obj.toEuclidean(mappedCenter), point);
                x = point + obj.Random.getMathNetRealVector(obj.EuclideanDimensions, 1.0);
                err = err + obj.relativeError(obj.mapPoint(reflector, x), 2.0 * point - x);
            end
        end

        function runEncodeDecodeRoundTripBenchmark(obj)
            %RUNENCODEDECODEROUNDTRIPBENCHMARK Encode / decode round trip (all kinds, OPNS and IPNS, oriented attitude).
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Encode / decode round trip (all kinds, OPNS & IPNS, oriented attitude)', stats);

            function err = trialFn()
                %TRIALFN One trial of runEncodeDecodeRoundTripBenchmark: returns its error.
                n = obj.EuclideanDimensions;
                center = obj.randomPoint();
                rSq = obj.randomSquaredRadius();
                flatAttitude = obj.randomAttitude(1 + obj.Random.next(n - 1));
                roundAttitude = obj.randomAttitude(1 + obj.Random.next(n));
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

        function runIpnsPointsRenderBenchmark(obj)
            %RUNIPNSPOINTSRENDERBENCHMARK OPNS point pair rendering (an empty output counts 1 per format).
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('OPNS point pair rendering (empty output counts 1 per format)', stats);

            function err = trialFn()
                %TRIALFN One trial of runIpnsPointsRenderBenchmark: returns its error.
                pair = sp.point(obj.randomVector()).gaOp(sp.point(obj.randomVector()));
                err = obj.flag(~C.isBlank(pair.toCgaEpnText())) + obj.flag(~C.isBlank(pair.toCgaEpnLatex())) ...
                    + obj.flag(~C.isBlank(pair.toCgaEoiText())) + obj.flag(~C.isBlank(pair.toCgaEoiLatex()));
            end
        end

        function runCgaBasisVectorsBenchmark(obj)
            %RUNCGABASISVECTORSBENCHMARK e_o, e_inf null and e_o . e_inf = -1 (one trial).
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(1);
            stats.add(obj.guard(@trialFn));
            obj.printResults('e_o, e_∞ null and e_o · e_∞ = -1', stats);

            function err = trialFn()
                %TRIALFN One trial of runCgaBasisVectorsBenchmark: returns its error.
                eo = sp.eo();
                ei = sp.ei();
                metric = sp.MinkowskiSpaceBase;
                err = abs(metric.innerProduct(eo.toVector(), eo.toVector()));
                err = err + abs(metric.innerProduct(ei.toVector(), ei.toVector()));
                err = err + abs(metric.innerProduct(eo.toVector(), ei.toVector()) + 1.0);
            end
        end

        function runCgaPointConstructionBenchmark(obj)
            %RUNCGAPOINTCONSTRUCTIONBENCHMARK CGA point construction (grade 1, Euclidean part).
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('CGa point construction (grade 1, Euclidean part)', stats);

            function err = trialFn()
                %TRIALFN One trial of runCgaPointConstructionBenchmark: returns its error.
                p = obj.randomPoint();
                cgaPoint = sp.point(p);
                err = obj.flag(cgaPoint.SubspaceDimensions == 1);
                extracted = sp.getCgaEuclideanPart(cgaPoint).toVector();
                for i = 1:obj.EuclideanDimensions
                    err = err + abs(extracted(i) - p(i));
                end
            end
        end

        function runCgaPointNullConditionBenchmark(obj)
            %RUNCGAPOINTNULLCONDITIONBENCHMARK CGA point null condition p . p = 0.
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('CGa point null condition p · p = 0', stats);

            function err = trialFn()
                %TRIALFN One trial of runCgaPointNullConditionBenchmark: returns its error.
                pointVector = sp.point(obj.randomPoint()).toVector();
                err = abs(sp.MinkowskiSpaceBase.innerProduct(pointVector, pointVector));
            end
        end

        function runIpnsHyperPlaneConstructionBenchmark(obj)
            %RUNIPNSHYPERPLANECONSTRUCTIONBENCHMARK IPNS hyperplane construction (Flat, zero radius).
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('IPNS hyperplane construction (Flat, zero radius)', stats);

            function err = trialFn()
                %TRIALFN One trial of runIpnsHyperPlaneConstructionBenchmark: returns its error.
                normal = obj.Random.getMathNetRealVector(obj.EuclideanDimensions, 1.0);
                distance = obj.Random.nextDouble() * 5.0;
                plane = sp.hyperPlaneReflection(normal, distance);
                planeBlade = sp.MinkowskiSpaceBase.vector(plane.ReflectionVectorsMatrix(:, 1));
                components = sp.decodeIpnsHyperPlane(planeBlade);
                err = obj.flag(components.Kind == nuga.geometry.CGaBladeKind.FLAT) + abs(components.SquaredRadius);
            end
        end

        function runOpnsHyperPlaneConstructionBenchmark(obj)
            %RUNOPNSHYPERPLANECONSTRUCTIONBENCHMARK OPNS hyperplane (Flat, foot point, normal).
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('OPNS hyperplane (Flat, foot point, normal)', stats);

            function err = trialFn()
                %TRIALFN One trial of runOpnsHyperPlaneConstructionBenchmark: returns its error.
                normal = obj.randomUnitVector();
                distance = obj.Random.nextDouble() * 5.0;
                opnsPlane = sp.ipnsHyperPlane(normal, distance).gaUndual();
                components = sp.decodeOpnsHyperPlane(opnsPlane);
                err = obj.flag(components.Kind == nuga.geometry.CGaBladeKind.FLAT);
                err = err + obj.relativeError(components.Center, normal * distance);
                decodedNormal = components.getVgaNormal().toVector();
                err = err + C.l2(C.npSub(decodedNormal, C.dot(decodedNormal, normal) * normal)) / C.l2(decodedNormal);
            end
        end

        function runHyperPlaneRoundTripBenchmark(obj)
            %RUNHYPERPLANEROUNDTRIPBENCHMARK IPNS / OPNS hyperplane round trip (kind, weight, centre, attitude).
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('IPNS / OPNS hyperplane round trip (kind, weight, center, attitude)', stats);

            function err = trialFn()
                %TRIALFN One trial of runHyperPlaneRoundTripBenchmark: returns its error.
                normal = obj.randomNonZeroVector();
                distance = obj.Random.nextDouble() * 5.0;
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
            %RUNBLADECLASSIFICATIONBENCHMARK Blade classification (sphere, point, direction, weight invariance).
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Blade classification (sphere, point, direction, weight invariance)', stats);

            function err = trialFn()
                %TRIALFN One trial of runBladeClassificationBenchmark: returns its error.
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
            %RUNDIRECTIONCLASSIFICATIONBENCHMARK Direction classification (E ^ e_inf).
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Direction classification (E ∧ e_∞)', stats);

            function err = trialFn()
                %TRIALFN One trial of runDirectionClassificationBenchmark: returns its error.
                euclideanDir = nuga.EuclideanQuadraticSpace.euclidean(obj.EuclideanDimensions).vector(obj.randomVector(1.0));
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
            %RUNFLATCLASSIFICATIONBENCHMARK Flat classification (hyperplane).
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Flat classification (hyperplane)', stats);

            function err = trialFn()
                %TRIALFN One trial of runFlatClassificationBenchmark: returns its error.
                normal = obj.Random.getMathNetRealVector(obj.EuclideanDimensions, 1.0);
                distance = obj.Random.nextDouble() * 5.0;
                plane = sp.hyperPlaneReflection(normal, distance);
                planeBlade = sp.MinkowskiSpaceBase.vector(plane.ReflectionVectorsMatrix(:, 1));
                err = obj.flag(sp.isFlat(planeBlade));
                err = err + obj.flag(~sp.isDirection(planeBlade));
                err = err + obj.flag(~sp.isRound(planeBlade));
                err = err + obj.flag(~sp.isTangent(planeBlade));
            end
        end

        function runTangentClassificationBenchmark(obj)
            %RUNTANGENTCLASSIFICATIONBENCHMARK Tangent classification (exact tangents vs rounds).
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Tangent classification (exact tangents vs rounds)', stats);

            function err = trialFn()
                %TRIALFN One trial of runTangentClassificationBenchmark: returns its error.
                center = obj.randomPoint();
                k = 1 + obj.Random.next(obj.EuclideanDimensions);
                attitude = sp.EuclideanSpaceBase.subspace(nuga.validations.CgaCommon.mdense(obj.EuclideanDimensions, k, ...
                    @(varargin) 2.0 * obj.Random.nextDouble() - 1.0));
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
            %RUNATTITUDEEXTRACTIONBENCHMARK Sphere attitude spans the Euclidean space.
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Sphere attitude spans Euclidean space', stats);

            function err = trialFn()
                %TRIALFN One trial of runAttitudeExtractionBenchmark: returns its error.
                sphere = sp.ipnsHyperSphere(obj.randomPoint(), obj.randomSquaredRadius());
                attitude = sp.decodeIpnsHyperSphereVgaAttitude(sphere);
                err = obj.flag(attitude.SubspaceDimensions == obj.EuclideanDimensions);
            end
        end

        function runWeightExtractionBenchmark(obj)
            %RUNWEIGHTEXTRACTIONBENCHMARK Sphere weight extraction.
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Sphere weight extraction', stats);

            function err = trialFn()
                %TRIALFN One trial of runWeightExtractionBenchmark: returns its error.
                weight = obj.Random.nextDouble() * 2.0 + 0.5;
                sphere = sp.ipnsHyperSphere(obj.randomPoint(), obj.randomSquaredRadius(), weight);
                decodedWeight = sp.decodeIpnsHyperSphereWeight(sphere);
                err = abs(decodedWeight - weight);
            end
        end

        function runCenterExtractionBenchmark(obj)
            %RUNCENTEREXTRACTIONBENCHMARK Sphere centre extraction.
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Sphere center extraction', stats);

            function err = trialFn()
                %TRIALFN One trial of runCenterExtractionBenchmark: returns its error.
                center = obj.randomPoint();
                sphere = sp.ipnsHyperSphere(center, obj.randomSquaredRadius());
                extractedCenter = sp.decodeIpnsHyperSphereCenter(sphere);
                err = 0.0;
                for i = 1:obj.EuclideanDimensions
                    err = err + abs(extractedCenter(i) - center(i));
                end
            end
        end

        function runRadiusExtractionBenchmark(obj)
            %RUNRADIUSEXTRACTIONBENCHMARK Sphere squared radius extraction (real, imaginary, point).
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Sphere squared radius extraction (real, imaginary, point)', stats);

            function err = trialFn()
                %TRIALFN One trial of runRadiusExtractionBenchmark: returns its error.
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
            %RUNTRANSLATIONVERSORBENCHMARK Translation versor (even, unit scale).
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Translation versor (even, unit scale)', stats);

            function err = trialFn()
                %TRIALFN One trial of runTranslationVersorBenchmark: returns its error.
                translator = sp.translation(obj.Random.getMathNetRealVector(obj.EuclideanDimensions, 3.0));
                err = obj.flag(mod(translator.Count, 2) == 0);
                err = err + abs(translator.ScalingFactor - 1.0);
            end
        end

        function runRotationVersorBenchmark(obj)
            %RUNROTATIONVERSORBENCHMARK Rotation versor (even, unit scale, rotates u towards v).
            if obj.EuclideanDimensions < 2
                return;
            end
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Rotation versor (even, unit scale, rotates u → v)', stats);

            function err = trialFn()
                %TRIALFN One trial of runRotationVersorBenchmark: returns its error.
                radians = obj.Random.nextDouble() * pi * 2;
                angle = C.rad(radians);
                x = obj.randomPoint();
                [u, v] = obj.randomOrthonormalPair();
                rotor = sp.euclideanRotationFromPlaneAngle(u, v, angle);
                err = obj.flag(mod(rotor.Count, 2) == 0) + abs(rotor.ScalingFactor - 1.0);
                err = err + obj.relativeError(obj.mapPoint(rotor, x), obj.rotateInPlane(x, u, v, radians));
                e1 = obj.unitBasisVector(1);
                e2 = obj.unitBasisVector(2);
                if obj.EuclideanDimensions == 2
                    rotor2 = sp.euclideanRotation2d(angle);
                    err = err + obj.flag(mod(rotor2.Count, 2) == 0);
                    err = err + obj.relativeError(obj.mapPoint(rotor2, x), obj.rotateInPlane(x, e1, e2, radians));
                end
                if obj.EuclideanDimensions == 3
                    rotor3 = sp.euclideanRotation3d(C.vecOf(0, 0, 1), angle);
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
            %RUNDILATIONVERSORBENCHMARK Dilation versor (even; distances scale from the origin).
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Dilation versor (even; distances scale from origin)', stats);

            function err = trialFn()
                %TRIALFN One trial of runDilationVersorBenchmark: returns its error.
                scale = obj.Random.nextDouble() * 3.0 + 0.5;
                dilator = sp.scaling(scale);
                err = obj.flag(mod(dilator.Count, 2) == 0);
                point = obj.randomPointAwayFromOrigin();
                cgaPoint = sp.point(point);
                mapped = nuga.validations.CanonicalCGaAccuracyEvaluator.assignAll(cgaPoint.toVector(), ...
                    dilator.mapVector(cgaPoint.toVector()));
                eoCoeff = mapped(end) - mapped(end - 1);
                if abs(eoCoeff) <= sp.Tolerances.Zero
                    err = 1.0;      % an image at infinity is a failure, never a silent pass
                    return;
                end
                mappedEuclidean = C.subVector(mapped, 1, obj.EuclideanDimensions) / eoCoeff;
                err = err + abs(C.l2(mappedEuclidean) - C.l2(point) * scale);
            end
        end

        function runVersorCompositionBenchmark(obj)
            %RUNVERSORCOMPOSITIONBENCHMARK Versor composition (T(t1) o T(t2) = T(t1 + t2)).
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Versor composition (T(t₁)∘T(t₂) = T(t₁ + t₂))', stats);

            function err = trialFn()
                %TRIALFN One trial of runVersorCompositionBenchmark: returns its error.
                t1 = obj.randomVector(2.0);
                t2 = obj.randomVector(2.0);
                composed = sp.translation(t1).compose(sp.translation(t2));
                x = obj.randomPoint();
                err = obj.flag(mod(composed.Count, 2) == 0) + obj.relativeError(obj.mapPoint(composed, x), x + t1 + t2);
            end
        end

        function runVersorInverseBenchmark(obj)
            %RUNVERSORINVERSEBENCHMARK Versor inverse (V V^-1 = identity on points).
            if obj.EuclideanDimensions < 2
                return;
            end
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Versor inverse (V·V⁻¹ = identity on points)', stats);

            function err = trialFn()
                %TRIALFN One trial of runVersorInverseBenchmark: returns its error.
                [u, v] = obj.randomOrthonormalPair();
                angle = C.rad(obj.Random.nextDouble() * pi * 2);
                versor = sp.translation(obj.randomVector(2.0)).compose(sp.euclideanRotationFromPlaneAngle(u, v, angle));
                identity = versor.compose(versor.getInverse());
                x = obj.randomPoint();
                err = abs(identity.ScalingFactor - 1.0) + obj.relativeError(obj.mapPoint(identity, x), x);
            end
        end

        function runMusicalIsomorphismBenchmark(obj)
            %RUNMUSICALISOMORPHISMBENCHMARK Musical isomorphism e_inf -> -e_o, e_o -> -e_inf (one trial).
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(1);
            stats.add(obj.guard(@trialFn));
            obj.printResults('Musical isomorphism e_∞ ↦ -e_o, e_o ↦ -e_∞', stats);

            function err = trialFn()
                %TRIALFN One trial of runMusicalIsomorphismBenchmark: returns its error.
                musicalIso = sp.musicalIsomorphism();
                ei = sp.ei();
                eo = sp.eo();
                conformalDim = sp.MinkowskiSpaceBase.Dimensions;
                mappedEi = nuga.validations.CanonicalCGaAccuracyEvaluator.assignAll(ei.toVector(), musicalIso.mapVector(ei.toVector()));
                expectedEiMap = eo.toVector() * -1.0;
                mappedEo = nuga.validations.CanonicalCGaAccuracyEvaluator.assignAll(eo.toVector(), musicalIso.mapVector(eo.toVector()));
                expectedEoMap = ei.toVector() * -1.0;
                err = 0.0;
                for i = 1:conformalDim
                    err = err + abs(mappedEi(i) - expectedEiMap(i));
                    err = err + abs(mappedEo(i) - expectedEoMap(i));
                end
            end
        end

        function runPointTranslationBenchmark(obj)
            %RUNPOINTTRANSLATIONBENCHMARK Point translation (grade 1, recovered positions).
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Point translation (grade 1, recovered positions)', stats);

            function err = trialFn()
                %TRIALFN One trial of runPointTranslationBenchmark: returns its error.
                p = obj.Random.getMathNetRealVector(obj.EuclideanDimensions, 1.0);
                p = p * obj.Random.getFloat64(-10, 10);
                t = obj.Random.getMathNetRealVector(obj.EuclideanDimensions, 1.0);
                t = t * obj.Random.getFloat64(-10, 10);
                q = p + t;
                cgaQ = sp.translation(t).mapSubspace(sp.point(p));
                cgaQeoScalar = cgaQ.getCgaVectorEoScalar();
                err = obj.flag(cgaQ.Grade == 1);
                err = err + obj.flag(cgaQeoScalar > 1e-8);
                q1 = C.trimEnd(cgaQ.toVector(), 2) / cgaQeoScalar;
                p1 = q1 - t;
                err = err + C.l2(C.npSub(q1, q));
                err = err + C.l2(C.npSub(p1, p));
            end
        end

        function runEmbedEuclideanSimilitudeBenchmark(obj)
            %RUNEMBEDEUCLIDEANSIMILITUDEBENCHMARK Embedded Euclidean similitude (x -> s R x, origin fixed).
            if obj.EuclideanDimensions < 2
                return;
            end
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Embedded Euclidean similitude (x ↦ sRx, origin fixed)', stats);

            function err = trialFn()
                %TRIALFN One trial of runEmbedEuclideanSimilitudeBenchmark: returns its error.
                euclideanSpace = nuga.EuclideanQuadraticSpace.euclidean(obj.EuclideanDimensions);
                angle = C.rad(obj.Random.nextDouble() * pi);
                rotationMatrix = eye(obj.EuclideanDimensions);
                rotationMatrix(1, 1) = angle.CosValue;
                rotationMatrix(1, 2) = -angle.SinValue;
                rotationMatrix(2, 1) = angle.SinValue;
                rotationMatrix(2, 2) = angle.CosValue;
                magnitude = obj.Random.nextDouble() * 2.0 + 0.5;
                if obj.Random.nextDouble() < 0.5
                    sgn = -1.0;
                else
                    sgn = 1.0;
                end
                scale = magnitude * sgn;
                euclideanSimilitude = euclideanSpace.similitudeFromIsometryMatrix(rotationMatrix, scale);
                cgaSimilitude = sp.euclideanSimilitude(euclideanSimilitude);
                x = obj.randomPoint();
                err = obj.relativeError(obj.mapPoint(cgaSimilitude, x), scale * (rotationMatrix * x));
                origin = C.vdense(obj.EuclideanDimensions);
                mappedOrigin = cgaSimilitude.mapVector(sp.point(origin).toVector());
                err = err + abs(sp.MinkowskiSpaceBase.innerProduct(mappedOrigin, mappedOrigin));
                err = err + C.l2(obj.toEuclidean(mappedOrigin));
            end
        end

        function runTranslationFromPointsBenchmark(obj)
            %RUNTRANSLATIONFROMPOINTSBENCHMARK Translation from points (fromPoint -> toPoint).
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Translation from points (fromPoint ↦ toPoint)', stats);

            function err = trialFn()
                %TRIALFN One trial of runTranslationFromPointsBenchmark: returns its error.
                fromPoint = obj.randomPoint();
                toPoint = obj.randomPoint();
                translator = sp.translationFromPoints(fromPoint, toPoint);
                cgaFrom = sp.point(fromPoint);
                mapped = nuga.validations.CanonicalCGaAccuracyEvaluator.assignAll(cgaFrom.toVector(), ...
                    translator.mapVector(cgaFrom.toVector()));
                mappedEuclidean = C.subVector(mapped, 1, obj.EuclideanDimensions);
                err = 0.0;
                for i = 1:obj.EuclideanDimensions
                    err = err + abs(mappedEuclidean(i) - toPoint(i));
                end
            end
        end

        function runSphereDilationBenchmark(obj)
            %RUNSPHEREDILATIONBENCHMARK Sphere dilation about the origin (radius and centre scale).
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Sphere dilation about origin (radius and center scale)', stats);

            function err = trialFn()
                %TRIALFN One trial of runSphereDilationBenchmark: returns its error.
                rSq = obj.randomSquaredRadius();
                scale = obj.Random.nextDouble() * 2.0 + 0.5;
                expectedRSq = rSq * scale * scale;
                dilator = sp.scaling(scale);
                originCenter = C.vdense(obj.EuclideanDimensions);
                originSphere = sp.ipnsHyperSphere(originCenter, rSq);
                mappedOriginSphere = dilator.mapSubspace(originSphere);
                err = obj.flag(mappedOriginSphere.SubspaceDimensions == originSphere.SubspaceDimensions);
                originComponents = sp.decodeIpnsHyperSphere(mappedOriginSphere);
                err = err + abs(originComponents.SquaredRadius - expectedRSq);
                for i = 1:obj.EuclideanDimensions
                    err = err + abs(originComponents.Center(i));
                end
                offCenter = obj.randomPoint();
                offCenterSphere = sp.ipnsHyperSphere(offCenter, rSq);
                mappedOffCenterSphere = dilator.mapSubspace(offCenterSphere);
                offCenterComponents = sp.decodeIpnsHyperSphere(mappedOffCenterSphere);
                err = err + abs(offCenterComponents.SquaredRadius - expectedRSq);
                expectedCenter = offCenter * scale;
                for i = 1:obj.EuclideanDimensions
                    err = err + abs(offCenterComponents.Center(i) - expectedCenter(i));
                end
            end
        end

        function runDilationAboutArbitraryCenterBenchmark(obj)
            %RUNDILATIONABOUTARBITRARYCENTERBENCHMARK Dilation about an arbitrary centre (centre kept, radius scales).
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Dilation about arbitrary center (center kept, radius scales)', stats);

            function err = trialFn()
                %TRIALFN One trial of runDilationAboutArbitraryCenterBenchmark: returns its error.
                center = obj.randomPoint();
                scale = obj.Random.nextDouble() * 2.0 + 0.5;
                rSq = obj.randomSquaredRadius();
                sphere = sp.ipnsHyperSphere(center, rSq);
                dilator = sp.dilation(scale, center);
                mappedSphere = dilator.mapSubspace(sphere);
                components = sp.decodeIpnsHyperSphere(mappedSphere);
                err = 0.0;
                for i = 1:obj.EuclideanDimensions
                    err = err + abs(components.Center(i) - center(i));
                end
                err = err + abs(components.SquaredRadius - rSq * scale * scale);
            end
        end

        function runPlaneReflectionBenchmark(obj)
            %RUNPLANEREFLECTIONBENCHMARK Hyperplane reflection (null kept, midpoint on the plane).
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Hyperplane reflection (null kept, midpoint on plane)', stats);

            function err = trialFn()
                %TRIALFN One trial of runPlaneReflectionBenchmark: returns its error.
                normal = obj.randomUnitVector();
                distance = obj.Random.nextDouble() * 3.0;
                point = obj.randomPoint();
                reflector = sp.hyperPlaneReflection(normal, distance);
                cgaPoint = sp.point(point);
                reflected = nuga.validations.CanonicalCGaAccuracyEvaluator.assignAll(cgaPoint.toVector(), ...
                    reflector.mapVector(cgaPoint.toVector()));
                err = abs(sp.MinkowskiSpaceBase.innerProduct(reflected, reflected));
                reflectedEuclidean = C.subVector(reflected, 1, obj.EuclideanDimensions);
                midpoint = (point + reflectedEuclidean) / 2.0;
                err = err + abs(C.dot(normal, midpoint) - distance);
                diff = reflectedEuclidean - point;
                diffPerp = diff - C.dot(diff, normal) * normal;
                err = err + C.l2(diffPerp);
            end
        end

        function runPointReflectionBenchmark(obj)
            %RUNPOINTREFLECTIONBENCHMARK Point reflection (the centre is the midpoint).
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Point reflection (center is midpoint)', stats);

            function err = trialFn()
                %TRIALFN One trial of runPointReflectionBenchmark: returns its error.
                center = obj.randomPoint();
                target = obj.randomPoint();
                reflector = sp.pointReflection(center);
                cgaTarget = sp.point(target);
                reflected = nuga.validations.CanonicalCGaAccuracyEvaluator.assignAll(cgaTarget.toVector(), ...
                    reflector.mapVector(cgaTarget.toVector()));
                err = abs(sp.MinkowskiSpaceBase.innerProduct(reflected, reflected));
                reflectedEuclidean = C.subVector(reflected, 1, obj.EuclideanDimensions);
                midpoint = (target + reflectedEuclidean) / 2.0;
                for i = 1:obj.EuclideanDimensions
                    err = err + abs(midpoint(i) - center(i));
                end
            end
        end

        function runPointInversionBenchmark(obj)
            %RUNPOINTINVERSIONBENCHMARK Spherical inversion (p' = c + r^2 (p - c) / |p - c|^2).
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Spherical inversion (p′ = c + r²(p − c)/|p − c|²)', stats);

            function err = trialFn()
                %TRIALFN One trial of runPointInversionBenchmark: returns its error.
                center = obj.randomPoint();
                rSq = obj.randomSquaredRadius();
                point = obj.randomPoint();
                while C.l2(point - center) < 1e-3
                    point = obj.randomPoint();
                end
                inversion = sp.sphericalInversion(center, rSq);
                inverted = inversion.mapVector(sp.point(point).toVector());
                err = abs(sp.MinkowskiSpaceBase.innerProduct(inverted, inverted)) / C.dot(inverted, inverted);
                offset = point - center;
                expected = center + rSq / C.dot(offset, offset) * offset;
                err = err + obj.relativeError(obj.toEuclidean(inverted), expected);
            end
        end

        function runOriginReflectionBenchmark(obj)
            %RUNORIGINREFLECTIONBENCHMARK Origin reflection (x -> -x).
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Origin reflection (x ↦ -x)', stats);

            function err = trialFn()
                %TRIALFN One trial of runOriginReflectionBenchmark: returns its error.
                reflector = sp.originReflection();
                point1 = obj.randomPoint();
                p = sp.point(point1);
                q = reflector.mapSubspace(p);
                q = q / q.getCgaVectorEoScalar();
                point2 = sp.getCgaEuclideanPart(q).toVector();
                err = C.l2(C.npAdd(point1, point2));
            end
        end

        function runCircularRotationBenchmark(obj)
            %RUNCIRCULARROTATIONBENCHMARK Circular rotation (circle fixed, R(theta)^2 = R(2 theta)).
            if obj.EuclideanDimensions < 3
                return;
            end
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Circular rotation (circle fixed, R(θ)² = R(2θ))', stats);

            function err = trialFn()
                %TRIALFN One trial of runCircularRotationBenchmark: returns its error.
                center = obj.randomPoint();
                radius = sqrt(obj.randomSquaredRadius());
                normal = obj.randomNonZeroVector();
                radians = obj.Random.nextDouble() * pi;
                rotor = sp.circularRotation(center, radius, normal, C.rad(radians));
                rotor2 = sp.circularRotation(center, radius, normal, C.rad(2.0 * radians));
                err = obj.flag(mod(rotor.Count, 2) == 0);
                circlePoint = center + radius * obj.randomUnitOrthogonalTo(normal / C.l2(normal));
                err = err + obj.relativeError(obj.mapPoint(rotor, circlePoint), circlePoint);
                x = sp.point(obj.randomPoint()).toVector();
                twice = obj.toEuclidean(rotor.mapVector(rotor.mapVector(x)));
                err = err + obj.relativeError(twice, obj.toEuclidean(rotor2.mapVector(x)));
            end
        end

        function runScaledRigidBodyMotionBenchmark(obj)
            %RUNSCALEDRIGIDBODYMOTIONBENCHMARK Scaled rigid body motion (x -> s R(x) + t).
            if obj.EuclideanDimensions < 2
                return;
            end
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Scaled rigid body motion (x ↦ sR(x) + t)', stats);

            function err = trialFn()
                %TRIALFN One trial of runScaledRigidBodyMotionBenchmark: returns its error.
                scale = obj.Random.nextDouble() * 2.0 + 0.5;
                translation = obj.randomVector(2.0);
                radians = obj.Random.nextDouble() * pi;
                pivotDistance = 2.0 * obj.Random.nextDouble() - 1.0;
                [a, b] = obj.randomOrthonormalPair();
                rotationPlane = nuga.EuclideanQuadraticSpace.euclidean(obj.EuclideanDimensions).subspace(C.columns(a, b));
                trs = sp.scaledRigidBodyMotion(scale, translation, rotationPlane, pivotDistance, C.rad(radians));
                u = rotationPlane.basisVector(1);
                v = rotationPlane.basisVector(2);
                signedAngle = C.sign(rotationPlane.Weight) * radians;
                pivot = pivotDistance * u;
                x = obj.randomPoint();
                expected = scale * (pivot + obj.rotateInPlane(x - pivot, u, v, signedAngle)) + translation;
                err = obj.relativeError(obj.mapPoint(trs, x), expected);
            end
        end

        function runCircleReflectionBenchmark(obj)
            %RUNCIRCLEREFLECTIONBENCHMARK Circle reflection (involution, circle fixed).
            if obj.EuclideanDimensions < 3
                return;
            end
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Circle reflection (involution, circle fixed)', stats);

            function err = trialFn()
                %TRIALFN One trial of runCircleReflectionBenchmark: returns its error.
                sphereCenter = obj.randomPoint();
                sphereRSq = obj.randomSquaredRadius();
                planeNormal = obj.randomUnitVector();
                planeDist = C.dot(sphereCenter, planeNormal);
                planeBivector = nuga.EuclideanQuadraticSpace.euclidean(obj.EuclideanDimensions).vector(planeNormal).gaUndual();
                reflector = sp.circleReflection(sphereCenter, sphereRSq, planeBivector, planeDist);
                circlePoint = sphereCenter + sqrt(sphereRSq) * obj.randomUnitOrthogonalTo(planeNormal);
                err = obj.relativeError(obj.mapPoint(reflector, circlePoint), circlePoint);
                x = sp.point(obj.randomPoint()).toVector();
                twice = reflector.mapVector(reflector.mapVector(x));
                err = err + obj.relativeError(obj.toEuclidean(twice), obj.toEuclidean(x));
            end
        end

        function runRotationAroundPoint2dBenchmark(obj)
            %RUNROTATIONAROUNDPOINT2DBENCHMARK 2D rotation around a point (point fixed, counter-clockwise).
            if obj.EuclideanDimensions ~= 2
                return;
            end
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('2D rotation around point (point fixed, counter-clockwise)', stats);

            function err = trialFn()
                %TRIALFN One trial of runRotationAroundPoint2dBenchmark: returns its error.
                px = obj.Random.nextDouble() * 5.0;
                py = obj.Random.nextDouble() * 5.0;
                radians = obj.Random.nextDouble() * pi * 2;
                rotor = sp.euclideanRotationAroundPoint2d(C.vecOf(px, py), C.rad(radians));
                err = obj.flag(mod(rotor.Count, 2) == 0);
                p = [px; py];
                err = err + obj.relativeError(obj.mapPoint(rotor, p), p);
                [s, c] = C.sincos(radians);
                err = err + obj.relativeError(obj.mapPoint(rotor, p + obj.unitBasisVector(1)), p + [c; s]);
            end
        end

        function runRotationAroundAxis3dBenchmark(obj)
            %RUNROTATIONAROUNDAXIS3DBENCHMARK 3D rotation around an axis (axis fixed, right-handed).
            if obj.EuclideanDimensions ~= 3
                return;
            end
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('3D rotation around axis (axis fixed, right-handed)', stats);

            function err = trialFn()
                %TRIALFN One trial of runRotationAroundAxis3dBenchmark: returns its error.
                axisPoint = C.vecOf(obj.Random.nextDouble() * 5.0, obj.Random.nextDouble() * 5.0, obj.Random.nextDouble() * 5.0);
                axisDir = C.vecOf(0, 0, 1);
                radians = obj.Random.nextDouble() * pi * 2;
                rotor = sp.euclideanRotationAroundAxis3d(axisPoint, axisDir, C.rad(radians));
                err = obj.flag(mod(rotor.Count, 2) == 0);
                p = obj.coordinates(axisPoint);
                onAxis = p + 2.0 * obj.unitBasisVector(3);
                err = err + obj.relativeError(obj.mapPoint(rotor, onAxis), onAxis);
                [s, c] = C.sincos(radians);
                err = err + obj.relativeError(obj.mapPoint(rotor, p + obj.unitBasisVector(1)), p + [c; s; 0.0]);
            end
        end

        function runRotationFromQuaternionBenchmark(obj)
            %RUNROTATIONFROMQUATERNIONBENCHMARK Rotation from a quaternion vs axis-angle (same map).
            if obj.EuclideanDimensions ~= 3
                return;
            end
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Rotation from quaternion vs axis–angle (same map)', stats);

            function err = trialFn()
                %TRIALFN One trial of runRotationFromQuaternionBenchmark: returns its error.
                axis = obj.randomUnitVector();
                radians = obj.Random.nextDouble() * pi * 2;
                [sinHalf, cosHalf] = C.sincos(0.5 * radians);
                quaternion = C.quat(cosHalf, sinHalf * axis(1), sinHalf * axis(2), sinHalf * axis(3));
                fromQuaternion = sp.euclideanRotationFromQuaternion3d(quaternion);
                fromAxisAngle = sp.euclideanRotationFromAxisAngle3d(C.vecOf(axis(1), axis(2), axis(3)), C.rad(radians));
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
            stats.add(obj.guard(@trialFn));
            obj.printResults('Motor from dual quaternion (rotation exercised)', stats);

            function err = trialFn()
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
            %RUNSCREWMOTIONBENCHMARK Screw motion (even; axis points translated).
            if obj.EuclideanDimensions ~= 3
                return;
            end
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Screw motion (even; axis points translated)', stats);

            function err = trialFn()
                %TRIALFN One trial of runScrewMotionBenchmark: returns its error.
                axisPoint = C.vecOf(obj.Random.nextDouble(), obj.Random.nextDouble(), obj.Random.nextDouble());
                axisDir = C.vecOf(0, 0, 1);
                angle = C.rad(obj.Random.nextDouble() * pi);
                distance = obj.Random.nextDouble() * 2.0;
                screw = sp.screwMotion3d(axisPoint, axisDir, angle, distance);
                err = obj.flag(mod(screw.Count, 2) == 0);
                testPoint = axisPoint + 1.0 * axisDir;
                cgaPoint = sp.point(obj.coordinates(testPoint));
                mapped = nuga.validations.CanonicalCGaAccuracyEvaluator.assignAll(cgaPoint.toVector(), ...
                    screw.mapVector(cgaPoint.toVector()));
                mappedEuclidean = C.subVector(mapped, 1, 3) / (mapped(end) - mapped(end - 1));   % homogeneous weight of the image
                expectedZ = testPoint(3) + distance;
                err = err + abs(mappedEuclidean(1) - testPoint(1));
                err = err + abs(mappedEuclidean(2) - testPoint(2));
                err = err + abs(mappedEuclidean(3) - expectedZ);
            end
        end

        function runLoxodromicTransformationBenchmark(obj)
            %RUNLOXODROMICTRANSFORMATIONBENCHMARK Loxodromic transformation (fixed points, multiplier e^f).
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Loxodromic transformation (fixed points, multiplier e^f)', stats);

            function err = trialFn()
                %TRIALFN One trial of runLoxodromicTransformationBenchmark: returns its error.
                source = obj.randomPoint();
                sink = obj.randomPoint();
                while C.l2(source - sink) < 1e-2
                    sink = obj.randomPoint();
                end
                factor = 2.0 * obj.Random.nextDouble() - 1.0;
                loxodromic = sp.loxodromicTransformation(source, sink, factor);
                err = obj.relativeError(obj.mapPoint(loxodromic, source), source);
                err = err + obj.relativeError(obj.mapPoint(loxodromic, sink), sink);
                x = obj.randomPoint();
                y = obj.mapPoint(loxodromic, x);
                ratioX = C.l2(C.npSub(x, source)) / C.l2(C.npSub(x, sink));
                ratioY = C.l2(C.npSub(y, source)) / C.l2(C.npSub(y, sink));
                err = err + abs(ratioY / ratioX - exp(factor));
            end
        end

        function runTransversionBenchmark(obj)
            %RUNTRANSVERSIONBENCHMARK Transversion (even, special conformal map).
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Transversion (even, special conformal map)', stats);

            function err = trialFn()
                %TRIALFN One trial of runTransversionBenchmark: returns its error.
                v = obj.randomVector(0.2);
                transversor = sp.transversion(v);
                x = obj.randomVector(2.0);
                xSq = C.dot(x, x);
                expected = (x + xSq * v) / (1.0 + 2.0 * C.dot(v, x) + C.dot(v, v) * xSq);
                err = obj.flag(mod(transversor.Count, 2) == 0) + obj.relativeError(obj.mapPoint(transversor, x), expected);
            end
        end

        function runProjectionOnPlaneBenchmark(obj)
            %RUNPROJECTIONONPLANEBENCHMARK Projection onto a plane (foot point).
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Projection onto plane (foot point)', stats);

            function err = trialFn()
                %TRIALFN One trial of runProjectionOnPlaneBenchmark: returns its error.
                normal = obj.randomUnitVector();
                distance = obj.Random.nextDouble() * 3.0;
                x = obj.randomPoint();
                opnsPlane = sp.ipnsHyperPlane(normal, distance).gaUndual();
                foot = obj.toEuclidean(opnsPlane.projectVector(sp.point(x).toVector()));
                expected = x - (C.dot(normal, x) - distance) * normal;
                err = obj.relativeError(foot, expected);
            end
        end

        function runRejectionFromPlaneBenchmark(obj)
            %RUNREJECTIONFROMPLANEBENCHMARK Rejection from a plane (along the plane's dual vector).
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Rejection from plane (along the plane''s dual vector)', stats);

            function err = trialFn()
                %TRIALFN One trial of runRejectionFromPlaneBenchmark: returns its error.
                normal = obj.randomUnitVector();
                distance = obj.Random.nextDouble() * 3.0;
                ipnsPlane = sp.ipnsHyperPlane(normal, distance);
                opnsPlane = ipnsPlane.gaUndual();
                rejected = opnsPlane.rejectVector(sp.point(obj.randomPoint()).toVector());
                err = obj.flag(ipnsPlane.containsVector(rejected));
            end
        end

        function runPointPlaneDistanceBenchmark(obj)
            %RUNPOINTPLANEDISTANCEBENCHMARK Point-to-plane signed distance (X . pi).
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Point-to-plane signed distance (X·π)', stats);

            function err = trialFn()
                %TRIALFN One trial of runPointPlaneDistanceBenchmark: returns its error.
                normal = obj.randomUnitVector();
                distance = obj.Random.nextDouble() * 3.0 + 1.0;
                x = obj.randomPoint();
                plane = sp.ipnsHyperPlane(normal, distance).toVector();
                signedDistance = sp.MinkowskiSpaceBase.innerProduct(sp.point(x).toVector(), plane);
                err = abs(signedDistance - (C.dot(normal, x) - distance));
            end
        end

        function runContractionConsistencyBenchmark(obj)
            %RUNCONTRACTIONCONSISTENCYBENCHMARK Contraction consistency (a _| b, c _| (a ^ b)).
            if obj.EuclideanDimensions < 2
                return;
            end
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Contraction consistency (a⌋b, c⌋(a∧b))', stats);

            function err = trialFn()
                %TRIALFN One trial of runContractionConsistencyBenchmark: returns its error.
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
                err = err + C.l2(C.npSub(contracted.toVector(), expected)) / max(1.0, C.l2(expected));
            end
        end

        function runCircleConstructionBenchmark(obj)
            %RUNCIRCLECONSTRUCTIONBENCHMARK Circle construction (sphere ^ plane, Round).
            if obj.EuclideanDimensions < 3
                return;
            end
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Circle construction (sphere ∧ plane, Round)', stats);

            function err = trialFn()
                %TRIALFN One trial of runCircleConstructionBenchmark: returns its error.
                center = obj.randomPoint();
                rSq = obj.randomSquaredRadius();
                normal = obj.randomUnitVector();
                sphere = sp.ipnsHyperSphere(center, rSq);
                plane = sp.hyperPlaneReflection(normal, C.dot(center, normal));
                planeBlade = sp.MinkowskiSpaceBase.vector(plane.ReflectionVectorsMatrix(:, 1));
                circle = sphere.gaOp(planeBlade);
                err = obj.flag(circle.SubspaceDimensions == 2);
                components = sp.decodeIpnsRound(circle);
                err = err + obj.flag(components.Kind == nuga.geometry.CGaBladeKind.ROUND);
                err = err + abs(components.SquaredRadius - rSq);
                for i = 1:obj.EuclideanDimensions
                    err = err + abs(components.Center(i) - center(i));
                end
            end
        end

        function runPointPairConstructionBenchmark(obj)
            %RUNPOINTPAIRCONSTRUCTIONBENCHMARK Point pair construction (OPNS Round, endpoints).
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Point pair construction (OPNS Round, endpoints)', stats);

            function err = trialFn()
                %TRIALFN One trial of runPointPairConstructionBenchmark: returns its error.
                p1 = obj.randomPoint();
                p2 = obj.randomPoint();
                while C.l2(p1 - p2) < 1e-3
                    p2 = obj.randomPoint();
                end
                cp1 = sp.point(p1);
                cp2 = sp.point(p2);
                opnsPointPair = cp1.gaOp(cp2);
                err = obj.flag(opnsPointPair.SubspaceDimensions == 2);
                components = sp.decodeOpnsRound(opnsPointPair);
                err = err + obj.flag(components.Kind == nuga.geometry.CGaBladeKind.ROUND);
                expectedDistSq = C.dot(p1 - p2, p1 - p2);
                err = err + abs(components.SquaredRadius - expectedDistSq / 4.0);
                [end1, end2] = components.getPointPairEndpoints();
                dist1 = C.l2(C.npSub(end1, p1)) + C.l2(C.npSub(end2, p2));
                dist2 = C.l2(C.npSub(end1, p2)) + C.l2(C.npSub(end2, p1));
                err = err + nuga.validations.CanonicalCGaAccuracyEvaluator.pyMin(dist1, dist2);
            end
        end

        function runLineConstructionBenchmark(obj)
            %RUNLINECONSTRUCTIONBENCHMARK Line construction (grade 3, Flat).
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Line construction (grade 3, Flat)', stats);

            function err = trialFn()
                %TRIALFN One trial of runLineConstructionBenchmark: returns its error.
                point = obj.randomPoint();
                direction = obj.randomUnitVector();
                cgaPoint = sp.point(point);
                euclideanDir = nuga.EuclideanQuadraticSpace.euclidean(obj.EuclideanDimensions).vector(direction);
                cgaDir = sp.euclideanSubspace(euclideanDir);
                line = cgaPoint.gaOp(cgaDir).gaOp(sp.ei());
                err = obj.flag(line.SubspaceDimensions == 3);
                components = sp.decodeOpnsFlat(line);
                err = err + obj.flag(components.Kind == nuga.geometry.CGaBladeKind.FLAT);
            end
        end

        function runPgaTranslationBenchmark(obj)
            %RUNPGATRANSLATIONBENCHMARK PGA translation (even, x -> x + a).
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('PGA translation (even, x ↦ x + a)', stats);

            function err = trialFn()
                %TRIALFN One trial of runPgaTranslationBenchmark: returns its error.
                a = obj.randomVector(2.0);
                translator = sp.pgaTranslation(a);
                x = obj.randomPoint();
                err = obj.flag(mod(translator.Count, 2) == 0) + obj.relativeError(obj.mapPoint(translator, x), x + a);
            end
        end

        function runPgaLineReflectionBenchmark(obj)
            %RUNPGALINEREFLECTIONBENCHMARK PGA line reflection 3D (line points fixed).
            if obj.EuclideanDimensions ~= 3
                return;
            end
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('PGA line reflection 3D (line points fixed)', stats);

            function err = trialFn()
                %TRIALFN One trial of runPgaLineReflectionBenchmark: returns its error.
                pointOnLine = C.vecOf(obj.Random.nextDouble() * 5.0, obj.Random.nextDouble() * 5.0, obj.Random.nextDouble() * 5.0);
                lineDir = C.vecOf(0, 0, 1);
                lineReflector = sp.pgaLineReflection3d(pointOnLine, lineDir);
                testPoint = pointOnLine + 2.0 * lineDir;
                cgaPoint = sp.point(obj.coordinates(testPoint));
                mapped = nuga.validations.CanonicalCGaAccuracyEvaluator.assignAll(cgaPoint.toVector(), ...
                    lineReflector.mapVector(cgaPoint.toVector()));
                mappedEuclidean = C.subVector(mapped, 1, 3) / (mapped(end) - mapped(end - 1));   % homogeneous weight of the image
                err = abs(mappedEuclidean(1) - testPoint(1)) + abs(mappedEuclidean(2) - testPoint(2)) ...
                    + abs(mappedEuclidean(3) - testPoint(3));
            end
        end

        function runPgaGlideReflectionBenchmark(obj)
            %RUNPGAGLIDEREFLECTIONBENCHMARK PGA glide reflection (reflect + parallel translation).
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('PGA glide reflection (reflect + parallel translation)', stats);

            function err = trialFn()
                %TRIALFN One trial of runPgaGlideReflectionBenchmark: returns its error.
                normal = obj.randomUnitVector();
                distance = obj.Random.nextDouble() * 3.0;
                translation = 2.0 * obj.randomUnitOrthogonalTo(normal);
                translation = translation * obj.Random.nextDouble();
                glide = sp.pgaGlideReflection(normal, distance, translation);
                x = obj.randomPoint();
                expected = x - 2.0 * (C.dot(normal, x) - distance) * normal + translation;
                err = obj.relativeError(obj.mapPoint(glide, x), expected);
            end
        end

        function runPgaMotorToAlignPlanesBenchmark(obj)
            %RUNPGAMOTORTOALIGNPLANESBENCHMARK PGA motor aligning planes (A -> B, oriented; every 10th trial B = -A).
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1)
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('PGA motor aligning planes (A ↦ B, oriented)', stats);

            function err = trialFn()
                %TRIALFN One trial of runPgaMotorToAlignPlanesBenchmark: returns its error.
                normalA = obj.randomUnitVector();
                distA = obj.Random.nextDouble() * 3.0;
                if mod(trial, 10) == 0
                    normalB = -normalA;
                else
                    normalB = obj.randomUnitVector();
                end
                distB = obj.Random.nextDouble() * 3.0;
                motor = sp.pgaMotorToAlignPlanes(normalA, distA, normalB, distB);
                err = obj.flag(mod(motor.Count, 2) == 0);
                image = motor.mapVector(sp.ipnsHyperPlane(normalA, distA).toVector());
                image = image / C.l2(C.subVector(image, 1, obj.EuclideanDimensions));
                err = err + obj.relativeError(image, sp.ipnsHyperPlane(normalB, distB).toVector());
            end
        end

        function runPgaScrewMotionBenchmark(obj)
            %RUNPGASCREWMOTIONBENCHMARK PGA screw motion 3D (even; axis points translated).
            if obj.EuclideanDimensions ~= 3
                return;
            end
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('PGA screw motion 3D (even; axis points translated)', stats);

            function err = trialFn()
                %TRIALFN One trial of runPgaScrewMotionBenchmark: returns its error.
                axisPoint = C.vecOf(obj.Random.nextDouble() * 5.0, obj.Random.nextDouble() * 5.0, obj.Random.nextDouble() * 5.0);
                axisDir = C.vecOf(0, 0, 1);
                angle = C.rad(obj.Random.nextDouble() * pi);
                distance = obj.Random.nextDouble() * 2.0;
                screw = sp.pgaScrewMotion3d(axisPoint, axisDir, angle, distance);
                err = obj.flag(mod(screw.Count, 2) == 0);
                testPoint = axisPoint + 1.0 * axisDir;
                cgaPoint = sp.point(obj.coordinates(testPoint));
                mapped = nuga.validations.CanonicalCGaAccuracyEvaluator.assignAll(cgaPoint.toVector(), ...
                    screw.mapVector(cgaPoint.toVector()));
                mappedEuclidean = C.subVector(mapped, 1, 3) / (mapped(end) - mapped(end - 1));   % homogeneous weight of the image
                expectedZ = testPoint(3) + distance;
                err = err + abs(mappedEuclidean(1) - testPoint(1));
                err = err + abs(mappedEuclidean(2) - testPoint(2));
                err = err + abs(mappedEuclidean(3) - expectedZ);
            end
        end

        function runPgaRotationAroundAxis3dBenchmark(obj)
            %RUNPGAROTATIONAROUNDAXIS3DBENCHMARK PGA rotation around an axis 3D (even; axis points fixed).
            if obj.EuclideanDimensions ~= 3
                return;
            end
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('PGA rotation around axis 3D (even; axis points fixed)', stats);

            function err = trialFn()
                %TRIALFN One trial of runPgaRotationAroundAxis3dBenchmark: returns its error.
                axisPoint = C.vecOf(obj.Random.nextDouble() * 5.0, obj.Random.nextDouble() * 5.0, obj.Random.nextDouble() * 5.0);
                axisDir = C.vecOf(0, 0, 1);
                angle = C.rad(obj.Random.nextDouble() * pi);
                rotor = sp.pgaEuclideanRotationAroundAxis3d(axisPoint, axisDir, angle);
                err = obj.flag(mod(rotor.Count, 2) == 0);
                testPoint = axisPoint + 2.0 * axisDir;
                cgaPoint = sp.point(obj.coordinates(testPoint));
                mapped = nuga.validations.CanonicalCGaAccuracyEvaluator.assignAll(cgaPoint.toVector(), ...
                    rotor.mapVector(cgaPoint.toVector()));
                mappedEuclidean = C.subVector(mapped, 1, 3) / (mapped(end) - mapped(end - 1));   % homogeneous weight of the image
                err = err + abs(mappedEuclidean(1) - testPoint(1));
                err = err + abs(mappedEuclidean(2) - testPoint(2));
                err = err + abs(mappedEuclidean(3) - testPoint(3));
            end
        end

        function runPgaMotorFromDualQuaternionBenchmark(obj)
            %RUNPGAMOTORFROMDUALQUATERNIONBENCHMARK PGA motor from a dual quaternion (origin -> (1, 2, 3); one trial).
            if obj.EuclideanDimensions ~= 3
                return;
            end
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(1);
            stats.add(obj.guard(@trialFn));
            obj.printResults('PGA motor from dual quaternion (origin ↦ (1, 2, 3))', stats);

            function err = trialFn()
                %TRIALFN One trial of runPgaMotorFromDualQuaternionBenchmark: returns its error.
                rotation = C.normalized(C.quat(1, 0, 0, 0));
                translation = C.vecOf(1, 2, 3);
                dualQuaternion = nuga.geometry.DualQuaternion.fromTranslationRotation(translation, rotation);
                motor = sp.pgaMotorFromDualQuaternion3d(dualQuaternion);
                point = [0.0; 0.0; 0.0];
                cgaPoint = sp.point(point);
                mapped = nuga.validations.CanonicalCGaAccuracyEvaluator.assignAll(cgaPoint.toVector(), ...
                    motor.mapVector(cgaPoint.toVector()));
                conformalDim = sp.MinkowskiSpaceBase.Dimensions;
                eoScalar = mapped(conformalDim) - mapped(conformalDim - 1);
                mappedEuclidean = C.subVector(mapped, 1, 3) / eoScalar;
                err = abs(mappedEuclidean(1) - 1.0) + abs(mappedEuclidean(2) - 2.0) + abs(mappedEuclidean(3) - 3.0);
            end
        end

        function runDecoderKindConsistencyBenchmark(obj)
            %RUNDECODERKINDCONSISTENCYBENCHMARK Decoder kind consistency (predicates, IPNS vs OPNS).
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Decoder kind consistency (predicates, IPNS vs OPNS)', stats);

            function err = trialFn()
                %TRIALFN One trial of runDecoderKindConsistencyBenchmark: returns its error.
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
            %RUNDECODEENCODESYMMETRYBENCHMARK Decode / encode symmetry (kind, radius, centre, proportionality).
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Decode / encode symmetry (kind, radius, center, proportionality)', stats);

            function err = trialFn()
                %TRIALFN One trial of runDecodeEncodeSymmetryBenchmark: returns its error.
                ipnsSphere = sp.ipnsHyperSphere(obj.randomPoint(), obj.randomSquaredRadius());
                components = sp.decodeIpnsHyperSphere(ipnsSphere);
                reconstructed = components.getIpnsRoundBlade();
                reComponents = sp.decodeIpnsRound(reconstructed);
                err = obj.flag(reComponents.Kind == components.Kind);
                err = err + abs(reComponents.SquaredRadius - components.SquaredRadius);
                for i = 1:obj.EuclideanDimensions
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
            %RUNHYPERSPHEREVSROUNDDECODERBENCHMARK Hypersphere decoder vs round decoder (agree, attitude included).
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Hypersphere decoder vs round decoder (agree, attitude included)', stats);

            function err = trialFn()
                %TRIALFN One trial of runHyperSphereVsRoundDecoderBenchmark: returns its error.
                sphere = sp.ipnsHyperSphere(obj.randomPoint(), obj.randomSquaredRadius());
                hyperSphereComponents = sp.decodeIpnsHyperSphere(sphere);
                roundComponents = sp.decodeIpnsRound(sphere);
                err = obj.flag(hyperSphereComponents.Kind == roundComponents.Kind);
                err = err + abs(hyperSphereComponents.SquaredRadius - roundComponents.SquaredRadius);
                err = err + obj.relativeError(hyperSphereComponents.Center, roundComponents.Center);
                err = err + obj.flag(hyperSphereComponents.getVgaAttitude().isSameSubspace(roundComponents.getVgaAttitude()));
            end
        end

        function runRepresentationClassificationBenchmark(obj)
            %RUNREPRESENTATIONCLASSIFICATIONBENCHMARK Representation-specific classification (OPNS vs IPNS predicates).
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Representation-specific classification (OPNS vs IPNS predicates)', stats);

            function err = trialFn()
                %TRIALFN One trial of runRepresentationClassificationBenchmark: returns its error.
                center = obj.randomPoint();
                rSq = obj.randomSquaredRadius();
                flatAttitude = obj.randomAttitude(obj.randomFlatGrade());
                roundAttitude = obj.randomAttitude(obj.randomRoundGrade());
                err = 0.0;
                opnsFlat = sp.opnsFlat(center, flatAttitude);
                err = err + obj.flag(sp.isOpnsFlat(opnsFlat)) + obj.flag(~sp.isIpnsFlat(opnsFlat));
                err = err + obj.flag(sp.getOpnsBladeKind(opnsFlat) == obj.KIND_FLAT);
                ipnsFlat = sp.ipnsFlat(center, flatAttitude);
                err = err + obj.flag(sp.isIpnsFlat(ipnsFlat)) + obj.flag(~sp.isOpnsFlat(ipnsFlat));
                err = err + obj.flag(sp.getIpnsBladeKind(ipnsFlat) == obj.KIND_FLAT);
                err = err + obj.flag(sp.isOpnsDirection(sp.opnsDirection(flatAttitude)));
                err = err + obj.flag(sp.isIpnsDirection(sp.ipnsDirection(flatAttitude)));
                opnsTangent = sp.opnsTangent(center, roundAttitude);
                err = err + obj.flag(sp.isOpnsTangent(opnsTangent)) + obj.flag(~sp.isRound(opnsTangent));
                err = err + obj.flag(sp.getOpnsBladeKind(opnsTangent) == obj.KIND_TANGENT);
                ipnsTangent = sp.ipnsTangent(center, roundAttitude);
                err = err + obj.flag(sp.isIpnsTangent(ipnsTangent));
                err = err + obj.flag(sp.getIpnsBladeKind(ipnsTangent) == obj.KIND_TANGENT);
                opnsRound = sp.opnsRound(center, roundAttitude, rSq);
                err = err + obj.flag(sp.isOpnsRound(opnsRound)) + obj.flag(~sp.isTangent(opnsRound));
                err = err + obj.flag(sp.getOpnsBladeKind(opnsRound) == obj.KIND_ROUND);
                ipnsRound = sp.ipnsRound(center, roundAttitude, -rSq);
                err = err + obj.flag(sp.isIpnsRound(ipnsRound));
                err = err + obj.flag(sp.getIpnsBladeKind(ipnsRound) == obj.KIND_ROUND);
                ipnsPlane = sp.ipnsHyperPlane(obj.randomUnitVector(), obj.Random.nextDouble() * 3.0);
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
            %RUNDUALITYCONSISTENCYBENCHMARK OPNS / IPNS duality (Decode(X) = Decode(X*)).
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('OPNS / IPNS duality (Decode(X) = Decode(X*))', stats);

            function err = trialFn()
                %TRIALFN One trial of runDualityConsistencyBenchmark: returns its error.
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
                    if opns.Kind ~= obj.KIND_DIRECTION
                        err = err + obj.relativeError(ipns.Center, opns.Center);
                    end
                end
            end
        end

        function runScaleInvarianceBenchmark(obj)
            %RUNSCALEINVARIANCEBENCHMARK Weight covariance (Decode(s X): same geometry, attitude times s).
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Weight covariance (Decode(sX): same geometry, attitude × s)', stats);

            function err = trialFn()
                %TRIALFN One trial of runScaleInvarianceBenchmark: returns its error.
                center = obj.randomPoint();
                rSq = obj.randomSquaredRadius();
                flatAttitude = obj.randomAttitude(obj.randomFlatGrade());
                roundAttitude = obj.randomAttitude(obj.randomRoundGrade());
                magnitude = 10.0 ^ (6.0 * obj.Random.nextDouble() - 3.0);
                if obj.Random.nextDouble() < 0.5
                    sgn = -1.0;
                else
                    sgn = 1.0;
                end
                s = magnitude * sgn;
                flatFoot = center - flatAttitude.projectVector(center);
                err = 0.0;
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsDirection(flatAttitude).times(s)), obj.KIND_DIRECTION, flatAttitude.times(s), [], 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsDirection(flatAttitude).times(s)), obj.KIND_DIRECTION, flatAttitude.times(s), [], 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsFlat(center, flatAttitude).times(s)), obj.KIND_FLAT, flatAttitude.times(s), flatFoot, 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsFlat(center, flatAttitude).times(s)), obj.KIND_FLAT, flatAttitude.times(s), flatFoot, 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsTangent(center, roundAttitude).times(s)), obj.KIND_TANGENT, roundAttitude.times(s), center, 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsTangent(center, roundAttitude).times(s)), obj.KIND_TANGENT, roundAttitude.times(s), center, 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsRound(center, roundAttitude, rSq).times(s)), obj.KIND_ROUND, roundAttitude.times(s), center, rSq);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsRound(center, roundAttitude, rSq).times(s)), obj.KIND_ROUND, roundAttitude.times(s), center, rSq);
            end
        end

        function runWeightAndNormalizationBenchmark(obj)
            %RUNWEIGHTANDNORMALIZATIONBENCHMARK Blade weights and Normalize* (weight |E|, then 1; geometry kept).
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Blade weights and Normalize* (weight |E|, then 1; geometry kept)', stats);

            function err = trialFn()
                %TRIALFN One trial of runWeightAndNormalizationBenchmark: returns its error.
                center = obj.randomPoint();
                rSq = obj.randomSquaredRadius();
                flatAttitude = obj.randomAttitude(obj.randomFlatGrade());
                roundAttitude = obj.randomAttitude(obj.randomRoundGrade());
                opnsBlades = {{sp.opnsDirection(flatAttitude), flatAttitude.magnitude()}, ...
                    {sp.opnsFlat(center, flatAttitude), flatAttitude.magnitude()}, ...
                    {sp.opnsTangent(center, roundAttitude), roundAttitude.magnitude()}, ...
                    {sp.opnsRound(center, roundAttitude, rSq), roundAttitude.magnitude()}};
                ipnsBlades = {{sp.ipnsDirection(flatAttitude), flatAttitude.magnitude()}, ...
                    {sp.ipnsFlat(center, flatAttitude), flatAttitude.magnitude()}, ...
                    {sp.ipnsTangent(center, roundAttitude), roundAttitude.magnitude()}, ...
                    {sp.ipnsRound(center, roundAttitude, rSq), roundAttitude.magnitude()}};
                err = 0.0;
                for t = 1:numel(opnsBlades)
                    [blade, weight] = opnsBlades{t}{:};
                    err = err + obj.scalarError(sp.decodeOpnsBladeWeight(blade), weight);
                    err = err + obj.scalarError(sp.decodeBladeWeight(blade), weight);
                    normalizedBlade = sp.normalizeOpnsBlade(blade);
                    err = err + obj.scalarError(sp.decodeOpnsBladeWeight(normalizedBlade), 1.0);
                    err = err + obj.scalarError(sp.decodeBladeWeight(sp.normalizeBlade(blade)), 1.0);
                    before = sp.decodeOpnsBlade(blade);
                    after = sp.decodeOpnsBlade(normalizedBlade);
                    err = err + obj.scalarError(after.SquaredRadius, before.SquaredRadius);
                    if before.Kind ~= obj.KIND_DIRECTION
                        err = err + obj.relativeError(after.Center, before.Center);
                    end
                end
                for t = 1:numel(ipnsBlades)
                    [blade, weight] = ipnsBlades{t}{:};
                    err = err + obj.scalarError(sp.decodeIpnsBladeWeight(blade), weight);
                    normalizedBlade = sp.normalizeIpnsBlade(blade);
                    err = err + obj.scalarError(sp.decodeIpnsBladeWeight(normalizedBlade), 1.0);
                    before = sp.decodeIpnsBlade(blade);
                    after = sp.decodeIpnsBlade(normalizedBlade);
                    err = err + obj.scalarError(after.SquaredRadius, before.SquaredRadius);
                    if before.Kind ~= obj.KIND_DIRECTION
                        err = err + obj.relativeError(after.Center, before.Center);
                    end
                end
            end
        end

        function runBladeConversionBenchmark(obj)
            %RUNBLADECONVERSIONBENCHMARK Blade conversions (direction / flat / tangent / round, OPNS and IPNS).
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Blade conversions (direction / flat / tangent / round, OPNS & IPNS)', stats);

            function err = trialFn()
                %TRIALFN One trial of runBladeConversionBenchmark: returns its error.
                c = obj.randomPoint();
                rSq = obj.randomSquaredRadius();
                e = obj.randomAttitude(obj.randomFlatGrade());
                foot = c - e.projectVector(c);
                err = 0.0;
                oDir = sp.opnsDirection(e);
                oFlat = sp.opnsFlat(c, e);
                oTan = sp.opnsTangent(c, e);
                oRound = sp.opnsRound(c, e, rSq);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsDirectionToFlat(oDir, c)), obj.KIND_FLAT, e, foot, 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsDirectionToTangent(oDir, c)), obj.KIND_TANGENT, e, c, 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsDirectionToRound(oDir, c, rSq)), obj.KIND_ROUND, e, c, rSq);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsFlatToDirection(oFlat)), obj.KIND_DIRECTION, e, [], 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsFlatToTangent(oFlat)), obj.KIND_TANGENT, e, foot, 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsFlatToRound(oFlat, rSq)), obj.KIND_ROUND, e, foot, rSq);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsTangentToDirection(oTan)), obj.KIND_DIRECTION, e, [], 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsTangentToFlat(oTan)), obj.KIND_FLAT, e, foot, 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsTangentToRound(oTan, rSq)), obj.KIND_ROUND, e, c, rSq);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsRoundToDirection(oRound)), obj.KIND_DIRECTION, e, [], 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsRoundToFlat(oRound)), obj.KIND_FLAT, e, foot, 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(sp.opnsRoundToTangent(oRound)), obj.KIND_TANGENT, e, c, 0.0);
                iDir = sp.ipnsDirection(e);
                iFlat = sp.ipnsFlat(c, e);
                iTan = sp.ipnsTangent(c, e);
                iRound = sp.ipnsRound(c, e, rSq);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsDirectionToFlat(iDir, c)), obj.KIND_FLAT, e, foot, 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsDirectionToTangent(iDir, c)), obj.KIND_TANGENT, e, c, 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsDirectionToRound(iDir, c, rSq)), obj.KIND_ROUND, e, c, rSq);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsFlatToDirection(iFlat)), obj.KIND_DIRECTION, e, [], 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsFlatToTangent(iFlat)), obj.KIND_TANGENT, e, foot, 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsFlatToRound(iFlat, rSq)), obj.KIND_ROUND, e, foot, rSq);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsTangentToDirection(iTan)), obj.KIND_DIRECTION, e, [], 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsTangentToFlat(iTan)), obj.KIND_FLAT, e, foot, 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsTangentToRound(iTan, rSq)), obj.KIND_ROUND, e, c, rSq);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsRoundToDirection(iRound)), obj.KIND_DIRECTION, e, [], 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsRoundToFlat(iRound)), obj.KIND_FLAT, e, foot, 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(sp.ipnsRoundToTangent(iRound)), obj.KIND_TANGENT, e, c, 0.0);
            end
        end

        function runConstructionFromPointsBenchmark(obj)
            %RUNCONSTRUCTIONFROMPOINTSBENCHMARK Construction from points (rounds, flats, IpnsFlat(delta, normal)).
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Construction from points (rounds, flats, IpnsFlat(δ, normal))', stats);

            function err = trialFn()
                %TRIALFN One trial of runConstructionFromPointsBenchmark: returns its error.
                n = obj.EuclideanDimensions;
                euclidean = sp.EuclideanSpaceBase;
                err = 0.0;
                kRound = obj.randomRoundGrade();
                qRound = obj.randomOrthonormalBasis(kRound);
                c = obj.randomPoint();
                radius = sqrt(obj.randomSquaredRadius());
                roundPoints = zeros(n, kRound + 1);
                for i = 0:kRound
                    if kRound == 1
                        if i == 0
                            y = C.vdense(1, 1.0);
                        else
                            y = C.vdense(1, -1.0);
                        end
                    else
                        y = obj.randomUnitVectorK(kRound);
                    end
                    roundPoints(:, i + 1) = c + radius * (qRound * y);
                end
                roundList = num2cell(roundPoints, 1);
                opnsReal = sp.opnsRealRound(euclidean, roundList{:});
                if sp.getBladeKind(opnsReal) ~= obj.KIND_ROUND
                    err = obj.FAILURE_SCORE;
                    return;
                end
                opnsRealComponents = sp.decodeOpnsBlade(opnsReal);
                err = err + obj.relativeError(opnsRealComponents.Center, c);
                err = err + obj.scalarError(opnsRealComponents.SquaredRadius, radius * radius);
                err = err + obj.subspaceError(opnsRealComponents.getVgaAttitude(), qRound);
                for i = 1:numel(roundList)
                    err = err + obj.flag(sp.opnsRoundContainsPoint(opnsReal, roundList{i}));
                end
                opnsImaginary = sp.opnsImaginaryRound(euclidean, roundList{:});
                if sp.getBladeKind(opnsImaginary) ~= obj.KIND_ROUND
                    err = obj.FAILURE_SCORE;
                    return;
                end
                opnsImaginaryComponents = sp.decodeOpnsBlade(opnsImaginary);
                err = err + obj.relativeError(opnsImaginaryComponents.Center, c);
                err = err + obj.scalarError(opnsImaginaryComponents.SquaredRadius, -radius * radius);
                ipnsReal = sp.ipnsRealRound(euclidean, roundList{:});
                if sp.getBladeKind(ipnsReal) ~= obj.KIND_ROUND
                    err = obj.FAILURE_SCORE;
                    return;
                end
                ipnsRealComponents = sp.decodeIpnsBlade(ipnsReal);
                err = err + obj.relativeError(ipnsRealComponents.Center, c);
                err = err + obj.scalarError(ipnsRealComponents.SquaredRadius, radius * radius);
                err = err + obj.subspaceError(ipnsRealComponents.getVgaAttitude(), qRound);
                for i = 1:numel(roundList)
                    err = err + obj.flag(sp.ipnsRoundContainsPoint(ipnsReal, roundList{i}));
                end
                ipnsImaginary = sp.ipnsImaginaryRound(euclidean, roundList{:});
                if sp.getBladeKind(ipnsImaginary) ~= obj.KIND_ROUND
                    err = obj.FAILURE_SCORE;
                    return;
                end
                ipnsImaginaryComponents = sp.decodeIpnsBlade(ipnsImaginary);
                err = err + obj.relativeError(ipnsImaginaryComponents.Center, c);
                err = err + obj.scalarError(ipnsImaginaryComponents.SquaredRadius, -radius * radius);
                kFlat = obj.randomFlatGrade();
                qFlat = obj.randomOrthonormalBasis(kFlat);
                flatPoint = obj.randomPoint();
                foot = obj.footPoint(qFlat, flatPoint);
                flatList = num2cell(obj.affinelyIndependentPoints(flatPoint, qFlat), 1);
                opnsFlat = sp.opnsFlatFromPoints(euclidean, flatList{:});
                if ~sp.isOpnsFlat(opnsFlat)
                    err = obj.FAILURE_SCORE;
                    return;
                end
                opnsFlatComponents = sp.decodeOpnsBlade(opnsFlat);
                err = err + obj.relativeError(opnsFlatComponents.Center, foot);
                err = err + obj.subspaceError(opnsFlatComponents.getVgaAttitude(), qFlat);
                for i = 1:numel(flatList)
                    err = err + obj.flag(sp.opnsFlatContainsPoint(opnsFlat, flatList{i}));
                end
                ipnsFlat = sp.ipnsFlatFromPoints(euclidean, flatList{:});
                if ~sp.isIpnsFlat(ipnsFlat)
                    err = obj.FAILURE_SCORE;
                    return;
                end
                ipnsFlatComponents = sp.decodeIpnsBlade(ipnsFlat);
                err = err + obj.relativeError(ipnsFlatComponents.Center, foot);
                err = err + obj.subspaceError(ipnsFlatComponents.getVgaAttitude(), qFlat);
                for i = 1:numel(flatList)
                    err = err + obj.flag(sp.ipnsFlatContainsPoint(ipnsFlat, flatList{i}));
                end
                m = 1 + obj.Random.next(n - 1);
                qNormal = obj.randomOrthonormalBasis(m);
                delta = 6.0 * obj.Random.nextDouble() - 3.0;
                normal = euclidean.subspace(qNormal, 1.0, true);
                byDistanceBlade = sp.ipnsFlatFromNormal(delta, normal);
                if ~sp.isIpnsFlat(byDistanceBlade)
                    err = obj.FAILURE_SCORE;
                    return;
                end
                byDistance = sp.decodeIpnsBlade(byDistanceBlade);
                err = err + obj.relativeError(byDistance.Center, delta * qNormal(:, 1));
                attitude = byDistance.getVgaAttitude();
                err = err + obj.flag(attitude.SubspaceDimensions == n - m);
                if attitude.SubspaceDimensions > 0
                    err = err + C.fro(qNormal.' * attitude.BasisMatrix);
                end
            end
        end

        function runContainmentAndDistanceBenchmark(obj)
            %RUNCONTAINMENTANDDISTANCEBENCHMARK Containment and point distances (rounds, flats, tangents).
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Containment and point distances (rounds, flats, tangents)', stats);

            function err = trialFn()
                %TRIALFN One trial of runContainmentAndDistanceBenchmark: returns its error.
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
                err = err + obj.flag(sp.opnsRoundContainsPoint(opnsRound, onRound)) + obj.flag(~sp.opnsRoundContainsPoint(opnsRound, x));
                err = err + obj.flag(sp.ipnsRoundContainsPoint(ipnsRound, onRound)) + obj.flag(~sp.ipnsRoundContainsPoint(ipnsRound, x));
                err = err + obj.scalarError(sp.opnsRoundDistanceToPoint(opnsRound, x), roundDistance);
                err = err + obj.scalarError(sp.ipnsRoundDistanceToPoint(ipnsRound, x), roundDistance);
                err = err + sp.opnsRoundDistanceToPoint(opnsRound, onRound) + sp.ipnsRoundDistanceToPoint(ipnsRound, onRound);
                kFlat = obj.randomFlatGrade();
                qFlat = obj.randomOrthonormalBasis(kFlat);
                flatAttitude = sp.EuclideanSpaceBase.subspace(qFlat, 1.0, true);
                opnsFlat = sp.opnsFlat(c, flatAttitude);
                ipnsFlat = sp.ipnsFlat(c, flatAttitude);
                onFlat = c + qFlat * obj.Random.getMathNetRealVector(kFlat, 5.0);
                offset = x - c;
                flatDistance = C.l2(offset - obj.projectOnto(qFlat, offset));
                err = err + obj.flag(sp.opnsFlatContainsPoint(opnsFlat, onFlat)) + obj.flag(~sp.opnsFlatContainsPoint(opnsFlat, x));
                err = err + obj.flag(sp.ipnsFlatContainsPoint(ipnsFlat, onFlat)) + obj.flag(~sp.ipnsFlatContainsPoint(ipnsFlat, x));
                err = err + obj.scalarError(sp.opnsFlatDistanceToPoint(opnsFlat, x), flatDistance);
                err = err + obj.scalarError(sp.ipnsFlatDistanceToPoint(ipnsFlat, x), flatDistance);
                tangentAttitude = obj.randomAttitude(obj.randomRoundGrade());
                tangentDistance = C.l2(x - c);
                err = err + obj.scalarError(sp.opnsTangentDistanceToPoint(sp.opnsTangent(c, tangentAttitude), x), tangentDistance);
                err = err + obj.scalarError(sp.ipnsTangentDistanceToPoint(sp.ipnsTangent(c, tangentAttitude), x), tangentDistance);
            end
        end

        function runRigidMotionCovarianceBenchmark(obj)
            %RUNRIGIDMOTIONCOVARIANCEBENCHMARK Rigid-motion covariance (Decode(M X) = M(Decode X), oriented).
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Rigid-motion covariance (Decode(M X) = M(Decode X), oriented)', stats);

            function err = trialFn()
                %TRIALFN One trial of runRigidMotionCovarianceBenchmark: returns its error.
                translation = obj.randomVector(2.0);
                radians = obj.Random.nextDouble() * pi;
                pivotDistance = 2.0 * obj.Random.nextDouble() - 1.0;
                [a, b] = obj.randomOrthonormalPair();
                plane = sp.EuclideanSpaceBase.subspace(C.columns(a, b));
                motion = sp.scaledRigidBodyMotion(1.0, translation, plane, pivotDistance, C.rad(radians));
                u = plane.basisVector(1);
                v = plane.basisVector(2);
                signedAngle = C.sign(plane.Weight) * radians;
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
                err = err + obj.componentsError(sp.decodeOpnsBlade(motion.mapSubspace(sp.opnsDirection(flatAttitude))), obj.KIND_DIRECTION, movedFlatAttitude, [], 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(motion.mapSubspace(sp.ipnsDirection(flatAttitude))), obj.KIND_DIRECTION, movedFlatAttitude, [], 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(motion.mapSubspace(sp.opnsFlat(c, flatAttitude))), obj.KIND_FLAT, movedFlatAttitude, movedFoot, 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(motion.mapSubspace(sp.ipnsFlat(c, flatAttitude))), obj.KIND_FLAT, movedFlatAttitude, movedFoot, 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(motion.mapSubspace(sp.opnsTangent(c, roundAttitude))), obj.KIND_TANGENT, movedRoundAttitude, movedCenter, 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(motion.mapSubspace(sp.ipnsTangent(c, roundAttitude))), obj.KIND_TANGENT, movedRoundAttitude, movedCenter, 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(motion.mapSubspace(sp.opnsRound(c, roundAttitude, rSq))), obj.KIND_ROUND, movedRoundAttitude, movedCenter, rSq);
                err = err + obj.componentsError(sp.decodeIpnsBlade(motion.mapSubspace(sp.ipnsRound(c, roundAttitude, rSq))), obj.KIND_ROUND, movedRoundAttitude, movedCenter, rSq);
            end
        end

        function runSimilitudeCovarianceBenchmark(obj)
            %RUNSIMILITUDECOVARIANCEBENCHMARK Similitude covariance (centre s R(c) + t, radius^2 s^2 rho^2, carrier R(E)).
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Similitude covariance (center sR(c)+t, radius² s²ρ², carrier R(E))', stats);

            function err = trialFn()
                %TRIALFN One trial of runSimilitudeCovarianceBenchmark: returns its error.
                scale = obj.Random.nextDouble() * 2.0 + 0.5;
                translation = obj.randomVector(2.0);
                radians = obj.Random.nextDouble() * pi;
                [a, b] = obj.randomOrthonormalPair();
                plane = sp.EuclideanSpaceBase.subspace(C.columns(a, b));
                similitude = sp.scaledRigidBodyMotion(scale, translation, plane, 0.0, C.rad(radians));
                u = plane.basisVector(1);
                v = plane.basisVector(2);
                signedAngle = C.sign(plane.Weight) * radians;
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
                list = {sp.decodeOpnsBlade(similitude.mapSubspace(sp.opnsRound(c, roundAttitude, rSq))), ...
                    sp.decodeIpnsBlade(similitude.mapSubspace(sp.ipnsRound(c, roundAttitude, rSq)))};
                for t = 1:numel(list)
                    components = list{t};
                    err = err + obj.flag(components.Kind == obj.KIND_ROUND);
                    err = err + obj.relativeError(components.Center, movedCenter);
                    err = err + obj.scalarError(components.SquaredRadius, scale * scale * rSq);
                    err = err + obj.subspaceError(components.getVgaAttitude(), movedRoundBasis);
                end
                list = {sp.decodeOpnsBlade(similitude.mapSubspace(sp.opnsFlat(c, flatAttitude))), ...
                    sp.decodeIpnsBlade(similitude.mapSubspace(sp.ipnsFlat(c, flatAttitude)))};
                for t = 1:numel(list)
                    components = list{t};
                    err = err + obj.flag(components.Kind == obj.KIND_FLAT);
                    err = err + obj.relativeError(components.Center, movedFoot);
                    err = err + obj.subspaceError(components.getVgaAttitude(), movedFlatBasis);
                end
                list = {sp.decodeOpnsBlade(similitude.mapSubspace(sp.opnsTangent(c, roundAttitude))), ...
                    sp.decodeIpnsBlade(similitude.mapSubspace(sp.ipnsTangent(c, roundAttitude)))};
                for t = 1:numel(list)
                    components = list{t};
                    err = err + obj.flag(components.Kind == obj.KIND_TANGENT);
                    err = err + obj.relativeError(components.Center, movedCenter);
                    err = err + obj.subspaceError(components.getVgaAttitude(), movedRoundBasis);
                end
            end
        end

        function runBladeComponentsReencodeBenchmark(obj)
            %RUNBLADECOMPONENTSREENCODEBENCHMARK CGaBladeComponents (re-encode, normal/attitude duality, Normalize, IsSameAs).
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('CGaBladeComponents (re-encode, normal/attitude duality, Normalize, IsSameAs)', stats);

            function err = trialFn()
                %TRIALFN One trial of runBladeComponentsReencodeBenchmark: returns its error.
                c = obj.randomPoint();
                rSq = obj.randomSquaredRadius();
                flatAttitude = obj.randomAttitude(obj.randomFlatGrade());
                roundAttitude = obj.randomAttitude(obj.randomRoundGrade());
                direction = sp.decodeOpnsBlade(sp.opnsDirection(flatAttitude));
                flat = sp.decodeOpnsBlade(sp.opnsFlat(c, flatAttitude));
                tangent = sp.decodeOpnsBlade(sp.opnsTangent(c, roundAttitude));
                roundC = sp.decodeOpnsBlade(sp.opnsRound(c, roundAttitude, rSq));
                err = 0.0;
                err = err + obj.componentsError(sp.decodeOpnsBlade(direction.getOpnsDirectionBlade()), obj.KIND_DIRECTION, flatAttitude, [], 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(direction.getIpnsDirectionBlade()), obj.KIND_DIRECTION, flatAttitude, [], 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(flat.getOpnsFlatBlade()), obj.KIND_FLAT, flatAttitude, flat.Center, 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(flat.getIpnsFlatBlade()), obj.KIND_FLAT, flatAttitude, flat.Center, 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(tangent.getOpnsTangentBlade()), obj.KIND_TANGENT, roundAttitude, c, 0.0);
                err = err + obj.componentsError(sp.decodeIpnsBlade(tangent.getIpnsTangentBlade()), obj.KIND_TANGENT, roundAttitude, c, 0.0);
                err = err + obj.componentsError(sp.decodeOpnsBlade(roundC.getOpnsRoundBlade()), obj.KIND_ROUND, roundAttitude, c, rSq);
                err = err + obj.componentsError(sp.decodeIpnsBlade(roundC.getIpnsRoundBlade()), obj.KIND_ROUND, roundAttitude, c, rSq);
                err = err + obj.componentsError(sp.decodeOpnsBlade(roundC.getOpnsRoundBlade(-rSq)), obj.KIND_ROUND, roundAttitude, c, -rSq);
                err = err + obj.componentsError(sp.decodeIpnsBlade(roundC.getIpnsRoundBlade(-rSq)), obj.KIND_ROUND, roundAttitude, c, -rSq);
                list = {direction, flat, tangent, roundC};
                for t = 1:numel(list)
                    components = list{t};
                    err = err + obj.attitudeError(components.getVgaNormal().gaUndual(), components.getVgaAttitude());
                    err = err + obj.attitudeError(components.getVgaAttitude().gaDual(), components.getVgaNormal());
                    normalizedComponents = C.normalized(components);
                    err = err + obj.scalarError(normalizedComponents.getWeight(), 1.0);
                    err = err + obj.scalarError(normalizedComponents.SquaredRadius, components.SquaredRadius);
                    err = err + obj.relativeError(normalizedComponents.Center, components.Center);
                    err = err + obj.attitudeError(normalizedComponents.getVgaAttitude(), components.getVgaAttitude(true));
                    err = err + obj.flag(components.isAttitudeSameAs(components.getVgaAttitude()));
                end
                roundAgain = sp.decodeIpnsBlade(roundC.getIpnsRoundBlade());
                err = err + obj.flag(roundC.isSameAs(roundAgain, 1e-8));
                err = err + obj.flag(~roundC.isSameAs(sp.decodeOpnsBlade(sp.opnsRound(c + obj.randomUnitVector(), roundAttitude, rSq)), 1e-8));
            end
        end

        function runPointPairAndSupportingPointsBenchmark(obj)
            %RUNPOINTPAIRANDSUPPORTINGPOINTSBENCHMARK Point-pair endpoints and supporting points.
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Point-pair endpoints and supporting points', stats);

            function err = trialFn()
                %TRIALFN One trial of runPointPairAndSupportingPointsBenchmark: returns its error.
                err = 0.0;
                c = obj.randomPoint();
                rSq = obj.randomSquaredRadius();
                radius = sqrt(rSq);
                d = obj.randomUnitVector();
                pairAttitude = sp.EuclideanSpaceBase.vector(d);
                list = {sp.decodeOpnsBlade(sp.opnsRound(c, pairAttitude, rSq)), sp.decodeIpnsBlade(sp.ipnsRound(c, pairAttitude, rSq))};
                for t = 1:numel(list)
                    [end1, end2] = list{t}.getPointPairEndpoints();
                    err = err + obj.relativeError(end1, c + radius * d);
                    err = err + obj.relativeError(end2, c - radius * d);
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
                roundC = sp.decodeOpnsBlade(opnsRound);
                simplex = roundC.getSupportingSimplexPoints();
                count = size(simplex, 2);
                err = err + obj.flag(count == k + 1);
                expectedEdge = radius * sqrt(2.0 * (k + 1) / k);
                centroid = C.vdense(obj.EuclideanDimensions);
                for i = 1:count
                    centroid = centroid + simplex(:, i) / count;
                    err = err + sp.opnsRoundDistanceToPoint(opnsRound, simplex(:, i)) / radius;
                    for j = (i + 1):count
                        err = err + obj.scalarError(C.l2(simplex(:, i) - simplex(:, j)), expectedEdge);
                    end
                end
                err = err + obj.relativeError(centroid, c);
                points = roundC.getSupportingPoints(k + 5);
                err = err + obj.flag(size(points, 2) == k + 5);
                for i = 1:size(points, 2)
                    err = err + sp.opnsRoundDistanceToPoint(opnsRound, points(:, i)) / radius;
                end
                opnsFlat = sp.opnsFlat(c, obj.randomAttitude(obj.randomFlatGrade()));
                flat = sp.decodeOpnsBlade(opnsFlat);
                flatSimplex = flat.getSupportingSimplexPoints();
                for i = 1:size(flatSimplex, 2)
                    p = flatSimplex(:, i);
                    err = err + sp.opnsFlatDistanceToPoint(opnsFlat, p);
                    err = err + obj.scalarError(C.l2(C.npSub(p, flat.Center)), 1.0);
                end
            end
        end

        function runVersorMetricConsistencyBenchmark(obj)
            %RUNVERSORMETRICCONSISTENCYBENCHMARK Versor metric consistency (<Va, Vb> = s^2 <a, b>, V^-1 V = 1) for all constructors.
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Versor metric consistency (⟨Va,Vb⟩ = s²⟨a,b⟩, V⁻¹V = 1) for all constructors', stats);

            function err = trialFn()
                %TRIALFN One trial of runVersorMetricConsistencyBenchmark: returns its error.
                n = obj.EuclideanDimensions;
                angle = C.rad(obj.Random.nextDouble() * pi * 2);
                [u, v] = obj.randomOrthonormalPair();
                plane = sp.EuclideanSpaceBase.subspace(C.columns(u, v));
                normal = obj.randomUnitVector();
                center = obj.randomPoint();
                source = obj.randomPoint();
                sink = source + obj.randomUnitVector() * (1.0 + obj.Random.nextDouble());
                versors = {};
                versors{end + 1} = sp.translation(obj.randomVector(2.0));
                versors{end + 1} = sp.transversion(obj.randomVector(0.2));
                versors{end + 1} = sp.scaling(obj.Random.nextDouble() * 2.0 + 0.5);
                versors{end + 1} = sp.scaling(center, obj.Random.nextDouble() * 2.0 + 0.5);
                versors{end + 1} = sp.dilation(obj.Random.nextDouble() * 2.0 + 0.5, center);
                versors{end + 1} = sp.euclideanRotationFromPlaneAngle(u, v, angle);
                versors{end + 1} = sp.euclideanRotationFromPlaneAngle(plane, angle);
                versors{end + 1} = sp.euclideanRotation(sp.EuclideanSpaceBase.randomOrthonormalMatrix(obj.Random.Generator));
                versors{end + 1} = sp.hyperPlaneReflection(normal, obj.Random.nextDouble() * 3.0);
                versors{end + 1} = sp.originHyperPlaneReflection(normal);
                versors{end + 1} = sp.pointReflection(center);
                versors{end + 1} = sp.originReflection();
                versors{end + 1} = sp.sphericalInversion(center, obj.randomSquaredRadius());
                versors{end + 1} = sp.loxodromicTransformation(source, sink, 2.0 * obj.Random.nextDouble() - 1.0);
                factor = 2.0 * obj.Random.nextDouble() - 1.0;
                versors{end + 1} = sp.loxodromicTransformation(normal, factor, obj.Random.nextDouble() * 2.0 + 0.5);
                factor = obj.Random.nextDouble() * 2.0 + 0.5;
                versors{end + 1} = sp.scaledRigidBodyMotion(factor, obj.randomVector(2.0), plane, 0.5, angle);
                versors{end + 1} = sp.musicalIsomorphism();
                versors{end + 1} = sp.pgaGlideReflection(normal, 1.0, 2.0 * obj.randomUnitOrthogonalTo(normal));
                versors{end + 1} = sp.pgaMotorToAlignPlanes(normal, 1.0, obj.randomUnitVector(), 2.0);
                versors{end + 1} = sp.translationFromPoints(source, sink);
                if n >= 3
                    versors{end + 1} = sp.circularRotation(center, sqrt(obj.randomSquaredRadius()), normal, angle);
                    versors{end + 1} = sp.circleReflection(center, obj.randomSquaredRadius(), ...
                        sp.EuclideanSpaceBase.vector(normal).gaUndual(), C.dot(normal, center));
                end
                if n == 2
                    versors{end + 1} = sp.euclideanRotation2d(angle);
                    versors{end + 1} = sp.euclideanRotationAroundPoint2d(C.vecOf(center(1), center(2)), angle);
                end
                if n == 3
                    axisPoint = C.vecOf(center(1), center(2), center(3));
                    axis = C.vecOf(normal(1), normal(2), normal(3));
                    versors{end + 1} = sp.euclideanRotation3d(axis, angle);
                    versors{end + 1} = sp.euclideanRotationAroundAxis3d(axisPoint, axis, angle);
                    versors{end + 1} = sp.screwMotion3d(axisPoint, axis, angle, 1.5);
                    versors{end + 1} = sp.pgaLineReflection3d(axisPoint, axis);
                end
                metric = sp.MinkowskiSpaceBase;
                err = 0.0;
                for t = 1:numel(versors)
                    versor = versors{t};
                    p = obj.Random.getMathNetRealVector(metric.Dimensions, 1.0);
                    q = obj.Random.getMathNetRealVector(metric.Dimensions, 1.0);
                    vp = versor.mapVector(p);
                    vq = versor.mapVector(q);
                    s2 = versor.ScalingFactor * versor.ScalingFactor;
                    vNormSq = max(1.0, C.fro(versor.getSimilarityMatrix()) ^ 2);
                    err = err + abs(metric.innerProduct(vp, vq) - s2 * metric.innerProduct(p, q)) ...
                        / (vNormSq * max(1.0, C.l2(p) * C.l2(q)));
                    err = err + C.l2(C.npSub(versor.getInverse().mapVector(vp), p)) / (vNormSq * max(1.0, C.l2(p)));
                end
            end
        end

        function runAdditionalVersorMapsBenchmark(obj)
            %RUNADDITIONALVERSORMAPSBENCHMARK Additional versor maps (origin plane, matrix, centred scaling, loxodromic, PGA aliases).
            C = nuga.validations.CgaCommon;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:(obj.Trials - 1) %#ok<FXUP>
                stats.add(obj.guard(@trialFn));
            end
            obj.printResults('Additional versor maps (origin plane, matrix, centred scaling, loxodromic, PGA aliases)', stats);

            function err = trialFn()
                %TRIALFN One trial of runAdditionalVersorMapsBenchmark: returns its error.
                x = obj.randomPoint();
                err = 0.0;
                normal = obj.randomNonZeroVector(2.0);
                err = err + obj.relativeError(obj.mapPoint(sp.originHyperPlaneReflection(normal), x), ...
                    x - 2.0 * C.dot(normal, x) / C.dot(normal, normal) * normal);
                rotation = sp.EuclideanSpaceBase.randomOrthonormalMatrix(obj.Random.Generator);
                err = err + obj.relativeError(obj.mapPoint(sp.euclideanRotation(rotation), x), rotation * x);
                center = obj.randomPoint();
                scale = obj.Random.nextDouble() * 2.0 + 0.5;
                err = err + obj.relativeError(obj.mapPoint(sp.scaling(center, scale), x), center + scale * (x - center));
                direction = obj.randomNonZeroVector();
                distance = 4.0 * obj.Random.nextDouble() - 2.0;
                err = err + obj.relativeError(obj.mapPoint(sp.loxodromicTransformation(direction, distance, scale), x), ...
                    scale * x + distance / C.l2(direction) * direction);
                radians = obj.Random.nextDouble() * pi * 2;
                angle = C.rad(radians);
                [a, b] = obj.randomOrthonormalPair();
                plane = sp.EuclideanSpaceBase.subspace(C.columns(a, b));
                signedAngle = C.sign(plane.Weight) * radians;
                err = err + obj.relativeError(obj.mapPoint(sp.euclideanRotationFromPlaneAngle(plane, angle), x), ...
                    obj.rotateInPlane(x, plane.basisVector(1), plane.basisVector(2), signedAngle));
                from = obj.randomPoint();
                to = obj.randomPoint();
                err = err + obj.relativeError(obj.mapPoint(sp.pgaTranslationFromPoints(from, to), from), to);
                translation = obj.randomVector(2.0);
                rigid = sp.pgaRigidBodyMotion(translation, plane, 0.0, angle);
                err = err + obj.relativeError(obj.mapPoint(rigid, x), ...
                    obj.rotateInPlane(x, plane.basisVector(1), plane.basisVector(2), signedAngle) + translation);
                if obj.EuclideanDimensions >= 3
                    unitNormal = obj.randomUnitVector();
                    r = sqrt(obj.randomSquaredRadius());
                    byNormal = sp.circularRotation(center, r, unitNormal, angle);
                    byPlane = sp.circularRotation(center, r * r, sp.EuclideanSpaceBase.vector(unitNormal).gaUndual(), ...
                        C.dot(unitNormal, center), angle);
                    err = err + obj.relativeError(obj.mapPoint(byPlane, x), obj.mapPoint(byNormal, x));
                end
            end
        end
    end

    % =====================================================================================
    methods (Static)
        function evaluators = runFullBenchmarks(trials, seed, minDimensions, maxDimensions, verbose)
            %RUNFULLBENCHMARKS runFullBenchmarks(trials = 1000, seed = 42, minDimensions = 2, maxDimensions = 12, verbose = false).
            %   One evaluator per n = max(2, minDimensions) .. maxDimensions, each after
            %   runFullBenchmark; returns them as a cell.
            if nargin < 1 || isempty(trials), trials = 1000; end
            if nargin < 2 || isempty(seed), seed = 42; end
            if nargin < 3 || isempty(minDimensions), minDimensions = 2; end
            if nargin < 4 || isempty(maxDimensions), maxDimensions = 12; end
            if nargin < 5 || isempty(verbose), verbose = false; end
            evaluators = {};
            for n = max(2, minDimensions):maxDimensions
                e = nuga.validations.CanonicalCGaAccuracyEvaluator(n, trials, seed, verbose);
                e.runFullBenchmark();
                evaluators{end + 1} = e; %#ok<AGROW>
            end
        end

        function [bad, evaluators] = runCanonicalCgaAccuracy(minDimensions, maxDimensions, trials, seed)
            %RUNCANONICALCGAACCURACY The "canonical-cga-accuracy" command-line suite (validations/__main__.py, _oracle).
            %   runCanonicalCgaAccuracy(minDimensions = 2, maxDimensions = 8, trials = 1000, seed = 42)
            %   runs runFullBenchmarks over the dimensions, returns the number of failing result
            %   lines and prints "canonical-cga-accuracy: <bad> unexpected failures".
            if nargin < 1 || isempty(minDimensions), minDimensions = 2; end
            if nargin < 2 || isempty(maxDimensions), maxDimensions = 8; end
            if nargin < 3 || isempty(trials), trials = 1000; end
            if nargin < 4 || isempty(seed), seed = 42; end
            evaluators = nuga.validations.CanonicalCGaAccuracyEvaluator.runFullBenchmarks(trials, seed, ...
                minDimensions, maxDimensions);
            bad = 0;
            for i = 1:numel(evaluators)
                bad = bad + numel(evaluators{i}.failures());
            end
            fprintf('canonical-cga-accuracy: %d unexpected failures\n', bad);
        end
    end

    methods (Hidden)
        function print(obj, varargin)
            %PRINT Print the arguments separated by spaces (verbose only; Python _print).
            if obj.Verbose
                parts = cellfun(@(a) char(string(a)), varargin, 'UniformOutput', false);
                fprintf('%s\n', strjoin(parts, ' '));
            end
        end
    end

    methods (Static, Hidden)
        function r = pyMin(a, b)
            %PYMIN Python min(a, b): b only when b < a (a NaN first argument is kept).
            if b < a
                r = b;
            else
                r = a;
            end
        end

        function r = assignAll(target, source)
            %ASSIGNALL NumPy target[:] = source on a copy of target (nuga:ValueError when the lengths differ).
            source = double(source);
            if numel(source) ~= numel(target) && numel(source) ~= 1
                error('nuga:ValueError', 'could not broadcast input array from shape (%d,) into shape (%d,)', ...
                    numel(source), numel(target));
            end
            r = reshape(double(target), [], 1);
            r(:) = source(:);
        end
    end
end
