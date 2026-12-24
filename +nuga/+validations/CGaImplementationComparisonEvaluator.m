classdef CGaImplementationComparisonEvaluator < handle
    %CGAIMPLEMENTATIONCOMPARISONEVALUATOR Canonical (e+, e-) versus Witt (eo, -ei) CGA, trial by trial.
    %   Port of validations/cga_implementation_comparison.py (C#
    %   CGaImplementationComparisonEvaluator.cs). Runs the same randomized trials against the
    %   canonical and the Witt CGA geometric spaces through a common backend interface, and
    %   reports per-test median / max error, failure counts and timings for each backend,
    %   followed by a direct cross-implementation agreement check (Witt results mapped to
    %   canonical coordinates).
    %
    %   e = nuga.validations.CGaImplementationComparisonEvaluator(3, 50, 42, true);
    %   e.runFullComparison();
    %   f = e.failures();                % cell of messages
    %   bad = nuga.validations.CGaImplementationComparisonEvaluator.runCgaComparison(2, 4, 20);
    %
    %   Porting notes
    %   - The private backend classes are the Hidden helper classes
    %     nuga.validations.CGaComparisonBackend (_CGaBackend, with the delegated names as
    %     explicit methods), CGaComparisonCanonicalBackend (_CanonicalBackend),
    %     CGaComparisonWittBackend (_WittBackend) and CGaComparisonBackendRun (_BackendRun).
    %     Python's _decoded namespace is a struct (Kind, Attitude, Center, SquaredRadius).
    %   - Each compareX method passes a generator and a trial to compare. Python's nested
    %     _gen / _trial closures are the Hidden methods xInput() and xTrial(b, i) (for example
    %     encodingPrimitivesInput / encodingPrimitivesTrial); the inputs (SimpleNamespace) are
    %     structs with UpperCamelCase fields (r_sq -> RSq, from_ -> From). planeAlignmentInput
    %     takes the flip flag that Python's closure counter computes.
    %   - Point lists (round / flat points, the 32 metric probes) are matrices with the points
    %     as columns; versor lists are cell arrays; randomMotion, randomOrthonormalPair and
    %     planeOrthogonalTo3d return multiple outputs (randomMotion's tuple is stored in the
    %     input struct as a 1 x 5 cell).
    %   - Results is a 1 x k cell of nuga.validations.ComparisonResult; Agreement (Python
    %     dict name -> DataStatistics) is a struct array (Name, Statistics) in insertion order.
    %   - Module constants: FAILURE_SCORE, SIGNIFICANT_RATIO and the Hidden EPSILON (Python
    %     _EPSILON = double.Epsilon = realmin * eps = 2^-1074).
    %   - Indices are 1-based: unitBasisVector(1) is e_1.

    properties (Constant)
        FAILURE_SCORE = 10.0        % error recorded for a failed trial
        SIGNIFICANT_RATIO = 2.0     % max-error ratio for "more accurate"
    end

    properties (Constant, Hidden)
        EPSILON = 4.9406564584124654e-324   % Python _EPSILON (double.Epsilon = realmin * eps = 2^-1074)
    end

    properties (SetAccess = protected)
        EuclideanDimensions         % Euclidean dimension n (at least 2)
        Trials                      % trials per test
        Verbose                     % print the tables
        DisplayTolerance = 1e-12    % errors at or below it print as "<= tol"
        AgreementTolerance = 1e-7   % agreement statistics above it are failures (Python class attribute)
        Results = {}                % 1 x k cell of nuga.validations.ComparisonResult
        Agreement = struct('Name', {}, 'Statistics', {})   % agreement statistics by name (Python dict)
    end

    properties (Hidden, SetAccess = protected)
        Random                      % nuga.validations.CgaRandom(seed + n) (Python _random)
        Canonical                   % nuga.validations.CGaComparisonCanonicalBackend (Python _canonical)
        Witt                        % nuga.validations.CGaComparisonWittBackend (Python _witt)
        Euclidean                   % the Euclidean base space (Python _euclidean)
    end

    properties (Dependent)
        CanonicalSpace              % the canonical CGA geometric space
        WittSpace                   % the Witt CGA geometric space
    end

    % =====================================================================
    methods
        function obj = CGaImplementationComparisonEvaluator(euclideanDimensions, trials, seed, verbose)
            %CGAIMPLEMENTATIONCOMPARISONEVALUATOR (euclideanDimensions, trials = 1000, seed = 42, verbose = false).
            if nargin < 2 || isempty(trials), trials = 1000; end
            if nargin < 3 || isempty(seed), seed = 42; end
            if nargin < 4 || isempty(verbose), verbose = false; end
            if euclideanDimensions < 2
                error('nuga:ValueError', 'euclidean_dimensions must be at least 2');
            end
            if trials < 1
                error('nuga:ValueError', 'trials must be at least 1');
            end
            obj.EuclideanDimensions = fix(double(euclideanDimensions));
            obj.Trials = fix(double(trials));
            obj.Verbose = logical(verbose);
            obj.DisplayTolerance = 1e-12;
            obj.Random = nuga.validations.CgaRandom(seed + euclideanDimensions);
            canonicalSpace = nuga.geometry.CanonicalCGaGeometricSpace.create(euclideanDimensions);
            obj.Canonical = nuga.validations.CGaComparisonCanonicalBackend(canonicalSpace);
            obj.Witt = nuga.validations.CGaComparisonWittBackend( ...
                nuga.geometry.WittCGaGeometricSpace.create(euclideanDimensions), canonicalSpace.MinkowskiSpaceBase);
            obj.Euclidean = canonicalSpace.EuclideanSpaceBase;
            obj.Results = {};
            obj.Agreement = struct('Name', {}, 'Statistics', {});
        end

        function s = get.CanonicalSpace(obj)
            s = obj.Canonical.Space;
        end

        function s = get.WittSpace(obj)
            s = obj.Witt.Space;
        end

        % ------------------------------------------------------------------ driver and reporting
        function compare(obj, testName, generate, trial, trialCount)
            %COMPARE Run trialCount (default Trials) trials of trial(backend, generate()) on both backends.
            %   The backends alternate which runs first; a ComparisonResult is appended to Results.
            if nargin < 5 || isempty(trialCount), trialCount = 0; end
            if trialCount > 0
                count = trialCount;
            else
                count = obj.Trials;
            end
            canonical = nuga.validations.CGaComparisonBackendRun(count);
            witt = nuga.validations.CGaComparisonBackendRun(count);
            for i = 0:count - 1
                inp = generate();
                if bitand(i, 1) == 0
                    canonical.run(obj.Canonical, inp, trial);
                    witt.run(obj.Witt, inp, trial);
                else
                    witt.run(obj.Witt, inp, trial);
                    canonical.run(obj.Canonical, inp, trial);
                end
            end
            obj.Results{end + 1} = nuga.validations.ComparisonResult(testName, canonical.summarize(), witt.summarize());
        end

        function s = formatError(obj, value)
            %FORMATERROR "≤ tol" at or below DisplayTolerance, else Python's f"{value:.2E}".
            if value <= obj.DisplayTolerance
                s = '≤ tol';
            else
                s = nuga.validations.CGaImplementationComparisonEvaluator.pyFormat(value, '.2E');
            end
        end

        function printResultsTable(obj)
            %PRINTRESULTSTABLE Print the per-test table and the summary line (when Verbose).
            fmt = @nuga.validations.CGaImplementationComparisonEvaluator.pyFormat;
            nameWidth = 46;
            obj.printIfVerbose();
            obj.printIfVerbose(sprintf('%-46s | %16s %9s %4s %8s | %11s %9s %4s %8s | %13s', 'Test', ...
                'Canonical median', 'max', 'fail', 'ms', 'Witt median', 'max', 'fail', 'ms', 'more accurate'));
            obj.printIfVerbose(repmat('-', 1, nameWidth + 104));
            canonicalWins = 0;
            wittWins = 0;
            ties = 0;
            canonicalTime = 0.0;
            wittTime = 0.0;
            for k = 1:numel(obj.Results)
                r = obj.Results{k};
                c = r.Canonical;
                w = r.Witt;
                canonicalTime = canonicalTime + c.ElapsedMilliseconds;
                wittTime = wittTime + w.ElapsedMilliseconds;
                if c.Failures ~= w.Failures
                    if c.Failures < w.Failures
                        verdict = 'Canonical (f)';
                        canonicalWins = canonicalWins + 1;
                    else
                        verdict = 'Witt (f)';
                        wittWins = wittWins + 1;
                    end
                elseif c.Max <= obj.DisplayTolerance && w.Max <= obj.DisplayTolerance
                    verdict = 'tie (≤ tol)';
                    ties = ties + 1;
                else
                    ratio = max(w.Max, obj.EPSILON) / max(c.Max, obj.EPSILON);
                    if ratio > obj.SIGNIFICANT_RATIO
                        verdict = ['Canonical ×' fmt(ratio, '.2G')];
                        canonicalWins = canonicalWins + 1;
                    elseif ratio < 1.0 / obj.SIGNIFICANT_RATIO
                        verdict = ['Witt ×' fmt(1.0 / ratio, '.2G')];
                        wittWins = wittWins + 1;
                    else
                        verdict = 'tie';
                        ties = ties + 1;
                    end
                end
                name = r.TestName;
                if numel(name) <= nameWidth
                    short = name;
                else
                    short = [name(1:nameWidth - 1) '…'];
                end
                obj.printIfVerbose(sprintf('%-46s | %16s %9s %4d %8.1f | %11s %9s %4d %8.1f | %13s', short, ...
                    obj.formatError(c.Median), obj.formatError(c.Max), c.Failures, c.ElapsedMilliseconds, ...
                    obj.formatError(w.Median), obj.formatError(w.Max), w.Failures, w.ElapsedMilliseconds, verdict));
            end
            obj.printIfVerbose(repmat('-', 1, nameWidth + 104));
            obj.printIfVerbose(sprintf(['Summary (dim %d): Canonical more accurate in %d, Witt in %d, tie in %d ' ...
                '(factor > %s in max error, or fewer failures).  Total time: Canonical %.0f ms, Witt %.0f ms.'], ...
                obj.EuclideanDimensions, canonicalWins, wittWins, ties, ...
                nuga.PlaneExponential.pyFloatRepr(obj.SIGNIFICANT_RATIO), canonicalTime, wittTime));
        end

        function out = failures(obj)
            %FAILURES Tests where a backend failed a trial, plus agreement checks above AgreementTolerance (cell of char).
            %   The two "Stress:" tests measure precision loss on purpose (radii down to 1e-5, centres
            %   up to 1e6, strict relative errors), so failed trials there are reported in the table
            %   but not counted here.
            out = {};
            for k = 1:numel(obj.Results)
                r = obj.Results{k};
                if (r.Canonical.Failures ~= 0 || r.Witt.Failures ~= 0) && ~startsWith(r.TestName, 'Stress:')
                    out{end + 1} = sprintf('%s: canonical %d, witt %d failed trials', r.TestName, ...
                        r.Canonical.Failures, r.Witt.Failures); %#ok<AGROW>
                end
            end
            for k = 1:numel(obj.Agreement)
                s = obj.Agreement(k).Statistics;
                if ~(s.getMax() <= obj.AgreementTolerance)
                    out{end + 1} = sprintf('agreement ''%s'': max %s', obj.Agreement(k).Name, ...
                        nuga.validations.CGaImplementationComparisonEvaluator.pyFormat(s.getMax(), '.3E')); %#ok<AGROW>
                end
            end
        end

        function runFullComparison(obj)
            %RUNFULLCOMPARISON Run every comparison test, print the table and the cross-implementation agreement.
            obj.Results = {};
            fmt = @nuga.validations.CGaImplementationComparisonEvaluator.pyFormat;
            obj.printIfVerbose();
            obj.printIfVerbose(sprintf('=== CGA implementation comparison: Canonical vs Witt (Euclidean dim = %d, %d trials) ===', ...
                obj.EuclideanDimensions, obj.Trials));
            obj.printIfVerbose(sprintf('    geometric tolerance: Canonical %s, Witt %s', ...
                fmt(obj.CanonicalSpace.Tolerances.Geometric, '.3E'), fmt(obj.WittSpace.Tolerances.Geometric, '.3E')));
            obj.warmUp();
            obj.compareEncodingPrimitives();
            obj.compareEncodeDecodeRoundTrip();
            obj.compareDualityConsistency();
            obj.compareWeightCovariance();
            obj.compareWeightsAndNormalization();
            obj.compareBladeConversions();
            obj.compareConstructionFromPoints();
            obj.compareContainmentAndDistances();
            obj.compareRigidMotionCovariance();
            obj.compareSimilitudeCovariance();
            obj.compareEuclideanMotions();
            obj.compareConformalMaps();
            obj.comparePlaneAlignment();
            obj.compareVersorMetricConsistency();
            obj.compareFarFromOriginStress();
            obj.compareSmallRadiusStress();
            obj.printResultsTable();
            obj.runCrossImplementationAgreement();
        end

        function warmUp(obj)
            %WARMUP Exercise both backends once (errors ignored).
            backends = {obj.Canonical, obj.Witt};
            for k = 1:numel(backends)
                backend = backends{k};
                try
                    x = obj.randomPoint();
                    attitude = obj.randomAttitude(1);
                    backend.decodeOpns(backend.opnsRound(x, attitude, 1.0));
                    backend.decodeIpns(backend.ipnsFlat(x, attitude));
                    backend.mapVector(backend.translation(x), backend.bladeVector(backend.point(x)));
                catch
                    % warm-up only
                end
            end
        end

        % ------------------------------------------------------------------ random inputs
        function v = randomVector(obj, scale)
            %RANDOMVECTOR n x 1 vector with entries in scale * [-1, 1) (scale = 1).
            if nargin < 2 || isempty(scale), scale = 1.0; end
            v = obj.Random.getMathNetRealVector(obj.EuclideanDimensions, scale);
        end

        function v = randomPoint(obj)
            %RANDOMPOINT n x 1 point with entries in [-5, 5).
            v = obj.Random.getMathNetRealVector(obj.EuclideanDimensions, 5.0);
        end

        function u = randomUnitVector(obj)
            %RANDOMUNITVECTOR A random vector of norm > 1e-3, normalized.
            while true
                v = obj.randomVector();
                nrm = nuga.validations.CgaCommon.l2(v);
                if nrm > 1e-3
                    u = v / nrm;
                    return;
                end
            end
        end

        function u = randomUnitVectorK(obj, k)
            %RANDOMUNITVECTORK A random k x 1 unit vector.
            while true
                y = obj.Random.getMathNetRealVector(k, 1.0);
                nrm = nuga.validations.CgaCommon.l2(y);
                if nrm > 1e-3
                    u = y / nrm;
                    return;
                end
            end
        end

        function v = randomNonZeroVector(obj, scale)
            %RANDOMNONZEROVECTOR randomVector(scale) of norm > 1e-6.
            if nargin < 2 || isempty(scale), scale = 1.0; end
            while true
                v = obj.randomVector(scale);
                if nuga.validations.CgaCommon.l2(v) > 1e-6
                    return;
                end
            end
        end

        function r = randomSquaredRadius(obj)
            %RANDOMSQUAREDRADIUS Uniform in [0.1, 10.1).
            r = obj.Random.nextDouble() * 10.0 + 0.1;
        end

        function x = logUniform(obj, minExponent, maxExponent)
            %LOGUNIFORM 10^u with u uniform in [minExponent, maxExponent).
            x = 10.0 ^ (minExponent + (maxExponent - minExponent) * obj.Random.nextDouble());
        end

        function k = randomFlatGrade(obj)
            %RANDOMFLATGRADE Uniform in 1 .. n - 1.
            k = 1 + obj.Random.next(obj.EuclideanDimensions - 1);
        end

        function k = randomRoundGrade(obj)
            %RANDOMROUNDGRADE Uniform in 1 .. n.
            k = 1 + obj.Random.next(obj.EuclideanDimensions);
        end

        function s = randomAttitude(obj, k)
            %RANDOMATTITUDE Euclidean blade of an n x k matrix with entries 2u - 1 (filled row by row).
            m = zeros(obj.EuclideanDimensions, k);
            for r = 1:obj.EuclideanDimensions
                for c = 1:k
                    m(r, c) = 2.0 * obj.Random.nextDouble() - 1.0;
                end
            end
            s = obj.Euclidean.subspace(m);
        end

        function q = randomOrthonormalBasis(obj, k)
            %RANDOMORTHONORMALBASIS n x k orthonormal columns (Gram-Schmidt of a random matrix, retried when nearly dependent).
            n = obj.EuclideanDimensions;
            while true
                q = zeros(n, k);
                for r = 1:n
                    for c = 1:k
                        q(r, c) = 2.0 * obj.Random.nextDouble() - 1.0;
                    end
                end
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

        function u = randomUnitOrthogonalTo(obj, unitNormal)
            %RANDOMUNITORTHOGONALTO A random unit vector orthogonal to unitNormal.
            while true
                t = obj.randomVector();
                t = t - nuga.validations.CgaCommon.dot(t, unitNormal) * unitNormal;
                nrm = nuga.validations.CgaCommon.l2(t);
                if nrm > 1e-3
                    u = t / nrm;
                    return;
                end
            end
        end

        function [u, v] = randomOrthonormalPair(obj)
            %RANDOMORTHONORMALPAIR Two random orthonormal vectors.
            u = obj.randomUnitVector();
            v = obj.randomUnitOrthogonalTo(u);
        end

        function points = affinelyIndependentPoints(obj, origin, basis)
            %AFFINELYINDEPENDENTPOINTS origin and origin + s_i basis(:, i), |s_i| in [1, 5) (columns).
            k = size(basis, 2);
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

        function e = unitBasisVector(obj, index)
            %UNITBASISVECTOR e_index (1-based) of the Euclidean space.
            e = zeros(obj.EuclideanDimensions, 1);
            e(index) = 1.0;
        end

        % ------------------------------------------------------------------ error measures
        function x = flag(obj, condition) %#ok<INUSL>
            %FLAG 0 when condition holds, else 1.
            if condition
                x = 0.0;
            else
                x = 1.0;
            end
        end

        function e = relativeError(obj, actual, expected) %#ok<INUSL>
            %RELATIVEERROR |actual - expected| / max(1, |expected|).
            e = nuga.validations.CgaCommon.l2((actual - expected)) / max(1.0, nuga.validations.CgaCommon.l2(expected));
        end

        function e = scalarError(obj, actual, expected) %#ok<INUSL>
            %SCALARERROR |actual - expected| / max(1, |expected|) for scalars.
            e = abs(actual - expected) / max(1.0, abs(expected));
        end

        function e = strictRelativeError(obj, actual, expected) %#ok<INUSL>
            %STRICTRELATIVEERROR |actual - expected| / |expected|.
            e = abs(actual - expected) / abs(expected);
        end

        function e = attitudeError(obj, actual, expected) %#ok<INUSL>
            %ATTITUDEERROR Basis misfit plus relative oriented-weight error of two blades (1 for different grades).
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
            cross = (qa.' * qe);
            orientedWeight = actual.Weight * nuga.validations.CgaCommon.sign(nuga.validations.CgaCommon.det(cross));
            e = nuga.validations.CgaCommon.fro((qe - qa * cross)) + abs(orientedWeight - expected.Weight) / scale;
        end

        function e = subspaceError(obj, actual, expectedBasis) %#ok<INUSL>
            %SUBSPACEERROR |E - Q Q' E|_F of an orthonormal expected basis E (1 for different grades).
            if actual.SubspaceDimensions ~= size(expectedBasis, 2)
                e = 1.0;
                return;
            end
            if size(expectedBasis, 2) == 0
                e = 0.0;
                return;
            end
            qa = actual.BasisMatrix;
            e = nuga.validations.CgaCommon.fro((expectedBasis - qa * (qa.' * expectedBasis)));
        end

        function err = componentsError(obj, components, expectedKind, expectedAttitude, expectedCenter, expectedSquaredRadius)
            %COMPONENTSERROR Kind flag + attitude error + centre error (skipped for []) + squared-radius error.
            err = obj.flag(components.Kind == expectedKind);
            err = err + obj.attitudeError(components.Attitude, expectedAttitude);
            if ~isempty(expectedCenter)
                err = err + obj.relativeError(components.Center, expectedCenter);
            end
            err = err + obj.scalarError(components.SquaredRadius, expectedSquaredRadius);
        end

        function p = projectOnto(obj, q, v) %#ok<INUSL>
            %PROJECTONTO Q Q' v.
            p = q * (q.' * v);
        end

        function p = footPoint(obj, q, c)
            %FOOTPOINT c - Q Q' c.
            p = c - obj.projectOnto(q, c);
        end

        function d = distanceToRound(obj, q, c, radius, x)
            %DISTANCETOROUND Distance from x to the round of centre c, radius and attitude Q.
            v = x - c;
            parallel = obj.projectOnto(q, v);
            perpendicularSq = nuga.validations.CgaCommon.dot((v - parallel), v - parallel);
            radial = nuga.validations.CgaCommon.l2(parallel) - radius;
            d = sqrt(perpendicularSq + radial * radial);
        end

        function y = rotateInPlane(obj, x, u, v, angle) %#ok<INUSL>
            %ROTATEINPLANE Rotate x by angle in the plane of the orthonormal u, v (u turns towards v).
            xu = nuga.validations.CgaCommon.dot(x, u);
            xv = nuga.validations.CgaCommon.dot(x, v);
            [s, c] = nuga.validations.CgaCommon.sincos(angle);
            y = x + ((c - 1.0) * xu - s * xv) * u + (s * xu + (c - 1.0) * xv) * v;
        end

        function s = rotateAttitude(obj, attitude, u, v, angle)
            %ROTATEATTITUDE The blade with each basis vector rotated in the (u, v) plane (same weight).
            basis = attitude.BasisMatrix;
            rotated = zeros(size(basis, 1), size(basis, 2));
            for j = 1:size(basis, 2)
                rotated(:, j) = obj.rotateInPlane(basis(:, j), u, v, angle);
            end
            s = obj.Euclidean.subspace(rotated, attitude.Weight, true);
        end

        function y = mapPoint(obj, b, versor, x) %#ok<INUSL>
            %MAPPOINT Euclidean image of the point x under a backend versor.
            y = b.toEuclidean(b.mapVector(versor, b.bladeVector(b.point(x))));
        end

        % ------------------------------------------------------------------ comparison tests
        function compareEncodingPrimitives(obj)
            %COMPAREENCODINGPRIMITIVES Points, hyperspheres and hyperplanes: encode, classify, decode, contain.
            obj.compare('Primitives (point, hypersphere, hyperplane)', @() obj.encodingPrimitivesInput(), ...
                @(b, i) obj.encodingPrimitivesTrial(b, i));
        end

        function compareEncodeDecodeRoundTrip(obj)
            %COMPAREENCODEDECODEROUNDTRIP Every kind (OPNS and IPNS) decodes to its encoding parameters.
            obj.compare('Encode → decode round trip (all kinds, OPNS & IPNS)', @() obj.encodeDecodeRoundTripInput(), ...
                @(b, i) obj.encodeDecodeRoundTripTrial(b, i));
        end

        function compareDualityConsistency(obj)
            %COMPAREDUALITYCONSISTENCY Decode(X) = Decode(X*) for the OPNS blades of every kind.
            obj.compare('OPNS / IPNS duality (Decode(X) = Decode(X*))', @() obj.dualityConsistencyInput(), ...
                @(b, i) obj.dualityConsistencyTrial(b, i));
        end

        function compareWeightCovariance(obj)
            %COMPAREWEIGHTCOVARIANCE Decode(sX) has the attitude sE, s = +-10^[-3, 3].
            obj.compare('Weight covariance (Decode(sX), s = ±10^[−3, 3])', @() obj.weightCovarianceInput(), ...
                @(b, i) obj.weightCovarianceTrial(b, i));
        end

        function compareWeightsAndNormalization(obj)
            %COMPAREWEIGHTSANDNORMALIZATION Decoded weights and the Normalize* methods.
            obj.compare('Blade weights and Normalize*', @() obj.weightsAndNormalizationInput(), ...
                @(b, i) obj.weightsAndNormalizationTrial(b, i));
        end

        function compareBladeConversions(obj)
            %COMPAREBLADECONVERSIONS The 24 kind conversions (OPNS and IPNS).
            obj.compare('Blade conversions (24, OPNS & IPNS)', @() obj.bladeConversionsInput(), ...
                @(b, i) obj.bladeConversionsTrial(b, i));
        end

        function compareConstructionFromPoints(obj)
            %COMPARECONSTRUCTIONFROMPOINTS Rounds and flats through points, and IpnsFlat(delta, N).
            obj.compare('Construction from points (rounds, flats, IpnsFlat(δ, N))', ...
                @() obj.constructionFromPointsInput(), @(b, i) obj.constructionFromPointsTrial(b, i));
        end

        function compareContainmentAndDistances(obj)
            %COMPARECONTAINMENTANDDISTANCES Containment tests and point distances of rounds, flats and tangents.
            obj.compare('Containment and point distances', @() obj.containmentAndDistancesInput(), ...
                @(b, i) obj.containmentAndDistancesTrial(b, i));
        end

        function [scale, translation, plane, pivotDistance, radians] = randomMotion(obj, withScale)
            %RANDOMMOTION Random (scale, translation, plane blade, pivot distance, angle) of a (scaled) rigid motion.
            if withScale
                scale = obj.Random.nextDouble() * 2.0 + 0.5;
            else
                scale = 1.0;
            end
            translation = obj.randomVector(2.0);
            radians = obj.Random.nextDouble() * pi;
            if withScale
                pivotDistance = 0.0;
            else
                pivotDistance = 2.0 * obj.Random.nextDouble() - 1.0;
            end
            [a, b] = obj.randomOrthonormalPair();
            plane = obj.Euclidean.subspace(nuga.validations.CgaCommon.columns(a, b));
        end

        function compareRigidMotionCovariance(obj)
            %COMPARERIGIDMOTIONCOVARIANCE Decode(M X) = M(Decode X) for rigid motions M.
            obj.compare('Rigid-motion covariance (Decode(MX) = M(Decode X))', @() obj.rigidMotionCovarianceInput(), ...
                @(b, i) obj.rigidMotionCovarianceTrial(b, i));
        end

        function compareSimilitudeCovariance(obj)
            %COMPARESIMILITUDECOVARIANCE Scaled rigid motions map centre c to sR(c) + t and radius^2 to s^2 rho^2.
            obj.compare('Similitude covariance (center sR(c)+t, radius² s²ρ²)', @() obj.similitudeCovarianceInput(), ...
                @(b, i) obj.similitudeCovarianceTrial(b, i));
        end

        function compareEuclideanMotions(obj)
            %COMPAREEUCLIDEANMOTIONS Translations, rotations, similitudes and PGA motions on points.
            obj.compare('Euclidean motions on points (T, R, sRx+t, PGA, 2D/3D)', @() obj.euclideanMotionsInput(), ...
                @(b, i) obj.euclideanMotionsTrial(b, i));
        end

        function compareConformalMaps(obj)
            %COMPARECONFORMALMAPS Dilations, transversion, inversion, loxodromic maps and reflections on points.
            obj.compare('Conformal and reflection maps on points', @() obj.conformalMapsInput(), ...
                @(b, i) obj.conformalMapsTrial(b, i));
        end

        function comparePlaneAlignment(obj)
            %COMPAREPLANEALIGNMENT The PGA plane-aligning motor maps plane A to plane B (every 10th pair is opposite).
            trial = 0;
            obj.compare('PGA motor aligning planes (A ↦ B, oriented)', @generate, ...
                @(b, i) obj.planeAlignmentTrial(b, i));

            function inp = generate()
                %GENERATE Draw the input of one trial.
                flip = mod(trial, 10) == 0;
                trial = trial + 1;
                inp = obj.planeAlignmentInput(flip);
            end
        end

        function compareVersorMetricConsistency(obj)
            %COMPAREVERSORMETRICCONSISTENCY <Va, Vb> = s^2 <a, b> and V^-1 V = 1 for every versor builder.
            obj.compare('Versor metric consistency (⟨Va,Vb⟩ = s²⟨a,b⟩, V⁻¹V = 1)', ...
                @() obj.versorMetricConsistencyInput(), @(b, i) obj.versorMetricConsistencyTrial(b, i));
        end

        function versors = versorZoo(obj, b, u, v, angle, plane, normal, center, source, sink, t, w, scale, rSq, ...
                factor, rotation, glide, normalB)
            %VERSORZOO Every versor builder of a backend on the given parameters (1 x k cell).
            versors = {b.translation(t), b.translationFromPoints(source, sink), b.transversion(w), b.scaling(scale), ...
                b.scalingAbout(center, scale), b.dilation(scale, center), b.rotation(u, v, angle), ...
                b.rotationInPlane(plane, angle), b.rotationFromMatrix(rotation), b.hyperPlaneReflection(normal, 1.5), ...
                b.originHyperPlaneReflection(normal), b.pointReflection(center), b.originReflection(), ...
                b.sphericalInversion(center, rSq), b.loxodromic(source, sink, factor), ...
                b.loxodromicScaleShift(normal, factor, scale), b.scaledRigidBodyMotion(scale, t, plane, 0.5, angle), ...
                b.musicalIsomorphism(), b.pgaGlideReflection(normal, 1.0, glide), ...
                b.pgaMotorToAlignPlanes(normal, 1.0, normalB, 2.0), b.pgaTranslationFromPoints(source, sink), ...
                b.pgaRigidBodyMotion(t, plane, 0.5, angle)};
            if obj.EuclideanDimensions >= 3
                planeBlade = obj.Euclidean.vector(normal).gaUndual();
                versors{end + 1} = b.circularRotation(center, sqrt(rSq), normal, angle);
                versors{end + 1} = b.circularRotationFromPlane(center, rSq, planeBlade, ...
                    nuga.validations.CgaCommon.dot(normal, center), angle);
                versors{end + 1} = b.circleReflection(center, rSq, planeBlade, nuga.validations.CgaCommon.dot(normal, center));
            end
            if obj.EuclideanDimensions == 2
                versors{end + 1} = b.rotation2d(angle);
                versors{end + 1} = b.rotationAroundPoint2d([center(1); center(2)], angle);
            end
            if obj.EuclideanDimensions == 3
                point = [center(1); center(2); center(3)];
                axis = [normal(1); normal(2); normal(3)];
                versors{end + 1} = b.rotation3d(axis, angle);
                versors{end + 1} = b.rotationAroundAxis3d(point, axis, angle);
                versors{end + 1} = b.screwMotion3d(point, axis, angle, 1.5);
                versors{end + 1} = b.pgaLineReflection3d(point, axis);
            end
        end

        function compareFarFromOriginStress(obj)
            %COMPAREFARFROMORIGINSTRESS Rounds, flats and translations with centres at |c| = 10^[1, 6].
            obj.compare('Stress: far from origin (|c| = 10^[1, 6])', @() obj.farFromOriginStressInput(), ...
                @(b, i) obj.farFromOriginStressTrial(b, i));
        end

        function compareSmallRadiusStress(obj)
            %COMPARESMALLRADIUSSTRESS Small squared radii and nearby points (strict relative errors).
            obj.compare('Stress: small radii and nearby points (strict relative)', @() obj.smallRadiusStressInput(), ...
                @(b, i) obj.smallRadiusStressTrial(b, i));
        end

        % ------------------------------------------------------------------ cross-implementation agreement
        function runCrossImplementationAgreement(obj)
            %RUNCROSSIMPLEMENTATIONAGREEMENT Witt results mapped to canonical coordinates against the canonical ones.
            bladeStats = nuga.validations.DataStatistics(obj.Trials);
            kindStats = nuga.validations.DataStatistics(obj.Trials);
            componentStats = nuga.validations.DataStatistics(obj.Trials);
            versorStats = nuga.validations.DataStatistics(obj.Trials);
            for trial = 0:obj.Trials - 1 %#ok<FXUP>
                center = obj.randomPoint();
                rSq = obj.randomSquaredRadius();
                flat = obj.randomAttitude(obj.randomFlatGrade());
                round_ = obj.randomAttitude(obj.randomRoundGrade());
                normal = obj.randomNonZeroVector(2.0);
                distance = 6.0 * obj.Random.nextDouble() - 3.0;
                constructors = {@(b) b.opnsDirection(flat), @(b) b.ipnsDirection(flat), @(b) b.opnsFlat(center, flat), ...
                    @(b) b.ipnsFlat(center, flat), @(b) b.opnsTangent(center, round_), @(b) b.ipnsTangent(center, round_), ...
                    @(b) b.opnsRound(center, round_, rSq), @(b) b.ipnsRound(center, round_, rSq), ...
                    @(b) b.opnsRound(center, round_, -rSq), @(b) b.ipnsRound(center, round_, -rSq), ...
                    @(b) b.ipnsHyperSphere(center, rSq), @(b) b.ipnsHyperPlane(normal, distance)};
                isIpnsList = [false, true, false, true, false, true, false, true, false, true, true, true];
                bladeErr = 0.0;
                kindErr = 0.0;
                componentErr = 0.0;
                for k = 1:numel(constructors)
                    build = constructors{k};
                    isIpns = isIpnsList(k);
                    try
                        canonicalBlade = build(obj.Canonical);
                        wittBlade = build(obj.Witt);
                    catch
                        bladeErr = bladeErr + obj.FAILURE_SCORE;
                        continue;
                    end
                    bladeErr = bladeErr + obj.bladeError(obj.Witt.toCanonicalBlade(wittBlade), ...
                        obj.Canonical.toCanonicalBlade(canonicalBlade));
                    kind = obj.Canonical.getBladeKind(canonicalBlade);
                    if obj.Witt.getBladeKind(wittBlade) ~= kind
                        kindErr = kindErr + 1.0;
                        continue;
                    end
                    try
                        if isIpns
                            c = obj.Canonical.decodeIpns(canonicalBlade);
                            w = obj.Witt.decodeIpns(wittBlade);
                        else
                            c = obj.Canonical.decodeOpns(canonicalBlade);
                            w = obj.Witt.decodeOpns(wittBlade);
                        end
                        componentErr = componentErr + obj.flag(c.Kind == w.Kind);
                        componentErr = componentErr + obj.attitudeError(w.Attitude, c.Attitude);
                        componentErr = componentErr + obj.scalarError(w.SquaredRadius, c.SquaredRadius);
                        if c.Kind ~= nuga.geometry.CGaBladeKind.DIRECTION
                            componentErr = componentErr + obj.relativeError(w.Center, c.Center);
                        end
                    catch
                        componentErr = componentErr + obj.FAILURE_SCORE;
                    end
                end
                bladeStats.add(bladeErr);
                kindStats.add(kindErr);
                componentStats.add(componentErr);
                [u, v] = obj.randomOrthonormalPair();
                angle = nuga.validations.CgaCommon.rad(obj.Random.nextDouble() * pi * 2.0);
                plane = obj.Euclidean.subspace(nuga.validations.CgaCommon.columns(u, v));
                unitNormal = obj.randomUnitVector();
                source = obj.randomPoint();
                sinkDirection = obj.randomUnitVector();
                sink = source + sinkDirection * (1.0 + obj.Random.nextDouble());
                t = obj.randomVector(2.0);
                w0 = obj.randomVector(0.2);
                scale = obj.Random.nextDouble() * 2.0 + 0.5;
                factor = 2.0 * obj.Random.nextDouble() - 1.0;
                rotation = obj.Euclidean.randomOrthonormalMatrix(obj.Random.Generator);
                glide = 2.0 * obj.randomUnitOrthogonalTo(unitNormal);
                normalB = obj.randomUnitVector();
                try
                    canonicalVersors = obj.versorZoo(obj.Canonical, u, v, angle, plane, unitNormal, center, source, sink, ...
                        t, w0, scale, rSq, factor, rotation, glide, normalB);
                    wittVersors = obj.versorZoo(obj.Witt, u, v, angle, plane, unitNormal, center, source, sink, ...
                        t, w0, scale, rSq, factor, rotation, glide, normalB);
                    versorErr = 0.0;
                    for j = 1:numel(canonicalVersors)
                        mc = obj.Canonical.canonicalSimilarityMatrix(canonicalVersors{j});
                        mw = obj.Witt.canonicalSimilarityMatrix(wittVersors{j});
                        versorErr = versorErr + nuga.validations.CgaCommon.fro((mw - mc)) / ...
                            max(1.0, nuga.validations.CgaCommon.fro(mc) ^ 2);
                    end
                catch
                    versorErr = obj.FAILURE_SCORE;
                end
                versorStats.add(versorErr);
            end
            obj.printIfVerbose();
            obj.printIfVerbose(sprintf('Cross-implementation agreement (Witt → canonical coordinates, dim %d, %d trials):', ...
                obj.EuclideanDimensions, obj.Trials));
            obj.printAgreement('Same blade multivector (12 constructors)', bladeStats);
            obj.printAgreement('Same classification (mismatches)', kindStats);
            obj.printAgreement('Same decoded components', componentStats);
            obj.printAgreement('Same versor matrix (all constructors, /‖V‖²)', versorStats);
        end

        function printAgreement(obj, name, stats)
            %PRINTAGREEMENT Store stats under name in Agreement and print its line (when Verbose).
            idx = find(strcmp({obj.Agreement.Name}, name), 1);
            if isempty(idx)
                obj.Agreement(end + 1) = struct('Name', char(name), 'Statistics', stats);
            else
                obj.Agreement(idx).Statistics = stats;
            end
            maxValue = stats.getMax();
            if maxValue <= obj.DisplayTolerance
                status = 'OK';
            else
                status = 'DIFFERS';
            end
            obj.printIfVerbose(sprintf('  %-48s median %9s   max %9s   %s', name, obj.formatError(stats.getMedian()), ...
                obj.formatError(maxValue), status));
        end

        function e = bladeError(obj, actual, expected) %#ok<INUSL>
            %BLADEERROR Basis misfit plus relative oriented-weight error of two blades (as attitudeError).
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
            cross = (qa.' * qe);
            orientedWeight = actual.Weight * nuga.validations.CgaCommon.sign(nuga.validations.CgaCommon.det(cross));
            e = nuga.validations.CgaCommon.fro((qe - qa * cross)) + abs(orientedWeight - expected.Weight) / scale;
        end

        function [e1, e2] = planeOrthogonalTo3d(obj, axis) %#ok<INUSL>
            %PLANEORTHOGONALTO3D Orthonormal e1, e2 with (e1, e2, axis) right-handed, for a 3D unit axis.
            if abs(axis(1)) < 0.9
                helper = [1.0; 0.0; 0.0];
            else
                helper = [0.0; 1.0; 0.0];
            end
            e1 = helper - nuga.validations.CgaCommon.dot(helper, axis) * axis(:);
            e1 = e1 / nuga.validations.CgaCommon.l2(e1);
            e2 = [axis(2) * e1(3) - axis(3) * e1(2); axis(3) * e1(1) - axis(1) * e1(3); axis(1) * e1(2) - axis(2) * e1(1)];
        end
    end

    % =====================================================================
    methods (Static)
        function evaluators = runFullComparisons(trials, seed, minDimensions, maxDimensions, verbose)
            %RUNFULLCOMPARISONS runFullComparison for n = max(2, minDimensions) .. maxDimensions (cell of evaluators).
            %   runFullComparisons(trials = 1000, seed = 42, minDimensions = 2, maxDimensions = 12, verbose = true).
            if nargin < 1 || isempty(trials), trials = 1000; end
            if nargin < 2 || isempty(seed), seed = 42; end
            if nargin < 3 || isempty(minDimensions), minDimensions = 2; end
            if nargin < 4 || isempty(maxDimensions), maxDimensions = 12; end
            if nargin < 5 || isempty(verbose), verbose = true; end
            evaluators = {};
            for n = max(2, minDimensions):maxDimensions
                e = nuga.validations.CGaImplementationComparisonEvaluator(n, trials, seed, verbose);
                e.runFullComparison();
                evaluators{end + 1} = e; %#ok<AGROW>
            end
        end

        function [bad, evaluators] = runCgaComparison(minDimensions, maxDimensions, trials, seed)
            %RUNCGACOMPARISON The "cga-comparison" command-line suite (validations/__main__.py).
            %   runCgaComparison(minDimensions = 2, maxDimensions = 8, trials = 1000, seed = 42) runs
            %   runFullComparisons (verbose tables), prints "n=<n> <failure>" for every failure and
            %   "cga-comparison: <bad> unexpected failures", and returns the failure count and the
            %   evaluators.
            if nargin < 1 || isempty(minDimensions), minDimensions = 2; end
            if nargin < 2 || isempty(maxDimensions), maxDimensions = 8; end
            if nargin < 3 || isempty(trials), trials = 1000; end
            if nargin < 4 || isempty(seed), seed = 42; end
            bad = 0;
            evaluators = nuga.validations.CGaImplementationComparisonEvaluator.runFullComparisons( ...
                trials, seed, minDimensions, maxDimensions);
            for k = 1:numel(evaluators)
                e = evaluators{k};
                f = e.failures();
                for j = 1:numel(f)
                    fprintf('n=%d %s\n', e.EuclideanDimensions, f{j});
                    bad = bad + 1;
                end
            end
            fprintf('cga-comparison: %d unexpected failures\n', bad);
        end
    end

    % =====================================================================
    methods (Hidden)
        function printIfVerbose(obj, text)
            %PRINTIFVERBOSE Python _print: print text (an empty line without argument) when Verbose.
            if obj.Verbose
                if nargin < 2
                    fprintf('\n');
                else
                    fprintf('%s\n', text);
                end
            end
        end

        % ---------------------------------------------------------------- Primitives
        function i = encodingPrimitivesInput(obj)
            %ENCODINGPRIMITIVESINPUT Input of compareEncodingPrimitives (X, C, RSq, Weight, Normal, Delta).
            i.X = obj.randomPoint();
            i.C = obj.randomPoint();
            i.RSq = obj.randomSquaredRadius();
            magnitude = 0.5 + 2.0 * obj.Random.nextDouble();
            i.Weight = magnitude * obj.randomSign();
            i.Normal = obj.randomUnitVector();
            i.Delta = 6.0 * obj.Random.nextDouble() - 3.0;
        end

        function err = encodingPrimitivesTrial(obj, b, i)
            %ENCODINGPRIMITIVESTRIAL Trial of compareEncodingPrimitives.
            p = b.bladeVector(b.point(i.X));
            err = abs(b.innerProduct(p, p)) / max(1.0, nuga.validations.CgaCommon.dot(i.X, i.X));
            err = err + obj.relativeError(b.toEuclidean(p), i.X);
            sphere = b.ipnsHyperSphere(i.C, i.RSq);
            if b.getBladeKind(sphere) ~= nuga.geometry.CGaBladeKind.ROUND
                err = obj.FAILURE_SCORE;
                return;
            end
            sphereComponents = b.decodeIpns(sphere);
            err = err + obj.relativeError(sphereComponents.Center, i.C);
            err = err + obj.scalarError(sphereComponents.SquaredRadius, i.RSq);
            err = err + obj.flag(sphereComponents.Attitude.SubspaceDimensions == obj.EuclideanDimensions);
            err = err + obj.scalarError(b.decodeIpnsWeight(b.times(sphere, i.Weight)), abs(i.Weight) * b.decodeIpnsWeight(sphere));
            onSphere = i.C + sqrt(i.RSq) * i.Normal;
            err = err + obj.flag(b.ipnsRoundContainsPoint(sphere, onSphere)) + obj.flag(~b.ipnsRoundContainsPoint(sphere, i.C));
            plane = b.ipnsHyperPlane(i.Normal, i.Delta);
            if ~b.isIpnsFlat(plane)
                err = obj.FAILURE_SCORE;
                return;
            end
            planeComponents = b.decodeIpns(plane);
            err = err + obj.relativeError(planeComponents.Center, i.Delta * i.Normal);
            err = err + obj.flag(planeComponents.Attitude.SubspaceDimensions == obj.EuclideanDimensions - 1);
            err = err + nuga.validations.CgaCommon.l2((planeComponents.Attitude.BasisMatrix.' * i.Normal));
            err = err + obj.scalarError(b.ipnsFlatDistanceToPoint(plane, i.X), abs(nuga.validations.CgaCommon.dot(i.Normal, i.X) - i.Delta));
        end

        % ---------------------------------------------------------------- Encode -> decode
        function i = encodeDecodeRoundTripInput(obj)
            %ENCODEDECODEROUNDTRIPINPUT Input of compareEncodeDecodeRoundTrip (C, RSq, Flat, Round).
            i = obj.centerRadiusFlatRoundInput();
        end

        function err = encodeDecodeRoundTripTrial(obj, b, i)
            %ENCODEDECODEROUNDTRIPTRIAL Trial of compareEncodeDecodeRoundTrip.
            [dir, flat, tan, round_] = nuga.validations.CGaImplementationComparisonEvaluator.kinds();
            foot = i.C - i.Flat.projectVector(i.C);
            err = 0.0;
            err = err + obj.componentsError(b.decodeOpns(b.opnsDirection(i.Flat)), dir, i.Flat, [], 0.0);
            err = err + obj.componentsError(b.decodeIpns(b.ipnsDirection(i.Flat)), dir, i.Flat, [], 0.0);
            err = err + obj.componentsError(b.decodeOpns(b.opnsFlat(i.C, i.Flat)), flat, i.Flat, foot, 0.0);
            err = err + obj.componentsError(b.decodeIpns(b.ipnsFlat(i.C, i.Flat)), flat, i.Flat, foot, 0.0);
            err = err + obj.componentsError(b.decodeOpns(b.opnsTangent(i.C, i.Round)), tan, i.Round, i.C, 0.0);
            err = err + obj.componentsError(b.decodeIpns(b.ipnsTangent(i.C, i.Round)), tan, i.Round, i.C, 0.0);
            err = err + obj.componentsError(b.decodeOpns(b.opnsRound(i.C, i.Round, i.RSq)), round_, i.Round, i.C, i.RSq);
            err = err + obj.componentsError(b.decodeIpns(b.ipnsRound(i.C, i.Round, i.RSq)), round_, i.Round, i.C, i.RSq);
            err = err + obj.componentsError(b.decodeOpns(b.opnsRound(i.C, i.Round, -i.RSq)), round_, i.Round, i.C, -i.RSq);
            err = err + obj.componentsError(b.decodeIpns(b.ipnsRound(i.C, i.Round, -i.RSq)), round_, i.Round, i.C, -i.RSq);
        end

        % ---------------------------------------------------------------- Duality
        function i = dualityConsistencyInput(obj)
            %DUALITYCONSISTENCYINPUT Input of compareDualityConsistency (C, RSq, Flat, Round).
            i = obj.centerRadiusFlatRoundInput();
        end

        function err = dualityConsistencyTrial(obj, b, i)
            %DUALITYCONSISTENCYTRIAL Trial of compareDualityConsistency.
            blades = {b.opnsDirection(i.Flat), b.opnsFlat(i.C, i.Flat), b.opnsTangent(i.C, i.Round), ...
                b.opnsRound(i.C, i.Round, i.RSq), b.opnsRound(i.C, i.Round, -i.RSq)};
            err = 0.0;
            for k = 1:numel(blades)
                blade = blades{k};
                opns = b.decodeOpns(blade);
                dual = b.dual(blade);
                if b.getBladeKind(dual) ~= opns.Kind
                    err = err + 1.0;
                    continue;
                end
                ipns = b.decodeIpns(dual);
                err = err + obj.attitudeError(ipns.Attitude, opns.Attitude);
                err = err + obj.scalarError(ipns.SquaredRadius, opns.SquaredRadius);
                if opns.Kind ~= nuga.geometry.CGaBladeKind.DIRECTION
                    err = err + obj.relativeError(ipns.Center, opns.Center);
                end
            end
        end

        % ---------------------------------------------------------------- Weight covariance
        function i = weightCovarianceInput(obj)
            %WEIGHTCOVARIANCEINPUT Input of compareWeightCovariance (C, RSq, Flat, Round, S).
            i = obj.centerRadiusFlatRoundInput();
            magnitude = obj.logUniform(-3.0, 3.0);
            i.S = magnitude * obj.randomSign();
        end

        function err = weightCovarianceTrial(obj, b, i)
            %WEIGHTCOVARIANCETRIAL Trial of compareWeightCovariance.
            [dir, flatKind, tan, roundKind] = nuga.validations.CGaImplementationComparisonEvaluator.kinds();
            s = i.S;
            foot = i.C - i.Flat.projectVector(i.C);
            flat = i.Flat.times(s);
            round_ = i.Round.times(s);
            err = 0.0;
            err = err + obj.componentsError(b.decodeOpns(b.times(b.opnsDirection(i.Flat), s)), dir, flat, [], 0.0);
            err = err + obj.componentsError(b.decodeIpns(b.times(b.ipnsDirection(i.Flat), s)), dir, flat, [], 0.0);
            err = err + obj.componentsError(b.decodeOpns(b.times(b.opnsFlat(i.C, i.Flat), s)), flatKind, flat, foot, 0.0);
            err = err + obj.componentsError(b.decodeIpns(b.times(b.ipnsFlat(i.C, i.Flat), s)), flatKind, flat, foot, 0.0);
            err = err + obj.componentsError(b.decodeOpns(b.times(b.opnsTangent(i.C, i.Round), s)), tan, round_, i.C, 0.0);
            err = err + obj.componentsError(b.decodeIpns(b.times(b.ipnsTangent(i.C, i.Round), s)), tan, round_, i.C, 0.0);
            err = err + obj.componentsError(b.decodeOpns(b.times(b.opnsRound(i.C, i.Round, i.RSq), s)), roundKind, round_, i.C, i.RSq);
            err = err + obj.componentsError(b.decodeIpns(b.times(b.ipnsRound(i.C, i.Round, i.RSq), s)), roundKind, round_, i.C, i.RSq);
        end

        % ---------------------------------------------------------------- Weights and normalization
        function i = weightsAndNormalizationInput(obj)
            %WEIGHTSANDNORMALIZATIONINPUT Input of compareWeightsAndNormalization (C, RSq, Flat, Round).
            i = obj.centerRadiusFlatRoundInput();
        end

        function err = weightsAndNormalizationTrial(obj, b, i)
            %WEIGHTSANDNORMALIZATIONTRIAL Trial of compareWeightsAndNormalization.
            flatWeight = i.Flat.magnitude();
            roundWeight = i.Round.magnitude();
            err = 0.0;
            cases = {b.opnsDirection(i.Flat), flatWeight, false; b.opnsFlat(i.C, i.Flat), flatWeight, false; ...
                b.opnsTangent(i.C, i.Round), roundWeight, false; b.opnsRound(i.C, i.Round, i.RSq), roundWeight, false; ...
                b.ipnsDirection(i.Flat), flatWeight, true; b.ipnsFlat(i.C, i.Flat), flatWeight, true; ...
                b.ipnsTangent(i.C, i.Round), roundWeight, true; b.ipnsRound(i.C, i.Round, i.RSq), roundWeight, true};
            for k = 1:size(cases, 1)
                [blade, weight, isIpns] = cases{k, :};
                if isIpns
                    normalized = b.normalizeIpns(blade);
                    err = err + obj.scalarError(b.decodeIpnsWeight(blade), weight);
                    err = err + obj.scalarError(b.decodeIpnsWeight(normalized), 1.0);
                    before = b.decodeIpns(blade);
                    after = b.decodeIpns(normalized);
                else
                    normalized = b.normalizeOpns(blade);
                    err = err + obj.scalarError(b.decodeOpnsWeight(blade), weight);
                    err = err + obj.scalarError(b.decodeOpnsWeight(normalized), 1.0);
                    before = b.decodeOpns(blade);
                    after = b.decodeOpns(normalized);
                end
                err = err + obj.scalarError(after.SquaredRadius, before.SquaredRadius);
                if before.Kind ~= nuga.geometry.CGaBladeKind.DIRECTION
                    err = err + obj.relativeError(after.Center, before.Center);
                end
            end
        end

        % ---------------------------------------------------------------- Blade conversions
        function i = bladeConversionsInput(obj)
            %BLADECONVERSIONSINPUT Input of compareBladeConversions (C, RSq, E).
            i.C = obj.randomPoint();
            i.RSq = obj.randomSquaredRadius();
            i.E = obj.randomAttitude(obj.randomFlatGrade());
        end

        function err = bladeConversionsTrial(obj, b, i)
            %BLADECONVERSIONSTRIAL Trial of compareBladeConversions.
            c = i.C;
            rSq = i.RSq;
            e = i.E;
            foot = c - e.projectVector(c);
            [dir, flat, tan, round_] = nuga.validations.CGaImplementationComparisonEvaluator.kinds();
            err = 0.0;
            oDir = b.opnsDirection(e);
            oFlat = b.opnsFlat(c, e);
            oTan = b.opnsTangent(c, e);
            oRound = b.opnsRound(c, e, rSq);
            err = err + obj.componentsError(b.decodeOpns(b.opnsDirectionToFlat(oDir, c)), flat, e, foot, 0.0);
            err = err + obj.componentsError(b.decodeOpns(b.opnsDirectionToTangent(oDir, c)), tan, e, c, 0.0);
            err = err + obj.componentsError(b.decodeOpns(b.opnsDirectionToRound(oDir, c, rSq)), round_, e, c, rSq);
            err = err + obj.componentsError(b.decodeOpns(b.opnsFlatToDirection(oFlat)), dir, e, [], 0.0);
            err = err + obj.componentsError(b.decodeOpns(b.opnsFlatToTangent(oFlat)), tan, e, foot, 0.0);
            err = err + obj.componentsError(b.decodeOpns(b.opnsFlatToRound(oFlat, rSq)), round_, e, foot, rSq);
            err = err + obj.componentsError(b.decodeOpns(b.opnsTangentToDirection(oTan)), dir, e, [], 0.0);
            err = err + obj.componentsError(b.decodeOpns(b.opnsTangentToFlat(oTan)), flat, e, foot, 0.0);
            err = err + obj.componentsError(b.decodeOpns(b.opnsTangentToRound(oTan, rSq)), round_, e, c, rSq);
            err = err + obj.componentsError(b.decodeOpns(b.opnsRoundToDirection(oRound)), dir, e, [], 0.0);
            err = err + obj.componentsError(b.decodeOpns(b.opnsRoundToFlat(oRound)), flat, e, foot, 0.0);
            err = err + obj.componentsError(b.decodeOpns(b.opnsRoundToTangent(oRound)), tan, e, c, 0.0);
            iDir = b.ipnsDirection(e);
            iFlat = b.ipnsFlat(c, e);
            iTan = b.ipnsTangent(c, e);
            iRound = b.ipnsRound(c, e, rSq);
            err = err + obj.componentsError(b.decodeIpns(b.ipnsDirectionToFlat(iDir, c)), flat, e, foot, 0.0);
            err = err + obj.componentsError(b.decodeIpns(b.ipnsDirectionToTangent(iDir, c)), tan, e, c, 0.0);
            err = err + obj.componentsError(b.decodeIpns(b.ipnsDirectionToRound(iDir, c, rSq)), round_, e, c, rSq);
            err = err + obj.componentsError(b.decodeIpns(b.ipnsFlatToDirection(iFlat)), dir, e, [], 0.0);
            err = err + obj.componentsError(b.decodeIpns(b.ipnsFlatToTangent(iFlat)), tan, e, foot, 0.0);
            err = err + obj.componentsError(b.decodeIpns(b.ipnsFlatToRound(iFlat, rSq)), round_, e, foot, rSq);
            err = err + obj.componentsError(b.decodeIpns(b.ipnsTangentToDirection(iTan)), dir, e, [], 0.0);
            err = err + obj.componentsError(b.decodeIpns(b.ipnsTangentToFlat(iTan)), flat, e, foot, 0.0);
            err = err + obj.componentsError(b.decodeIpns(b.ipnsTangentToRound(iTan, rSq)), round_, e, c, rSq);
            err = err + obj.componentsError(b.decodeIpns(b.ipnsRoundToDirection(iRound)), dir, e, [], 0.0);
            err = err + obj.componentsError(b.decodeIpns(b.ipnsRoundToFlat(iRound)), flat, e, foot, 0.0);
            err = err + obj.componentsError(b.decodeIpns(b.ipnsRoundToTangent(iRound)), tan, e, c, 0.0);
        end

        % ---------------------------------------------------------------- Construction from points
        function i = constructionFromPointsInput(obj)
            %CONSTRUCTIONFROMPOINTSINPUT Input of compareConstructionFromPoints.
            %   Fields QRound, C, Radius, RoundPoints (columns), QFlat, Foot, FlatPoints (columns), QNormal, Delta.
            kRound = obj.randomRoundGrade();
            qRound = obj.randomOrthonormalBasis(kRound);
            c = obj.randomPoint();
            radius = sqrt(obj.randomSquaredRadius());
            roundPoints = zeros(obj.EuclideanDimensions, kRound + 1);
            for j = 0:kRound
                if kRound == 1
                    if j == 0
                        y = 1.0;
                    else
                        y = -1.0;
                    end
                else
                    y = obj.randomUnitVectorK(kRound);
                end
                roundPoints(:, j + 1) = c + radius * (qRound * y);
            end
            qFlat = obj.randomOrthonormalBasis(obj.randomFlatGrade());
            flatPoint = obj.randomPoint();
            flatPoints = obj.affinelyIndependentPoints(flatPoint, qFlat);
            qNormal = obj.randomOrthonormalBasis(1 + obj.Random.next(obj.EuclideanDimensions - 1));
            delta = 6.0 * obj.Random.nextDouble() - 3.0;
            i = struct('QRound', qRound, 'C', c, 'Radius', radius, 'RoundPoints', roundPoints, 'QFlat', qFlat, ...
                'Foot', obj.footPoint(qFlat, flatPoint), 'FlatPoints', flatPoints, 'QNormal', qNormal, 'Delta', delta);
        end

        function err = constructionFromPointsTrial(obj, b, i)
            %CONSTRUCTIONFROMPOINTSTRIAL Trial of compareConstructionFromPoints.
            roundKind = nuga.geometry.CGaBladeKind.ROUND;
            rSq = i.Radius * i.Radius;
            err = 0.0;
            for isIpns = [false, true]
                if isIpns
                    real = b.ipnsRealRound(i.RoundPoints);
                else
                    real = b.opnsRealRound(i.RoundPoints);
                end
                if b.getBladeKind(real) ~= roundKind
                    err = obj.FAILURE_SCORE;
                    return;
                end
                if isIpns
                    components = b.decodeIpns(real);
                else
                    components = b.decodeOpns(real);
                end
                err = err + obj.relativeError(components.Center, i.C);
                err = err + obj.scalarError(components.SquaredRadius, rSq);
                err = err + obj.subspaceError(components.Attitude, i.QRound);
                for j = 1:size(i.RoundPoints, 2)
                    p = i.RoundPoints(:, j);
                    if isIpns
                        err = err + obj.flag(b.ipnsRoundContainsPoint(real, p));
                    else
                        err = err + obj.flag(b.opnsRoundContainsPoint(real, p));
                    end
                end
                if isIpns
                    imaginary = b.ipnsImaginaryRound(i.RoundPoints);
                else
                    imaginary = b.opnsImaginaryRound(i.RoundPoints);
                end
                if b.getBladeKind(imaginary) ~= roundKind
                    err = obj.FAILURE_SCORE;
                    return;
                end
                if isIpns
                    imaginaryComponents = b.decodeIpns(imaginary);
                else
                    imaginaryComponents = b.decodeOpns(imaginary);
                end
                err = err + obj.relativeError(imaginaryComponents.Center, i.C);
                err = err + obj.scalarError(imaginaryComponents.SquaredRadius, -rSq);
            end
            opnsFlat = b.opnsFlatFromPoints(i.FlatPoints);
            if ~b.isOpnsFlat(opnsFlat)
                err = obj.FAILURE_SCORE;
                return;
            end
            opnsFlatComponents = b.decodeOpns(opnsFlat);
            err = err + obj.relativeError(opnsFlatComponents.Center, i.Foot);
            err = err + obj.subspaceError(opnsFlatComponents.Attitude, i.QFlat);
            for j = 1:size(i.FlatPoints, 2)
                err = err + obj.flag(b.opnsFlatContainsPoint(opnsFlat, i.FlatPoints(:, j)));
            end
            ipnsFlat = b.ipnsFlatFromPoints(i.FlatPoints);
            if ~b.isIpnsFlat(ipnsFlat)
                err = obj.FAILURE_SCORE;
                return;
            end
            ipnsFlatComponents = b.decodeIpns(ipnsFlat);
            err = err + obj.relativeError(ipnsFlatComponents.Center, i.Foot);
            err = err + obj.subspaceError(ipnsFlatComponents.Attitude, i.QFlat);
            for j = 1:size(i.FlatPoints, 2)
                err = err + obj.flag(b.ipnsFlatContainsPoint(ipnsFlat, i.FlatPoints(:, j)));
            end
            normal = obj.Euclidean.subspace(i.QNormal, 1.0, true);
            byDistance = b.ipnsFlatFromNormal(i.Delta, normal);
            if ~b.isIpnsFlat(byDistance)
                err = obj.FAILURE_SCORE;
                return;
            end
            byDistanceComponents = b.decodeIpns(byDistance);
            err = err + obj.relativeError(byDistanceComponents.Center, i.Delta * i.QNormal(:, 1));
            err = err + obj.flag(byDistanceComponents.Attitude.SubspaceDimensions == obj.EuclideanDimensions - size(i.QNormal, 2));
            if byDistanceComponents.Attitude.SubspaceDimensions > 0
                err = err + nuga.validations.CgaCommon.fro((i.QNormal.' * byDistanceComponents.Attitude.BasisMatrix));
            end
        end

        % ---------------------------------------------------------------- Containment and distances
        function i = containmentAndDistancesInput(obj)
            %CONTAINMENTANDDISTANCESINPUT Input of compareContainmentAndDistances.
            %   Fields C, X, QRound, Radius, RoundDirection, QFlat, FlatOffset, Tangent.
            kRound = obj.randomRoundGrade();
            qRound = obj.randomOrthonormalBasis(kRound);
            kFlat = obj.randomFlatGrade();
            qFlat = obj.randomOrthonormalBasis(kFlat);
            i.C = obj.randomPoint();
            i.X = obj.randomPoint();
            i.QRound = qRound;
            i.Radius = sqrt(obj.randomSquaredRadius());
            i.RoundDirection = obj.randomUnitVectorK(kRound);
            i.QFlat = qFlat;
            i.FlatOffset = obj.Random.getMathNetRealVector(kFlat, 5.0);
            i.Tangent = obj.randomAttitude(obj.randomRoundGrade());
        end

        function err = containmentAndDistancesTrial(obj, b, i)
            %CONTAINMENTANDDISTANCESTRIAL Trial of compareContainmentAndDistances.
            err = 0.0;
            roundAttitude = obj.Euclidean.subspace(i.QRound, 1.0, true);
            opnsRound = b.opnsRound(i.C, roundAttitude, i.Radius * i.Radius);
            ipnsRound = b.ipnsRound(i.C, roundAttitude, i.Radius * i.Radius);
            onRound = i.C + i.Radius * (i.QRound * i.RoundDirection);
            roundDistance = obj.distanceToRound(i.QRound, i.C, i.Radius, i.X);
            err = err + obj.flag(b.opnsRoundContainsPoint(opnsRound, onRound)) + obj.flag(~b.opnsRoundContainsPoint(opnsRound, i.X));
            err = err + obj.flag(b.ipnsRoundContainsPoint(ipnsRound, onRound)) + obj.flag(~b.ipnsRoundContainsPoint(ipnsRound, i.X));
            err = err + obj.scalarError(b.opnsRoundDistanceToPoint(opnsRound, i.X), roundDistance);
            err = err + obj.scalarError(b.ipnsRoundDistanceToPoint(ipnsRound, i.X), roundDistance);
            err = err + b.opnsRoundDistanceToPoint(opnsRound, onRound) + b.ipnsRoundDistanceToPoint(ipnsRound, onRound);
            flatAttitude = obj.Euclidean.subspace(i.QFlat, 1.0, true);
            opnsFlat = b.opnsFlat(i.C, flatAttitude);
            ipnsFlat = b.ipnsFlat(i.C, flatAttitude);
            onFlat = i.C + i.QFlat * i.FlatOffset;
            offset = i.X - i.C;
            flatDistance = nuga.validations.CgaCommon.l2((offset - obj.projectOnto(i.QFlat, offset)));
            err = err + obj.flag(b.opnsFlatContainsPoint(opnsFlat, onFlat)) + obj.flag(~b.opnsFlatContainsPoint(opnsFlat, i.X));
            err = err + obj.flag(b.ipnsFlatContainsPoint(ipnsFlat, onFlat)) + obj.flag(~b.ipnsFlatContainsPoint(ipnsFlat, i.X));
            err = err + obj.scalarError(b.opnsFlatDistanceToPoint(opnsFlat, i.X), flatDistance);
            err = err + obj.scalarError(b.ipnsFlatDistanceToPoint(ipnsFlat, i.X), flatDistance);
            tangentDistance = nuga.validations.CgaCommon.l2((i.X - i.C));
            err = err + obj.scalarError(b.opnsTangentDistanceToPoint(b.opnsTangent(i.C, i.Tangent), i.X), tangentDistance);
            err = err + obj.scalarError(b.ipnsTangentDistanceToPoint(b.ipnsTangent(i.C, i.Tangent), i.X), tangentDistance);
        end

        % ---------------------------------------------------------------- Rigid-motion covariance
        function i = rigidMotionCovarianceInput(obj)
            %RIGIDMOTIONCOVARIANCEINPUT Input of compareRigidMotionCovariance (Motion, C, RSq, Flat, Round).
            motion = cell(1, 5);
            [motion{:}] = obj.randomMotion(false);
            i.Motion = motion;
            i.C = obj.randomPoint();
            i.RSq = obj.randomSquaredRadius();
            i.Flat = obj.randomAttitude(obj.randomFlatGrade());
            i.Round = obj.randomAttitude(obj.randomRoundGrade());
        end

        function err = rigidMotionCovarianceTrial(obj, b, i)
            %RIGIDMOTIONCOVARIANCETRIAL Trial of compareRigidMotionCovariance.
            [dir, flatKind, tan, roundKind] = nuga.validations.CGaImplementationComparisonEvaluator.kinds();
            [~, t, plane, delta, radians] = i.Motion{:};
            motion = b.scaledRigidBodyMotion(1.0, t, plane, delta, nuga.validations.CgaCommon.rad(radians));
            u = plane.basisVector(1);
            v = plane.basisVector(2);
            signedAngle = nuga.validations.CgaCommon.sign(plane.Weight) * radians;
            pivot = delta * u;
            movedFlat = obj.rotateAttitude(i.Flat, u, v, signedAngle);
            movedRound = obj.rotateAttitude(i.Round, u, v, signedAngle);
            movedCenter = pivot + obj.rotateInPlane(i.C - pivot, u, v, signedAngle) + t;
            movedFoot = movedCenter - movedFlat.projectVector(movedCenter);
            err = 0.0;
            err = err + obj.componentsError(b.decodeOpns(b.mapSubspace(motion, b.opnsDirection(i.Flat))), dir, movedFlat, [], 0.0);
            err = err + obj.componentsError(b.decodeIpns(b.mapSubspace(motion, b.ipnsDirection(i.Flat))), dir, movedFlat, [], 0.0);
            err = err + obj.componentsError(b.decodeOpns(b.mapSubspace(motion, b.opnsFlat(i.C, i.Flat))), flatKind, movedFlat, movedFoot, 0.0);
            err = err + obj.componentsError(b.decodeIpns(b.mapSubspace(motion, b.ipnsFlat(i.C, i.Flat))), flatKind, movedFlat, movedFoot, 0.0);
            err = err + obj.componentsError(b.decodeOpns(b.mapSubspace(motion, b.opnsTangent(i.C, i.Round))), tan, movedRound, movedCenter, 0.0);
            err = err + obj.componentsError(b.decodeIpns(b.mapSubspace(motion, b.ipnsTangent(i.C, i.Round))), tan, movedRound, movedCenter, 0.0);
            err = err + obj.componentsError(b.decodeOpns(b.mapSubspace(motion, b.opnsRound(i.C, i.Round, i.RSq))), roundKind, movedRound, movedCenter, i.RSq);
            err = err + obj.componentsError(b.decodeIpns(b.mapSubspace(motion, b.ipnsRound(i.C, i.Round, i.RSq))), roundKind, movedRound, movedCenter, i.RSq);
        end

        % ---------------------------------------------------------------- Similitude covariance
        function i = similitudeCovarianceInput(obj)
            %SIMILITUDECOVARIANCEINPUT Input of compareSimilitudeCovariance (Motion, C, RSq, QRound, QFlat).
            motion = cell(1, 5);
            [motion{:}] = obj.randomMotion(true);
            i.Motion = motion;
            i.C = obj.randomPoint();
            i.RSq = obj.randomSquaredRadius();
            i.QRound = obj.randomOrthonormalBasis(obj.randomRoundGrade());
            i.QFlat = obj.randomOrthonormalBasis(obj.randomFlatGrade());
        end

        function err = similitudeCovarianceTrial(obj, b, i)
            %SIMILITUDECOVARIANCETRIAL Trial of compareSimilitudeCovariance.
            [~, flatKind, tan, roundKind] = nuga.validations.CGaImplementationComparisonEvaluator.kinds();
            [s, t, plane, ~, radians] = i.Motion{:};
            map = b.scaledRigidBodyMotion(s, t, plane, 0.0, nuga.validations.CgaCommon.rad(radians));
            u = plane.basisVector(1);
            v = plane.basisVector(2);
            signedAngle = nuga.validations.CgaCommon.sign(plane.Weight) * radians;
            roundAttitude = obj.Euclidean.subspace(i.QRound, 1.0, true);
            flatAttitude = obj.Euclidean.subspace(i.QFlat, 1.0, true);
            movedRoundBasis = obj.rotateAttitude(roundAttitude, u, v, signedAngle).BasisMatrix;
            movedFlatBasis = obj.rotateAttitude(flatAttitude, u, v, signedAngle).BasisMatrix;
            movedCenter = s * obj.rotateInPlane(i.C, u, v, signedAngle) + t;
            movedFoot = obj.footPoint(movedFlatBasis, movedCenter);
            err = 0.0;
            list = {b.decodeOpns(b.mapSubspace(map, b.opnsRound(i.C, roundAttitude, i.RSq))), ...
                b.decodeIpns(b.mapSubspace(map, b.ipnsRound(i.C, roundAttitude, i.RSq)))};
            for k = 1:numel(list)
                components = list{k};
                err = err + obj.flag(components.Kind == roundKind);
                err = err + obj.relativeError(components.Center, movedCenter);
                err = err + obj.scalarError(components.SquaredRadius, s * s * i.RSq);
                err = err + obj.subspaceError(components.Attitude, movedRoundBasis);
            end
            list = {b.decodeOpns(b.mapSubspace(map, b.opnsFlat(i.C, flatAttitude))), ...
                b.decodeIpns(b.mapSubspace(map, b.ipnsFlat(i.C, flatAttitude)))};
            for k = 1:numel(list)
                components = list{k};
                err = err + obj.flag(components.Kind == flatKind);
                err = err + obj.relativeError(components.Center, movedFoot);
                err = err + obj.subspaceError(components.Attitude, movedFlatBasis);
            end
            list = {b.decodeOpns(b.mapSubspace(map, b.opnsTangent(i.C, roundAttitude))), ...
                b.decodeIpns(b.mapSubspace(map, b.ipnsTangent(i.C, roundAttitude)))};
            for k = 1:numel(list)
                components = list{k};
                err = err + obj.flag(components.Kind == tan);
                err = err + obj.relativeError(components.Center, movedCenter);
                err = err + obj.subspaceError(components.Attitude, movedRoundBasis);
            end
        end

        % ---------------------------------------------------------------- Euclidean motions
        function i = euclideanMotionsInput(obj)
            %EUCLIDEANMOTIONSINPUT Input of compareEuclideanMotions.
            %   Fields X, T1, T2, U, V, Radians, Plane, Rotation, Scale, Pivot, Isometry,
            %   SimilitudeScale, From, To, Axis, Center, ScrewDistance.
            [u, v] = obj.randomOrthonormalPair();
            [a, c] = obj.randomOrthonormalPair();
            isometry = eye(obj.EuclideanDimensions);
            theta = obj.Random.nextDouble() * pi;
            isometry(1, 1) = cos(theta);
            isometry(1, 2) = -sin(theta);
            isometry(2, 1) = sin(theta);
            isometry(2, 2) = cos(theta);
            i.X = obj.randomPoint();
            i.T1 = obj.randomVector(2.0);
            i.T2 = obj.randomVector(2.0);
            i.U = u;
            i.V = v;
            i.Radians = obj.Random.nextDouble() * pi * 2.0;
            i.Plane = obj.Euclidean.subspace(nuga.validations.CgaCommon.columns(a, c));
            i.Rotation = obj.Euclidean.randomOrthonormalMatrix(obj.Random.Generator);
            i.Scale = obj.Random.nextDouble() * 2.0 + 0.5;
            i.Pivot = 2.0 * obj.Random.nextDouble() - 1.0;
            i.Isometry = isometry;
            magnitude = obj.Random.nextDouble() * 2.0 + 0.5;
            i.SimilitudeScale = magnitude * obj.randomSign();
            i.From = obj.randomPoint();
            i.To = obj.randomPoint();
            i.Axis = obj.randomUnitVector();
            i.Center = obj.randomPoint();
            i.ScrewDistance = 4.0 * obj.Random.nextDouble() - 2.0;
        end

        function err = euclideanMotionsTrial(obj, b, i)
            %EUCLIDEANMOTIONSTRIAL Trial of compareEuclideanMotions.
            x = i.X;
            angle = nuga.validations.CgaCommon.rad(i.Radians);
            err = 0.0;
            t1 = b.translation(i.T1);
            t2 = b.translation(i.T2);
            err = err + obj.relativeError(obj.mapPoint(b, t1, x), x + i.T1);
            err = err + obj.relativeError(obj.mapPoint(b, b.compose(t1, t2), x), x + i.T1 + i.T2);
            err = err + obj.relativeError(obj.mapPoint(b, b.inverse(t1), x), x - i.T1);
            err = err + obj.relativeError(obj.mapPoint(b, b.translationFromPoints(i.From, i.To), i.From), i.To);
            err = err + obj.relativeError(obj.mapPoint(b, b.pgaTranslationFromPoints(i.From, i.To), i.From), i.To);
            err = err + obj.flag(mod(b.reflectionCount(t1), 2) == 0);
            err = err + obj.relativeError(obj.mapPoint(b, b.rotation(i.U, i.V, angle), x), obj.rotateInPlane(x, i.U, i.V, i.Radians));
            p0 = i.Plane.basisVector(1);
            p1 = i.Plane.basisVector(2);
            signedAngle = nuga.validations.CgaCommon.sign(i.Plane.Weight) * i.Radians;
            err = err + obj.relativeError(obj.mapPoint(b, b.rotationInPlane(i.Plane, angle), x), obj.rotateInPlane(x, p0, p1, signedAngle));
            err = err + obj.relativeError(obj.mapPoint(b, b.rotationFromMatrix(i.Rotation), x), i.Rotation * x);
            pivot = i.Pivot * p0;
            expected = i.Scale * (pivot + obj.rotateInPlane(x - pivot, p0, p1, signedAngle)) + i.T1;
            err = err + obj.relativeError(obj.mapPoint(b, b.scaledRigidBodyMotion(i.Scale, i.T1, i.Plane, i.Pivot, angle), x), expected);
            err = err + obj.relativeError(obj.mapPoint(b, b.pgaRigidBodyMotion(i.T1, i.Plane, i.Pivot, angle), x), ...
                pivot + obj.rotateInPlane(x - pivot, p0, p1, signedAngle) + i.T1);
            similitude = obj.Euclidean.similitudeFromIsometryMatrix(i.Isometry, i.SimilitudeScale);
            err = err + obj.relativeError(obj.mapPoint(b, b.embedEuclideanSimilitude(similitude), x), i.SimilitudeScale * (i.Isometry * x));
            if obj.EuclideanDimensions == 2
                c2 = [i.Center(1); i.Center(2)];
                err = err + obj.relativeError(obj.mapPoint(b, b.rotation2d(angle), x), ...
                    obj.rotateInPlane(x, obj.unitBasisVector(1), obj.unitBasisVector(2), i.Radians));
                err = err + obj.relativeError(obj.mapPoint(b, b.rotationAroundPoint2d(c2, angle), x), ...
                    i.Center + obj.rotateInPlane(x - i.Center, obj.unitBasisVector(1), obj.unitBasisVector(2), i.Radians));
            elseif obj.EuclideanDimensions == 3
                axis = [i.Axis(1); i.Axis(2); i.Axis(3)];
                point = [i.Center(1); i.Center(2); i.Center(3)];
                [e1, e2] = obj.planeOrthogonalTo3d(i.Axis);
                rotated = obj.rotateInPlane(x, e1, e2, i.Radians);
                err = err + obj.relativeError(obj.mapPoint(b, b.rotation3d(axis, angle), x), rotated);
                aroundAxis = i.Center + obj.rotateInPlane(x - i.Center, e1, e2, i.Radians);
                err = err + obj.relativeError(obj.mapPoint(b, b.rotationAroundAxis3d(point, axis, angle), x), aroundAxis);
                err = err + obj.relativeError(obj.mapPoint(b, b.screwMotion3d(point, axis, angle, i.ScrewDistance), x), ...
                    aroundAxis + i.ScrewDistance * i.Axis);
                offset = x - i.Center;
                along = nuga.validations.CgaCommon.dot(offset, i.Axis) * i.Axis;
                err = err + obj.relativeError(obj.mapPoint(b, b.pgaLineReflection3d(point, axis), x), i.Center + 2.0 * along - offset);
            end
        end

        % ---------------------------------------------------------------- Conformal maps
        function i = conformalMapsInput(obj)
            %CONFORMALMAPSINPUT Input of compareConformalMaps.
            %   Fields X, Center, RSq, Scale, Transversion, Near, Source, Sink, Factor, Normal,
            %   UnitNormal, Distance, Glide, Radians, CircleDirection.
            source = obj.randomPoint();
            sinkDirection = obj.randomUnitVector();
            sink = source + sinkDirection * (1.0 + 4.0 * obj.Random.nextDouble());
            unitNormal = obj.randomUnitVector();
            x = obj.randomPoint();
            center = obj.randomPoint();
            while nuga.validations.CgaCommon.l2((x - center)) < 1e-2 || nuga.validations.CgaCommon.l2((x - sink)) < 1e-2
                x = obj.randomPoint();
            end
            i.X = x;
            i.Center = center;
            i.RSq = obj.randomSquaredRadius();
            i.Scale = obj.Random.nextDouble() * 2.0 + 0.5;
            i.Transversion = obj.randomVector(0.2);
            i.Near = obj.randomVector(2.0);
            i.Source = source;
            i.Sink = sink;
            i.Factor = 2.0 * obj.Random.nextDouble() - 1.0;
            i.Normal = obj.randomNonZeroVector(2.0);
            i.UnitNormal = unitNormal;
            i.Distance = 6.0 * obj.Random.nextDouble() - 3.0;
            glideLength = 2.0 * obj.Random.nextDouble();
            i.Glide = glideLength * obj.randomUnitOrthogonalTo(unitNormal);
            i.Radians = obj.Random.nextDouble() * pi;
            i.CircleDirection = obj.randomUnitOrthogonalTo(unitNormal);
        end

        function err = conformalMapsTrial(obj, b, i)
            %CONFORMALMAPSTRIAL Trial of compareConformalMaps.
            l2 = @nuga.validations.CgaCommon.l2;
            dot = @nuga.validations.CgaCommon.dot;
            x = i.X;
            err = 0.0;
            err = err + obj.relativeError(obj.mapPoint(b, b.scaling(i.Scale), x), i.Scale * x);
            err = err + obj.relativeError(obj.mapPoint(b, b.scalingAbout(i.Center, i.Scale), x), i.Center + i.Scale * (x - i.Center));
            dilation = b.dilation(i.Scale, i.Center);
            err = err + obj.relativeError(obj.mapPoint(b, dilation, i.Center), i.Center);
            err = err + obj.scalarError(l2((obj.mapPoint(b, dilation, x) - i.Center)), i.Scale * l2((x - i.Center)));
            y = i.Near;
            ySq = dot(y, y);
            v = i.Transversion;
            transversion = b.transversion(v);
            err = err + obj.relativeError(obj.mapPoint(b, transversion, y), (y + ySq * v) / (1.0 + 2.0 * dot(v, y) + dot(v, v) * ySq));
            err = err + obj.flag(mod(b.reflectionCount(transversion), 2) == 0);
            offset = x - i.Center;
            err = err + obj.relativeError(obj.mapPoint(b, b.sphericalInversion(i.Center, i.RSq), x), i.Center + i.RSq / dot(offset, offset) * offset);
            loxodromic = b.loxodromic(i.Source, i.Sink, i.Factor);
            err = err + obj.relativeError(obj.mapPoint(b, loxodromic, i.Source), i.Source);
            err = err + obj.relativeError(obj.mapPoint(b, loxodromic, i.Sink), i.Sink);
            image = obj.mapPoint(b, loxodromic, x);
            ratioX = l2((x - i.Source)) / l2((x - i.Sink));
            ratioY = l2((image - i.Source)) / l2((image - i.Sink));
            err = err + abs(ratioY / ratioX - exp(i.Factor));
            err = err + obj.relativeError(obj.mapPoint(b, b.loxodromicScaleShift(i.Normal, i.Distance, i.Scale), x), ...
                i.Scale * x + i.Distance / l2(i.Normal) * i.Normal);
            n = i.UnitNormal;
            err = err + obj.relativeError(obj.mapPoint(b, b.hyperPlaneReflection(n, i.Distance), x), x - 2.0 * (dot(n, x) - i.Distance) * n);
            err = err + obj.relativeError(obj.mapPoint(b, b.originHyperPlaneReflection(i.Normal), x), ...
                x - 2.0 * dot(i.Normal, x) / dot(i.Normal, i.Normal) * i.Normal);
            err = err + obj.relativeError(obj.mapPoint(b, b.pointReflection(i.Center), x), 2.0 * i.Center - x);
            err = err + obj.relativeError(obj.mapPoint(b, b.originReflection(), x), -x);
            err = err + obj.relativeError(obj.mapPoint(b, b.pgaGlideReflection(n, i.Distance, i.Glide), x), ...
                x - 2.0 * (dot(n, x) - i.Distance) * n + i.Glide);
            if obj.EuclideanDimensions >= 3
                radius = sqrt(i.RSq);
                circlePoint = i.Center + radius * i.CircleDirection;
                angle = nuga.validations.CgaCommon.rad(i.Radians);
                planeBlade = obj.Euclidean.vector(n).gaUndual();
                planeDistance = dot(n, i.Center);
                rotor = b.circularRotation(i.Center, radius, n, angle);
                rotor2 = b.circularRotation(i.Center, radius, n, nuga.validations.CgaCommon.rad(2.0 * i.Radians));
                err = err + obj.relativeError(obj.mapPoint(b, rotor, circlePoint), circlePoint);
                err = err + obj.relativeError(obj.mapPoint(b, rotor, obj.mapPoint(b, rotor, x)), obj.mapPoint(b, rotor2, x));
                err = err + obj.relativeError(obj.mapPoint(b, b.circularRotationFromPlane(i.Center, i.RSq, planeBlade, ...
                    planeDistance, angle), x), obj.mapPoint(b, rotor, x));
                reflector = b.circleReflection(i.Center, i.RSq, planeBlade, planeDistance);
                err = err + obj.relativeError(obj.mapPoint(b, reflector, circlePoint), circlePoint);
                err = err + obj.relativeError(obj.mapPoint(b, reflector, obj.mapPoint(b, reflector, x)), x);
            end
        end

        % ---------------------------------------------------------------- Plane alignment
        function i = planeAlignmentInput(obj, flip)
            %PLANEALIGNMENTINPUT Input of comparePlaneAlignment (Na, Da, Nb, Db); flip makes Nb = -Na.
            normalA = obj.randomUnitVector();
            if flip
                normalB = -normalA;
            else
                normalB = obj.randomUnitVector();
            end
            i.Na = normalA;
            i.Da = 3.0 * obj.Random.nextDouble();
            i.Nb = normalB;
            i.Db = 3.0 * obj.Random.nextDouble();
        end

        function err = planeAlignmentTrial(obj, b, i)
            %PLANEALIGNMENTTRIAL Trial of comparePlaneAlignment.
            motor = b.pgaMotorToAlignPlanes(i.Na, i.Da, i.Nb, i.Db);
            err = obj.flag(mod(b.reflectionCount(motor), 2) == 0);
            image = b.toCanonicalVector(b.mapVector(motor, b.bladeVector(b.ipnsHyperPlane(i.Na, i.Da))));
            image = image / nuga.validations.CgaCommon.l2(image(1:obj.EuclideanDimensions));
            err = err + obj.relativeError(image, b.toCanonicalVector(b.bladeVector(b.ipnsHyperPlane(i.Nb, i.Db))));
        end

        % ---------------------------------------------------------------- Versor metric consistency
        function i = versorMetricConsistencyInput(obj)
            %VERSORMETRICCONSISTENCYINPUT Input of compareVersorMetricConsistency.
            %   Fields U, V, Radians, Plane, Normal, Center, Source, Sink, T, W, Scale, RSq, Factor,
            %   Rotation, Glide, NormalB, P, Q (P, Q: (n + 2) x 32 canonical probe vectors as columns).
            [u, v] = obj.randomOrthonormalPair();
            normal = obj.randomUnitVector();
            source = obj.randomPoint();
            count = 32;
            p = zeros(obj.EuclideanDimensions + 2, count);
            q = zeros(obj.EuclideanDimensions + 2, count);
            for j = 1:count
                p(:, j) = obj.Random.getMathNetRealVector(obj.EuclideanDimensions + 2, 1.0);
                q(:, j) = obj.Random.getMathNetRealVector(obj.EuclideanDimensions + 2, 1.0);
            end
            i.U = u;
            i.V = v;
            i.Radians = obj.Random.nextDouble() * pi * 2.0;
            i.Plane = obj.Euclidean.subspace(nuga.validations.CgaCommon.columns(u, v));
            i.Normal = normal;
            i.Center = obj.randomPoint();
            i.Source = source;
            sinkDirection = obj.randomUnitVector();
            i.Sink = source + sinkDirection * (1.0 + obj.Random.nextDouble());
            i.T = obj.randomVector(2.0);
            i.W = obj.randomVector(0.2);
            i.Scale = obj.Random.nextDouble() * 2.0 + 0.5;
            i.RSq = obj.randomSquaredRadius();
            i.Factor = 2.0 * obj.Random.nextDouble() - 1.0;
            i.Rotation = obj.Euclidean.randomOrthonormalMatrix(obj.Random.Generator);
            i.Glide = 2.0 * obj.randomUnitOrthogonalTo(normal);
            i.NormalB = obj.randomUnitVector();
            i.P = p;
            i.Q = q;
        end

        function err = versorMetricConsistencyTrial(obj, b, i)
            %VERSORMETRICCONSISTENCYTRIAL Trial of compareVersorMetricConsistency.
            l2 = @nuga.validations.CgaCommon.l2;
            angle = nuga.validations.CgaCommon.rad(i.Radians);
            versors = obj.versorZoo(b, i.U, i.V, angle, i.Plane, i.Normal, i.Center, i.Source, i.Sink, i.T, i.W, ...
                i.Scale, i.RSq, i.Factor, i.Rotation, i.Glide, i.NormalB);
            err = 0.0;
            j = 0;
            for k = 1:numel(versors)
                versor = versors{k};
                pc = i.P(:, j + 1);
                qc = i.Q(:, j + 1);
                j = mod(j + 1, size(i.P, 2));
                p = b.fromCanonicalVector(pc);
                q = b.fromCanonicalVector(qc);
                vp = b.mapVector(versor, p);
                vq = b.mapVector(versor, q);
                s = b.scalingFactor(versor);
                vNormSq = max(1.0, nuga.validations.CgaCommon.fro(b.canonicalSimilarityMatrix(versor)) ^ 2);
                err = err + abs(b.innerProduct(vp, vq) - s * s * b.innerProduct(p, q)) / (vNormSq * max(1.0, l2(pc) * l2(qc)));
                err = err + l2(b.toCanonicalVector(b.mapVector(b.inverse(versor), vp) - p)) / (vNormSq * max(1.0, l2(pc)));
            end
        end

        % ---------------------------------------------------------------- Stress tests
        function i = farFromOriginStressInput(obj)
            %FARFROMORIGINSTRESSINPUT Input of compareFarFromOriginStress (C, RSq, Round, Flat, T).
            direction = obj.randomUnitVector();
            i.C = direction * obj.logUniform(1.0, 6.0);
            i.RSq = obj.randomSquaredRadius();
            i.Round = obj.randomAttitude(obj.randomRoundGrade());
            i.Flat = obj.randomAttitude(obj.randomFlatGrade());
            direction = obj.randomUnitVector();
            i.T = direction * obj.logUniform(1.0, 6.0);
        end

        function err = farFromOriginStressTrial(obj, b, i)
            %FARFROMORIGINSTRESSTRIAL Trial of compareFarFromOriginStress.
            l2 = @nuga.validations.CgaCommon.l2;
            cNorm = l2(i.C);
            radiusScale = max(1.0, cNorm * cNorm);
            err = 0.0;
            for isIpns = [false, true]
                if isIpns
                    round_ = b.ipnsRound(i.C, i.Round, i.RSq);
                else
                    round_ = b.opnsRound(i.C, i.Round, i.RSq);
                end
                % The square of a real round is r^2 against a blade of size |c|^2: far from the origin
                % its kind cannot be told from TANGENT, so both are accepted for r^2 > 0.
                kind = b.getBladeKind(round_);
                accepted = kind == nuga.geometry.CGaBladeKind.ROUND ...
                    || (i.RSq > 0.0 && kind == nuga.geometry.CGaBladeKind.TANGENT);
                if ~accepted
                    err = err + 1.0;
                    continue;
                end
                if isIpns
                    components = b.decodeIpns(round_);
                else
                    components = b.decodeOpns(round_);
                end
                err = err + l2((components.Center - i.C)) / cNorm;
                err = err + abs(components.SquaredRadius - i.RSq) / radiusScale;
                err = err + obj.attitudeError(components.Attitude, i.Round);
                if isIpns
                    flat = b.ipnsFlat(i.C, i.Flat);
                else
                    flat = b.opnsFlat(i.C, i.Flat);
                end
                if b.getBladeKind(flat) ~= nuga.geometry.CGaBladeKind.FLAT
                    err = err + 1.0;
                    continue;
                end
                if isIpns
                    flatComponents = b.decodeIpns(flat);
                else
                    flatComponents = b.decodeOpns(flat);
                end
                foot = i.C - i.Flat.projectVector(i.C);
                err = err + l2((flatComponents.Center - foot)) / cNorm;
                err = err + obj.attitudeError(flatComponents.Attitude, i.Flat);
            end
            image = obj.mapPoint(b, b.translation(i.T), i.C);
            err = err + l2((image - (i.C + i.T))) / max(cNorm, l2(i.T));
        end

        function i = smallRadiusStressInput(obj)
            %SMALLRADIUSSTRESSINPUT Input of compareSmallRadiusStress (C, RSq, Round, X, Offset).
            i.C = obj.randomPoint();
            i.RSq = obj.logUniform(-10.0, 0.0);
            i.Round = obj.randomAttitude(obj.randomRoundGrade());
            i.X = obj.randomPoint();
            direction = obj.randomUnitVector();
            i.Offset = direction * obj.logUniform(-8.0, 0.0);
        end

        function err = smallRadiusStressTrial(obj, b, i)
            %SMALLRADIUSSTRESSTRIAL Trial of compareSmallRadiusStress.
            err = 0.0;
            for isIpns = [false, true]
                if isIpns
                    round_ = b.ipnsRound(i.C, i.Round, i.RSq);
                else
                    round_ = b.opnsRound(i.C, i.Round, i.RSq);
                end
                if b.getBladeKind(round_) ~= nuga.geometry.CGaBladeKind.ROUND
                    err = err + 1.0;
                    continue;
                end
                if isIpns
                    components = b.decodeIpns(round_);
                else
                    components = b.decodeOpns(round_);
                end
                err = err + obj.strictRelativeError(components.SquaredRadius, i.RSq);
                err = err + obj.relativeError(components.Center, i.C);
            end
            y = i.X + i.Offset;
            p = b.bladeVector(b.point(i.X));
            q = b.bladeVector(b.point(y));
            dSq = nuga.validations.CgaCommon.dot(i.Offset, i.Offset);
            err = err + obj.strictRelativeError(-2.0 * b.innerProduct(p, q), dSq);
        end

        % ---------------------------------------------------------------- shared input helpers
        function i = centerRadiusFlatRoundInput(obj)
            %CENTERRADIUSFLATROUNDINPUT Python _ns(c=random_point(), r_sq=..., flat=random_attitude(...), round=...).
            i.C = obj.randomPoint();
            i.RSq = obj.randomSquaredRadius();
            i.Flat = obj.randomAttitude(obj.randomFlatGrade());
            i.Round = obj.randomAttitude(obj.randomRoundGrade());
        end

        function s = randomSign(obj)
            %RANDOMSIGN Python (-1.0 if next_double() < 0.5 else 1.0).
            if obj.Random.nextDouble() < 0.5
                s = -1.0;
            else
                s = 1.0;
            end
        end
    end

    methods (Static, Hidden)
        function [dir, flat, tan, round_] = kinds()
            %KINDS The four nuga.geometry.CGaBladeKind members (DIRECTION, FLAT, TANGENT, ROUND).
            dir = nuga.geometry.CGaBladeKind.DIRECTION;
            flat = nuga.geometry.CGaBladeKind.FLAT;
            tan = nuga.geometry.CGaBladeKind.TANGENT;
            round_ = nuga.geometry.CGaBladeKind.ROUND;
        end

        function s = pyFormat(x, spec)
            %PYFORMAT Python format(x, spec) for the specs '.2E', '.3E' and '.2G' (INF / NAN spelled as Python).
            if isnan(x)
                s = 'NAN';
            elseif isinf(x)
                if x > 0
                    s = 'INF';
                else
                    s = '-INF';
                end
            else
                s = sprintf(['%' spec], x);
            end
        end
    end
end
