classdef QuadraticSimilitudeSuite < handle
    %QUADRATICSIMILITUDESUITE Generic reference suite of the quadratic similitude evaluators.
    %   Port of validations/quadratic_similitude_suite.py (C# QuadraticSimilitudeAccuracyEvaluator),
    %   run by every *SimilitudeAccuracyEvaluator wrapper. The reference matrix of a similitude is
    %   s*prod H(n_i) with H(n) = I - 2*n*n'M/<n,n> built from the reference metric
    %   (nuga.validations.ReferenceMetricContext). C# DivideByZeroException maps to
    %   nuga:ZeroDivisionError.
    %
    %   suite = nuga.validations.QuadraticSimilitudeSuite(space, reference, random, trials, printResults)
    %   suite.runAll()
    %
    %   random is the evaluator's nuga.validations.CsRandom; printResults is a function handle
    %   @(name, stats) called once per result line (an evaluator's printResults).
    %
    %   Porting notes
    %   - The reference of MapVector (exactMap) uses double-double arithmetic (the C# Float128
    %     reference) instead of Python's exact fractions.Fraction, which MATLAB lacks; both are far
    %     below the compensated-kernel error budget they are compared with.
    %   - The module functions (fro, l2, spectral, relTo, sameBits) are Static methods.
    %   - Reflection indices are 1-based; eigenvector pairs and eigenspaces are struct arrays
    %     (Eigenvalue, Eigenvector / Subspace); reflection hyperplanes and invariant subspaces are
    %     cell arrays; Python None is [] (randomSimilitude arguments, nullSubspaceOrDefault).

    properties (Constant)
        MACHINE_EPSILON = 2.220446049250313e-16     % 2^-52
    end

    properties (Constant, Hidden)
        EPS = 5e-324                                % Python _EPS (smallest subnormal)
    end

    properties (SetAccess = protected)
        Trials                                      % max(1, trials)
    end

    properties (SetAccess = protected, Hidden)
        Space                                       % the quadratic space under test (Python _space)
        Reference                                   % nuga.validations.ReferenceMetricContext (Python _reference)
        Random                                      % nuga.validations.CsRandom (Python _random)
        Print                                       % function handle @(name, stats) (Python _print)
    end

    properties (Dependent)
        N                                           % space dimension
        M                                           % reference metric matrix
        MetricNorm                                  % reference MetricScale (||M||_2, or 1 for M = 0)
        HeavyTrials                                 % max(1, min(Trials, 200))
    end

    methods
        function obj = QuadraticSimilitudeSuite(space, reference, random, trials, printResults)
            %QUADRATICSIMILITUDESUITE Suite of a space, its reference metric, a CsRandom, a trial count and a print handle.
            if reference.Dimensions ~= space.Dimensions
                error('nuga:ValueError', 'The reference metric must have the dimensions of the space.');
            end
            obj.Space = space;
            obj.Reference = reference;
            obj.Random = random;
            obj.Trials = max(1, fix(double(trials)));
            obj.Print = printResults;
        end

        function n = get.N(obj)
            n = obj.Space.Dimensions;
        end

        function m = get.M(obj)
            m = obj.Reference.Metric;
        end

        function x = get.MetricNorm(obj)
            x = obj.Reference.MetricScale;
        end

        function t = get.HeavyTrials(obj)
            t = max(1, min(obj.Trials, 200));
        end

        function runAll(obj)
            %RUNALL Run every reference benchmark, in the C# order (nothing for a zero metric).
            if obj.Reference.Rank == 0
                return;
            end
            obj.runConstructionContracts();
            obj.runMatrixReference();
            obj.runCompensatedKernelAccuracy();
            obj.runGroupOperationsReference();
            obj.runOutermorphismReference();
            obj.runReflectionHyperplanesReference();
            obj.runOrientationAndLogarithmReference();
            obj.runEigenReference();
        end

        % ------------------------------------------------------------------ helpers
        function w = randomNormal(obj)
            %RANDOMNORMAL A random non-null reference normal (|<n,n>| >= 0.25*|n|*|Mn|).
            w = nuga.validations.QuadraticChecks.randomNonNullNormal(obj.Reference, obj.Random, 0.25);
        end

        function sim = randomSimilitude(obj, count, scale)
            %RANDOMSIMILITUDE Similitude of count random non-null normals and scale ([] = random count / scale).
            if nargin < 2 || isempty(count)
                k = obj.Random.nextIn(0, obj.N + 1);
            else
                k = count;
            end
            if nargin < 3 || isempty(scale)
                s = 1.0 + 0.5 * obj.Random.nextDouble();
            else
                s = scale;
            end
            normals = zeros(obj.N, k);
            for c = 1:k
                normals(:, c) = obj.randomNormal();
            end
            sim = obj.Space.similitude(normals, s);
        end

        function h = reflection(obj, n)
            %REFLECTION The reference reflection H(n).
            h = nuga.validations.QuadraticChecks.referenceReflection(obj.Reference, n);
        end

        function result = referenceMatrix(obj, sim)
            %REFERENCEMATRIX s * H(n_1) ... H(n_k) from the reference metric.
            result = eye(obj.N);
            for i = 1:sim.Count
                result = result * obj.reflection(sim.getReflectionVector(i));
            end
            result = result * sim.ScalingFactor;
        end

        function result = referenceInverse(obj, sim)
            %REFERENCEINVERSE H(n_k) ... H(n_1) / s from the reference metric.
            result = eye(obj.N);
            for i = sim.Count:-1:1
                result = result * obj.reflection(sim.getReflectionVector(i));
            end
            result = result / sim.ScalingFactor;
        end

        function chain = isometryChainNorm(obj, sim)
            %ISOMETRYCHAINNORM Product of the spectral norms of the reference reflections.
            chain = 1.0;
            for i = 1:sim.Count
                chain = chain * nuga.validations.QuadraticSimilitudeSuite.spectral(obj.reflection(sim.getReflectionVector(i)));
            end
        end

        function x = chainNorm(obj, sim)
            %CHAINNORM max(|s| * isometryChainNorm, 5e-324).
            x = nuga.validations.GrassmannChecks.pyMax(abs(sim.ScalingFactor) * obj.isometryChainNorm(sim), ...
                nuga.validations.QuadraticSimilitudeSuite.EPS);
        end

        function count = referenceNegativeCount(obj, sim)
            %REFERENCENEGATIVECOUNT Number of normals with <n, n>_ref < 0.
            count = 0;
            for i = 1:sim.Count
                n = sim.getReflectionVector(i);
                if n.' * (obj.M * n) < 0.0
                    count = count + 1;
                end
            end
        end

        function sub = nullSubspaceOrDefault(obj)
            %NULLSUBSPACEORDEFAULT A null line (radical axis, or positive + negative axis), or [] when none exists.
            ref = obj.Reference;
            u = [];
            if ~isempty(ref.RadicalAxes)
                u = ref.axis(ref.RadicalAxes(1));
            elseif ~isempty(ref.PositiveAxes) && ~isempty(ref.NegativeAxes)
                u = ref.axis(ref.PositiveAxes(1)) + ref.axis(ref.NegativeAxes(1));
            end
            if isempty(u)
                sub = [];
            else
                sub = obj.Space.subspace(reshape(u, [], 1));
            end
        end

        % ============================================================================================
        function runConstructionContracts(obj)
            %RUNCONSTRUCTIONCONTRACTS Constructor contracts and invariance of H(n) under the scaling of n.
            G = @nuga.validations.QuadraticChecks.expectThrows;
            runtimeErrors = nuga.validations.QuadraticSubspaceSuite.RUNTIME_ERRORS;
            valueErrors = nuga.validations.QuadraticSubspaceSuite.VALUE_ERRORS;
            n = obj.N;
            sp = obj.Space;
            ref = obj.Reference;
            contracts = nuga.validations.DataStatistics();
            scaled = nuga.validations.DataStatistics();
            extreme = nuga.validations.DataStatistics();
            total = 0.0;
            nanNormal = obj.randomNormal();
            nanNormal(1) = NaN;
            total = total + G(runtimeErrors, @() sp.similitude(nanNormal));
            infNormal = obj.randomNormal();
            infNormal(1) = Inf;
            total = total + G(runtimeErrors, @() sp.similitude(infNormal));
            total = total + G(runtimeErrors, @() sp.similitude(zeros(n, 1)));
            total = total + G(valueErrors, @() sp.similitude(nuga.validations.QuadraticChecks.randomDense(obj.Random, n + 1, 1)));
            finiteNormal = obj.randomNormal();
            total = total + G(valueErrors, @() sp.similitude(finiteNormal, NaN));
            for r = ref.RadicalAxes
                total = total + G(runtimeErrors, @() sp.similitude(ref.axis(r)));
            end
            if ~isempty(ref.PositiveAxes) && ~isempty(ref.NegativeAxes)
                lightLike = ref.axis(ref.PositiveAxes(1)) + ref.axis(ref.NegativeAxes(1));
                total = total + G(runtimeErrors, @() sp.similitude(lightLike));
            end
            contracts.add(total);
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                normal = obj.randomNormal();
                reference = obj.reflection(normal);
                scale = nuga.validations.GrassmannChecks.pyMax(1.0, nuga.validations.QuadraticSimilitudeSuite.fro(reference));
                scaled.add(scaledError(1e-150) + scaledError(1e150));
                extreme.add(scaledError(1e-170) + scaledError(1e170));
            end
            obj.Print('Similitude constructor contracts (NaN/∞/zero/null normals, wrong size, non-finite scale)', contracts);
            obj.Print('Reflection invariant under normal scaling c = 10^±150', scaled);
            obj.Print('Reflection invariant under normal scaling c = 10^±170 (⟨n,n⟩ under/overflows)', extreme);

            function e = scaledError(c)
                %SCALEDERROR One trial of runConstructionContracts: scaled error against the reference.
                e = nuga.validations.QuadraticSubspaceSuite.guard(@() nuga.validations.QuadraticSimilitudeSuite.relTo( ...
                    sp.similitude(normal * c).getSimilarityMatrix(), reference, scale));
            end
        end

        % --------------------------------------------------------------------------------------------
        function runMatrixReference(obj)
            %RUNMATRIXREFERENCE GetSimilarityMatrix vs s*prod H(n_i), S'MS = s^2 M, det; documented bit identities.
            relTo = @nuga.validations.QuadraticSimilitudeSuite.relTo;
            sameBits = @nuga.validations.QuadraticSimilitudeSuite.sameBits;
            spectral = @nuga.validations.QuadraticSimilitudeSuite.spectral;
            n = obj.N;
            rnd = obj.Random;
            sp = obj.Space;
            metric = obj.M;
            mn = obj.MetricNorm;
            reference = nuga.validations.DataStatistics();
            bits = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials %#ok<FXUP>
                sim = obj.randomSimilitude();
                chain = obj.chainNorm(sim);
                reference.add(nuga.validations.QuadraticSubspaceSuite.guard(@matrixError));
            end
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                sim = obj.randomSimilitude();
                bits.add(nuga.validations.QuadraticSubspaceSuite.guard(@bitsError));
            end
            obj.Print('GetSimilarityMatrix vs s·ΠH(nᵢ)_ref, SᵀMS = s²M, det = sⁿ(−1)^k (relative to χ, κ)', reference);
            obj.Print('Documented bit identities (columns = MapVector(e_j), s·R, MapColumnVectors, aliasing, identity)', bits);

            function e = matrixError()
                %MATRIXERROR One trial of runMatrixReference: matrix error against the reference.
                s = sim.getSimilarityMatrix();
                e = relTo(s, obj.referenceMatrix(sim), chain * sqrt(n));
                e = e + relTo(s.' * metric * s, metric * (sim.ScalingFactor * sim.ScalingFactor), ...
                    chain * chain * mn * n);
                if mod(sim.Count, 2) == 0
                    parity = 1.0;
                else
                    parity = -1.0;
                end
                expectedDet = sim.ScalingFactor ^ n * parity;
                conditioning = nuga.validations.GrassmannChecks.pyMax(1.0, nuga.validations.ReferenceSubspace.conditionNumber(s)) ...
                    * nuga.validations.GrassmannChecks.pyMax(1.0, chain / nuga.validations.GrassmannChecks.pyMax( ...
                    spectral(s), nuga.validations.QuadraticSimilitudeSuite.EPS));
                e = e + abs(nuga.validations.ReferenceSubspace.determinant(s) - expectedDet) / (abs(expectedDet) * conditioning);
            end

            function e = bitsError()
                %BITSERROR One trial of runMatrixReference: bits error against the reference.
                s = sim.getSimilarityMatrix();
                e = 0.0;
                for jj = 1:n
                    unit = zeros(n, 1);
                    unit(jj) = 1.0;
                    e = e + sameBits(s(:, jj), sim.mapVector(unit));
                end
                isometry = sim.getIsometryMatrix();
                if sim.ScalingFactor ~= 1.0
                    isometry = isometry * sim.ScalingFactor;
                end
                e = e + sameBits(s, isometry);
                x = nuga.validations.QuadraticChecks.randomDense(rnd, n, 3);
                mapped = sim.mapColumnVectors(x);
                for jj = 1:3
                    e = e + sameBits(mapped(:, jj), sim.mapVector(x(:, jj)));
                end
                v = nuga.validations.QuadraticChecks.randomVector(rnd, n);
                aliased = v;
                e = e + sameBits(sim.mapVector(aliased), sim.mapVector(v));
                scale = 0.5 + rnd.nextDouble();
                e = e + sameBits(sp.identitySimilitude(scale).getSimilarityMatrix(), eye(n) * scale);
            end
        end

        % --------------------------------------------------------------------------------------------
        function x = reflectionSensitivity(obj, sim)
            %REFLECTIONSENSITIVITY max(1, sum ||M|| * n'n / |<n,n>|) over the normals.
            total = 0.0;
            for i = 1:sim.Count
                n = sim.getReflectionVector(i);
                normSq = abs(n.' * (obj.M * n));
                total = total + obj.MetricNorm * (n.' * n) / nuga.validations.GrassmannChecks.pyMax(normSq, ...
                    nuga.validations.QuadraticSimilitudeSuite.EPS);
            end
            x = nuga.validations.GrassmannChecks.pyMax(1.0, total);
        end

        function y = exactMap(obj, sim, v)
            %EXACTMAP MapVector in double-double arithmetic (the C# Float128 reference; Python: exact fractions).
            %   Each reflection x <- x - 2<x, n>/<n, n> n (last normal first), then the scale; every
            %   entry is rounded once to double at the end. nuga:ZeroDivisionError for a null normal.
            ddAdd = @nuga.validations.QuadraticSimilitudeSuite.ddAdd;
            ddDiv = @nuga.validations.QuadraticSimilitudeSuite.ddDiv;
            ddMul = @nuga.validations.QuadraticSimilitudeSuite.ddMul;
            n = obj.N;
            m = obj.M;
            xh = reshape(double(v), [], 1);
            xl = zeros(n, 1);
            for r = sim.Count:-1:1
                normal = sim.getReflectionVector(r);
                mnh = zeros(n, 1);
                mnl = zeros(n, 1);
                for i = 1:n
                    sh = 0.0;
                    sl = 0.0;
                    for j = 1:n
                        [ph, pl] = ddMul(m(i, j), 0.0, normal(j), 0.0);
                        [sh, sl] = ddAdd(sh, sl, ph, pl);
                    end
                    mnh(i) = sh;
                    mnl(i) = sl;
                end
                nh = 0.0;
                nl = 0.0;
                dh = 0.0;
                dl = 0.0;
                for i = 1:n
                    [ph, pl] = ddMul(normal(i), 0.0, mnh(i), mnl(i));
                    [nh, nl] = ddAdd(nh, nl, ph, pl);
                    [ph, pl] = ddMul(xh(i), xl(i), mnh(i), mnl(i));
                    [dh, dl] = ddAdd(dh, dl, ph, pl);
                end
                if nh == 0.0 && nl == 0.0
                    error('nuga:ZeroDivisionError', 'The reflection normal is null (division by <n, n> = 0).');
                end
                [th, tl] = ddDiv(-2.0 * dh, -2.0 * dl, nh, nl);
                for i = 1:n
                    [ph, pl] = ddMul(th, tl, normal(i), 0.0);
                    [xh(i), xl(i)] = ddAdd(xh(i), xl(i), ph, pl);
                end
            end
            y = zeros(n, 1);
            for i = 1:n
                [ph, pl] = ddMul(xh(i), xl(i), sim.ScalingFactor, 0.0);
                y(i) = ph + pl;
            end
        end

        function runCompensatedKernelAccuracy(obj)
            %RUNCOMPENSATEDKERNELACCURACY MapVector vs the double-double reference, as excess over the error budget.
            l2 = @nuga.validations.QuadraticSimilitudeSuite.l2;
            n = obj.N;
            rnd = obj.Random;
            stats = nuga.validations.DataStatistics();
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                sim = obj.randomSimilitude(rnd.nextIn(1, n + 1));
                v = nuga.validations.QuadraticChecks.randomWideRangeArray(rnd, n);
                stats.add(nuga.validations.QuadraticSubspaceSuite.guard(@kernelError));
            end
            obj.Print('MapVector vs double-double reference (excess over the compensated-kernel error budget)', stats);

            function e = kernelError()
                %KERNELERROR One trial of runCompensatedKernelAccuracy: kernel error against the reference.
                expected = obj.exactMap(sim, v);
                actual = sim.mapVector(v);
                expectedNorm = l2(expected);
                if ~(expectedNorm > 0.0)
                    e = 0.0;
                    return;
                end
                relative = l2(actual - expected) / expectedNorm;
                budget = 32.0 * (sim.Count + 1) * n * nuga.validations.QuadraticSimilitudeSuite.MACHINE_EPSILON ...
                    * nuga.validations.GrassmannChecks.pyMax(1.0, obj.chainNorm(sim) * l2(v) / expectedNorm) ...
                    * obj.reflectionSensitivity(sim);
                e = nuga.validations.GrassmannChecks.pyMax(0.0, relative / budget - 1.0);
            end
        end

        % --------------------------------------------------------------------------------------------
        function runGroupOperationsReference(obj)
            %RUNGROUPOPERATIONSREFERENCE Compose, inverse, conjugation, reflections, rescaling and NormalizeReflections.
            l2 = @nuga.validations.QuadraticSimilitudeSuite.l2;
            relTo = @nuga.validations.QuadraticSimilitudeSuite.relTo;
            sameBits = @nuga.validations.QuadraticSimilitudeSuite.sameBits;
            spectral = @nuga.validations.QuadraticSimilitudeSuite.spectral;
            n = obj.N;
            rnd = obj.Random;
            sp = obj.Space;
            metric = obj.M;
            stats = nuga.validations.DataStatistics();
            subspaces = nuga.validations.DataStatistics();
            normalization = nuga.validations.DataStatistics();
            identity = eye(n);
            for trial = 1:obj.Trials %#ok<FXUP>
                a = obj.randomSimilitude();
                b = obj.randomSimilitude();
                stats.add(nuga.validations.QuadraticSubspaceSuite.guard(@groupError));
            end
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                sim = obj.randomSimilitude();
                subspaces.add(nuga.validations.QuadraticSubspaceSuite.guard(@subspaceError));
                normalization.add(nuga.validations.QuadraticSubspaceSuite.guard(@normalizationError));
            end
            obj.Print('Compose / GetInverse / MapSimilitude / ReflectInHyperplane / WithScalingFactor vs reference matrices', stats);
            obj.Print('ReflectInSubspace = R_A·S·R_A (all metrics), k = 0 / n unchanged, null subspace throws', subspaces);
            obj.Print('NormalizeReflections (|⟨n,n⟩| = 1, parallel normals, same map)', normalization);

            function e = groupError()
                %GROUPERROR One trial of runGroupOperationsReference: group error against the reference.
                sa = obj.referenceMatrix(a);
                sb = obj.referenceMatrix(b);
                chainA = obj.chainNorm(a);
                chainB = obj.chainNorm(b);
                inverseChain = obj.isometryChainNorm(a) / abs(a.ScalingFactor);
                e = relTo(a.compose(b).getSimilarityMatrix(), sa * sb, chainA * chainB * n);
                e = e + relTo(a.getInverse().getSimilarityMatrix(), obj.referenceInverse(a), inverseChain * n);
                e = e + relTo(a.compose(a.getInverse()).getSimilarityMatrix(), identity, chainA * inverseChain * n);
                inverseProductChain = obj.isometryChainNorm(a) * obj.isometryChainNorm(b) / abs(a.ScalingFactor * b.ScalingFactor);
                e = e + relTo(a.compose(b).getInverse().getSimilarityMatrix(), ...
                    b.getInverse().compose(a.getInverse()).getSimilarityMatrix(), inverseProductChain * n);
                conjugated = a.mapSimilitude(b).getSimilarityMatrix();
                e = e + relTo(conjugated, sa * sb * obj.referenceInverse(a), ...
                    chainA * chainB * inverseChain * n * nuga.validations.GrassmannChecks.pyMax(1.0, obj.isometryChainNorm(a)));
                normal = obj.randomNormal();
                h = obj.reflection(normal);
                hNorm = spectral(h);
                e = e + relTo(a.reflectInHyperplane(normal).getSimilarityMatrix(), h * sa * h, ...
                    chainA * hNorm ^ (2 * max(1, a.Count)) * n);
                newScale = 0.5 + rnd.nextDouble();
                rescaled = a.withScalingFactor(newScale);
                e = e + sameBits(rescaled.getReflectionVectorsMatrix(), a.getReflectionVectorsMatrix());
                e = e + relTo(rescaled.getSimilarityMatrix(), sa * (newScale / a.ScalingFactor), ...
                    chainA * newScale / a.ScalingFactor * n);
                zero = a.withScalingFactor(0.0);
                zeroDivision = nuga.validations.QuadraticSubspaceSuite.ZERO_DIVISION_ERRORS;
                e = e + nuga.validations.QuadraticChecks.expectThrows(zeroDivision, @() zero.getInverse());
                e = e + nuga.validations.QuadraticChecks.expectThrows(zeroDivision, @() zero.mapSimilitude(b));
            end

            function e = subspaceError()
                %SUBSPACEERROR One trial of runGroupOperationsReference: subspace error against the reference.
                e = 0.0;
                if n >= 2
                    k = rnd.nextIn(1, n);
                    subspace = sp.subspace(nuga.validations.QuadraticChecks.randomDense(rnd, n, k));
                    q = subspace.BasisMatrix;
                    gram = q.' * metric * q;
                    if nuga.validations.ReferenceSubspace.conditionNumber(gram) <= 1e4
                        reflector = 2.0 * (q * inv(gram) * (q.' * metric)) - identity; %#ok<MINV>
                        rNorm = spectral(reflector);
                        e = e + relTo(sim.reflectInSubspace(subspace).getSimilarityMatrix(), ...
                            reflector * obj.referenceMatrix(sim) * reflector, ...
                            obj.chainNorm(sim) * rNorm ^ (2 * max(1, sim.Count)) * n);
                    end
                end
                e = e + sameBits(sim.reflectInSubspace(sp.scalar(1.0)).getReflectionVectorsMatrix(), ...
                    sim.getReflectionVectorsMatrix());
                e = e + sameBits(sim.reflectInSubspace(sp.pseudoscalar()).getReflectionVectorsMatrix(), ...
                    sim.getReflectionVectorsMatrix());
                nullSubspace = obj.nullSubspaceOrDefault();
                if ~isempty(nullSubspace) && n >= 2
                    e = e + nuga.validations.QuadraticChecks.expectThrows(nuga.validations.QuadraticSubspaceSuite.RUNTIME_ERRORS, ...
                        @() sim.reflectInSubspace(nullSubspace));
                end
            end

            function e = normalizationError()
                %NORMALIZATIONERROR One trial of runGroupOperationsReference: normalization error against the reference.
                normalized = sim.normalizeReflections();
                e = abs(normalized.ScalingFactor - sim.ScalingFactor);
                for ii = 1:sim.Count
                    nv = normalized.getReflectionVector(ii);
                    original = sim.getReflectionVector(ii);
                    e = e + abs(abs(nv.' * (metric * nv)) - 1.0);
                    e = e + l2(nv - original * ((nv.' * original) / (original.' * original))) / l2(nv);
                end
                e = e + relTo(normalized.getSimilarityMatrix(), sim.getSimilarityMatrix(), obj.chainNorm(sim) * n);
            end
        end

        % --------------------------------------------------------------------------------------------
        function runOutermorphismReference(obj)
            %RUNOUTERMORPHISMREFERENCE MapSubspace = outermorphism of S_ref (Plucker); MapBivector = S*C*S'.
            fro = @nuga.validations.QuadraticSimilitudeSuite.fro;
            relTo = @nuga.validations.QuadraticSimilitudeSuite.relTo;
            sameBits = @nuga.validations.QuadraticSimilitudeSuite.sameBits;
            n = obj.N;
            rnd = obj.Random;
            sp = obj.Space;
            blades = nuga.validations.DataStatistics();
            bivectors = nuga.validations.DataStatistics();
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                sim = obj.randomSimilitude();
                k = rnd.nextIn(0, n + 1);
                if k == 0
                    subspace = sp.scalar(0.5 + rnd.nextDouble());
                else
                    subspace = sp.subspace(nuga.validations.QuadraticChecks.randomDense(rnd, n, k), 0.5 + rnd.nextDouble());
                end
                blades.add(nuga.validations.QuadraticSubspaceSuite.guard(@bladeError));
                bivector = sp.bivectorFromCoefficientsMatrix(nuga.validations.QuadraticChecks.randomSkew(rnd, n, 1.0));
                bivectors.add(nuga.validations.QuadraticSubspaceSuite.guard(@bivectorError));
            end
            obj.Print('MapSubspace = outermorphism of S_ref (Plücker, all grades; s = 0 → zero blade)', blades);
            obj.Print('MapBivector = S·C·Sᵀ, exactly skew, = Bivector.MapUsing(similitude)', bivectors);

            function e = bladeError()
                %BLADEERROR One trial of runOutermorphismReference: blade error against the reference.
                s = obj.referenceMatrix(sim);
                if k == 0
                    expected = nuga.validations.ReferenceBlade(0, subspace.Weight);
                else
                    expected = nuga.validations.ReferenceSubspace.blade(s * subspace.BasisMatrix, subspace.Weight);
                end
                scale = abs(subspace.Weight) * obj.chainNorm(sim) ^ k;
                e = nuga.validations.ReferenceSubspace.error(nuga.validations.ReferenceSubspace.blade(sim.mapSubspace(subspace)), ...
                    expected, scale);
                if k >= 1
                    zero = sim.withScalingFactor(0.0).mapSubspace(subspace);
                    if ~(zero.SubspaceDimensions == 0 && zero.Weight == 0.0)
                        e = e + 1.0;
                    end
                end
            end

            function e = bivectorError()
                %BIVECTORERROR One trial of runOutermorphismReference: bivector error against the reference.
                s = obj.referenceMatrix(sim);
                c = bivector.CoefficientsMatrix;
                scale = obj.chainNorm(sim) ^ 2 * fro(c);
                mapped = sim.mapBivector(bivector).CoefficientsMatrix;
                e = relTo(mapped, s * c * s.', scale);
                e = e + sameBits(mapped, -mapped.');
                e = e + relTo(mapped, bivector.mapUsing(sim).CoefficientsMatrix, scale);
            end
        end

        % --------------------------------------------------------------------------------------------
        function runReflectionHyperplanesReference(obj)
            %RUNREFLECTIONHYPERPLANESREFERENCE Mirror hyperplanes: M-orthogonal to n, fixed by H(n), H(n)*n = -n.
            fro = @nuga.validations.QuadraticSimilitudeSuite.fro;
            l2 = @nuga.validations.QuadraticSimilitudeSuite.l2;
            sameBits = @nuga.validations.QuadraticSimilitudeSuite.sameBits;
            spectral = @nuga.validations.QuadraticSimilitudeSuite.spectral;
            n = obj.N;
            rnd = obj.Random;
            sp = obj.Space;
            metric = obj.M;
            stats = nuga.validations.DataStatistics();
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                sim = obj.randomSimilitude(rnd.nextIn(1, min(n, 4) + 1));
                stats.add(nuga.validations.QuadraticSubspaceSuite.guard(@hyperplaneError));
            end
            obj.Print('Reflection hyperplanes: M-orthogonal to n, fixed pointwise by H(n), H(n)·n = −n', stats);

            function e = hyperplaneError()
                %HYPERPLANEERROR One trial of runReflectionHyperplanesReference: hyperplane error against the reference.
                planes = sim.getReflectionHyperplanes();
                e = abs(numel(planes) - sim.Count);
                for ii = 1:min(numel(planes), sim.Count)
                    plane = planes{ii};
                    nv = sim.getReflectionVector(ii);
                    mnv = metric * nv;
                    basis = plane.BasisMatrix;
                    e = e + abs(plane.SubspaceDimensions - (n - 1));
                    e = e + l2(mnv.' * basis) / l2(mnv);
                    reflectionMap = sp.similitude(nv);
                    e = e + fro(reflectionMap.mapColumnVectors(basis) - basis) ...
                        / (spectral(obj.reflection(nv)) * sqrt(n));
                    e = e + l2(reflectionMap.mapVector(nv) + nv) / l2(nv);
                    single = sim.getReflectionHyperplane(ii);
                    e = e + sameBits(single.BasisMatrix, basis);
                    if single.Weight ~= plane.Weight
                        e = e + 1.0;
                    end
                end
            end
        end

        % --------------------------------------------------------------------------------------------
        function runOrientationAndLogarithmReference(obj)
            %RUNORIENTATIONANDLOGARITHMREFERENCE Orientation decisions, logarithm of s*exp(L0), HasBivectorLogarithm contract.
            fro = @nuga.validations.QuadraticSimilitudeSuite.fro;
            relTo = @nuga.validations.QuadraticSimilitudeSuite.relTo;
            D = @nuga.validations.QuadraticSubspaceSuite.decision;
            n = obj.N;
            rnd = obj.Random;
            sp = obj.Space;
            ref = obj.Reference;
            decisions = nuga.validations.DataStatistics();
            known = nuga.validations.DataStatistics();
            contract = nuga.validations.DataStatistics();
            for trial = 0:obj.Trials - 1
                count = rnd.nextIn(0, n + 1);
                if mod(trial, 4) == 0
                    sgn = -1.0;
                else
                    sgn = 1.0;
                end
                if mod(trial, 3) == 0
                    scale = sgn * 1.0;
                else
                    scale = sgn * (1.0 + 0.5 * rnd.nextDouble());
                end
                sim = obj.randomSimilitude(count, scale);
                decisions.add(nuga.validations.QuadraticSubspaceSuite.guard(@decisionError));
            end
            definite = isempty(ref.NegativeAxes) || isempty(ref.PositiveAxes);
            for trial = 0:obj.HeavyTrials - 1
                if definite && mod(trial, 2) == 1
                    nrm = 4.0;
                else
                    nrm = 0.3;
                end
                [c0, l0] = nuga.validations.QuadraticChecks.randomGenerator(ref, rnd, nrm);
                scale = 0.5 + rnd.nextDouble();
                known.add(nuga.validations.QuadraticSubspaceSuite.guard(@knownError));
                contract.add(nuga.validations.QuadraticSubspaceSuite.guard(@contractError));
            end
            obj.Print('Orientation decisions (proper, identity component, scaled rotation incl. s < 0, rotation) + log contract', decisions);
            obj.Print('Logarithm of s·exp(L₀) recovers L₀ / C₀ and exp(log)·s = S (‖L₀‖ = 0.3; 4 in definite metrics)', known);
            obj.Print('HasBivectorLogarithm ⇔ GetLogarithmMatrix succeeds (random identity-component rotors)', contract);

            function e = decisionError()
                %DECISIONERROR One trial of runOrientationAndLogarithmReference: decision error against the reference.
                identityComponent = mod(count, 2) == 0 && mod(obj.referenceNegativeCount(sim), 2) == 0;
                scaledRotation = identityComponent && scale > 0.0;
                e = D(sim.IsProperRotation, mod(count, 2) == 0);
                e = e + D(sim.isInIdentityComponent(), identityComponent);
                e = e + D(sim.isScaledRotation(), scaledRotation);
                e = e + D(sim.isRotation(), scaledRotation && scale == 1.0);
                if ~scaledRotation
                    e = e + nuga.validations.QuadraticChecks.expectThrows(nuga.validations.QuadraticSubspaceSuite.RUNTIME_ERRORS, ...
                        @() sim.getLogarithmMatrix());
                end
            end

            function e = knownError()
                %KNOWNERROR One trial of runOrientationAndLogarithmReference: known error against the reference.
                simK = sp.bivectorFromCoefficientsMatrix(c0).exp().withScalingFactor(scale);
                if ~simK.hasBivectorLogarithm()
                    e = 1.0;
                    return;
                end
                logMatrix = simK.getLogarithmMatrix();
                lScale = nuga.validations.GrassmannChecks.pyMax(1.0, fro(l0));
                e = relTo(logMatrix, l0, lScale);
                if ref.IsNonDegenerate
                    e = e + relTo(simK.getLogarithmBivector().CoefficientsMatrix, c0, ...
                        nuga.validations.GrassmannChecks.pyMax(fro(c0), nuga.validations.QuadraticSimilitudeSuite.EPS));
                end
                s = obj.referenceMatrix(simK);
                e = e + relTo(nuga.validations.QuadraticChecks.referenceExp(logMatrix) * scale, s, ...
                    nuga.validations.GrassmannChecks.pyMax(1.0, fro(s)));
            end

            function e = contractError()
                %CONTRACTERROR One trial of runOrientationAndLogarithmReference: contract error against the reference.
                rotor = [];
                for attempt = 1:20 %#ok<FXUP>
                    candidate = obj.randomSimilitude(2 * rnd.nextIn(1, max(1, floor(n / 2)) + 1), 1.0);
                    if mod(obj.referenceNegativeCount(candidate), 2) == 0
                        rotor = candidate;
                        break;
                    end
                end
                if isempty(rotor)
                    e = 0.0;
                    return;
                end
                has = rotor.hasBivectorLogarithm();
                succeeds = false;
                try
                    logMatrix = rotor.getLogarithmMatrix();
                    r = obj.referenceMatrix(rotor);
                    succeeds = relTo(nuga.validations.QuadraticChecks.referenceExp(logMatrix), r, ...
                        nuga.validations.GrassmannChecks.pyMax(1.0, fro(r))) <= rotor.Tolerances.Geometric;
                catch ME
                    % Python: except (RuntimeError, ValueError): pass (their subclasses included)
                    if ~any(strcmp(ME.identifier, [nuga.validations.QuadraticSubspaceSuite.RUNTIME_ERRORS, ...
                            nuga.validations.QuadraticSubspaceSuite.VALUE_ERRORS]))
                        rethrow(ME);
                    end
                end
                e = D(has, succeeds);
            end
        end

        % --------------------------------------------------------------------------------------------
        function runEigenReference(obj)
            %RUNEIGENREFERENCE GetEigenvectors residuals and pair layout; eigenspaces and invariant subspaces.
            fro = @nuga.validations.QuadraticSimilitudeSuite.fro;
            l2 = @nuga.validations.QuadraticSimilitudeSuite.l2;
            D = @nuga.validations.QuadraticSubspaceSuite.decision;
            n = obj.N;
            rnd = obj.Random;
            sp = obj.Space;
            ref = obj.Reference;
            eigen = nuga.validations.DataStatistics();
            spaces = nuga.validations.DataStatistics();
            definite = isempty(ref.NegativeAxes) || isempty(ref.PositiveAxes);
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                sim = obj.randomSimilitude(2 * rnd.nextIn(1, max(1, floor(n / 2)) + 1), 1.0);
                eigen.add(nuga.validations.QuadraticSubspaceSuite.guard(@eigenError));
                spaces.add(nuga.validations.QuadraticSubspaceSuite.guard(@spacesError));
            end
            obj.Print('GetEigenvectors: relative residuals, conjugate-pair layout, |λ| = 1 (definite)', eigen);
            obj.Print('Eigenspaces and invariant subspaces (invariance residuals, IsInvariantSubspace decisions)', spaces);

            function e = eigenError()
                %EIGENERROR One trial of runEigenReference: eigen error against the reference.
                a = sim.getIsometryMatrix();
                aNorm = nuga.validations.GrassmannChecks.pyMax(1.0, fro(a));
                pairs = sim.getEigenvectors();
                count = numel(pairs);
                e = double(count > n);
                ii = 1;
                while ii <= count
                    lam = complex(pairs(ii).Eigenvalue);
                    v = real(pairs(ii).Eigenvector);
                    if definite
                        e = e + abs(abs(lam) - 1.0);
                    end
                    if abs(imag(lam)) <= sp.Tolerances.Zero * max(1.0, abs(lam))
                        e = e + l2(a * v - real(lam) * v) / (aNorm * nuga.validations.GrassmannChecks.pyMax( ...
                            l2(v), nuga.validations.QuadraticSimilitudeSuite.EPS));
                        ii = ii + 1;
                        continue;
                    end
                    if ii + 1 > count || ~(imag(lam) > 0.0) || complex(pairs(ii + 1).Eigenvalue) ~= conj(lam)
                        e = e + 1.0;
                        ii = ii + 1;
                        continue;
                    end
                    vr = v;
                    vi = real(pairs(ii + 1).Eigenvector);
                    scale = aNorm * nuga.validations.GrassmannChecks.pyMax(sqrt(vr.' * vr + vi.' * vi), ...
                        nuga.validations.QuadraticSimilitudeSuite.EPS);
                    e = e + l2(a * vr - (real(lam) * vr - imag(lam) * vi)) / scale;
                    e = e + l2(a * vi - (imag(lam) * vr + real(lam) * vi)) / scale;
                    ii = ii + 2;
                end
            end

            function e = spacesError()
                %SPACESERROR One trial of runEigenReference: spaces error against the reference.
                a = sim.getIsometryMatrix();
                aNorm = nuga.validations.GrassmannChecks.pyMax(1.0, fro(a));
                e = nuga.validations.QuadraticChecks.standardEigenspaceError(a, sim.getStandardEigenspaces());
                e = e + nuga.validations.QuadraticChecks.generalizedEigenspaceError(a, sim.getGeneralizedEigenspaces());
                vectorSubspaces = sim.getInvariantVectorSubspaces();
                bivectorSubspaces = sim.getInvariantBivectorSubspaces();
                invariant = [reshape(vectorSubspaces, 1, []), reshape(bivectorSubspaces, 1, [])];
                for ii = 1:numel(invariant)
                    subspace = invariant{ii};
                    q = subspace.BasisMatrix;
                    aq = a * q;
                    e = e + fro(aq - q * (q.' * aq)) / aNorm;
                    e = e + D(sim.isInvariantSubspace(subspace), true);
                end
                if n >= 3
                    randomSubspace = sp.subspace(nuga.validations.QuadraticChecks.randomDense(rnd, n, 2));
                    q = randomSubspace.BasisMatrix;
                    aq = a * q;
                    residual = fro(aq - q * (q.' * aq)) / nuga.validations.GrassmannChecks.pyMax( ...
                        fro(aq), nuga.validations.QuadraticSimilitudeSuite.EPS);
                    if residual > 1e-3
                        e = e + D(sim.isInvariantSubspace(randomSubspace), false);
                    end
                end
            end
        end
    end

    % =============================================================================================
    methods (Static)
        function x = fro(a)
            %FRO Frobenius norm (2-norm of a vector).
            x = norm(double(a), 'fro');
        end

        function x = l2(v)
            %L2 2-norm of all entries.
            x = norm(reshape(double(v), [], 1));
        end

        function x = spectral(a)
            %SPECTRAL Spectral norm ||a||_2 (0 for an empty matrix).
            a = double(a);
            if isempty(a)
                x = 0.0;
            else
                x = norm(a, 2);
            end
        end

        function e = relTo(actual, expected, scale)
            %RELTO ||actual - expected||_F / max(scale, 5e-324).
            e = nuga.validations.QuadraticSimilitudeSuite.fro(double(actual) - double(expected)) ...
                / nuga.validations.GrassmannChecks.pyMax(scale, nuga.validations.QuadraticSimilitudeSuite.EPS);
        end

        function e = sameBits(a, b)
            %SAMEBITS 0 when a and b have the same size and equal entries (-0 = 0, NaN differs), else 1.
            e = double(~(isequal(size(a), size(b)) && isequal(a(:), b(:))));
        end
    end

    methods (Static, Hidden)
        % Double-double arithmetic of exactMap (hi + lo pairs, error-free transformations).
        function [h, l] = ddAdd(ah, al, bh, bl)
            %DDADD (ah + al) + (bh + bl) in double-double.
            [s, e] = nuga.kernels.Utils.twoSum(ah, bh);
            [t, f] = nuga.kernels.Utils.twoSum(al, bl);
            e = e + t;
            h = s + e;
            e = e - (h - s);
            e = e + f;
            s = h;
            h = s + e;
            l = e - (h - s);
        end

        function [h, l] = ddMul(ah, al, bh, bl)
            %DDMUL (ah + al) * (bh + bl) in double-double.
            [p, e] = nuga.kernels.Utils.twoProduct(ah, bh);
            e = e + (ah * bl + al * bh);
            h = p + e;
            l = e - (h - p);
        end

        function [h, l] = ddDiv(ah, al, bh, bl)
            %DDDIV (ah + al) / (bh + bl) in double-double (two correction steps).
            ddAdd = @nuga.validations.QuadraticSimilitudeSuite.ddAdd;
            ddMul = @nuga.validations.QuadraticSimilitudeSuite.ddMul;
            q1 = ah / bh;
            [ph, pl] = ddMul(q1, 0.0, bh, bl);
            [rh, rl] = ddAdd(ah, al, -ph, -pl);
            q2 = rh / bh;
            [ph, pl] = ddMul(q2, 0.0, bh, bl);
            [rh, ~] = ddAdd(rh, rl, -ph, -pl);
            q3 = rh / bh;
            h = q1 + q2;
            l = q2 - (h - q1);
            [h, l] = ddAdd(h, l, q3, 0.0);
        end
    end
end
