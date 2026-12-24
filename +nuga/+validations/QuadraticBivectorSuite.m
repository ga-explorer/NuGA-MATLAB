classdef QuadraticBivectorSuite < handle
    %QUADRATICBIVECTORSUITE Generic reference suite of the quadratic bivector evaluators.
    %   Port of validations/quadratic_bivector_suite.py (C# QuadraticBivectorAccuracyEvaluator),
    %   run by every *BivectorAccuracyEvaluator wrapper. The references are the generator
    %   L = C*M_ref, a Taylor / scaling-squaring exp (nuga.validations.GrassmannChecks.referenceExp)
    %   and "frame bivectors" (nuga.validations.FrameBivector) built in the reference frame (sums
    %   of elliptic, hyperbolic and null planes) whose exponential, norm and Pfaffian are known in
    %   closed form.
    %
    %   suite = nuga.validations.QuadraticBivectorSuite(space, reference, random, trials, printResults)
    %   suite.runAll()
    %
    %   random is the evaluator's nuga.validations.CsRandom; printResults is a function handle
    %   @(name, stats) called once per result line (an evaluator's printResults).
    %
    %   Porting notes
    %   - As in Python, the C# span/buffer overloads of ApplyMatrix, ApplyExponential, Commutator
    %     and MapUsing(similitude, result, temp) are checked through the single array-returning
    %     method (on copies of the input; Python's list(v) becomes a row vector).
    %   - The module functions (fro, l2, norm, rel, relTo, sameBits, detValue, bladeMatrix, power,
    %     permutationSign, anyPair, nonNullPair) are Static methods; anyPair / nonNullPair are
    %     passed as function handles. Pfaffians and determinants are [sign, logAbs] rows.
    %   - Frame axes (FramePlane.A, .B) are 1-based; Python None is [] (randomFrameBivector,
    %     screwBivector); lists of blades are cell arrays.

    properties (Constant, Hidden)
        EPS = 5e-324                        % Python _EPS (smallest subnormal)
    end

    properties (SetAccess = protected)
        Trials                              % max(1, trials)
    end

    properties (SetAccess = protected, Hidden)
        Space                               % the quadratic space under test (Python _space)
        Reference                           % nuga.validations.ReferenceMetricContext (Python _reference)
        Random                              % nuga.validations.CsRandom (Python _random)
        Print                               % function handle @(name, stats) (Python _print)
    end

    properties (Dependent)
        N                                   % space dimension
        M                                   % reference metric matrix
        MetricNorm                          % reference MetricScale (||M||_2, or 1 for M = 0)
        HeavyTrials                         % max(1, min(Trials, 200))
    end

    methods
        function obj = QuadraticBivectorSuite(space, reference, random, trials, printResults)
            %QUADRATICBIVECTORSUITE Suite of a space, its reference metric, a CsRandom, a trial count and a print handle.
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
            %RUNALL Run every reference benchmark, in the C# order.
            obj.runStorageAndFactoriesReference();
            obj.runGeneratorReference();
            obj.runInnerProductReference();
            obj.runLieAlgebraReference();
            obj.runBchOrderReference();
            obj.runExponentialReference();
            obj.runApplyExponentialReference();
            obj.runSlerpReference();
            obj.runCayleyReference();
            obj.runPfaffianDeterminantReference();
            obj.runSimpleBladeReference();
            obj.runDecompositionReference();
            obj.runProjectionAndSupportReference();
            obj.runMapReference();
            obj.runInPlaceCacheInvalidation();
        end

        % ------------------------------------------------------------------ helpers
        function s = randomSign(obj)
            %RANDOMSIGN -1 or +1 with equal probability.
            if obj.Random.next(2) == 0
                s = -1.0;
            else
                s = 1.0;
            end
        end

        function b = generatorScaledBivector(obj, targetNorm)
            %GENERATORSCALEDBIVECTOR Random bivector whose generator C*M has norm about targetNorm.
            [c, ~] = nuga.validations.QuadraticChecks.randomGenerator(obj.Reference, obj.Random, targetNorm);
            b = obj.Space.bivectorFromCoefficientsMatrix(c);
        end

        function l = generator(obj, b)
            %GENERATOR The reference generator C*M_ref of a bivector.
            l = b.CoefficientsMatrix * obj.M;
        end

        function [r, rInverse] = randomIsometry(obj, nrm)
            %RANDOMISOMETRY [exp(L), exp(-L)] of a random generator of norm nrm (default 0.5).
            if nargin < 2
                nrm = 0.5;
            end
            [~, g] = nuga.validations.QuadraticChecks.randomGenerator(obj.Reference, obj.Random, nrm);
            r = nuga.validations.QuadraticChecks.referenceExp(g);
            rInverse = nuga.validations.QuadraticChecks.referenceExp(-g);
        end

        function f = randomFrameBivector(obj, planeCount, allowPair, weightScale, scrambleFrame)
            %RANDOMFRAMEBIVECTOR Sum of planeCount planes of the (scrambled) reference frame, or [] when too few pairs.
            %   allowPair(Ja, Jb) selects the admissible axis pairs (anyPair, nonNullPair, ...).
            if nargin < 4 || isempty(weightScale)
                weightScale = 1.0;
            end
            if nargin < 5 || isempty(scrambleFrame)
                scrambleFrame = true;
            end
            n = obj.N;
            axisList = 1:n;
            keys = zeros(1, n);
            for i = 1:n
                keys(i) = obj.Random.next();
            end
            [~, order] = sort(keys);
            axisList = axisList(order);
            signs = obj.Reference.Signs;
            pairs = zeros(0, 2);
            while size(pairs, 1) < planeCount && numel(axisList) >= 2
                found = false;
                for i = 1:numel(axisList)
                    for j = i + 1:numel(axisList)
                        if allowPair(signs(axisList(i)), signs(axisList(j)))
                            ai = axisList(i);
                            aj = axisList(j);
                            pairs(end + 1, :) = [ai, aj]; %#ok<AGROW>
                            axisList(axisList == ai | axisList == aj) = [];
                            found = true;
                            break;
                        end
                    end
                    if found
                        break;
                    end
                end
                if ~found
                    break;
                end
            end
            if size(pairs, 1) < planeCount
                f = [];
                return;
            end
            pairCount = size(pairs, 1);
            planes = cell(1, pairCount);
            d = zeros(n, n);
            for k = 1:pairCount
                a = pairs(k, 1);
                b = pairs(k, 2);
                w = obj.randomSign() * (0.3 + 1.0 * ((k - 1) + obj.Random.nextDouble()) / pairCount) * weightScale;
                planes{k} = nuga.validations.FramePlane(a, b, w, signs(a) * signs(b));
                d(a, b) = w;
                d(b, a) = -w;
            end
            if scrambleFrame
                [r, rInverse] = obj.randomIsometry();
                frame = r * obj.Reference.Frame;
                frameInverse = obj.Reference.FrameInverse * rInverse;
            else
                frame = obj.Reference.Frame;
                frameInverse = obj.Reference.FrameInverse;
            end
            c = frame * d * frame.';
            f = nuga.validations.FrameBivector(obj.Space.bivectorFromCoefficientsMatrix(c), c, frame, frameInverse, planes);
        end

        function r = frameExponential(obj, f, t)
            %FRAMEEXPONENTIAL Closed-form exp(t*L) of a frame bivector (t default 1).
            if nargin < 3
                t = 1.0;
            end
            e = eye(obj.N);
            signs = obj.Reference.Signs;
            for i = 1:numel(f.Planes)
                p = f.Planes{i};
                w = t * p.W;
                if p.S > 0.0
                    c = cos(w);
                    s = sin(w) / w;
                elseif p.S < 0.0
                    c = cosh(w);
                    s = sinh(w) / w;
                else
                    c = 1.0;
                    s = 1.0;
                end
                e(p.A, p.A) = c;
                e(p.B, p.B) = c;
                e(p.A, p.B) = s * w * signs(p.B);
                e(p.B, p.A) = -s * w * signs(p.A);
            end
            r = f.Frame * e * f.FrameInverse;
        end

        function p = frameSupportProjector(obj, f)
            %FRAMESUPPORTPROJECTOR U*J*U'*M with U the frame columns of the planes' axes.
            axisList = zeros(1, 2 * numel(f.Planes));
            for i = 1:numel(f.Planes)
                axisList(2 * i - 1) = f.Planes{i}.A;
                axisList(2 * i) = f.Planes{i}.B;
            end
            u = f.Frame(:, axisList);
            j = diag(obj.Reference.Signs(axisList));
            p = u * j * (u.' * obj.M);
        end

        % ============================================================================================
        function e = enumerationError(obj, b)
            %ENUMERATIONERROR EnumerateIndexed rebuilds C (relative) plus the count of lower / duplicate entries.
            n = obj.N;
            c = b.CoefficientsMatrix;
            rebuilt = zeros(n, n);
            duplicates = 0.0;
            entries = b.enumerateIndexed();
            for t = 1:numel(entries)
                i = entries(t).I;
                j = entries(t).J;
                value = entries(t).Value;
                if i >= j || rebuilt(i, j) ~= 0.0
                    duplicates = duplicates + 1;
                end
                rebuilt(i, j) = value;
                rebuilt(j, i) = -value;
            end
            e = nuga.validations.QuadraticBivectorSuite.fro(rebuilt - c) / nuga.validations.QuadraticBivectorSuite.norm(c) + duplicates;
        end

        function runStorageAndFactoriesReference(obj)
            %RUNSTORAGEANDFACTORIESREFERENCE Exact skew storage, validation, factories, canonical subspaces, enumeration.
            n = obj.N;
            rnd = obj.Random;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics();
            enumeration = nuga.validations.DataStatistics();
            j1 = min(1, n - 1) + 1;
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                skew = nuga.validations.QuadraticChecks.randomSkew(rnd, n, 1.0);
                stats.add(nuga.validations.QuadraticSubspaceSuite.guard(@storageError));
                enumeration.add(nuga.validations.QuadraticSubspaceSuite.guard(@() obj.enumerationError(sp.bivectorFromCoefficientsMatrix(skew)) ...
                    + obj.enumerationError(sp.bivectorFromCoefficientsMatrix(skew * 1e-14))));
            end
            obj.Print('Storage (exact skew, copy), validation, OuterProduct / FromSubspace / SubspaceSum / canonical subspaces', stats);
            obj.Print('EnumerateIndexed lists every upper-triangle entry (‖C‖ = 1 and ‖C‖ = 1e-14; absolute Zero threshold)', enumeration);

            function e = storageError()
                %STORAGEERROR One trial of runStorageAndFactoriesReference: storage error against the reference.
                e = 0.0;
                perturbed = skew;
                symmetric = nuga.validations.QuadraticChecks.randomDense(rnd, n, n);
                perturbed = perturbed + (symmetric + symmetric.') * 1e-14;
                b = sp.bivectorFromCoefficientsMatrix(perturbed);
                c = b.CoefficientsMatrix;
                for jj = 1:n
                    if c(jj, jj) ~= 0.0
                        e = e + 1.0;
                    end
                    for ii = 1:jj - 1
                        if c(ii, jj) ~= -c(jj, ii)
                            e = e + 1.0;
                        end
                    end
                end
                e = e + nuga.validations.QuadraticBivectorSuite.rel(c, 0.5 * (perturbed - perturbed.'));
                before = c;
                perturbed(1, j1) = perturbed(1, j1) + 1.0;
                e = e + nuga.validations.QuadraticBivectorSuite.sameBits(b.CoefficientsMatrix, before);
                nonSkew = skew;
                nonSkew(1, j1) = nonSkew(1, j1) + 1e-3;
                e = e + nuga.validations.QuadraticChecks.expectThrows(nuga.validations.QuadraticSubspaceSuite.VALUE_ERRORS, @() sp.bivectorFromCoefficientsMatrix(nonSkew));
                e = e + nuga.validations.QuadraticChecks.expectThrows(nuga.validations.QuadraticSubspaceSuite.VALUE_ERRORS, @() sp.bivectorFromCoefficientsMatrix(nuga.validations.QuadraticChecks.randomSkew(rnd, n + 1, 1.0)));
                nanSkew = skew;
                nanSkew(1, j1) = NaN;
                nanSkew(j1, 1) = NaN;
                e = e + nuga.validations.QuadraticChecks.expectThrows(nuga.validations.QuadraticSubspaceSuite.VALUE_ERRORS, @() sp.bivectorFromCoefficientsMatrix(nanSkew));
                u = nuga.validations.QuadraticChecks.randomVector(rnd, n);
                v = nuga.validations.QuadraticChecks.randomVector(rnd, n);
                e = e + nuga.validations.QuadraticBivectorSuite.rel(sp.bivectorFromOuterProduct(u, v).CoefficientsMatrix, u * v.' - v * u.');
                e = e + nuga.validations.QuadraticChecks.expectThrows(nuga.validations.QuadraticSubspaceSuite.VALUE_ERRORS, @() sp.bivectorFromOuterProduct(nuga.validations.QuadraticChecks.randomVector(rnd, n + 1), v));
                if n >= 2
                    blade = sp.subspace(nuga.validations.QuadraticChecks.randomDense(rnd, n, 2), 0.5 + rnd.nextDouble());
                    e = e + nuga.validations.QuadraticBivectorSuite.rel(sp.bivectorFromSubspace(blade).CoefficientsMatrix, nuga.validations.QuadraticBivectorSuite.bladeMatrix(blade));
                    e = e + nuga.validations.QuadraticChecks.expectThrows(nuga.validations.QuadraticSubspaceSuite.VALUE_ERRORS, @() sp.bivectorFromSubspace(sp.subspace(nuga.validations.QuadraticChecks.randomDense(rnd, n, 1))));
                end
                e = e + nuga.validations.QuadraticBivectorSuite.relTo(sp.bivectorFromSubspaceSum(b.decomposeToBlades()).CoefficientsMatrix, c, nuga.validations.QuadraticBivectorSuite.norm(c));
                canonical = zeros(n, n);
                subspaces = b.getCanonicalSubspaces();
                for ii = 1:numel(subspaces)
                    canonical = canonical + nuga.validations.QuadraticBivectorSuite.bladeMatrix(subspaces{ii});
                end
                e = e + nuga.validations.QuadraticBivectorSuite.relTo(canonical, c, nuga.validations.QuadraticBivectorSuite.norm(c));
                e = e + nuga.validations.QuadraticChecks.expectThrows(nuga.validations.QuadraticSubspaceSuite.VALUE_ERRORS, @() b.scaleInPlace(NaN));
                e = e + nuga.validations.QuadraticChecks.expectThrows(nuga.validations.QuadraticSubspaceSuite.VALUE_ERRORS, @() b.scaleInPlace(Inf));
                e = e + nuga.validations.QuadraticSubspaceSuite.decision(nuga.validations.QuadraticBivectorSuite.fro(sp.zeroBivector().CoefficientsMatrix) == 0.0, true);
            end
        end

        % --------------------------------------------------------------------------------------------
        function runGeneratorReference(obj)
            %RUNGENERATORREFERENCE Generator L = C*M, ApplyMatrix, contractions, 2-form, generator <-> coefficients.
            n = obj.N;
            rnd = obj.Random;
            sp = obj.Space;
            metric = obj.M;
            mn = obj.MetricNorm;
            stats = nuga.validations.DataStatistics();
            conditioning = mn * nuga.validations.GrassmannChecks.pyMax(1.0, norm(obj.Reference.MetricPseudoInverse, 2));
            for trial = 1:obj.Trials %#ok<FXUP>
                b = obj.generatorScaledBivector(1.0 + 4.0 * rnd.nextDouble());
                c = b.CoefficientsMatrix;
                cScale = nuga.validations.QuadraticBivectorSuite.norm(c) * mn;
                v = nuga.validations.QuadraticChecks.randomVector(rnd, n);
                expectedL = c * metric;
                expectedLv = expectedL * v;
                vScale = cScale * nuga.validations.QuadraticBivectorSuite.l2(v);
                stats.add(nuga.validations.QuadraticSubspaceSuite.guard(@generatorError));
            end
            obj.Print('Generator L = C·M_ref, ApplyMatrix (incl. aliasing), contractions, 2-form, generator ↔ coefficients', stats);

            function e = generatorError()
                %GENERATORERROR One trial of runGeneratorReference: generator error against the reference.
                e = nuga.validations.QuadraticBivectorSuite.relTo(b.getIsometryGeneratorMatrix(), expectedL, cScale);
                e = e + nuga.validations.QuadraticBivectorSuite.l2(b.applyMatrix(v) - expectedLv) / vScale;
                % C# span and aliasing overloads -> the array API on copies (Python list(v) -> a row)
                vCopy = v;
                e = e + nuga.validations.QuadraticBivectorSuite.l2(b.applyMatrix(vCopy) - expectedLv) / vScale;
                e = e + nuga.validations.QuadraticBivectorSuite.l2(b.applyMatrix(v.') - expectedLv) / vScale;
                e = e + nuga.validations.QuadraticBivectorSuite.l2(b.rightContractionWithVector(v) - expectedLv) / vScale;
                e = e + nuga.validations.QuadraticBivectorSuite.l2(b.leftContractionWithVector(v) + expectedLv) / vScale;
                omega = b.get2formMatrix();
                e = e + nuga.validations.QuadraticBivectorSuite.relTo(omega, metric * c * metric, cScale * mn);
                e = e + nuga.validations.QuadraticBivectorSuite.sameBits(omega, -omega.');
                e = e + nuga.validations.QuadraticSubspaceSuite.decision(sp.isMetricSkewSymmetric(expectedL), true);
                e = e + nuga.validations.QuadraticSubspaceSuite.decision(sp.isMetricSkewSymmetric(expectedL + eye(n) * nuga.validations.QuadraticBivectorSuite.fro(expectedL)), false);
                if obj.Reference.IsNonDegenerate
                    e = e + nuga.validations.QuadraticBivectorSuite.relTo(sp.bivectorCoefficientsFromIsometryGeneratorMatrix(expectedL), c, nuga.validations.QuadraticBivectorSuite.norm(c) * conditioning);
                    e = e + nuga.validations.QuadraticBivectorSuite.relTo(sp.bivectorFromIsometryGeneratorMatrix(expectedL).CoefficientsMatrix, c, ...
                        nuga.validations.QuadraticBivectorSuite.norm(c) * conditioning);
                end
            end
        end

        % --------------------------------------------------------------------------------------------
        function runInnerProductReference(obj)
            %RUNINNERPRODUCTREFERENCE Norms, inner products, distances and Killing form vs -1/2 tr(L_A L_B).
            n = obj.N;
            rnd = obj.Random;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics();
            frameStats = nuga.validations.DataStatistics();
            normalize = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials %#ok<FXUP>
                a = obj.generatorScaledBivector(1.0);
                b = obj.generatorScaledBivector(1.0);
                la = obj.generator(a);
                lb = obj.generator(b);
                scale = nuga.validations.QuadraticBivectorSuite.norm(la) * nuga.validations.QuadraticBivectorSuite.norm(lb);
                diffL = la - lb;
                stats.add(nuga.validations.QuadraticSubspaceSuite.guard(@innerError));
            end
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                f = obj.randomFrameBivector(rnd.nextIn(1, max(1, floor(n / 2)) + 1), @nuga.validations.QuadraticBivectorSuite.anyPair);
                if isempty(f)
                    continue;
                end
                expected = nuga.validations.QuadraticBivectorSuite.frameNormSquared(f);
                frameScale = 0;
                for i = 1:numel(f.Planes)
                    frameScale = frameScale + f.Planes{i}.W * f.Planes{i}.W;
                end
                frameStats.add(nuga.validations.QuadraticSubspaceSuite.guard(@() abs(f.Bivector.normSquared() - expected) / frameScale));
                normalize.add(nuga.validations.QuadraticSubspaceSuite.guard(@normalizeError));
            end
            obj.Print('NormSquared / InnerProduct / Magnitude / distances / KillingForm vs −½tr(L_A L_B) (relative)', stats);
            obj.Print('Frame bivectors: ⟨B, B⟩ = Σ w²·JₐJ_b (elliptic, hyperbolic, null planes)', frameStats);
            obj.Print('Normalize / NormalizeInPlace (|⟨N,N⟩| = 1; null bivectors unchanged)', normalize);

            function e = innerError()
                %INNERERROR One trial of runInnerProductReference: inner error against the reference.
                e = abs(a.normSquared() + 0.5 * trace(la * la)) / (nuga.validations.QuadraticBivectorSuite.norm(la) * nuga.validations.QuadraticBivectorSuite.norm(la));
                e = e + abs(a.innerProduct(b) + 0.5 * trace(la * lb)) / scale;
                e = e + abs(a.innerProduct(b) - b.innerProduct(a)) / scale;
                e = e + abs(a.magnitude() - sqrt(abs(0.5 * trace(la * la)))) / nuga.validations.QuadraticBivectorSuite.norm(la);
                e = e + abs(a.metricDistanceTo(b) - sqrt(abs(0.5 * trace(diffL * diffL)))) / nuga.validations.GrassmannChecks.pyMax(nuga.validations.QuadraticBivectorSuite.norm(la), nuga.validations.QuadraticBivectorSuite.norm(lb));
                coefficientDistance = nuga.validations.QuadraticBivectorSuite.fro(a.CoefficientsMatrix - b.CoefficientsMatrix) / sqrt(2.0);
                e = e + abs(a.euclideanDistanceTo(b) - coefficientDistance) / nuga.validations.QuadraticBivectorSuite.norm(a.CoefficientsMatrix);
                e = e + abs(a.getDistanceTo(b) - coefficientDistance) / nuga.validations.QuadraticBivectorSuite.norm(a.CoefficientsMatrix);
                if n <= 2
                    killing = 0.0;
                else
                    killing = (n - 2) * trace(la * lb);
                end
                e = e + abs(a.killingForm(b) - killing) / (max(1, n - 2) * scale);
            end

            function e = normalizeError()
                %NORMALIZEERROR One trial of runInnerProductReference: normalize error against the reference.
                bf = f.Bivector;
                if abs(expected) <= 1e-6 * frameScale
                    copyB = sp.bivectorFromCoefficientsMatrix(bf.CoefficientsMatrix);
                    copyB.normalizeInPlace();
                    e = nuga.validations.QuadraticBivectorSuite.sameBits(bf.normalize().CoefficientsMatrix, bf.CoefficientsMatrix) ...
                        + nuga.validations.QuadraticBivectorSuite.sameBits(copyB.CoefficientsMatrix, bf.CoefficientsMatrix);
                    return;
                end
                n1 = bf.normalize();
                n2 = sp.bivectorFromCoefficientsMatrix(bf.CoefficientsMatrix);
                n2.normalizeInPlace();
                e = abs(abs(n1.normSquared()) - 1.0) + abs(abs(n2.normSquared()) - 1.0) ...
                    + nuga.validations.QuadraticBivectorSuite.rel(n1.CoefficientsMatrix, bf.CoefficientsMatrix / sqrt(abs(expected)));
            end
        end

        % --------------------------------------------------------------------------------------------
        function runLieAlgebraReference(obj)
            %RUNLIEALGEBRAREFERENCE Commutator = generator bracket, Jacobi identity, adjoint actions.
            metric = obj.M;
            bracket = nuga.validations.DataStatistics();
            adjoint = nuga.validations.DataStatistics();
            for trial = 1:obj.Trials %#ok<FXUP>
                a = obj.generatorScaledBivector(1.0);
                b = obj.generatorScaledBivector(1.0);
                c = obj.generatorScaledBivector(1.0);
                la = obj.generator(a);
                lb = obj.generator(b);
                bracket.add(nuga.validations.QuadraticSubspaceSuite.guard(@bracketError));
            end
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                a = obj.generatorScaledBivector(0.3);
                b = obj.generatorScaledBivector(1.0);
                adjoint.add(nuga.validations.QuadraticSubspaceSuite.guard(@adjointError));
            end
            obj.Print('Commutator = generator bracket L_A L_B − L_B L_A, buffer overload, Jacobi, AdjointAction', bracket);
            obj.Print('Group adjoint action: MapUsing(exp L_A)(B) = Σ ad_A^k(B)/k!', adjoint);

            function e = bracketError()
                %BRACKETERROR One trial of runLieAlgebraReference: bracket error against the reference.
                comm = a.commutator(b);
                e = nuga.validations.QuadraticBivectorSuite.relTo(obj.generator(comm), la * lb - lb * la, nuga.validations.QuadraticBivectorSuite.norm(la) * nuga.validations.QuadraticBivectorSuite.norm(lb));
                % C# buffer overload Commutator(b, result, temp) -> a second call
                e = e + nuga.validations.QuadraticBivectorSuite.relTo(a.commutator(b).CoefficientsMatrix, comm.CoefficientsMatrix, nuga.validations.QuadraticBivectorSuite.norm(comm.CoefficientsMatrix));
                jacobi = a.commutator(b.commutator(c)).CoefficientsMatrix ...
                    + b.commutator(c.commutator(a)).CoefficientsMatrix ...
                    + c.commutator(a.commutator(b)).CoefficientsMatrix;
                e = e + nuga.validations.QuadraticBivectorSuite.fro(jacobi * metric) / (nuga.validations.QuadraticBivectorSuite.norm(la) * nuga.validations.QuadraticBivectorSuite.norm(lb) * nuga.validations.QuadraticBivectorSuite.norm(obj.generator(c)));
                e = e + nuga.validations.QuadraticBivectorSuite.sameBits(a.adjointAction(b).CoefficientsMatrix, comm.CoefficientsMatrix);
            end

            function e = adjointError()
                %ADJOINTERROR One trial of runLieAlgebraReference: adjoint error against the reference.
                mapped = b.mapUsing(nuga.validations.QuadraticChecks.referenceExp(obj.generator(a))).CoefficientsMatrix;
                series = b.CoefficientsMatrix;
                term = b;
                fact = 1.0;
                for kk = 1:25
                    term = a.commutator(term);
                    fact = fact * kk;
                    series = series + term.CoefficientsMatrix / fact;
                end
                e = nuga.validations.QuadraticBivectorSuite.relTo(mapped, series, nuga.validations.QuadraticBivectorSuite.norm(series));
            end
        end

        % --------------------------------------------------------------------------------------------
        function runBchOrderReference(obj)
            %RUNBCHORDERREFERENCE BchCombinator convergence order >= 4.5 and the commuting case.
            sp = obj.Space;
            trials = max(1, min(obj.Trials, 100));
            stats = nuga.validations.DataStatistics();
            for trial = 1:trials %#ok<FXUP>
                [cx, ~] = nuga.validations.QuadraticChecks.randomGenerator(obj.Reference, obj.Random, 1.0);
                [cy, ~] = nuga.validations.QuadraticChecks.randomGenerator(obj.Reference, obj.Random, 1.0);
                stats.add(nuga.validations.QuadraticSubspaceSuite.guard(@bchError));
            end
            obj.Print('BchCombinator convergence order ≥ 4.5 (ε = 0.04 → 0.02) and commuting case', stats);

            function e = bchError()
                %BCHERROR One trial of runBchOrderReference: bch error against the reference.
                a = sp.bivectorFromCoefficientsMatrix(cx * 0.1);
                doubled = sp.bivectorFromCoefficientsMatrix(a.CoefficientsMatrix * 2.0);
                commuting = nuga.validations.QuadraticBivectorSuite.relTo(a.bchCombinator(doubled).CoefficientsMatrix, a.CoefficientsMatrix * 3.0, ...
                    nuga.validations.QuadraticBivectorSuite.norm(a.CoefficientsMatrix) * 3.0);
                if sp.Dimensions <= 2
                    e = commuting;      % plane bivectors commute: both residuals are round-off, their ratio is noise
                    return;
                end
                coarse = residual(0.04);
                fine = residual(0.02);
                if coarse > 0.0 && fine > 0.0
                    order = log2(coarse / fine);
                else
                    order = 10.0;
                end
                e = nuga.validations.GrassmannChecks.pyMax(0.0, 4.5 - order) + commuting;
            end

            function r = residual(epsilon)
                %RESIDUAL Residual of the approximation at the step epsilon.
                x = sp.bivectorFromCoefficientsMatrix(cx * epsilon);
                y = sp.bivectorFromCoefficientsMatrix(cy * epsilon);
                z = x.bchCombinator(y);
                product = nuga.validations.QuadraticChecks.referenceExp(obj.generator(x)) * nuga.validations.QuadraticChecks.referenceExp(obj.generator(y));
                r = nuga.validations.QuadraticBivectorSuite.fro(nuga.validations.QuadraticChecks.referenceExp(obj.generator(z)) - product);
            end
        end

        % --------------------------------------------------------------------------------------------
        function runExponentialReference(obj)
            %RUNEXPONENTIALREFERENCE ExpAsMatrix vs reference exp(C*M) and frame closed forms; logarithm round trips.
            n = obj.N;
            rnd = obj.Random;
            sp = obj.Space;
            ref = obj.Reference;
            randomStats = nuga.validations.DataStatistics();
            frameStats = nuga.validations.DataStatistics();
            logarithm = nuga.validations.DataStatistics();
            norms = [0.1, 1.0, 3.0, 10.0];
            for trial = 0:obj.HeavyTrials - 1
                b = obj.generatorScaledBivector(norms(mod(trial, numel(norms)) + 1));
                lMat = obj.generator(b);
                expected = nuga.validations.QuadraticChecks.referenceExp(lMat);
                randomStats.add(nuga.validations.QuadraticSubspaceSuite.guard(@expError));
                elliptic = mod(trial, 2) == 0;
                if elliptic
                    filter = @(ja, jb) ja * jb > 0.0;
                    weightScale = 15.0;
                else
                    filter = @nuga.validations.QuadraticBivectorSuite.anyPair;
                    weightScale = 2.0;
                end
                f = obj.randomFrameBivector(rnd.nextIn(1, max(1, floor(n / 2)) + 1), filter, weightScale);
                if ~isempty(f)
                    frameStats.add(nuga.validations.QuadraticSubspaceSuite.guard(@() nuga.validations.QuadraticBivectorSuite.rel(f.Bivector.expAsMatrix(), obj.frameExponential(f))));
                end
                if ref.IsNonDegenerate
                    small = obj.generatorScaledBivector(0.1);
                    smallL = obj.generator(small);
                    logarithm.add(nuga.validations.QuadraticSubspaceSuite.guard(@logError));
                end
            end
            obj.Print('ExpAsMatrix vs reference exp(C·M), ‖L‖ ∈ {0.1, 1, 3, 10}; Exp() similitude; isometry', randomStats);
            obj.Print('ExpAsMatrix vs closed form of frame bivectors (angles ≤ 20 rad, rapidities ≤ 3, null planes)', frameStats);
            if ref.IsNonDegenerate
                obj.Print('GetLogarithmMatrix = L and BivectorFromRotorMatrix(exp B) = B (‖L‖ = 0.1)', logarithm);
            end

            function e = expError()
                %EXPERROR One trial of runExponentialReference: exp error against the reference.
                r = b.expAsMatrix();
                e = nuga.validations.QuadraticBivectorSuite.rel(r, expected) + nuga.validations.QuadraticChecks.isometryError(ref, r);
                e = e + nuga.validations.QuadraticBivectorSuite.rel(b.exp().getSimilarityMatrix(), r);
            end

            function e = logError()
                %LOGERROR One trial of runExponentialReference: log error against the reference.
                e = nuga.validations.QuadraticBivectorSuite.relTo(small.exp().getLogarithmMatrix(), smallL, nuga.validations.QuadraticBivectorSuite.norm(smallL));
                e = e + nuga.validations.QuadraticBivectorSuite.relTo(sp.bivectorFromRotorMatrix(small.expAsMatrix()).CoefficientsMatrix, ...
                    small.CoefficientsMatrix, nuga.validations.QuadraticBivectorSuite.norm(small.CoefficientsMatrix));
            end
        end

        % --------------------------------------------------------------------------------------------
        function runApplyExponentialReference(obj)
            %RUNAPPLYEXPONENTIALREFERENCE ApplyExponential (Taylor / Pade, t < 0, t = 0) and Krylov vs exp(tL)*v.
            n = obj.N;
            rnd = obj.Random;
            stats = nuga.validations.DataStatistics();
            krylov = nuga.validations.DataStatistics();
            timeList = [-0.7, 0.5, 1.0, 2.0];
            for trial = 0:obj.HeavyTrials - 1
                if mod(trial, 3) == 0
                    targetNorm = 0.3;
                elseif mod(trial, 3) == 1
                    targetNorm = 0.4 * n;
                else
                    targetNorm = 3.0 * n;
                end
                b = obj.generatorScaledBivector(min(targetNorm, 12.0));
                lMat = obj.generator(b);
                v = nuga.validations.QuadraticChecks.randomVector(rnd, n);
                stats.add(nuga.validations.QuadraticSubspaceSuite.guard(@applyError));
                krylov.add(nuga.validations.QuadraticSubspaceSuite.guard(@krylovError));
            end
            obj.Print('ApplyExponential (Taylor and Padé branches, t < 0, aliasing, t = 0) vs reference exp(tL)·v', stats);
            obj.Print('ApplyExponentialViaKrylov (m = n) vs reference exp(tL)·v', krylov);

            function e = applyError()
                %APPLYERROR One trial of runApplyExponentialReference: apply error against the reference.
                e = 0.0;
                for t = timeList
                    ex = nuga.validations.QuadraticChecks.referenceExp(lMat * t);
                    expectedV = ex * v;
                    scale = nuga.validations.GrassmannChecks.pyMax(1.0, nuga.validations.QuadraticBivectorSuite.fro(ex)) * nuga.validations.QuadraticBivectorSuite.l2(v);
                    e = e + nuga.validations.QuadraticBivectorSuite.l2(b.applyExponential(t, v) - expectedV) / scale;
                    aliased = v;
                    e = e + nuga.validations.QuadraticBivectorSuite.l2(b.applyExponential(t, aliased) - expectedV) / scale;
                end
                e = e + nuga.validations.QuadraticBivectorSuite.l2(b.applyExponential(0.0, v) - v) / nuga.validations.QuadraticBivectorSuite.l2(v);
                taylor = b.applyExponentialViaTaylor(v);
                exp1 = nuga.validations.QuadraticChecks.referenceExp(lMat);
                e = e + nuga.validations.QuadraticBivectorSuite.l2(taylor - exp1 * v) / (nuga.validations.GrassmannChecks.pyMax(1.0, nuga.validations.QuadraticBivectorSuite.fro(exp1)) * nuga.validations.QuadraticBivectorSuite.l2(v));
            end

            function e = krylovError()
                %KRYLOVERROR One trial of runApplyExponentialReference: krylov error against the reference.
                t = timeList(mod(trial, numel(timeList)) + 1);
                ex = nuga.validations.QuadraticChecks.referenceExp(lMat * t);
                result = b.applyExponentialViaKrylov(v, t, n);
                e = nuga.validations.QuadraticBivectorSuite.l2(result - ex * v) / (nuga.validations.GrassmannChecks.pyMax(1.0, nuga.validations.QuadraticBivectorSuite.fro(ex)) * nuga.validations.QuadraticBivectorSuite.l2(v));
                e = e + nuga.validations.QuadraticBivectorSuite.l2(b.applyExponentialViaKrylov(zeros(n, 1), t, n));
            end
        end

        % --------------------------------------------------------------------------------------------
        function runSlerpReference(obj)
            %RUNSLERPREFERENCE Slerp: (R0^-1 R_t)^q = (R0^-1 R1)^p for t = p/q; exact endpoints; NaN throws.
            stats = nuga.validations.DataStatistics();
            fractions = [1, 4; 1, 3; 1, 2; 2, 3; 3, 4];
            if obj.Reference.IsNonDegenerate
                nrm = 0.3;
            else
                nrm = 0.02;
            end
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                a = obj.generatorScaledBivector(nrm);
                b = obj.generatorScaledBivector(nrm);
                stats.add(nuga.validations.QuadraticSubspaceSuite.guard(@slerpError));
            end
            obj.Print('Slerp: (R₀⁻¹R_t)^q = (R₀⁻¹R₁)^p for t = p/q; exact endpoints; NaN throws', stats);

            function e = slerpError()
                %SLERPERROR One trial of runSlerpReference: slerp error against the reference.
                la = obj.generator(a);
                r0Inverse = nuga.validations.QuadraticChecks.referenceExp(-la);
                relativeRotor = r0Inverse * nuga.validations.QuadraticChecks.referenceExp(obj.generator(b));
                e = 0.0;
                for row = 1:size(fractions, 1)
                    p = fractions(row, 1);
                    q = fractions(row, 2);
                    rt = nuga.validations.QuadraticChecks.referenceExp(obj.generator(a.slerp(b, p / q)));
                    step = r0Inverse * rt;
                    e = e + nuga.validations.QuadraticBivectorSuite.rel(nuga.validations.QuadraticBivectorSuite.power(step, q), nuga.validations.QuadraticBivectorSuite.power(relativeRotor, p));
                end
                e = e + nuga.validations.QuadraticBivectorSuite.sameBits(a.slerp(b, 0.0).CoefficientsMatrix, a.CoefficientsMatrix);
                e = e + nuga.validations.QuadraticBivectorSuite.sameBits(a.slerp(b, -0.5).CoefficientsMatrix, a.CoefficientsMatrix);
                e = e + nuga.validations.QuadraticBivectorSuite.sameBits(a.slerp(b, 1.0).CoefficientsMatrix, b.CoefficientsMatrix);
                e = e + nuga.validations.QuadraticBivectorSuite.sameBits(a.slerp(b, 1.5).CoefficientsMatrix, b.CoefficientsMatrix);
                e = e + nuga.validations.QuadraticChecks.expectThrows(nuga.validations.QuadraticSubspaceSuite.VALUE_ERRORS, @() a.slerp(b, NaN));
            end
        end

        % --------------------------------------------------------------------------------------------
        function runCayleyReference(obj)
            %RUNCAYLEYREFERENCE Cayley rotor: (I + L)*R = I - L and isometry.
            n = obj.N;
            rnd = obj.Random;
            stats = nuga.validations.DataStatistics();
            identity = eye(n);
            for trial = 1:obj.Trials %#ok<FXUP>
                b = obj.generatorScaledBivector(0.1 + 1.9 * rnd.nextDouble());
                lMat = obj.generator(b);
                stats.add(nuga.validations.QuadraticSubspaceSuite.guard(@cayleyError));
            end
            obj.Print('Cayley rotor: (I + L)·R = I − L and isometry', stats);

            function e = cayleyError()
                %CAYLEYERROR One trial of runCayleyReference: cayley error against the reference.
                r = b.getCayleyTransformRotor();
                e = nuga.validations.QuadraticBivectorSuite.rel((identity + lMat) * r, identity - lMat) + nuga.validations.QuadraticChecks.isometryError(obj.Reference, r);
            end
        end

        % --------------------------------------------------------------------------------------------
        function runPfaffianDeterminantReference(obj)
            %RUNPFAFFIANDETERMINANTREFERENCE Pfaffian (sign and value) and Determinant of frame bivectors; Pf^2 = det.
            n = obj.N;
            rnd = obj.Random;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics();
            for trial = 0:obj.HeavyTrials - 1
                fullCover = mod(n, 2) == 0 && mod(trial, 3) ~= 0;
                if fullCover
                    planeCount = floor(n / 2);
                else
                    planeCount = rnd.nextIn(1, max(1, floor((n - 1) / 2)) + 1);
                end
                f = obj.randomFrameBivector(planeCount, @nuga.validations.QuadraticBivectorSuite.nonNullPair, 1.0, true);
                if isempty(f)
                    f = obj.randomFrameBivector(planeCount, @nuga.validations.QuadraticBivectorSuite.anyPair);
                end
                if isempty(f)
                    continue;
                end
                stats.add(nuga.validations.QuadraticSubspaceSuite.guard(@pfaffianError));
            end
            obj.Print('Pfaffian (sign and value) and Determinant() of frame bivectors; Pf² = det', stats);

            function e = pfaffianError()
                %PFAFFIANERROR One trial of runPfaffianDeterminantReference: pfaffian error against the reference.
                [pfSign, pfLog] = f.Bivector.pfaffian();
                [detSign, detLog] = f.Bivector.determinant();
                covers = 2 * numel(f.Planes) == n;
                if ~covers
                    if pfSign == 0
                        e = 0.0;
                    else
                        e = abs(nuga.validations.QuadraticBivectorSuite.detValue([pfSign, pfLog])) / nuga.validations.QuadraticBivectorSuite.norm(f.Coefficients) ^ (0.5 * n);
                    end
                    e = e + abs(nuga.validations.QuadraticBivectorSuite.detValue([detSign, detLog])) / nuga.validations.QuadraticBivectorSuite.norm(f.Coefficients) ^ n;
                    return;
                end
                permutation = zeros(1, 2 * numel(f.Planes));
                for ii = 1:numel(f.Planes)
                    permutation(2 * ii - 1) = f.Planes{ii}.A;
                    permutation(2 * ii) = f.Planes{ii}.B;
                end
                expectedPf = nuga.validations.ReferenceSubspace.determinant(f.Frame) * nuga.validations.QuadraticBivectorSuite.permutationSign(permutation);
                for ii = 1:numel(f.Planes)
                    expectedPf = expectedPf * f.Planes{ii}.W;
                end
                e = abs(nuga.validations.QuadraticBivectorSuite.detValue([pfSign, pfLog]) - expectedPf) / abs(expectedPf);
                e = e + abs(nuga.validations.QuadraticBivectorSuite.detValue([detSign, detLog]) - expectedPf * expectedPf) / (expectedPf * expectedPf);
                randomBivector = sp.bivectorFromCoefficientsMatrix(nuga.validations.QuadraticChecks.randomSkew(rnd, n, 1.0));
                [rs, rl] = randomBivector.pfaffian();
                randomPf = nuga.validations.QuadraticBivectorSuite.detValue([rs, rl]);
                [rs, rl] = randomBivector.determinant();
                randomDet = nuga.validations.QuadraticBivectorSuite.detValue([rs, rl]);
                e = e + abs(randomPf * randomPf - randomDet) / nuga.validations.GrassmannChecks.pyMax(abs(randomDet), nuga.validations.QuadraticBivectorSuite.EPS);
            end
        end

        % --------------------------------------------------------------------------------------------
        function d = planeMatrix(obj, p, weightFactor)
            %PLANEMATRIX The coefficient matrix of one frame plane (in frame coordinates), scaled by weightFactor.
            d = zeros(obj.N, obj.N);
            d(p.A, p.B) = p.W * weightFactor;
            d(p.B, p.A) = -p.W * weightFactor;
        end

        function runSimpleBladeReference(obj)
            %RUNSIMPLEBLADEREFERENCE IsSimpleBlade decisions and QuadBladeNormSquared = 4 sum s_k s_l.
            n = obj.N;
            sp = obj.Space;
            stats = nuga.validations.DataStatistics();
            for trial = 0:obj.HeavyTrials - 1
                if n >= 4 && mod(trial, 2) == 0
                    planeCount = 2;
                else
                    planeCount = 1;
                end
                f = obj.randomFrameBivector(planeCount, @nuga.validations.QuadraticBivectorSuite.anyPair);
                if isempty(f)
                    continue;
                end
                stats.add(nuga.validations.QuadraticSubspaceSuite.guard(@simpleError));
            end
            obj.Print('IsSimpleBlade decisions (1 plane / 2 planes, ratio 1e-3) and QuadBladeNormSquared = 4Σ s_k s_l', stats);

            function e = simpleError()
                %SIMPLEERROR One trial of runSimpleBladeReference: simple error against the reference.
                e = nuga.validations.QuadraticSubspaceSuite.decision(f.Bivector.isSimpleBlade(), planeCount == 1);
                count = numel(f.Planes);
                s = zeros(1, count);
                for ii = 1:count
                    s(ii) = f.Planes{ii}.W * f.Planes{ii}.W * f.Planes{ii}.S;
                end
                expected = 0.0;
                for kk = 1:count
                    for mm = kk + 1:count
                        expected = expected + 4.0 * s(kk) * s(mm);
                    end
                end
                total = 0;
                for ii = 1:count
                    total = total + f.Planes{ii}.W * f.Planes{ii}.W;
                end
                scale = total ^ 2;
                e = e + abs(f.Bivector.quadBladeNormSquared() - expected) / scale;
                if planeCount == 2
                    unbalanced = f.Frame * obj.planeMatrix(f.Planes{1}, 1.0) * f.Frame.' ...
                        + f.Frame * obj.planeMatrix(f.Planes{2}, 1e-3) * f.Frame.';
                    e = e + nuga.validations.QuadraticSubspaceSuite.decision(sp.bivectorFromCoefficientsMatrix(unbalanced).isSimpleBlade(), false);
                end
            end
        end

        % --------------------------------------------------------------------------------------------
        function e = commutingDecompositionError(obj, bivector, blades)
            %COMMUTINGDECOMPOSITIONERROR Reconstruction, L-invariance, commutation and M-orthogonality of a blade list.
            c = bivector.CoefficientsMatrix;
            lMat = obj.generator(bivector);
            lNorm = nuga.validations.QuadraticBivectorSuite.norm(lMat);
            e = nuga.validations.QuadraticBivectorSuite.reconstructionError(blades, c);
            if numel(blades) > floor(obj.N / 2)
                e = e + 1.0;
            end
            generators = {};
            for i = 1:numel(blades)
                blade = blades{i};
                if blade.SubspaceDimensions ~= 2
                    continue;
                end
                q = blade.BasisMatrix;
                lq = lMat * q;
                e = e + nuga.validations.QuadraticBivectorSuite.fro(lq - q * (q.' * lq)) / lNorm;
                generators{end + 1} = nuga.validations.QuadraticBivectorSuite.bladeMatrix(blade) * obj.M; %#ok<AGROW>
            end
            scale = lNorm * lNorm;
            for i = 1:numel(generators)
                for j = i + 1:numel(generators)
                    gi = generators{i};
                    gj = generators{j};
                    e = e + nuga.validations.QuadraticBivectorSuite.fro(gi * gj - gj * gi) / scale;
                    e = e + abs(trace(gi * gj)) / scale;
                end
            end
        end

        function b = screwBivector(obj)
            %SCREWBIVECTOR Rotation plus a commuting null plane (nilpotent L-block), or [] when the metric lacks one.
            rnd = obj.Random;
            ref = obj.Reference;
            keys = zeros(1, numel(ref.PositiveAxes));
            for i = 1:numel(keys)
                keys(i) = rnd.next();
            end
            [~, order] = sort(keys);
            positive = ref.PositiveAxes(order);
            negative = ref.NegativeAxes;
            if numel(positive) < 4 || numel(negative) < 1
                b = [];
                return;
            end
            [r, ~] = obj.randomIsometry();
            frame = r * ref.Frame;
            fa = frame(:, positive(1));
            fb = frame(:, positive(2));
            fp = frame(:, positive(3));
            fc = frame(:, positive(4));
            fq = frame(:, negative(rnd.next(numel(negative)) + 1));
            u = fp + fq;
            w1 = obj.randomSign() * (0.5 + rnd.nextDouble());
            w2 = obj.randomSign() * (0.5 + rnd.nextDouble());
            c = (fa * fb.' - fb * fa.') * w1 + (u * fc.' - fc * u.') * w2;
            b = obj.Space.bivectorFromCoefficientsMatrix(c);
        end

        function runDecompositionReference(obj)
            %RUNDECOMPOSITIONREFERENCE Decompositions reconstruct C; commuting frame and screw bivectors.
            n = obj.N;
            rnd = obj.Random;
            randomStats = nuga.validations.DataStatistics();
            commuting = nuga.validations.DataStatistics();
            screw = nuga.validations.DataStatistics();
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                b = obj.generatorScaledBivector(1.0);
                randomStats.add(nuga.validations.QuadraticSubspaceSuite.guard(@() nuga.validations.QuadraticBivectorSuite.reconstructionError(b.decomposeToBlades(), b.CoefficientsMatrix) ...
                    + nuga.validations.QuadraticBivectorSuite.reconstructionError(b.getInvariantSubspaces(), b.CoefficientsMatrix) ...
                    + nuga.validations.QuadraticBivectorSuite.reconstructionError(b.getCommutingSubspaces(), b.CoefficientsMatrix)));
                f = obj.randomFrameBivector(rnd.nextIn(1, max(1, floor(n / 2)) + 1), @nuga.validations.QuadraticBivectorSuite.anyPair);
                if ~isempty(f)
                    commuting.add(nuga.validations.QuadraticSubspaceSuite.guard(@() obj.commutingDecompositionError(f.Bivector, f.Bivector.decomposeToBlades()) ...
                        + obj.commutingDecompositionError(f.Bivector, f.Bivector.getInvariantSubspaces()) ...
                        + obj.commutingDecompositionError(f.Bivector, f.Bivector.getCommutingSubspaces())));
                end
                sb = obj.screwBivector();
                if ~isempty(sb)
                    screw.add(nuga.validations.QuadraticSubspaceSuite.guard(@() obj.commutingDecompositionError(sb, sb.decomposeToBlades())));
                end
            end
            obj.Print('Decompositions of random bivectors reconstruct C (all metrics)', randomStats);
            obj.Print('Commuting frame bivectors: reconstruction + L-invariance + commutation + M-orthogonality', commuting);
            if screw.count() > 0
                obj.Print('Screw bivector (rotation + commuting null plane, nilpotent L-block): commuting decomposition', screw);
            end
        end

        % --------------------------------------------------------------------------------------------
        function runProjectionAndSupportReference(obj)
            %RUNPROJECTIONANDSUPPORTREFERENCE ProjectVector = U*J*U'*M (idempotent) and SolveSupport(L^2 z).
            n = obj.N;
            rnd = obj.Random;
            projection = nuga.validations.DataStatistics();
            support = nuga.validations.DataStatistics();
            count = 0;
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                f = obj.randomFrameBivector(rnd.nextIn(1, max(1, floor(n / 2)) + 1), @nuga.validations.QuadraticBivectorSuite.nonNullPair);
                if isempty(f)
                    continue;
                end
                count = count + 1;
                p = obj.frameSupportProjector(f);
                pScale = nuga.validations.GrassmannChecks.pyMax(1.0, nuga.validations.QuadraticBivectorSuite.fro(p));
                v = nuga.validations.QuadraticChecks.randomVector(rnd, n);
                b = f.Bivector;
                projection.add(nuga.validations.QuadraticSubspaceSuite.guard(@projectionError));
                support.add(nuga.validations.QuadraticSubspaceSuite.guard(@supportError));
            end
            if count == 0
                return;
            end
            obj.Print('ProjectVector = M-orthogonal support projector U·J·UᵀM (simple and general paths), idempotent', projection);
            obj.Print('SolveSupport(L²z): L·x = y and x ∈ range(L)', support);

            function e = projectionError()
                %PROJECTIONERROR One trial of runProjectionAndSupportReference: projection error against the reference.
                projected = b.projectVector(v);
                e = nuga.validations.QuadraticBivectorSuite.l2(projected - p * v) / (pScale * nuga.validations.QuadraticBivectorSuite.l2(v));
                e = e + nuga.validations.QuadraticBivectorSuite.l2(b.projectVector(projected) - projected) / (pScale * nuga.validations.QuadraticBivectorSuite.l2(v));
                e = e + nuga.validations.QuadraticBivectorSuite.l2(b.rejectionOfVector(v) - (v - projected)) / nuga.validations.QuadraticBivectorSuite.l2(v);
            end

            function e = supportError()
                %SUPPORTERROR One trial of runProjectionAndSupportReference: support error against the reference.
                z = nuga.validations.QuadraticChecks.randomVector(rnd, n);
                y = b.applyMatrix(b.applyMatrix(z));
                x = b.solveSupport(y);
                e = nuga.validations.QuadraticBivectorSuite.l2(b.applyMatrix(x) - y) / nuga.validations.GrassmannChecks.pyMax(nuga.validations.QuadraticBivectorSuite.l2(y), nuga.validations.QuadraticBivectorSuite.EPS);
                e = e + nuga.validations.QuadraticBivectorSuite.l2(p * x - x) / (pScale * nuga.validations.GrassmannChecks.pyMax(nuga.validations.QuadraticBivectorSuite.l2(x), nuga.validations.QuadraticBivectorSuite.EPS));
            end
        end

        % --------------------------------------------------------------------------------------------
        function runMapReference(obj)
            %RUNMAPREFERENCE MapUsing = S*C*S' (any S, isometries, similitudes); hyperplane / subspace reflections.
            n = obj.N;
            rnd = obj.Random;
            sp = obj.Space;
            metric = obj.M;
            ref = obj.Reference;
            stats = nuga.validations.DataStatistics();
            reflections = nuga.validations.DataStatistics();
            identity = eye(n);
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                b = obj.generatorScaledBivector(1.0);
                c = b.CoefficientsMatrix;
                cNorm = nuga.validations.QuadraticBivectorSuite.norm(c);
                stats.add(nuga.validations.QuadraticSubspaceSuite.guard(@mapError));
                if ref.Rank == 0
                    continue;
                end
                reflections.add(nuga.validations.QuadraticSubspaceSuite.guard(@reflectionError));
            end
            obj.Print('MapUsing = S·C·Sᵀ (any S), isometry ⇒ S·L·S⁻¹, similitude/buffer overloads, aliasing throws', stats);
            if ref.Rank > 0
                obj.Print('ReflectInHyperplane = H·C·Hᵀ and ReflectInSubspace = (2P − I)·C·(2P − I)ᵀ', reflections);
            end

            function e = mapError()
                %MAPERROR One trial of runMapReference: map error against the reference.
                s = identity + nuga.validations.QuadraticChecks.randomDense(rnd, n, n) * 0.3;
                sNorm = nuga.validations.GrassmannChecks.pyMax(1.0, nuga.validations.QuadraticBivectorSuite.fro(s));
                e = nuga.validations.QuadraticBivectorSuite.relTo(b.mapUsing(s).CoefficientsMatrix, s * c * s.', sNorm * sNorm * cNorm);
                [r, rInverse] = obj.randomIsometry();
                mapped = b.mapUsing(r);
                expectedL = r * obj.generator(b) * rInverse;
                e = e + nuga.validations.QuadraticBivectorSuite.relTo(obj.generator(mapped), expectedL, nuga.validations.GrassmannChecks.pyMax(1.0, nuga.validations.QuadraticBivectorSuite.fro(r) ^ 2) * nuga.validations.QuadraticBivectorSuite.norm(obj.generator(b)));
                if ~ref.IsNonDegenerate
                    return;
                end
                similitude = sp.randomSimilitude(rnd.Generator, rnd.nextIn(1, n + 1));
                viaSimilitude = b.mapUsing(similitude);
                e = e + nuga.validations.QuadraticBivectorSuite.sameBits(viaSimilitude.CoefficientsMatrix, b.mapUsing(similitude.getSimilarityMatrix()).CoefficientsMatrix);
                % C# buffer overload MapUsing(similitude, result, temp) -> a second call
                e = e + nuga.validations.QuadraticBivectorSuite.sameBits(b.mapUsing(similitude).CoefficientsMatrix, viaSimilitude.CoefficientsMatrix);
            end

            function e = reflectionError()
                %REFLECTIONERROR One trial of runMapReference: reflection error against the reference.
                normal = nuga.validations.QuadraticChecks.randomNonNullNormal(ref, rnd, 0.3);
                h = nuga.validations.QuadraticChecks.referenceReflection(ref, normal);
                hNorm = nuga.validations.GrassmannChecks.pyMax(1.0, nuga.validations.QuadraticBivectorSuite.fro(h));
                e = nuga.validations.QuadraticBivectorSuite.relTo(b.reflectInHyperplane(normal).CoefficientsMatrix, h * c * h.', hNorm * hNorm * cNorm);
                if n >= 2
                    k = rnd.nextIn(1, n);
                    subspace = sp.subspace(nuga.validations.QuadraticChecks.randomDense(rnd, n, k));
                    q = subspace.BasisMatrix;
                    gram = q.' * metric * q;
                    if nuga.validations.ReferenceSubspace.conditionNumber(gram) <= 1e4
                        reflector = 2.0 * (q * inv(gram) * (q.' * metric)) - identity; %#ok<MINV>
                        rNorm = nuga.validations.GrassmannChecks.pyMax(1.0, nuga.validations.QuadraticBivectorSuite.fro(reflector));
                        e = e + nuga.validations.QuadraticBivectorSuite.relTo(b.reflectInSubspace(subspace).CoefficientsMatrix, reflector * c * reflector.', ...
                            rNorm * rNorm * cNorm);
                    end
                end
                e = e + nuga.validations.QuadraticBivectorSuite.sameBits(b.reflectInSubspace(sp.scalar(1.0)).CoefficientsMatrix, c);
                e = e + nuga.validations.QuadraticBivectorSuite.sameBits(b.reflectInSubspace(sp.pseudoscalar()).CoefficientsMatrix, c);
            end
        end

        % --------------------------------------------------------------------------------------------
        function runInPlaceCacheInvalidation(obj)
            %RUNINPLACECACHEINVALIDATION Cached results after Add/Subtract/Scale/NormalizeInPlace = a fresh bivector.
            n = obj.N;
            rnd = obj.Random;
            sp = obj.Space;
            if n < 4
                return;
            end
            stats = nuga.validations.DataStatistics();
            for trial = 1:obj.HeavyTrials %#ok<FXUP>
                u = nuga.validations.QuadraticChecks.randomVector(rnd, n);
                w = nuga.validations.QuadraticChecks.randomVector(rnd, n);
                other = obj.generatorScaledBivector(1.0);
                v = nuga.validations.QuadraticChecks.randomVector(rnd, n);
                operations = {@(x) x.addInPlace(other), @(x) x.subtractInPlace(other), @opScale, @opNormalize};
                stats.add(nuga.validations.QuadraticSubspaceSuite.guard(@cacheError));
            end
            obj.Print('Cache invalidation after Add/Subtract/Scale/NormalizeInPlace (differing results vs fresh bivector)', stats);

            function opScale(x)
                %OPSCALE Two in-place operations that end in a scaling.
                x.addInPlace(other);
                x.scaleInPlace(-1.75);
            end

            function opNormalize(x)
                %OPNORMALIZE Two in-place operations that end in a normalization.
                x.addInPlace(other);
                x.normalizeInPlace();
            end

            function e = cacheError()
                %CACHEERROR One trial of runInPlaceCacheInvalidation: cache error against the reference.
                e = 0.0;
                for ii = 1:numel(operations)
                    operation = operations{ii};
                    b = sp.bivectorFromOuterProduct(u, w);
                    nuga.validations.QuadraticBivectorSuite.touch(b, v);
                    operation(b);
                    fresh = sp.bivectorFromCoefficientsMatrix(b.CoefficientsMatrix);
                    fb = nuga.validations.QuadraticBivectorSuite.fingerprint(b, v);
                    ff = nuga.validations.QuadraticBivectorSuite.fingerprint(fresh, v);
                    common = min(numel(fb), numel(ff));
                    e = e + sum(fb(1:common) ~= ff(1:common));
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

        function x = norm(a)
            %NORM max(fro(a), 5e-324).
            x = nuga.validations.GrassmannChecks.pyMax(nuga.validations.QuadraticBivectorSuite.fro(a), nuga.validations.QuadraticBivectorSuite.EPS);
        end

        function e = rel(actual, expected)
            %REL ||actual - expected||_F / max(1, ||expected||_F).
            e = nuga.validations.QuadraticBivectorSuite.fro(double(actual) - double(expected)) / nuga.validations.GrassmannChecks.pyMax(1.0, nuga.validations.QuadraticBivectorSuite.fro(expected));
        end

        function e = relTo(actual, expected, scale)
            %RELTO ||actual - expected||_F / max(scale, 5e-324).
            e = nuga.validations.QuadraticBivectorSuite.fro(double(actual) - double(expected)) / nuga.validations.GrassmannChecks.pyMax(scale, nuga.validations.QuadraticBivectorSuite.EPS);
        end

        function e = sameBits(a, b)
            %SAMEBITS 0 when a and b have the same size and equal entries (-0 = 0, NaN differs), else 1.
            e = double(~(isequal(size(a), size(b)) && isequal(a(:), b(:))));
        end

        function v = detValue(data)
            %DETVALUE sign*exp(logAbs) of a [sign, logAbs] pair (0 for sign 0).
            if data(1) == 0
                v = 0.0;
            else
                v = double(data(1)) * exp(data(2));
            end
        end

        function m = bladeMatrix(blade)
            %BLADEMATRIX (u v' - v u') * w of a 2-blade with basis columns u, v and weight w.
            u = blade.BasisMatrix(:, 1);
            v = blade.BasisMatrix(:, 2);
            m = (u * v.' - v * u.') * blade.Weight;
        end

        function r = power(a, k)
            %POWER a^k by k successive products (identity for k = 0).
            r = eye(size(a, 1));
            for i = 1:k
                r = r * a;
            end
        end

        function s = permutationSign(permutation)
            %PERMUTATIONSIGN Sign of a permutation of 1..numel(permutation) (from its cycle lengths).
            visited = false(1, numel(permutation));
            s = 1.0;
            for i = 1:numel(permutation)
                if visited(i)
                    continue;
                end
                len = 0;
                j = i;
                while ~visited(j)
                    visited(j) = true;
                    len = len + 1;
                    j = permutation(j);
                end
                if mod(len, 2) == 0
                    s = -s;
                end
            end
        end

        function tf = anyPair(ja, jb) %#ok<INUSD>
            %ANYPAIR Every axis pair is admissible.
            tf = true;
        end

        function tf = nonNullPair(ja, jb)
            %NONNULLPAIR Pairs of two non-null axes (Ja*Jb ~= 0).
            tf = ja * jb ~= 0.0;
        end

        function s = frameNormSquared(f)
            %FRAMENORMSQUARED sum of w^2 * Ja*Jb over the planes of a frame bivector.
            s = 0;
            for i = 1:numel(f.Planes)
                p = f.Planes{i};
                s = s + p.W * p.W * p.S;
            end
        end

        function e = reconstructionError(blades, c)
            %RECONSTRUCTIONERROR ||sum bladeMatrix - C||_F / ||C|| plus 1 per blade that is not a 2-blade.
            n = size(c, 1);
            total = zeros(n, n);
            e = 0.0;
            for i = 1:numel(blades)
                blade = blades{i};
                if blade.SubspaceDimensions ~= 2
                    e = e + 1.0;
                    continue;
                end
                total = total + nuga.validations.QuadraticBivectorSuite.bladeMatrix(blade);
            end
            e = e + nuga.validations.QuadraticBivectorSuite.fro(total - c) / nuga.validations.QuadraticBivectorSuite.norm(c);
        end

        function touch(b, v)
            %TOUCH Fill the bivector's caches (generator, norm, projector, support solver, exp, decomposition).
            b.getIsometryGeneratorMatrix();
            b.normSquared();
            b.projectVector(v);
            b.solveSupport(v);
            b.expAsMatrix();
            b.decomposeToBlades();
        end

        function values = fingerprint(b, v)
            %FINGERPRINT Column of the results of a fixed set of operations (generator, norm, projection, ...).
            parts = {};
            g = b.getIsometryGeneratorMatrix();
            parts{end + 1} = g(:);
            parts{end + 1} = b.normSquared();
            x = b.projectVector(v);
            parts{end + 1} = x(:);
            x = b.solveSupport(v);
            parts{end + 1} = x(:);
            x = b.expAsMatrix();
            parts{end + 1} = x(:);
            x = b.applyMatrix(v);
            parts{end + 1} = x(:);
            blades = b.decomposeToBlades();
            for i = 1:numel(blades)
                parts{end + 1} = blades{i}.Weight; %#ok<AGROW>
                parts{end + 1} = blades{i}.BasisMatrix(:); %#ok<AGROW>
            end
            values = vertcat(parts{:});
        end
    end
end
