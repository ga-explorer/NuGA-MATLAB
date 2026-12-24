classdef EuclideanBivectorAccuracyEvaluator < nuga.validations.EvaluatorBase
    %EUCLIDEANBIVECTORACCURACYEVALUATOR Bivector benchmarks of the Euclidean quadratic space.
    %   Port of validations/euclidean_bivector.py (C# EuclideanBivectorAccuracyEvaluator):
    %   triangle inequality, the generic nuga.validations.QuadraticBivectorSuite, then the
    %   Euclidean-only closed-form exponential (with the Schur forward/inverse round trip) and the
    %   deterministic simple-blade test with the "new Pfaffian()" override.
    %
    %   ev = nuga.validations.EuclideanBivectorAccuracyEvaluator(dimensions, trials = 1000, seed = 42, verbose = false)
    %   results = nuga.validations.EuclideanBivectorAccuracyEvaluator.runFullBenchmarks(dims, trials, seed, verbose)
    %
    %   Porting notes
    %   - Python QuadraticBivector.pfaffian(random) calls the base-class method on a
    %     EuclideanBivector; MATLAB cannot call a superclass method from outside the class, so
    %     the base value is the pfaffian of a nuga.QuadraticBivector built on the same space
    %     and coefficients (the same computation on the same data).
    %   - The SchurReduction methods are nuga.EuclideanBivector.schurApplyForwardToVector /
    %     schurApplyInverseToVector on the struct returned by getSchurReduction.

    properties (SetAccess = protected)
        Space       % nuga.EuclideanQuadraticSpace of dimension Dimensions
        Reference   % nuga.validations.ReferenceMetricContext of the identity metric
        Suite       % nuga.validations.QuadraticBivectorSuite on Space and Reference
    end

    methods
        function obj = EuclideanBivectorAccuracyEvaluator(dimensions, trials, seed, verbose)
            %EUCLIDEANBIVECTORACCURACYEVALUATOR EuclideanBivectorAccuracyEvaluator(dimensions, trials = 1000, seed = 42, verbose = false)
            if nargin < 2, trials = []; end
            if nargin < 3, seed = []; end
            if nargin < 4, verbose = []; end
            obj@nuga.validations.EvaluatorBase(dimensions, trials, seed, verbose);
            obj.Space = nuga.EuclideanQuadraticSpace.euclidean(obj.Dimensions);
            obj.Reference = nuga.validations.ReferenceMetricContext.fromDiagonalSigns(ones(obj.Dimensions, 1));
            obj.Suite = nuga.validations.QuadraticBivectorSuite(obj.Space, obj.Reference, obj.Random, ...
                obj.Trials, @(varargin) obj.printResults(varargin{:}));
        end

        function list = benchmarks(obj)
            %BENCHMARKS Triangle inequality, the generic suite, closed-form exp, simple-blade/Pfaffian.
            list = {@() obj.runTriangleInequalityBenchmark(), @() obj.Suite.runAll(), ...
                @() obj.runClosedFormExponentialBenchmark(), @() obj.runSimpleBladeDeterministicAndPfaffianBenchmark()};
        end

        function runClosedFormExponentialBenchmark(obj)
            %RUNCLOSEDFORMEXPONENTIALBENCHMARK ApplyExponentialClosedForm vs reference exp(tC)*v; Schur round trip.
            chk = nuga.validations.QuadraticChecks();
            n = obj.Dimensions;
            rnd = obj.Random;
            s = nuga.validations.DataStatistics();
            times = [-2.0, 0.5, 1.0];
            for trial = 0:obj.Trials - 1
                if mod(trial, 2) == 0
                    scale = 0.3;
                else
                    scale = 5.0;
                end
                biv = obj.Space.bivectorFromCoefficientsMatrix(chk.randomSkew(rnd, n, scale));
                v = chk.randomVector(rnd, n);
                v = v(:);
                s.add(nuga.validations.QuadraticSubspaceSuite.guard(@() closedFormError()));
            end
            obj.printResults('ApplyExponentialClosedForm vs reference exp(tC)·v; Schur forward/inverse round trip', s);

            function err = closedFormError()
                %CLOSEDFORMERROR One trial of runClosedFormExponentialBenchmark: closed form error against the reference.
                err = 0.0;
                for t = times
                    expected = chk.referenceExp(biv.CoefficientsMatrix * t) * v;
                    actual = biv.applyExponentialClosedForm(t, v);
                    err = err + l2(actual(:) - expected) / l2(v);
                end
                schur = biv.getSchurReduction();
                roundTrip = nuga.EuclideanBivector.schurApplyInverseToVector(schur, ...
                    nuga.EuclideanBivector.schurApplyForwardToVector(schur, v));
                err = err + l2(roundTrip(:) - v) / l2(v);
            end
        end

        function runSimpleBladeDeterministicAndPfaffianBenchmark(obj)
            %RUNSIMPLEBLADEDETERMINISTICANDPFAFFIANBENCHMARK IsSimpleBladeDeterministic decisions and new Pfaffian() = base Pfaffian().
            chk = nuga.validations.QuadraticChecks();
            n = obj.Dimensions;
            rnd = obj.Random;
            sp = obj.Space;
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                s.add(nuga.validations.QuadraticSubspaceSuite.guard(@() simpleBladeError()));
            end
            obj.printResults('IsSimpleBladeDeterministic decisions and new Pfaffian() = base Pfaffian()', s);

            function err = simpleBladeError()
                %SIMPLEBLADEERROR One trial of runSimpleBladeDeterministicAndPfaffianBenchmark: simple blade error against the reference.
                u = chk.randomVector(rnd, n);
                w = chk.randomVector(rnd, n);
                err = double(~sp.bivectorFromOuterProduct(u, w).isSimpleBladeDeterministic());
                if n >= 4
                    q = chk.randomOrthonormalColumns(rnd, n, 4);
                    for ratio = [1.0, 1e-3]
                        c = (q(:, 1) * q(:, 2).' - q(:, 2) * q(:, 1).' ...
                            + (q(:, 3) * q(:, 4).' - q(:, 4) * q(:, 3).') * ratio);
                        err = err + double(sp.bivectorFromCoefficientsMatrix(c).isSimpleBladeDeterministic());
                    end
                end
                randomBiv = sp.bivectorFromCoefficientsMatrix(chk.randomSkew(rnd, n, 1.0));
                [dSign, dLog] = randomBiv.pfaffian();
                base = nuga.QuadraticBivector(randomBiv.BaseSpace, randomBiv.CoefficientsMatrix);   % QuadraticBivector.pfaffian(random)
                [bSign, bLog] = base.pfaffian();
                same = detValue(dSign, dLog) == detValue(bSign, bLog) && ((dSign == 0) == (bSign == 0));
                err = err + double(~same);
            end
        end

        function runTriangleInequalityBenchmark(obj)
            %RUNTRIANGLEINEQUALITYBENCHMARK Triangle Inequality (max(0, dAC - dAB - dBC)).
            s = nuga.validations.DataStatistics();
            g = obj.Random.Generator;
            for t = 1:obj.Trials
                a = obj.Space.randomBivector(g);
                b = obj.Space.randomBivector(g);
                c = obj.Space.randomBivector(g);
                s.add(max(0.0, a.metricDistanceTo(c) - a.metricDistanceTo(b) - b.metricDistanceTo(c)));
            end
            obj.printResults('Triangle Inequality (max(0, dAC - dAB - dBC))', s);
        end
    end

    methods (Static)
        function results = runFullBenchmarks(dimensionsList, trials, seed, verbose)
            %RUNFULLBENCHMARKS One evaluator per dimension; returns the concatenated results (cell).
            %   runFullBenchmarks(dimensionsList, trials = 1000, seed = 42, verbose = true)
            if nargin < 2 || isempty(trials), trials = 1000; end
            if nargin < 3 || isempty(seed), seed = 42; end
            if nargin < 4 || isempty(verbose), verbose = true; end
            results = {};
            for n = double(dimensionsList(:).')
                ev = nuga.validations.EuclideanBivectorAccuracyEvaluator(n, trials, seed, verbose);
                results = [results, ev.runFullBenchmark()]; %#ok<AGROW>
            end
        end
    end
end

% ============================================================================== local functions
function x = l2(v)
%L2 Python l2 (quadratic_bivector_suite): 2-norm of the flattened array.
x = norm(reshape(double(v), [], 1));
end

function x = detValue(sgn, logAbs)
%DETVALUE Python det_value((sign, log_abs)) of quadratic_bivector_suite: 0, or sign * exp(log_abs).
if sgn == 0
    x = 0.0;
else
    x = double(sgn) * exp(logAbs);
end
end
