classdef SylvesterBivectorAccuracyEvaluator < nuga.validations.SylvesterEvaluatorBase
    %SYLVESTERBIVECTORACCURACYEVALUATOR Accuracy benchmarks of the bivectors of a Sylvester test space.
    %   Port of validations/sylvester_bivector.py (C# Validations/Bivectors/
    %   SylvesterBivectorAccuracyEvaluator.cs): generator conversions, base-space consistency
    %   through T, triangle inequality, simple-blade projection and the generic
    %   nuga.validations.QuadraticBivectorSuite on every Sylvester test space.
    %
    %   e = nuga.validations.SylvesterBivectorAccuracyEvaluator(testSpace, trials, seed, verbose)
    %   results = e.runFullBenchmark()
    %   results = nuga.validations.SylvesterBivectorAccuracyEvaluator.runFullBenchmarks(dims, trials, seed, verbose)

    properties (SetAccess = protected)
        Suite       % nuga.validations.QuadraticBivectorSuite
    end

    methods
        function obj = SylvesterBivectorAccuracyEvaluator(testSpace, trials, seed, verbose)
            %SYLVESTERBIVECTORACCURACYEVALUATOR Evaluator for one nuga.validations.SylvesterTestSpace.
            if nargin < 2 || isempty(trials), trials = 1000; end
            if nargin < 3 || isempty(seed), seed = 42; end
            if nargin < 4 || isempty(verbose), verbose = false; end
            obj@nuga.validations.SylvesterEvaluatorBase(testSpace, trials, seed, verbose);
            obj.Suite = nuga.validations.QuadraticBivectorSuite(obj.Space, obj.Reference, obj.Random, obj.Trials, ...
                @(name, stats) obj.printResults(name, stats));
        end

        function list = benchmarks(obj)
            %BENCHMARKS The benchmarks in the C# RunFullBenchmark order (cell of function handles).
            list = {@() obj.runGeneratorConversionsBenchmark(), @() obj.runBaseSpaceConsistencyBenchmark(), ...
                @() obj.runTriangleInequalityBenchmark(), @() obj.runProjectVectorSimpleBladeBenchmark(), ...
                @() obj.Suite.runAll()};
        end

        function runGeneratorConversionsBenchmark(obj)
            %RUNGENERATORCONVERSIONSBENCHMARK L = CM, inverse map, metric-skew, 2-form MCM.
            F = @nuga.validations.SylvesterBivectorAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            m = obj.ReferenceMetric;
            mn = obj.MetricNorm;
            ts = obj.TestSpace;
            sp = obj.Space;
            for t = 1:obj.Trials
                biv = sp.randomBivector(obj.Random.Generator);
                c = biv.CoefficientsMatrix;
                cn = nuga.validations.SylvesterBivectorAccuracyEvaluator.coefficients(biv);
                expectedL = c * m;
                l = biv.getIsometryGeneratorMatrix();
                err = F(l - expectedL) / (cn * mn);
                err = err + F(sp.bivectorIsometryGeneratorFromCoefficientsMatrix(c) - expectedL) / (cn * mn);
                if ~sp.IsDegenerate
                    err = err + F(sp.bivectorCoefficientsFromIsometryGeneratorMatrix(l) - c) / cn / max(1.0, ts.MetricConditionNumber);
                end
                ml = m * l;
                err = err + F(ml + ml.') / (cn * mn * mn);
                err = err + double(~sp.isMetricSkewSymmetric(l));
                err = err + F(biv.get2formMatrix() - m * c * m) / (cn * mn * mn);
                s.add(err);
            end
            obj.printResults('Generator ↔ Coefficients (L = CM, inverse map, metric-skew, 2-form MCM)', s);
        end

        function runBaseSpaceConsistencyBenchmark(obj)
            %RUNBASESPACECONSISTENCYBENCHMARK Norm and exponential through the base map T.
            F = @nuga.validations.SylvesterBivectorAccuracyEvaluator.fro;
            s = nuga.validations.DataStatistics();
            sp = obj.Space;
            conditioning = max(1.0, obj.TestSpace.BaseMapConditionSquared);
            for t = 1:obj.Trials
                try
                    biv = obj.scaledRandomBivector(0.1);
                    base = sp.BaseMetricSpace.bivectorFromCoefficientsMatrix(sp.mapBivectorToBaseSpace(biv.CoefficientsMatrix));
                    normScale = (nuga.validations.SylvesterBivectorAccuracyEvaluator.coefficients(biv) * obj.MetricNorm) ^ 2;
                    err = abs(biv.normSquared() - base.normSquared()) / (normScale * conditioning);
                    if sp.IsPseudoEuclidean
                        r = biv.expAsMatrix();
                        fromBase = sp.mapOperatorFromBaseSpace(base.expAsMatrix());
                        err = err + F(r - fromBase) / (max(1.0, F(r)) * conditioning);
                    end
                    s.add(err);
                catch
                    s.add(10.0);
                end
            end
            obj.printResults('Base-Space Consistency (norm and exponential through T)', s);
        end

        function runTriangleInequalityBenchmark(obj)
            %RUNTRIANGLEINEQUALITYBENCHMARK max(0, dAC - dAB - dBC) / dAC (positive-definite metrics).
            if ~obj.Space.IsPositiveDefinite
                return;
            end
            s = nuga.validations.DataStatistics();
            g = obj.Random.Generator;
            for t = 1:obj.Trials
                a = obj.Space.randomBivector(g);
                b = obj.Space.randomBivector(g);
                c = obj.Space.randomBivector(g);
                dab = a.metricDistanceTo(b);
                dbc = b.metricDistanceTo(c);
                dac = a.metricDistanceTo(c);
                s.add(max(0.0, dac - dab - dbc) / max(dac, 5e-324));
            end
            obj.printResults('Triangle Inequality (max(0, dAC - dAB - dBC), relative)', s);
        end

        function runProjectVectorSimpleBladeBenchmark(obj)
            %RUNPROJECTVECTORSIMPLEBLADEBENCHMARK projectVector on u^v: in the span, M-orthogonal rejection.
            s = nuga.validations.DataStatistics();
            m = obj.ReferenceMetric;
            mn = obj.MetricNorm;
            n = obj.N;
            tested = 0;
            for t = 1:obj.Trials
                u = obj.Random.realVector(n);
                v = obj.Random.realVector(n);
                x = obj.Random.realVector(n);
                g11 = u.' * m * u;
                g12 = u.' * m * v;
                g22 = v.' * m * v;
                if abs(g11 * g22 - g12 * g12) <= 1e-3 * (u.' * u) * (v.' * v) * mn * mn
                    continue;
                end
                tested = tested + 1;
                try
                    p = obj.Space.bivectorFromOuterProduct(u, v).projectVector(x);
                    p = p(:);
                    span = [u, v];
                    err = norm(p - span * (nuga.kernels.Utils.pinv(span) * p)) / norm(x);
                    rejection = m * (x - p);
                    scale = mn * norm(x) * max(norm(u), norm(v));
                    err = err + (abs(rejection.' * u) + abs(rejection.' * v)) / scale;
                    s.add(err);
                catch
                    s.add(10.0);
                end
            end
            if tested > 0
                obj.printResults('ProjectVector on a simple blade (in span + M-orthogonal rejection)', s);
            end
        end
    end

    methods (Hidden)
        function b = scaledRandomBivector(obj, scale)
            %SCALEDRANDOMBIVECTOR A random bivector times scale / ||M||.
            b = obj.Space.randomBivector(obj.Random.Generator) * (scale / obj.MetricNorm);
        end
    end

    methods (Static)
        function results = runFullBenchmarks(dimensionsList, trials, seed, verbose)
            %RUNFULLBENCHMARKS Run every Sylvester test space of each dimension; return the results.
            if nargin < 2 || isempty(trials), trials = 1000; end
            if nargin < 3 || isempty(seed), seed = 42; end
            if nargin < 4 || isempty(verbose), verbose = true; end
            results = nuga.validations.SylvesterEvaluatorBase.runFamily( ...
                @(ts, tr, sd, vb) nuga.validations.SylvesterBivectorAccuracyEvaluator(ts, tr, sd, vb), ...
                dimensionsList, trials, seed, verbose);
        end
    end

    methods (Static, Hidden)
        function x = fro(a)
            %FRO Frobenius norm, Python _fro.
            x = norm(double(a), 'fro');
        end

        function x = coefficients(b)
            %COEFFICIENTS max(||C||_F, tiny) of a bivector.
            x = max(norm(b.CoefficientsMatrix, 'fro'), 5e-324);
        end
    end
end
