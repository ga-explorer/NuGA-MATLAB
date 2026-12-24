classdef SylvesterSimilitudeAccuracyEvaluator < nuga.validations.SylvesterEvaluatorBase
    %SYLVESTERSIMILITUDEACCURACYEVALUATOR Accuracy benchmarks of the similitudes of a Sylvester test space.
    %   Port of validations/sylvester_similitude.py (C# Validations/Similitudes/
    %   SylvesterSimilitudeAccuracyEvaluator.cs): structural checks, base-space consistency
    %   S = T^-1 S_b T and the generic nuga.validations.QuadraticSimilitudeSuite on every
    %   Sylvester test space.
    %
    %   e = nuga.validations.SylvesterSimilitudeAccuracyEvaluator(testSpace, trials, seed, verbose)
    %   results = e.runFullBenchmark()
    %   results = nuga.validations.SylvesterSimilitudeAccuracyEvaluator.runFullBenchmarks(dims, trials, seed, verbose)
    %
    %   Porting note: Python len(list(sim)) and sim[i] are the columns of
    %   ReflectionVectorsMatrix (the normals as given).

    properties (SetAccess = protected)
        Suite       % nuga.validations.QuadraticSimilitudeSuite
    end

    methods
        function obj = SylvesterSimilitudeAccuracyEvaluator(testSpace, trials, seed, verbose)
            %SYLVESTERSIMILITUDEACCURACYEVALUATOR Evaluator for one nuga.validations.SylvesterTestSpace.
            if nargin < 2 || isempty(trials), trials = 1000; end
            if nargin < 3 || isempty(seed), seed = 42; end
            if nargin < 4 || isempty(verbose), verbose = false; end
            obj@nuga.validations.SylvesterEvaluatorBase(testSpace, trials, seed, verbose);
            obj.Suite = nuga.validations.QuadraticSimilitudeSuite(obj.Space, obj.Reference, obj.Random, obj.Trials, ...
                @(name, stats) obj.printResults(name, stats));
        end

        function list = benchmarks(obj)
            %BENCHMARKS The benchmarks in the C# RunFullBenchmark order (cell of function handles).
            list = {@() obj.runBasicPropertiesBenchmark(), @() obj.runBaseSpaceConsistencyBenchmark(), ...
                @() obj.runMapSubspaceZeroGradeBenchmark(), @() obj.runOperatorsComposeBenchmark(), ...
                @() obj.runTolerancesValidBenchmark(), @() obj.Suite.runAll()};
        end

        % ------------------------------------------------------------------------------ helpers
        function w = randomWellConditionedNormal(obj)
            %RANDOMWELLCONDITIONEDNORMAL A normal with |w'Mw| >= 0.25 ||w|| ||Mw|| (eigen-axis fallback).
            ts = obj.TestSpace;
            rnd = obj.Random;
            n = obj.N;
            for t = 1:200
                w = rnd.realVector(n);
                if obj.acceptable(w)
                    return;
                end
            end
            nonRadical = [ts.PositiveIndices(:).', ts.NegativeIndices(:).'];
            if isempty(nonRadical)
                error('nuga:RuntimeError', 'The metric has no non-null direction.');
            end
            for t = 1:200
                q = ts.eigenVector(nonRadical(rnd.next(numel(nonRadical)) + 1));
                noise = rnd.realVector(n);
                w = q + noise * (0.3 / norm(noise));
                if obj.acceptable(w)
                    return;
                end
            end
            w = ts.eigenVector(nonRadical(rnd.next(numel(nonRadical)) + 1));
        end

        function sim = randomSimilitude(obj)
            %RANDOMSIMILITUDE 0..n well-conditioned reflections and a scale in [1, 1.5).
            count = obj.Random.nextIn(0, obj.N + 1);
            scale = 1.0 + 0.5 * obj.Random.nextDouble();
            if count == 0
                sim = obj.Space.identitySimilitude(scale);
                return;
            end
            normals = zeros(obj.N, count);
            for c = 1:count
                normals(:, c) = obj.randomWellConditionedNormal();
            end
            sim = obj.Space.similitude(normals, scale);
        end

        % --------------------------------------------------------------------------- benchmarks
        function runBasicPropertiesBenchmark(obj)
            %RUNBASICPROPERTIESBENCHMARK Count, parity, normals and their matrix.
            n = obj.N;
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                sim = obj.randomSimilitude();
                count = sim.Count;
                err = double(sim.SpaceDimensions ~= n) + double(sim.IsProperRotation ~= (mod(count, 2) == 0));
                normals = sim.ReflectionVectorsMatrix;
                err = err + double(size(normals, 2) ~= count);
                for i = 1:count
                    item = normals(:, i);
                    err = err + double(size(item, 1) ~= n);
                    err = err + norm(item - sim.getReflectionVector(i));
                end
                m = sim.getReflectionVectorsMatrix();
                err = err + double(size(m, 1) ~= n) + double(size(m, 2) ~= count);
                s.add(err);
            end
            obj.printResults('Basic Structural Properties', s);
        end

        function runBaseSpaceConsistencyBenchmark(obj)
            %RUNBASESPACECONSISTENCYBENCHMARK S = T^-1 S_b T (relative to the reflection chain norm).
            s = nuga.validations.DataStatistics();
            sp = obj.Space;
            conditioning = max(1.0, obj.TestSpace.BaseMapConditionSquared);
            for t = 1:obj.Trials
                try
                    sim = obj.randomSimilitude();
                    m = sim.getSimilarityMatrix();
                    baseNormals = sp.mapColumnVectorsToBaseSpace(sim.getReflectionVectorsMatrix());
                    baseSim = sp.BaseMetricSpace.similitude(baseNormals, sim.ScalingFactor);
                    fromBase = sp.mapOperatorFromBaseSpace(baseSim.getSimilarityMatrix());
                    s.add(norm(m - fromBase, 'fro') / (obj.reflectionChainNorm(sim) * sqrt(obj.N) * conditioning));
                catch
                    s.add(10.0);
                end
            end
            obj.printResults('Base-Space Consistency (S = T⁻¹·S_b·T)', s);
        end

        function runMapSubspaceZeroGradeBenchmark(obj)
            %RUNMAPSUBSPACEZEROGRADEBENCHMARK mapSubspace keeps a scalar.
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                sim = obj.randomSimilitude();
                scalar = obj.Space.scalar(2.5);
                mapped = sim.mapSubspace(scalar);
                s.add(double(mapped.SubspaceDimensions ~= 0) + abs(mapped.Weight - scalar.Weight));
            end
            obj.printResults('MapSubspace Grade 0', s);
        end

        function runOperatorsComposeBenchmark(obj)
            %RUNOPERATORSCOMPOSEBENCHMARK * and / match compose and getInverse.
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                a = obj.randomSimilitude();
                b = obj.randomSimilitude();
                c1 = a * b;
                c2 = a.compose(b);
                err = double(c1.Count ~= c2.Count) + abs(c1.ScalingFactor - c2.ScalingFactor);
                err = err + norm(c1.getSimilarityMatrix() - c2.getSimilarityMatrix(), 'fro');
                q = a / b;
                p = a * b.getInverse();
                err = err + norm(q.getSimilarityMatrix() - p.getSimilarityMatrix(), 'fro');
                s.add(err);
            end
            obj.printResults('Operators * and / vs methods', s);
        end

        function runTolerancesValidBenchmark(obj)
            %RUNTOLERANCESVALIDBENCHMARK The similitude tolerances exist and are valid.
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                sim = obj.randomSimilitude();
                tol = sim.Tolerances;
                s.add(double(isempty(tol)) + double(~isempty(tol) && ~tol.isValid()));
            end
            obj.printResults('Tolerances Validity', s);
        end
    end

    methods (Hidden)
        function tf = acceptable(obj, w)
            %ACCEPTABLE Mw ~= 0 and |w'Mw| >= 0.25 ||w|| ||Mw||.
            mw = obj.ReferenceMetric * w;
            mwNorm = norm(mw);
            tf = mwNorm > 0.0 && abs(w.' * mw) >= 0.25 * norm(w) * mwNorm;
        end

        function x = reflectionNorm(obj, w)
            %REFLECTIONNORM Spectral norm of I - 2 w (Mw)' / (w'Mw).
            mw = obj.ReferenceMetric * w;
            h = eye(obj.N) - (2.0 / (w.' * mw)) * (w * mw.');
            x = norm(h, 2);
        end

        function x = reflectionChainNorm(obj, sim)
            %REFLECTIONCHAINNORM max(|s| prod ||H(n_i)||_2, tiny).
            chain = 1.0;
            for i = 1:sim.Count
                chain = chain * obj.reflectionNorm(sim.getReflectionVector(i));
            end
            x = max(abs(sim.ScalingFactor) * chain, 5e-324);
        end
    end

    methods (Static)
        function results = runFullBenchmarks(dimensionsList, trials, seed, verbose)
            %RUNFULLBENCHMARKS Run every Sylvester test space of each dimension; return the results.
            if nargin < 2 || isempty(trials), trials = 1000; end
            if nargin < 3 || isempty(seed), seed = 42; end
            if nargin < 4 || isempty(verbose), verbose = true; end
            results = nuga.validations.SylvesterEvaluatorBase.runFamily( ...
                @(ts, tr, sd, vb) nuga.validations.SylvesterSimilitudeAccuracyEvaluator(ts, tr, sd, vb), ...
                dimensionsList, trials, seed, verbose);
        end
    end
end
