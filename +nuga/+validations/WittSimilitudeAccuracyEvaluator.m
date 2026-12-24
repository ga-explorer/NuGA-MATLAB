classdef WittSimilitudeAccuracyEvaluator < nuga.validations.WittEvaluatorBase
    %WITTSIMILITUDEACCURACYEVALUATOR Accuracy benchmarks of nuga.WittSimilitude on one named Witt space.
    %   Port of validations/witt_similitude.py (C# Validations/Similitudes/WittSimilitudeAccuracyEvaluator.cs):
    %   structural checks and the generic nuga.validations.QuadraticSimilitudeSuite on every Witt
    %   test space. The structural benchmarks are textually those of the canonical evaluator; only
    %   the random similitude differs (Space.randomSimilitude with an identity fallback).
    %
    %   e = nuga.validations.WittSimilitudeAccuracyEvaluator(space, spaceName, trials, seed, verbose)
    %   results = e.runFullBenchmark()
    %   results = nuga.validations.WittSimilitudeAccuracyEvaluator.runFullBenchmarks(dims, trials, seed, verbose)
    %
    %   Porting note: Python binds the four structural benchmarks of
    %   CanonicalSimilitudeAccuracyEvaluator to this class. Here each is a method that calls the
    %   canonical Static Hidden body nuga.validations.CanonicalSimilitudeAccuracyEvaluator.<name>On(obj),
    %   which draws its similitudes from obj.randomSimilitude (this class's), as in Python.

    properties (SetAccess = protected)
        Suite       % nuga.validations.QuadraticSimilitudeSuite
    end

    methods
        function obj = WittSimilitudeAccuracyEvaluator(space, spaceName, trials, seed, verbose)
            %WITTSIMILITUDEACCURACYEVALUATOR Evaluator for one Witt space and its name.
            if nargin < 3, trials = []; end
            if nargin < 4, seed = []; end
            if nargin < 5, verbose = []; end
            obj@nuga.validations.WittEvaluatorBase(space, spaceName, trials, seed, verbose);
            obj.Suite = nuga.validations.QuadraticSimilitudeSuite(space, obj.Reference, obj.Random, obj.Trials, ...
                @(name, stats) obj.printResults(name, stats));
        end

        function list = benchmarks(obj)
            %BENCHMARKS The benchmarks in the C# RunFullBenchmark order (cell of function handles).
            list = {@() obj.runBasicPropertiesBenchmark(), @() obj.runMapSubspaceZeroGradeBenchmark(), ...
                @() obj.runOperatorsComposeBenchmark(), @() obj.runTolerancesValidBenchmark(), @() obj.Suite.runAll()};
        end

        function sim = randomSimilitude(obj)
            %RANDOMSIMILITUDE Space.randomSimilitude with 0..N reflections and a scale in [1, 1.5); identity on failure.
            r = obj.Random.nextIn(0, obj.N + 1);
            scale = 1.0 + 0.5 * obj.Random.nextDouble();
            try
                sim = obj.Space.randomSimilitude(obj.Random.Generator, r, scale);
            catch
                sim = obj.Space.identitySimilitude(scale);   % C# catch-all
            end
        end

        function runBasicPropertiesBenchmark(obj)
            %RUNBASICPROPERTIESBENCHMARK Basic Structural Properties.
            nuga.validations.CanonicalSimilitudeAccuracyEvaluator.runBasicPropertiesBenchmarkOn(obj);
        end

        function runMapSubspaceZeroGradeBenchmark(obj)
            %RUNMAPSUBSPACEZEROGRADEBENCHMARK MapSubspace Grade 0.
            nuga.validations.CanonicalSimilitudeAccuracyEvaluator.runMapSubspaceZeroGradeBenchmarkOn(obj);
        end

        function runOperatorsComposeBenchmark(obj)
            %RUNOPERATORSCOMPOSEBENCHMARK Operators * and / vs methods.
            nuga.validations.CanonicalSimilitudeAccuracyEvaluator.runOperatorsComposeBenchmarkOn(obj);
        end

        function runTolerancesValidBenchmark(obj)
            %RUNTOLERANCESVALIDBENCHMARK Tolerances Validity.
            nuga.validations.CanonicalSimilitudeAccuracyEvaluator.runTolerancesValidBenchmarkOn(obj);
        end
    end

    methods (Static)
        function results = runFullBenchmarks(dimensionsList, trials, seed, verbose)
            %RUNFULLBENCHMARKS Every Witt test space of every listed dimension; returns the results (cell).
            %   runFullBenchmarks(dimensionsList, trials = 1000, seed = 42, verbose = true)
            if nargin < 2, trials = []; end
            if nargin < 3, seed = []; end
            if nargin < 4, verbose = []; end
            results = nuga.validations.WittEvaluatorBase.runFamily( ...
                @(sp, name, tr, sd, vb) nuga.validations.WittSimilitudeAccuracyEvaluator(sp, name, tr, sd, vb), ...
                dimensionsList, trials, seed, verbose);
        end
    end
end
