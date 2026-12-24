classdef EuclideanSimilitudeAccuracyEvaluator < nuga.validations.EvaluatorBase
    %EUCLIDEANSIMILITUDEACCURACYEVALUATOR Similitude benchmarks of the Euclidean quadratic space.
    %   Port of validations/euclidean_similitude.py (C# EuclideanSimilitudeAccuracyEvaluator):
    %   structural checks, the generic nuga.validations.QuadraticSimilitudeSuite, then the
    %   Euclidean-only GetPrimaryRotationAngle benchmark on constructed rotors.
    %
    %   ev = nuga.validations.EuclideanSimilitudeAccuracyEvaluator(dimensions, trials = 1000, seed = 42, verbose = false)
    %   results = nuga.validations.EuclideanSimilitudeAccuracyEvaluator.runFullBenchmarks(dims, trials, seed, verbose)
    %
    %   Python list(sim) / sim[i] are the columns of ReflectionVectorsMatrix.

    properties (SetAccess = protected)
        Space       % nuga.EuclideanQuadraticSpace of dimension Dimensions
        Reference   % nuga.validations.ReferenceMetricContext of the identity metric
        Suite       % nuga.validations.QuadraticSimilitudeSuite on Space and Reference
    end

    methods
        function obj = EuclideanSimilitudeAccuracyEvaluator(dimensions, trials, seed, verbose)
            %EUCLIDEANSIMILITUDEACCURACYEVALUATOR EuclideanSimilitudeAccuracyEvaluator(dimensions, trials = 1000, seed = 42, verbose = false)
            if nargin < 2, trials = []; end
            if nargin < 3, seed = []; end
            if nargin < 4, verbose = []; end
            obj@nuga.validations.EvaluatorBase(dimensions, trials, seed, verbose);
            obj.Space = nuga.EuclideanQuadraticSpace.euclidean(obj.Dimensions);
            obj.Reference = nuga.validations.ReferenceMetricContext.fromDiagonalSigns(ones(obj.Dimensions, 1));
            obj.Suite = nuga.validations.QuadraticSimilitudeSuite(obj.Space, obj.Reference, obj.Random, ...
                obj.Trials, @(varargin) obj.printResults(varargin{:}));
        end

        function list = benchmarks(obj)
            %BENCHMARKS Structural checks, the generic suite, then GetPrimaryRotationAngle.
            list = {@() obj.runBasicPropertiesBenchmark(), @() obj.runOperatorsComposeBenchmark(), ...
                @() obj.runTolerancesValidBenchmark(), @() obj.Suite.runAll(), ...
                @() obj.runPrimaryRotationAngleBenchmark()};
        end

        function sim = randomSimilitude(obj)
            %RANDOMSIMILITUDE Space.randomSimilitudeWithLog with an even reflection count r <= Dimensions.
            n = obj.Dimensions;
            r = min(n, 2 + 2 * obj.Random.nextIn(0, max(1, floor((n - 2) / 2))));
            scale = 1.0 + 0.5 * obj.Random.nextDouble();
            sim = obj.Space.randomSimilitudeWithLog(obj.Random.Generator, r, scale);
        end

        function runPrimaryRotationAngleBenchmark(obj)
            %RUNPRIMARYROTATIONANGLEBENCHMARK GetPrimaryRotationAngle on constructed rotors (relative, floor 1e-8).
            chk = nuga.validations.QuadraticChecks();
            n = obj.Dimensions;
            rnd = obj.Random;
            if n <= 3
                angles = [1e-12, 1e-8, 1e-4, 0.5, 2.0, 3.0, pi - 1e-6];
            else
                angles = [1e-12, 1e-8, 1e-4, 0.5, 2.0, 3.0];
            end
            trials = max(1, min(obj.Trials, 200));
            s = nuga.validations.DataStatistics();
            for t = 1:trials
                frame = chk.randomOrthonormalColumns(rnd, n, min(n, 4));
                for theta = angles
                    try
                        normals = zeros(n, 0);
                        normals = addRotation(normals, frame(:, 1), frame(:, 2), theta);
                        if n >= 4
                            normals = addRotation(normals, frame(:, 3), frame(:, 4), theta / 3.0);
                        end
                        rotor = obj.Space.similitude(normals);
                        err = abs(rotor.getPrimaryRotationAngle() - theta) / max(theta, 1e-8);
                        odd = obj.Space.similitude(frame(:, 1));
                        err = err + double(~isnan(odd.getPrimaryRotationAngle()));
                        if isfinite(err)
                            s.add(err);
                        else
                            s.add(10.0);
                        end
                    catch ME
                        nuga.validations.GrassmannChecks.rethrowIfMemory(ME);
                        s.add(10.0);
                    end
                end
            end
            obj.printResults('GetPrimaryRotationAngle on constructed rotors, θ ∈ [1e-12, π) (relative, floor 1e-8)', s);
        end

        function runBasicPropertiesBenchmark(obj)
            %RUNBASICPROPERTIESBENCHMARK Basic Structural Properties.
            n = obj.Dimensions;
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                sim = obj.randomSimilitude();
                count = sim.Count;
                err = 0.0;
                err = err + double(sim.SpaceDimensions ~= n);
                err = err + double(sim.Count ~= count);
                err = err + double(sim.IsProperRotation ~= (mod(count, 2) == 0));
                vectors = sim.ReflectionVectorsMatrix;              % Python list(sim)
                err = err + double(size(vectors, 2) ~= count);
                for i = 1:count
                    v = vectors(:, i);                              % Python sim[i]
                    err = err + double(size(v, 1) ~= n);
                    err = err + norm(v - sim.getReflectionVector(i));
                end
                matrix = sim.getReflectionVectorsMatrix();
                err = err + double(size(matrix, 1) ~= n);
                err = err + double(size(matrix, 2) ~= count);
                s.add(err);
            end
            obj.printResults('Basic Structural Properties', s);
        end

        function runOperatorsComposeBenchmark(obj)
            %RUNOPERATORSCOMPOSEBENCHMARK Compose/Divide Operators vs Methods.
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                a = obj.randomSimilitude();
                b = obj.randomSimilitude();
                c1 = a * b;
                c2 = a.compose(b);
                err = double(c1.Count ~= c2.Count);
                err = err + abs(c1.ScalingFactor - c2.ScalingFactor);
                err = err + norm(c1.getSimilarityMatrix() - c2.getSimilarityMatrix(), 'fro');
                div = a / b;
                expected = a * b.getInverse();
                err = err + norm(div.getSimilarityMatrix() - expected.getSimilarityMatrix(), 'fro');
                s.add(err);
            end
            obj.printResults('Compose/Divide Operators vs Methods', s);
        end

        function runTolerancesValidBenchmark(obj)
            %RUNTOLERANCESVALIDBENCHMARK Tolerances Validity (mismatch rate).
            s = nuga.validations.DataStatistics();
            for t = 1:obj.Trials
                sim = obj.randomSimilitude();
                tol = sim.Tolerances;
                err = double(isempty(tol));
                if ~isempty(tol) && ~tol.isValid()
                    err = err + 1.0;
                end
                s.add(err);
            end
            obj.printResults('Tolerances Validity (mismatch rate)', s);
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
                ev = nuga.validations.EuclideanSimilitudeAccuracyEvaluator(n, trials, seed, verbose);
                results = [results, ev.runFullBenchmark()]; %#ok<AGROW>
            end
        end
    end
end

% ============================================================================== local functions
function normals = addRotation(normals, u, w, angle)
%ADDROTATION Python add_rotation: append u and cos(angle/2) u + sin(angle/2) w.
normals(:, end + 1) = u;
normals(:, end + 1) = cos(0.5 * angle) * u + sin(0.5 * angle) * w;
end
