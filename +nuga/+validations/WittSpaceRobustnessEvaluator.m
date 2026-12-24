classdef WittSpaceRobustnessEvaluator < handle
    %WITTSPACEROBUSTNESSEVALUATOR Stability of a canonical pseudo-Euclidean space against the isomorphic Witt space.
    %   Port of validations/witt_space_robustness.py (C# Validations/WittSpaceRobustnessEvaluator.cs).
    %   Compares nuga.CanonicalQuadraticSpace.witt(p, q) with nuga.WittQuadraticSpace.witt(p, q)
    %   on eight self-consistency tests. Each test returns [metricError, wittError], the maximum
    %   residual over its iterations. Matrix residuals use the spectral norm (Math.NET L2Norm).
    %   The C# Debug.Assert calls of the rotor-logarithm test raise nuga:AssertionError.
    %
    %   e = nuga.validations.WittSpaceRobustnessEvaluator(p, q, seed = 42);
    %   report = e.runFullEvaluation();     % then e.Results, e.Errors
    %
    %   Results is a struct array (Title, MetricError, WittError) in TESTS order; Errors a
    %   containers.Map title -> '<ErrorName>: <message>' for the tests that raised (recorded
    %   as NaN; C# would throw).

    properties (Constant)
        TESTS = { ...
            '[1] Distance / Inner Product Consistency (Max Residual)', 'evaluateDistanceAndInnerProductConsistency'; ...
            '[2] Isometry Metric-Orthogonality Drift (Max Residual)', 'evaluateMetricOrthogonalityPrecision'; ...
            '[3] Lie Algebra Skew-Symmetry Drift (Max Residual)', 'evaluateGeneratorSkewSymmetry'; ...
            '[4] Norm Preservation Under Rotations (Max Drift)', 'evaluateNormPreservationUnderIsometry'; ...
            '[5] Rotor Exponential / Logarithm Round-Trip (Max Residual)', 'evaluateRotorLogarithmPrecision'; ...
            '[6] Similitude Vector Mapping Precision (Max Residual)', 'evaluateSimilitudeMappingPrecision'; ...
            '[7] Bivector Inner Product Consistency (Max Residual)', 'evaluateBivectorInnerProductPrecision'; ...
            '[8] Similarity Matrix Decomposition Accuracy (Max Residual)', 'evaluateSimilarityDecompositionAccuracy'}
    end

    properties (SetAccess = protected)
        DiagonalSpace       % nuga.CanonicalQuadraticSpace.witt(p, q)
        WittSpace           % nuga.WittQuadraticSpace.witt(p, q)
        Dimensions          % p + q
        Results = struct('Title', {}, 'MetricError', {}, 'WittError', {})
        Errors              % containers.Map title -> error text
    end

    properties (Hidden, SetAccess = protected)
        Random              % nuga.validations.CsRandom(seed) (Python _random)
    end

    properties (Dependent, Hidden)
        Gen                 % the RandStream of Random (Python _gen)
    end

    methods
        function obj = WittSpaceRobustnessEvaluator(p, q, seed)
            %WITTSPACEROBUSTNESSEVALUATOR Evaluator of signature (p, q): (p, q, seed = 42).
            if nargin < 3 || isempty(seed), seed = 42; end
            obj.DiagonalSpace = nuga.CanonicalQuadraticSpace.witt(p, q);
            obj.WittSpace = nuga.WittQuadraticSpace.witt(p, q);
            obj.Dimensions = p + q;
            obj.Random = nuga.validations.CsRandom(seed);
            obj.Errors = containers.Map('KeyType', 'char', 'ValueType', 'char');
        end

        function g = get.Gen(obj)
            g = obj.Random.Generator;
        end

        % -------------------------------------------------------------------------------- tests
        function [dMax, wMax] = evaluateDistanceAndInnerProductConsistency(obj, iterations)
            %EVALUATEDISTANCEANDINNERPRODUCTCONSISTENCY |d(u,v)^2 - (|u|^2 + |v|^2 - 2<u,v>)| in both spaces (1000 iterations).
            if nargin < 2 || isempty(iterations), iterations = 1000; end
            dMax = 0.0;
            wMax = 0.0;
            spaces = {obj.DiagonalSpace, obj.WittSpace};
            for it = 1:iterations
                u = obj.generateRandomVector();
                v = obj.generateRandomVector();
                for k = 1:2
                    space = spaces{k};
                    normSq = space.normSquared(u) + space.normSquared(v);
                    err = abs(space.distanceSquared(u, v) - (normSq - 2 * space.innerProduct(u, v)));
                    if k == 1
                        dMax = obj.pyMax(dMax, err);
                    else
                        wMax = obj.pyMax(wMax, err);
                    end
                end
            end
        end

        function [dMax, wMax] = evaluateMetricOrthogonalityPrecision(obj, iterations)
            %EVALUATEMETRICORTHOGONALITYPRECISION ||Q' M Q - M||_2 for random metric-orthonormal matrices (500 iterations).
            if nargin < 2 || isempty(iterations), iterations = 500; end
            dMax = 0.0;
            wMax = 0.0;
            for it = 1:iterations
                dq = obj.DiagonalSpace.randomOrthonormalMatrix(obj.Gen);
                wq = obj.WittSpace.randomOrthonormalMatrix(obj.Gen);
                dm = obj.DiagonalSpace.MetricMatrix;
                wm = obj.WittSpace.MetricMatrix;
                dMax = obj.pyMax(dMax, obj.l2m(dq' * dm * dq - dm));
                wMax = obj.pyMax(wMax, obj.l2m(wq' * wm * wq - wm));
            end
        end

        function [dMax, wMax] = evaluateGeneratorSkewSymmetry(obj, iterations)
            %EVALUATEGENERATORSKEWSYMMETRY ||M B + B' M||_2 for random isometry generators, coefficients in [-5, 5] (500 iterations).
            if nargin < 2 || isempty(iterations), iterations = 500; end
            dMax = 0.0;
            wMax = 0.0;
            for it = 1:iterations
                db = obj.DiagonalSpace.randomBivectorIsometryGeneratorMatrix(obj.Gen, -5, 5);
                wb = obj.WittSpace.randomBivectorIsometryGeneratorMatrix(obj.Gen, -5, 5);
                dm = obj.DiagonalSpace.MetricMatrix;
                wm = obj.WittSpace.MetricMatrix;
                dMax = obj.pyMax(dMax, obj.l2m(dm * db + db' * dm));
                wMax = obj.pyMax(wMax, obj.l2m(wm * wb + wb' * wm));
            end
        end

        function [dMax, wMax] = evaluateNormPreservationUnderIsometry(obj, iterations)
            %EVALUATENORMPRESERVATIONUNDERISOMETRY | <Qv, Qv> - <v, v> | (1000 iterations).
            if nargin < 2 || isempty(iterations), iterations = 1000; end
            dMax = 0.0;
            wMax = 0.0;
            ds = obj.DiagonalSpace;
            ws = obj.WittSpace;
            for it = 1:iterations
                v = obj.generateRandomVector();
                dq = ds.randomOrthonormalMatrix(obj.Gen);
                wq = ws.randomOrthonormalMatrix(obj.Gen);
                dMax = obj.pyMax(dMax, abs(ds.normSquared(v) - ds.normSquared(dq * v)));
                wMax = obj.pyMax(wMax, abs(ws.normSquared(v) - ws.normSquared(wq * v)));
            end
        end

        function [dMax, wMax] = evaluateRotorLogarithmPrecision(obj, iterations)
            %EVALUATEROTORLOGARITHMPRECISION ||C - log(exp(C))||_2 for bivectors with coefficients in [-0.5, 0.5] (100 iterations).
            if nargin < 2 || isempty(iterations), iterations = 100; end
            dMax = 0.0;
            wMax = 0.0;
            ds = obj.DiagonalSpace;
            ws = obj.WittSpace;
            for it = 1:iterations
                dc = ds.randomBivector(obj.Gen, -0.5, 0.5).CoefficientsMatrix;
                wc = ws.randomBivector(obj.Gen, -0.5, 0.5).CoefficientsMatrix;
                dr = ds.similitudeFromBivectorCoefficientsMatrix(dc).getIsometryMatrix();
                wr = ws.similitudeFromBivectorCoefficientsMatrix(wc).getIsometryMatrix();
                if ~ds.isMetricIsometry(dr)
                    error('nuga:AssertionError', 'The check failed.');
                end
                if ~ws.isMetricIsometry(wr)
                    error('nuga:AssertionError', 'The check failed.');
                end
                dLog = ds.bivectorFromRotorMatrix(dr).CoefficientsMatrix;
                wLog = ws.bivectorFromRotorMatrix(wr).CoefficientsMatrix;
                dMax = obj.pyMax(dMax, obj.l2m(dc - dLog));
                wMax = obj.pyMax(wMax, obj.l2m(wc - wLog));
            end
        end

        function [dMax, wMax] = evaluateSimilitudeMappingPrecision(obj, iterations)
            %EVALUATESIMILITUDEMAPPINGPRECISION ||Q v - similitudeFromIsometryMatrix(Q).mapVector(v)|| (1000 iterations).
            if nargin < 2 || isempty(iterations), iterations = 1000; end
            dMax = 0.0;
            wMax = 0.0;
            for it = 1:iterations
                v = obj.generateRandomVector();
                dq = obj.DiagonalSpace.randomOrthonormalMatrix(obj.Gen);
                wq = obj.WittSpace.randomOrthonormalMatrix(obj.Gen);
                dSim = obj.DiagonalSpace.similitudeFromIsometryMatrix(dq, 1.0);
                wSim = obj.WittSpace.similitudeFromIsometryMatrix(wq, 1.0);
                dMax = obj.pyMax(dMax, norm(dq * v - dSim.mapVector(v)));
                wMax = obj.pyMax(wMax, norm(wq * v - wSim.mapVector(v)));
            end
        end

        function [dMax, wMax] = evaluateBivectorInnerProductPrecision(obj, iterations)
            %EVALUATEBIVECTORINNERPRODUCTPRECISION |B1 . B2 - (-Tr(L1 L2)/2)| for coefficients in [-2, 2] (500 iterations).
            if nargin < 2 || isempty(iterations), iterations = 500; end
            dMax = 0.0;
            wMax = 0.0;
            for it = 1:iterations
                d1 = obj.DiagonalSpace.randomBivector(obj.Gen, -2.0, 2.0);
                d2 = obj.DiagonalSpace.randomBivector(obj.Gen, -2.0, 2.0);
                w1 = obj.WittSpace.randomBivector(obj.Gen, -2.0, 2.0);
                w2 = obj.WittSpace.randomBivector(obj.Gen, -2.0, 2.0);
                dManual = -0.5 * trace(d1.getIsometryGeneratorMatrix() * d2.getIsometryGeneratorMatrix());
                wManual = -0.5 * trace(w1.getIsometryGeneratorMatrix() * w2.getIsometryGeneratorMatrix());
                dMax = obj.pyMax(dMax, abs(d1.innerProduct(d2) - dManual));
                wMax = obj.pyMax(wMax, abs(w1.innerProduct(w2) - wManual));
            end
        end

        function [dMax, wMax] = evaluateSimilarityDecompositionAccuracy(obj, iterations)
            %EVALUATESIMILARITYDECOMPOSITIONACCURACY ||A - similitudeFromSimilarityMatrix(A).S||_2 with A = 2.5 Q (500 iterations).
            if nargin < 2 || isempty(iterations), iterations = 500; end
            dMax = 0.0;
            wMax = 0.0;
            for it = 1:iterations
                dq = obj.DiagonalSpace.randomOrthonormalMatrix(obj.Gen);
                wq = obj.WittSpace.randomOrthonormalMatrix(obj.Gen);
                scale = 2.5;
                da = dq * scale;
                wa = wq * scale;
                dRec = obj.DiagonalSpace.similitudeFromSimilarityMatrix(da).getSimilarityMatrix();
                wRec = obj.WittSpace.similitudeFromSimilarityMatrix(wa).getSimilarityMatrix();
                dMax = obj.pyMax(dMax, obj.l2m(da - dRec));
                wMax = obj.pyMax(wMax, obj.l2m(wa - wRec));
            end
        end

        % ------------------------------------------------------------------------------ driver
        function report = runFullEvaluation(obj)
            %RUNFULLEVALUATION Run the eight tests and return the C#-formatted report (char, ends with a newline).
            %   Results and Errors are reset and filled; a test that raises is recorded as NaN with
            %   its error in Errors.
            obj.Results = struct('Title', {}, 'MetricError', {}, 'WittError', {});
            obj.Errors = containers.Map('KeyType', 'char', 'ValueType', 'char');
            lines = {'--- Quadratic Space Robustness Evaluation ---', ...
                sprintf('Dimensions: %d (p: %d, q: %d)', obj.Dimensions, obj.WittSpace.PositiveDimensions, ...
                obj.WittSpace.NegativeDimensions), ...
                '---------------------------------------------'};
            tests = nuga.validations.WittSpaceRobustnessEvaluator.TESTS;
            f = @nuga.validations.CrossRepCommon.formatE;
            for i = 1:size(tests, 1)
                title = tests{i, 1};
                try
                    [d, w] = obj.(tests{i, 2})();
                catch ME
                    obj.Errors(title) = sprintf('%s: %s', ...
                        nuga.validations.CrossRepCommon.exceptionTypeName(ME), ME.message);
                    d = NaN;
                    w = NaN;
                end
                obj.Results(end + 1) = struct('Title', title, 'MetricError', d, 'WittError', w);
                lines{end + 1} = title; %#ok<AGROW>
                lines{end + 1} = sprintf('    MetricSpace: %s', f(d, 0, 4)); %#ok<AGROW>
                lines{end + 1} = sprintf('    WittSpace:   %s', f(w, 0, 4)); %#ok<AGROW>
                if isKey(obj.Errors, title)
                    lines{end + 1} = sprintf('    (raised %s)', obj.Errors(title)); %#ok<AGROW>
                end
                if i < size(tests, 1)
                    lines{end + 1} = ''; %#ok<AGROW>
                end
            end
            lines{end + 1} = '---------------------------------------------';
            report = [strjoin(lines, newline) newline];
        end
    end

    methods (Static)
        function testEvaluation()
            %TESTEVALUATION Print the report of the (5, 2) evaluator.
            fprintf('%s\n', nuga.validations.WittSpaceRobustnessEvaluator(5, 2).runFullEvaluation());
        end
    end

    methods (Hidden)
        function v = generateRandomVector(obj)
            %GENERATERANDOMVECTOR Entries in [-10, 10) to stress floating-point boundaries.
            v = zeros(obj.Dimensions, 1);
            for i = 1:obj.Dimensions
                v(i) = obj.Random.nextDouble() * 20.0 - 10.0;
            end
        end
    end

    methods (Static, Hidden)
        function x = l2m(m)
            %L2M Spectral norm (Math.NET Matrix.L2Norm).
            x = norm(double(m), 2);
        end

        function m = pyMax(a, b)
            %PYMAX Python max(a, b): b only when b > a (a NaN in b is ignored, a NaN in a is kept).
            if b > a
                m = b;
            else
                m = a;
            end
        end
    end
end
