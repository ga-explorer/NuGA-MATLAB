classdef SylvesterTestSpace < handle
    %SYLVESTERTESTSPACE A named Sylvester test space with its exact eigen-data (port of sylvester_spaces.py SylvesterTestSpace).
    %   Port of Validations/SylvesterAccuracyTestSpaces.cs: the space, the frame Q and the
    %   eigenvalues lambda with M = Q*diag(lambda)*Q'. The reference metric (and its
    %   pseudo-inverse) is built from them, independently of the library.
    %
    %   ts = nuga.validations.SylvesterTestSpace(name, space, frame, eigenvalues, fromMatrix, exactMetric = [])
    %
    %   Index lists are 1-based rows; Eigenvalues is a column; lightLikeVector returns [] for
    %   Python None.

    properties (SetAccess = protected)
        Name
        Space                           % nuga.SylvesterQuadraticSpace
        Frame                           % Q (n x n)
        Eigenvalues                     % lambda (n x 1)
        FromMatrix                      % true when the space was built from its metric matrix
        ReferenceMetric                 % exactMetric, or Q*diag(lambda)*Q' (symmetrised)
        ReferenceMetricInverse          % Q*diag(1/lambda, 0 for lambda = 0)*Q' (symmetrised)
        PositiveIndices
        NegativeIndices
        NullIndices
        PositiveCount
        NegativeCount
        NullCount
        MetricNorm                      % max |lambda| (0 when n = 0)
        MinNonZeroEigenvalueMagnitude   % min |lambda| over lambda ~= 0 (0 when none)
        BaseMapConditionSquared         % max / min of |lambda| (1 for lambda = 0)
    end

    properties (Dependent)
        Dimensions
        MetricConditionNumber           % MetricNorm / MinNonZeroEigenvalueMagnitude (1 when that is 0)
    end

    methods
        function obj = SylvesterTestSpace(name, space, frame, eigenvalues, fromMatrix, exactMetric)
            %SYLVESTERTESTSPACE SylvesterTestSpace(name, space, frame, eigenvalues, fromMatrix, exactMetric = []).
            obj.Name = char(name);
            obj.Space = space;
            obj.Frame = double(frame);
            obj.Eigenvalues = reshape(double(eigenvalues), [], 1);
            obj.FromMatrix = logical(fromMatrix);
            ev = obj.Eigenvalues;
            congruence = @nuga.validations.SylvesterEvaluatorBase.symmetricCongruence;
            if nargin >= 6 && ~isempty(exactMetric)
                obj.ReferenceMetric = double(exactMetric);
            else
                obj.ReferenceMetric = congruence(obj.Frame, ev);
            end
            inverse = zeros(size(ev));
            inverse(ev ~= 0.0) = 1.0 ./ ev(ev ~= 0.0);
            obj.ReferenceMetricInverse = congruence(obj.Frame, inverse);
            obj.PositiveIndices = reshape(find(ev > 0.0), 1, []);
            obj.NegativeIndices = reshape(find(ev < 0.0), 1, []);
            obj.NullIndices = reshape(find(ev == 0.0), 1, []);
            obj.PositiveCount = numel(obj.PositiveIndices);
            obj.NegativeCount = numel(obj.NegativeIndices);
            obj.NullCount = numel(obj.NullIndices);
            pyMax = @nuga.validations.GrassmannChecks.pyMax;
            if isempty(ev)
                obj.MetricNorm = 0.0;
            else
                obj.MetricNorm = pyMax(abs(ev));
            end
            nonZero = abs(ev(ev ~= 0.0));
            if isempty(nonZero)
                obj.MinNonZeroEigenvalueMagnitude = 0.0;
            else
                obj.MinNonZeroEigenvalueMagnitude = -pyMax(-nonZero);
            end
            scalings = abs(ev);
            scalings(ev == 0.0) = 1.0;
            if isempty(scalings)
                obj.BaseMapConditionSquared = 1.0;
            else
                obj.BaseMapConditionSquared = pyMax(scalings) / -pyMax(-scalings);
            end
        end

        function n = get.Dimensions(obj)
            n = numel(obj.Eigenvalues);
        end

        function c = get.MetricConditionNumber(obj)
            m = obj.MinNonZeroEigenvalueMagnitude;
            if m > 0.0
                c = obj.MetricNorm / m;
            else
                c = 1.0;
            end
        end

        function v = eigenVector(obj, index)
            %EIGENVECTOR Frame column index (1-based).
            v = obj.Frame(:, index);
        end

        function f = pseudoOrthonormalFrame(obj)
            %PSEUDOORTHONORMALFRAME Q*diag(1/sqrt|lambda|) (column unchanged for lambda = 0).
            scale = 1.0 ./ sqrt(abs(obj.Eigenvalues));
            scale(obj.Eigenvalues == 0.0) = 1.0;
            f = obj.Frame .* scale.';
        end

        function f = metricSquareRootFactor(obj)
            %METRICSQUAREROOTFACTOR diag(sqrt|lambda|)*Q'.
            f = sqrt(abs(obj.Eigenvalues)) .* obj.Frame.';
        end

        function v = lightLikeVector(obj, negativeWeight)
            %LIGHTLIKEVECTOR q_p/sqrt(lambda_p) + negativeWeight*q_q/sqrt(-lambda_q) (first positive / negative axes); [] when none.
            if nargin < 2 || isempty(negativeWeight)
                negativeWeight = 1.0;
            end
            if obj.PositiveCount == 0 || obj.NegativeCount == 0
                v = [];
                return;
            end
            p = obj.PositiveIndices(1);
            q = obj.NegativeIndices(1);
            ev = obj.Eigenvalues;
            v = obj.eigenVector(p) / sqrt(ev(p)) + obj.eigenVector(q) * (negativeWeight / sqrt(-ev(q)));
        end

        function s = toString(obj)
            %TOSTRING 'name (n=.., signature=(p,q,r))' (Python __str__).
            s = sprintf('%s (n=%d, signature=(%d,%d,%d))', obj.Name, obj.Dimensions, ...
                obj.PositiveCount, obj.NegativeCount, obj.NullCount);
        end

        function disp(obj)
            %DISP Print toString.
            if isscalar(obj)
                fprintf('  %s\n', obj.toString());
            else
                builtin('disp', obj);
            end
        end
    end
end
