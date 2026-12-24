classdef ReferenceMetricContext < handle
    %REFERENCEMETRICCONTEXT The intended metric of a test space, independent of the library.
    %   Port of validations/reference_metric.py (C# GrassmannReferenceMetricContext /
    %   ReferenceMetricContext): the metric M, a frame F with F'MF = J = diag(signs) (signs in
    %   {-1, 0, +1}) and F^-1. Canonical: F = I. Witt: the Hadamard frame. Sylvester:
    %   F = Q*diag(1/sqrt|lambda|).
    %
    %   r = nuga.validations.ReferenceMetricContext(metric, frame, frameInverse, signs)
    %   r = nuga.validations.ReferenceMetricContext.fromDiagonalSigns(eta)
    %   r = nuga.validations.ReferenceMetricContext.fromWitt(p, q)
    %   r = nuga.validations.ReferenceMetricContext.fromEigenFrame(metric, Q, eigenvalues)
    %
    %   Axis lists (PositiveAxes, NegativeAxes, RadicalAxes) are 1-based row vectors; Signs is
    %   a column. The constructor checks the reference data itself (nuga:RuntimeError when
    %   F'MF differs from J or F*F^-1 from I).

    properties (SetAccess = protected)
        Dimensions              % n
        Metric                  % M (n x n)
        Frame                   % F with F'MF = J
        FrameInverse            % F^-1
        Signs                   % diag(J) (n x 1), entries in {-1, 0, +1}
        PositiveAxes            % 1-based axes with sign +1 (row)
        NegativeAxes            % 1-based axes with sign -1 (row)
        RadicalAxes             % 1-based axes with sign 0 (row)
        MetricNorm              % ||M||_2 (0 for n = 0)
        MetricPseudoInverse     % F*J*F'
        RadicalProjector        % orthogonal projector onto the span of the radical frame columns
    end

    properties (Dependent)
        MetricScale             % MetricNorm, or 1 when it is 0
        PositiveCount
        NegativeCount
        RadicalCount
        Rank                    % PositiveCount + NegativeCount
        IsNonDegenerate         % no radical axis
    end

    methods
        function obj = ReferenceMetricContext(metric, frame, frameInverse, signs)
            %REFERENCEMETRICCONTEXT Reference data (M, F, F^-1, signs); checks F'MF = J and F*F^-1 = I.
            metric = double(metric);
            frame = double(frame);
            frameInverse = double(frameInverse);
            signs = double(signs);
            n = size(metric, 1);
            if ~ismatrix(metric) || ~isequal(size(metric), [n, n]) || ~isequal(size(frame), [n, n]) ...
                    || ~isequal(size(frameInverse), [n, n]) || ~isvector(signs) && ~isempty(signs) ...
                    || numel(signs) ~= n
                error('nuga:ValueError', 'Inconsistent reference metric dimensions.');
            end
            signs = reshape(signs, [], 1);
            if any((signs ~= 0.0) & (signs ~= 1.0) & (signs ~= -1.0))
                error('nuga:ValueError', 'Reference signs must be in {-1, 0, +1}.');
            end

            obj.Dimensions = n;
            obj.Metric = metric;
            obj.Frame = frame;
            obj.FrameInverse = frameInverse;
            obj.Signs = signs;
            obj.PositiveAxes = reshape(find(signs > 0.0), 1, []);
            obj.NegativeAxes = reshape(find(signs < 0.0), 1, []);
            obj.RadicalAxes = reshape(find(signs == 0.0), 1, []);
            if n == 0
                obj.MetricNorm = 0.0;
            else
                obj.MetricNorm = norm(metric, 2);
            end

            j = diag(signs);
            obj.MetricPseudoInverse = frame * j * frame.';
            if isempty(obj.RadicalAxes)
                obj.RadicalProjector = zeros(n, n);
            else
                fz = frame(:, obj.RadicalAxes);
                obj.RadicalProjector = fz * nuga.validations.ReferenceMetricContext.inverse(fz.' * fz) * fz.';
            end

            % Self-check of the reference data
            frameScale = max(1.0, norm(frame, 'fro') ^ 2 * obj.MetricScale);
            congruence = norm(frame.' * metric * frame - j, 'fro');
            if ~(congruence <= 1e-9 * frameScale)
                error('nuga:RuntimeError', 'Reference frame is inconsistent: ‖FᵀMF − J‖_F = %s.', ...
                    nuga.validations.ReferenceMetricContext.formatE3(congruence));
            end
            inverseError = norm(frame * frameInverse - eye(n), 'fro');
            if ~(inverseError <= 1e-9 * max(1.0, norm(frame, 'fro') * norm(frameInverse, 'fro')))
                error('nuga:RuntimeError', 'Reference frame inverse is inconsistent: ‖F·F⁻¹ − I‖_F = %s.', ...
                    nuga.validations.ReferenceMetricContext.formatE3(inverseError));
            end
        end

        % ------------------------------------------------------------------------- properties
        function s = get.MetricScale(obj)
            if obj.MetricNorm > 0.0
                s = obj.MetricNorm;
            else
                s = 1.0;
            end
        end

        function c = get.PositiveCount(obj)
            c = numel(obj.PositiveAxes);
        end

        function c = get.NegativeCount(obj)
            c = numel(obj.NegativeAxes);
        end

        function c = get.RadicalCount(obj)
            c = numel(obj.RadicalAxes);
        end

        function r = get.Rank(obj)
            r = obj.PositiveCount + obj.NegativeCount;
        end

        function tf = get.IsNonDegenerate(obj)
            tf = isempty(obj.RadicalAxes);
        end

        % ---------------------------------------------------------------------------- methods
        function m = fromCanonicalOperator(obj, canonicalOperator)
            %FROMCANONICALOPERATOR F*D*F^-1: an operator given in canonical (J) coordinates, in the user's coordinates.
            m = obj.Frame * double(canonicalOperator) * obj.FrameInverse;
        end

        function v = axis(obj, i)
            %AXIS Frame column i (1-based).
            v = obj.Frame(:, i);
        end
    end

    methods (Static)
        function r = fromDiagonalSigns(eta)
            %FROMDIAGONALSIGNS Diagonal metric diag(eta) with F = I.
            signs = reshape(double(eta), [], 1);
            n = numel(signs);
            r = nuga.validations.ReferenceMetricContext(diag(signs), eye(n), eye(n), signs);
        end

        function r = fromWitt(positiveDimensions, negativeDimensions)
            %FROMWITT Witt metric of signature (p, q): hyperbolic pairs then a +-1 tail, Hadamard frame.
            p = double(positiveDimensions);
            q = double(negativeDimensions);
            if p < 0 || q < 0 || p + q == 0
                error('nuga:ValueError', 'positive_dimensions');
            end
            n = p + q;
            rr = min(p, q);
            t = abs(p - q);
            if p >= q
                tailSign = 1.0;
            else
                tailSign = -1.0;
            end
            h = sqrt(0.5);

            metric = zeros(n, n);
            for c = 0:rr - 1
                metric(2 * c + 1, 2 * c + 2) = 1.0;
                metric(2 * c + 2, 2 * c + 1) = 1.0;
            end
            for c = 0:t - 1
                metric(2 * rr + c + 1, 2 * rr + c + 1) = tailSign;
            end

            frame = zeros(n, n);
            signs = zeros(n, 1);
            for c = 0:rr - 1
                frame(2 * c + 1, c + 1) = h;
                frame(2 * c + 2, c + 1) = h;
                signs(c + 1) = 1.0;
                frame(2 * c + 1, rr + t + c + 1) = h;
                frame(2 * c + 2, rr + t + c + 1) = -h;
                signs(rr + t + c + 1) = -1.0;
            end
            for c = 0:t - 1
                frame(2 * rr + c + 1, rr + c + 1) = 1.0;
                signs(rr + c + 1) = tailSign;
            end
            r = nuga.validations.ReferenceMetricContext(metric, frame, frame.', signs);
        end

        function r = fromEigenFrame(metric, orthogonalFrame, eigenvalues)
            %FROMEIGENFRAME M = Q*diag(lambda)*Q': F = Q*diag(1/sqrt|lambda|) (1 for lambda = 0), signs = sign(lambda).
            lam = reshape(double(eigenvalues), [], 1);
            root = sqrt(abs(lam));
            root(lam == 0.0) = 1.0;
            signs = sign(lam);
            q = double(orthogonalFrame);
            r = nuga.validations.ReferenceMetricContext(metric, q * diag(1.0 ./ root), diag(root) * q.', signs);
        end
    end

    methods (Static, Hidden)
        function x = inverse(a)
            %INVERSE inv(a); nuga:LinAlgError for an exactly singular matrix (numpy.linalg.inv).
            [~, u] = lu(a);
            if any(diag(u) == 0.0)
                error('nuga:LinAlgError', 'Singular matrix');
            end
            x = inv(a);
        end

        function s = formatE3(x)
            %FORMATE3 Python format '{:.3E}'.
            if isnan(x)
                s = 'NAN';
            elseif isinf(x)
                if x > 0
                    s = 'INF';
                else
                    s = '-INF';
                end
            else
                s = sprintf('%.3E', x);
            end
        end
    end
end
