classdef FilterStep
    %FILTERSTEP A measurement and then a step in time as a linear relation between the blades of covariances.
    %   s = nuga.filtering.FilterStep(F, noise)                      a step in time without a measurement
    %   s = nuga.filtering.FilterStep(F, noise, H, measurementNoise)
    %
    %     steadyState apply
    %     covarianceBlade covarianceOfBlade covarianceDistance observability reachability      (static)
    %
    %   The system is x' = F x + w and z = H x + v. Singular matrices are allowed. The methods are for analysis. To run a filter,
    %   use nuga.filtering.LinearKalmanFilter.
    %
    %   The covariance P of n coordinates is the subspace of all vectors [P y; y] of a space with 2n dimensions. An exact state
    %   is the subspace of the vectors [0; y], and a completely unknown one is the subspace of the vectors [x; 0]. The principal
    %   angles to the first one have the eigenvalues of P as tangents, so nothing special happens at 0 or infinity.
    %
    %   Example
    %     s = nuga.filtering.FilterStep([1 0.1; 0 1], diag([0, 0.01]), [1 0], 0.25);
    %     r = s.steadyState();
    %     r.Gain
    %
    %   See also nuga.filtering.LinearKalmanFilter, nuga.filtering.Covariance.

    properties (SetAccess = private)
        Matrix
        Noise
        MeasurementMatrix
        MeasurementNoise
    end

    properties (Access = private)
        Relation            % 4n x 2n, pairs of a vector before and a vector after the step
    end

    methods
        function obj = FilterStep(F, noise, H, measurementNoise)
            if nargin == 0, return; end
            n = size(F, 1);
            if size(F, 2) ~= n, error('nuga:ValueError', 'The matrix must be square.'); end
            if nargin < 3, H = zeros(0, n); measurementNoise = []; end
            obj.Matrix = F;
            obj.Noise = nuga.filtering.Covariance.of(noise, n).fixed();
            obj.MeasurementMatrix = H;
            obj.MeasurementNoise = nuga.filtering.Covariance.of(measurementNoise, size(H, 1)).fixed();
            if ~obj.Noise.IsFinite || ~obj.MeasurementNoise.IsFinite, error('nuga:ValueError', 'The noise must have a finite covariance.'); end
            obj.Relation = obj.create(ones(n, 1));
        end

        function b = apply(obj, blade, count)
            %APPLY The blade of the covariance after count steps, 1 if it is not given.
            %   The number of operations grows like the logarithm of count.
            if nargin < 3, count = 1; end
            n = size(obj.Matrix, 1);
            Q = blade.BasisMatrix;
            if ~isequal(size(Q), [2 * n, n]), error('nuga:ValueError', 'The blade does not belong to a covariance of this state.'); end
            if count < 0, error('nuga:ValueError', 'The number of steps must not be negative.'); end
            T = obj.Relation;
            while count > 0
                if mod(count, 2) == 1, Q = obj.image(T, Q); end
                count = floor(count / 2);
                if count > 0, T = obj.follow(T, T); end
            end
            b = nuga.EuclideanQuadraticSpace.euclidean(2 * n).subspace(Q);
        end

        function r = steadyState(obj)
            %STEADYSTATE The covariances after a long time from an unknown start, as a struct with the fields
            %     Prediction   the covariance before a measurement. It solves the discrete algebraic Riccati equation.
            %     Estimate     the covariance after a measurement
            %     Gain         the matrix K with x + K (z - H x) as the estimate
            %     ClosedLoop   the matrix F (1 - K H) of the prediction error
            %     IsStable     true if the filter forgets its start: all eigenvalues of ClosedLoop are inside the unit circle
            %
            %   The relation of a step is doubled until the number of steps has no influence any more. No matrix is inverted, so
            %   the method also works for a singular F and for exact measurements. Directions that no measurement shows stay
            %   unknown if they do not decay.
            C = @nuga.filtering.Covariance;
            n = size(obj.Matrix, 1);
            lost = obj.lostDirections();
            if ~isempty(lost)
                % These directions stay unknown, and they have no influence on the others.
                U = nuga.filtering.Support.fullSvd(lost);
                rest = U(:, size(lost, 2) + 1:end);
                P = C(zeros(n, 0), lost);
                if ~isempty(rest)
                    small = nuga.filtering.FilterStep(rest.' * obj.Matrix * rest, obj.Noise.map(rest.'), obj.MeasurementMatrix * rest, obj.MeasurementNoise);
                    s = small.steadyState();
                    P = C(rest * s.Prediction.Root, lost);
                end
                r = obj.result(P);
                return;
            end
            units = ones(n, 1);
            for i = 1:2
                P = obj.double(obj.create(units));
                P = C(units .* P.Root, units .* P.Unknown);
                units = P.deviations();   % the angles are most accurate for covariances near 1
                units(~isfinite(units) | units == 0) = 1;
            end
            for i = 1:2
                % One step with square roots removes most rounding errors of the products.
                c = nuga.filtering.Conditioning(P, obj.MeasurementMatrix, obj.MeasurementNoise);
                P = c.Posterior.map(obj.Matrix) + obj.Noise;
            end
            for i = 1:4
                r = obj.result(P);
                if ~r.IsStable, break; end
                % Newton's method: the covariance of a filter that always uses this gain, as a sum without subtractions.
                P = obj.stationary(r.ClosedLoop, [obj.Noise.Root, obj.Matrix * r.Gain * obj.MeasurementNoise.Root]);
            end
            r = obj.result(P);
        end
    end

    methods (Static)
        function b = covarianceBlade(covariance)
            %COVARIANCEBLADE The blade of the vectors [P y; y] in the Euclidean space with 2n dimensions.
            %   covariance is a nuga.filtering.Covariance, also with unknown directions, or a matrix.
            P = nuga.filtering.FilterStep.covarianceFrom(covariance);
            [n, q] = size(P.Unknown);
            U = nuga.filtering.Support.fullSvd(P.Unknown);
            Y = U(:, q + 1:end);
            Q = nuga.filtering.FilterStep.span([P.Root * (P.Root.' * Y), U(:, 1:q); Y, zeros(n, q)], n);
            b = nuga.EuclideanQuadraticSpace.euclidean(2 * n).subspace(Q);
        end

        function P = covarianceOfBlade(blade)
            %COVARIANCEOFBLADE The covariance of a blade, the inverse of covarianceBlade.
            P = nuga.filtering.FilterStep.covarianceOf(blade.BasisMatrix);
        end

        function d = covarianceDistance(first, second)
            %COVARIANCEDISTANCE The invariant distance sqrt(sum(log(e).^2)) with the eigenvalues e of P1 \ P2.
            %   It does not depend on the coordinates of the state. No step of a filter makes it larger. It is infinite if one of
            %   them is singular or has unknown directions.
            P = nuga.filtering.FilterStep.covarianceFrom(first);
            Q = nuga.filtering.FilterStep.covarianceFrom(second);
            if P.Dimension ~= Q.Dimension, error('nuga:ValueError', 'The covariances need the same dimension.'); end
            d = Inf;
            if ~P.IsFinite || ~Q.IsFinite, return; end
            try
                Q.whitening();
                W = P.whitening();
            catch problem
                if ~nuga.filtering.Support.isValueError(problem), rethrow(problem); end
                return;
            end
            d = 2 * norm(log(svd(W * Q.Root)));
        end

        function r = observability(F, H, tolerance)
            %OBSERVABILITY The directions of a state that no measurement shows, as a struct with the fields
            %     Angles      principal angles between the blade of the state and the blade of an unknown state, in growing order. A
            %                 zero angle belongs to a missing direction.
            %     Missing     the blade of the missing directions, or []
            %     IsComplete  true if no direction is missing
            %
            %   n measurements with errors of variance 1 and without process noise turn the blade of an unknown first state by
            %   these angles. The missing directions are the first states that make no difference to any measurement. The angles
            %   depend on the units. The tolerance is 1e-10 if it is not given.
            if nargin < 3, tolerance = 1e-10; end
            n = size(F, 1);
            rows = {H};
            for i = 2:n, rows{i} = rows{i - 1} * F; end %#ok<AGROW>
            % A large or small power of F does not change the kernel.
            scaled = cellfun(@(R) R / max(norm(R, 'fro'), 1e-300), rows, 'UniformOutput', false);
            [~, s, V] = nuga.filtering.Support.fullSvd(vertcat(scaled{:}));
            k = sum(s > tolerance * max(max([0; s]), 1e-300));
            r = struct('Angles', [], 'Missing', [], 'IsComplete', k == n);
            if k < n, r.Missing = nuga.EuclideanQuadraticSpace.euclidean(n).subspace(V(:, k + 1:end)); end
            v = svd(vertcat(rows{:}));
            r.Angles = sort([atan(v(1:k) .^ 2); zeros(n - k, 1)]);
        end

        function r = reachability(F, G, tolerance)
            %REACHABILITY The directions of a state that the noise G w never moves, as a struct like that of observability.
            %   n steps with the noise turn the blade of an exact state by the angles of the result. The missing directions are
            %   orthogonal to all states that the noise can reach from zero.
            if nargin < 3, tolerance = 1e-10; end
            r = nuga.filtering.FilterStep.observability(F.', G.', tolerance);
        end
    end

    methods (Access = private)
        function T = create(obj, units)
            %CREATE An orthonormal basis of the pairs of a vector before and a vector after the step, in the given units.
            n = numel(units);
            F = obj.Matrix .* units.' ./ units;
            Q = obj.Noise.Root ./ units;
            H = obj.MeasurementMatrix .* units.';
            R = obj.MeasurementNoise.Root;
            sizes = nuga.filtering.Support.rowNorms([H, R]);
            sizes(sizes == 0) = 1;
            H = H ./ sizes; R = R ./ sizes;
            I = eye(n); O = zeros(n);
            % (x, F' y) to (F x + Q y, y)
            prediction = obj.span([I, O; O, F.'; F, Q * Q.'; O, I], 2 * n);
            if isempty(H), T = prediction; return; end
            % (x, y) to (x, y + H' mu) with R mu = H x
            joint = [H, -(R * R.')];
            free = obj.kernelOf(joint, 1e-14 * norm(joint));
            X = free(1:n, :); mu = free(n + 1:end, :);
            update = obj.span([X, O; zeros(size(X)), I; X, O; H.' * mu, I], 2 * n);
            T = obj.follow(update, prediction);
        end

        function r = result(obj, P)
            c = nuga.filtering.Conditioning(P, obj.MeasurementMatrix, obj.MeasurementNoise);
            K = c.gain();
            L = obj.Matrix * (eye(size(obj.Matrix)) - K * obj.MeasurementMatrix);
            r = struct('Prediction', P, 'Estimate', c.Posterior, 'Gain', K, 'ClosedLoop', L, ...
                'IsStable', P.IsFinite && max([0; abs(eig(L))]) < 1 - 1e-9);
        end

        function P = double(obj, T)
            n = size(T, 2) / 2;
            % Every positive definite start has the same limit as an unknown one, and it also forgets directions that only decay.
            b = obj.image(T, [eye(n); eye(n)] / sqrt(2));
            change = Inf;
            for i = 1:60
                last = b;
                b = obj.image(T, b);
                before = change;
                change = norm(b - last * (last.' * b), 'fro');
                % The changes decrease until only rounding errors are left.
                if change <= 1e-15 || change <= 1e-7 && change >= 0.4 * before, break; end
                T = obj.follow(T, T);
            end
            P = obj.covarianceOf(b);
        end

        function B = lostDirections(obj)
            %LOSTDIRECTIONS The directions that no measurement shows and that do not decay.
            n = size(obj.Matrix, 1);
            if isempty(obj.MeasurementMatrix)
                B = eye(n);
            else
                o = obj.observability(obj.Matrix, obj.MeasurementMatrix);
                if o.IsComplete, B = zeros(n, 0); else, B = o.Missing.BasisMatrix; end
            end
            if isempty(B), return; end
            [Z, T] = schur(B.' * obj.Matrix * B, 'real');
            stays = abs(ordeig(T)) >= 1 - 1e-6;
            Z = ordschur(Z, T, stays);
            B = B * Z(:, 1:sum(stays));
            B(abs(B) < 1e-15) = 0;   % the rounding errors of a zero would count as a small dependence on a coordinate
        end
    end

    methods (Static, Hidden)
        function P = stationary(L, S)
            %STATIONARY The covariance P = L P L' + S S' for a stable matrix L, as a sum with doubled steps.
            for k = 1:60
                more = L * S;
                if all(nuga.filtering.Support.rowNorms(more) <= 1e-17 * nuga.filtering.Support.rowNorms(S)), break; end
                S = nuga.filtering.Support.compress([S, more]);
                L = L * L;
            end
            P = nuga.filtering.Covariance(nuga.filtering.Support.compress(S));
        end

        function Q = span(columns, r)
            %SPAN An orthonormal basis of the r strongest directions of the columns.
            U = nuga.filtering.Support.fullSvd(columns);
            Q = U(:, 1:r);
        end

        function N = kernelOf(A, tolerance)
            %KERNELOF An orthonormal basis of the vectors that the matrix, whose size is about 1, maps to zero.
            if nargin < 2, tolerance = 1e-13; end
            [~, s, V] = nuga.filtering.Support.fullSvd(A);
            N = V(:, sum(s > tolerance) + 1:end);
        end

        function T = follow(first, second)
            %FOLLOW The pairs (a, c) for which some b has (a, b) in the first relation and (b, c) in the second one.
            k = size(first, 2);
            both = nuga.filtering.FilterStep.kernelOf([first(k + 1:end, :), -second(1:k, :)]);
            T = nuga.filtering.FilterStep.span([first(1:k, :) * both(1:k, :); second(k + 1:end, :) * both(k + 1:end, :)], k);
        end

        function Q = image(T, Q)
            %IMAGE The subspace after a relation.
            n = size(Q, 2);
            U = nuga.filtering.Support.fullSvd(Q);
            % The part of the pairs whose first vector is in the subspace.
            c = nuga.filtering.FilterStep.kernelOf(U(:, n + 1:end).' * T(1:2 * n, :));
            Q = nuga.filtering.FilterStep.span(T(2 * n + 1:end, :) * c, n);
        end

        function P = covarianceFrom(value)
            P = value;
            if ~isa(P, 'nuga.filtering.Covariance'), P = nuga.filtering.Covariance.fromMatrix(value); end
        end

        function P = covarianceOf(Q)
            n = size(Q, 2);
            if size(Q, 1) ~= 2 * n, error('nuga:ValueError', 'The blade needs the dimension n in a space with 2n dimensions.'); end
            A = Q(1:n, :);
            [U, s, V] = nuga.filtering.Support.fullSvd(Q(n + 1:end, :));
            k = sum(s > 1e-13);
            % For x = P y and y = B c, the matrix of P on the known directions is A B' in the basis of the singular vectors.
            U = U(:, 1:k);
            p = (U.' * A * V(:, 1:k)) ./ s(1:k).';
            limit = 1e-6 * max(1, nuga.filtering.Support.largest(p));
            [W, L] = eig(0.5 * (p + p.'));
            v = diag(L);
            if nuga.filtering.Support.largest(p - p.') > limit || any(v < -limit)
                error('nuga:ValueError', 'The blade does not belong to a covariance.');
            end
            P = nuga.filtering.Covariance((U * W) .* sqrt(max(v, 0)).', A * V(:, k + 1:end));
        end
    end
end
