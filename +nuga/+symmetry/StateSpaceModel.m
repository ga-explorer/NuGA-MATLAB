classdef StateSpaceModel
    %STATESPACEMODEL The system x' = A x + B u, y = C x + D u, and the test of its causal passivity.
    %   m = nuga.symmetry.StateSpaceModel(A, B, C, D)            a continuous model
    %   m = nuga.symmetry.StateSpaceModel(A, B, C, D, true)      a discrete model, where x' is the next state
    %
    %     response passivity storage discretized
    %
    %   Theorem 19 tests the passivity of a transfer function on the frequency axis. A causal device also needs all poles inside the
    %   stability region. The test looks for the minimum of a function over all frequencies. The frequencies where the function has a
    %   given value are eigenvalues of a matrix, so no frequency grid is needed.
    %
    %   Example
    %     m = nuga.symmetry.StateSpaceModel([-1 2; -2 -0.5], [1; 0.3], [1 0.3], 0.2);
    %     r = m.passivity();
    %     r.IsPassive, r.Margin
    %
    %   See also nuga.symmetry.StabilityMargin, nuga.symmetry.Passivity.

    properties (SetAccess = private)
        A
        B
        C
        D
        IsDiscrete = false
    end

    methods
        function obj = StateSpaceModel(A, B, C, D, isDiscrete)
            %STATESPACEMODEL StateSpaceModel(A, B, C, D, isDiscrete).
            if nargin == 0, return; end
            n = size(A, 1);
            if size(A, 2) ~= n || size(B, 1) ~= n || size(C, 2) ~= n || ~isequal(size(D), [size(C, 1), size(B, 2)])
                error('nuga:ValueError', 'The matrices do not fit together.');
            end
            obj.A = A; obj.B = B; obj.C = C; obj.D = D;
            if nargin > 4, obj.IsDiscrete = isDiscrete; end
        end

        function H = response(obj, frequency)
            %RESPONSE The transfer matrix at a frequency, in radians for each unit of time or for each step.
            if isinf(frequency)
                H = complex(obj.D);
            elseif obj.IsDiscrete
                H = obj.transfer(exp(1i * frequency));
            else
                H = obj.transfer(1i * frequency);
            end
        end

        function m = discretized(obj, rate)
            %DISCRETIZED The discrete model with s = rate * (z - 1) / (z + 1).
            %   This bilinear transform keeps passivity, the margin and the storage function. For steps of the time T, the rate is 2/T.
            if obj.IsDiscrete, error('nuga:ValueError', 'The model is discrete already.'); end
            m = obj.bilinear(rate);
        end

        function r = passivity(obj, group, tolerance)
            %PASSIVITY Test if the model is passive, with one small test for each mode of a symmetry of the ports.
            %   r = m.passivity()
            %   r = m.passivity(group, tolerance)
            %     r.IsPassive      true if the device never gives back more energy than it got
            %     r.Margin         the resistance that can be taken away from every port without losing passivity
            %     r.Modes          struct array with the fields
            %                        Mode        the nuga.symmetry.Mode of the ports, or [] for a test without a symmetry
            %                        Margin      the smallest eigenvalue of the Hermitian part of the transfer block over all
            %                                    frequencies, or -Inf if a pole forbids passivity
            %                        Frequency   where the smallest value is
            %                        IsPassive
            %     r.Worst          the element of Modes with the smallest margin
            %
            %   The model is passive if and only if its transfer matrix is positive real. That includes lossless parts, whose poles are
            %   on the boundary of the stability region: these poles must be simple, and their residues must be positive semidefinite.
            %   They have no influence on the margin. group acts on the ports, and the transfer matrix must commute with it. The
            %   tolerance is 1e-9 if it is not given, relative to the size of the transfer matrix.
            if nargin < 2, group = []; end
            if nargin < 3, tolerance = 1e-9; end
            m = size(obj.D, 1);
            if size(obj.D, 2) ~= m, error('nuga:ValueError', 'A passive model needs as many outputs as inputs.'); end
            [model, rate] = obj.bilinear();
            if isempty(group)
                parts = {[], eye(m)};
            else
                modes = nuga.symmetry.ModeDecomposition.of(group);
                for z = [1.3 + 0.4i, -0.7 + 1.1i, 0.2 - 1.6i]
                    H = model.transfer(z);
                    left = [real(H) - modes.operator(modes.blocks(real(H))), imag(H) - modes.operator(modes.blocks(imag(H)))];
                    if max(abs(left(:))) > 1e-8 * max(abs(H(:)))
                        error('nuga:ValueError', 'The transfer matrix does not commute with the group.');
                    end
                end
                parts = cell(numel(modes.Modes), 2);
                for k = 1:numel(modes.Modes)
                    U = modes.Modes{k}.analysis();
                    parts(k, :) = {modes.Modes{k}, U{1} / norm(U{1}(1, :))};
                end
            end
            list = struct('Mode', {}, 'Margin', {}, 'Frequency', {}, 'IsPassive', {});
            for k = 1:size(parts, 1)
                U = parts{k, 2};
                small = nuga.symmetry.StateSpaceModel(model.A, model.B * U', U * model.C, U * model.D * U', true);
                [margin, angle, scale] = small.reduced().margin();
                if obj.IsDiscrete, frequency = angle;
                elseif abs(angle) > pi - 1e-12, frequency = Inf;
                else, frequency = rate * tan(0.5 * angle);
                end
                list(k) = struct('Mode', parts{k, 1}, 'Margin', margin, 'Frequency', frequency, 'IsPassive', margin >= -tolerance * scale);
            end
            [value, k] = min([list.Margin]);
            r = struct('IsPassive', all([list.IsPassive]), 'Margin', value, 'Modes', {list}, 'Worst', list(k));
        end

        function X = storage(obj)
            %STORAGE The smallest matrix X for which x' * X * x / 2 is a storage function: it never grows by more than the supplied u' * y.
            %   The Riccati equation is the one of a Kalman filter for the transposed system. The model must be real, strictly passive
            %   and stable.
            if ~isreal(obj.A) || ~isreal(obj.B) || ~isreal(obj.C) || ~isreal(obj.D)
                error('nuga:ValueError', 'The storage function needs a real model.');
            end
            report = obj.passivity([], 0);
            m = obj.bilinear();
            if ~(report.Margin > 0) || max([0; abs(eig(m.A))]) >= 1 - 1e-9
                error('nuga:ValueError', 'The model is not strictly passive and stable.');
            end
            % X = F' X (1 + G X)^-1 F + X0, where each round doubles the number of steps.
            R = m.D + m.D.'; I = eye(size(m.A));
            F = m.A - m.B * (R \ m.C); G = -m.B * (R \ m.B.'); X = m.C.' * (R \ m.C);
            for i = 1:60
                left = (I + G * X) \ F;
                more = F.' * X * left;
                G = G + F * ((I + G * X) \ (G * F.'));
                F = F * left;
                X = X + 0.5 * (more + more.');
                G = 0.5 * (G + G.');
                if max([0; abs(more(:))]) <= 1e-17 * max([0; abs(X(:))]), break; end
            end
        end
    end

    methods (Hidden)
        function H = transfer(obj, z)
            %TRANSFER The transfer matrix at a number z of the plane of the poles.
            H = obj.D + obj.C * ((z * eye(size(obj.A)) - obj.A) \ obj.B);
        end

        function [m, rate] = bilinear(obj, rate)
            %BILINEAR The discrete model and the rate, which is the mean speed of the poles if it is not given.
            if obj.IsDiscrete, m = obj; rate = 0; return; end
            I = eye(size(obj.A));
            if isempty(I)
                rate = 1;
                m = nuga.symmetry.StateSpaceModel(obj.A, obj.B, obj.C, obj.D, true);
                return;
            end
            if nargin < 2
                speeds = abs(eig(obj.A));
                speeds = speeds(speeds > 1e-9 * max(speeds));
                rate = 1;
                if ~isempty(speeds), rate = exp(mean(log(speeds))); end
                % An unstable pole can be equal to the rate.
                while cond(rate * I - obj.A) > 1e8 * max(1, norm(obj.A) / rate), rate = rate * 1.1; end
            end
            N = inv(rate * I - obj.A);
            r = sqrt(2 * rate);
            m = nuga.symmetry.StateSpaceModel(N * (rate * I + obj.A), r * (N * obj.B), r * (obj.C * N), obj.D + obj.C * N * obj.B, true);
        end

        function m = reduced(obj)
            %REDUCED The model without the states that the input does not reach or the output does not show.
            V = obj.reachable(obj.A, obj.B);
            a = V' * obj.A * V; b = V' * obj.B; c = obj.C * V;
            W = obj.reachable(a', c');
            m = nuga.symmetry.StateSpaceModel(W' * a * W, W' * b, c * W, obj.D, true);
        end

        function [value, angleAt, scale] = margin(obj)
            %MARGIN The margin, its angle and the size of the transfer matrix, for a discrete model without hidden states.
            a = obj.A; b = obj.B; c = obj.C; d = obj.D;
            [n, m] = size(b);
            value = -Inf;
            scale = norm(d); poles = zeros(0, 1);
            if n > 0, poles = eig(a); scale = scale + norm(b) * norm(c); end
            scale = max(scale, 1e-300);
            [outer, k] = max(abs(poles));
            if n > 0 && outer > 1 + 1e-9, angleAt = angle(poles(k)); return; end
            % A lossless part K (z + p)/(z - p) with K = K' >= 0 has no influence on the Hermitian part.
            edge = poles(abs(poles) >= 1 - 1e-9);
            while ~isempty(edge)
                isNear = abs(edge - edge(1)) < 1e-6;
                k = sum(isNear);
                pole = mean(edge(isNear)); pole = pole / abs(pole);
                edge = edge(~isNear);
                angleAt = angle(pole);
                [U, S, V] = svd(a - pole * eye(n));
                right = V(:, n - k + 1:n); left = U(:, n - k + 1:n);
                link = left' * right;
                % A pole that is not simple has fewer eigenvectors.
                if S(n - k + 1, n - k + 1) > 1e-6 || min(svd(link)) < 1e-7, return; end
                P = right * (link \ left');
                K = 0.5 * conj(pole) * (c * P * b);
                if max(max(abs(K - K'))) > 1e-7 * scale || min(real(eig(0.5 * (K + K')))) < -1e-7 * scale, return; end
                b = b - P * b; d = d - K; a = a - pole * P;
            end
            O = zeros(n); I = eye(n);
            E = [I, O, zeros(n, m); O, a', c'; zeros(m, 2 * n + m)];
            F = @(level) [a, O, b; O, I, zeros(n, m); -c, -b', 2 * level * eye(m) - (d + d')];
            H = @(z) d + c * ((z * I - a) \ b);
            count = 2 * n * m + 3;
            inside = zeros(0, 1);
            if n > 0, inside = eig(a); end
            [value, angleAt] = nuga.symmetry.StateSpaceModel.minimumOnCircle( ...
                @(z) nuga.symmetry.StateSpaceModel.smallestHermitian(H(z)), ...
                @(level, start) nuga.symmetry.StateSpaceModel.pencilRoots(E, F(level), start), ...
                [2 * pi * (0:count - 1).' / count; angle(inside(inside ~= 0))]);
        end
    end

    methods (Static, Hidden)
        function v = smallestHermitian(H), v = 0.5 * min(real(eig(full(H + H')))); end

        function z = pencilRoots(E, F, start)
            %PENCILROOTS The finite numbers z for which z E - F is singular. It must be regular at start.
            mu = eig((start * E - F) \ E);
            z = start - 1 ./ mu(abs(mu) > 1e-300);
        end

        function [value, angleAt] = minimumOnCircle(f, crossings, angles)
            %MINIMUMONCIRCLE The minimum of a function on the unit circle, and its angle.
            %   crossings(level, start) returns numbers z. The points of the circle where the function has this level are among them, if
            %   it is larger at start. angles are the first points. If the function has the same value at all of them, it must be
            %   constant.
            values = arrayfun(@(x) f(exp(1i * x)), angles);
            scale = max(abs(values));
            for i = 1:50
                [best, k] = min(values);
                [top, j] = max(values);
                if top - best <= 1e-13 * scale, break; end
                % The function is below the level between two crossings. Other eigenvalues do no harm.
                z = crossings(best, exp(1i * angles(j)));
                a = sort(angle(z(isfinite(z) & z ~= 0)));
                if isempty(a), break; end
                more = [a; 0.5 * (a + [a(2:end); a(1) + 2 * pi])];
                found = arrayfun(@(x) f(exp(1i * x)), more);
                [v, k] = min(found);
                gain = best - v;
                if gain <= 0, break; end
                angles(end + 1, 1) = more(k); values(end + 1, 1) = v; %#ok<AGROW>
                if gain <= 1e-14 * scale, break; end
            end
            [value, k] = min(values);
            angleAt = angles(k) - 2 * pi * round(angles(k) / (2 * pi));
        end

        function V = reachable(A, B)
            %REACHABLE An orthonormal basis of the smallest subspace that contains the columns of B and that A maps to itself.
            n = size(A, 1);
            V = zeros(n, 0);
            if n == 0, return; end
            scale = max(norm(A), 1e-300);
            new = B / max(norm(B), 1e-300);
            while size(new, 2) > 0 && size(V, 2) < n
                for i = 1:2, new = new - V * (V' * new); end
                [U, s] = nuga.filtering.Support.thinSvd(new);
                new = U(:, s > 1e-11);
                V = [V, new]; %#ok<AGROW>
                new = A * new / scale;
            end
        end
    end
end
