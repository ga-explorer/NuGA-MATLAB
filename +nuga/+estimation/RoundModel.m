classdef (Hidden) RoundModel
    %ROUNDMODEL The sum of the squared distances sum w ((rho - r)^2 + h^2) / 2 to a round in the flat c + span Q. For internal use.
    %   It is a function of c, Q and r. rho is the distance from c in the flat, and h is the distance from the flat. The rates
    %   belong to the steps c + dc, Q + V D and r + dr, where V is a basis of the complement of Q. The entries of D are in the
    %   order of its columns.

    properties (SetAccess = private)
        X, W, C, Q, R
        V       % a basis of the complement of Q
        A       % the coordinates of the points in the flat, k x m
        B       % their coordinates across it
        Rho, U
    end

    methods
        function obj = RoundModel(x, w, c, Q, r)
            [n, k] = size(Q);
            [full, ~] = qr(Q);
            obj.X = x; obj.W = w; obj.C = c; obj.Q = Q; obj.R = r;
            obj.V = full(:, k + 1:n);
            obj.A = Q.' * (x - c);
            obj.B = obj.V.' * (x - c);
            obj.Rho = sqrt(sum(obj.A .^ 2, 1));
            if ~all(obj.Rho > 0), error('nuga:ValueError', 'A point is at the centre of the round.'); end
            obj.U = obj.A ./ obj.Rho;
        end

        function [e, J] = residuals(obj)
            %RESIDUALS The distances times the roots of the weights, and their Jacobian matrix.
            e = reshape(sqrt(obj.W).' .* [obj.Rho - obj.R; obj.B], [], 1);
            if nargout < 2, return; end
            [n, k] = size(obj.Q); m = numel(obj.W);
            rows = cell(m, 1);
            for i = 1:m
                rows{i} = sqrt(obj.W(i)) * [obj.U(:, i).' * obj.flatRates(i), -1; ...
                    -obj.V.', -kron(obj.A(:, i).', eye(n - k)), zeros(n - k, 1)];
            end
            J = vertcat(rows{:});
        end

        function g = gradient(obj)
            [e, J] = obj.residuals();
            g = J.' * e;
        end

        function h = hessian(obj)
            %HESSIAN The second derivatives of sum w (|y|^2 - 2 r rho + r^2) / 2.
            [n, k] = size(obj.Q);
            p = n + (n - k) * k;
            S = zeros(p); g = zeros(p, 1);
            for i = 1:numel(obj.W)
                w = obj.W(i); rho = obj.Rho(i); u = obj.U(:, i);
                dA = obj.flatRates(i);
                gi = dA.' * u;
                side = dA - u * gi.';
                S = S + w / rho * (side.' * side);
                % u.a'' = -2 (V D u).dc - rho |D u|^2
                mixed = w * kron(u.', obj.V);
                S(1:n, n + 1:p) = S(1:n, n + 1:p) - mixed;
                S(n + 1:p, 1:n) = S(n + 1:p, 1:n) - mixed.';
                S(n + 1:p, n + 1:p) = S(n + 1:p, n + 1:p) - w * rho * kron(u * u.', eye(n - k));
                g = g + w * gi;
            end
            total = sum(obj.W);
            h = [-obj.R * S + total * diag([ones(n, 1); zeros(p - n, 1)]), -g; -g.', total];
            h = (h + h.') / 2;
        end

        function out = gradientRates(obj, dx)
            %GRADIENTRATES The rates of the gradient when the points move and the round stays.
            [n, k] = size(obj.Q);
            p = n + (n - k) * k;
            out = zeros(p + 1, 1);
            for i = 1:numel(obj.W)
                w = obj.W(i); u = obj.U(:, i); d = dx(:, i);
                shift = obj.Q.' * d;
                radial = u.' * shift;
                % The mixed rates of rho: u.(D' V'x') and the parts across u.
                s = w / obj.Rho(i) * (obj.flatRates(i).' * (shift - radial * u));
                s(n + 1:p) = s(n + 1:p) + w * kron(u, obj.V.' * d);
                out(1:p) = out(1:p) - obj.R * s;
                out(1:n) = out(1:n) - w * d;
                out(p + 1) = out(p + 1) - w * radial;
            end
        end

        function f = moved(obj, d)
            %MOVED The round after a step.
            [n, k] = size(obj.Q);
            % QR of Q + V D keeps the orientation, because its diagonal entries can be made positive.
            [q, t] = qr(obj.Q + obj.V * reshape(d(n + 1:end - 1), n - k, k), 0);
            signs = ones(1, k);
            signs(t(1:k + 1:k ^ 2) < 0) = -1;
            f = nuga.estimation.RoundModel(obj.X, obj.W, obj.C + d(1:n), q .* signs, obj.R + d(end));
        end
    end

    methods (Access = private)
        function dA = flatRates(obj, i)
            %FLATRATES The rates of the coordinates in the flat of one point: dc, then the matrix D.
            dA = [-obj.Q.', kron(eye(size(obj.Q, 2)), obj.B(:, i).')];
        end
    end
end
