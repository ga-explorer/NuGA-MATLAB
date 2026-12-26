classdef LeastSquares
    %LEASTSQUARES The Levenberg-Marquardt method for unknowns that live in a group.
    %
    %     solve minimumNorm      (static)
    %
    %   See also nuga.estimation.TransformationFit, nuga.estimation.FittedObjects.

    methods (Static)
        function r = solve(evaluate, move, start, varargin)
            %SOLVE Minimise |r(x)|^2 / 2.
            %   r = nuga.estimation.LeastSquares.solve(evaluate, move, start, 'MaxIterations', 100, 'Tolerance', 1e-10, 'Size', 0)
            %
            %   [r, J] = evaluate(x) returns the residuals and their Jacobian matrix for small steps d of move(x, d) from d = 0.
            %   J is used only if evaluate is called with two outputs. The method stops when the Jacobian can explain only the
            %   fraction Tolerance of the residuals. Size is the size of the numbers whose difference is r. Residuals of
            %   1e-14 * Size count as zero.
            %
            %   The result is a struct with the fields State, Residuals, Error (the norm of the residuals), Iterations and
            %   IsConverged.
            o = nuga.filtering.Support.options(struct('MaxIterations', 100, 'Tolerance', 1e-10, 'Size', 0), varargin);
            x = start;
            [e, J] = evaluate(x);
            total = norm(e);
            size0 = max(o.Size, total);
            damping = 1e-3; growth = 4;
            n = size(J, 2);
            scales = zeros(1, n);
            result = @(iteration, converged) struct('State', {x}, 'Residuals', {e}, 'Error', norm(e), 'Iterations', iteration, 'IsConverged', converged);
            for iteration = 0:o.MaxIterations
                if ~(all(isfinite(e)) && all(isfinite(J(:)))), r = result(iteration, false); return; end
                % The part of the residuals that a step can remove to first order.
                scales = max(scales, sqrt(sum(J .^ 2, 1)));
                units = scales;
                units(units == 0) = 1;
                A = J ./ units;
                reducible = norm(A * nuga.estimation.LeastSquares.minimumNorm(A, -e, 1e-13));
                if reducible <= o.Tolerance * total + 1e-14 * size0, r = result(iteration, true); return; end
                if iteration == o.MaxIterations, break; end
                while true
                    step = [A; sqrt(damping) * eye(n)] \ [-e; zeros(n, 1)];
                    trial = Inf;
                    try
                        candidate = move(x, step ./ units.');
                        trial = norm(evaluate(candidate));
                    catch problem   % the step leaves the domain of the function
                        if ~nuga.filtering.Support.isDomainError(problem), rethrow(problem); end
                    end
                    if trial < total
                        predicted = norm(A * step) ^ 2 / 2 + damping * sum(step .^ 2);
                        gain = (total - trial) * (total + trial) / 2 / predicted;
                        damping = max(damping * max(0.1, 1 - (2 * gain - 1) ^ 3), 1e-15);
                        growth = 4;
                        break;
                    end
                    damping = damping * growth;
                    growth = growth * 2;
                    if damping > 1e15
                        % No step reduces the error. A possible reduction below the rounding error of |r|^2 means success.
                        r = result(iteration, reducible <= 1e-7 * total);
                        return;
                    end
                end
                x = candidate;
                [e, J] = evaluate(x);
                total = norm(e);
                result = @(iteration, converged) struct('State', {x}, 'Residuals', {e}, 'Error', norm(e), 'Iterations', iteration, 'IsConverged', converged);
            end
            r = result(o.MaxIterations, false);
        end

        function [x, k] = minimumNorm(A, b, tolerance)
            %MINIMUMNORM The least-squares solution with the smallest norm, and the rank for a relative tolerance.
            [U, s, V] = nuga.filtering.Support.thinSvd(A);
            k = sum(s > tolerance * max([0; s]));
            x = V(:, 1:k) * ((U(:, 1:k).' * b) ./ s(1:k));
        end
    end
end
