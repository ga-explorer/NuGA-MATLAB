classdef (Hidden) GroupWhitening
    %GROUPWHITENING The units of the residuals of each group of numbers. For internal use of the robust updates.
    %   g = nuga.filtering.GroupWhitening(noise, groups)
    %
    %   The errors of different groups must be independent. groups has a number for each measured number, or is [] for one group.

    properties (SetAccess = private)
        Rows        % a cell column with the rows of each group
        Sizes       % the number of rows of each group, as a column
    end

    properties (Access = private)
        Factors
    end

    methods
        function obj = GroupWhitening(noise, groups)
            if nargin == 0, return; end
            n = noise.Dimension;
            if isempty(groups), groups = ones(n, 1); end
            groups = groups(:);
            if numel(groups) ~= n, error('nuga:ValueError', 'Each measured number needs a group.'); end
            obj.Rows = arrayfun(@(g) find(groups == g), unique(groups), 'UniformOutput', false);
            obj.Sizes = cellfun(@numel, obj.Rows);
            if numel(obj.Rows) > 1
                P = noise.Root * noise.Root';
                d = sqrt(diag(P));
                if any(any(abs(P) > 1e-10 * (d * d.') & groups ~= groups.'))
                    error('nuga:ValueError', 'The errors of different groups must be independent.');
                end
            end
            try
                obj.Factors = cellfun(@(r) nuga.filtering.Covariance(noise.Root(r, :)).whitening(), obj.Rows, 'UniformOutput', false);
            catch problem
                if ~nuga.filtering.Support.isValueError(problem), rethrow(problem); end
                error('nuga:ValueError', 'A robust loss needs a noise without exact directions.');
            end
        end

        function s = squares(obj, residual)
            %SQUARES The squared distance of each group in standard deviations.
            s = cellfun(@(W, r) sum((W * residual(r)) .^ 2), obj.Factors, obj.Rows);
        end

        function R = divide(obj, noise, weights)
            %DIVIDE The noise R / w.
            f = ones(noise.Dimension, 1);
            for i = 1:numel(obj.Rows), f(obj.Rows{i}) = 1 / sqrt(weights(i)); end
            R = noise.scaleRows(f);
        end
    end

    methods (Static)
        function g = labels(count, sizeOfGroup)
            %LABELS The group of each number if every sizeOfGroup numbers in a row belong together, or [] for one group.
            g = [];
            if isempty(sizeOfGroup), return; end
            if sizeOfGroup < 1 || mod(count, sizeOfGroup) ~= 0
                error('nuga:ValueError', 'The size of the groups must divide the number of values.');
            end
            g = ceil((1:count).' / sizeOfGroup);
        end

        function checkChoice(gate, loss)
            %CHECKCHOICE An error if there are a gate and a loss.
            if ~isempty(gate) && ~isempty(loss), error('nuga:ValueError', 'Choose a gate or a robust loss, not both.'); end
        end

        function [c, R, r, solution] = condition(create, e, R, loss, groups, isFinite, sizes, residual)
            %CONDITION The conditioning for a normal or a robust measurement.
            %   create(R) makes the conditioning with the noise R. The results are the conditioning, the noise that it used, the
            %   nuga.filtering.UpdateResult, and the solution of a robust update, or [].
            if nargin < 7, sizes = 0; end
            solution = [];
            if isempty(loss) || isempty(e)
                c = create(R);
                y = c.whiten(e, sizes);
                r = nuga.filtering.UpdateResult(e, y, c.logLikelihood(y));
                return;
            end
            if nargin < 8, residual = []; end
            units = nuga.filtering.GroupWhitening(R, groups);
            converged = true;
            if ~isempty(residual)
                % The weights belong to a residual that is already known from later measurements.
                s = units.squares(residual);
                w = loss.weightsOf(s, units.Sizes);
                noise = units.divide(R, w);
                c = create(noise);
            else
                % With unknown directions the innovation says nothing yet, so all groups start with the same weight.
                if isFinite, w = loss.weightsOf(units.squares(e), units.Sizes); else, w = ones(numel(units.Rows), 1); end
                converged = false;
                for i = 1:500
                    noise = units.divide(R, w);
                    c = create(noise);
                    % The expected error of the measurement, R inv(S) e.
                    s = units.squares(noise.Root * (noise.Root' * (c.whiteningMatrix()' * c.whiten(e))));
                    next = loss.weightsOf(s, units.Sizes);
                    converged = all(abs(next - w) <= 1e-11 * max(next, w));
                    if converged, break; end
                    w = next;
                end
            end
            R = noise;
            y = c.whiten(e, sizes);
            solution = struct('Loss', loss, 'Rows', {units.Rows});
            r = nuga.filtering.UpdateResult(e, y, c.logLikelihood(y) + loss.correction(s, w, units.Sizes), converged, w);
        end
    end
end
