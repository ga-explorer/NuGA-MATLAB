classdef (Hidden) Support
    %SUPPORT Helpers of the filter classes. For internal use.

    methods (Static, Hidden)
        function o = options(o, values)
            %OPTIONS The defaults in the struct o, replaced by the name-value pairs in the cell values.
            if mod(numel(values), 2) ~= 0, error('nuga:ValueError', 'The options must be pairs of a name and a value.'); end
            for i = 1:2:numel(values)
                if ~ischar(values{i}) && ~isa(values{i}, 'string') || ~isfield(o, char(values{i}))
                    error('nuga:ValueError', 'Unknown option. The options are: %s.', strjoin(fieldnames(o).', ', '));
                end
                o.(char(values{i})) = values{i + 1};
            end
        end

        function d = rowNorms(A), d = sqrt(sum(abs(A) .^ 2, 2)); end

        function D = withoutRounding(D, sizes)
            %WITHOUTROUNDING The unknown directions without the rows that are only rounding errors.
            %   sizes has the size of the numbers whose sum is a row. A later measurement would count such a row as a direction that it
            %   sees.
            D(nuga.filtering.Support.rowNorms(D) <= 1e-13 * sizes, :) = 0;
        end

        function S = compress(S)
            %COMPRESS A lower triangular matrix with at most n columns and the same product S S'.
            [n, k] = size(S);
            if n == 0 || k == 0, S = zeros(n, 0); return; end
            [~, R] = qr(S', 0);
            r = size(R, 1);
            turn = ones(r, 1);
            turn(real(R(1:r + 1:r ^ 2)) < 0) = -1;   % the diagonal of R
            S = (turn .* R)';
        end

        function [U, s, V] = fullSvd(A)
            %FULLSVD The singular value decomposition with square factors and the singular values as a column.
            if isempty(A), U = eye(size(A, 1)); s = zeros(0, 1); V = eye(size(A, 2)); return; end
            [U, S, V] = svd(A);
            s = diag(S(1:min(size(S)), 1:min(size(S))));
        end

        function [U, s, V] = thinSvd(A)
            %THINSVD The singular value decomposition without superfluous columns.
            [U, s, V] = nuga.filtering.Support.fullSvd(A);
            U = U(:, 1:numel(s)); V = V(:, 1:numel(s));
        end

        function A = blocks(varargin)
            %BLOCKS A block diagonal matrix. Empty blocks still have their rows or columns.
            sizes = cellfun(@(a) [size(a, 1); size(a, 2)], varargin, 'UniformOutput', false);
            ends = cumsum([zeros(2, 1), sizes{:}], 2);
            A = zeros(ends(1, end), ends(2, end));
            for i = 1:numel(varargin)
                A(ends(1, i) + 1:ends(1, i + 1), ends(2, i) + 1:ends(2, i + 1)) = varargin{i};
            end
        end

        function X = solveLower(L, B)
            %SOLVELOWER L \ B for a lower triangular matrix, also for an empty one.
            if isempty(L), X = zeros(size(L, 1), size(B, 2)); else, X = linsolve(L, B, struct('LT', true)); end
        end

        function v = largest(A), v = max([0; abs(A(:))]); end

        function tf = isDomainError(problem)
            %ISDOMAINERROR True for an error that a step outside the domain of a function can cause.
            tf = strncmp(problem.identifier, 'nuga:', 5) || strncmp(problem.identifier, 'MATLAB:', 7) || strncmp(problem.identifier, 'Octave:', 7);
        end

        function tf = isValueError(problem)
            %ISVALUEERROR True for the error of a value outside the domain of a function.
            tf = strncmp(problem.identifier, 'nuga:', 5);
        end
    end
end
