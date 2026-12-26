classdef (Hidden) SymmetricSystem
    %SYMMETRICSYSTEM The matrices of a linear system in the coordinates of the modes of a group. For internal use.

    properties (SetAccess = private)
        Modes           % nuga.symmetry.ModeDecomposition
        Tolerance
        Analysis        % cell row, the analysis of each mode
        Dimension
    end

    methods
        function obj = SymmetricSystem(group, tolerance)
            if nargin == 0, return; end
            obj.Modes = nuga.symmetry.ModeDecomposition.of(group);
            obj.Tolerance = tolerance;
            obj.Analysis = cellfun(@(m) m.analysis(), obj.Modes.Modes, 'UniformOutput', false);
            obj.Dimension = obj.Modes.Group.Dimension;
        end

        function parts = splitCovariance(obj, P, name)
            %SPLITCOVARIANCE The covariance of the coordinates of each mode.
            G = nuga.filtering.Support;
            count = numel(obj.Analysis);
            parts = cell(1, count); total = 0; unknown = 0;
            for i = 1:count
                U = obj.Analysis{i}; mode = obj.Modes.Modes{i};
                k = 1 + (mode.Type > 1);   % a complex coordinate stands for two real ones
                root = cellfun(@(u) u * P.Root, U, 'UniformOutput', false);
                lost = zeros(mode.BlockSize, 0);
                if ~P.IsFinite
                    seen = cellfun(@(u) u * P.Unknown, U, 'UniformOutput', false);
                    [W, s] = G.thinSvd([seen{:}]);
                    r = sum(s > 1e-10 * max(G.rowNorms(P.Unknown)));
                    % The length of the directions keeps the constant of the likelihood.
                    lost = W(:, 1:r) .* (s(1:r).' / sqrt(k * numel(U)));
                    unknown = unknown + r * k * numel(U);
                end
                parts{i} = nuga.filtering.Covariance([root{:}] / sqrt(k * numel(U)), lost).map(eye(mode.BlockSize));
                total = total + mode.operator(parts{i}.Root * parts{i}.Root');
            end
            full = P.Root * P.Root';
            if G.largest(total - full) > obj.Tolerance * G.largest(full) || unknown ~= size(P.Unknown, 2)
                error('nuga:ValueError', 'The covariance of the %s does not have the symmetry. See nuga.filtering.CovarianceSymmetry.average.', name);
            end
        end

        function blocks = splitMatrix(obj, A, name)
            %SPLITMATRIX The transfer blocks of a matrix that commutes with the group.
            if ~isequal(size(A), obj.Dimension * [1 1]), error('nuga:ValueError', '%s needs the size of the state.', name); end
            blocks = obj.Modes.blocks(A);
            if nuga.filtering.Support.largest(A - obj.Modes.operator(blocks)) > obj.Tolerance * nuga.filtering.Support.largest(A)
                error('nuga:ValueError', '%s does not commute with the group.', name);
            end
        end

        function m = splitMeasurement(obj, H, noise)
            %SPLITMEASUREMENT The part of a measurement for each mode, as a struct with the fields
            %     Turns    cell row with a cell row of matrices T for each repetition, so that y = T z has noise of variance 1
            %     Blocks   the matrix h of y = h x + v for each mode
            %     Rest     the matrix of the numbers that say nothing about the state
            %     Volume   a constant of the likelihood
            G = nuga.filtering.Support;
            W = nuga.filtering.Covariance.of(noise, size(H, 1)).whitening();
            white = W * H;
            obj.splitMatrix(white' * white, 'H'' inv(R) H');
            scale = norm(white);
            count = numel(obj.Analysis);
            m = struct('Turns', {cell(1, count)}, 'Blocks', {cell(1, count)}, 'Rest', [], 'Volume', 0);
            used = zeros(size(H, 1), 0);
            % Independent numbers with variance 1. The parts that belong to different repetitions are orthogonal.
            for i = 1:count
                U = obj.Analysis{i}; k = 1 + (obj.Modes.Modes{i}.Type > 1);
                [~, s, V] = G.thinSvd(white * U{1}');
                r = sum(s > 1e-10 * scale);
                s = s(1:r); V = V(:, 1:r);
                turns = cell(1, numel(U));
                for j = 1:numel(U)
                    axes = sqrt(k) * (white * U{j}' * (V ./ s.'));
                    used = [used, obj.columns(axes)]; %#ok<AGROW>
                    turns{j} = axes' * W;
                end
                m.Turns{i} = turns;
                m.Blocks{i} = s .* V' / sqrt(k);
            end
            Q = G.fullSvd(used);
            m.Rest = Q(:, size(used, 2) + 1:end)' * W;
            m.Volume = log(abs(det(W)));
        end

        function parts = splitVector(obj, x)
            %SPLITVECTOR The coordinates of each mode, one column for each repetition.
            parts = cellfun(@(U) reshape(vertcat(U{:}) * x, [], numel(U)), obj.Analysis, 'UniformOutput', false);
        end

        function x = joinVector(obj, parts)
            x = 0;
            for i = 1:numel(parts), U = obj.Analysis{i}; x = x + real(vertcat(U{:})' * parts{i}(:)); end
        end

        function P = joinCovariance(obj, parts)
            %JOINCOVARIANCE The covariance of the whole state from the one of each mode.
            root = zeros(obj.Dimension, 0); unknown = root;
            for i = 1:numel(parts)
                U = obj.Analysis{i};
                for j = 1:numel(U)
                    root = [root, obj.columns(U{j}' * parts{i}.Root)]; %#ok<AGROW>
                    unknown = [unknown, obj.columns(U{j}' * parts{i}.Unknown)]; %#ok<AGROW>
                end
            end
            P = nuga.filtering.Covariance(root, unknown);
        end
    end

    methods (Static, Hidden)
        function C = columns(A)
            %COLUMNS The real columns that span the values real(A z) of all complex vectors z.
            if isreal(A), C = A; else, C = [real(A), -imag(A)]; end
        end
    end
end
