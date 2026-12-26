classdef ModeDecomposition
    %MODEDECOMPOSITION The modes of any symmetry group, computed numerically (Theorem 1).
    %   d = nuga.symmetry.ModeDecomposition(group)
    %     d.Modes            cell row of nuga.symmetry.Mode
    %     d.Group            the group
    %     d.Dimension        the dimension of the operator class, the sum of m^2 * type
    %     d.Components       the terms of Theorem 1, for nuga.symmetry.Commutant.schurPrediction
    %     d.blocks(A)        cell row with the transfer block of each mode, for the nearest operator of the class
    %     d.operator(blocks) the operator of the class with these blocks
    %     d.defect(A)        the largest entry of A minus its nearest operator of the class, relative to the largest entry of A
    %
    %   A mode is one kind of irreducible piece of the space with all its copies. The bases of the copies are chosen so that the
    %   group acts by the same matrix on each of them. An operator that commutes with the group is then one small matrix for each
    %   mode, with real, complex or quaternion entries.
    %
    %   It works for every nuga.symmetry.SymmetryGroup, also for your own nuga.symmetry.FiniteMatrixGroup. The order of the modes
    %   depends only on the group: small pieces first, and pieces on which the generators have large traces first. The bases inside
    %   a mode are not unique.
    %
    %   Example
    %     d = nuga.symmetry.ModeDecomposition(nuga.symmetry.Groups.cyclicChannelShift(3));
    %     cellfun(@(m) m.IrrepDimension, d.Modes)      % 1 2
    %
    %   See also nuga.symmetry.Mode, nuga.symmetry.Commutant, nuga.filtering.SymmetricKalmanFilter.

    properties (SetAccess = private)
        Group
        Modes = {}
    end

    properties (Dependent)
        Dimension
        Components
    end

    methods
        function obj = ModeDecomposition(group)
            %MODEDECOMPOSITION ModeDecomposition(group).
            if nargin == 0, return; end
            obj.Group = group;
            n = group.Dimension;
            number = 0;
            % The eigenspaces of a random symmetric operator of the class are irreducible, because equal eigenvalues are unlikely.
            cuts = []; gap = -1; V = eye(n);
            for i = 1:4
                A = obj.scattered(n, number); number = number + 1;
                [W, values] = obj.eigenvectors(group.average(A + A.'));
                steps = diff(values);
                c = find(steps > 1e-9 * max([1; abs(values)]));
                g = min([Inf; steps(c)]);
                if i == 1 || numel(c) > numel(cuts) || numel(c) == numel(cuts) && g > gap, cuts = c; gap = g; V = W; end
            end
            % The same operator with the eigenvalues 0, 1, 2, ... has larger gaps, and so more accurate eigenspaces.
            labels = zeros(1, n);
            labels(cuts + 1) = 1;
            labels = cumsum(labels);
            V = obj.eigenvectors(group.average((V .* labels) * V.'));
            left = arrayfun(@(k) V(:, labels == k), 0:numel(cuts), 'UniformOutput', false);
            tests = cell(1, 3);
            for i = 1:3, tests{i} = group.average(obj.scattered(n, number)); number = number + 1; end
            while ~isempty(left)
                first = left{1};
                copies = {first}; rest = {};
                for i = 2:numel(left)
                    W = left{i};
                    link = 0;
                    if isequal(size(W), size(first))
                        for k = 1:3
                            other = W.' * tests{k} * first;
                            if norm(other, 'fro') > norm(link, 'fro'), link = other; end
                        end
                    end
                    if norm(link) > 1e-6
                        % A map between irreducible pieces that commutes with the group is a multiple of an orthogonal matrix.
                        [P, ~, Q] = svd(link);
                        copies{end + 1} = W * (P * Q.'); %#ok<AGROW>
                    else
                        rest{end + 1} = W; %#ok<AGROW>
                    end
                end
                left = rest;
                obj.Modes{end + 1} = obj.create(copies, tests);
            end
            obj.Modes = obj.sorted();
            link = max(cellfun(@(g) max(max(abs(tests{1} * g - g * tests{1}))), group.Generators));
            if obj.defect(tests{1}) > 1e-9 || link > 1e-9
                error('nuga:ValueError', 'The modes could not be separated. The average of the group does not fit its generators.');
            end
        end

        function d = get.Dimension(obj), d = nuga.symmetry.Commutant.schurPrediction(obj.Components); end
        function c = get.Components(obj)
            c = cellfun(@(m) m.component(), obj.Modes, 'UniformOutput', false);
            c = [c{:}];
        end

        function B = blocks(obj, A)
            %BLOCKS The transfer block of each mode, for the nearest operator of the class.
            B = cellfun(@(m) m.block(A), obj.Modes, 'UniformOutput', false);
        end

        function A = operator(obj, blocks)
            %OPERATOR The operator of the class with these transfer blocks.
            A = 0;
            for i = 1:numel(blocks), A = A + obj.Modes{i}.operator(blocks{i}); end
        end

        function d = defect(obj, A)
            %DEFECT The largest entry of A minus its nearest operator of the class, relative to the largest entry of A.
            s = max([0; abs(A(:))]);
            d = 0;
            if s > 0, d = max(max(abs(A - obj.operator(obj.blocks(A))))) / s; end
        end
    end

    methods (Static, Hidden)
        function d = of(group)
            %OF The modes of a group, or the argument itself if it is a decomposition.
            d = group;
            if ~isa(d, 'nuga.symmetry.ModeDecomposition'), d = nuga.symmetry.ModeDecomposition(group); end
        end

        function A = scattered(n, number)
            %SCATTERED Numbers between -1 and 1 without a pattern, always the same ones.
            x = sin((1:n * n) * 12.9898 + number * 78.233) * 43758.5453;
            A = reshape(2 * (x - floor(x)) - 1, n, n);
        end

        function [V, values] = eigenvectors(A)
            [V, L] = eig(0.5 * (A + A.'));
            [values, order] = sort(diag(L));
            V = V(:, order);
        end
    end

    methods (Access = private)
        function m = create(obj, copies, tests)
            %CREATE The mode of some copies, with bases that show its complex or quaternion structure.
            first = copies{1};
            d = size(first, 2);
            units = {};
            for k = 1:3
                X = first.' * (tests{k} - tests{k}.') * first;
                for i = 1:numel(units), X = X - units{i} * (sum(sum(units{i} .* X)) / d); end
                s = norm(X, 'fro') / sqrt(d);
                if s > 1e-6, units{end + 1} = X / s; end %#ok<AGROW>
            end
            type = 1;
            turn = eye(d);
            if ~isempty(units)
                I = units{1};
                if numel(units) == 1
                    type = 2;
                    % The sign of I: the first generator that turns the piece turns it from v to Iv.
                    angles = cellfun(@(g) sum(sum(I .* (first.' * g * first))), obj.Group.Generators);
                    k = find(abs(angles) > 1e-9 * d, 1);
                    if ~isempty(k) && angles(k) < 0, I = -I; end
                    family = {eye(d), I};
                else
                    type = 4;
                    family = {eye(d), I, units{2}, I * units{2}};
                end
                turn = zeros(d, 0);
                while size(turn, 2) < d
                    left = eye(d) - turn * turn.';
                    [~, k] = max(diag(left));
                    v = left(:, k) / norm(left(:, k));
                    for i = 1:numel(family), turn(:, end + 1) = family{i} * v; end
                end
            end
            basis = zeros(size(first, 1), numel(copies), d);
            for i = 1:numel(copies), basis(:, i, :) = reshape(copies{i} * turn, [], 1, d); end
            m = nuga.symmetry.Mode(type, basis);
        end

        function modes = sorted(obj)
            %SORTED The modes in an order that depends only on the group.
            G = obj.Group.Generators;
            keys = zeros(numel(obj.Modes), 1 + 2 * numel(G));
            for k = 1:numel(obj.Modes)
                m = obj.Modes{k};
                E = reshape(m.Basis(:, 1, :), [], m.IrrepDimension);
                traces = cellfun(@(g) -sum(sum(E .* (g * E))), G);
                turns = zeros(1, numel(G));
                if m.Type == 2, turns = cellfun(@(g) -sum(sum(E(:, 2:2:end) .* (g * E(:, 1:2:end)))), G); end
                keys(k, :) = [m.IrrepDimension, round([traces, turns] * 1e6) / 1e6];
            end
            [~, order] = sortrows(keys);
            modes = obj.Modes(order);
        end
    end
end
