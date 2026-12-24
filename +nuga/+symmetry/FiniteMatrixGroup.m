classdef FiniteMatrixGroup < nuga.symmetry.SymmetryGroup
    %FINITEMATRIXGROUP A finite group of orthogonal matrices, generated from a few of them.
    %   g = nuga.symmetry.FiniteMatrixGroup(name, {X1, X2, ...}) multiplies the generators until no
    %   new element appears. Products are identified after rounding to nine decimals.
    %   FiniteMatrixGroup(name, generators, maxOrder) stops with an error above maxOrder elements
    %   (default 20000).
    %
    %     g.Elements                  D x D x Order array of all elements
    %     g.Order                     number of elements
    %     g.average(A)                mean of g*A*g'
    %     g.characterPrediction()     mean of trace(g)^2, the dimension of the commutant
    %
    %   See also nuga.symmetry.SymmetryGroup, nuga.symmetry.Groups.

    properties (SetAccess = private)
        Elements        % D x D x Order array
    end

    properties (Dependent)
        Order           % number of elements
    end

    methods
        function obj = FiniteMatrixGroup(name, generators, maxOrder)
            %FINITEMATRIXGROUP FiniteMatrixGroup(name, generators, maxOrder).
            if nargin < 3, maxOrder = 20000; end
            if isempty(generators)
                error('nuga:ValueError', 'At least one generator is required.');
            end
            obj.Name = name;
            obj.Generators = reshape(cellfun(@double, generators, 'UniformOutput', false), 1, []);
            D = size(obj.Generators{1}, 1);
            obj.Dimension = D;
            % Breadth first, one generation at a time. A row of "known" is one element.
            known = reshape(eye(D), 1, []);
            keys = known;
            newest = known;
            while ~isempty(newest)
                pages = reshape(newest.', D, []);
                products = cellfun(@(X) reshape(X * pages, D * D, []).', obj.Generators, 'UniformOutput', false);
                products = vertcat(products{:});
                rounded = round(products * 1e9) / 1e9 + 0.0;        % + 0.0 turns -0 into 0
                [rounded, first] = unique(rounded, 'rows');
                isNew = ~ismember(rounded, keys, 'rows');
                newest = products(first(isNew), :);
                keys = [keys; rounded(isNew, :)]; %#ok<AGROW>
                known = [known; newest]; %#ok<AGROW>
                if size(known, 1) > maxOrder
                    error('nuga:ValueError', 'The group ''%s'' has more than %d elements.', name, maxOrder);
                end
            end
            obj.Elements = reshape(known.', D, D, []);
        end

        function n = get.Order(obj), n = size(obj.Elements, 3); end

        function P = average(obj, A)
            %AVERAGE Mean of g*A*g' over the group, for each page of A.
            A = double(A);
            D = obj.Dimension;
            m = obj.Order;
            K = size(A, 3);
            P = zeros(size(A));
            if K <= m
                % The sum of (g*A)*g' over g is one product of two D x (D*m) matrices.
                stacked = reshape(permute(obj.Elements, [1, 3, 2]), D * m, D);
                wide = reshape(obj.Elements, D, D * m);
                for k = 1:K
                    left = reshape(permute(reshape(stacked * A(:, :, k), D, m, D), [1, 3, 2]), D, D * m);
                    P(:, :, k) = left * wide.';
                end
            else
                for i = 1:m
                    P = P + nuga.symmetry.Kernels.pageMultiply(obj.Elements(:, :, i), A, obj.Elements(:, :, i).');
                end
            end
            P = P / m;
        end

        function d = characterPrediction(obj)
            %CHARACTERPREDICTION Mean of trace(g)^2, which equals the dimension of the commutant.
            D = obj.Dimension;
            traces = sum(reshape(obj.Elements, D * D, []) .* reshape(eye(D), [], 1), 1);
            d = mean(traces .^ 2);
        end
    end
end
