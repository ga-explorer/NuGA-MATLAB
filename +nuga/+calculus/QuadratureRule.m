classdef QuadratureRule
    %QUADRATURERULE Points and weights of an integral over a box or a simplex.
    %   The box is [0, 1]^m, and the simplex has the points with u_i >= 0 and sum(u) <= 1. All weights are positive.
    %
    %     QuadratureRule.gaussLegendre(n)     [0, 1], exact for polynomials up to the degree 2 n - 1
    %     QuadratureRule.periodic(n)          equal distances, for a function whose period is the interval
    %     QuadratureRule.simplex(m, n)        n^m nodes, exact for polynomials up to the total degree 2 n - m
    %     QuadratureRule.product(rules)       the rule on the product of the domains of a cell array of rules
    %
    %   Example
    %     r = nuga.calculus.QuadratureRule.gaussLegendre(5);
    %     r.Weights * r.Nodes.' .^ 9      % 0.1
    %
    %   See also nuga.calculus.IntegrationDomain.

    properties (SetAccess = private)
        Nodes           % m x N, one node in each column
        Weights         % 1 x N
    end

    properties (Dependent)
        Dimension       % the number m of coordinates
        Count           % the number N of nodes
    end

    methods
        function obj = QuadratureRule(nodes, weights)
            %QUADRATURERULE QuadratureRule(nodes, weights).
            if nargin == 0, return; end
            if ~ismatrix(nodes) || size(nodes, 2) ~= numel(weights)
                error('nuga:ValueError', 'Expected a matrix with one node in each column, and one weight for each node.');
            end
            obj.Nodes = double(nodes);
            obj.Weights = reshape(double(weights), 1, []);
        end

        function m = get.Dimension(obj), m = size(obj.Nodes, 1); end
        function n = get.Count(obj), n = size(obj.Nodes, 2); end
    end

    methods (Static)
        function r = gaussLegendre(count)
            %GAUSSLEGENDRE The rule of Gauss and Legendre on [0, 1].
            if ~(count >= 1 && count <= 1000 && count == fix(count))
                error('nuga:ValueError', 'The number of nodes must be between 1 and 1000.');
            end
            i = 0:fix((count + 1) / 2) - 1;
            x = cos(pi * (i + 0.75) / (count + 0.5));
            for step = 1:100
                [p, d] = nuga.calculus.QuadratureRule.legendre(count, x);
                x = x - p ./ d;
                if all(abs(p ./ d) <= 1e-15), break; end
            end
            if mod(count, 2) == 1, x(end) = 0.0; end
            [~, d] = nuga.calculus.QuadratureRule.legendre(count, x);
            w = 1 ./ ((1 - x .^ 2) .* d .^ 2);
            nodes = zeros(1, count);
            weights = nodes;
            nodes(i + 1) = 0.5 * (1 - x);
            nodes(count - i) = 0.5 * (1 + x);
            weights([i + 1, count - i]) = [w, w];
            r = nuga.calculus.QuadratureRule(nodes, weights);
        end

        function r = periodic(count)
            %PERIODIC Equal weights at equal distances, for a function whose period is the interval.
            %   It is exact for trigonometric polynomials up to the degree count - 1, and it converges faster than any power for a
            %   smooth function.
            if ~(count >= 1 && count == fix(count))
                error('nuga:ValueError', 'The rule needs at least one node.');
            end
            r = nuga.calculus.QuadratureRule(((0:count - 1) + 0.5) / count, ones(1, count) / count);
        end

        function r = simplex(dimension, count)
            %SIMPLEX A rule with count^dimension nodes on the simplex.
            %   It is the Gauss rule of a box that is mapped to the simplex, so the nodes are not symmetric in the corners.
            if dimension < 1
                error('nuga:ValueError', 'A simplex needs at least one dimension.');
            end
            box = nuga.calculus.QuadratureRule.product(repmat({nuga.calculus.QuadratureRule.gaussLegendre(count)}, 1, dimension));
            nodes = box.Nodes;
            weights = box.Weights;
            rest = ones(1, box.Count);
            for i = 1:dimension
                nodes(i, :) = rest .* box.Nodes(i, :);
                weights = weights .* rest;
                rest = rest .* (1 - box.Nodes(i, :));
            end
            r = nuga.calculus.QuadratureRule(nodes, weights);
        end

        function r = product(rules)
            %PRODUCT The rule on the product of the domains. The first coordinate changes slowest.
            nodes = zeros(0, 1);
            weights = 1;
            for k = 1:numel(rules)
                n = rules{k}.Count;
                nodes = [kron(nodes, ones(1, n)); repmat(rules{k}.Nodes, 1, size(nodes, 2))];
                weights = kron(weights, rules{k}.Weights);
            end
            r = nuga.calculus.QuadratureRule(nodes, weights);
        end
    end

    methods (Static, Access = private)
        function [p, d] = legendre(n, x)
            %LEGENDRE The Legendre polynomial of degree n and its derivative.
            a = ones(size(x));
            p = x;
            for k = 2:n
                next = ((2 * k - 1) * x .* p - (k - 1) * a) / k;
                a = p;
                p = next;
            end
            d = n * (x .* p - a) ./ (x .* x - 1);
        end
    end
end
