classdef Truncation
    %TRUNCATION The rules for multiplying truncated power series.
    %   A jet stores a value and some of its derivatives as the coefficients of a truncated series. A Truncation lists
    %   the coefficients that exist and says which pairs of them contribute to each coefficient of a product.
    %
    %     Truncation.taylor(m)        one direction, all orders up to m
    %     Truncation.directions(p)    first derivatives along p directions, which share the computation of the value
    %     Truncation.multilinear(r)   the mixed derivative along r different directions, such as the second differential;
    %                                 the coefficient k + 1 belongs to the directions in the bit mask k
    %
    %   Coefficient 1 is the value. The pairs are three columns [i, j, k]: coefficient i times coefficient j
    %   contributes to coefficient k. They are sorted by k, and a product never needs a later coefficient.
    %
    %   See also nuga.calculus.ScalarJet, nuga.calculus.MultivectorJet.

    properties (SetAccess = private)
        Kind        % 'taylor', 'directions' or 'multilinear'
        Count       % the order, or the number of directions
        Degrees     % 1 x K total degree of each coefficient
        Pairs       % P x 3 matrix of the index triples [i, j, k]
        Factors     % 1 x K: derivative k is Factors(k + 1) times coefficient k + 1
    end

    properties (Dependent)
        Size        % number K of coefficients, with the value
        Order       % highest total degree
    end

    methods
        function k = get.Size(obj), k = numel(obj.Degrees); end
        function m = get.Order(obj), m = max(obj.Degrees); end

        function tf = eq(a, b)
            %EQ True for the same rule.
            tf = strcmp(a.Kind, b.Kind) && a.Count == b.Count;
        end

        function tf = ne(a, b)
            %NE The negation of a == b.
            tf = ~eq(a, b);
        end
    end

    methods (Static)
        function t = taylor(order)
            %TAYLOR Coefficients of 1, t, t^2, ..., t^order.
            nuga.calculus.Truncation.check(order, 'order');
            [j, i] = find(triu(ones(order + 1)));       % j is the row, i the column of the upper triangle
            k = i;
            t = nuga.calculus.Truncation.create('taylor', order, 0:order, [j, k - j + 1, k], factorial(0:order));
        end

        function t = directions(count)
            %DIRECTIONS Coefficients of 1, t_1, ..., t_count, where every product t_i t_j is zero.
            nuga.calculus.Truncation.check(count, 'number of directions');
            k = (2:count + 1).';
            one = ones(count, 1);
            pairs = [1, 1, 1; reshape([one, k, k, k, one, k].', 3, []).'];
            t = nuga.calculus.Truncation.create('directions', count, [0, ones(1, count)], pairs, ones(1, count + 1));
        end

        function t = multilinear(count)
            %MULTILINEAR Coefficients of every product of different t_1, ..., t_count, where t_i^2 = 0.
            if ~(count >= 0 && count <= 12)
                error('nuga:ValueError', 'The number of directions must be between 0 and 12.');
            end
            masks = 0:2 ^ count - 1;
            [i, k] = ndgrid(masks, masks);
            keep = bitand(i, k) == i;
            i = i(keep);
            k = k(keep);
            degrees = zeros(1, numel(masks));
            for bit = 1:count, degrees = degrees + bitget(masks, bit); end
            t = nuga.calculus.Truncation.create('multilinear', count, degrees, ...
                [i(:), k(:) - i(:), k(:)] + 1, ones(1, numel(masks)));
        end
    end

    methods (Static, Access = private)
        function t = create(kind, count, degrees, pairs, factors)
            %CREATE Fill the properties.
            t = nuga.calculus.Truncation();
            t.Kind = kind;
            t.Count = count;
            t.Degrees = degrees;
            t.Pairs = pairs;
            t.Factors = factors;
        end

        function check(n, name)
            %CHECK Error for a negative count.
            if ~(n >= 0 && n == fix(n))
                error('nuga:ValueError', 'The %s must be a whole number that is not negative.', name);
            end
        end
    end
end
