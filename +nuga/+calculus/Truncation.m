classdef Truncation
    %TRUNCATION The rules for multiplying truncated power series.
    %   A jet stores a value and some of its derivatives as the coefficients of a truncated series. A Truncation lists
    %   the coefficients that exist and says which pairs of them contribute to each coefficient of a product.
    %
    %     Truncation.taylor(m)        one direction, all orders up to m
    %     Truncation.directions(p)    first derivatives along p directions, which share the computation of the value
    %     Truncation.multilinear(r)   the mixed derivative along r different directions, such as the second differential;
    %                                 the coefficient k + 1 belongs to the directions in the bit mask k
    %     Truncation.product(a, b)    a series in the variables of b whose coefficients are series in the variables of a.
    %                                 A derivative of a function that contains a derivative needs it
    %
    %   Coefficient 1 is the value. The pairs are three columns [i, j, k]: coefficient i times coefficient j
    %   contributes to coefficient k. They are sorted by k, and a product never needs a later coefficient.
    %
    %   See also nuga.calculus.ScalarJet, nuga.calculus.MultivectorJet.

    properties (SetAccess = private)
        Kind        % 'taylor', 'directions', 'multilinear' or 'product'
        Count       % the order, the number of directions, or the size of a product
        Degrees     % 1 x K total degree of each coefficient
        Pairs       % P x 3 matrix of the index triples [i, j, k]
        Factors     % 1 x K: derivative k is Factors(k + 1) times coefficient k + 1
        Outer = []  % the two factors of a product, or []
        Inner = []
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
            if tf && ~isempty(a.Outer), tf = a.Inner == b.Inner && a.Outer == b.Outer; end
        end

        function tf = ne(a, b)
            %NE The negation of a == b.
            tf = ~eq(a, b);
        end

        function stride = strideIn(obj, other)
            %STRIDEIN The distance in other between the coefficients of this truncation.
            %   It is 1 for the same truncation, and 0 if other is not a product that begins with this truncation.
            stride = 1;
            while other ~= obj
                if isempty(other.Outer)
                    stride = 0;
                    return;
                end
                stride = stride * other.Inner.Size;
                other = other.Outer;
            end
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

        function t = product(outer, inner)
            %PRODUCT A series in the variables of inner, whose coefficients are series in the variables of outer.
            %   The coefficient (i - 1) inner.Size + j belongs to coefficient i of the outer and j of the inner series.
            m = inner.Size;
            if outer.Size * m > 2 ^ 14
                error('nuga:ValueError', 'The nested derivatives need too many coefficients.');
            end
            [q, p] = ndgrid(1:size(inner.Pairs, 1), 1:size(outer.Pairs, 1));
            pairs = sortrows((outer.Pairs(p(:), :) - 1) * m + inner.Pairs(q(:), :), 3);
            t = nuga.calculus.Truncation.create('product', outer.Size * m, reshape(inner.Degrees.' + outer.Degrees, 1, []), pairs, ...
                reshape(inner.Factors.' * outer.Factors, 1, []));
            t.Outer = outer;
            t.Inner = inner;
        end

        function t = common(a, b)
            %COMMON The larger of two truncations, which must begin with the smaller one.
            if b.strideIn(a)
                t = a;
            elseif a.strideIn(b)
                t = b;
            else
                error('nuga:ValueError', 'The jets have different truncations.');
            end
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
