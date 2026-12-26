classdef Tangent
    %TANGENT Common part of the vectors, bivectors, blades and similitudes with first derivatives.
    %   A tangent holds an object of the library (Value) and its rates along one or more directions. Its methods have the names
    %   of the methods of the objects. The value always comes from the library, and the rates follow from exact rules. A plain
    %   object next to a tangent counts as a constant.
    %
    %   See also nuga.calculus.VectorTangent, nuga.calculus.BivectorTangent, nuga.calculus.SubspaceTangent,
    %   nuga.calculus.SimilitudeTangent, nuga.calculus.SpaceOperators.

    properties (Constant, Hidden)
        COMPATIBILITY = 1e-8   % a residual above this part of its terms means that rates break a condition of an operation
    end

    methods
        function t = constant(like, x)
            %CONSTANT like.constant(x): a vector, bivector, blade or similitude as a tangent with zero rates.
            p = like.DirectionCount;
            if isa(x, 'nuga.calculus.Tangent')
                if x.DirectionCount ~= p
                    error('nuga:ValueError', 'The operands have rates for different numbers of directions.');
                end
                if ~nuga.calculus.Tangent.sameMetric(x.Space, like.Space)
                    error('nuga:ValueError', 'The operands belong to spaces with different metrics.');
                end
                t = x;
            elseif isnumeric(x)
                t = nuga.calculus.VectorTangent(like.Space, x, zeros(numel(x), p));
            else
                if ~nuga.calculus.Tangent.sameMetric(x.BaseSpace, like.Space)
                    error('nuga:ValueError', 'The operands belong to spaces with different metrics.');
                end
                n = like.Space.Dimensions;
                if isa(x, 'nuga.GrassmannSubspace')
                    t = nuga.calculus.SubspaceTangent(x, zeros(1, p), zeros(n, x.Grade, p));
                elseif isa(x, 'nuga.GrassmannSimilitude')
                    t = nuga.calculus.SimilitudeTangent(x, zeros(1, p), zeros(n, n, p));
                else
                    t = nuga.calculus.BivectorTangent(x, zeros(n, n, p));
                end
            end
        end
    end

    methods (Static, Hidden)
        function [x, y] = pair(x, y)
            %PAIR Both operands as tangents.
            if isa(x, 'nuga.calculus.Tangent'), y = x.constant(y); else, x = y.constant(x); end
        end

        function [v, d] = split(s, p)
            %SPLIT The value of a number and its rates along p directions.
            if isa(s, 'nuga.calculus.ScalarJet')
                v = s.Value;
                d = s.Coefficients(2:end);
                if numel(d) ~= p
                    error('nuga:ValueError', 'The scalar has rates for a different number of directions.');
                end
            elseif isnumeric(s) && isscalar(s)
                v = double(s);
                d = zeros(1, p);
            else
                error('nuga:ValueError', 'Expected a number or a nuga.calculus.ScalarJet.');
            end
        end

        function s = jet(v, d), s = nuga.calculus.ScalarJet.fromRates(v, d); end

        function tf = sameMetric(a, b)
            %SAMEMETRIC True if two spaces have the same dimension and metric.
            tf = a.Dimensions == b.Dimensions && a.isSameMetric(b);
        end

        function tf = isFlat(space)
            %ISFLAT True if the metric is Euclidean.
            tf = isa(space, 'nuga.GrassmannSpace') || space.IsEuclidean;
        end

        function R = asPages(R)
            %ASPAGES Rates that are given as a cell array or as pages.
            if iscell(R)
                R = cellfun(@(r) nuga.calculus.Tangent.matrixOf(r), R, 'UniformOutput', false);
                R = cat(3, R{:});
            end
        end

        function m = matrixOf(b)
            %MATRIXOF The coefficient matrix of a bivector.
            if isnumeric(b), m = b; else, m = b.CoefficientsMatrix; end
        end

        function s = largest(varargin)
            %LARGEST The largest absolute value of all entries.
            s = max([0, cellfun(@(x) max([0; abs(x(:))]), varargin)]);
        end
    end
end
