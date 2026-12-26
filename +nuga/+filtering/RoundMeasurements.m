classdef RoundMeasurements
    %ROUNDMEASUREMENTS The ready measurements for a round object.
    %   m = nuga.filtering.RoundMeasurements(states)        states is a nuga.filtering.RoundStates
    %
    %     points round
    %
    %   See also nuga.filtering.RoundFilter.

    properties (SetAccess = private)
        States
    end

    methods
        function obj = RoundMeasurements(states)
            if nargin > 0, obj.States = states; end
        end

        function m = round(obj, measured)
            %ROUND A measured round object, a nuga.filtering.Gaussian. The orientation of its direction does not count.
            s = obj.States.Directions;
            if isempty(s), m = nuga.filtering.StateMeasurement(@(x) x, measured); return; end
            blade = measured.Mean.Direction;
            m = nuga.filtering.StateMeasurement(@(x) nuga.filtering.RoundMeasurements.aligned(s, x, blade), measured);
        end

        function m = points(obj, points, variance)
            %POINTS Measured points of the object, one in each column.
            %   variance is the variance of the error of a point along every unit direction. The numbers of a point are its distance
            %   from the plane and the difference of its distance from the centre and the radius. The place of the point along the
            %   object is not used. There is no unscented update for circles.
            s = obj.States; c = s.N - s.DirectionDimension;
            P = nuga.filtering.ObjectNumbers.columns(points, s.N);
            m = nuga.filtering.StateMeasurement(@(x) nuga.filtering.RoundMeasurements.predicted(s, x, P), zeros((c + 1) * size(P, 2), 1), variance, ...
                'NeedsRates', c > 0, 'GroupSize', c + 1);
        end
    end

    methods (Static, Hidden)
        function x = aligned(s, x, blade), x.Direction = s.aligned(x.Direction, blade); end

        function y = predicted(s, x, P)
            [x, rates] = s.readRates(x);
            [Q, V] = s.frame(x);
            d = P - x.Center;
            inside = Q.' * d; outside = V.' * d;
            size_ = sqrt(sum(inside .^ 2, 1));
            if any(size_ == 0), error('nuga:ValueError', 'A point at the centre has no direction to the object.'); end
            y = [outside; size_ - x.Radius];
            if isempty(rates), y = y(:); return; end
            c = size(V, 2); turn = s.directionRange();
            H = zeros(numel(y), s.Dimension);
            for i = 1:size(P, 2)
                rows = (c + 1) * (i - 1) + (1:c); last = (c + 1) * i; u = inside(:, i) / size_(i);
                H(rows, 1:s.N) = -V.'; H(last, 1:s.N) = -(Q * u).';
                H(rows, turn) = -kron(eye(c), inside(:, i).'); H(last, turn) = kron(outside(:, i), u).';
                H(last, end) = -x.Radius;
            end
            y = nuga.filtering.NumbersWithRates(y(:), H * rates);
        end
    end
end
