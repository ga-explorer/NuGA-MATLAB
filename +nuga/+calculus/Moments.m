classdef Moments
    %MOMENTS The mass, the centroid and the second moments of a domain.
    %   Get one from nuga.calculus.IntegrationDomain.moments.
    %
    %     secondMomentAbout(p)    the matrix for another point than the centroid
    %     inertia(space, p)       the inertia as a nuga.forms.BilinearForm, in three Euclidean dimensions
    %
    %   See also nuga.calculus.IntegrationDomain.

    properties (SetAccess = private)
        Algebra         % the algebra of the points
        Mass            % the integral of the density: the length, area or volume if the density is 1
        Centroid        % the centre of mass, a vector of the algebra
        SecondMoment    % the integral of the density times (x - c) (x - c)' for the centroid c
    end

    methods
        function obj = Moments(algebra, total)
            %MOMENTS Moments(algebra, total) with the integral of the density times [x; 1] [x; 1]'.
            if nargin == 0, return; end
            obj.Algebra = algebra;
            obj.Mass = total(end, end);
            if abs(obj.Mass) <= 1e-14 * max(abs(total(:)))
                error('nuga:ValueError', 'The mass is zero, so there is no centroid.');
            end
            c = total(1:end - 1, end) / obj.Mass;
            S = total(1:end - 1, 1:end - 1) - obj.Mass * (c * c.');
            obj.Centroid = algebra.vector(c);
            obj.SecondMoment = 0.5 * (S + S.');
        end

        function S = secondMomentAbout(obj, point)
            %SECONDMOMENTABOUT The integral of the density times (x - p) (x - p)' for any point p.
            d = toVector(obj.Centroid - point, size(obj.SecondMoment, 1));
            S = obj.SecondMoment + obj.Mass * (d * d.');
        end

        function J = inertia(obj, space, point)
            %INERTIA The inertia J as a nuga.forms.BilinearForm of a Euclidean space with three dimensions.
            %   J.quadratic(w) / 2 is the energy of the rotation with the angular velocity w about the point, by default the centroid.
            if ~isequal(size(obj.SecondMoment), [3 3]) || ~isequal(obj.Algebra.metricMatrix(3), eye(3))
                error('nuga:ValueError', 'The inertia for an axis exists in three Euclidean dimensions. Use SecondMoment in other spaces.');
            end
            S = obj.SecondMoment;
            if nargin > 2 && ~isempty(point), S = obj.secondMomentAbout(point); end
            J = nuga.forms.BilinearForm(space, trace(S) * eye(3) - S);
        end
    end
end
