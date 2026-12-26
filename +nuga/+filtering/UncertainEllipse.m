classdef UncertainEllipse
    %UNCERTAINELLIPSE The ellipse of an uncertain phasor, with the errors of its shape and position.
    %   e = nuga.filtering.UncertainEllipse(z, covariance)
    %   e = nuga.filtering.UncertainEllipse(z, covariance, limit)
    %     SemiMajor, SemiMinor, MajorAxis, MinorAxis, Phase   the numbers a and b, the vectors u and v, and the angle p
    %     AxesCovariance                                      the covariance of [a; b]
    %     PhaseDeviation, DirectionDeviation                  the standard deviations of p and of the angle of u in the plane
    %     TiltDeviations                                      the largest standard deviations of the angles by which u and v leave
    %                                                         the plane. For n = 2 they are zero.
    %     HasAxes, HasPlane                                   see below
    %     normal() normalCovariance()                         for n = 3
    %     sense() senseProbability()                          for n = 2
    %
    %   real(z exp(i t)) runs for growing t through the ellipse a cos(t + p) u + b sin(t + p) v with a >= b and orthonormal vectors u and
    %   v, so the point turns from u to v. The covariance belongs to the 2n numbers [real(z); imag(z)]. The deviations are of first
    %   order in the errors, and angles are in radians. Some values are not defined for a circle or a line, and their deviations are
    %   infinite:
    %     For a circle, u and p are arbitrary. HasAxes is false if the semi-axes differ by less than limit standard deviations.
    %     For a line, the plane and the sense of the rotation are arbitrary. HasPlane is false if b is less than limit deviations.
    %   The limit is 3 if it is not given.
    %
    %   Example
    %     e = nuga.filtering.UncertainEllipse([1 + 0.2i; 0.1 - 0.6i], 1e-4);
    %     e.SemiMajor, e.sense()
    %
    %   See also nuga.symmetry.Polarization, nuga.filtering.PolyphaseEstimate.

    properties (SetAccess = private)
        Phasor
        Covariance
        SemiMajor
        SemiMinor
        MajorAxis
        MinorAxis
        Phase
        AxesCovariance
        PhaseDeviation = Inf
        DirectionDeviation = Inf
        TiltDeviations
        HasAxes
        HasPlane
    end

    properties (Access = private)
        Tilts
    end

    methods
        function obj = UncertainEllipse(phasor, covariance, limit)
            if nargin == 0, return; end
            if nargin < 3, limit = 3; end
            z = phasor(:);
            n = numel(z);
            if n < 2, error('nuga:ValueError', 'An ellipse needs at least two dimensions.'); end
            P = nuga.filtering.Covariance.of(covariance, 2 * n);
            if ~any(z), error('nuga:ValueError', 'The phasor is zero.'); end
            square = sum(z .^ 2);
            p = 0;
            if abs(square) > 1e-14 * sum(abs(z) .^ 2), p = 0.5 * angle(square); end
            w = z * exp(-1i * p);
            if max(real(w)) < -min(real(w))
                if p <= 0, p = p + pi; else, p = p - pi; end
                w = -w;
            end
            a = norm(real(w)); b = norm(imag(w));
            u = real(w) / a;
            if b > 1e-14 * a
                v = -imag(w) / b;
            else
                % Any direction will do for a line.
                [~, k] = min(abs(u));
                v = zeros(n, 1); v(k) = 1; b = 0;
            end
            v = v - (u.' * v) * u;
            v = v / norm(v);
            U = nuga.filtering.Support.fullSvd([u, v]);
            rest = U(:, 3:end).';
            if n == 3, rest = cross(u, v).'; end
            % The parts of dw = exp(-i p) dz along u, v and the normal directions, as functions of [real(dz); imag(dz)].
            c = cos(p); s = sin(p);
            re = @(x) [c * x, s * x];
            im = @(x) [-s * x, c * x];
            sizes = [re(u.'); -im(v.')];
            obj.Phasor = z; obj.Covariance = P;
            obj.SemiMajor = a; obj.SemiMinor = b; obj.MajorAxis = u; obj.MinorAxis = v; obj.Phase = p;
            obj.AxesCovariance = P.map(sizes);
            obj.HasAxes = a - b > limit * P.map(sizes(1, :) - sizes(2, :)).deviations();
            obj.HasPlane = b > limit * P.map(sizes(2, :)).deviations();
            across = re(v.'); along = im(u.');
            if obj.HasAxes
                obj.DirectionDeviation = P.map((a * across - b * along) / (a ^ 2 - b ^ 2)).deviations();
                obj.PhaseDeviation = P.map((a * along - b * across) / (a ^ 2 - b ^ 2)).deviations();
            end
            obj.Tilts = {re(rest) / a, []};
            obj.TiltDeviations = [0; 0];
            if obj.HasPlane, obj.Tilts{2} = -im(rest) / b; end
            if n > 2
                obj.TiltDeviations(1) = norm(P.map(obj.Tilts{1}).Root);
                obj.TiltDeviations(2) = Inf;
                if obj.HasPlane, obj.TiltDeviations(2) = norm(P.map(obj.Tilts{2}).Root); end
            end
        end

        function n = normal(obj)
            %NORMAL For n = 3, the unit vector around which the point turns counterclockwise.
            if numel(obj.Phasor) ~= 3, error('nuga:ValueError', 'A plane has one normal vector only in three dimensions.'); end
            n = cross(obj.MajorAxis, obj.MinorAxis);
        end

        function P = normalCovariance(obj)
            %NORMALCOVARIANCE The covariance of the normal vector, if the plane is defined.
            if numel(obj.Phasor) ~= 3 || ~obj.HasPlane, error('nuga:ValueError', 'The normal vector is not defined.'); end
            P = obj.Covariance.map(-obj.MajorAxis * obj.Tilts{1} - obj.MinorAxis * obj.Tilts{2});
        end

        function s = sense(obj)
            %SENSE For n = 2, +1 if the point turns counterclockwise and -1 if it turns clockwise.
            if numel(obj.Phasor) ~= 2
                error('nuga:ValueError', 'The sense of a rotation has a sign only in two dimensions. See normal and MinorAxis.');
            end
            s = -1;
            if det([obj.MajorAxis, obj.MinorAxis]) > 0, s = 1; end
        end

        function p = senseProbability(obj)
            %SENSEPROBABILITY For n = 2, the probability that sense is right.
            d = obj.AxesCovariance.deviations();
            if d(2) == 0, p = 0.5 * (1 + (obj.SemiMinor > 0)); else, p = 0.5 * erfc(-obj.SemiMinor / d(2) / sqrt(2)); end
        end
    end
end
