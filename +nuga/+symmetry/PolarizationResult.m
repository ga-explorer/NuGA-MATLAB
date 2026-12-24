classdef PolarizationResult
    %POLARIZATIONRESULT Complex vectors split into two counter-rotating circles each.
    %   One object holds the splits of M vectors z = alpha * e_plus + beta * e_minus with the
    %   isotropic unit vectors e_plus = (p + i*q)/sqrt(2) and e_minus = (p - i*q)/sqrt(2) of an
    %   oriented orthonormal pair (p, q). The curves real(alpha * e_plus * exp(i*a)) and
    %   real(beta * e_minus * exp(i*a)) are circles that turn in opposite senses, and
    %   real(z * exp(i*a)) is an ellipse.
    %
    %   Objects are made by nuga.symmetry.Polarization.split and splitInPlane.
    %     r.PlusPhasor, r.MinusPhasor     the two components, n x M
    %     r.PlusRadius, r.MinusRadius     radii of the circles, 1 x M
    %     r.SemiMajor, r.SemiMinor        semi-axes of the ellipses, 1 x M
    %     r.Energy                        |alpha|^2 + |beta|^2, 1 x M
    %     r.evaluate(angle, sense)        points of the circles
    %     r.reconstruct()                 the sum of both components
    %
    %   See also nuga.symmetry.Polarization, nuga.symmetry.PolarizedHarmonicSpectrum.

    properties (SetAccess = private)
        Alpha                   % 1 x M coefficients of e_plus
        Beta                    % 1 x M coefficients of e_minus
        P                       % n x M first vectors of the oriented planes
        Q                       % n x M second vectors
        IsLinear                % 1 x M, true for an oscillation along a line
        OutOfPlaneResidual      % 1 x M norms of the parts outside the planes
    end

    properties (Dependent)
        PlusPhasor              % components alpha * e_plus; they turn from p to -q
        MinusPhasor             % components beta * e_minus; they turn from p to q
        PlusRadius              % radii |alpha| / sqrt(2)
        MinusRadius             % radii |beta| / sqrt(2)
        SemiMajor               % larger semi-axes of the ellipses
        SemiMinor               % smaller semi-axes
        Energy                  % |alpha|^2 + |beta|^2, equal to norm(z)^2 when the plane contains z
    end

    methods
        function obj = PolarizationResult(z, P, Q, isLinear)
            %POLARIZATIONRESULT Used by nuga.symmetry.Polarization.
            obj.P = P;
            obj.Q = Q;
            obj.Alpha = sum((P - 1i * Q) .* z, 1) / sqrt(2.0);
            obj.Beta = sum((P + 1i * Q) .* z, 1) / sqrt(2.0);
            obj.IsLinear = isLinear;
            obj.OutOfPlaneResidual = sqrt(sum(abs(z - obj.reconstruct()) .^ 2, 1));
        end

        function z = get.PlusPhasor(obj), z = obj.Alpha .* (obj.P + 1i * obj.Q) / sqrt(2.0); end
        function z = get.MinusPhasor(obj), z = obj.Beta .* (obj.P - 1i * obj.Q) / sqrt(2.0); end
        function r = get.PlusRadius(obj), r = abs(obj.Alpha) / sqrt(2.0); end
        function r = get.MinusRadius(obj), r = abs(obj.Beta) / sqrt(2.0); end
        function a = get.SemiMajor(obj), a = (abs(obj.Alpha) + abs(obj.Beta)) / sqrt(2.0); end
        function a = get.SemiMinor(obj), a = abs(abs(obj.Alpha) - abs(obj.Beta)) / sqrt(2.0); end
        function e = get.Energy(obj), e = abs(obj.Alpha) .^ 2 + abs(obj.Beta) .^ 2; end

        function x = evaluate(obj, angle, component)
            %EVALUATE Points real(component * exp(i*angle)) of the 'plus' or 'minus' circles.
            if strcmp(component, 'plus')
                z = obj.PlusPhasor;
            else
                z = obj.MinusPhasor;
            end
            x = real(z .* exp(1i * reshape(angle, 1, [])));
        end

        function z = reconstruct(obj)
            %RECONSTRUCT The sum of the two components.
            z = obj.PlusPhasor + obj.MinusPhasor;
        end
    end
end
