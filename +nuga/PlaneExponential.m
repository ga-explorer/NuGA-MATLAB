classdef PlaneExponential
    %PLANEEXPONENTIAL The exponential of a 2-blade generator in any metric.
    %   Port of nuga.bivectors.plane_exponential (C# Bivectors/PlaneExponential.cs).
    %   For a plane span(u, v) with metric Gram entries g11, g12, g22 and blade weight w,
    %   analyze classifies exp(L) as the identity, a product of two reflections (normals
    %   given as (u, v) coefficients N1u, N1v, N2u, N2v) or the closed form
    %   I + F1*L + F2*L^2 for (nearly) null planes.
    %
    %   Value class (Python frozen dataclass):
    %     p = nuga.PlaneExponential(kind, n1u, n1v, n2u, n2v, f1, f2)   (trailing values default to 0)
    %     p = nuga.PlaneExponential(kind, 'F1', f1, 'F2', f2)            (keyword form)
    %     p = nuga.PlaneExponential.analyze(g11, g12, g22, euclideanScale, metricEntryScale, weight)

    properties (Constant)
        % A plane whose larger metric eigenvalue is below this fraction of the scales is treated as null.
        NEAR_NULL_PLANE_RATIO = 1.0 / 32.0
    end

    properties (SetAccess = immutable)
        Kind = nuga.PlaneExponentialKind.IDENTITY   % which of the three forms holds
        N1u = 0.0   % first reflection normal: N1u*u + N1v*v
        N1v = 0.0
        N2u = 0.0   % second reflection normal: N2u*u + N2v*v
        N2v = 0.0
        F1 = 0.0    % closed form I + F1*L + F2*L^2
        F2 = 0.0
    end

    methods
        function obj = PlaneExponential(kind, varargin)
            %PLANEEXPONENTIAL Build from the kind and the values (positional or name-value).
            if nargin == 0
                return;
            end
            obj.Kind = nuga.PlaneExponentialKind(kind);
            names = {'N1u', 'N1v', 'N2u', 'N2v', 'F1', 'F2'};
            if ~isempty(varargin) && (ischar(varargin{1}) || isstring(varargin{1}))
                if mod(numel(varargin), 2) ~= 0
                    error('nuga:TypeError', 'Keyword arguments must be name-value pairs.');
                end
                values = zeros(1, 6);
                for k = 1:2:numel(varargin)
                    idx = find(strcmpi(names, char(varargin{k})), 1);
                    if isempty(idx)
                        error('nuga:TypeError', 'PlaneExponential has no field "%s".', char(varargin{k}));
                    end
                    values(idx) = double(varargin{k + 1});
                end
            else
                if numel(varargin) > 6
                    error('nuga:TypeError', 'PlaneExponential takes at most 7 positional arguments.');
                end
                values = zeros(1, 6);
                for k = 1:numel(varargin)
                    values(k) = double(varargin{k});
                end
            end
            obj.N1u = values(1);
            obj.N1v = values(2);
            obj.N2u = values(3);
            obj.N2v = values(4);
            obj.F1 = values(5);
            obj.F2 = values(6);
        end

        function tf = eq(a, b)
            %EQ Field-wise equality (dataclass __eq__).
            tf = isa(a, 'nuga.PlaneExponential') && isa(b, 'nuga.PlaneExponential') && ...
                a.Kind == b.Kind && a.N1u == b.N1u && a.N1v == b.N1v && a.N2u == b.N2u && ...
                a.N2v == b.N2v && a.F1 == b.F1 && a.F2 == b.F2;
        end

        function s = toString(obj)
            %TOSTRING Text form (Python dataclass repr).
            r = @nuga.PlaneExponential.pyFloatRepr;
            s = sprintf('PlaneExponential(kind=<PlaneExponentialKind.%s: %d>, n1u=%s, n1v=%s, n2u=%s, n2v=%s, f1=%s, f2=%s)', ...
                char(obj.Kind), int32(obj.Kind), r(obj.N1u), r(obj.N1v), r(obj.N2u), r(obj.N2v), r(obj.F1), r(obj.F2));
        end

        function disp(obj)
            %DISP One line of text, as NuGApy prints the object.
            fprintf('  %s\n', obj.toString());
        end
    end

    methods (Static)
        function r = analyze(g11, g12, g22, euclideanScale, metricEntryScale, weight)
            %ANALYZE Classify exp of the blade generator of a plane with Gram entries g11, g12, g22 and weight.
            %   euclideanScale is the Euclidean scale of the plane basis (identity when not positive);
            %   metricEntryScale the metric scale of the space. Raises nuga:ValueError for non-finite
            %   input and when the exponential overflows double precision.
            if ~all(isfinite([g11, g12, g22, weight]))
                error('nuga:ValueError', 'Bivector basis or weight is not finite.');
            end
            if weight == 0.0 || ~(euclideanScale > 0.0)
                r = nuga.PlaneExponential(nuga.PlaneExponentialKind.IDENTITY);
                return;
            end

            % The sign of det G tells a rotation (> 0) from a boost (< 0). lambdaP is the eigenvalue of
            % G with the larger magnitude.
            detG = nuga.kernels.Utils.determinant2x2Symmetric(g11, g22, g12);
            elliptic = detG > 0.0;
            meanG = 0.5 * (g11 + g22);
            radius = hypot(0.5 * (g11 - g22), g12);
            pivotFirst = meanG >= 0.0;
            if pivotFirst
                lambdaP = meanG + radius;
            else
                lambdaP = meanG - radius;
            end

            % (Nearly) null plane: no usable reflection normal, so use the closed form of the series.
            if ~(abs(lambdaP) > nuga.PlaneExponential.NEAR_NULL_PLANE_RATIO * metricEntryScale * euclideanScale)
                phi = abs(weight) * sqrt(abs(detG));
                if elliptic
                    f1 = nuga.kernels.Utils.sinc(phi);
                    half = nuga.kernels.Utils.sinc(0.5 * phi);
                else
                    f1 = nuga.kernels.Utils.sinhc(phi);
                    half = nuga.kernels.Utils.sinhc(0.5 * phi);
                end
                f2 = 0.5 * half * half;
                if ~isfinite(f1) || ~isfinite(f2)
                    error('nuga:ValueError', 'exp of the bivector overflows double precision.');
                end
                r = nuga.PlaneExponential(nuga.PlaneExponentialKind.CLOSED_FORM, 0.0, 0.0, 0.0, 0.0, f1, f2);
                return;
            end

            % Principal axes of G in the (u, v) coordinates: p belongs to lambdaP, q to the other one.
            theta = 0.5 * atan2(2.0 * g12, g11 - g22);
            s = sin(theta);
            c = cos(theta);
            if pivotFirst
                pu = c; pv = s; qu = -s; qv = c; orientation = 1.0;
            else
                pu = -s; pv = c; qu = c; qv = s; orientation = -1.0;
            end

            rP = sqrt(abs(lambdaP));
            if lambdaP > 0.0
                sigmaP = 1.0;
            else
                sigmaP = -1.0;
            end
            % A rotation by the angle phi is the product of two reflections whose normals are phi/2 apart;
            % they are placed symmetrically about p, at a quarter of the angle on each side.
            halfAngle = 0.25 * orientation * weight * sqrt(abs(detG));
            if elliptic
                ch = cos(halfAngle);
                sc = nuga.kernels.Utils.sinc(halfAngle);
            else
                ch = nuga.kernels.Utils.csCosh(halfAngle);   % +Inf on overflow, as cs_cosh
                sc = nuga.kernels.Utils.sinhc(halfAngle);
            end

            kappa = sigmaP * 0.25 * orientation * weight * rP * sc;
            headU = ch * pu / rP;
            headV = ch * pv / rP;
            n1u = headU - kappa * qu;
            n1v = headV - kappa * qv;
            n2u = headU + kappa * qu;
            n2v = headV + kappa * qv;
            if ~all(isfinite([n1u, n1v, n2u, n2v]))
                error('nuga:ValueError', 'exp of the bivector overflows double precision.');
            end
            r = nuga.PlaneExponential(nuga.PlaneExponentialKind.REFLECTION_PAIR, n1u, n1v, n2u, n2v);
        end
    end

    methods (Static, Hidden)
        function s = pyFloatRepr(x)
            %PYFLOATREPR Python repr(float): shortest round-trip digits, Python's notation rules.
            if isnan(x)
                s = 'nan';
                return;
            elseif isinf(x)
                if x > 0, s = 'inf'; else, s = '-inf'; end
                return;
            elseif x == 0.0
                if 1 / x < 0, s = '-0.0'; else, s = '0.0'; end
                return;
            end
            % The first precision that reads back as x gives the shortest digits.
            for p = 1:17
                e = sprintf('%.*e', p - 1, x);
                if str2double(e) == x
                    break;
                end
            end
            epos = find(e == 'e', 1);
            mantissa = e(1:epos - 1);
            expo = str2double(e(epos + 1:end));
            sgn = '';
            if mantissa(1) == '-'
                sgn = '-';
                mantissa = mantissa(2:end);
            end
            digits = mantissa(mantissa ~= '.');
            if expo >= -4 && expo < 16
                decimals = max(numel(digits) - 1 - expo, 0);
                s = sprintf('%.*f', decimals, x);
                if decimals == 0
                    s = [s, '.0'];
                end
            else
                mant = digits(1);
                if numel(digits) > 1
                    mant = [mant, '.', digits(2:end)];
                end
                if expo < 0
                    es = sprintf('-%02d', -expo);
                else
                    es = sprintf('+%02d', expo);
                end
                s = [sgn, mant, 'e', es];
            end
        end
    end
end
