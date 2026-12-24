classdef CGaBladeComponents < handle
    %CGABLADECOMPONENTS Euclidean decomposition of a CGA blade: kind, weighted attitude or normal, centre, squared radius.
    %   Port of nuga.geometry.cga_components.CGaBladeComponents. The C# structs
    %   CanonicalCGaBladeComponents and WittCGaBladeComponents are identical apart from the
    %   type of their CGA space and every member is coordinate-free, so one implementation
    %   lives here and nuga.geometry.CanonicalCGaBladeComponents /
    %   nuga.geometry.WittCGaBladeComponents are thin subclasses.
    %
    %   c = nuga.geometry.CGaBladeComponents(cgaSpace, kind, subspaceBase, isAttitude, center, squaredRadius)
    %   c = nuga.geometry.CGaBladeComponents.roundFromAttitude(cgaSpace, attitude, center, squaredRadius)
    %
    %   kind is a nuga.geometry.CGaBladeKind; subspaceBase is a Euclidean blade holding the
    %   weighted attitude (isAttitude = true) or the weighted normal (isAttitude = false).
    %   Lists of points are returned as n x k matrices with the points as columns.

    properties (Constant)
        DefaultTolerance = 1e-12   % DEFAULT_TOLERANCE (Float64Utils.DefaultTolerance)
    end

    properties (Constant, Hidden)
        GoldenRatio = 1.6180339887498949
    end

    properties (SetAccess = protected)
        CgaSpace        % the CGA geometric space of the blade
        Kind            % nuga.geometry.CGaBladeKind
        Center          % Euclidean centre (n x 1)
        SquaredRadius   % squared radius (negative for imaginary rounds)
    end

    properties (SetAccess = protected, Hidden)
        SubspaceBase    % Python _subspace_base: the weighted attitude or normal blade
        IsAttitude      % Python _is_attitude: true when SubspaceBase is the attitude
    end

    properties (Dependent)
        EuclideanSpaceBase   % CgaSpace.EuclideanSpaceBase
        MinkowskiSpaceBase   % CgaSpace.MinkowskiSpaceBase
        Tolerances           % MinkowskiSpaceBase.Tolerances
        SignedRadius         % -sqrt(-r^2) for imaginary rounds, else sqrt(r^2)
        RealRadius           % sqrt(|r^2|)
        IsDirection          % Kind == DIRECTION
        IsFlat               % Kind == FLAT
        IsTangent            % Kind == TANGENT
        IsRound              % Kind == ROUND
        IsRealRound          % a round with r^2 >= 0
        IsImaginaryRound     % a round with r^2 < 0
    end

    % ================================================================ factories
    methods (Static)
        function c = directionFromAttitude(cgaSpace, subspaceBase)
            %DIRECTIONFROMATTITUDE Direction components from its weighted attitude.
            c = nuga.geometry.CGaBladeComponents.build('nuga.geometry.CGaBladeComponents', cgaSpace, ...
                nuga.geometry.CGaBladeKind.DIRECTION, subspaceBase, true, zeros(cgaSpace.EuclideanSpaceBase.Dimensions, 1), 0.0);
        end

        function c = directionFromNormal(cgaSpace, subspaceBase)
            %DIRECTIONFROMNORMAL Direction components from its weighted normal.
            c = nuga.geometry.CGaBladeComponents.build('nuga.geometry.CGaBladeComponents', cgaSpace, ...
                nuga.geometry.CGaBladeKind.DIRECTION, subspaceBase, false, zeros(cgaSpace.EuclideanSpaceBase.Dimensions, 1), 0.0);
        end

        function c = flatFromAttitude(cgaSpace, subspaceBase, center)
            %FLATFROMATTITUDE Flat components from its weighted attitude and a point.
            c = nuga.geometry.CGaBladeComponents.build('nuga.geometry.CGaBladeComponents', cgaSpace, ...
                nuga.geometry.CGaBladeKind.FLAT, subspaceBase, true, center, 0.0);
        end

        function c = flatFromNormal(cgaSpace, subspaceBase, center)
            %FLATFROMNORMAL Flat components from its weighted normal and a point.
            c = nuga.geometry.CGaBladeComponents.build('nuga.geometry.CGaBladeComponents', cgaSpace, ...
                nuga.geometry.CGaBladeKind.FLAT, subspaceBase, false, center, 0.0);
        end

        function c = tangentFromAttitude(cgaSpace, subspaceBase, center)
            %TANGENTFROMATTITUDE Tangent components from its weighted attitude and its point.
            c = nuga.geometry.CGaBladeComponents.build('nuga.geometry.CGaBladeComponents', cgaSpace, ...
                nuga.geometry.CGaBladeKind.TANGENT, subspaceBase, true, center, 0.0);
        end

        function c = tangentFromNormal(cgaSpace, subspaceBase, center)
            %TANGENTFROMNORMAL Tangent components from its weighted normal and its point.
            c = nuga.geometry.CGaBladeComponents.build('nuga.geometry.CGaBladeComponents', cgaSpace, ...
                nuga.geometry.CGaBladeKind.TANGENT, subspaceBase, false, center, 0.0);
        end

        function c = roundFromAttitude(cgaSpace, subspaceBase, center, squaredRadius)
            %ROUNDFROMATTITUDE Round components from its weighted attitude, centre and squared radius.
            c = nuga.geometry.CGaBladeComponents.build('nuga.geometry.CGaBladeComponents', cgaSpace, ...
                nuga.geometry.CGaBladeKind.ROUND, subspaceBase, true, center, squaredRadius);
        end

        function c = roundFromNormal(cgaSpace, subspaceBase, center, squaredRadius)
            %ROUNDFROMNORMAL Round components from its weighted normal, centre and squared radius.
            c = nuga.geometry.CGaBladeComponents.build('nuga.geometry.CGaBladeComponents', cgaSpace, ...
                nuga.geometry.CGaBladeKind.ROUND, subspaceBase, false, center, squaredRadius);
        end
    end

    methods (Static, Hidden)
        function c = build(className, cgaSpace, kind, subspaceBase, isAttitude, center, squaredRadius)
            %BUILD Shared body of the factories: className(...) (Python cls(...)).
            c = feval(className, cgaSpace, kind, subspaceBase, isAttitude, center, squaredRadius);
        end
    end

    % ============================================================ construction
    methods
        function obj = CGaBladeComponents(cgaSpace, kind, subspaceBase, isAttitude, center, squaredRadius)
            %CGABLADECOMPONENTS Components of a CGA blade (see the class help).
            obj.CgaSpace = cgaSpace;
            obj.Kind = kind;
            obj.SubspaceBase = subspaceBase;
            obj.IsAttitude = isAttitude;
            c = double(center);
            obj.Center = c(:);
            obj.SquaredRadius = double(squaredRadius);
        end

        % ------------------------------------------------------------ properties
        function s = get.EuclideanSpaceBase(obj)
            s = obj.CgaSpace.EuclideanSpaceBase;
        end

        function s = get.MinkowskiSpaceBase(obj)
            s = obj.CgaSpace.MinkowskiSpaceBase;
        end

        function t = get.Tolerances(obj)
            t = obj.MinkowskiSpaceBase.Tolerances;
        end

        function r = get.SignedRadius(obj)
            if obj.SquaredRadius < 0
                r = -sqrt(-obj.SquaredRadius);
            else
                r = sqrt(obj.SquaredRadius);
            end
        end

        function r = get.RealRadius(obj)
            r = sqrt(abs(obj.SquaredRadius));
        end

        function tf = get.IsDirection(obj)
            tf = obj.Kind == nuga.geometry.CGaBladeKind.DIRECTION;
        end

        function tf = get.IsFlat(obj)
            tf = obj.Kind == nuga.geometry.CGaBladeKind.FLAT;
        end

        function tf = get.IsTangent(obj)
            tf = obj.Kind == nuga.geometry.CGaBladeKind.TANGENT;
        end

        function tf = get.IsRound(obj)
            tf = obj.Kind == nuga.geometry.CGaBladeKind.ROUND;
        end

        function tf = get.IsRealRound(obj)
            tf = obj.Kind == nuga.geometry.CGaBladeKind.ROUND && obj.SquaredRadius >= 0;
        end

        function tf = get.IsImaginaryRound(obj)
            tf = obj.Kind == nuga.geometry.CGaBladeKind.ROUND && obj.SquaredRadius < 0;
        end

        function tf = isValid(obj)
            %ISVALID False for a non-round with a non-zero squared radius, else isfinite(SquaredRadius).
            if obj.Kind ~= nuga.geometry.CGaBladeKind.ROUND && obj.SquaredRadius ~= 0.0
                tf = false;
                return;
            end
            tf = isfinite(obj.SquaredRadius);
        end

        % ------------------------------------------------------------ comparison
        function tf = isSameAs(obj, components, normalize, tolerance)
            %ISSAMEAS Same kind, centre, squared radius (within tolerance) and oriented attitude.
            %   isSameAs(c), isSameAs(c, tolerance) or isSameAs(c, normalize, tolerance)
            %   (C# IsSameAs overloads): a non-logical second argument is the tolerance.
            if nargin < 3
                normalize = false;
            end
            if nargin < 4
                tolerance = nuga.geometry.CGaBladeComponents.DefaultTolerance;
            end
            if ~islogical(normalize)
                tolerance = double(normalize);
                normalize = false;
            end
            tf = components.Kind == obj.Kind ...
                && nuga.geometry.CGaBladeComponents.isNearEqualVectors(components.Center, obj.Center, tolerance) ...
                && nuga.geometry.CGaBladeComponents.isNearEqual(components.SquaredRadius, obj.SquaredRadius, tolerance) ...
                && components.getVgaAttitude(normalize).isSameSubspace(obj.getVgaAttitude(normalize));
        end

        function tf = isSameAsUnoriented(obj, components, normalize)
            %ISSAMEASUNORIENTED Like isSameAs up to attitude orientation, with the Equivalence tolerance.
            if nargin < 3
                normalize = false;
            end
            tol = obj.Tolerances.Equivalence;
            tf = components.Kind == obj.Kind ...
                && nuga.geometry.CGaBladeComponents.isNearEqualVectors(components.Center, obj.Center, tol) ...
                && nuga.geometry.CGaBladeComponents.isNearEqual(components.SquaredRadius, obj.SquaredRadius, tol) ...
                && components.getVgaAttitude(normalize).isSameUnorientedSubspace(obj.getVgaAttitude(normalize));
        end

        function tf = isAttitudeSameAs(obj, attitude, normalize)
            %ISATTITUDESAMEAS True when the (optionally normalized) attitude is the same subspace as attitude.
            if nargin < 3
                normalize = false;
            end
            if isempty(attitude)
                error('nuga:ValueError', 'attitude');
            end
            if normalize
                w = attitude.magnitude();
                if ~(abs(w) <= obj.Tolerances.Zero)
                    attitude = attitude.divide(w);
                end
            end
            tf = obj.getVgaAttitude(normalize).isSameSubspace(attitude);
        end

        % -------------------------------------------- weight, attitude, normal
        function w = getWeight(obj)
            %GETWEIGHT Magnitude of the attitude (or normal) blade.
            w = obj.SubspaceBase.magnitude();
        end

        function c = normalize(obj)
            %NORMALIZE Components with the attitude (or normal) scaled to magnitude 1, sign kept.
            w = obj.getWeight();
            if abs(w) <= obj.Tolerances.Zero
                sub = obj.SubspaceBase;
            else
                sub = obj.SubspaceBase.divide(w);
            end
            c = feval(class(obj), obj.CgaSpace, obj.Kind, sub, obj.IsAttitude, obj.Center, obj.SquaredRadius);
        end

        function a = getVgaAttitude(obj, normalize)
            %GETVGAATTITUDE Weighted Euclidean attitude (the undual of the normal when stored as a normal).
            if nargin < 2
                normalize = false;
            end
            if normalize
                w = obj.getWeight();
                if ~(abs(w) <= obj.Tolerances.Zero)
                    if obj.IsAttitude
                        a = obj.SubspaceBase.divide(w);
                    else
                        a = obj.SubspaceBase.gaUndual(1.0 / w);
                    end
                    return;
                end
            end
            if obj.IsAttitude
                a = obj.SubspaceBase;
            else
                a = obj.SubspaceBase.gaUndual();
            end
        end

        function a = getCgaAttitude(obj, normalize)
            %GETCGAATTITUDE The VGA attitude embedded in the CGA space.
            if nargin < 2
                normalize = false;
            end
            a = obj.CgaSpace.euclideanSubspace(obj.getVgaAttitude(normalize));
        end

        function n = getVgaNormal(obj, normalize)
            %GETVGANORMAL Weighted Euclidean normal (the dual of the attitude when stored as an attitude).
            if nargin < 2
                normalize = false;
            end
            if normalize
                w = obj.getWeight();
                if ~(abs(w) <= obj.Tolerances.Zero)
                    if obj.IsAttitude
                        n = obj.SubspaceBase.gaDual(1.0 / w);
                    else
                        n = obj.SubspaceBase.divide(w);
                    end
                    return;
                end
            end
            if obj.IsAttitude
                n = obj.SubspaceBase.gaDual();
            else
                n = obj.SubspaceBase;
            end
        end

        function n = getCgaNormal(obj, normalize)
            %GETCGANORMAL The VGA normal embedded in the CGA space.
            if nargin < 2
                normalize = false;
            end
            n = obj.CgaSpace.euclideanSubspace(obj.getVgaNormal(normalize));
        end

        % ------------------------------------------------------------ re-encoding
        function b = getOpnsDirectionBlade(obj)
            %GETOPNSDIRECTIONBLADE OPNS direction blade with this attitude.
            b = obj.CgaSpace.opnsDirection(obj.getVgaAttitude());
        end

        function b = getOpnsTangentBlade(obj)
            %GETOPNSTANGENTBLADE OPNS tangent blade with this centre and attitude.
            b = obj.CgaSpace.opnsTangent(obj.Center, obj.getVgaAttitude());
        end

        function b = getOpnsFlatBlade(obj)
            %GETOPNSFLATBLADE OPNS flat blade through the centre with this attitude.
            b = obj.CgaSpace.opnsFlat(obj.Center, obj.getVgaAttitude());
        end

        function b = getOpnsRoundBlade(obj, squaredRadius)
            %GETOPNSROUNDBLADE OPNS round blade (squaredRadius defaults to SquaredRadius).
            if nargin < 2 || isempty(squaredRadius)
                squaredRadius = obj.SquaredRadius;
            end
            b = obj.CgaSpace.opnsRound(obj.Center, obj.getVgaAttitude(), squaredRadius);
        end

        function b = getIpnsDirectionBlade(obj)
            %GETIPNSDIRECTIONBLADE IPNS direction blade with this attitude.
            b = obj.CgaSpace.ipnsDirection(obj.getVgaAttitude());
        end

        function b = getIpnsTangentBlade(obj)
            %GETIPNSTANGENTBLADE IPNS tangent blade with this centre and attitude.
            b = obj.CgaSpace.ipnsTangent(obj.Center, obj.getVgaAttitude());
        end

        function b = getIpnsFlatBlade(obj)
            %GETIPNSFLATBLADE IPNS flat blade through the centre with this attitude.
            b = obj.CgaSpace.ipnsFlat(obj.Center, obj.getVgaAttitude());
        end

        function b = getIpnsRoundBlade(obj, squaredRadius)
            %GETIPNSROUNDBLADE IPNS round blade (squaredRadius defaults to SquaredRadius).
            if nargin < 2 || isempty(squaredRadius)
                squaredRadius = obj.SquaredRadius;
            end
            b = obj.CgaSpace.ipnsRound(obj.Center, obj.getVgaAttitude(), squaredRadius);
        end

        % ------------------------------------------------------------ points
        function [a, b] = getPointPairEndpoints(obj)
            %GETPOINTPAIRENDPOINTS [c + rho*d, c - rho*d] of a real point pair; the centre twice for a tangent or zero radius.
            if obj.Kind ~= nuga.geometry.CGaBladeKind.ROUND && obj.Kind ~= nuga.geometry.CGaBladeKind.TANGENT
                error('nuga:RuntimeError', 'Endpoints are defined only for point pairs (grade-1 rounds or tangents).');
            end
            att = obj.getVgaAttitude();
            if att.SubspaceDimensions ~= 1
                error('nuga:RuntimeError', 'Endpoints are defined only for point pairs (1-dimensional attitude).');
            end
            radius = obj.RealRadius;
            if obj.Kind == nuga.geometry.CGaBladeKind.TANGENT || radius <= obj.Tolerances.Zero
                a = obj.Center;
                b = obj.Center;
                return;
            end
            if obj.IsImaginaryRound
                error('nuga:RuntimeError', 'An imaginary point pair has no real endpoints.');
            end
            if att.Weight < 0
                scale = -radius;
            else
                scale = radius;
            end
            offset = scale * att.basisVector(1);
            a = obj.Center + offset;
            b = obj.Center - offset;
        end

        function points = getSupportingSimplexPoints(obj, simplexRadius)
            %GETSUPPORTINGSIMPLEXPOINTS The k + 1 vertices (columns) of a regular simplex of circumradius |r| in the attitude.
            %   With no radius the real radius is used (1 when it is below Tolerances.Zero).
            if nargin < 2 || isempty(simplexRadius)
                if obj.RealRadius < obj.Tolerances.Zero
                    simplexRadius = 1.0;
                else
                    simplexRadius = obj.RealRadius;
                end
            end
            if ~isfinite(simplexRadius)
                error('nuga:ValueError', 'Radius cannot be NaN or infinite.');
            end
            att = obj.getVgaAttitude();
            k = att.SubspaceDimensions;
            if k == 0
                points = obj.Center;
                return;
            end
            r = abs(simplexRadius);
            num = k + 1;
            basis = att.BasisMatrix;
            coords = zeros(num, k);
            remaining = 1.0;
            for j = 1:k
                dj = sqrt(max(0.0, remaining));
                cj = dj / (k - j + 1);
                coords(j, j) = dj;
                for i = j + 1:num
                    coords(i, j) = -cj;
                end
                remaining = remaining - cj * cj;
            end
            points = zeros(numel(obj.Center), num);
            for i = 1:num
                p = obj.Center;
                for j = 1:k
                    coeff = r * coords(i, j);
                    if coeff == 0.0
                        continue;
                    end
                    p = p + coeff * basis(:, j);
                end
                points(:, i) = p;
            end
        end

        function points = getSupportingPoints(obj, pointCount, radius)
            %GETSUPPORTINGPOINTS pointCount points (columns) on the carrier sphere: a simplex for k + 1 points, else quasi-uniform.
            if nargin < 3 || isempty(radius)
                if obj.RealRadius < obj.Tolerances.Zero
                    radius = 1.0;
                else
                    radius = obj.RealRadius;
                end
            end
            if ~isfinite(radius)
                error('nuga:ValueError', 'Radius cannot be NaN or infinite.');
            end
            if pointCount < 1
                error('nuga:ValueError', 'Point count must be at least 1.');
            end
            att = obj.getVgaAttitude();
            k = att.SubspaceDimensions;
            radius = abs(radius);
            if k == 0 || radius <= obj.Tolerances.Zero
                points = repmat(obj.Center, 1, pointCount);
                return;
            end
            if pointCount == k + 1
                points = obj.getSupportingSimplexPoints(radius);
                return;
            end
            if pointCount < 2
                error('nuga:ValueError', 'Point count must be at least 2 for dimensions >= 1 when not forming a minimal simplex.');
            end
            basis = att.BasisMatrix;
            points = zeros(numel(obj.Center), pointCount);
            local = zeros(k, 1);
            isRealRound = obj.Kind == nuga.geometry.CGaBladeKind.ROUND && obj.SquaredRadius > 0;
            for i = 0:pointCount - 1
                if k == 1
                    if isRealRound
                        if mod(i, 2) == 0
                            local(1) = 1.0;
                        else
                            local(1) = -1.0;
                        end
                    else
                        local(1) = -1.0 + 2.0 * i / (pointCount - 1);
                    end
                elseif k == 2
                    a = 2.0 * pi * i / pointCount;
                    local(1) = cos(a);
                    local(2) = sin(a);
                elseif k == 3
                    cosPhi = 1.0 - 2.0 * (i + 0.5) / pointCount;
                    sinPhi = sqrt(max(0.0, 1.0 - cosPhi * cosPhi));
                    theta = 2.0 * pi * i / nuga.geometry.CGaBladeComponents.GoldenRatio;
                    local(1) = sinPhi * cos(theta);
                    local(2) = sinPhi * sin(theta);
                    local(3) = cosPhi;
                else
                    local = nuga.geometry.CGaBladeComponents.fillQuasiUniformSpherePoint(local, i + 1);
                end
                p = obj.Center;
                for j = 1:k
                    coeff = radius * local(j);
                    if coeff == 0.0
                        continue;
                    end
                    p = p + coeff * basis(:, j);
                end
                points(:, i + 1) = p;
            end
        end

        % ------------------------------------------------------------ text
        function s = toString(obj)
            %TOSTRING Python __str__: kind, squared radius, centre and weighted attitude, one per line.
            switch obj.Kind
                case nuga.geometry.CGaBladeKind.DIRECTION
                    name = 'Direction';
                case nuga.geometry.CGaBladeKind.FLAT
                    name = 'Flat';
                case nuga.geometry.CGaBladeKind.TANGENT
                    name = 'Tangent';
                case nuga.geometry.CGaBladeKind.ROUND
                    name = 'Round';
                otherwise
                    name = 'Undefined';
            end
            nl = newline;
            s = ['Euclidean Components of ' name nl ...
                '   Squared Radius: ' nuga.PlaneExponential.pyFloatRepr(obj.SquaredRadius) nl ...
                '           Center: ' char(obj.EuclideanSpaceBase.toGaText(obj.Center)) nl ...
                'Weighted Attitude: ' char(obj.getVgaAttitude().toGaText()) nl];
        end

        function disp(obj)
            %DISP Print toString.
            fprintf('%s', obj.toString());
        end
    end

    methods (Hidden)
        function s = repr(obj)
            %REPR Python __repr__, e.g. 'WittCGaBladeComponents(kind=ROUND, center=[1.0, 2.0], squared_radius=4.0)'.
            parts = strsplit(class(obj), '.');
            items = arrayfun(@nuga.PlaneExponential.pyFloatRepr, obj.Center(:).', 'UniformOutput', false);
            s = sprintf('%s(kind=%s, center=[%s], squared_radius=%s)', parts{end}, char(obj.Kind), ...
                strjoin(items, ', '), nuga.PlaneExponential.pyFloatRepr(obj.SquaredRadius));
        end
    end

    % ============================================================ module helpers
    methods (Static, Hidden)
        function tf = isNearEqualVectors(a, b, tol)
            %ISNEAREQUALVECTORS Vector.IsNearEqual: ||a - b||_2 <= tol.
            tf = norm(double(a(:)) - double(b(:))) <= tol;
        end

        function tf = isNearEqual(a, b, tol)
            %ISNEAREQUAL |a - b| <= tol.
            tf = abs(a - b) <= tol;
        end

        function c = nextPrime(p)
            %NEXTPRIME Smallest prime greater than p (trial division, as in C#).
            c = p + 1;
            while true
                isPrime = c >= 2;
                d = 2;
                while d * d <= c && isPrime
                    if mod(c, d) == 0
                        isPrime = false;
                    end
                    d = d + 1;
                end
                if isPrime
                    return;
                end
                c = c + 1;
            end
        end

        function local = fillQuasiUniformSpherePoint(local, index)
            %FILLQUASIUNIFORMSPHEREPOINT Halton point number index (1-based) through the inverse normal CDF, on S^(k-1).
            %   Uses the first k primes as bases; returns the updated k x 1 vector
            %   (Python fills its argument in place).
            k = numel(local);
            normSq = 0.0;
            prime = 1;
            for j = 1:k
                prime = nuga.geometry.CGaBladeComponents.nextPrime(prime);
                u = 0.0;
                f = 1.0;
                m = index;
                while m > 0
                    f = f / prime;
                    u = u + f * mod(m, prime);
                    m = floor(m / prime);
                end
                u = min(max(u, 1e-12), 1.0 - 1e-12);
                z = nuga.geometry.CGaBladeComponents.normalInvCdf(u);
                local(j) = z;
                normSq = normSq + z * z;
            end
            nrm = sqrt(normSq);
            if nrm > 0.0
                local = local / nrm;
            else
                local(:) = 0.0;
                local(1) = 1.0;
            end
        end

        function x = normalInvCdf(p)
            %NORMALINVCDF statistics.NormalDist(0, 1).inv_cdf(p): Wichura's AS241 rational approximation.
            %   Same coefficients and operation order as CPython's _normal_dist_inv_cdf;
            %   p outside (0, 1) raises nuga:StatisticsError.
            if p <= 0.0 || p >= 1.0
                error('nuga:StatisticsError', 'p must be in the range 0.0 < p < 1.0');
            end
            q = p - 0.5;
            if abs(q) <= 0.425
                r = 0.180625 - q * q;
                num = (((((((2.5090809287301226727e+3 * r + ...
                    3.3430575583588128105e+4) * r + ...
                    6.7265770927008700853e+4) * r + ...
                    4.5921953931549871457e+4) * r + ...
                    1.3731693765509461125e+4) * r + ...
                    1.9715909503065514427e+3) * r + ...
                    1.3314166789178437745e+2) * r + ...
                    3.3871328727963666080e+0) * q;
                den = (((((((5.2264952788528545610e+3 * r + ...
                    2.8729085735721942674e+4) * r + ...
                    3.9307895800092710610e+4) * r + ...
                    2.1213794301586595867e+4) * r + ...
                    5.3941960214247511077e+3) * r + ...
                    6.8718700749205790830e+2) * r + ...
                    4.2313330701600911252e+1) * r + ...
                    1.0);
                x = num / den;
                x = 0.0 + (x * 1.0);
                return;
            end
            if q <= 0.0
                r = p;
            else
                r = 1.0 - p;
            end
            r = sqrt(-log(r));
            if r <= 5.0
                r = r - 1.6;
                num = (((((((7.74545014278341407640e-4 * r + ...
                    2.27238449892691845833e-2) * r + ...
                    2.41780725177450611770e-1) * r + ...
                    1.27045825245236838258e+0) * r + ...
                    3.64784832476320460504e+0) * r + ...
                    5.76949722146069140550e+0) * r + ...
                    4.63033784615654529590e+0) * r + ...
                    1.42343711074968357734e+0);
                den = (((((((1.05075007164441684324e-9 * r + ...
                    5.47593808499534494600e-4) * r + ...
                    1.51986665636164571966e-2) * r + ...
                    1.48103976427480074590e-1) * r + ...
                    6.89767334985100004550e-1) * r + ...
                    1.67638483018380384940e+0) * r + ...
                    2.05319162663775882187e+0) * r + ...
                    1.0);
            else
                r = r - 5.0;
                num = (((((((2.01033439929228813265e-7 * r + ...
                    2.71155556874348757815e-5) * r + ...
                    1.24266094738807843860e-3) * r + ...
                    2.65321895265761230930e-2) * r + ...
                    2.96560571828504891230e-1) * r + ...
                    1.78482653991729133580e+0) * r + ...
                    5.46378491116411436990e+0) * r + ...
                    6.65790464350110377720e+0);
                den = (((((((2.04426310338993978564e-15 * r + ...
                    1.42151175831644588870e-7) * r + ...
                    1.84631831751005468180e-5) * r + ...
                    7.86869131145613259100e-4) * r + ...
                    1.48753612908506148525e-2) * r + ...
                    1.36929880922735805310e-1) * r + ...
                    5.99832206555887937690e-1) * r + ...
                    1.0);
            end
            x = num / den;
            if q < 0.0
                x = -x;
            end
            x = 0.0 + (x * 1.0);
        end
    end
end
